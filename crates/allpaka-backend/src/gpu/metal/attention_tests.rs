use super::{decode::split_layout, prefill::kv_tiles_fit, KERNELS};
use crate::ops::f16;
use metal::*;
use std::mem::size_of_val;

#[test]
fn window_keeps_partially_masked_workgroups_aligned() {
    for (end, skip, expected) in [
        (256, 0, (1, 8, 0)),
        (480, 0, (1, 15, 0)),
        (2048, 1024, (1, 32, 0)),
        (2049, 1025, (2, 32, 1025)),
        (2080, 1056, (2, 32, 1056)),
        (2112, 1088, (2, 32, 1088)),
        (4096, 0, (2, 32, 0)),
        (4097, 3073, (4, 32, 3073)),
        (8192, 7168, (4, 32, 3072)),
    ] {
        assert_eq!(super::decode::window_tiles(end, skip), expected);
    }
}

#[test]
fn prefill_attention_requires_complete_kv_tiles() {
    let stride = 4 * 128;
    for (k, v) in [(0, 80 * stride), (80 * stride, 0)] {
        let bytes = 2 * (k.max(v) + 80 * stride);
        assert_eq!(kv_tiles_fit(80, stride, bytes, k, v), Some(true));
        assert_eq!(kv_tiles_fit(74, stride, bytes, k, v), Some(true));
        assert_eq!(kv_tiles_fit(74, stride, bytes - 2, k, v), Some(false));
        assert_eq!(
            kv_tiles_fit(74, stride, bytes - 12 * stride, k, v),
            Some(false)
        );
        assert_eq!(
            kv_tiles_fit(74, stride, bytes - 12 * stride - 1, k, v),
            None
        );
        assert_eq!(kv_tiles_fit(74, stride, 4, k, v), None);
        assert_eq!(kv_tiles_fit(74, 0, bytes, k, v), None);
    }
}

#[test]
fn split_tiles_do_not_cross_kv_groups() {
    for dim in [64, 128, 256] {
        for kv in 1..=16 {
            for group in 1..=16 {
                let (_, width) = split_layout(dim, kv * group, kv).unwrap();
                assert_eq!(group % width, 0);
                assert!(width * dim <= 512);
            }
        }
    }
    assert!(split_layout(128, 7, 2).is_none());
    assert!(split_layout(128, 8, 0).is_none());
    assert!(split_layout(96, 8, 2).is_none());
}

#[test]
fn rope_table_preserves_absolute_positions_and_interleaving() {
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(KERNELS, &CompileOptions::new())
        .unwrap();
    let kernel = lib.get_function("rope_table", None).unwrap();
    let pipeline = device
        .new_compute_pipeline_state_with_function(&kernel)
        .unwrap();
    let first = 127u32;
    let rows = 23usize;
    for (theta, pairs) in [(1e6f32, 64), (1e7, 32), (5e6, 64), (1e4, 128), (1e6, 128)] {
        let len = rows * pairs * 2;
        let out = device.new_buffer((4 * len) as u64, MTLResourceOptions::StorageModeShared);
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pipeline);
        enc.set_buffer(0, Some(&out), 0);
        enc.set_bytes(1, 4, (&theta as *const f32).cast());
        enc.set_bytes(2, 4, (&first as *const u32).cast());
        enc.dispatch_thread_groups(
            MTLSize::new(rows as u64, 1, 1),
            MTLSize::new(pairs as u64, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
        // SAFETY: out is a completed shared buffer containing len f32s.
        let table = unsafe { std::slice::from_raw_parts(out.contents().cast::<f32>(), len) };
        for (row, values) in table.chunks_exact(pairs * 2).enumerate() {
            for (i, pair) in values.chunks_exact(2).enumerate() {
                let angle = (first as usize + row) as f32 * theta.powf(-(i as f32) / pairs as f32);
                let (sin, cos) = angle.sin_cos();
                // Both the angle (GPU `pow` vs CPU `powf`) and the trig call are
                // f32. A few ULPs of a large angle dominate: at |angle| ~ 150 one
                // ULP is ~1.5e-5, so a fixed 3e-5 bound fails on GPUs whose `pow`
                // rounds differently. Scale with the argument; a misordered or
                // misindexed pair is off by O(1) and still fails.
                let tolerance = 8.0 * f32::EPSILON * angle.abs().max(1.0) + 1e-6;
                assert!(
                    (pair[0] - sin).abs() <= tolerance && (pair[1] - cos).abs() <= tolerance,
                    "base {theta}, row {row}, pair {i} got {pair:?}, expected {sin}, {cos}"
                );
            }
        }
    }
}

#[test]
fn gemma_sandwich_preserves_both_residual_and_normalized_row() {
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(KERNELS, &CompileOptions::new())
        .unwrap();
    let pipeline = |name| {
        let function = lib.get_function(name, None).unwrap();
        device
            .new_compute_pipeline_state_with_function(&function)
            .unwrap()
    };
    let norm = pipeline("norm_rows");
    let both = pipeline("sandwich_norm");
    for n in [4u32, 127, 132, 1024, 1152, 2560, 4092, 4096, 4100, 5376] {
        let data = |seed: u32| {
            (0..n)
                .map(|i| ((i * 31 + seed * 17) % 113) as f32 / 37. - 1.)
                .collect::<Vec<_>>()
        };
        let buffer = |data: &[f32]| {
            device.new_buffer_with_data(
                data.as_ptr().cast(),
                size_of_val(data) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let run = |input: &[f32], delta: &[f32], weights: &[f32], post: Option<&[f32]>| {
            let (x, d, h, w) = (
                buffer(input),
                buffer(delta),
                buffer(&data(3)),
                buffer(weights),
            );
            let post = post.map(buffer);
            let cmd = queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_bytes(4, 4, (&n as *const u32).cast());
            enc.set_bytes(5, 4, (&1e-6f32 as *const f32).cast());
            if let Some(scale) = &post {
                enc.set_compute_pipeline_state(&both);
                enc.set_buffer(6, Some(scale), 0);
            } else {
                enc.set_compute_pipeline_state(&norm);
                enc.set_bytes(6, 4, (&0u32 as *const u32).cast());
            }
            for (i, b) in [&x, &d, &h, &w].into_iter().enumerate() {
                enc.set_buffer(i as u64, Some(b), 0);
            }
            enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
            [x, h].map(|b| {
                // SAFETY: each shared buffer contains n initialized floats and the GPU is done.
                unsafe { std::slice::from_raw_parts(b.contents().cast::<f32>(), n as usize) }
                    .to_vec()
            })
        };
        // Use two independent RMSNorm calls and evaluate the weighted
        // residual on the CPU, with one rounding at the residual add.
        let (x, d, w, post) = (data(1), data(2), data(4), data(5));
        let ones = vec![1.; n as usize];
        let [_, unit] = run(&d, &d, &ones, None);
        let expected: Vec<_> = unit
            .iter()
            .zip(&post)
            .zip(&x)
            .map(|((&v, &scale), &skip)| v.mul_add(scale, skip))
            .collect();
        let [_, normalized] = run(&expected, &d, &w, None);
        let [got, got_norm] = run(&x, &d, &w, Some(&post));
        for (i, (a, b)) in got
            .iter()
            .chain(&got_norm)
            .zip(expected.iter().chain(&normalized))
            .enumerate()
        {
            assert_eq!(a, b, "hidden size {n}, element {i}");
        }
    }
}

enum Attention {
    Batch,
    Split(usize),
    Aligned { skip: usize },
}
use Attention::{Aligned, Batch, Split};

#[test]
fn split_and_merge_match_full_softmax() {
    // Nonzero offsets, uneven and empty slices, odd KV groups, and the
    // upper 128 columns of wide heads. Exercise narrow and wide heads.
    check_attention([
        (64, 6, 6, 17, Split(16)),
        (64, 32, 8, 517, Split(24)),
        (128, 6, 2, 17, Split(16)),
        (128, 8, 4, 259, Split(4)),
        (128, 64, 8, 257, Split(12)),
        (256, 4, 4, 47, Split(3)),
        (256, 16, 2, 521, Split(12)),
    ]);
}

#[test]
fn batched_attention_matches_full_softmax_across_simd_boundaries() {
    // Three consecutive causal queries share the cache. Include transitions
    // from one SIMD group to four and from the short to the streaming path.
    check_attention(
        [1, 30, 31, 47, 63, 95, 127, 253]
            .map(|n| (128, 6, 2, n, Batch))
            .into_iter()
            .chain([
                (64, 8, 8, 1, Batch),
                (64, 8, 2, 99, Batch),
                (128, 16, 8, 33, Batch),
                (128, 32, 8, 65, Batch),
                (128, 32, 8, 126, Batch),
            ]),
    );
}

#[test]
fn aligned_attention_matches_full_softmax_with_sliding_windows() {
    // The cache pointers already refer to the start of the visible window.
    // Exercise short tails, wholly masked workgroups and multiple passes.
    check_attention([
        (256, 2, 1, 1, Aligned { skip: 0 }),
        (256, 2, 1, 33, Aligned { skip: 0 }),
        (256, 2, 1, 255, Aligned { skip: 0 }),
        (256, 2, 1, 256, Aligned { skip: 0 }),
        (256, 2, 1, 481, Aligned { skip: 0 }),
        (256, 2, 1, 1024, Aligned { skip: 1 }),
        (256, 2, 1, 1024, Aligned { skip: 1025 }),
        (256, 2, 1, 1024, Aligned { skip: 3073 }),
        (256, 2, 1, 1024, Aligned { skip: 7201 }),
        (256, 2, 1, 4101, Aligned { skip: 0 }),
    ]);
}

fn check_attention(cases: impl IntoIterator<Item = (usize, usize, usize, usize, Attention)>) {
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(KERNELS, &CompileOptions::new())
        .unwrap();
    let pipeline = |name| {
        let f = lib.get_function(name, None).unwrap();
        device.new_compute_pipeline_state_with_function(&f).unwrap()
    };
    let alloc =
        |words: usize| device.new_buffer((words * 4) as u64, MTLResourceOptions::StorageModeShared);
    for (d, heads, kv, first_pos, kernel) in cases {
        let (name, width, rows, parts, threads, lead) = match kernel {
            Batch => {
                let (name, threads) = if d == 64 {
                    ("attend_mv64", 256)
                } else {
                    ("attend_mv", if first_pos + 2 <= 32 { 32 } else { 128 })
                };
                (name, 1, 3, 0, threads, None)
            }
            Split(parts) => {
                let (name, width) = split_layout(d, heads, kv).unwrap();
                (name, width, 1, parts, 256, None)
            }
            Aligned { skip } if first_pos + skip < 256 => {
                ("attend_s32_256_aligned", 1, 1, 0, 512, None)
            }
            Aligned { skip } => {
                let (groups, parts, lead) = super::decode::window_tiles(first_pos + skip, skip);
                ("gemma_parts", 1, 1, parts, groups * 32, Some(lead))
            }
        };
        let positions = first_pos + rows - 1;
        let split = pipeline(name);
        let group = heads / kv;
        let stride = kv * d;
        let scale = 1.0 / (d as f32).sqrt();
        let val = |i: usize| ((i * 109 % 509) as f32 - 254.) / 128.;
        // Include f32 values that do not round-trip through f16.
        let q: Vec<_> = (0..rows * heads * d).map(|i| val(i) * 1.02573).collect();
        let k_off = 16usize;
        let v_off = k_off + positions * stride + 12;
        let cache: Vec<_> = (0..v_off + positions * stride)
            .map(|i| f16::scalar_from_f32(val(i * 7)))
            .collect();
        let upload = |data, bytes| {
            device.new_buffer_with_data(data, bytes, MTLResourceOptions::StorageModeShared)
        };
        let q_buf = upload(q.as_ptr().cast(), size_of_val(q.as_slice()) as u64);
        let kv_buf = upload(cache.as_ptr().cast(), size_of_val(cache.as_slice()) as u64);
        let out = alloc(rows * heads * d);
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        let uint = |slot, n: usize| enc.set_bytes(slot, 4, (&(n as u32) as *const u32).cast());
        enc.set_compute_pipeline_state(&split);
        enc.set_buffer(0, Some(&kv_buf), 0);
        enc.set_buffer(1, Some(&kv_buf), 0);
        enc.set_buffer(2, Some(&q_buf), 0);
        uint(4, stride);
        uint(6, first_pos);
        uint(7, group);
        enc.set_bytes(8, 4, (&scale as *const f32).cast());
        enc.set_bytes(9, 8, (&(k_off as u64) as *const u64).cast());
        enc.set_bytes(10, 8, (&(v_off as u64) as *const u64).cast());
        if parts == 0 {
            enc.set_buffer(3, Some(&out), 0);
            uint(5, d);
            enc.dispatch_thread_groups(
                MTLSize::new(heads as u64, rows as u64, 1),
                MTLSize::new(threads as u64, 1, 1),
            );
        } else {
            let (merge, merge_threads) = if let Some(lead) = lead {
                uint(13, lead);
                (pipeline("gemma_merge"), 512)
            } else {
                (pipeline("attend_merge"), (d / 4).max(32))
            };
            let acc = alloc(heads * parts * d);
            let md = alloc(heads * parts * 2);
            enc.set_buffer(3, Some(&acc), 0);
            enc.set_buffer(11, Some(&md), 0);
            uint(12, parts);
            enc.dispatch_thread_groups(
                MTLSize::new((heads / width * parts) as u64, 1, 1),
                MTLSize::new(threads as u64, 1, 1),
            );
            enc.set_compute_pipeline_state(&merge);
            enc.set_buffer(0, Some(&acc), 0);
            enc.set_buffer(1, Some(&md), 0);
            enc.set_buffer(2, Some(&out), 0);
            uint(3, parts);
            uint(4, d);
            enc.dispatch_thread_groups(
                MTLSize::new(heads as u64, 1, 1),
                MTLSize::new(merge_threads as u64, 1, 1),
            );
        }
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
        // SAFETY: out is shared, has rows * heads * d f32 slots and no pending writes.
        let result =
            unsafe { std::slice::from_raw_parts(out.contents().cast::<f32>(), rows * heads * d) };
        for row in 0..rows {
            let positions = first_pos + row;
            let q = &q[row * heads * d..];
            let result = &result[row * heads * d..];
            for h in 0..heads {
                let base = h / group * d;
                let scores: Vec<_> = (0..positions)
                    .map(|t| {
                        scale
                            * (0..d)
                                .map(|j| {
                                    q[h * d + j] * f16::to_f32(cache[k_off + t * stride + base + j])
                                })
                                .sum::<f32>()
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let p: Vec<_> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum = p.iter().sum::<f32>();
                for j in 0..d {
                    let want = p
                        .iter()
                        .enumerate()
                        .map(|(t, w)| w * f16::to_f32(cache[v_off + t * stride + base + j]))
                        .sum::<f32>()
                        / sum;
                    let got = result[h * d + j];
                    assert!(
                        (got - want).abs() < 2e-5,
                        "{name} positions {positions} head {h} col {j} got {got}, want {want}"
                    );
                }
            }
        }
    }
}

#[test]
fn wide_local_prefill_masks_each_row_including_empty_first_tiles() {
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(KERNELS, &CompileOptions::new())
        .unwrap();
    // A non-aligned prefix, a partial final tile, and two query heads sharing
    // one KV head. Zero scores give an independent, exact moving-average oracle.
    let (base, rows, heads, d) = (126usize, 19usize, 2usize, 256usize);
    let stride = heads * d;
    let v_off = (base + rows).next_multiple_of(64) * d;
    let value = |t: usize| ((t % 19) as f32 - 9.) / 16.;
    let mut cache = vec![0u16; 2 * v_off];
    for (t, row) in cache[v_off..].chunks_exact_mut(d).enumerate() {
        row.fill(f16::scalar_from_f32(value(t)));
    }
    let opt = MTLResourceOptions::StorageModeShared;
    let kv = device.new_buffer_with_data(
        cache.as_ptr().cast(),
        size_of_val(cache.as_slice()) as u64,
        opt,
    );
    let bytes = (rows * stride * 4) as u64;
    let q = device.new_buffer_with_data(vec![0f32; rows * stride].as_ptr().cast(), bytes, opt);
    for (name, tile, threads) in [("attend_rows256", 1, 512), ("attend_mm256_window", 8, 128)] {
        let f = lib.get_function(name, None).unwrap();
        let pipeline = device.new_compute_pipeline_state_with_function(&f).unwrap();
        for window in [1usize, 9, 65, 127, 256] {
            let out = device.new_buffer(bytes, opt);
            let cmd = queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&pipeline);
            for (slot, buf) in [&kv, &kv, &q, &out].into_iter().enumerate() {
                enc.set_buffer(slot as u64, Some(buf), 0);
            }
            let uint = |slot, n: usize| enc.set_bytes(slot, 4, (&(n as u32) as *const u32).cast());
            uint(4, d);
            uint(5, d);
            uint(6, base);
            uint(7, heads);
            let scale = 1.0f32 / 16.;
            enc.set_bytes(8, 4, (&scale as *const f32).cast());
            enc.set_bytes(9, 8, (&0u64 as *const u64).cast());
            enc.set_bytes(10, 8, (&(v_off as u64) as *const u64).cast());
            uint(11, heads);
            if tile == 1 {
                uint(12, window);
            } else {
                uint(12, rows);
                uint(13, window);
            }
            enc.dispatch_thread_groups(
                MTLSize::new(heads as u64, rows.div_ceil(tile) as u64, 1),
                MTLSize::new(threads, 1, 1),
            );
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
            // SAFETY: the command finished writing all rows to the shared buffer.
            let values =
                unsafe { std::slice::from_raw_parts(out.contents().cast::<f32>(), rows * stride) };
            for (r, row) in values.chunks_exact(stride).enumerate() {
                let end = base + r + 1;
                let start = end.saturating_sub(window);
                let want = (start..end).map(value).sum::<f32>() / (end - start) as f32;
                for &x in row {
                    assert!(
                        (x - want).abs() < 1e-3,
                        "{name}, window {window}, row {r}: {x} vs {want}"
                    );
                }
            }
        }
    }
}

#[test]
fn deferred_layers_keep_their_own_rope_tables() {
    let Some(device) = Device::system_default() else {
        return;
    };
    let mut tables = [None, None];
    let mut angles = [[0f32, 1.]; 128];
    let get = |cache: &mut _, angles: &[_]| super::prefill::rope_buffer(&device, cache, angles);
    let global = get(&mut tables, &angles);
    angles[2] = [1., 0.];
    let local = get(&mut tables, &angles);
    assert_ne!(global.contents(), local.contents());
    angles[2] = [0., 1.];
    assert_eq!(get(&mut tables, &angles).contents(), global.contents());
    angles[2] = [1., 0.];
    assert_eq!(get(&mut tables, &angles).contents(), local.contents());
    let _short = get(&mut tables, &angles[..17]);
    let _last = get(&mut tables, &angles[..4]);
    // SAFETY: both retained buffers still hold 128 initialized pairs.
    unsafe {
        assert_eq!(*global.contents().cast::<[f32; 2]>().add(2), [0., 1.]);
        assert_eq!(*local.contents().cast::<[f32; 2]>().add(2), [1., 0.]);
    }
}
