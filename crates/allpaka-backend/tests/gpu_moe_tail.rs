//! Tail-store synchronization against the conservative threadgroup-barrier
//! shader. Uneven/empty expert groups, output-column tails and grid.y=1 force
//! scratch reuse across row tiles, where a missing boundary barrier races.
#![cfg(target_os = "macos")]
use metal::*;

fn run_activation(
    name: &str,
    device: &DeviceRef,
    queue: &CommandQueueRef,
    lib: &LibraryRef,
    gate_buf: &BufferRef,
    up_buf: &BufferRef,
    len: u32,
) {
    let f = lib.get_function(name, None).unwrap();
    let p = device.new_compute_pipeline_state_with_function(&f).unwrap();
    let cmd = queue.new_command_buffer();
    let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
    enc.set_compute_pipeline_state(&p);
    enc.set_buffer(0, Some(gate_buf), 0);
    enc.set_buffer(1, Some(up_buf), 0);
    enc.set_bytes(2, 4, (&len as *const u32).cast());
    enc.dispatch_thread_groups(
        MTLSize::new(len.div_ceil(256) as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();
    assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
}

#[test]
fn gemma_geglu_preserves_saturated_outputs() {
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(allpaka_backend::gpu::KERNELS, &CompileOptions::new())
        .unwrap();
    // Span the fast tanh overflow point and a partial threadgroup.
    let mut gate: Vec<f32> = (-4096..=4096).map(|i| i as f32 / 32.).collect();
    let up: Vec<f32> = (0..gate.len())
        .map(|i| (i % 17) as f32 * 0.25 - 1.)
        .collect();
    let buffer = |data: &[f32]| {
        device.new_buffer_with_data(
            data.as_ptr().cast(),
            std::mem::size_of_val(data) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    let actual = buffer(&gate);
    run_activation(
        "geglu_tanh",
        &device,
        &queue,
        &lib,
        &actual,
        &buffer(&up),
        gate.len() as u32,
    );
    allpaka_backend::ops::geglu_tanh(&mut gate, &up);
    // SAFETY: the completed command wrote gate.len() shared float values.
    let out = unsafe { std::slice::from_raw_parts(actual.contents().cast::<f32>(), gate.len()) };
    for (i, (&g, &r)) in out.iter().zip(&gate).enumerate() {
        assert!(
            (g - r).abs() < 3e-6 + 1e-6 * r.abs(),
            "GeGLU[{i}]: {g} vs {r}"
        );
    }
}

#[test]
fn gemma_q5_0_gate_up_matches_independent_projections() {
    use allpaka_backend::{ops, QuantMat};
    use allpaka_dtype::GgmlType;
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(allpaka_backend::gpu::KERNELS, &CompileOptions::new())
        .unwrap();
    // The 36 blocks leave a tail in the last SIMD stripe. Both
    // matrices start at a two-byte offset from a 32-bit boundary.
    let (ni, no) = (1152usize, 65usize);
    let bytes = ni / 32 * 22 * no;
    let gate_off = 2usize;
    let up_off = gate_off + bytes;
    let mut data = vec![0u8; up_off + bytes];
    for (b, block) in data[gate_off..].chunks_exact_mut(22).enumerate() {
        block[..2].copy_from_slice(&0x2400u16.to_le_bytes());
        for (i, v) in block[2..].iter_mut().enumerate() {
            *v = (i * 79 + b * 29 + b / 11) as u8;
        }
    }
    let x: Vec<_> = (0..ni).map(|i| ((i * 7 % 67) as f32 - 33.) / 32.).collect();
    let project = |start| {
        let w = QuantMat::new(&data[start..start + bytes], GgmlType::Q5_0, no, ni).unwrap();
        (0..no)
            .map(|i| {
                w.row(i)
                    .unwrap()
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
            })
            .collect::<Vec<_>>()
    };
    let mut reference = project(gate_off);
    ops::geglu_tanh(&mut reference, &project(up_off));
    let opts = MTLResourceOptions::StorageModeShared;
    let w = device.new_buffer_with_data(data.as_ptr().cast(), data.len() as u64, opts);
    let inputs = device.new_buffer_with_data(x.as_ptr().cast(), (ni * 4) as u64, opts);
    let guard = vec![u32::MAX; no + 2];
    for lanes in [8u32, 16, 32] {
        let consts = FunctionConstantValues::new();
        for i in [2, 6] {
            consts.set_constant_value_at_index(
                (&false as *const bool).cast(),
                MTLDataType::Bool,
                i,
            );
        }
        consts.set_constant_value_at_index((&lanes as *const u32).cast(), MTLDataType::UInt, 1);
        let f = lib.get_function("matvec_geglu_q5_0", Some(consts)).unwrap();
        let pipeline = device.new_compute_pipeline_state_with_function(&f).unwrap();
        let y = device.new_buffer_with_data(guard.as_ptr().cast(), (guard.len() * 4) as u64, opts);
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pipeline);
        enc.set_buffer(0, Some(&w), 0);
        enc.set_buffer(1, Some(&inputs), 0);
        enc.set_buffer(2, Some(&y), 0);
        enc.set_bytes(3, 4, (&(ni as u32) as *const u32).cast());
        enc.set_bytes(4, 4, (&(no as u32) as *const u32).cast());
        enc.set_bytes(5, 8, (&(gate_off as u64) as *const u64).cast());
        enc.set_buffer(7, Some(&w), 0);
        enc.set_bytes(8, 8, (&(up_off as u64) as *const u64).cast());
        enc.dispatch_thread_groups(
            MTLSize::new(no.div_ceil(64 / lanes as usize) as u64, 1, 1),
            MTLSize::new(64, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
        // SAFETY: y is shared, initialized from guard and no longer in flight.
        let out = unsafe { std::slice::from_raw_parts(y.contents().cast::<u32>(), guard.len()) };
        assert_eq!(&out[no..], &guard[no..]);
        for (i, (&v, r)) in out.iter().zip(&reference).enumerate() {
            let a = f32::from_bits(v);
            assert!(
                (a - r).abs() < 1e-5 + 1e-6 * r.abs(),
                "lanes={lanes} row {i}: {a} vs {r}"
            );
        }
    }
}

#[test]
fn dense_split_k_preserves_uneven_superblocks_and_output_guards() {
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(allpaka_backend::gpu::KERNELS, &CompileOptions::new())
        .unwrap();
    let pipeline = |name: &str| {
        let function = lib.get_function(name, None).unwrap();
        device
            .new_compute_pipeline_state_with_function(&function)
            .unwrap()
    };
    let sum = pipeline("dense_sum_parts");
    let buffer = |p, n| device.new_buffer_with_data(p, n, MTLResourceOptions::StorageModeShared);
    for (ty, bytes, scales) in [
        ("q4_k", 144, &[0, 2][..]),
        ("q5_k", 176, &[0, 2][..]),
        ("q6_k", 210, &[208][..]),
        ("q2_k", 84, &[80, 82][..]),
        ("q3_k", 110, &[108][..]),
        ("iq4_nl", 18, &[0][..]),
    ] {
        let ordinary = pipeline(&format!("mmllp_{ty}"));
        let split = pipeline(&format!("dense_split_{ty}"));
        for (m, parts) in [
            (17u32, 4u32),
            (24, 8),
            (25, 4),
            (32, 8),
            (33, 2),
            (40, 4),
            (41, 2),
            (48, 4),
            (49, 2),
            (56, 4),
            (57, 2),
            (64, 4),
        ] {
            // One more superblock than fits evenly, and a four-channel
            // tail in the final 64-column group. Sparse unit activations
            // and power-of-two scales make all fp32 partial sums exact.
            let blocks = parts * 4 + 1;
            let (ni, no) = (blocks * 256, 68u32);
            let offset = 32u64;
            let nblocks = if ty == "iq4_nl" { blocks * 8 } else { blocks };
            let mut weights = vec![0u8; offset as usize + (nblocks * no) as usize * bytes];
            for (i, block) in weights[offset as usize..]
                .chunks_exact_mut(bytes)
                .enumerate()
            {
                for (j, value) in block.iter_mut().enumerate() {
                    *value = (i * 19 + j * 37 + i / 7) as u8;
                }
                for &s in scales {
                    block[s..s + 2].copy_from_slice(&0x1400u16.to_le_bytes());
                }
            }
            let padded = m.next_multiple_of(32);
            let x: Vec<f32> = (0..padded * ni)
                .map(|i| match i % 13 {
                    1 => 1.,
                    7 => -1.,
                    _ => 0.,
                })
                .collect();
            let w = buffer(weights.as_ptr().cast(), weights.len() as u64);
            let input = buffer(x.as_ptr().cast(), (x.len() * 4) as u64);
            let run = |state: &ComputePipelineStateRef, count: u32, m: u32| {
                let n = (m * no) as usize;
                let guard = 32usize;
                let end = guard + count as usize * n;
                let init = vec![u32::MAX; end + guard];
                let y = buffer(init.as_ptr().cast(), (init.len() * 4) as u64);
                let start = (guard * 4) as u64;
                let cmd = queue.new_command_buffer();
                let enc =
                    cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
                enc.set_compute_pipeline_state(state);
                enc.set_buffer(0, Some(&w), 0);
                enc.set_buffer(1, Some(&input), 0);
                enc.set_buffer(2, Some(&y), start);
                enc.set_bytes(3, 4, (&ni as *const u32).cast());
                enc.set_bytes(4, 4, (&no as *const u32).cast());
                enc.set_bytes(5, 8, (&offset as *const u64).cast());
                enc.set_bytes(6, 4, (&m as *const u32).cast());
                enc.dispatch_thread_groups(
                    MTLSize::new(no.div_ceil(64) as u64, m.div_ceil(32) as u64, count as u64),
                    MTLSize::new(128, 1, 1),
                );
                if count > 1 {
                    enc.memory_barrier_with_resources(&[&y]);
                    enc.set_compute_pipeline_state(&sum);
                    let stride = m * no / 4;
                    enc.set_buffer(0, Some(&y), start);
                    enc.set_bytes(1, 4, (&stride as *const u32).cast());
                    enc.set_bytes(2, 4, (&count as *const u32).cast());
                    enc.dispatch_thread_groups(
                        MTLSize::new(stride.div_ceil(128) as u64, 1, 1),
                        MTLSize::new(128, 1, 1),
                    );
                }
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
                // SAFETY: the shared buffer has init.len() words and all
                // GPU writers completed before the host reads the buffer.
                let words =
                    unsafe { std::slice::from_raw_parts(y.contents().cast::<u32>(), init.len()) };
                assert_eq!(&words[..guard], &init[..guard]);
                assert_eq!(&words[end..], &init[end..]);
                assert!(words[guard..end]
                    .iter()
                    .all(|&v| f32::from_bits(v).is_finite()));
                words[guard..guard + n].to_vec()
            };
            // The full tile is an independent reference for every smaller
            // tail shape. Padding tokens cannot affect an earlier row.
            let expected = run(&ordinary, 1, padded);
            let got = run(&split, parts, m);
            for (i, (a, b)) in got.iter().zip(expected).enumerate() {
                assert_eq!(f32::from_bits(*a), f32::from_bits(b), "{ty} m={m} at {i}");
            }
        }
    }
}

#[test]
fn dense_tiles_match_independent_projections_across_superblocks_and_tails() {
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(allpaka_backend::gpu::KERNELS, &CompileOptions::new())
        .unwrap();
    // Three superblocks exercise cache reloads, including the unaligned
    // second Q6_K block. Leave a tail on both grid axes and guard its store.
    use allpaka_backend::ops::f16;
    for m in [
        2u32, 3, 8, 9, 15, 16, 17, 24, 25, 32, 37, 48, 64, 65, 71, 96, 113, 128, 129, 136, 137,
        144, 145, 152, 153, 160, 161, 176, 177, 192, 193,
    ] {
        let (ni, no) = (768u32, 145u32);
        let x: Vec<f32> = (0..ni * m).map(|i| (i % 127) as f32 / 64.0 - 1.0).collect();
        let buffer =
            |p, n| device.new_buffer_with_data(p, n, MTLResourceOptions::StorageModeShared);
        let xb = buffer(x.as_ptr().cast(), (x.len() * 4) as u64);
        let hx: Vec<u16> = x.iter().copied().map(f16::scalar_from_f32).collect();
        let hxb = buffer(hx.as_ptr().cast(), (hx.len() * 2) as u64);
        for (ty, size, scales) in [
            ("q4_k", 144, &[0, 2][..]),
            ("q5_k", 176, &[0, 2][..]),
            ("q6_k", 210, &[208][..]),
            ("q2_k", 84, &[80, 82][..]),
            ("q3_k", 110, &[108][..]),
            ("q5_0", 22, &[0][..]),
            ("iq4_nl", 18, &[0][..]),
            ("q8_0", 34, &[0][..]),
        ] {
            let register = ty == "q8_0";
            let short = m <= 16;
            let offset = 32u64;
            let blocks = ni
                / if matches!(ty, "q8_0" | "iq4_nl" | "q5_0") {
                    32
                } else {
                    256
                };
            let projection = no as usize * blocks as usize * size;
            let up_offset = offset + projection as u64;
            let mut w = vec![0u8; offset as usize + 2 * projection];
            for (i, v) in w.iter_mut().enumerate() {
                *v = (i.wrapping_mul(73) + i / 59) as u8;
            }
            for (i, block) in w[offset as usize..].chunks_exact_mut(size).enumerate() {
                for &s in scales {
                    block[s..s + 2].copy_from_slice(&(0x1c00 + (i % 1024) as u16).to_le_bytes());
                }
            }
            let wb = buffer(w.as_ptr().cast(), w.len() as u64);
            let n = (no * m) as usize;
            let guard = vec![u32::MAX; n + 64];
            let dispatch = |name: &str, offset: u64, gate_up: bool, threads: u64| {
                let half_input = name.starts_with("mmllp_down_");
                let half_output =
                    name.starts_with("mmllp_product_") || name.starts_with("mmllp_geglu_product_");
                let rows = if short {
                    16
                } else if name.starts_with("mm_register_") {
                    if m <= 24 {
                        8
                    } else {
                        16
                    }
                } else if half_input || half_output {
                    64
                } else {
                    32
                };
                let f = lib.get_function(name, None).unwrap();
                let p = device.new_compute_pipeline_state_with_function(&f).unwrap();
                let y = buffer(guard.as_ptr().cast(), (guard.len() * 4) as u64);
                let cmd = queue.new_command_buffer();
                let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
                enc.set_compute_pipeline_state(&p);
                enc.set_buffer(0, Some(&wb), 0);
                enc.set_buffer(1, Some(if half_input { &hxb } else { &xb }), 0);
                enc.set_buffer(2, Some(&y), 0);
                enc.set_bytes(3, 4, (&ni as *const u32).cast());
                enc.set_bytes(4, 4, (&no as *const u32).cast());
                enc.set_bytes(5, 8, (&offset as *const u64).cast());
                enc.set_bytes(6, 4, (&m as *const u32).cast());
                let width = if gate_up {
                    enc.set_buffer(7, Some(&wb), 0);
                    enc.set_bytes(8, 8, (&up_offset as *const u64).cast());
                    if name == "short_gate_up_q4_k_wide" {
                        16
                    } else if short {
                        8
                    } else if name.starts_with("mm_register_") {
                        64
                    } else {
                        32
                    }
                } else if name == "short_pair_q5_0" {
                    8
                } else if short {
                    16
                } else {
                    64
                };
                enc.dispatch_thread_groups(
                    MTLSize::new(no.div_ceil(width) as u64, m.div_ceil(rows) as u64, 1),
                    MTLSize::new(threads, 1, 1),
                );
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
                // SAFETY: the shared allocation is initialized with guard.len()
                // words and the GPU has completed its writes.
                let data =
                    unsafe { std::slice::from_raw_parts(y.contents().cast::<u32>(), guard.len()) };
                if half_output {
                    // SAFETY: same shared buffer, two half elements per word.
                    let halves = unsafe {
                        std::slice::from_raw_parts(data.as_ptr().cast::<u16>(), 2 * data.len())
                    };
                    assert!(halves[n..].iter().all(|&v| v == u16::MAX), "{name} guard");
                    return halves[..n]
                        .iter()
                        .map(|&v| f16::to_f32(v).to_bits())
                        .collect::<Vec<_>>();
                }
                assert_eq!(&data[n..], &guard[n..], "{name} wrote beyond the last row");
                assert!(data[..n].iter().all(|&v| f32::from_bits(v).is_finite()));
                data[..n].to_vec()
            };
            let run = |name: &str, offset, fused| {
                dispatch(name, offset, fused, if short { 512 } else { 128 })
            };
            if short && ty == "q5_0" {
                // Exercise each deployed SIMD geometry, including the two-row
                // prompt kernel. Both projections must use the same reduction.
                let (mm, fused, threads) = if m == 2 {
                    ("short_pair_q5_0", "short_pair_geglu_q5_0", 128)
                } else {
                    ("short_mm_q5_0", "short_geglu_q5_0", 256)
                };
                let gate = dispatch(mm, offset, false, threads);
                let up = dispatch(mm, up_offset, false, threads);
                let a = buffer(gate.as_ptr().cast(), (n * 4) as u64);
                let b = buffer(up.as_ptr().cast(), (n * 4) as u64);
                run_activation("geglu_tanh", &device, &queue, &lib, &a, &b, no * m);
                // SAFETY: a holds n initialized shared words and the GPU has finished.
                let expected = unsafe { std::slice::from_raw_parts(a.contents().cast::<u32>(), n) };
                assert_eq!(
                    expected,
                    dispatch(fused, offset, true, threads),
                    "{fused} m={m}"
                );
            }
            // Short tiles accumulate in float. Compare fused SwiGLU
            // with two separate float projections and one activation.
            if ty == "q4_k" && m <= 8 {
                let narrow = run("short_gate_up_q4_k_prompt", offset, true);
                let wide = run("short_gate_up_q4_k_wide", offset, true);
                assert_eq!(narrow, wide, "gate/up reduction changed at m={m}");
            }
            let reference = if short { "short_mm" } else { "mmll" };
            let expected = run(&format!("{reference}_{ty}"), offset, false);
            if ty == "q8_0" && m <= 8 {
                let gate = run("short_q8_block", offset, false);
                let up = run("short_q8_block", up_offset, false);
                for (&before, &after) in expected.iter().zip(&gate) {
                    let (a, b) = (f32::from_bits(before), f32::from_bits(after));
                    assert!(
                        (a - b).abs() < 0.0001 * a.abs().max(1.0),
                        "block Q8_0 m={m} got {b} vs {a}"
                    );
                }
                for (act, kernel) in [
                    ("swiglu", "short_q8_block_swiglu"),
                    ("geglu_tanh", "short_q8_block_geglu"),
                ] {
                    let a = buffer(gate.as_ptr().cast(), (n * 4) as u64);
                    let b = buffer(up.as_ptr().cast(), (n * 4) as u64);
                    run_activation(act, &device, &queue, &lib, &a, &b, no * m);
                    // SAFETY: the shared buffer owns n words and the commands completed.
                    let product =
                        unsafe { std::slice::from_raw_parts(a.contents().cast::<u32>(), n) };
                    let actual = run(kernel, offset, true);
                    assert_eq!(product, actual, "{kernel} m={m}");
                }
            }
            let prefix = if short {
                "short"
            } else if register {
                "mm_register"
            } else {
                "mmllp"
            };
            if !short && ty != "q5_0" {
                let actual = run(&format!("{prefix}_{ty}"), offset, false);
                for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
                    assert_eq!(a, b, "{ty} mismatch at {i}");
                }
                let down = run(&format!("mmllp_down_{ty}"), offset, false);
                for (i, (a, b)) in down.iter().zip(&expected).enumerate() {
                    assert_eq!(a, b, "{ty} half input m={m} at {i}");
                }
            }
            {
                let up = run(&format!("{reference}_{ty}"), up_offset, false);
                let activate = |name| {
                    let gate_buf = buffer(expected.as_ptr().cast(), (n * 4) as u64);
                    let up_buf = buffer(up.as_ptr().cast(), (n * 4) as u64);
                    run_activation(name, &device, &queue, &lib, &gate_buf, &up_buf, no * m);
                    // SAFETY: gate_buf owns n initialized words and the command completed.
                    let products =
                        unsafe { std::slice::from_raw_parts(gate_buf.contents().cast::<u32>(), n) };
                    products.to_vec()
                };
                if !short && ty == "q5_0" {
                    let reference = activate("geglu_tanh");
                    let fused = run("mmllp_geglu_gate_up_q5_0", offset, true);
                    assert_eq!(reference, fused, "dense GeGLU {ty} m={m}");
                } else {
                    let products = activate("swiglu");
                    let fused = run(&format!("{prefix}_gate_up_{ty}"), offset, true);
                    let packed =
                        (!short).then(|| run(&format!("mmllp_product_{ty}"), offset, true));
                    for (i, (a, b)) in fused.iter().zip(&products).enumerate() {
                        assert_eq!(a, b, "{ty} fused SwiGLU m={m} at {i}");
                        if let Some(packed) = &packed {
                            let rounded = f16::to_f32(f16::scalar_from_f32(f32::from_bits(*b)));
                            assert_eq!(packed[i], rounded.to_bits(), "half product m={m} at {i}");
                        }
                    }
                }
                if short && matches!(ty, "q4_k" | "q5_0" | "q6_k" | "q8_0") {
                    let reference = activate("geglu_tanh");
                    let fused = run(&format!("short_geglu_{ty}"), offset, true);
                    assert_eq!(reference, fused, "short GeGLU {ty} m={m}");
                }
                if !short && matches!(ty, "q4_k" | "q5_0") {
                    let reference = activate("geglu_tanh");
                    let actual = run(&format!("mmllp_geglu_product_{ty}"), offset, true);
                    for (i, (a, b)) in actual.iter().zip(reference).enumerate() {
                        let rounded = f16::to_f32(f16::scalar_from_f32(f32::from_bits(b)));
                        assert_eq!(*a, rounded.to_bits(), "half GeGLU m={m} at {i}");
                    }
                }
            }
        }
    }
}

#[test]
fn grouped_tail_stores_match_conservative_barriers() {
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let source = allpaka_backend::gpu::KERNELS;
    let reference = source.replace(
        "simdgroup_barrier(mem_flags::mem_threadgroup);",
        "threadgroup_barrier(mem_flags::mem_threadgroup);",
    );
    assert_ne!(source, reference);
    let libs = [reference.as_str(), source].map(|s| {
        device
            .new_library_with_source(s, &CompileOptions::new())
            .unwrap()
    });
    // Exercise every specialization boundary, empty and strided groups
    // and the output-channel tail of the final tile.
    let mut rows = 0usize;
    let mut expert = 0;
    let groups = [0, 1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 56, 65].map(|hits| {
        let group = [expert, rows as u32, hits];
        rows += hits as usize;
        expert += 1;
        group
    });
    let ni = 768u32;
    let no = 65u32;
    let x: Vec<f32> = (0..rows * ni as usize)
        .map(|i| (i % 97) as f32 * 0.003 - 0.1)
        .collect();
    let tok: Vec<u32> = (0..rows as u32)
        .map(|i| (i * 17 + 3) % rows as u32)
        .collect();
    let buffer = |p, n| device.new_buffer_with_data(p, n, MTLResourceOptions::StorageModeShared);
    let xb = buffer(x.as_ptr().cast(), (x.len() * 4) as u64);
    let tb = buffer(
        groups.as_ptr().cast(),
        std::mem::size_of_val(&groups) as u64,
    );
    let ib = buffer(tok.as_ptr().cast(), (tok.len() * 4) as u64);
    let zero = 0u64;
    let get_mmid = |lib: &Library, name: &str, narrow: bool| {
        let consts = FunctionConstantValues::new();
        consts.set_constant_value_at_index((&narrow as *const bool).cast(), MTLDataType::Bool, 20);
        lib.get_function(name, Some(consts)).unwrap()
    };
    for (suffix, block_bytes, scales) in [
        ("q8_0", 34, vec![0]),
        ("q5_0", 22, vec![0]),
        ("iq4_nl", 18, vec![0]),
        ("q2_k", 84, vec![80, 82]),
        ("q3_k", 110, vec![108]),
        ("q4_k", 144, vec![0, 2]),
        ("q5_k", 176, vec![0, 2]),
        ("q6_k", 210, vec![208]),
    ] {
        let blocks = if matches!(suffix, "q8_0" | "q5_0" | "iq4_nl") {
            ni as usize / 32
        } else {
            ni as usize / 256
        };
        let stride = no as usize * blocks * block_bytes;
        let up_offset = (stride * groups.len()) as u64;
        let mut weights = vec![0u8; 2 * stride * groups.len()];
        for (i, v) in weights.iter_mut().enumerate() {
            *v = (i.wrapping_mul(73) + i / 127) as u8;
        }
        for b in weights.chunks_exact_mut(block_bytes) {
            for &offset in &scales {
                b[offset..offset + 2].copy_from_slice(&0x211fu16.to_le_bytes());
            }
        }
        let wb = buffer(weights.as_ptr().cast(), weights.len() as u64);
        let kernels = if matches!(suffix, "q5_0" | "iq4_nl") {
            vec![format!("mmllp_id_{suffix}")]
        } else {
            vec![
                format!("mmll_id_{suffix}"),
                format!("mmllg_id_{suffix}"),
                format!("mmlls_id_{suffix}"),
                format!("mmllpg_id_{suffix}"),
                format!("mmllps_id_{suffix}"),
                format!("mmll_id_{suffix}_bn16"),
                format!("mmllg_id_{suffix}_bn16"),
                format!("mmlls_id_{suffix}_bn16"),
                format!("mmllpg_id_{suffix}_bn16"),
                format!("mmllps_id_{suffix}_bn16"),
            ]
        };
        for narrow in [false, true] {
            for name in &kernels {
                let outputs = libs.each_ref().map(|_| {
                    device.new_buffer(
                        ((rows * no as usize + 64) * 4) as u64,
                        MTLResourceOptions::StorageModeShared,
                    )
                });
                for (lib, out) in libs.iter().zip(&outputs) {
                    let fun = get_mmid(lib, name, narrow);
                    let pipe = device
                        .new_compute_pipeline_state_with_function(&fun)
                        .unwrap();
                    // SAFETY: `out` is a StorageModeShared buffer of `(rows * no + 64) * 4` bytes,
                    // and no command buffer using `out` has been committed yet.
                    unsafe {
                        std::slice::from_raw_parts_mut(
                            out.contents().cast::<f32>(),
                            rows * no as usize + 64,
                        )
                        .fill(-12345.0);
                    }
                    let cmd = queue.new_command_buffer();
                    let enc =
                        cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
                    enc.set_compute_pipeline_state(&pipe);
                    enc.set_buffer(0, Some(&wb), 0);
                    enc.set_buffer(1, Some(&xb), 0);
                    enc.set_buffer(2, Some(out), 0);
                    enc.set_bytes(3, 4, (&ni as *const u32).cast());
                    enc.set_bytes(4, 4, (&no as *const u32).cast());
                    enc.set_bytes(5, 8, (&zero as *const u64).cast());
                    enc.set_buffer(6, Some(&tb), 0);
                    let stride = stride as u64;
                    enc.set_bytes(7, 8, (&stride as *const u64).cast());
                    enc.set_buffer(8, Some(&ib), 0);
                    enc.set_buffer(9, Some(&xb), 0);
                    enc.set_buffer(10, Some(&wb), 0);
                    enc.set_bytes(11, 8, (&zero as *const u64).cast());
                    enc.set_bytes(12, 4, (&ni as *const u32).cast());
                    for _ in 0..8 {
                        enc.dispatch_thread_groups(
                            MTLSize::new(2, 1, groups.len() as u64),
                            MTLSize::new(128, 1, 1),
                        );
                    }
                    enc.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                    assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed, "{name}");
                }
                // SAFETY: Both `outputs` are settled StorageModeShared buffers of `rows * no + 64` f32s.
                let output = |i: usize| unsafe {
                    std::slice::from_raw_parts(
                        outputs[i].contents().cast::<f32>(),
                        rows * no as usize + 64,
                    )
                };
                let (reference, actual) = (output(0), output(1));
                if suffix == "iq4_nl" {
                    use allpaka_backend::ops::f16;
                    use allpaka_dtype::{dequant::dequant, GgmlType};
                    let half = |v| f16::to_f32(f16::scalar_from_f32(v));
                    for &[expert, first, hits] in &groups {
                        if hits == 0 {
                            continue;
                        }
                        let row = (first + hits - 1) as usize;
                        let src = row * ni as usize;
                        for col in [0, no as usize - 1] {
                            let at = expert as usize * stride + col * blocks * block_bytes;
                            let w = dequant(
                                GgmlType::Iq4Nl,
                                &weights[at..at + blocks * block_bytes],
                                ni as usize,
                            )
                            .unwrap();
                            let expected: f32 = w
                                .into_iter()
                                .zip(&x[src..])
                                .map(|(a, &v)| half(a) * half(v))
                                .sum();
                            let got = actual[row * no as usize + col];
                            assert!(
                                (got - expected).abs() < 1e-3 + 1e-4 * expected.abs(),
                                "{name} expert {expert} col {col}: {got} vs {expected}"
                            );
                        }
                    }
                }
                for (i, (&a, &b)) in reference.iter().zip(actual).enumerate() {
                    assert!(
                        a.is_finite() && b.is_finite() && a.to_bits() == b.to_bits(),
                        "{name} (narrow={narrow})[{i}]: {a} != {b}"
                    );
                    if i >= rows * no as usize {
                        assert_eq!(b, -12345.0, "{name} wrote beyond output");
                    } else {
                        assert_ne!(b, -12345.0, "{name} missed output {i}");
                    }
                }
            }

            // Compare the adaptive tile with the independent 16-row kernels.
            let mut bn16_pairs = if matches!(suffix, "q5_0" | "iq4_nl") {
                vec![(
                    format!("mmllp_id_{suffix}"),
                    format!("mmll_id_{suffix}_bn16"),
                )]
            } else {
                vec![
                    (
                        format!("mmll_id_{suffix}"),
                        format!("mmll_id_{suffix}_bn16"),
                    ),
                    (
                        format!("mmllg_id_{suffix}"),
                        format!("mmllg_id_{suffix}_bn16"),
                    ),
                    (
                        format!("mmlls_id_{suffix}"),
                        format!("mmlls_id_{suffix}_bn16"),
                    ),
                    (
                        format!("mmllpg_id_{suffix}"),
                        format!("mmllpg_id_{suffix}_bn16"),
                    ),
                    (
                        format!("mmllps_id_{suffix}"),
                        format!("mmllps_id_{suffix}_bn16"),
                    ),
                ]
            };
            if !matches!(suffix, "q5_0" | "iq4_nl" | "q2_k") {
                bn16_pairs.push((
                    format!("mmllp_id_{suffix}"),
                    format!("mmll_id_{suffix}_bn16"),
                ));
            }
            let run = |kname: &str, offset: u64, tile: u32| {
                let out = device.new_buffer(
                    ((rows * no as usize + 64) * 4) as u64,
                    MTLResourceOptions::StorageModeShared,
                );
                // SAFETY: `out` is newly allocated and not yet queued on any command buffer.
                unsafe {
                    std::slice::from_raw_parts_mut(
                        out.contents().cast::<f32>(),
                        rows * no as usize + 64,
                    )
                    .fill(-12345.0);
                }
                let fun = get_mmid(&libs[1], kname, narrow);
                let pipe = device
                    .new_compute_pipeline_state_with_function(&fun)
                    .unwrap();
                let cmd = queue.new_command_buffer();
                let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
                enc.set_compute_pipeline_state(&pipe);
                enc.set_buffer(0, Some(&wb), 0);
                enc.set_buffer(1, Some(&xb), 0);
                enc.set_buffer(2, Some(&out), 0);
                enc.set_bytes(3, 4, (&ni as *const u32).cast());
                enc.set_bytes(4, 4, (&no as *const u32).cast());
                enc.set_bytes(5, 8, (&offset as *const u64).cast());
                enc.set_buffer(6, Some(&tb), 0);
                let stride = stride as u64;
                enc.set_bytes(7, 8, (&stride as *const u64).cast());
                enc.set_buffer(8, Some(&ib), 0);
                enc.set_buffer(9, Some(&xb), 0);
                enc.set_buffer(10, Some(&wb), 0);
                enc.set_bytes(11, 8, (&up_offset as *const u64).cast());
                enc.set_bytes(12, 4, (&ni as *const u32).cast());
                enc.dispatch_thread_groups(
                    MTLSize::new(u64::from(no.div_ceil(tile)), 2, groups.len() as u64),
                    MTLSize::new(128, 1, 1),
                );
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed, "{kname}");
                out
            };
            let compare = |label: &str, actual: &BufferRef, expected: &BufferRef| {
                // SAFETY: both commands completed and each output includes 64 guard words.
                let words = rows * no as usize + 64;
                // SAFETY: `actual` is a completed shared buffer of at least
                // `words` f32 values.
                let a =
                    unsafe { std::slice::from_raw_parts(actual.contents().cast::<f32>(), words) };
                // SAFETY: `expected` is a completed shared buffer of at least
                // `words` f32 values.
                let b =
                    unsafe { std::slice::from_raw_parts(expected.contents().cast::<f32>(), words) };
                for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
                    assert!(
                        x.is_finite() && x.to_bits() == y.to_bits(),
                        "{label} (narrow={narrow})[{i}]: {x} != {y}"
                    );
                    if i >= words - 64 {
                        assert_eq!(x, -12345.0, "{label} overran output at {i}");
                    } else {
                        assert_ne!(x, -12345.0, "{label} missed output {i}");
                    }
                }
            };
            for (k32, k16) in &bn16_pairs {
                compare(k32, &run(k32, zero, 64), &run(k16, zero, 64));
            }
            if matches!(suffix, "q2_k" | "q4_k") {
                // Distinct matrices and a permuted gather. Compare every product,
                // including the last neuron and the third tile of a hot expert.
                let separate = format!("mmllg_id_{suffix}_bn16");
                let gate = run(&separate, zero, 64);
                let up = run(&separate, up_offset, 64);
                run_activation(
                    "swiglu",
                    &device,
                    &queue,
                    &libs[1],
                    &gate,
                    &up,
                    rows as u32 * no,
                );
                let fused = format!("mmllp_gate_up_id_{suffix}");
                compare(&fused, &run(&fused, zero, 32), &gate);
            }
        }
    }
}

#[test]
fn fused_qkv_kernels_match_separate_dispatches() {
    #[repr(C)]
    struct MmQkvArgs {
        n_in: u32,
        n_q: u32,
        n_k: u32,
        n_v: u32,
        wq_off: u64,
        wk_off: u64,
        wv_off: u64,
        q_off: u64,
        k_off: u64,
        v_off: u64,
        m: u32,
        pad: u32,
    }

    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(allpaka_backend::gpu::KERNELS, &CompileOptions::new())
        .unwrap();

    let ni = 256u32;
    let n_q = 128u32;
    let n_k = 64u32;
    let n_v = 64u32;
    let m = 45u32; // exercises both full 32-row tile and 13-row tail tile
    let x: Vec<f32> = (0..(m * ni) as usize)
        .map(|i| (i % 89) as f32 * 0.004 - 0.15)
        .collect();
    let buffer = |p, n| device.new_buffer_with_data(p, n, MTLResourceOptions::StorageModeShared);
    let xb = buffer(x.as_ptr().cast(), (x.len() * 4) as u64);

    for (single_name, qkv_name, block_bytes, blocks, scales) in [
        ("mmll_q8_0", "mmll_qkv_q8_0", 34usize, 8usize, vec![0usize]),
        ("mmllp_q8_0", "mmllp_qkv_q8_0", 34, 8, vec![0]),
        ("mmllp_q8_0", "mm_register_qkv_q8_0", 34, 8, vec![0]),
        ("mmll_q2_k", "mmll_qkv_q2_k", 84, 1, vec![80, 82]),
        ("mmll_q2_k", "mmllp_qkv_q2_k", 84, 1, vec![80, 82]),
        ("mmllp_q2_k", "mmllp_qkv_q2_k", 84, 1, vec![80, 82]),
        ("mmll_q3_k", "mmll_qkv_q3_k", 110, 1, vec![108]),
        ("mmll_q3_k", "mmllp_qkv_q3_k", 110, 1, vec![108]),
        ("mmllp_q3_k", "mmllp_qkv_q3_k", 110, 1, vec![108]),
        ("mmll_q4_k", "mmll_qkv_q4_k", 144, 1, vec![0, 2]),
        ("mmllp_q4_k", "mmllp_qkv_q4_k", 144, 1, vec![0, 2]),
        ("mmll_q5_k", "mmll_qkv_q5_k", 176, 1, vec![0, 2]),
        ("mmll_q5_k", "mmllp_qkv_q5_k", 176, 1, vec![0, 2]),
        ("mmllp_q5_k", "mmllp_qkv_q5_k", 176, 1, vec![0, 2]),
        ("mmll_q6_k", "mmll_qkv_q6_k", 210, 1, vec![208]),
        ("mmll_q6_k", "mmllp_qkv_q6_k", 210, 1, vec![208]),
        ("mmllp_q6_k", "mmllp_qkv_q6_k", 210, 1, vec![208]),
    ] {
        let total_cols = (n_q + n_k + n_v) as usize;
        let row_bytes = blocks * block_bytes;
        let mut weights = vec![0u8; total_cols * row_bytes];
        for (i, v) in weights.iter_mut().enumerate() {
            *v = (i.wrapping_mul(59) + i / 97) as u8;
        }
        for b in weights.chunks_exact_mut(block_bytes) {
            for &offset in &scales {
                b[offset..offset + 2].copy_from_slice(&0x211fu16.to_le_bytes());
            }
        }
        let wb = buffer(weights.as_ptr().cast(), weights.len() as u64);
        let wq_off = 0u64;
        let wk_off = (n_q as usize * row_bytes) as u64;
        let wv_off = ((n_q + n_k) as usize * row_bytes) as u64;

        let q_elems = (m * n_q) as usize;
        let k_elems = (m * n_k) as usize;
        let v_elems = (m * n_v) as usize;
        let total_out = q_elems + k_elems + v_elems;

        let ref_out = device.new_buffer(
            (total_out * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let fused_out = device.new_buffer(
            (total_out * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        let f_single = lib.get_function(single_name, None).unwrap();
        let p_single = device
            .new_compute_pipeline_state_with_function(&f_single)
            .unwrap();
        let f_qkv = lib.get_function(qkv_name, None).unwrap();
        let p_qkv = device
            .new_compute_pipeline_state_with_function(&f_qkv)
            .unwrap();

        let cmd = queue.new_command_buffer();
        let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
        for (n_out, w_off, y_off) in [
            (n_q, wq_off, 0u64),
            (n_k, wk_off, (q_elems * 4) as u64),
            (n_v, wv_off, ((q_elems + k_elems) * 4) as u64),
        ] {
            enc.set_compute_pipeline_state(&p_single);
            enc.set_buffer(0, Some(&wb), 0);
            enc.set_buffer(1, Some(&xb), 0);
            enc.set_buffer(2, Some(&ref_out), y_off);
            enc.set_bytes(3, 4, (&ni as *const u32).cast());
            enc.set_bytes(4, 4, (&n_out as *const u32).cast());
            enc.set_bytes(5, 8, (&w_off as *const u64).cast());
            enc.set_bytes(6, 4, (&m as *const u32).cast());
            enc.dispatch_thread_groups(
                MTLSize::new((n_out as u64).div_ceil(64), (m as u64).div_ceil(32), 1),
                MTLSize::new(128, 1, 1),
            );
        }

        let args = MmQkvArgs {
            n_in: ni,
            n_q,
            n_k,
            n_v,
            wq_off,
            wk_off,
            wv_off,
            q_off: 0,
            k_off: (q_elems * 4) as u64,
            v_off: ((q_elems + k_elems) * 4) as u64,
            m,
            pad: 0,
        };
        enc.set_compute_pipeline_state(&p_qkv);
        enc.set_buffer(0, Some(&wb), 0);
        enc.set_buffer(1, Some(&wb), 0);
        enc.set_buffer(2, Some(&wb), 0);
        enc.set_buffer(3, Some(&xb), 0);
        enc.set_buffer(4, Some(&fused_out), 0);
        enc.set_bytes(
            5,
            std::mem::size_of::<MmQkvArgs>() as u64,
            (&args as *const MmQkvArgs).cast(),
        );
        enc.dispatch_thread_groups(
            MTLSize::new(
                ((n_q + n_k + n_v) as u64).div_ceil(64),
                (m as u64).div_ceil(if qkv_name.starts_with("mm_register_") {
                    16
                } else {
                    32
                }),
                1,
            ),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        assert_eq!(
            cmd.status(),
            MTLCommandBufferStatus::Completed,
            "{qkv_name}"
        );

        // SAFETY: `ref_out` and `fused_out` are StorageModeShared buffers allocated above with room
        // for exactly `total_out` f32s; `contents()` is page-aligned, so the cast is aligned. The
        // command buffer that wrote them has finished (`wait_until_completed`) and nothing else is
        // queued, so the host reads settled memory; the slices borrow buffers that stay alive for
        // the rest of the scope.
        let s_ref =
            unsafe { std::slice::from_raw_parts(ref_out.contents().cast::<f32>(), total_out) };
        // SAFETY: as for `s_ref` above.
        let s_fused =
            unsafe { std::slice::from_raw_parts(fused_out.contents().cast::<f32>(), total_out) };
        for (i, (&a, &b)) in s_ref.iter().zip(s_fused).enumerate() {
            assert!(
                a.is_finite() && b.is_finite() && a.to_bits() == b.to_bits(),
                "{qkv_name}[{i}]: {b} != {a}"
            );
        }
    }
}

/// Mixed-format fused QKV: q/k on Q4_K, v on Q6_K (Qwen3-8B's odd layers).
/// Bit-exact against three separate pipelined single-matrix dispatches.
#[test]
fn fused_qkv_mixed_q4k_q6k_matches_separate() {
    #[repr(C)]
    struct MmQkvArgs {
        n_in: u32,
        n_q: u32,
        n_k: u32,
        n_v: u32,
        wq_off: u64,
        wk_off: u64,
        wv_off: u64,
        q_off: u64,
        k_off: u64,
        v_off: u64,
        m: u32,
        pad: u32,
    }

    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(allpaka_backend::gpu::KERNELS, &CompileOptions::new())
        .unwrap();

    let ni = 256u32;
    let n_q = 128u32;
    let n_k = 64u32;
    let n_v = 64u32;
    let m = 45u32; // full 32-row tile + 13-row tail
    let x: Vec<f32> = (0..(m * ni) as usize)
        .map(|i| (i % 89) as f32 * 0.004 - 0.15)
        .collect();
    let buffer = |p, n| device.new_buffer_with_data(p, n, MTLResourceOptions::StorageModeShared);
    let xb = buffer(x.as_ptr().cast(), (x.len() * 4) as u64);

    // One 256-value block per row: q4_k rows are 144 B, q6_k rows 210 B.
    let qk_bytes = 144usize;
    let v_bytes = 210usize;
    let wq_off = 0u64;
    let wk_off = n_q as u64 * qk_bytes as u64;
    let wv_off = wk_off + n_k as u64 * qk_bytes as u64;
    let total_w = wv_off as usize + n_v as usize * v_bytes;
    let mut weights = vec![0u8; total_w];
    for (i, v) in weights.iter_mut().enumerate() {
        *v = (i.wrapping_mul(59) + i / 97) as u8;
    }
    // Sane f16 scales so the outputs stay finite: d/dmin at 0/2 in q4_k,
    // d at 208 in q6_k.
    for r in 0..(n_q + n_k) as usize {
        let b = wq_off as usize + r * qk_bytes;
        weights[b..b + 2].copy_from_slice(&0x211fu16.to_le_bytes());
        weights[b + 2..b + 4].copy_from_slice(&0x211fu16.to_le_bytes());
    }
    for r in 0..n_v as usize {
        let b = wv_off as usize + r * v_bytes;
        weights[b + 208..b + 210].copy_from_slice(&0x211fu16.to_le_bytes());
    }
    let wb = buffer(weights.as_ptr().cast(), weights.len() as u64);

    let q_elems = (m * n_q) as usize;
    let k_elems = (m * n_k) as usize;
    let v_elems = (m * n_v) as usize;
    let total_out = q_elems + k_elems + v_elems;
    let ref_out = device.new_buffer(
        (total_out * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let fused_out = device.new_buffer(
        (total_out * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );

    let cmd = queue.new_command_buffer();
    let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
    for (name, n_out, w_off, y_off) in [
        ("mmllp_q4_k", n_q, wq_off, 0u64),
        ("mmllp_q4_k", n_k, wk_off, (q_elems * 4) as u64),
        ("mmllp_q6_k", n_v, wv_off, ((q_elems + k_elems) * 4) as u64),
    ] {
        let f = lib.get_function(name, None).unwrap();
        let p = device.new_compute_pipeline_state_with_function(&f).unwrap();
        enc.set_compute_pipeline_state(&p);
        enc.set_buffer(0, Some(&wb), 0);
        enc.set_buffer(1, Some(&xb), 0);
        enc.set_buffer(2, Some(&ref_out), y_off);
        enc.set_bytes(3, 4, (&ni as *const u32).cast());
        enc.set_bytes(4, 4, (&n_out as *const u32).cast());
        enc.set_bytes(5, 8, (&w_off as *const u64).cast());
        enc.set_bytes(6, 4, (&m as *const u32).cast());
        enc.dispatch_thread_groups(
            MTLSize::new((n_out as u64).div_ceil(64), (m as u64).div_ceil(32), 1),
            MTLSize::new(128, 1, 1),
        );
    }

    let args = MmQkvArgs {
        n_in: ni,
        n_q,
        n_k,
        n_v,
        wq_off,
        wk_off,
        wv_off,
        q_off: 0,
        k_off: (q_elems * 4) as u64,
        v_off: ((q_elems + k_elems) * 4) as u64,
        m,
        pad: 0,
    };
    let f_mixed = lib.get_function("mmllp_qkv_q4k_q6k", None).unwrap();
    let p_mixed = device
        .new_compute_pipeline_state_with_function(&f_mixed)
        .unwrap();
    enc.set_compute_pipeline_state(&p_mixed);
    enc.set_buffer(0, Some(&wb), 0);
    enc.set_buffer(1, Some(&wb), 0);
    enc.set_buffer(2, Some(&wb), 0);
    enc.set_buffer(3, Some(&xb), 0);
    enc.set_buffer(4, Some(&fused_out), 0);
    enc.set_bytes(
        5,
        std::mem::size_of::<MmQkvArgs>() as u64,
        (&args as *const MmQkvArgs).cast(),
    );
    enc.dispatch_thread_groups(
        MTLSize::new(
            ((n_q + n_k + n_v) as u64).div_ceil(64),
            (m as u64).div_ceil(32),
            1,
        ),
        MTLSize::new(128, 1, 1),
    );
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();
    assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);

    // SAFETY: `ref_out` and `fused_out` are StorageModeShared buffers allocated above with room for
    // exactly `total_out` f32s; `contents()` is page-aligned, so the cast is aligned. The command
    // buffer that wrote them has finished (`wait_until_completed`) and nothing else is queued, so
    // the host reads settled memory; the slices borrow buffers that stay alive for the rest of the
    // scope.
    let s_ref = unsafe { std::slice::from_raw_parts(ref_out.contents().cast::<f32>(), total_out) };
    // SAFETY: as for `s_ref` above.
    let s_fused =
        unsafe { std::slice::from_raw_parts(fused_out.contents().cast::<f32>(), total_out) };
    for (i, (&a, &b)) in s_ref.iter().zip(s_fused).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && a.to_bits() == b.to_bits(),
            "mmllp_qkv_q4k_q6k[{i}]: {b} != {a}"
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RouteParams {
    m: u32,
    n_expert: u32,
    n_used: u32,
    norm: u32,
    has_bias: u32,
    sigmoid: u32,
    shared: u32,
    scale: f32,
    total_rows: u32,
    tile_bound: u32,
    tile_w: u32,
}

#[test]
fn shared_gate_scales_only_the_last_hit_before_the_residual() {
    let Some(device) = Device::system_default() else {
        return;
    };
    let lib = device
        .new_library_with_source(allpaka_backend::gpu::KERNELS, &CompileOptions::new())
        .unwrap();
    let queue = device.new_command_queue();
    let buffer = |values: &[f32]| {
        device.new_buffer_with_data(
            values.as_ptr().cast(),
            std::mem::size_of_val(values) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    // Two routed experts plus a shared one. Token order and flat expert
    // order differ, and a non-gated shared expert retains its CSR weight.
    let offsets = [0u32, 3, 6];
    let rows = [2u32, 0, 4, 1, 3, 5];
    let weights = [0.25f32, 0.75, 1., 0.625, 0.375, 1.];
    let logits = [-1.25f32, 1.5];
    for name in ["combine_rows", "combine_rows_resnorm"] {
        let f = lib.get_function(name, None).unwrap();
        let pipeline = device.new_compute_pipeline_state_with_function(&f).unwrap();
        for hidden in [257u32, 2048] {
            let n = hidden as usize;
            let flat: Vec<f32> = (0..6 * n)
                .map(|i| ((i * 71 % 257) as f32 - 128.) / 256.)
                .collect();
            let down = buffer(&flat);
            let norm = buffer(&vec![1.; n]);
            let normalized = buffer(&vec![0.; 2 * n]);
            for gated in [0u32, 1] {
                let residual = buffer(&vec![0.25; 2 * n]);
                let cmd = queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&pipeline);
                enc.set_buffer(0, Some(&residual), 0);
                enc.set_buffer(1, Some(&down), 0);
                enc.set_bytes(2, 12, offsets.as_ptr().cast());
                enc.set_bytes(3, 24, rows.as_ptr().cast());
                enc.set_bytes(4, 24, weights.as_ptr().cast());
                enc.set_bytes(5, 4, (&hidden as *const u32).cast());
                if name == "combine_rows_resnorm" {
                    let eps = 1e-6f32;
                    enc.set_buffer(6, Some(&normalized), 0);
                    enc.set_buffer(7, Some(&norm), 0);
                    enc.set_bytes(8, 4, (&eps as *const f32).cast());
                }
                enc.set_bytes(9, 8, logits.as_ptr().cast());
                enc.set_bytes(10, 4, (&gated as *const u32).cast());
                enc.dispatch_thread_groups(MTLSize::new(2, 1, 1), MTLSize::new(256, 1, 1));
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
                // SAFETY: the command completed and the buffer owns 2*n shared floats.
                let result =
                    unsafe { std::slice::from_raw_parts(residual.contents().cast::<f32>(), 2 * n) };
                for (t, &logit) in logits.iter().enumerate() {
                    let sw = if gated == 0 {
                        1.
                    } else {
                        1. / (1. + (-logit).exp())
                    };
                    for i in 0..n {
                        let j = 3 * t;
                        let value = |hit: usize| flat[rows[hit] as usize * n + i];
                        let routed = weights[j] * value(j) + weights[j + 1] * value(j + 1);
                        let expected = (routed + sw * value(j + 2)) + 0.25;
                        assert!(
                            (result[t * n + i] - expected).abs() < 2e-7,
                            "{name} width {n}, gated {gated}, token {t}, channel {i}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn decode_combine_resnorm_adds_experts_once_to_the_post_attention_residual() {
    let Some(device) = Device::system_default() else {
        return;
    };
    let lib = device
        .new_library_with_source(allpaka_backend::gpu::KERNELS, &CompileOptions::new())
        .unwrap();
    let f = lib.get_function("combine_resnorm", None).unwrap();
    let pipeline = device.new_compute_pipeline_state_with_function(&f).unwrap();
    let queue = device.new_command_queue();
    let buffer = |values: &[f32]| {
        device.new_buffer_with_data(
            values.as_ptr().cast(),
            std::mem::size_of_val(values) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    let hidden = 1027u32;
    let n = hidden as usize;
    let eps = 1e-6f32;
    let weights = [0.25f32, 0.75, -1.25];
    let slots = weights.len() as u32;
    let flat: Vec<f32> = (0..weights.len() * n)
        .map(|i| ((i * 71 % 257) as f32 - 128.) / 256.)
        .collect();
    let down = buffer(&flat);
    let norm = buffer(&vec![1.125; n]);
    // The FFN norm has already consumed this projection. Leaving a nonzero
    // value bound here catches reuse of the old attention delta.
    let stale = buffer(&vec![0.125; n]);
    for mode in [0u32, 1, 2] {
        let residual = buffer(&vec![0.25; n]);
        let normalized = buffer(&vec![0.; n]);
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pipeline);
        enc.set_buffer(0, Some(&residual), 0);
        enc.set_buffer(1, Some(&stale), 0);
        enc.set_buffer(2, Some(&normalized), 0);
        enc.set_buffer(3, Some(&norm), 0);
        enc.set_bytes(4, 4, (&hidden as *const u32).cast());
        enc.set_bytes(5, 4, (&eps as *const f32).cast());
        enc.set_buffer(6, Some(&down), 0);
        enc.set_bytes(7, 12, weights.as_ptr().cast());
        enc.set_bytes(8, 4, (&slots as *const u32).cast());
        enc.set_bytes(9, 4, (&mode as *const u32).cast());
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
        let last = match mode {
            0 => weights[2],
            1 => 1. / (1. + (-weights[2]).exp()),
            _ => 1.,
        };
        let expected: Vec<f32> = (0..n)
            .map(|i| {
                0.25 + weights[0] * flat[i] + weights[1] * flat[n + i] + last * flat[2 * n + i]
            })
            .collect();
        let rms = (expected.iter().map(|x| x * x).sum::<f32>() / hidden as f32 + eps).sqrt();
        for (buf, scale) in [(&residual, 1.), (&normalized, 1.125 / rms)] {
            // SAFETY: the command completed and each buffer owns n shared floats.
            let got = unsafe { std::slice::from_raw_parts(buf.contents().cast::<f32>(), n) };
            for (i, (&a, &b)) in got.iter().zip(&expected).enumerate() {
                assert!((a - b * scale).abs() < 1e-5, "mode {mode}, channel {i}");
            }
        }
    }
}

#[test]
fn route_fused_matches_three_stage_router() {
    // Token tails, partial SIMD groups, rank ties, bias, both activations
    // and both normalization modes. Include the largest fused router.
    check_route(480, 128, 8, true, false, false);
    check_route(259, 256, 8, true, true, true);
    check_route(33, 65, 3, true, true, false);
    check_route(5, 17, 1, false, false, false);
    check_route(1, 8, 8, false, true, true);
}

fn check_route(m: u32, n_expert: u32, n_used: u32, norm: bool, has_bias: bool, sigmoid: bool) {
    let Some(device) = Device::system_default() else {
        return;
    };
    let lib = device
        .new_library_with_source(allpaka_backend::gpu::KERNELS, &CompileOptions::new())
        .expect("KERNELS failed to compile");
    let queue = device.new_command_queue();

    let pipeline = |name: &str| {
        let f = lib.get_function(name, None).unwrap();
        device.new_compute_pipeline_state_with_function(&f).unwrap()
    };
    let buf = |data: &[f32]| {
        device.new_buffer_with_data(
            data.as_ptr().cast(),
            (data.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    let zbuf = |bytes: u64| {
        let b = device.new_buffer(bytes, MTLResourceOptions::StorageModeShared);
        // SAFETY: `b` was just allocated with exactly `bytes` bytes of shared storage and has not
        // been handed to any command buffer, so zeroing `bytes` bytes through `contents()` is in
        // bounds and unobserved by the GPU.
        unsafe { std::ptr::write_bytes(b.contents().cast::<u8>(), 0, bytes as usize) };
        b
    };

    let p_pick = pipeline("route_pick");
    let p_scan = pipeline("route_scan");
    let p_scat = pipeline("route_scatter");
    let p_select = pipeline("route_select");
    let p_fused = pipeline("route_fused");
    let shared = 1u32;
    let total_rows = m * n_used;
    let stride = n_used + shared;
    let hit_len = (m * stride) as usize;

    let mut logits = vec![0.0f32; (m * n_expert) as usize];
    for (i, v) in logits.iter_mut().enumerate() {
        *v = (((i * 73 + 19) % 997) as f32 - 498.0) * 0.01;
    }
    logits[..n_expert as usize].fill(-0.5);
    let bias: Vec<_> = (0..n_expert).map(|e| (e % 5) as f32 * 0.01).collect();
    let params = RouteParams {
        m,
        n_expert,
        n_used,
        norm: u32::from(norm),
        has_bias: u32::from(has_bias),
        sigmoid: u32::from(sigmoid),
        shared,
        scale: 1.0,
        total_rows,
        tile_bound: n_expert + total_rows / 32,
        tile_w: 32,
    };

    let lg_b = buf(&logits);
    let bias_b = buf(&bias);

    let counts_a = zbuf((n_expert * 4) as u64);
    let counters_a = zbuf((n_expert * 4) as u64);
    let picks_a = zbuf((total_rows * 4) as u64);
    let pickw_a = zbuf((total_rows * 4) as u64);
    let table_a = zbuf((n_expert * 12) as u64);
    let tok_a = zbuf((total_rows * 4) as u64);
    let hit_row_a = zbuf((hit_len * 4) as u64);
    let hit_w_a = zbuf((hit_len * 4) as u64);
    let tok_off_a = zbuf(((m + 1) * 4) as u64);

    let picks_b = zbuf((total_rows * 4) as u64);
    let pickw_b = zbuf((total_rows * 4) as u64);
    let table_b = zbuf((n_expert * 12) as u64);
    let tok_b = zbuf((total_rows * 4) as u64);
    let hit_row_b = zbuf((hit_len * 4) as u64);
    let hit_w_b = zbuf((hit_len * 4) as u64);
    let tok_off_b = zbuf(((m + 1) * 4) as u64);
    let tiles_b = zbuf(((n_expert + total_rows / 32) * 12) as u64);

    let psz = std::mem::size_of::<RouteParams>() as u64;
    let pp = (&params as *const RouteParams).cast();
    let tgs = (m as u64).div_ceil(256);

    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();

    enc.set_compute_pipeline_state(&p_pick);
    enc.set_buffer(0, Some(&lg_b), 0);
    enc.set_buffer(1, Some(&bias_b), 0);
    enc.set_buffer(2, Some(&counts_a), 0);
    enc.set_buffer(3, Some(&picks_a), 0);
    enc.set_buffer(4, Some(&pickw_a), 0);
    enc.set_bytes(5, psz, pp);
    enc.dispatch_thread_groups(
        MTLSize::new(u64::from(m.div_ceil(8)), 1, 1),
        MTLSize::new(256, 1, 1),
    );
    enc.memory_barrier_with_resources(&[&counts_a, &picks_a, &pickw_a]);

    enc.set_compute_pipeline_state(&p_scan);
    enc.set_buffer(0, Some(&counts_a), 0);
    enc.set_buffer(1, Some(&table_a), 0);
    enc.set_buffer(2, Some(&counters_a), 0);
    enc.set_bytes(3, 4, (&n_expert as *const u32).cast());
    enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(32, 1, 1));
    enc.memory_barrier_with_resources(&[&table_a, &counters_a]);

    enc.set_compute_pipeline_state(&p_scat);
    enc.set_buffer(0, Some(&picks_a), 0);
    enc.set_buffer(1, Some(&pickw_a), 0);
    enc.set_buffer(2, Some(&table_a), 0);
    enc.set_buffer(3, Some(&counters_a), 0);
    enc.set_buffer(4, Some(&tok_a), 0);
    enc.set_buffer(5, Some(&hit_row_a), 0);
    enc.set_buffer(6, Some(&hit_w_a), 0);
    enc.set_buffer(7, Some(&tok_off_a), 0);
    enc.set_bytes(8, psz, pp);
    enc.dispatch_thread_groups(MTLSize::new(tgs, 1, 1), MTLSize::new(256, 1, 1));

    enc.set_compute_pipeline_state(&p_select);
    enc.set_buffer(0, Some(&lg_b), 0);
    enc.set_buffer(1, Some(&bias_b), 0);
    enc.set_buffer(2, Some(&picks_b), 0);
    enc.set_buffer(3, Some(&pickw_b), 0);
    enc.set_bytes(9, psz, pp);
    enc.dispatch_thread_groups(
        MTLSize::new(u64::from(m.div_ceil(4)), 1, 1),
        MTLSize::new(128, 1, 1),
    );
    enc.set_compute_pipeline_state(&p_fused);
    enc.set_buffer(4, Some(&table_b), 0);
    enc.set_buffer(5, Some(&tok_b), 0);
    enc.set_buffer(6, Some(&hit_row_b), 0);
    enc.set_buffer(7, Some(&hit_w_b), 0);
    enc.set_buffer(8, Some(&tok_off_b), 0);
    enc.set_buffer(10, Some(&tiles_b), 0);
    enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));

    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();
    assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);

    // SAFETY: `table_a` and `table_b` are StorageModeShared buffers allocated above with room for
    // exactly `n_expert` `[u32; 3]` entries (`n_expert * 12` bytes) values; `contents()` is page-
    // aligned, so the cast is aligned. The command buffer that wrote them has finished
    // (`wait_until_completed`) and nothing else is queued, so the host reads settled memory; the
    // slices borrow buffers that stay alive for the rest of the scope.
    let tab_a = unsafe {
        std::slice::from_raw_parts(table_a.contents().cast::<[u32; 3]>(), n_expert as usize)
    };
    // SAFETY: as for `tab_a` above.
    let tab_b = unsafe {
        std::slice::from_raw_parts(table_b.contents().cast::<[u32; 3]>(), n_expert as usize)
    };
    assert_eq!(tab_a, tab_b, "group tables differ");
    // SAFETY: Both shared buffers contain total_rows u32s. The command
    // buffer has completed and both allocations remain alive.
    let (ids_a, ids_b) = unsafe {
        (
            std::slice::from_raw_parts(picks_a.contents().cast::<u32>(), total_rows as usize),
            std::slice::from_raw_parts(picks_b.contents().cast::<u32>(), total_rows as usize),
        )
    };
    assert_eq!(ids_a, ids_b, "expert ranks differ");

    // SAFETY: `tok_off_a` and `tok_off_b` are StorageModeShared buffers allocated above with room
    // for exactly `m + 1` u32s; `contents()` is page-aligned, so the cast is aligned. The command
    // buffer that wrote them has finished (`wait_until_completed`) and nothing else is queued, so
    // the host reads settled memory; the slices borrow buffers that stay alive for the rest of the
    // scope.
    let off_a =
        unsafe { std::slice::from_raw_parts(tok_off_a.contents().cast::<u32>(), (m + 1) as usize) };
    // SAFETY: as for `off_a` above.
    let off_b =
        unsafe { std::slice::from_raw_parts(tok_off_b.contents().cast::<u32>(), (m + 1) as usize) };
    assert_eq!(off_a, off_b, "tok_off differs");

    // SAFETY: `hit_w_a` and `hit_w_b` are StorageModeShared buffers allocated above with room for
    // exactly `hit_len` f32s; `contents()` is page-aligned, so the cast is aligned. The command
    // buffer that wrote them has finished (`wait_until_completed`) and nothing else is queued, so
    // the host reads settled memory; the slices borrow buffers that stay alive for the rest of the
    // scope.
    let hw_a = unsafe { std::slice::from_raw_parts(hit_w_a.contents().cast::<f32>(), hit_len) };
    // SAFETY: as for `hw_a` above.
    let hw_b = unsafe { std::slice::from_raw_parts(hit_w_b.contents().cast::<f32>(), hit_len) };
    for (i, (&a, &b)) in hw_a.iter().zip(hw_b).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "hit_w[{i}] differs");
    }
    // Both dispatch paths use the SIMD selector. Independently verify
    // the ranks and unbiased probabilities with a scalar f64 softmax.
    for (token, row) in logits.chunks_exact(n_expert as usize).enumerate() {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probabilities: Vec<_> = row
            .iter()
            .map(|&v| {
                if sigmoid {
                    1.0 / (1.0 + (-f64::from(v)).exp())
                } else {
                    (f64::from(v) - f64::from(max)).exp()
                }
            })
            .collect();
        if !sigmoid {
            let denominator: f64 = probabilities.iter().sum();
            for v in &mut probabilities {
                *v /= denominator;
            }
        }
        let score = |e: usize| probabilities[e] + if has_bias { f64::from(bias[e]) } else { 0.0 };
        let mut experts: Vec<_> = (0..n_expert as usize).collect();
        experts.sort_by(|&a, &b| score(b).total_cmp(&score(a)));
        experts.truncate(n_used as usize);
        let norm_factor = if norm {
            experts.iter().map(|&e| probabilities[e]).sum()
        } else {
            1.0
        };
        for (rank, &e) in experts.iter().enumerate() {
            assert_eq!(
                ids_b[token * n_used as usize + rank],
                e as u32,
                "token {token} rank {rank}"
            );
            let actual = f64::from(hw_b[token * stride as usize + rank]);
            let expected = probabilities[e] / norm_factor * f64::from(params.scale);
            assert!(
                (actual - expected).abs() < 1e-6,
                "token {token} expert {e}: {actual} vs {expected}"
            );
        }
    }

    // SAFETY: `tok_a` and `tok_b` are StorageModeShared buffers allocated above with room for
    // exactly `total_rows` u32s; `contents()` is page-aligned, so the cast is aligned. The command
    // buffer that wrote them has finished (`wait_until_completed`) and nothing else is queued, so
    // the host reads settled memory; the slices borrow buffers that stay alive for the rest of the
    // scope.
    let tk_a =
        unsafe { std::slice::from_raw_parts(tok_a.contents().cast::<u32>(), total_rows as usize) };
    // SAFETY: as for `tk_a` above.
    let tk_b =
        unsafe { std::slice::from_raw_parts(tok_b.contents().cast::<u32>(), total_rows as usize) };
    // SAFETY: `hit_row_a` and `hit_row_b` are StorageModeShared buffers allocated above with room
    // for exactly `hit_len` u32s; `contents()` is page-aligned, so the cast is aligned. The command
    // buffer that wrote them has finished (`wait_until_completed`) and nothing else is queued, so
    // the host reads settled memory; the slices borrow buffers that stay alive for the rest of the
    // scope.
    let hr_a = unsafe { std::slice::from_raw_parts(hit_row_a.contents().cast::<u32>(), hit_len) };
    // SAFETY: as for `hr_a` above.
    let hr_b = unsafe { std::slice::from_raw_parts(hit_row_b.contents().cast::<u32>(), hit_len) };

    for (e, entry) in tab_b.iter().enumerate().take(n_expert as usize) {
        let row0 = entry[1] as usize;
        let rows = entry[2] as usize;
        let mut s_a = tk_a[row0..row0 + rows].to_vec();
        let mut s_b = tk_b[row0..row0 + rows].to_vec();
        s_a.sort_unstable();
        s_b.sort_unstable();
        assert_eq!(s_a, s_b, "expert {e} token set differs");
    }

    for t in 0..m as usize {
        let base = t * stride as usize;
        for i in 0..n_used as usize {
            let r_a = hr_a[base + i] as usize;
            let r_b = hr_b[base + i] as usize;
            assert_eq!(tk_a[r_a], t as u32);
            assert_eq!(tk_b[r_b], t as u32);
        }
        assert_eq!(hr_a[base + n_used as usize], hr_b[base + n_used as usize]);
    }

    // Tile descriptors: exact cover of each expert's rows in 32-row chunks,
    // experts in order, then a rows=0 tail up to tile_bound.
    let tile_bound = (n_expert + total_rows / 32) as usize;
    // SAFETY: `tiles_b` are StorageModeShared buffers allocated above with room for exactly
    // `tile_bound` `[u32; 3]` entries (`(n_expert + total_rows / 32) * 12` bytes) values;
    // `contents()` is page-aligned, so the cast is aligned. The command buffer that wrote them has
    // finished (`wait_until_completed`) and nothing else is queued, so the host reads settled
    // memory; the slices borrow buffers that stay alive for the rest of the scope.
    let tiles =
        unsafe { std::slice::from_raw_parts(tiles_b.contents().cast::<[u32; 3]>(), tile_bound) };
    let mut t = 0usize;
    for (e, entry) in tab_b.iter().enumerate().take(n_expert as usize) {
        let row0 = entry[1];
        let rows = entry[2];
        let n_chunks = rows.div_ceil(32) as usize;
        for k in 0..n_chunks {
            assert_eq!(tiles[t][0], e as u32, "tile {t} expert");
            assert_eq!(tiles[t][1], row0 + 32 * k as u32, "tile {t} row0");
            assert_eq!(tiles[t][2], (rows - 32 * k as u32).min(32), "tile {t} rows");
            t += 1;
        }
    }
    for (i, tile) in tiles.iter().enumerate().skip(t) {
        assert_eq!(tile[2], 0, "stale tile {i} resurrected work");
    }
}

/// SWIGLU_X on the Q6_K matvecs (decode SWFUSE for Q4_K_M dense down):
/// the fused silu(gate)*up inside the down matvec must be bit-identical to
/// the standalone swiglu dispatch followed by the plain matvec.
#[test]
fn matvec_q6k_swiglu_fold_matches_separate() {
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(allpaka_backend::gpu::KERNELS, &CompileOptions::new())
        .unwrap();

    let n_in = 512u32; // two 256-value q6_k blocks per row
    let n_out = 64u32;
    let mut weights = vec![0u8; n_out as usize * (n_in as usize / 256) * 210];
    for (i, v) in weights.iter_mut().enumerate() {
        *v = (i.wrapping_mul(59) + i / 97) as u8;
    }
    for b in weights.chunks_exact_mut(210) {
        b[208..210].copy_from_slice(&0x211fu16.to_le_bytes());
    }
    let gate: Vec<f32> = (0..n_in as usize)
        .map(|i| (i % 89) as f32 * 0.02 - 0.9)
        .collect();
    let up: Vec<f32> = (0..n_in as usize)
        .map(|i| ((i * 7) % 83) as f32 * 0.017 - 0.7)
        .collect();
    let buffer = |p, n| device.new_buffer_with_data(p, n, MTLResourceOptions::StorageModeShared);
    let wb = buffer(weights.as_ptr().cast(), weights.len() as u64);
    let gb = buffer(gate.as_ptr().cast(), (n_in * 4) as u64);
    let ub = buffer(up.as_ptr().cast(), (n_in * 4) as u64);
    let y_ref = device.new_buffer((n_out * 4) as u64, MTLResourceOptions::StorageModeShared);
    let y_fused = device.new_buffer((n_out * 4) as u64, MTLResourceOptions::StorageModeShared);
    let idx_zero = [0u8; 32];
    let w_off = 0u64;

    let pipeline = |name: &str, lpr: u32, swiglu: bool| {
        let consts = FunctionConstantValues::new();
        for (index, value) in [(0u64, 1u32), (1, lpr)] {
            consts.set_constant_value_at_index(
                (&value as *const u32).cast(),
                MTLDataType::UInt,
                index,
            );
        }
        for (index, value) in [
            (2u64, false),
            (3, swiglu),
            (4, false),
            (5, false),
            (6, false),
            (7, false),
            (8, false),
        ] {
            consts.set_constant_value_at_index(
                (&value as *const bool).cast(),
                MTLDataType::Bool,
                index,
            );
        }
        let f = lib.get_function(name, Some(consts)).unwrap();
        device.new_compute_pipeline_state_with_function(&f).unwrap()
    };

    for (name, lpr) in [
        ("matvec_q6_k_mv", 16u32),
        ("matvec_ffn_q6_k", 16),
        ("matvec_q6_k", 2),
    ] {
        // swiglu works in place: each iteration gets a fresh gate copy.
        let act = buffer(gate.as_ptr().cast(), (n_in * 4) as u64);
        let cmd = queue.new_command_buffer();
        let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);

        // Reference: standalone swiglu over (act, up), then the plain matvec.
        let f_sw = lib.get_function("swiglu", None).unwrap();
        let p_sw = device
            .new_compute_pipeline_state_with_function(&f_sw)
            .unwrap();
        enc.set_compute_pipeline_state(&p_sw);
        enc.set_buffer(0, Some(&act), 0);
        enc.set_buffer(1, Some(&ub), 0);
        enc.set_bytes(2, 4, (&n_in as *const u32).cast());
        enc.dispatch_thread_groups(
            MTLSize::new((n_in as u64).div_ceil(256), 1, 1),
            MTLSize::new(256, 1, 1),
        );
        let p_plain = pipeline(name, lpr, false);
        enc.set_compute_pipeline_state(&p_plain);
        enc.set_buffer(0, Some(&wb), 0);
        enc.set_buffer(1, Some(&act), 0);
        enc.set_buffer(2, Some(&y_ref), 0);
        enc.set_bytes(3, 4, (&n_in as *const u32).cast());
        enc.set_bytes(4, 4, (&n_out as *const u32).cast());
        enc.set_bytes(5, 8, (&w_off as *const u64).cast());
        enc.set_buffer(6, Some(&act), 0);
        enc.set_bytes(7, 32, idx_zero.as_ptr().cast());
        enc.set_buffer(8, Some(&ub), 0);
        enc.dispatch_thread_groups(
            MTLSize::new((n_out as u64 * lpr as u64).div_ceil(128), 1, 1),
            MTLSize::new(128, 1, 1),
        );
        // Fused: x = raw gate, xu = raw up, silu(gate)*up on the fly.
        let p_fused = pipeline(name, lpr, true);
        enc.set_compute_pipeline_state(&p_fused);
        enc.set_buffer(0, Some(&wb), 0);
        enc.set_buffer(1, Some(&gb), 0);
        enc.set_buffer(2, Some(&y_fused), 0);
        enc.set_bytes(3, 4, (&n_in as *const u32).cast());
        enc.set_bytes(4, 4, (&n_out as *const u32).cast());
        enc.set_bytes(5, 8, (&w_off as *const u64).cast());
        enc.set_buffer(6, Some(&act), 0);
        enc.set_bytes(7, 32, idx_zero.as_ptr().cast());
        enc.set_buffer(8, Some(&ub), 0);
        enc.dispatch_thread_groups(
            MTLSize::new((n_out as u64 * lpr as u64).div_ceil(128), 1, 1),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);

        // SAFETY: `y_ref` and `y_fused` are StorageModeShared buffers allocated above with room for
        // exactly `n_out` f32s; `contents()` is page-aligned, so the cast is aligned. The command
        // buffer that wrote them has finished (`wait_until_completed`) and nothing else is queued,
        // so the host reads settled memory; the slices borrow buffers that stay alive for the rest
        // of the scope.
        let s_ref =
            unsafe { std::slice::from_raw_parts(y_ref.contents().cast::<f32>(), n_out as usize) };
        // SAFETY: as for `s_ref` above.
        let s_fused =
            unsafe { std::slice::from_raw_parts(y_fused.contents().cast::<f32>(), n_out as usize) };
        for (i, (&a, &b)) in s_ref.iter().zip(s_fused).enumerate() {
            assert!(
                a.is_finite() && b.is_finite() && a.to_bits() == b.to_bits(),
                "{name} swiglu-fold [{i}]: fused {b} != separate {a}"
            );
        }
    }
}

/// The fused decode QKV matvec (matvec_qkv_q4k_q6k) must be bit-identical
/// to the three separate matvec_q4_k_mv / matvec_q6_k_mv dispatches.
#[test]
fn matvec_qkv_q4k_q6k_matches_separate() {
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(allpaka_backend::gpu::KERNELS, &CompileOptions::new())
        .unwrap();

    let n_in = 512u32; // two 256-value blocks per row
    let n_q = 128u32;
    let n_k = 64u32;
    let n_v = 64u32;
    let nb = (n_in / 256) as usize;
    let qk_row = 144 * nb;
    let v_row = 210 * nb;
    let wq_off = 0u64;
    let wk_off = wq_off + (n_q as usize * qk_row) as u64;
    let wv_off = wk_off + (n_k as usize * qk_row) as u64;
    let total_w = wv_off as usize + n_v as usize * v_row;
    let mut weights = vec![0u8; total_w];
    for (i, v) in weights.iter_mut().enumerate() {
        *v = (i.wrapping_mul(59) + i / 97) as u8;
    }
    for (base, row) in [(wq_off, qk_row), (wk_off, qk_row)] {
        for b in weights[base as usize..]
            .chunks_exact_mut(row)
            .take(if base == wq_off {
                n_q as usize
            } else {
                n_k as usize
            })
        {
            for blk in b.chunks_exact_mut(144) {
                blk[0..2].copy_from_slice(&0x211fu16.to_le_bytes());
                blk[2..4].copy_from_slice(&0x211fu16.to_le_bytes());
            }
        }
    }
    for b in weights[wv_off as usize..].chunks_exact_mut(v_row) {
        for blk in b.chunks_exact_mut(210) {
            blk[208..210].copy_from_slice(&0x211fu16.to_le_bytes());
        }
    }
    let x: Vec<f32> = (0..n_in as usize)
        .map(|i| (i % 89) as f32 * 0.02 - 0.9)
        .collect();
    let buffer = |p, n| device.new_buffer_with_data(p, n, MTLResourceOptions::StorageModeShared);
    let wb = buffer(weights.as_ptr().cast(), weights.len() as u64);
    let xb = buffer(x.as_ptr().cast(), (n_in * 4) as u64);
    let total = (n_q + n_k + n_v) as usize;
    let ref_out = device.new_buffer((total * 4) as u64, MTLResourceOptions::StorageModeShared);
    let fused_out = device.new_buffer((total * 4) as u64, MTLResourceOptions::StorageModeShared);
    let idx_zero = [0u8; 32];

    let mv_pipeline = |name: &str| {
        let consts = FunctionConstantValues::new();
        for (index, value) in [(0u64, 1u32), (1, 16u32)] {
            consts.set_constant_value_at_index(
                (&value as *const u32).cast(),
                MTLDataType::UInt,
                index,
            );
        }
        for index in 2u64..=8 {
            consts.set_constant_value_at_index(
                (&false as *const bool).cast(),
                MTLDataType::Bool,
                index,
            );
        }
        let f = lib.get_function(name, Some(consts)).unwrap();
        device.new_compute_pipeline_state_with_function(&f).unwrap()
    };

    let cmd = queue.new_command_buffer();
    let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
    for (name, n_out, w_off, y_off) in [
        ("matvec_q4_k_mv", n_q, wq_off, 0u64),
        ("matvec_q4_k_mv", n_k, wk_off, (n_q * 4) as u64),
        ("matvec_q6_k_mv", n_v, wv_off, ((n_q + n_k) * 4) as u64),
    ] {
        let p = mv_pipeline(name);
        enc.set_compute_pipeline_state(&p);
        enc.set_buffer(0, Some(&wb), 0);
        enc.set_buffer(1, Some(&xb), 0);
        enc.set_buffer(2, Some(&ref_out), y_off);
        enc.set_bytes(3, 4, (&n_in as *const u32).cast());
        enc.set_bytes(4, 4, (&n_out as *const u32).cast());
        enc.set_bytes(5, 8, (&w_off as *const u64).cast());
        enc.set_buffer(6, Some(&xb), 0);
        enc.set_bytes(7, 32, idx_zero.as_ptr().cast());
        enc.set_buffer(8, Some(&xb), 0);
        enc.dispatch_thread_groups(
            MTLSize::new((n_out as u64 * 16).div_ceil(128), 1, 1),
            MTLSize::new(128, 1, 1),
        );
    }

    #[repr(C)]
    struct MvQkvArgs {
        n_in: u32,
        n_q: u32,
        n_k: u32,
        n_v: u32,
        wq_off: u64,
        wk_off: u64,
        wv_off: u64,
        q_off: u64,
        k_off: u64,
        v_off: u64,
    }
    let args = MvQkvArgs {
        n_in,
        n_q,
        n_k,
        n_v,
        wq_off,
        wk_off,
        wv_off,
        q_off: 0,
        k_off: (n_q * 4) as u64,
        v_off: ((n_q + n_k) * 4) as u64,
    };
    let f_fused = lib.get_function("matvec_qkv_q4k_q6k", None).unwrap();
    let p_fused = device
        .new_compute_pipeline_state_with_function(&f_fused)
        .unwrap();
    enc.set_compute_pipeline_state(&p_fused);
    enc.set_buffer(0, Some(&wb), 0);
    enc.set_buffer(1, Some(&wb), 0);
    enc.set_buffer(2, Some(&wb), 0);
    enc.set_buffer(3, Some(&xb), 0);
    enc.set_buffer(4, Some(&fused_out), 0);
    enc.set_bytes(
        5,
        std::mem::size_of::<MvQkvArgs>() as u64,
        (&args as *const MvQkvArgs).cast(),
    );
    enc.dispatch_thread_groups(
        MTLSize::new(((n_q + n_k + n_v) as u64 * 16).div_ceil(128), 1, 1),
        MTLSize::new(128, 1, 1),
    );
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();
    assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);

    // SAFETY: `ref_out` and `fused_out` are StorageModeShared buffers allocated above with room for
    // exactly `total` f32s; `contents()` is page-aligned, so the cast is aligned. The command
    // buffer that wrote them has finished (`wait_until_completed`) and nothing else is queued, so
    // the host reads settled memory; the slices borrow buffers that stay alive for the rest of the
    // scope.
    let s_ref = unsafe { std::slice::from_raw_parts(ref_out.contents().cast::<f32>(), total) };
    // SAFETY: as for `s_ref` above.
    let s_fused = unsafe { std::slice::from_raw_parts(fused_out.contents().cast::<f32>(), total) };
    for (i, (&a, &b)) in s_ref.iter().zip(s_fused).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && a.to_bits() == b.to_bits(),
            "matvec_qkv_q4k_q6k[{i}]: fused {b} != separate {a}"
        );
    }
}

/// Inner-loop pipelined FlashAttention (`attend_mm_db`, `attend_mm_fq_db`,
/// `attend_mm256_db`) preserves per-accumulator reduction order, so outputs
/// must be bit-identical to the single-chain kernels.
#[test]
fn attend_mm_db_variants_are_bit_identical() {
    // On GitHub's hosted macOS runner the `attend_mm_fq` command buffer ends
    // in an error (its `sync` buffer suggests a device-side wait the
    // virtualised GPU does not serve). Skipped there until checked on a real
    // Mac; runs everywhere else.
    if std::env::var_os("GITHUB_ACTIONS").is_some() {
        eprintln!("skipped on hosted CI: attend_mm_fq fails on the virtualised GPU");
        return;
    }
    #[repr(C)]
    struct FqPrepArgs {
        eps: f32,
        has_qk_norm: u32,
        rot_dim: u32,
        has_bias: u32,
        n_kv_heads: u32,
        wait_base: u32,
        rope_norm: u32,
        pad0: u32,
    }

    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(allpaka_backend::gpu::KERNELS, &CompileOptions::new())
        .unwrap();
    let pipe = |name: &str| {
        let f = lib.get_function(name, None).unwrap();
        device.new_compute_pipeline_state_with_function(&f).unwrap()
    };
    let buffer = |p, n| device.new_buffer_with_data(p, n, MTLResourceOptions::StorageModeShared);

    // 1. attend_mm vs attend_mm_db (hd=128) and attend_mm256 vs attend_mm256_db (hd=256)
    for (hd, k0, k1, base, n_rows) in [
        (128usize, "attend_mm", "attend_mm_db", 19usize, 77usize),
        (256, "attend_mm256", "attend_mm256_db", 19, 77),
        (128, "attend_mm", "attend_mm16", 19, 77),
        (128, "attend_mm", "attend_mm16", 7, 67),
        (128, "attend_mm", "attend_mm16", 513, 128),
    ] {
        let n_q_heads = 8usize;
        let n_kv_heads = 2usize;
        let group = (n_q_heads / n_kv_heads) as u32;
        let total_pos = (base + n_rows).next_multiple_of(8);
        let kv_dim = n_kv_heads * hd;
        let q_dim = n_q_heads * hd;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let kv_f32: Vec<f32> = (0..total_pos * kv_dim * 2)
            .map(|i| ((i * 31 + 7) % 113) as f32 * 0.015 - 0.8)
            .collect();
        let mut kv_f16 = vec![0u16; kv_f32.len()];
        allpaka_dtype::f32_to_f16_slice(&kv_f32, &mut kv_f16);
        let q_f32: Vec<f32> = (0..n_rows * q_dim)
            .map(|i| ((i * 19 + 11) % 101) as f32 * 0.018 - 0.9)
            .collect();

        let kv_buf = buffer(kv_f16.as_ptr().cast(), (kv_f16.len() * 2) as u64);
        let q_buf = buffer(q_f32.as_ptr().cast(), (q_f32.len() * 4) as u64);
        let k_base = 0u64;
        let v_base = (total_pos * kv_dim) as u64;
        let kv_dim32 = kv_dim as u32;
        let hd32 = hd as u32;
        let base32 = base as u32;
        let heads32 = n_q_heads as u32;
        let rows32 = n_rows as u32;

        let outputs = [k0, k1].map(|kname| {
            let out = device.new_buffer(
                (n_rows * q_dim * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            let p = pipe(kname);
            let cmd = queue.new_command_buffer();
            let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
            enc.set_compute_pipeline_state(&p);
            enc.set_buffer(0, Some(&kv_buf), 0);
            enc.set_buffer(1, Some(&kv_buf), 0);
            enc.set_buffer(2, Some(&q_buf), 0);
            enc.set_buffer(3, Some(&out), 0);
            enc.set_bytes(4, 4, (&kv_dim32 as *const u32).cast());
            enc.set_bytes(5, 4, (&hd32 as *const u32).cast());
            enc.set_bytes(6, 4, (&base32 as *const u32).cast());
            enc.set_bytes(7, 4, (&group as *const u32).cast());
            enc.set_bytes(8, 4, (&scale as *const f32).cast());
            enc.set_bytes(9, 8, (&k_base as *const u64).cast());
            enc.set_bytes(10, 8, (&v_base as *const u64).cast());
            enc.set_bytes(11, 4, (&heads32 as *const u32).cast());
            enc.set_bytes(12, 4, (&rows32 as *const u32).cast());
            let tile = if kname == "attend_mm16" { 16 } else { 8 };
            enc.dispatch_thread_groups(
                MTLSize::new(n_q_heads as u64, (n_rows as u64).div_ceil(tile), 1),
                MTLSize::new(128, 1, 1),
            );
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed, "{kname}");
            out
        });

        // SAFETY: the command completed and `outputs[0]` is a shared buffer of
        // `n_rows * q_dim` f32 values.
        let a_slice = unsafe {
            std::slice::from_raw_parts(outputs[0].contents().cast::<f32>(), n_rows * q_dim)
        };
        // SAFETY: the second output has the same reserved size.
        let b_slice = unsafe {
            std::slice::from_raw_parts(outputs[1].contents().cast::<f32>(), n_rows * q_dim)
        };
        for (i, (&a, &b)) in a_slice.iter().zip(b_slice).enumerate() {
            assert!(
                a.is_finite() && b.is_finite() && a.to_bits() == b.to_bits(),
                "{k1} vs {k0} [{i}]: {b} != {a}"
            );
        }
    }

    // 2. attend_mm_fq vs attend_mm_fq_db (hd=128 with qk-norm + rope + producer/consumer sync)
    let hd = 128usize;
    let n_q_heads = 8usize;
    let n_kv_heads = 2usize;
    let group = (n_q_heads / n_kv_heads) as u32;
    let base = 16usize;
    let n_rows = 75usize;
    let total_pos = base + n_rows;
    let kv_dim = n_kv_heads * hd;
    let q_dim = n_q_heads * hd;
    let scale = 1.0f32 / (hd as f32).sqrt();

    let kv_init_f32: Vec<f32> = (0..total_pos * kv_dim * 2)
        .map(|i| ((i * 29 + 5) % 109) as f32 * 0.014 - 0.7)
        .collect();
    let mut kv_init_f16 = vec![0u16; kv_init_f32.len()];
    allpaka_dtype::f32_to_f16_slice(&kv_init_f32, &mut kv_init_f16);
    let q_in: Vec<f32> = (0..n_rows * q_dim)
        .map(|i| ((i * 23 + 3) % 97) as f32 * 0.02 - 0.9)
        .collect();
    let k_in: Vec<f32> = (0..n_rows * kv_dim)
        .map(|i| ((i * 41 + 9) % 89) as f32 * 0.019 - 0.8)
        .collect();
    let v_in: Vec<f32> = (0..n_rows * kv_dim)
        .map(|i| ((i * 37 + 13) % 83) as f32 * 0.017 - 0.7)
        .collect();
    let qw: Vec<f32> = (0..hd).map(|i| 0.85 + (i as f32) * 0.002).collect();
    let kw: Vec<f32> = (0..hd).map(|i| 0.9 + (i as f32) * 0.0015).collect();
    let ropes: Vec<[f32; 2]> = (0..n_rows * (hd / 2))
        .map(|i| {
            let ang = (i as f32) * 0.013;
            [ang.sin(), ang.cos()]
        })
        .collect();

    let q_buf = buffer(q_in.as_ptr().cast(), (q_in.len() * 4) as u64);
    let k_in_buf = buffer(k_in.as_ptr().cast(), (k_in.len() * 4) as u64);
    let v_in_buf = buffer(v_in.as_ptr().cast(), (v_in.len() * 4) as u64);
    let ropes_buf = buffer(ropes.as_ptr().cast(), (ropes.len() * 8) as u64);
    let pa = FqPrepArgs {
        eps: 1e-6,
        has_qk_norm: 1,
        rot_dim: hd as u32,
        has_bias: 0,
        n_kv_heads: n_kv_heads as u32,
        wait_base: 0,
        rope_norm: 0,
        pad0: 0,
    };
    let k_base = 0u64;
    let v_base = (total_pos * kv_dim) as u64;
    let kv_dim32 = kv_dim as u32;
    let hd32 = hd as u32;
    let base32 = base as u32;
    let heads32 = n_q_heads as u32;
    let rows32 = n_rows as u32;

    let fq_outputs = ["attend_mm_fq", "attend_mm_fq_db"].map(|kname| {
        let kv_buf = buffer(kv_init_f16.as_ptr().cast(), (kv_init_f16.len() * 2) as u64);
        let sync = device.new_buffer(256, MTLResourceOptions::StorageModeShared);
        // SAFETY: `sync` was just allocated with 256 bytes of shared memory and
        // is not bound to any command buffer yet.
        unsafe { std::ptr::write_bytes(sync.contents().cast::<u8>(), 0, 256) };
        let out = device.new_buffer(
            (n_rows * q_dim * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let p = pipe(kname);
        let cmd = queue.new_command_buffer();
        let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
        enc.set_compute_pipeline_state(&p);
        enc.set_buffer(0, Some(&kv_buf), 0);
        enc.set_buffer(1, Some(&kv_buf), 0);
        enc.set_buffer(2, Some(&q_buf), 0);
        enc.set_buffer(3, Some(&out), 0);
        enc.set_bytes(4, 4, (&kv_dim32 as *const u32).cast());
        enc.set_bytes(5, 4, (&hd32 as *const u32).cast());
        enc.set_bytes(6, 4, (&base32 as *const u32).cast());
        enc.set_bytes(7, 4, (&group as *const u32).cast());
        enc.set_bytes(8, 4, (&scale as *const f32).cast());
        enc.set_bytes(9, 8, (&k_base as *const u64).cast());
        enc.set_bytes(10, 8, (&v_base as *const u64).cast());
        enc.set_bytes(11, 4, (&heads32 as *const u32).cast());
        enc.set_bytes(12, 4, (&rows32 as *const u32).cast());
        enc.set_buffer(13, Some(&k_in_buf), 0);
        enc.set_buffer(14, Some(&v_in_buf), 0);
        enc.set_bytes(
            15,
            std::mem::size_of::<FqPrepArgs>() as u64,
            (&pa as *const FqPrepArgs).cast(),
        );
        enc.set_bytes(16, (hd * 4) as u64, qw.as_ptr().cast());
        enc.set_bytes(17, (hd * 4) as u64, kw.as_ptr().cast());
        enc.set_buffer(18, Some(&ropes_buf), 0);
        enc.set_buffer(19, Some(&kv_buf), 0);
        enc.set_buffer(20, Some(&kv_buf), 0);
        enc.set_buffer(21, Some(&kv_buf), 0);
        enc.set_buffer(22, Some(&sync), 0);
        enc.dispatch_thread_groups(
            MTLSize::new(n_q_heads as u64, (n_rows as u64).div_ceil(8), 1),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed, "{kname}");
        out
    });

    // SAFETY: the command completed and `fq_outputs[0]` is a shared buffer of
    // `n_rows * q_dim` f32 values.
    let fq_a = unsafe {
        std::slice::from_raw_parts(fq_outputs[0].contents().cast::<f32>(), n_rows * q_dim)
    };
    // SAFETY: the second output has the same reserved size.
    let fq_b = unsafe {
        std::slice::from_raw_parts(fq_outputs[1].contents().cast::<f32>(), n_rows * q_dim)
    };
    for (i, (&a, &b)) in fq_a.iter().zip(fq_b).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && a.to_bits() == b.to_bits(),
            "attend_mm_fq_db vs attend_mm_fq [{i}]: {b} != {a}"
        );
    }
}

/// Generalized `mmllp_qkv_mixed` bit-exactness across arbitrary combinations
/// of `{Q4_K=0, Q5_K=1, Q6_K=2, Q8_0=3, Q2_K=4, Q3_K=5}`, plus GDN 2-way
/// (`n_v == 0`).
#[test]
fn fused_qkv_mixed_any_formats_match_separate() {
    #[repr(C)]
    struct MmQkvArgs {
        n_in: u32,
        n_q: u32,
        n_k: u32,
        n_v: u32,
        wq_off: u64,
        wk_off: u64,
        wv_off: u64,
        q_off: u64,
        k_off: u64,
        v_off: u64,
        m: u32,
        pad: u32,
    }

    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(allpaka_backend::gpu::KERNELS, &CompileOptions::new())
        .unwrap();
    let f_mixed = lib.get_function("mmllp_qkv_mixed", None).unwrap();
    let p_mixed = device
        .new_compute_pipeline_state_with_function(&f_mixed)
        .unwrap();

    let ni = 512u32; // multiple of 256 so multi-block pipe runs (nblk = 16)
    let m = 45u32;
    let x: Vec<f32> = (0..(m * ni) as usize)
        .map(|i| (i % 89) as f32 * 0.004 - 0.15)
        .collect();
    let buffer = |p, n| device.new_buffer_with_data(p, n, MTLResourceOptions::StorageModeShared);
    let xb = buffer(x.as_ptr().cast(), (x.len() * 4) as u64);

    // (fmt_id, single_kernel, block_bytes, blocks_per_256, scale_offsets)
    let fmt_meta = |fmt: u32| -> (&'static str, usize, usize, Vec<usize>) {
        match fmt {
            0 => ("mmllp_q4_k", 144, 2, vec![0, 2]),
            1 => ("mmllp_q5_k", 176, 2, vec![0, 2]),
            2 => ("mmllp_q6_k", 210, 2, vec![208]),
            3 => ("mmllp_q8_0", 34, 16, vec![0]),
            4 => ("mmllp_q2_k", 84, 2, vec![80, 82]),
            5 => ("mmllp_q3_k", 110, 2, vec![108]),
            _ => unreachable!(),
        }
    };

    for (fq, fk, fv, n_q, n_k, n_v) in [
        (4u32, 5u32, 2u32, 128u32, 64u32, 64u32), // Q2_K + Q3_K + Q6_K (235B-style mixed)
        (0u32, 1u32, 3u32, 128u32, 64u32, 64u32), // Q4_K + Q5_K + Q8_0 (35B-style mixed)
        (3u32, 4u32, 0u32, 192u32, 128u32, 0u32), // GDN 2-way (n_v == 0): Q8_0 + Q2_K
    ] {
        let make_weights = |fmt: u32, rows: u32, seed: usize| -> Buffer {
            let (_, bb, blks, scales) = fmt_meta(fmt);
            let len = (rows as usize * blks * bb).max(256);
            let mut w = vec![0u8; len];
            for (i, v) in w.iter_mut().enumerate() {
                *v = ((i + seed).wrapping_mul(67) + i / 83) as u8;
            }
            for b in w.chunks_exact_mut(bb) {
                for &off in &scales {
                    b[off..off + 2].copy_from_slice(&0x211fu16.to_le_bytes());
                }
            }
            buffer(w.as_ptr().cast(), w.len() as u64)
        };
        let wq_b = make_weights(fq, n_q, 11);
        let wk_b = make_weights(fk, n_k, 37);
        let wv_b = make_weights(fv, n_v, 71);

        let q_elems = (m * n_q) as usize;
        let k_elems = (m * n_k) as usize;
        let v_elems = (m * n_v) as usize;
        let total_out = q_elems + k_elems + v_elems;
        let ref_out = device.new_buffer(
            (total_out * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let fused_out = device.new_buffer(
            (total_out * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        let cmd = queue.new_command_buffer();
        let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
        let zero64 = 0u64;
        for (fmt, wb, n_out, y_off) in [
            (fq, &wq_b, n_q, 0u64),
            (fk, &wk_b, n_k, (q_elems * 4) as u64),
            (fv, &wv_b, n_v, ((q_elems + k_elems) * 4) as u64),
        ] {
            if n_out == 0 {
                continue;
            }
            let (sname, _, _, _) = fmt_meta(fmt);
            let f = lib.get_function(sname, None).unwrap();
            let p = device.new_compute_pipeline_state_with_function(&f).unwrap();
            enc.set_compute_pipeline_state(&p);
            enc.set_buffer(0, Some(wb), 0);
            enc.set_buffer(1, Some(&xb), 0);
            enc.set_buffer(2, Some(&ref_out), y_off);
            enc.set_bytes(3, 4, (&ni as *const u32).cast());
            enc.set_bytes(4, 4, (&n_out as *const u32).cast());
            enc.set_bytes(5, 8, (&zero64 as *const u64).cast());
            enc.set_bytes(6, 4, (&m as *const u32).cast());
            enc.dispatch_thread_groups(
                MTLSize::new((n_out as u64).div_ceil(64), (m as u64).div_ceil(32), 1),
                MTLSize::new(128, 1, 1),
            );
        }

        let args = MmQkvArgs {
            n_in: ni,
            n_q,
            n_k,
            n_v,
            wq_off: 0,
            wk_off: 0,
            wv_off: 0,
            q_off: 0,
            k_off: (q_elems * 4) as u64,
            v_off: ((q_elems + k_elems) * 4) as u64,
            m,
            pad: fq | (fk << 8) | (fv << 16),
        };
        enc.set_compute_pipeline_state(&p_mixed);
        enc.set_buffer(0, Some(&wq_b), 0);
        enc.set_buffer(1, Some(&wk_b), 0);
        enc.set_buffer(2, Some(&wv_b), 0);
        enc.set_buffer(3, Some(&xb), 0);
        enc.set_buffer(4, Some(&fused_out), 0);
        enc.set_bytes(
            5,
            std::mem::size_of::<MmQkvArgs>() as u64,
            (&args as *const MmQkvArgs).cast(),
        );
        enc.dispatch_thread_groups(
            MTLSize::new(
                ((n_q + n_k + n_v) as u64).div_ceil(64),
                (m as u64).div_ceil(32),
                1,
            ),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);

        // SAFETY: the command completed and both outputs are shared buffers of
        // `total_out` f32 values.
        let s_ref =
            unsafe { std::slice::from_raw_parts(ref_out.contents().cast::<f32>(), total_out) };
        // SAFETY: same completed command and reserved size.
        let s_fused =
            unsafe { std::slice::from_raw_parts(fused_out.contents().cast::<f32>(), total_out) };
        for (i, (&a, &b)) in s_ref.iter().zip(s_fused).enumerate() {
            assert!(
                a.is_finite() && b.is_finite() && a.to_bits() == b.to_bits(),
                "mmllp_qkv_mixed({fq},{fk},{fv})[{i}]: {b} != {a}"
            );
        }
    }
}

/// Compare the packed kernels against independent scalar GPU kernels on
/// eight experts, including the last partial SIMD group and folded SwiGLU.
#[test]
fn matvec_q2_k_mv_matches_reference_and_swiglu_fold() {
    check_indexed_matvec("matvec_q2_k", 84, &[(16, true), (8, true), (16, false)]);
}

#[test]
fn packed_indexed_matvecs_match_reference_and_swiglu_fold() {
    check_indexed_matvec("matvec_q3_k", 110, &[(8, true), (8, false)]);
    for (name, bytes) in [("matvec_q4_k", 144), ("matvec_q5_k", 176)] {
        check_indexed_matvec(
            name,
            bytes,
            &[(8, true), (16, true), (16, false), (32, true)],
        );
    }
    check_indexed_matvec("matvec_q6_k", 210, &[(16, true), (16, false)]);
}

fn check_indexed_matvec(reference: &str, block_bytes: usize, grids: &[(u32, bool)]) {
    let kernel = format!("{reference}_mv");
    check_packed_matvec(
        reference,
        &kernel,
        block_bytes,
        grids,
        MatvecLayout::Indexed,
    );
}

#[test]
fn packed_dense_ffn_matches_reference_including_partial_rows() {
    check_packed_matvec(
        "matvec_q4_k",
        "matvec_q4_k_mv",
        144,
        &[(8, false), (16, false), (32, false)],
        MatvecLayout::Dense,
    );
    check_packed_matvec(
        "matvec_q6_k",
        "matvec_ffn_q6_k",
        210,
        &[(16, false)],
        MatvecLayout::Dense,
    );
}

#[test]
fn batched_experts_match_independent_rows_with_odd_output_widths() {
    // Three tokens have disjoint expert IDs. For the packed kernels the grid
    // covers (output, token, slot) even with the single-token ID grid disabled.
    for (reference, bytes) in [("matvec_q4_k", 144), ("matvec_q6_k", 210)] {
        let grids: &[(u32, bool)] = if bytes == 144 {
            &[(8, true), (16, false), (32, true)]
        } else {
            &[(16, false)]
        };
        let ordered = reference.replace("matvec_", "matvec_expert_");
        for name in [reference, &ordered] {
            check_packed_matvec(
                reference,
                &format!("{name}_mv"),
                bytes,
                grids,
                MatvecLayout::Rows,
            );
        }
    }
    for (name, bytes) in [("matvec_q5_k", 176), ("matvec_q6_k", 210)] {
        check_packed_matvec(name, name, bytes, &[(8, false)], MatvecLayout::Rows);
    }
}

#[test]
fn iq4_pairs_respect_expert_and_token_boundaries() {
    for layout in [
        MatvecLayout::Indexed,
        MatvecLayout::Rows,
        MatvecLayout::Dense,
    ] {
        check_packed_matvec("matvec_iq4_nl", "matvec_iq4_nl", 18, &[(16, false)], layout);
    }
}

#[test]
fn dense_verification_matches_independent_rows() {
    // Three independent inputs and odd output widths. A tail group
    // writing its inactive rows would overwrite the next token.
    for (reference, kernel, bytes, lpr) in [
        ("matvec_q2_k", "matvec_q2_k_mv", 84, 8),
        ("matvec_q3_k", "matvec_q3_k_mv", 110, 8),
        ("matvec_q4_k", "matvec_q4_k_mv", 144, 16),
        ("matvec_q5_k", "matvec_q5_k_mv", 176, 16),
        ("matvec_q6_k", "matvec_q6_k_mv", 210, 16),
        ("matvec_q6_k", "matvec_ffn_q6_k", 210, 16),
        ("matvec_q8_0", "matvec_q8_0_mv", 34, 16),
        ("matvec_q5_0", "matvec_q5_0", 22, 32),
        ("matvec_iq4_nl", "matvec_iq4_nl", 18, 16),
    ] {
        check_packed_matvec(
            reference,
            kernel,
            bytes,
            &[(lpr, false)],
            MatvecLayout::DenseRows,
        );
    }
}

#[derive(PartialEq)]
enum MatvecLayout {
    Dense,
    DenseRows,
    Indexed,
    Rows,
}

fn check_packed_matvec(
    reference: &str,
    kernel: &str,
    block_bytes: usize,
    grids: &[(u32, bool)],
    layout: MatvecLayout,
) {
    let dense_rows = layout == MatvecLayout::DenseRows;
    let indexed = matches!(layout, MatvecLayout::Indexed | MatvecLayout::Rows);
    let batched = dense_rows || layout == MatvecLayout::Rows;
    #[repr(C)]
    struct IdxArgs {
        stride: u64,
        slots: u32,
        x_stride: u32,
        ids_stride: u32,
        x_row_stride: u32,
        y_row_stride: u32,
        n_rows: u32,
    }

    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(allpaka_backend::gpu::KERNELS, &CompileOptions::new())
        .unwrap();

    let make_pipe = |name: &str,
                     lpr: u32,
                     indexed: bool,
                     swiglu: bool,
                     id_grid: bool,
                     rows: bool| {
        let consts = FunctionConstantValues::new();
        let tile = 1u32;
        consts.set_constant_value_at_index((&tile as *const u32).cast(), MTLDataType::UInt, 0);
        consts.set_constant_value_at_index((&lpr as *const u32).cast(), MTLDataType::UInt, 1);
        consts.set_constant_value_at_index((&indexed as *const bool).cast(), MTLDataType::Bool, 2);
        consts.set_constant_value_at_index((&swiglu as *const bool).cast(), MTLDataType::Bool, 3);
        let f_false = false;
        consts.set_constant_value_at_index((&rows as *const bool).cast(), MTLDataType::Bool, 6);
        for idx in [4u64, 5, 7] {
            consts.set_constant_value_at_index(
                (&f_false as *const bool).cast(),
                MTLDataType::Bool,
                idx,
            );
        }
        consts.set_constant_value_at_index((&id_grid as *const bool).cast(), MTLDataType::Bool, 8);
        let fun = lib.get_function(name, Some(consts)).unwrap();
        device
            .new_compute_pipeline_state_with_function(&fun)
            .unwrap()
    };

    let n_in = if block_bytes == 18 {
        1408usize
    } else {
        1536usize
    };
    let (rows, slots, n_out): (usize, usize, usize) = match layout {
        MatvecLayout::Dense => (1, 1, 514),
        MatvecLayout::DenseRows => (3, 1, 513),
        MatvecLayout::Indexed => (1, 8, 514),
        MatvecLayout::Rows if block_bytes == 18 => (3, 3, 514),
        MatvecLayout::Rows => (3, 3, 513),
    };
    let x_stride = slots * n_in + if dense_rows { 0 } else { 4 };
    let y_stride = slots * n_out + if dense_rows { 0 } else { 5 };
    let id_stride = slots + 1;
    let n_experts = if dense_rows { 1 } else { 12 };
    let block_size = if block_bytes <= 34 { 32 } else { 256 };
    let row_bytes = (n_in / block_size) * block_bytes;
    let estride = n_out * row_bytes;
    let mut weights = vec![0u8; n_experts * estride];
    for (i, v) in weights.iter_mut().enumerate() {
        *v = (i.wrapping_mul(43) + i / 113) as u8;
    }
    for b in weights.chunks_exact_mut(block_bytes) {
        // Keep scales finite and the dequantized magnitudes comparable.
        match block_bytes {
            18 | 22 | 34 => b[..2].copy_from_slice(&0x0c1fu16.to_le_bytes()),
            84 => {
                b[80..82].copy_from_slice(&0x211fu16.to_le_bytes());
                b[82..84].copy_from_slice(&0x2010u16.to_le_bytes());
            }
            110 => b[108..110].copy_from_slice(&0x101fu16.to_le_bytes()),
            144 | 176 => {
                b[..2].copy_from_slice(&0x081fu16.to_le_bytes());
                b[2..4].copy_from_slice(&0x1010u16.to_le_bytes());
            }
            210 => b[208..210].copy_from_slice(&0x041fu16.to_le_bytes()),
            _ => unreachable!(),
        }
    }
    let xg: Vec<f32> = (0..rows * x_stride)
        .map(|i| ((i * 31 + 7) % 101) as f32 * 0.02 - 1.0)
        .collect();
    let xu: Vec<f32> = (0..rows * x_stride)
        .map(|i| ((i * 53 + 11) % 97) as f32 * 0.02 - 0.95)
        .collect();
    // Leave no padding after the final ID. Inactive SIMD lanes must never
    // use their out-of-range slot to look up weights or activations.
    let mut ids = vec![u32::MAX; rows * id_stride - 1];
    for (row, dst) in ids.chunks_mut(id_stride).enumerate() {
        let start = row * slots;
        dst[..slots].copy_from_slice(&[2, 0, 11, 5, 7, 3, 9, 1, 4][start..start + slots]);
    }

    let buffer = |p, n| device.new_buffer_with_data(p, n, MTLResourceOptions::StorageModeShared);
    let wb = buffer(weights.as_ptr().cast(), weights.len() as u64);
    let xgb = buffer(xg.as_ptr().cast(), (xg.len() * 4) as u64);
    let xub = buffer(xu.as_ptr().cast(), (xu.len() * 4) as u64);
    let idsb = buffer(ids.as_ptr().cast(), (ids.len() * 4) as u64);
    if layout == MatvecLayout::Dense && kernel == "matvec_q4_k_mv" {
        // Use different buffers and nonzero offsets. The final SIMD group
        // must write only one of the two rows it computes.
        let rows = n_out as u32 - 1;
        let ni = n_in as u32;
        let gate_off = estride as u64;
        let up_off = (2 * estride) as u64;
        let up_weights = &weights[estride..];
        let up_buf = buffer(up_weights.as_ptr().cast(), up_weights.len() as u64);
        let project = |weights: &BufferRef, offset: u64, fused: bool| {
            let name = if fused { "matvec_gate_up_q4_k" } else { kernel };
            let state = make_pipe(name, 16, false, false, false, false);
            let sentinel = vec![f32::NAN; n_out];
            let result = buffer(sentinel.as_ptr().cast(), (n_out * 4) as u64);
            let cmd = queue.new_command_buffer();
            let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
            enc.set_compute_pipeline_state(&state);
            enc.set_buffer(0, Some(weights), 0);
            enc.set_buffer(1, Some(&xgb), 0);
            enc.set_buffer(2, Some(&result), 0);
            enc.set_bytes(3, 4, (&ni as *const u32).cast());
            enc.set_bytes(4, 4, (&rows as *const u32).cast());
            enc.set_bytes(5, 8, (&offset as *const u64).cast());
            if fused {
                enc.set_buffer(7, Some(&up_buf), 0);
                enc.set_bytes(8, 8, (&up_off as *const u64).cast());
            } else {
                enc.set_buffer(8, Some(&xgb), 0);
            }
            enc.dispatch_thread_groups(
                MTLSize::new((rows as u64 * 16).div_ceil(128), 1, 1),
                MTLSize::new(128, 1, 1),
            );
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
            // SAFETY: the command completed and `result` is a shared buffer
            // with room for the `rows` outputs plus this guard element.
            assert!(unsafe { *result.contents().cast::<f32>().add(rows as usize) }.is_nan());
            result
        };
        let gate = project(&wb, gate_off, false);
        let up = project(&up_buf, up_off, false);
        run_activation("swiglu", &device, &queue, &lib, &gate, &up, rows);
        let fused = project(&wb, gate_off, true);
        for i in 0..rows as usize {
            // SAFETY: the command completed and `gate` holds `rows` f32 values;
            // `i < rows`.
            let a = unsafe { *gate.contents().cast::<f32>().add(i) };
            // SAFETY: `fused` holds the same `rows` f32 values; `i < rows`.
            let b = unsafe { *fused.contents().cast::<f32>().add(i) };
            assert!(a.is_finite() && b.is_finite());
            assert_eq!(a.to_bits(), b.to_bits(), "gate/up row {i}: {a} vs {b}");
        }
    }

    for swiglu in [false, true] {
        if swiglu && (kernel == "matvec_q5_k" || matches!(block_bytes, 18 | 22)) {
            continue;
        }
        // Q3, Q4 and Q5 reference kernels only accept plain activations.
        let cpu_fold = swiglu && matches!(block_bytes, 110 | 144 | 176);
        let folded = cpu_fold.then(|| {
            let values: Vec<_> = xg
                .iter()
                .zip(&xu)
                .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            buffer(values.as_ptr().cast(), (values.len() * 4) as u64)
        });
        let p_ref = make_pipe(reference, 8, indexed, swiglu && !cpu_fold, false, false);
        let y_ref = device.new_buffer(
            (rows * y_stride * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let idx = IdxArgs {
            slots: slots as u32,
            stride: estride as u64,
            x_stride: n_in as u32,
            n_rows: rows as u32,
            x_row_stride: x_stride as u32,
            y_row_stride: y_stride as u32,
            ids_stride: id_stride as u32,
        };
        let ni32 = n_in as u32;
        let no32 = n_out as u32;
        let zero64 = 0u64;

        let cmd = queue.new_command_buffer();
        let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
        enc.set_compute_pipeline_state(&p_ref);
        enc.set_buffer(0, Some(&wb), 0);
        for row in 0..rows {
            enc.set_buffer(
                1,
                Some(folded.as_ref().unwrap_or(&xgb)),
                (row * x_stride * 4) as u64,
            );
            enc.set_buffer(2, Some(&y_ref), (row * y_stride * 4) as u64);
            enc.set_bytes(3, 4, (&ni32 as *const u32).cast());
            enc.set_bytes(4, 4, (&no32 as *const u32).cast());
            enc.set_bytes(5, 8, (&zero64 as *const u64).cast());
            enc.set_buffer(6, Some(&idsb), (row * id_stride * 4) as u64);
            enc.set_bytes(
                7,
                std::mem::size_of::<IdxArgs>() as u64,
                (&idx as *const IdxArgs).cast(),
            );
            enc.set_buffer(8, Some(&xub), (row * x_stride * 4) as u64);
            enc.dispatch_thread_groups(
                MTLSize::new(((n_out * slots * 8) as u64).div_ceil(128), 1, 1),
                MTLSize::new(128, 1, 1),
            );
        }
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);

        // SAFETY: the command completed and `y_ref` is a shared buffer of
        // `rows * y_stride` f32 values.
        let ref_s =
            unsafe { std::slice::from_raw_parts(y_ref.contents().cast::<f32>(), rows * y_stride) };

        for &(lpr, id_grid) in grids {
            let p_mv = make_pipe(kernel, lpr, indexed, swiglu, id_grid, batched);
            let sentinel = vec![f32::NAN; rows * y_stride];
            let y_mv = buffer(sentinel.as_ptr().cast(), (sentinel.len() * 4) as u64);
            let cmd = queue.new_command_buffer();
            let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
            enc.set_compute_pipeline_state(&p_mv);
            enc.set_buffer(0, Some(&wb), 0);
            enc.set_buffer(1, Some(&xgb), 0);
            enc.set_buffer(2, Some(&y_mv), 0);
            enc.set_bytes(3, 4, (&ni32 as *const u32).cast());
            enc.set_bytes(4, 4, (&no32 as *const u32).cast());
            enc.set_bytes(5, 8, (&zero64 as *const u64).cast());
            enc.set_buffer(6, Some(&idsb), 0);
            enc.set_bytes(
                7,
                std::mem::size_of::<IdxArgs>() as u64,
                (&idx as *const IdxArgs).cast(),
            );
            enc.set_buffer(8, Some(&xub), 0);
            if dense_rows || id_grid || (batched && kernel.ends_with("_mv")) {
                enc.dispatch_thread_groups(
                    MTLSize::new(
                        (n_out as u64 * lpr as u64).div_ceil(128),
                        rows as u64,
                        slots as u64,
                    ),
                    MTLSize::new(128, 1, 1),
                );
            } else {
                enc.dispatch_thread_groups(
                    MTLSize::new(
                        ((rows * n_out * slots) as u64 * lpr as u64).div_ceil(128),
                        1,
                        1,
                    ),
                    MTLSize::new(128, 1, 1),
                );
            }
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);

            // SAFETY: the command completed and `y_mv` is a shared buffer of
            // `rows * y_stride` f32 values.
            let mv_s = unsafe {
                std::slice::from_raw_parts(y_mv.contents().cast::<f32>(), rows * y_stride)
            };
            let mut max_rel = 0.0f32;
            for (i, (&a, &b)) in ref_s.iter().zip(mv_s).enumerate() {
                if i % y_stride >= slots * n_out {
                    assert!(b.is_nan(), "{kernel} wrote into row padding at {i}");
                    continue;
                }
                let err = (a - b).abs();
                let rel = err / a.abs().max(1.0);
                max_rel = max_rel.max(rel);
                assert!(
                    a.is_finite() && b.is_finite() && rel < 1e-5,
                    "{kernel}(lpr={lpr},swiglu={swiglu},idg={id_grid})[{i}]: {b} vs {a} (err {err}, rel {rel})"
                );
            }
            assert!(max_rel < 1e-5);
        }
    }
}

/// Verify `RopeStyle::Norm` (`rope_norm == 1`) across all Metal RoPE-bearing
/// kernels:
/// - `qk_prep` (`hd = 128`, full `rot_dim = 128` and partial `rot_dim = 64`,
///   with `has_qk_norm = 1` and `has_bias = 1`),
/// - `qk_prep_batch` (`m = 17`, `hd = 128`, full & partial rotary),
/// - `attend_mm_fq` and `attend_mm_fq_db` (`m = 29`, `hd = 128`, full & partial
///   rotary, `has_qk_norm = 1`, `has_bias = 1`) vs `qk_prep_batch` + `attend_mm`
///   and CPU reference,
/// - `qk_prep256` and `qk_prep_batch256` (`hd = 256`, `rot_dim = 64`,
///   `gate_in_q = 1`, `has_qk_norm = 1`).
#[test]
fn rope_norm_metal_kernels_match_cpu_reference() {
    #[repr(C)]
    struct QkPrepArgs {
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        kv_dim: u32,
        eps: f32,
        pos: u32,
        has_qk_norm: u32,
        rot_dim: u32,
        k_base: u64,
        v_base: u64,
        has_bias: u32,
        rope_norm: u32,
    }
    #[repr(C)]
    struct FqPrepArgs {
        eps: f32,
        has_qk_norm: u32,
        rot_dim: u32,
        has_bias: u32,
        n_kv_heads: u32,
        wait_base: u32,
        rope_norm: u32,
        pad0: u32,
    }
    #[repr(C)]
    struct QkPrep256Args {
        n_heads: u32,
        n_kv_heads: u32,
        kv_dim: u32,
        eps: f32,
        pos: u32,
        has_qk_norm: u32,
        rot_dim: u32,
        gate_in_q: u32,
        k_base: u64,
        v_base: u64,
        rope_norm: u32,
        pad0: u32,
    }
    #[repr(C)]
    struct QkPrepBatch256Args {
        n_heads: u32,
        n_kv_heads: u32,
        kv_dim: u32,
        eps: f32,
        base: u32,
        has_qk_norm: u32,
        rot_dim: u32,
        gate_in_q: u32,
        k_base: u64,
        v_base: u64,
        rope_norm: u32,
        pad0: u32,
    }

    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(allpaka_backend::gpu::KERNELS, &CompileOptions::new())
        .unwrap();
    let pipe = |name: &str| {
        let f = lib.get_function(name, None).unwrap();
        device.new_compute_pipeline_state_with_function(&f).unwrap()
    };
    let buffer = |p, n| device.new_buffer_with_data(p, n, MTLResourceOptions::StorageModeShared);

    use allpaka_backend::ops::{self, f16};

    // 1. hd=64 and 128: qk_prep, qk_prep_batch, attend_mm_fq, attend_mm_fq_db.
    let n_heads = 8usize;
    let n_kv_heads = 2usize;
    let eps = 1e-6f32;
    for (hd, rot_dim) in [(128usize, 128usize), (128, 64), (64, 64)] {
        let q_dim = n_heads * hd;
        let kv_dim = n_kv_heads * hd;
        let rot_h = rot_dim / 2;
        let qw: Vec<f32> = (0..hd).map(|i| 0.8 + (i as f32) * 0.003).collect();
        let kw: Vec<f32> = (0..hd).map(|i| 0.9 + (i as f32) * 0.002).collect();
        let qb: Vec<f32> = (0..q_dim)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.01)
            .collect();
        let kb: Vec<f32> = (0..kv_dim)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.01)
            .collect();
        let vb: Vec<f32> = (0..kv_dim)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.01)
            .collect();

        let cpu_prep_row = |q_src: &[f32], k_src: &[f32], v_src: &[f32], rope: &[[f32; 2]]| {
            let mut q_ref = q_src.to_vec();
            let mut k_ref = k_src.to_vec();
            let mut v_ref = v_src.to_vec();
            for (dst, b) in q_ref.iter_mut().zip(&qb) {
                *dst += b;
            }
            for (dst, b) in k_ref.iter_mut().zip(&kb) {
                *dst += b;
            }
            for (dst, b) in v_ref.iter_mut().zip(&vb) {
                *dst += b;
            }
            for h in 0..n_heads {
                let sl = &mut q_ref[h * hd..(h + 1) * hd];
                ops::rmsnorm(sl, &qw, eps);
                ops::rope_norm_cached_from_array(sl, rope);
            }
            for h in 0..n_kv_heads {
                let sl = &mut k_ref[h * hd..(h + 1) * hd];
                ops::rmsnorm(sl, &kw, eps);
                ops::rope_norm_cached_from_array(sl, rope);
            }
            let k_f16: Vec<u16> = k_ref.iter().map(|&x| f16::scalar_from_f32(x)).collect();
            let v_f16: Vec<u16> = v_ref.iter().map(|&x| f16::scalar_from_f32(x)).collect();
            (q_ref, k_f16, v_f16)
        };

        // 1a. Single-row `qk_prep`.
        let q0: Vec<f32> = (0..q_dim)
            .map(|i| ((i * 53 + 7) % 101) as f32 * 0.02 - 1.0)
            .collect();
        let k0: Vec<f32> = (0..kv_dim)
            .map(|i| ((i * 41 + 9) % 89) as f32 * 0.02 - 0.9)
            .collect();
        let v0: Vec<f32> = (0..kv_dim)
            .map(|i| ((i * 37 + 13) % 83) as f32 * 0.02 - 0.8)
            .collect();
        let rope0: Vec<[f32; 2]> = (0..rot_h)
            .map(|i| {
                let ang = 0.031 * (i as f32 + 1.0);
                [ang.sin(), ang.cos()]
            })
            .collect();
        let (q_want, k_want, v_want) = cpu_prep_row(&q0, &k0, &v0, &rope0);

        let pos = 5u32;
        let cap = 16usize;
        let q_buf = buffer(q0.as_ptr().cast(), (q0.len() * 4) as u64);
        let k_buf = buffer(k0.as_ptr().cast(), (k0.len() * 4) as u64);
        let v_buf = buffer(v0.as_ptr().cast(), (v0.len() * 4) as u64);
        let cache = device.new_buffer(
            (2 * cap * kv_dim * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let qb_buf = buffer(qb.as_ptr().cast(), (qb.len() * 4) as u64);
        let kb_buf = buffer(kb.as_ptr().cast(), (kb.len() * 4) as u64);
        let vb_buf = buffer(vb.as_ptr().cast(), (vb.len() * 4) as u64);
        let qa = QkPrepArgs {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: hd as u32,
            kv_dim: kv_dim as u32,
            eps,
            pos,
            has_qk_norm: 1,
            rot_dim: rot_dim as u32,
            k_base: 0,
            v_base: (cap * kv_dim) as u64,
            has_bias: 1,
            rope_norm: 1,
        };
        let p_qk = pipe("qk_prep");
        let cmd = queue.new_command_buffer();
        let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
        enc.set_compute_pipeline_state(&p_qk);
        enc.set_buffer(0, Some(&q_buf), 0);
        enc.set_buffer(1, Some(&k_buf), 0);
        enc.set_buffer(2, Some(&v_buf), 0);
        enc.set_buffer(3, Some(&cache), 0);
        enc.set_bytes(
            4,
            std::mem::size_of::<QkPrepArgs>() as u64,
            (&qa as *const QkPrepArgs).cast(),
        );
        enc.set_bytes(5, (hd * 4) as u64, qw.as_ptr().cast());
        enc.set_bytes(6, (hd * 4) as u64, kw.as_ptr().cast());
        enc.set_bytes(7, (rot_h * 8) as u64, rope0.as_ptr().cast());
        enc.set_buffer(8, Some(&qb_buf), 0);
        enc.set_buffer(9, Some(&kb_buf), 0);
        enc.set_buffer(10, Some(&vb_buf), 0);
        enc.dispatch_thread_groups(
            MTLSize::new((n_heads + 2 * n_kv_heads) as u64, 1, 1),
            MTLSize::new(32, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);

        // SAFETY: the command completed and both buffers are shared
        // allocations of the reserved sizes read here.
        let q_got = unsafe { std::slice::from_raw_parts(q_buf.contents().cast::<f32>(), q_dim) };
        // SAFETY: same completed command and reserved size.
        let cache_u16 =
            unsafe { std::slice::from_raw_parts(cache.contents().cast::<u16>(), 2 * cap * kv_dim) };
        for (i, (&g, &w)) in q_got.iter().zip(&q_want).enumerate() {
            assert!(
                (g - w).abs() < 2e-5,
                "qk_prep(rot_dim={rot_dim}) q[{i}]: {g} vs {w}"
            );
        }
        let k_off = pos as usize * kv_dim;
        let v_off = (cap + pos as usize) * kv_dim;
        for i in 0..kv_dim {
            let gk = f16::to_f32(cache_u16[k_off + i]);
            let wk = f16::to_f32(k_want[i]);
            assert!(
                (gk - wk).abs() < 2e-3,
                "qk_prep(rot_dim={rot_dim}) k[{i}]: {gk} vs {wk}"
            );
            let gv = f16::to_f32(cache_u16[v_off + i]);
            let wv = f16::to_f32(v_want[i]);
            assert_eq!(gv.to_bits(), wv.to_bits());
        }

        // 1b. Batched `qk_prep_batch` + `attend_mm` vs `attend_mm_fq` + `attend_mm_fq_db`
        //     and CPU causal attention reference.
        let base = 19usize;
        let m = 29usize;
        let total_pos = base + m;
        let kv_cap = 64usize;
        let mut kv_prefix = vec![0u16; 2 * kv_cap * kv_dim];
        for r in 0..base {
            for d in 0..kv_dim {
                let kv = (((r * 61 + d * 17) % 103) as f32 - 51.0) * 0.015;
                let vv = (((r * 47 + d * 29) % 97) as f32 - 48.0) * 0.017;
                kv_prefix[r * kv_dim + d] = f16::scalar_from_f32(kv);
                kv_prefix[(kv_cap + r) * kv_dim + d] = f16::scalar_from_f32(vv);
            }
        }
        let qm: Vec<f32> = (0..m * q_dim)
            .map(|i| ((i * 53 + 7) % 101) as f32 * 0.019 - 0.95)
            .collect();
        let km: Vec<f32> = (0..m * kv_dim)
            .map(|i| ((i * 41 + 9) % 89) as f32 * 0.018 - 0.8)
            .collect();
        let vm: Vec<f32> = (0..m * kv_dim)
            .map(|i| ((i * 37 + 13) % 83) as f32 * 0.017 - 0.7)
            .collect();
        let ropes_m: Vec<[f32; 2]> = (0..m * rot_h)
            .map(|i| {
                let ang = 0.017 * (i as f32 + 1.0);
                [ang.sin(), ang.cos()]
            })
            .collect();

        // CPU reference: prep each row into kv_cpu, then run causal GQA attention.
        let mut kv_cpu = kv_prefix.clone();
        let mut q_cpu = vec![0.0f32; m * q_dim];
        for r in 0..m {
            let (qr, kr, vr) = cpu_prep_row(
                &qm[r * q_dim..(r + 1) * q_dim],
                &km[r * kv_dim..(r + 1) * kv_dim],
                &vm[r * kv_dim..(r + 1) * kv_dim],
                &ropes_m[r * rot_h..(r + 1) * rot_h],
            );
            q_cpu[r * q_dim..(r + 1) * q_dim].copy_from_slice(&qr);
            kv_cpu[(base + r) * kv_dim..(base + r + 1) * kv_dim].copy_from_slice(&kr);
            kv_cpu[(kv_cap + base + r) * kv_dim..(kv_cap + base + r + 1) * kv_dim]
                .copy_from_slice(&vr);
        }
        let scale = (hd as f32).sqrt().recip();
        let group = n_heads / n_kv_heads;
        let mut attn_cpu = vec![0.0f32; m * q_dim];
        for r in 0..m {
            let n_pos = base + r + 1;
            for qh in 0..n_heads {
                let kvh = qh / group;
                let qv: Vec<f32> = q_cpu[r * q_dim + qh * hd..r * q_dim + (qh + 1) * hd]
                    .iter()
                    .map(|&x| f16::to_f32(f16::scalar_from_f32(x)))
                    .collect();
                let mut scores = vec![0.0f32; n_pos];
                let mut mx = f32::NEG_INFINITY;
                for (t, sc_out) in scores.iter_mut().enumerate() {
                    let ks = &kv_cpu[t * kv_dim + kvh * hd..t * kv_dim + (kvh + 1) * hd];
                    let dot: f32 = qv
                        .iter()
                        .zip(ks)
                        .map(|(&q_e, &k_e)| q_e * f16::to_f32(k_e))
                        .sum();
                    let s = dot * scale;
                    *sc_out = s;
                    mx = mx.max(s);
                }
                let mut den = 0.0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    den += *s;
                }
                let out_sl = &mut attn_cpu[r * q_dim + qh * hd..r * q_dim + (qh + 1) * hd];
                for (t, &wgt) in scores.iter().enumerate() {
                    let p = wgt / den;
                    let vs = &kv_cpu
                        [(kv_cap + t) * kv_dim + kvh * hd..(kv_cap + t) * kv_dim + (kvh + 1) * hd];
                    for d in 0..hd {
                        out_sl[d] += p * f16::to_f32(vs[d]);
                    }
                }
            }
        }

        // Two-dispatch GPU path (`qk_prep_batch` + `attend_mm_db`).
        let qm_b = buffer(qm.as_ptr().cast(), (qm.len() * 4) as u64);
        let km_b = buffer(km.as_ptr().cast(), (km.len() * 4) as u64);
        let vm_b = buffer(vm.as_ptr().cast(), (vm.len() * 4) as u64);
        let ropes_b = buffer(ropes_m.as_ptr().cast(), (ropes_m.len() * 8) as u64);
        let kv_sep = buffer(kv_prefix.as_ptr().cast(), (kv_prefix.len() * 2) as u64);
        let out_sep = device.new_buffer(
            (m * q_dim * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let qba = QkPrepArgs {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: hd as u32,
            kv_dim: kv_dim as u32,
            eps,
            pos: base as u32,
            has_qk_norm: 1,
            rot_dim: rot_dim as u32,
            k_base: 0,
            v_base: (kv_cap * kv_dim) as u64,
            has_bias: 1,
            rope_norm: 1,
        };
        let p_qkb = pipe("qk_prep_batch");
        let p_amm = pipe(if hd == 64 {
            "attend_mm64"
        } else {
            "attend_mm_db"
        });
        let k_base = 0u64;
        let v_base = (kv_cap * kv_dim) as u64;
        let kv_dim32 = kv_dim as u32;
        let hd32 = hd as u32;
        let base32 = base as u32;
        let group32 = group as u32;
        let heads32 = n_heads as u32;
        let rows32 = m as u32;

        let cmd = queue.new_command_buffer();
        let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
        enc.set_compute_pipeline_state(&p_qkb);
        enc.set_buffer(0, Some(&qm_b), 0);
        enc.set_buffer(1, Some(&km_b), 0);
        enc.set_buffer(2, Some(&vm_b), 0);
        enc.set_buffer(3, Some(&kv_sep), 0);
        enc.set_bytes(
            4,
            std::mem::size_of::<QkPrepArgs>() as u64,
            (&qba as *const QkPrepArgs).cast(),
        );
        enc.set_bytes(5, (hd * 4) as u64, qw.as_ptr().cast());
        enc.set_bytes(6, (hd * 4) as u64, kw.as_ptr().cast());
        enc.set_buffer(7, Some(&ropes_b), 0);
        enc.set_buffer(8, Some(&qb_buf), 0);
        enc.set_buffer(9, Some(&kb_buf), 0);
        enc.set_buffer(10, Some(&vb_buf), 0);
        enc.dispatch_thread_groups(
            MTLSize::new((n_heads + 2 * n_kv_heads) as u64, m as u64, 1),
            MTLSize::new(32, 1, 1),
        );
        enc.set_compute_pipeline_state(&p_amm);
        enc.set_buffer(0, Some(&kv_sep), 0);
        enc.set_buffer(1, Some(&kv_sep), 0);
        enc.set_buffer(2, Some(&qm_b), 0);
        enc.set_buffer(3, Some(&out_sep), 0);
        enc.set_bytes(4, 4, (&kv_dim32 as *const u32).cast());
        enc.set_bytes(5, 4, (&hd32 as *const u32).cast());
        enc.set_bytes(6, 4, (&base32 as *const u32).cast());
        enc.set_bytes(7, 4, (&group32 as *const u32).cast());
        enc.set_bytes(8, 4, (&scale as *const f32).cast());
        enc.set_bytes(9, 8, (&k_base as *const u64).cast());
        enc.set_bytes(10, 8, (&v_base as *const u64).cast());
        enc.set_bytes(11, 4, (&heads32 as *const u32).cast());
        enc.set_bytes(12, 4, (&rows32 as *const u32).cast());
        enc.dispatch_thread_groups(
            MTLSize::new(n_heads as u64, (m as u64).div_ceil(8), 1),
            MTLSize::new(128, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);

        // SAFETY: the command completed and `out_sep` is a shared buffer of
        // `m * q_dim` f32 values.
        let sep_s =
            unsafe { std::slice::from_raw_parts(out_sep.contents().cast::<f32>(), m * q_dim) };
        for (i, (&g, &w)) in sep_s.iter().zip(&attn_cpu).enumerate() {
            assert!(
                (g - w).abs() < 2e-3,
                "qk_prep_batch+attend_mm(rot_dim={rot_dim})[{i}]: {g} vs cpu {w}"
            );
        }

        if hd == 64 {
            continue;
        }
        // Fused `attend_mm_fq` and `attend_mm_fq_db` must match `sep_s` and CPU!
        let qm_raw_b = buffer(qm.as_ptr().cast(), (qm.len() * 4) as u64);
        let km_raw_b = buffer(km.as_ptr().cast(), (km.len() * 4) as u64);
        let vm_raw_b = buffer(vm.as_ptr().cast(), (vm.len() * 4) as u64);
        let pa = FqPrepArgs {
            eps,
            has_qk_norm: 1,
            rot_dim: rot_dim as u32,
            has_bias: 1,
            n_kv_heads: n_kv_heads as u32,
            wait_base: 0,
            rope_norm: 1,
            pad0: 0,
        };
        for kname in ["attend_mm_fq", "attend_mm_fq_db"] {
            let kv_fq = buffer(kv_prefix.as_ptr().cast(), (kv_prefix.len() * 2) as u64);
            let sync = device.new_buffer(256, MTLResourceOptions::StorageModeShared);
            // SAFETY: `sync` was just allocated with 256 bytes of shared memory
            // and is not bound to any command buffer yet.
            unsafe { std::ptr::write_bytes(sync.contents().cast::<u8>(), 0, 256) };
            let out_fq = device.new_buffer(
                (m * q_dim * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            let p_fq = pipe(kname);
            let cmd = queue.new_command_buffer();
            let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
            enc.set_compute_pipeline_state(&p_fq);
            enc.set_buffer(0, Some(&kv_fq), 0);
            enc.set_buffer(1, Some(&kv_fq), 0);
            enc.set_buffer(2, Some(&qm_raw_b), 0);
            enc.set_buffer(3, Some(&out_fq), 0);
            enc.set_bytes(4, 4, (&kv_dim32 as *const u32).cast());
            enc.set_bytes(5, 4, (&hd32 as *const u32).cast());
            enc.set_bytes(6, 4, (&base32 as *const u32).cast());
            enc.set_bytes(7, 4, (&group32 as *const u32).cast());
            enc.set_bytes(8, 4, (&scale as *const f32).cast());
            enc.set_bytes(9, 8, (&k_base as *const u64).cast());
            enc.set_bytes(10, 8, (&v_base as *const u64).cast());
            enc.set_bytes(11, 4, (&heads32 as *const u32).cast());
            enc.set_bytes(12, 4, (&rows32 as *const u32).cast());
            enc.set_buffer(13, Some(&km_raw_b), 0);
            enc.set_buffer(14, Some(&vm_raw_b), 0);
            enc.set_bytes(
                15,
                std::mem::size_of::<FqPrepArgs>() as u64,
                (&pa as *const FqPrepArgs).cast(),
            );
            enc.set_bytes(16, (hd * 4) as u64, qw.as_ptr().cast());
            enc.set_bytes(17, (hd * 4) as u64, kw.as_ptr().cast());
            enc.set_buffer(18, Some(&ropes_b), 0);
            enc.set_buffer(19, Some(&qb_buf), 0);
            enc.set_buffer(20, Some(&kb_buf), 0);
            enc.set_buffer(21, Some(&vb_buf), 0);
            enc.set_buffer(22, Some(&sync), 0);
            enc.dispatch_thread_groups(
                MTLSize::new(n_heads as u64, (m as u64).div_ceil(8), 1),
                MTLSize::new(128, 1, 1),
            );
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed, "{kname}");

            // SAFETY: the command completed and `out_fq` is a shared buffer of
            // `m * q_dim` f32 values.
            let fq_s =
                unsafe { std::slice::from_raw_parts(out_fq.contents().cast::<f32>(), m * q_dim) };
            for (i, (&a, &b)) in sep_s.iter().zip(fq_s).enumerate() {
                assert!(
                    a.is_finite() && b.is_finite() && a.to_bits() == b.to_bits(),
                    "{kname}(rot_dim={rot_dim})[{i}]: {b} != {a}"
                );
            }
            // SAFETY: the command completed and `kv_sep` is a shared buffer of
            // `total_pos * kv_dim` u16 values.
            let kv_sep_s = unsafe {
                std::slice::from_raw_parts(kv_sep.contents().cast::<u16>(), total_pos * kv_dim)
            };
            // SAFETY: the second cache has the same reserved size.
            let kv_fq_s = unsafe {
                std::slice::from_raw_parts(kv_fq.contents().cast::<u16>(), total_pos * kv_dim)
            };
            assert_eq!(kv_sep_s, kv_fq_s, "{kname} K cache mismatch");
        }
    }

    // Wide heads use partial adjacent pairs for Qwen and full split
    // halves for Gemma. Exercise the one-row and batched encoders.
    for rot256 in [64usize, 256] {
        let norm = rot256 == 64;
        let hd256 = 256usize;
        let rot_h256 = rot256 / 2;
        let n_h256 = 4usize;
        let n_kv256 = 2usize;
        let q_dim256 = n_h256 * hd256;
        let kv_dim256 = n_kv256 * hd256;
        let m256 = 5usize;
        let cap256 = 16usize;
        let qw256: Vec<f32> = (0..hd256).map(|i| 0.85 + (i as f32) * 0.001).collect();
        let kw256: Vec<f32> = (0..hd256).map(|i| 0.92 + (i as f32) * 0.001).collect();
        let qg_in: Vec<f32> = (0..m256 * n_h256 * 2 * hd256)
            .map(|i| ((i * 43 + 5) % 97) as f32 * 0.02 - 0.95)
            .collect();
        let k256_in: Vec<f32> = (0..m256 * kv_dim256)
            .map(|i| ((i * 31 + 11) % 89) as f32 * 0.02 - 0.88)
            .collect();
        let v256_in: Vec<f32> = (0..m256 * kv_dim256)
            .map(|i| ((i * 29 + 3) % 83) as f32 * 0.02 - 0.82)
            .collect();
        let ropes256: Vec<[f32; 2]> = (0..m256 * rot_h256)
            .map(|i| {
                let ang = 0.023 * (i as f32 + 1.0);
                [ang.sin(), ang.cos()]
            })
            .collect();

        // Compare single-token `qk_prep256` on row 0 and batched `qk_prep_batch256` on all m256 rows.
        let qg_b0 = buffer(qg_in.as_ptr().cast(), (n_h256 * 2 * hd256 * 4) as u64);
        let k_b0 = buffer(k256_in.as_ptr().cast(), (kv_dim256 * 4) as u64);
        let v_b0 = buffer(v256_in.as_ptr().cast(), (kv_dim256 * 4) as u64);
        let cache256_0 = device.new_buffer(
            (2 * cap256 * kv_dim256 * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let q_out0 =
            device.new_buffer((q_dim256 * 4) as u64, MTLResourceOptions::StorageModeShared);
        let g_out0 =
            device.new_buffer((q_dim256 * 4) as u64, MTLResourceOptions::StorageModeShared);
        let a256_0 = QkPrep256Args {
            n_heads: n_h256 as u32,
            n_kv_heads: n_kv256 as u32,
            kv_dim: kv_dim256 as u32,
            eps,
            pos: 3,
            has_qk_norm: 1,
            rot_dim: rot256 as u32,
            gate_in_q: 1,
            k_base: 0,
            v_base: (cap256 * kv_dim256) as u64,
            rope_norm: u32::from(norm),
            pad0: 0,
        };

        let qg_bm = buffer(qg_in.as_ptr().cast(), (qg_in.len() * 4) as u64);
        let k_bm = buffer(k256_in.as_ptr().cast(), (k256_in.len() * 4) as u64);
        let v_bm = buffer(v256_in.as_ptr().cast(), (v256_in.len() * 4) as u64);
        let ropes256_b = buffer(ropes256.as_ptr().cast(), (ropes256.len() * 8) as u64);
        let cache256_m = device.new_buffer(
            (2 * cap256 * kv_dim256 * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let q_outm = device.new_buffer(
            (m256 * q_dim256 * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let g_outm = device.new_buffer(
            (m256 * q_dim256 * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let a256_m = QkPrepBatch256Args {
            n_heads: n_h256 as u32,
            n_kv_heads: n_kv256 as u32,
            kv_dim: kv_dim256 as u32,
            eps,
            base: 3,
            has_qk_norm: 1,
            rot_dim: rot256 as u32,
            gate_in_q: 1,
            k_base: 0,
            v_base: (cap256 * kv_dim256) as u64,
            rope_norm: u32::from(norm),
            pad0: 0,
        };

        let p256 = pipe("qk_prep256");
        let pb256 = pipe("qk_prep_batch256");
        let cmd = queue.new_command_buffer();
        let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
        enc.set_compute_pipeline_state(&p256);
        enc.set_buffer(0, Some(&qg_b0), 0);
        enc.set_buffer(1, Some(&k_b0), 0);
        enc.set_buffer(2, Some(&v_b0), 0);
        enc.set_buffer(3, Some(&cache256_0), 0);
        enc.set_bytes(
            4,
            std::mem::size_of::<QkPrep256Args>() as u64,
            (&a256_0 as *const QkPrep256Args).cast(),
        );
        enc.set_bytes(5, (hd256 * 4) as u64, qw256.as_ptr().cast());
        enc.set_bytes(6, (hd256 * 4) as u64, kw256.as_ptr().cast());
        enc.set_bytes(7, (rot_h256 * 8) as u64, ropes256.as_ptr().cast());
        enc.set_buffer(8, Some(&q_out0), 0);
        enc.set_buffer(9, Some(&g_out0), 0);
        enc.dispatch_thread_groups(
            MTLSize::new((n_h256 + 2 * n_kv256) as u64, 1, 1),
            MTLSize::new(32, 1, 1),
        );

        enc.set_compute_pipeline_state(&pb256);
        enc.set_buffer(0, Some(&qg_bm), 0);
        enc.set_buffer(1, Some(&k_bm), 0);
        enc.set_buffer(2, Some(&v_bm), 0);
        enc.set_buffer(3, Some(&cache256_m), 0);
        enc.set_bytes(
            4,
            std::mem::size_of::<QkPrepBatch256Args>() as u64,
            (&a256_m as *const QkPrepBatch256Args).cast(),
        );
        enc.set_bytes(5, (hd256 * 4) as u64, qw256.as_ptr().cast());
        enc.set_bytes(6, (hd256 * 4) as u64, kw256.as_ptr().cast());
        enc.set_buffer(7, Some(&ropes256_b), 0);
        enc.set_buffer(8, Some(&q_outm), 0);
        enc.set_buffer(9, Some(&g_outm), 0);
        enc.dispatch_thread_groups(
            MTLSize::new((n_h256 + 2 * n_kv256) as u64, m256 as u64, 1),
            MTLSize::new(32, 1, 1),
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);

        // SAFETY: the command completed and each buffer below is a shared
        // allocation of the reserved size read here.
        let q0_s = unsafe { std::slice::from_raw_parts(q_out0.contents().cast::<f32>(), q_dim256) };
        // SAFETY: same completed command and reserved size.
        let g0_s = unsafe { std::slice::from_raw_parts(g_out0.contents().cast::<f32>(), q_dim256) };
        // SAFETY: same completed command and reserved size.
        let qm_s =
            unsafe { std::slice::from_raw_parts(q_outm.contents().cast::<f32>(), m256 * q_dim256) };
        // SAFETY: same completed command and reserved size.
        let gm_s =
            unsafe { std::slice::from_raw_parts(g_outm.contents().cast::<f32>(), m256 * q_dim256) };
        // SAFETY: same completed command and reserved size.
        let c0_s = unsafe {
            std::slice::from_raw_parts(cache256_0.contents().cast::<u16>(), 2 * cap256 * kv_dim256)
        };
        // SAFETY: same completed command and reserved size.
        let cm_s = unsafe {
            std::slice::from_raw_parts(cache256_m.contents().cast::<u16>(), 2 * cap256 * kv_dim256)
        };

        for r in 0..m256 {
            let rope_r = &ropes256[r * rot_h256..(r + 1) * rot_h256];
            for h in 0..n_h256 {
                let src = &qg_in[(r * n_h256 + h) * 2 * hd256..];
                let mut q_ref = src[..hd256].to_vec();
                ops::rmsnorm(&mut q_ref, &qw256, eps);
                if norm {
                    ops::rope_norm_cached_from_array(&mut q_ref, rope_r);
                } else {
                    ops::rope_neox_cached_from_array(&mut q_ref, rope_r);
                }
                // Non-interleaved Q is rounded to half before attention.
                let q_tol = if norm { 2e-5 } else { 1e-3 };
                let g_ref = &src[hd256..2 * hd256];
                let q_got = &qm_s[r * q_dim256 + h * hd256..r * q_dim256 + (h + 1) * hd256];
                let g_got = &gm_s[r * q_dim256 + h * hd256..r * q_dim256 + (h + 1) * hd256];
                for d in 0..hd256 {
                    assert!(
                        (q_got[d] - q_ref[d]).abs() < q_tol,
                        "qk_prep_batch256 r={r} h={h} d={d}: {} vs {}",
                        q_got[d],
                        q_ref[d]
                    );
                    assert_eq!(g_got[d].to_bits(), g_ref[d].to_bits());
                }
                if r == 0 {
                    for d in 0..hd256 {
                        assert_eq!(q0_s[h * hd256 + d].to_bits(), q_got[d].to_bits());
                        assert_eq!(g0_s[h * hd256 + d].to_bits(), g_got[d].to_bits());
                    }
                }
            }
            let pos = 3 + r;
            for kh in 0..n_kv256 {
                let src = &k256_in[r * kv_dim256 + kh * hd256..r * kv_dim256 + (kh + 1) * hd256];
                let mut k_ref = src.to_vec();
                ops::rmsnorm(&mut k_ref, &kw256, eps);
                if norm {
                    ops::rope_norm_cached_from_array(&mut k_ref, rope_r);
                } else {
                    ops::rope_neox_cached_from_array(&mut k_ref, rope_r);
                }
                for d in 0..hd256 {
                    let got_u16 = cm_s[pos * kv_dim256 + kh * hd256 + d];
                    let got = f16::to_f32(got_u16);
                    let want = f16::to_f32(f16::scalar_from_f32(k_ref[d]));
                    assert!(
                        (got - want).abs() < 2e-3,
                        "qk_prep_batch256 K r={r} kh={kh} d={d}: {got} vs {want}"
                    );
                    if r == 0 {
                        assert_eq!(c0_s[pos * kv_dim256 + kh * hd256 + d], got_u16);
                    }
                }
            }
        }
    }
}

/// Characterization test for the unified `dq_fmt` ABI codes (`0..=10`) shared
/// between Rust (`gpu/common.rs::dq_fmt`) and Metal (`embed_row_f32_dtoken` /
/// `mmllp_qkv_mixed`) against CPU `QuantMat::row`.
#[test]
fn embed_row_f32_dtoken_all_formats_match_cpu_dequant() {
    use allpaka_backend::{gpu, QuantMat};
    use allpaka_dtype::GgmlType;

    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(gpu::KERNELS, &CompileOptions::new())
        .unwrap();
    let fun = lib.get_function("embed_row_f32_dtoken", None).unwrap();
    let pipe = device
        .new_compute_pipeline_state_with_function(&fun)
        .unwrap();

    let n_in = 512usize;
    let vocab = 5usize;
    let tok_hist: [u32; 4] = [0, 3, 1, 4];
    let tok_idx: u32 = 1; // picks row 3
    let picked_row = tok_hist[tok_idx as usize] as usize;
    let w_base: u64 = 64; // non-zero offset to verify w_base pointer math

    let formats: [(u32, GgmlType, &[usize]); 11] = [
        (0, GgmlType::Q4K, &[0, 2]),
        (1, GgmlType::Q5K, &[0, 2]),
        (2, GgmlType::Q6K, &[208]),
        (3, GgmlType::Q8_0, &[0]),
        (4, GgmlType::Q2K, &[80, 82]),
        (5, GgmlType::Q3K, &[108]),
        (6, GgmlType::Q5_0, &[0]),
        (7, GgmlType::F16, &[]),
        (8, GgmlType::F32, &[]),
        (9, GgmlType::BF16, &[]),
        (10, GgmlType::Iq4Nl, &[0]),
    ];

    let tok_buf = device.new_buffer_with_data(
        tok_hist.as_ptr().cast(),
        (tok_hist.len() * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );

    for (fmt, ty, scale_offs) in formats {
        let be = ty.block_elements().unwrap() as usize;
        let bb = ty.block_bytes().unwrap() as usize;
        let row_bytes = (n_in / be) * bb;
        let mut raw = vec![0u8; w_base as usize + vocab * row_bytes];
        let payload = &mut raw[w_base as usize..];
        match ty {
            GgmlType::F32 => {
                for (i, chunk) in payload.chunks_exact_mut(4).enumerate() {
                    let v = ((i * 37 + 11) % 101) as f32 * 0.03125 - 1.5;
                    chunk.copy_from_slice(&v.to_le_bytes());
                }
            }
            GgmlType::F16 => {
                for (i, chunk) in payload.chunks_exact_mut(2).enumerate() {
                    let v = ((i * 41 + 7) % 97) as f32 * 0.03125 - 1.5;
                    let bits = allpaka_backend::ops::f16::scalar_from_f32(v);
                    chunk.copy_from_slice(&bits.to_le_bytes());
                }
            }
            GgmlType::BF16 => {
                for (i, chunk) in payload.chunks_exact_mut(2).enumerate() {
                    let v = ((i * 43 + 5) % 89) as f32 * 0.0625 - 2.5;
                    let bits = (v.to_bits() >> 16) as u16;
                    chunk.copy_from_slice(&bits.to_le_bytes());
                }
            }
            _ => {
                for (i, b) in payload.iter_mut().enumerate() {
                    *b = (i.wrapping_mul(73).wrapping_add(19 + fmt as usize * 13)) as u8;
                }
                for blk in payload.chunks_exact_mut(bb) {
                    for (si, &off) in scale_offs.iter().enumerate() {
                        let code: u16 = if si == 0 { 0x211f } else { 0x191f };
                        blk[off..off + 2].copy_from_slice(&code.to_le_bytes());
                    }
                }
            }
        }

        let qm = QuantMat::new(&raw[w_base as usize..], ty, vocab, n_in).unwrap();
        let want = qm.row(picked_row).unwrap();

        let wb = device.new_buffer_with_data(
            raw.as_ptr().cast(),
            raw.len() as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let out_buf = device.new_buffer(
            ((n_in + 32) * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        // SAFETY: `out_buf` was just allocated with `n_in + 32` f32 values of
        // shared memory and is not bound to any command yet.
        unsafe {
            std::slice::from_raw_parts_mut(out_buf.contents().cast::<f32>(), n_in + 32)
                .fill(-9999.0);
        }

        let n_in_u32 = n_in as u32;
        let rb_u32 = row_bytes as u32;
        let n_tg = if fmt <= 5 {
            n_in.div_ceil(256) as u64
        } else {
            n_in.div_ceil(32) as u64
        };

        let cmd = queue.new_command_buffer();
        let enc = cmd.compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial);
        enc.set_compute_pipeline_state(&pipe);
        enc.set_buffer(0, Some(&wb), 0);
        enc.set_buffer(1, Some(&out_buf), 0);
        enc.set_bytes(2, 4, (&n_in_u32 as *const u32).cast());
        enc.set_bytes(3, 8, (&w_base as *const u64).cast());
        enc.set_bytes(4, 4, (&rb_u32 as *const u32).cast());
        enc.set_bytes(5, 4, (&fmt as *const u32).cast());
        enc.set_buffer(6, Some(&tok_buf), 0);
        enc.set_bytes(7, 4, (&tok_idx as *const u32).cast());
        enc.dispatch_thread_groups(MTLSize::new(n_tg, 1, 1), MTLSize::new(32, 1, 1));
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);

        // SAFETY: the command completed and `out_buf` is a shared buffer of
        // `n_in + 32` f32 values.
        let got =
            unsafe { std::slice::from_raw_parts(out_buf.contents().cast::<f32>(), n_in + 32) };
        for i in 0..n_in {
            let diff = (got[i] - want[i]).abs();
            assert!(
                diff <= 1e-6,
                "dq_fmt={fmt} ({ty:?}) col {i}: gpu {} vs cpu {} (diff {diff})",
                got[i],
                want[i]
            );
        }
        for (i, &val) in got[n_in..n_in + 32].iter().enumerate() {
            assert_eq!(
                val,
                -9999.0,
                "dq_fmt={fmt} ({ty:?}) wrote past n_in at {}",
                n_in + i
            );
        }
    }
}

/// Regression for D4 (`ffn_grouped.rs` GLM router bias restaging):
/// two fused-prefill MoE layers in one chunk with distinct `r.bias` slices
/// must each route with their own bias (in `onebuf`, `defer`, and
/// `route_pick` modes) rather than clobbering layer 0 with layer 1's bias.
#[test]
fn multi_layer_router_bias_restaging_does_not_clobber_earlier_layers() {
    use allpaka_backend::gpu;
    use allpaka_dtype::GgmlType;

    let Some(device) = Device::system_default() else {
        return;
    };
    drop(device);

    if std::env::var_os("ALLPAKA_TEST_MOE_BIAS_CHILD").is_none() {
        let exe = std::env::current_exe().expect("current_exe");
        for (env_k, env_v) in [("ALLPAKA_PF_ONEBUF", "0"), ("ALLPAKA_NO_ROUTE_FUSED", "1")] {
            let output = std::process::Command::new(&exe)
                .args([
                    "--exact",
                    "multi_layer_router_bias_restaging_does_not_clobber_earlier_layers",
                ])
                .env(env_k, env_v)
                .env("ALLPAKA_TEST_MOE_BIAS_CHILD", "1")
                .output()
                .expect("spawn child moe bias test");
            assert!(
                output.status.success(),
                "{env_k}={env_v} child failed ({:?}): {}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }

    const PAGE: usize = 16384;
    let hidden = 512usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let hd = 128usize;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    let ffn = 256usize;
    let n_expert = 4usize;
    let n_used = 1usize;
    let m = 18usize;
    let eps = 1e-6f32;
    let scale = (hd as f32).sqrt().recip();

    let region_bytes = 8 << 20;
    let layout = std::alloc::Layout::from_size_align(region_bytes, PAGE).unwrap();
    // SAFETY: the layout has a non-zero size and a power-of-two alignment; the
    // pointer is checked for null below and freed with the same layout later.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!ptr.is_null());
    // SAFETY: `ptr` owns `region_bytes` zeroed bytes and lives until the
    // matching `dealloc`; nothing else aliases the slice while it is used.
    let region = unsafe { std::slice::from_raw_parts_mut(ptr, region_bytes) };

    let mut cur = 0usize;
    let alloc_qmat = |region: &mut [u8],
                      cur: &mut usize,
                      ty: GgmlType,
                      rows: usize,
                      cols: usize,
                      seed: u8|
     -> (usize, usize) {
        let be = if ty == GgmlType::Q8_0 { 32 } else { 256 };
        let bb = match ty {
            GgmlType::Q4K => 144,
            GgmlType::Q6K => 210,
            GgmlType::Q8_0 => 34,
            _ => unreachable!(),
        };
        let len = rows * cols / be * bb;
        let off = *cur;
        let mut st = 0x9E37_79B9_7F4A_7C15u64 ^ (seed as u64 + 1).wrapping_mul(0x517cc1b727220a95);
        for b in region[off..off + len].iter_mut() {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (st >> 56) as u8;
        }
        let d_bits = 0x1400u16.to_le_bytes(); // ~0.000244: keeps multi-layer activations far from f16 overflow
        let dmin_bits = 0x0C00u16.to_le_bytes(); // d / 4
        for blk in region[off..off + len].chunks_exact_mut(bb) {
            match ty {
                GgmlType::Q4K => {
                    blk[0..2].copy_from_slice(&d_bits);
                    blk[2..4].copy_from_slice(&dmin_bits);
                }
                GgmlType::Q6K => blk[208..210].copy_from_slice(&d_bits),
                GgmlType::Q8_0 => blk[0..2].copy_from_slice(&d_bits),
                _ => unreachable!(),
            }
        }
        *cur = (*cur + len + 4095) & !4095;
        (off, len)
    };
    let alloc_f32 = |region: &mut [u8], cur: &mut usize, vals: &[f32]| -> (usize, usize) {
        let len = vals.len() * 4;
        let off = *cur;
        for (i, &v) in vals.iter().enumerate() {
            region[off + i * 4..off + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        *cur = (*cur + len + 4095) & !4095;
        (off, len)
    };

    let wq = alloc_qmat(region, &mut cur, GgmlType::Q4K, q_dim, hidden, 1);
    let wk = alloc_qmat(region, &mut cur, GgmlType::Q4K, kv_dim, hidden, 2);
    let wv = alloc_qmat(region, &mut cur, GgmlType::Q6K, kv_dim, hidden, 3);
    let wo = alloc_qmat(region, &mut cur, GgmlType::Q4K, hidden, q_dim, 4);
    let gate_exps = alloc_qmat(region, &mut cur, GgmlType::Q4K, n_expert * ffn, hidden, 5);
    let up_exps = alloc_qmat(region, &mut cur, GgmlType::Q4K, n_expert * ffn, hidden, 6);
    let down_exps = alloc_qmat(region, &mut cur, GgmlType::Q6K, n_expert * hidden, ffn, 7);
    // Boost expert 2 scales relative to expert 0 so choosing expert 0 vs 2 produces
    // unmistakably distinct residual outputs while staying bounded in f16.
    let exp_down_stride = hidden * (ffn / 256) * 210;
    let exp2_start = down_exps.0 + 2 * exp_down_stride;
    for blk in region[exp2_start..exp2_start + exp_down_stride].chunks_exact_mut(210) {
        blk[208..210].copy_from_slice(&0x2400u16.to_le_bytes());
    }

    let ones = vec![1.0f32; hidden];
    let attn_norm = alloc_f32(region, &mut cur, &ones);
    let ffn_norm = alloc_f32(region, &mut cur, &ones);
    let router_w: Vec<f32> = (0..n_expert * hidden)
        .map(|i| ((i % 13) as f32 - 6.0) * 1e-4)
        .collect();
    let router = alloc_f32(region, &mut cur, &router_w);
    assert!(cur <= region_bytes);

    let weights: &'static [u8] = region;
    assert!(gpu::attach(weights), "Metal attach must succeed");

    let cap = 32usize;
    let kv_elems = 4 * cap * kv_dim;
    let kv_bytes = (kv_elems * 2 + PAGE - 1) & !(PAGE - 1);
    let kv_layout = std::alloc::Layout::from_size_align(kv_bytes, PAGE).unwrap();
    // SAFETY: `kv_layout` is non-zero and page-aligned; the pointer is checked
    // for null below and freed with this layout after `gpu_kv` is dropped.
    let kv_ptr = unsafe { std::alloc::alloc_zeroed(kv_layout) };
    assert!(!kv_ptr.is_null());
    // SAFETY: `kv_ptr` owns `kv_bytes` zeroed bytes from the allocation above
    // and lives until `dealloc`; nothing aliases the slice while it is used.
    let kv_slice = unsafe { std::slice::from_raw_parts_mut(kv_ptr, kv_bytes) };
    // SAFETY: `kv_ptr` stays alive until `dealloc` after `drop(gpu_kv)`.
    let gpu_kv = unsafe { gpu::wrap_region(kv_slice) }.expect("page-aligned KV must wrap");

    let xs: Vec<f32> = (0..m * hidden)
        .map(|i| ((i * 19 + 3) % 53) as f32 * 0.03 - 0.75)
        .collect();
    let ropes = vec![[0.0f32, 1.0f32]; m * (hd / 2)];
    let bias0 = [20.0f32, -20.0, -20.0, -20.0];
    let bias1 = [-20.0f32, -20.0, 20.0, -20.0];

    let step_layer = |layer_idx: usize, bias: &[f32]| {
        let k_off = layer_idx * 2 * cap * kv_dim;
        let v_off = k_off + cap * kv_dim;
        let attn_out = gpu::prefill_attn_block(&gpu::PrefillAttnReq {
            wq: (GgmlType::Q4K, &weights[wq.0..wq.0 + wq.1], q_dim),
            wk: (GgmlType::Q4K, &weights[wk.0..wk.0 + wk.1], kv_dim),
            wv: (GgmlType::Q6K, &weights[wv.0..wv.0 + wv.1], kv_dim),
            wo: (GgmlType::Q4K, &weights[wo.0..wo.0 + wo.1], hidden),
            hs: &xs,
            m,
            q_norm: None,
            k_norm: None,
            ropes: &ropes,
            rot_dim: hd,
            rope_norm: false,
            gate_in_q: false,
            attn_bias: None,
            eps,
            cache: &gpu_kv,
            k_off,
            v_off,
            kv_dim,
            head_dim: hd,
            n_heads,
            n_kv_heads: n_kv,
            base: 0,
            scale,
            fusion: Some(gpu::PrefillFusion {
                attn_norm: &weights[attn_norm.0..attn_norm.0 + attn_norm.1],
                ffn_norm: &weights[ffn_norm.0..ffn_norm.0 + ffn_norm.1],
                router: &weights[router.0..router.0 + router.1],
                n_expert,
                post_attn_norm: &[],
            }),
            multi: None,
        })
        .expect("fused prefill_attn_block must succeed");
        assert!(attn_out.is_empty());

        let ffn_out = gpu::ffn_batch_grouped(&gpu::GroupedFfnReq {
            gate: (
                GgmlType::Q4K,
                &weights[gate_exps.0..gate_exps.0 + gate_exps.1],
            ),
            up: (GgmlType::Q4K, &weights[up_exps.0..up_exps.0 + up_exps.1]),
            down: (
                GgmlType::Q6K,
                &weights[down_exps.0..down_exps.0 + down_exps.1],
            ),
            n_expert,
            hidden,
            ffn,
            groups: &[],
            x: &[],
            tok: &[],
            total_rows: m * n_used,
            fused: Some(gpu::GroupedCombine {
                tok_off: &[],
                hit_row: &[],
                hit_w: &[],
                m,
                next_norm: None,
                post_norm: None,
                gelu: false,
            }),
            shared: None,
            route: Some(gpu::GroupedRoute {
                n_used,
                norm: false,
                scale: 1.0,
                bias: Some(bias),
                sigmoid: true,
            }),
            relu2: false,
        })
        .expect("fused ffn_batch_grouped must succeed");
        assert!(ffn_out.is_empty());
    };

    // Ground truth: run Layer 0 and Layer 1 in separate prefill chunks so each
    // layer's router bias is guaranteed isolated on the GPU.
    let mut mid = xs.clone();
    gpu::prefill_begin(&xs).unwrap();
    step_layer(0, &bias0);
    gpu::prefill_end(&mut mid).unwrap();

    let mut want = mid.clone();
    gpu::prefill_begin(&mid).unwrap();
    step_layer(1, &bias1);
    gpu::prefill_end(&mut want).unwrap();

    // Control: both layers forced to bias1 (the old cross-layer clobber bug).
    let mut wrong_mid = xs.clone();
    gpu::prefill_begin(&xs).unwrap();
    step_layer(0, &bias1);
    gpu::prefill_end(&mut wrong_mid).unwrap();
    let mut wrong = wrong_mid.clone();
    gpu::prefill_begin(&wrong_mid).unwrap();
    step_layer(1, &bias1);
    gpu::prefill_end(&mut wrong).unwrap();
    assert!(
        want.iter().all(|v| v.is_finite()) && wrong.iter().all(|v| v.is_finite()),
        "synthetic MoE fixture overflowed to non-finite values"
    );
    let max_wrong_diff = want
        .iter()
        .zip(&wrong)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_wrong_diff > 1e-2,
        "test fixture did not separate expert 0 vs expert 2 (diff={max_wrong_diff})"
    );

    // Target: both layers in one prefill chunk with distinct per-layer biases.
    let mut got = xs.clone();
    gpu::prefill_begin(&xs).unwrap();
    step_layer(0, &bias0);
    step_layer(1, &bias1);
    gpu::prefill_end(&mut got).unwrap();

    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() < 1e-5,
            "multi-layer bias restaging clobber at [{i}]: got {g} vs want {w}"
        );
    }

    drop(gpu_kv);
    // SAFETY: `kv_ptr` came from `alloc_zeroed(kv_layout)` and its last user,
    // `gpu_kv`, was just dropped.
    unsafe { std::alloc::dealloc(kv_ptr, kv_layout) };
}
