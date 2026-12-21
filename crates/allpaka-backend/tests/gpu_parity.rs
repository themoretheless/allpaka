//! GPU kernels against the CPU reference on synthetic weights.
//!
//! `gpu::attach` normally wraps a model's mmap; here it wraps a page-aligned
//! allocation filled with pseudo-random quantised blocks, which lets the
//! Metal kernels run on data the CPU path can independently recompute. The
//! same matrix is opened twice: once inside the attached region (GPU path)
//! and once as a heap copy (the GPU declines foreign bytes, so the fused CPU
//! kernels produce the reference).

#![cfg(target_os = "macos")]

use allpaka_backend::{gpu, QuantMat};
use allpaka_dtype::GgmlType;

const PAGE: usize = 16384;

/// Geometry of the fused-FFN test's matrices.
const FFN_HIDDEN: usize = 512;
const FFN_WIDTH: usize = 256;
const FFN_GATE_OFF: usize = 12 << 20;
const FFN_UP_OFF: usize = 16 << 20;
const FFN_DOWN_OFF: usize = 20 << 20;
const SMALL_SCALE_OFF: usize = 43 << 20;

/// Every matrix the tests read from the region: type, byte offset, rows, row
/// width. Their scale fields are tamed once, before the region is attached and
/// shared, so no test ever writes to it. `check_parity` refuses a matrix that
/// is not listed here.
const MATRICES: &[(GgmlType, usize, usize, usize)] = &[
    (GgmlType::Q5_0, (37 << 20) + (256 << 10), 33, 768),
    (GgmlType::Iq4Nl, 7 << 20, 65, 1408),
    (GgmlType::Iq4Nl, 23 << 20, 33, 10944),
    (GgmlType::Q8_0, 0, 64, 1024),
    (GgmlType::Q8_0, 1 << 20, 64, 1024),
    (GgmlType::Q2K, 2 << 20, 48, 1024),
    (GgmlType::Q2K, 3 << 20, 48, 1024),
    (GgmlType::Q2K, 37 << 20, 64, 1024),
    (GgmlType::F32, 39 << 20, 128, 2048),
    (GgmlType::F32, 41 << 20, 128, 2048),
    (GgmlType::Q2K, 31 << 20, 48, 1024),
    (GgmlType::Q3K, 24 << 20, 48, 1024),
    (GgmlType::Q3K, 26 << 20, 48, 1024),
    (GgmlType::Q3K, 27 << 20, 49, 1536),
    (GgmlType::Q3K, 29 << 20, 33, 768),
    (GgmlType::Q3K, 36 << 20, 17, 4096),
    (GgmlType::Q4K, 4 << 20, 48, 1024),
    (GgmlType::Q4K, 5 << 20, 48, 1024),
    (GgmlType::Q4K, 32 << 20, 48, 1024),
    (GgmlType::Q4K, 33 << 20, 64, 1024),
    (GgmlType::Q4K, 35 << 20, 48, 1024),
    (GgmlType::Q4K, 33 << 20, 48, 768),
    (GgmlType::Q4K, 34 << 20, 48, 768),
    (GgmlType::Q4K, SMALL_SCALE_OFF, 17, 256),
    (GgmlType::Q5K, 28 << 20, 48, 1024),
    (GgmlType::Q5K, 30 << 20, 48, 1024),
    (GgmlType::Q5K, 25 << 20, 47, 768),
    (GgmlType::Q5K, 38 << 20, 64, 4096),
    (GgmlType::Q6K, 6 << 20, 48, 1024),
    (GgmlType::Q6K, 8 << 20, 48, 1024),
    (GgmlType::Q6K, 9 << 20, 33, 768),
    (GgmlType::Q6K, 10 << 20, 17, 4096),
    (GgmlType::Q6K, 11 << 20, 49, 12288),
    (GgmlType::Q2K, 13 << 20, 4 * 1536, FFN_HIDDEN),
    (GgmlType::Q2K, 17 << 20, 4 * 1536, FFN_HIDDEN),
    (GgmlType::Iq4Nl, 21 << 20, 4 * FFN_HIDDEN, 384),
    (GgmlType::Iq4Nl, 68 << 20, 4 * FFN_HIDDEN, 1536),
    (GgmlType::Q4K, FFN_GATE_OFF, 4 * FFN_WIDTH, FFN_HIDDEN),
    (GgmlType::Q4K, FFN_UP_OFF, 4 * FFN_WIDTH, FFN_HIDDEN),
    (GgmlType::Q6K, FFN_DOWN_OFF, 4 * FFN_HIDDEN, FFN_WIDTH),
    (GgmlType::Q5K, 22 << 20, 4 * FFN_HIDDEN, FFN_WIDTH),
];

/// Leaked page-aligned region the tests attach to the GPU once.
/// None when the host has no Metal device (GitHub-hosted runners): the GPU
/// tests then report SKIP instead of failing.
fn attached_region() -> Option<&'static [u8]> {
    use std::sync::OnceLock;
    static REGION: OnceLock<Option<&'static [u8]>> = OnceLock::new();
    REGION
        .get_or_init(|| {
            let len = 72 << 20;
            let layout = std::alloc::Layout::from_size_align(len, PAGE).unwrap();
            // SAFETY: the layout has a non-zero size and a power-of-two
            // alignment; the pointer is checked for null below and kept in the
            // static region for the rest of the process.
            let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
            assert!(!ptr.is_null());
            // SAFETY: `ptr` is from `alloc_zeroed`, so every byte is initialised. `ptr` is non-null
            // (asserted), owns `len` bytes at `PAGE` alignment and is leaked, so the `'static`
            // slice stored in `REGION` is valid for the rest of the process; `OnceLock` runs this
            // once.
            let region = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
            // Deterministic pseudo-random bytes: valid quant blocks for every
            // format under test (any bit pattern decodes; f16 scales are tamed
            // right after, per matrix).
            let mut state = 0x243F_6A88_85A3_08D3u64;
            for b in region.iter_mut() {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *b = (state >> 56) as u8;
            }
            for &(ty, off, rows, n_in) in MATRICES {
                tame_scales(region, ty, off, rows, n_in);
            }
            // Only the second 32-value subblock is nonzero. Its high
            // nibble represents 1. Dividing the half scale by 16 before
            // widening it would drop the bottom bits of 0x0407.
            for block in region[SMALL_SCALE_OFF..SMALL_SCALE_OFF + 17 * 144].chunks_exact_mut(144) {
                block.fill(0);
                block[..2].copy_from_slice(&0x0407u16.to_le_bytes());
                block[5] = 1;
                block[16..48].fill(0x10);
            }
            init_rope_norm_fixtures(Some(region));
            init_embed_fixtures(Some(region));
            if !gpu::attach(region) {
                eprintln!("SKIP: no Metal device; parity tests need one");
                return None;
            }
            Some(&*region)
        })
        .as_ref()
        .copied()
}

/// Overwrite every f16 scale field in the region's blocks with small sane
/// values, so dot products stay finite (random f16 bits include inf/NaN).
fn tame_scales(region: &mut [u8], ty: GgmlType, off: usize, rows: usize, n_in: usize) {
    // F32 has no scales; the random bytes themselves would be inf/NaN soup,
    // so the whole tensor is rewritten with small finite values instead.
    if ty == GgmlType::F32 {
        for (i, c) in region[off..off + rows * n_in * 4]
            .chunks_exact_mut(4)
            .enumerate()
        {
            c.copy_from_slice(&(((i % 61) as f32 - 30.0) * 0.03).to_le_bytes());
        }
        return;
    }
    let (bb, scale_offs): (usize, &[usize]) = match ty {
        GgmlType::Q5_0 => (22, &[0]),
        GgmlType::Iq4Nl => (18, &[0]),
        GgmlType::Q8_0 => (34, &[0]),
        GgmlType::Q2K => (84, &[80, 82]),
        GgmlType::Q3K => (110, &[108]),
        GgmlType::Q4K => (144, &[0, 2]),
        GgmlType::Q5K => (176, &[0, 2]),
        GgmlType::Q6K => (210, &[208]),
        _ => unreachable!(),
    };
    let be = ty.block_elements().unwrap() as usize;
    let row_bytes = n_in / be * bb;
    // 0.01 in f16.
    let half = 0x211Fu16.to_le_bytes();
    for r in 0..rows {
        for blk in 0..n_in / be {
            for &so in scale_offs {
                let at = off + r * row_bytes + blk * bb + so;
                region[at] = half[0];
                region[at + 1] = half[1];
            }
        }
    }
}

fn check_parity(ty: GgmlType, n_out: usize, n_in: usize, m: usize, off: usize) {
    let Some(region) = attached_region() else {
        return;
    };
    assert!(
        MATRICES.contains(&(ty, off, n_out, n_in)),
        "{ty:?} {n_out}x{n_in} at {off} is not in MATRICES, so its scales were never tamed"
    );

    let bytes = ty.expected_bytes(n_out * n_in).unwrap();
    let inside = &region[off..off + bytes];
    let copy = inside.to_vec();

    let on_gpu = QuantMat::new(inside, ty, n_out, n_in).unwrap();
    let on_cpu = QuantMat::new(&copy, ty, n_out, n_in).unwrap();

    let x: Vec<f32> = (0..m * n_in)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.005)
        .collect();
    let got = on_gpu.matmul(&x, m).unwrap();
    // The reference is dequantise-then-dot in f32: QuantMat::matmul on the
    // CPU now quantises activations to Q8 (an approximation of its own), so
    // it cannot arbitrate the GPU's exact f32 arithmetic.
    //
    // The short kernels use float through row 16. The larger tiled
    // kernels stage weights and activations in half. The reference
    // applies the same roundings, so the tolerance stays tight and still
    // catches indexing bugs - a wrong element is orders of magnitude out,
    // half rounding a fraction of a percent.
    let short = m <= 16
        && matches!(
            ty,
            GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
                | GgmlType::Q8_0
                | GgmlType::Q2K
                | GgmlType::Q3K
                | GgmlType::Q5_0
                | GgmlType::Iq4Nl
        );
    let round = |v: f32| -> f32 {
        use allpaka_backend::ops::f16;
        if m >= 16 && !short {
            f16::to_f32(f16::scalar_from_f32(v))
        } else {
            v
        }
    };
    let x_ref: Vec<f32> = x.iter().map(|&v| round(v)).collect();
    let mut want = vec![0f32; m * n_out];
    for j in 0..n_out {
        let row: Vec<f32> = on_cpu.row(j).unwrap().iter().map(|&v| round(v)).collect();
        for i in 0..m {
            let xi = &x_ref[i * n_in..(i + 1) * n_in];
            want[i * n_out + j] = row.iter().zip(xi).map(|(a, b)| a * b).sum();
        }
    }

    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() < 1e-2 + 2e-3 * w.abs(),
            "{ty:?} m={m} element {i}: gpu {g} vs cpu {w}"
        );
    }
}

#[test]
fn short_host_routed_experts_match_single_token_reductions() {
    let Some(region) = attached_region() else {
        return;
    };
    for (down_ty, down_off, ffn) in [
        (GgmlType::Q4K, FFN_GATE_OFF, FFN_WIDTH),
        (GgmlType::Q5K, 22 << 20, FFN_WIDTH),
        (GgmlType::Q6K, FFN_DOWN_OFF, FFN_WIDTH),
        (GgmlType::Iq4Nl, 21 << 20, 384),
        // Expert width, then the two sides of the paired-dot threshold.
        (GgmlType::Iq4Nl, 68 << 20, 1408),
        (GgmlType::Iq4Nl, 68 << 20, 1504),
        (GgmlType::Iq4Nl, 68 << 20, 1536),
    ] {
        let hidden = FFN_HIDDEN;
        let (gate_ty, gate_off, up_off) = if down_ty == GgmlType::Iq4Nl {
            (GgmlType::Q2K, 13 << 20, 17 << 20)
        } else {
            (GgmlType::Q4K, FFN_GATE_OFF, FFN_UP_OFF)
        };
        let gate_bytes = gate_ty.expected_bytes(hidden * ffn).unwrap();
        let down_bytes = down_ty.expected_bytes(hidden * ffn).unwrap();
        let gate = &region[gate_off..gate_off + 4 * gate_bytes];
        let up = &region[up_off..up_off + 4 * gate_bytes];
        let down = &region[down_off..down_off + 4 * down_bytes];
        let x: Vec<_> = (0..5 * hidden)
            .map(|i| (i % 67) as f32 * 0.00031 - 0.01)
            .collect();
        // Multiple tokens hit an expert. The table order, output row order
        // and source token order are all different.
        let tok = [4, 1, 3, 2, 0, 4, 0, 1, 2, 3];
        let mut req = gpu::GroupedFfnReq {
            gate: (gate_ty, gate),
            up: (gate_ty, up),
            down: (down_ty, down),
            n_expert: 4,
            hidden,
            ffn,
            groups: &[[1, 3, 2], [3, 5, 5], [0, 0, 3]],
            x: &x,
            tok: &tok,
            total_rows: tok.len(),
            fused: None,
            shared: None,
            route: None,
            relu2: false,
        };
        let got = gpu::ffn_batch_grouped(&req).unwrap();
        let separate: Vec<_> = [0usize, 0, 0, 1, 1, 3, 3, 3, 3, 3]
            .into_iter()
            .zip(tok)
            .map(|(id, token)| {
                let t = token as usize;
                gpu::FfnReq {
                    gate_ty,
                    gate_w: &gate[id * gate_bytes..(id + 1) * gate_bytes],
                    up_ty: gate_ty,
                    up_w: &up[id * gate_bytes..(id + 1) * gate_bytes],
                    down_ty,
                    down_w: &down[id * down_bytes..(id + 1) * down_bytes],
                    hidden,
                    ffn,
                    x: &x[t * hidden..(t + 1) * hidden],
                    m: 1,
                }
            })
            .collect();
        let expected: Vec<_> = gpu::ffn_batch(&separate)
            .unwrap()
            .into_iter()
            .flatten()
            .collect();
        assert_eq!(got.len(), expected.len());
        for (i, (a, b)) in got.iter().zip(&expected).enumerate() {
            assert!(
                a.is_finite() && a.to_bits() == b.to_bits(),
                "{down_ty:?} at {i}: {a} vs {b}"
            );
        }
        req.groups = &[[0, 0, 9], [1, 8, 2]];
        assert!(gpu::ffn_batch_grouped(&req).is_none());
        req.groups = &[[4, 0, 10]];
        assert!(gpu::ffn_batch_grouped(&req).is_none());
        req.groups = &[[0, 0, 10]];
        req.tok = &[0, 0, 1, 2, 3, 4, 3, 1, 0, 5];
        assert!(gpu::ffn_batch_grouped(&req).is_none());
    }
}

/// Nemotron-H's gateless routed experts, `down(relu(up x)^2)`, grouped by
/// expert in one submission, against dequant-and-compute in f32.
#[test]
fn relu2_grouped_experts_match_cpu_reference() {
    let Some(region) = attached_region() else {
        return;
    };
    let (hidden, ffn, n_expert) = (FFN_HIDDEN, FFN_WIDTH, 4);
    let up_bytes = GgmlType::Q4K.expected_bytes(hidden * ffn).unwrap();
    let down_bytes = GgmlType::Q6K.expected_bytes(hidden * ffn).unwrap();
    let up_all = &region[FFN_UP_OFF..FFN_UP_OFF + n_expert * up_bytes];
    let down_all = &region[FFN_DOWN_OFF..FFN_DOWN_OFF + n_expert * down_bytes];
    let up = QuantMat::new(up_all, GgmlType::Q4K, n_expert * ffn, hidden).unwrap();
    let down = QuantMat::new(down_all, GgmlType::Q6K, n_expert * hidden, ffn).unwrap();
    let x: Vec<f32> = (0..5 * hidden)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.005)
        .collect();
    let tok = [4u32, 1, 3, 2, 0, 4, 0, 1, 2, 3];
    let groups = [[1, 3, 2], [3, 5, 5], [0, 0, 3]];
    let got = QuantMat::relu2_grouped(&up, &down, n_expert, hidden, ffn, &groups, &x, &tok)
        .expect("GPU must take the grouped ReLU^2 experts");
    assert_eq!(got.len(), tok.len() * hidden);
    let mut expert = [0usize; 10];
    for [e, start, rows] in groups {
        expert[start as usize..(start + rows) as usize].fill(e as usize);
    }
    for (slot, &t) in tok.iter().enumerate() {
        let e = expert[slot];
        let xi = &x[t as usize * hidden..(t as usize + 1) * hidden];
        let act: Vec<f32> = (0..ffn)
            .map(|j| {
                let u: f32 = up
                    .row(e * ffn + j)
                    .unwrap()
                    .iter()
                    .zip(xi)
                    .map(|(a, b)| a * b)
                    .sum();
                u.max(0.0).powi(2)
            })
            .collect();
        for j in 0..hidden {
            let row = down.row(e * hidden + j).unwrap();
            let w: f32 = row.iter().zip(&act).map(|(a, b)| a * b).sum();
            // Both stages stage their inputs in half: bound the error by
            // the magnitude of the terms, not of their (cancelling) sum.
            let mag: f32 = row.iter().zip(&act).map(|(a, b)| (a * b).abs()).sum();
            let g = got[slot * hidden + j];
            assert!(
                (g - w).abs() <= 1e-3 + 2e-3 * mag,
                "slot {slot} expert {e} element {j}: gpu {g} vs cpu {w} (terms {mag})"
            );
        }
    }
}

/// The fused gate/up/swiglu/down path against dequant-and-compute in f32.
#[test]
fn fused_ffn_matches_cpu_reference() {
    let Some(region) = attached_region() else {
        return;
    };
    let (hidden, ffn) = (FFN_HIDDEN, FFN_WIDTH);
    let (gate_off, up_off, down_off) = (FFN_GATE_OFF, FFN_UP_OFF, FFN_DOWN_OFF);

    let gate_bytes = ffn * hidden / 256 * 144;
    let down_bytes = hidden * ffn / 256 * 210;
    let gate = QuantMat::new(
        &region[gate_off..gate_off + gate_bytes],
        GgmlType::Q4K,
        ffn,
        hidden,
    )
    .unwrap();
    let up = QuantMat::new(
        &region[up_off..up_off + gate_bytes],
        GgmlType::Q4K,
        ffn,
        hidden,
    )
    .unwrap();
    let down = QuantMat::new(
        &region[down_off..down_off + down_bytes],
        GgmlType::Q6K,
        hidden,
        ffn,
    )
    .unwrap();

    for m in [1usize, 5, 16] {
        let x: Vec<f32> = (0..m * hidden)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.06)
            .collect();
        let got = QuantMat::ffn_many(&[(&gate, &up, &down, x.as_slice())])
            .expect("GPU must take the fused FFN")
            .pop()
            .unwrap();

        // f32 reference from dequantised rows.
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let mut want = vec![0f32; m * hidden];
        let gate_rows: Vec<Vec<f32>> = (0..ffn).map(|j| gate.row(j).unwrap()).collect();
        let up_rows: Vec<Vec<f32>> = (0..ffn).map(|j| up.row(j).unwrap()).collect();
        let down_rows: Vec<Vec<f32>> = (0..hidden).map(|j| down.row(j).unwrap()).collect();
        for i in 0..m {
            let xi = &x[i * hidden..(i + 1) * hidden];
            let act: Vec<f32> = (0..ffn)
                .map(|j| {
                    let g: f32 = gate_rows[j].iter().zip(xi).map(|(a, b)| a * b).sum();
                    let u: f32 = up_rows[j].iter().zip(xi).map(|(a, b)| a * b).sum();
                    silu(g) * u
                })
                .collect();
            for (j, w) in want[i * hidden..(i + 1) * hidden].iter_mut().enumerate() {
                *w = down_rows[j].iter().zip(&act).map(|(a, b)| a * b).sum();
            }
        }
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() < 2e-2 + 1e-2 * w.abs(),
                "fused ffn m={m} element {i}: gpu {g} vs cpu {w}"
            );
        }
    }
}

#[test]
fn short_projections_match_cpu_across_tile_boundaries() {
    // Include an incomplete Q6_K row pair and the transition back to
    // half-precision matrix multiplication for the seventeenth row.
    for m in [2, 3, 5, 8, 9, 15, 16, 17] {
        check_parity(GgmlType::Q2K, 48, 1024, m, 2 << 20);
        check_parity(GgmlType::Q3K, 33, 768, m, 29 << 20);
        check_parity(GgmlType::Q5_0, 33, 768, m, (37 << 20) + (256 << 10));
        check_parity(GgmlType::Q4K, 48, 768, m, 34 << 20);
        check_parity(GgmlType::Q5K, 47, 768, m, 25 << 20);
        check_parity(GgmlType::Q6K, 33, 768, m, 9 << 20);
        check_parity(GgmlType::Q8_0, 64, 1024, m, 0);
    }
}

#[test]
fn iq4_nl_matches_cpu_for_expert_and_dense_widths() {
    for m in [1, 2, 7, 16, 17, 33, 64, 65] {
        check_parity(GgmlType::Iq4Nl, 65, 1408, m, 7 << 20);
        check_parity(GgmlType::Iq4Nl, 33, 10944, m, 23 << 20);
    }
}

#[test]
fn q8_0_matches_cpu_reference() {
    check_parity(GgmlType::Q8_0, 64, 1024, 1, 0);
    check_parity(GgmlType::Q8_0, 64, 1024, 20, 1 << 20);
}

#[test]
fn q2_k_matches_cpu_reference() {
    check_parity(GgmlType::Q2K, 48, 1024, 1, 2 << 20);
    check_parity(GgmlType::Q2K, 48, 1024, 20, 3 << 20);
    check_parity(GgmlType::Q2K, 64, 1024, 64, 37 << 20);
}

/// The F32 tile-matmul: the MoE router's format. Only the mm path exists
/// for it (decode-sized F32 matvecs stay on the CPU by design), so only
/// batched shapes are checked.
#[test]
fn f32_router_matmul_matches_cpu_reference() {
    check_parity(GgmlType::F32, 128, 2048, 64, 39 << 20);
    check_parity(GgmlType::F32, 128, 2048, 33, 41 << 20);
    // 7 rows split as 4+2+1: the odd tiles, all in one batch.
    check_parity(GgmlType::Q2K, 48, 1024, 7, 31 << 20);
}

#[test]
fn q3_k_matches_cpu_reference() {
    check_parity(GgmlType::Q3K, 48, 1024, 1, 24 << 20);
    check_parity(GgmlType::Q3K, 48, 1024, 20, 26 << 20);
    // Six superblocks in the 235B expert down projection, a short final
    // group, and a full-width projection. Exercise the odd last row too.
    check_parity(GgmlType::Q3K, 49, 1536, 1, 27 << 20);
    check_parity(GgmlType::Q3K, 33, 768, 1, 29 << 20);
    check_parity(GgmlType::Q3K, 17, 4096, 1, 36 << 20);
}

#[test]
fn q4_k_matches_cpu_reference() {
    check_parity(GgmlType::Q4K, 48, 1024, 1, 4 << 20);
    check_parity(GgmlType::Q4K, 48, 1024, 20, 5 << 20);
    // The short matrix kernel also handles a partial eight-row tile.
    check_parity(GgmlType::Q4K, 48, 1024, 7, 32 << 20);
    // Two full column tiles of the tile-matmul kernel, and an edge tile in
    // both dimensions at once (48 rows x 33 columns over 32-wide tiles).
    check_parity(GgmlType::Q4K, 64, 1024, 64, 33 << 20);
    check_parity(GgmlType::Q4K, 48, 1024, 33, 35 << 20);
    // 768 wide is 3 blocks per row, the shape of a 30B expert's down
    // projection: the lane group is 4 wide and one of its lanes gets no
    // block at all, so the shuffle reduction has to fold a zero correctly.
    check_parity(GgmlType::Q4K, 48, 768, 1, 33 << 20);
    check_parity(GgmlType::Q4K, 48, 768, 8, 34 << 20);
}

#[test]
fn short_q4_high_nibbles_retain_small_scales() {
    let Some(region) = attached_region() else {
        return;
    };
    let weights = &region[SMALL_SCALE_OFF..SMALL_SCALE_OFF + 17 * 144];
    let expected = 32.0 * allpaka_backend::ops::f16::to_f32(0x0407);
    for m in [3, 8, 9, 16] {
        let x = vec![1.0; m * 256];
        let result = gpu::matvec_batch(&[gpu::MatvecReq {
            ty: GgmlType::Q4K,
            w: weights,
            x: &x,
            n_in: 256,
            n_out: 17,
            m,
        }])
        .expect("short Q4_K on Metal");
        assert_eq!(result[0], vec![expected; 17 * m], "m={m}");
    }
}

#[test]
fn q5_k_matches_cpu_reference() {
    check_parity(GgmlType::Q5K, 48, 1024, 1, 28 << 20);
    check_parity(GgmlType::Q5K, 48, 1024, 20, 30 << 20);
    check_parity(GgmlType::Q5K, 47, 768, 1, 25 << 20);
    check_parity(GgmlType::Q5K, 64, 4096, 1, 38 << 20);
}

#[test]
fn q6_k_matches_cpu_reference() {
    check_parity(GgmlType::Q6K, 48, 1024, 1, 6 << 20);
    check_parity(GgmlType::Q6K, 48, 1024, 20, 8 << 20);
    // An incomplete block pair, a vocabulary projection and a dense FFN.
    check_parity(GgmlType::Q6K, 33, 768, 1, 9 << 20);
    check_parity(GgmlType::Q6K, 17, 4096, 1, 10 << 20);
    check_parity(GgmlType::Q6K, 49, 12288, 1, 11 << 20);
}

struct RopeNormFixtures {
    hidden: usize,
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    q_dim: usize,
    kv_dim: usize,
    ffn: usize,
    vocab: usize,
    eps: f32,
    wq: (usize, usize),
    wk: (usize, usize),
    wv: (usize, usize),
    wo: (usize, usize),
    wo_mha: (usize, usize),
    wg: (usize, usize),
    wu: (usize, usize),
    wd: (usize, usize),
    out: (usize, usize),
    an: (usize, usize),
    fn_: (usize, usize),
    on: (usize, usize),
    attn_norm_f: Vec<f32>,
    ffn_norm_f: Vec<f32>,
    out_norm_f: Vec<f32>,
    q_norm_f: Vec<f32>,
    k_norm_f: Vec<f32>,
}

/// Deterministic layout and (when `region` is `Some`, before `gpu::attach`)
/// initialisation of `[44 MiB .. 56 MiB]` for `rope_norm` and `verify` tests.
fn init_rope_norm_fixtures(mut region: Option<&mut [u8]>) -> RopeNormFixtures {
    let hidden = 512usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let hd = 128usize;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    let ffn = 256usize;
    let vocab = 64usize;
    let eps = 1e-6f32;

    let mut cur = 44 << 20;
    let alloc_qmat = |region: &mut Option<&mut [u8]>,
                      cur: &mut usize,
                      ty: GgmlType,
                      rows: usize,
                      cols: usize|
     -> (usize, usize) {
        let be = if ty == GgmlType::F32 {
            1
        } else if ty == GgmlType::Q8_0 {
            32
        } else {
            256
        };
        let bb = match ty {
            GgmlType::F32 => 4,
            GgmlType::Q8_0 => 34,
            GgmlType::Q4K => 144,
            GgmlType::Q6K => 210,
            _ => unreachable!(),
        };
        let len = rows * cols / be * bb;
        let off = *cur;
        if let Some(rm) = region.as_deref_mut() {
            tame_scales(rm, ty, off, rows, cols);
            // Set dmin ≈ d / 4 on Q4_K so unsigned 4-bit nibbles (mean 7.5) with
            // 6-bit scales/mins (mean 31.5) are zero-centered instead of creating
            // huge rank-1 outputs (~100), and tame Q6_K's signed 8-bit sub-scales
            // (d = 0.001 instead of 0.01) so synthetic V/output magnitudes stay
            // realistic (~10 instead of 20_000, avoiding catastrophic cancellation).
            if ty == GgmlType::Q4K {
                let half_dmin = 0x191Fu16.to_le_bytes(); // 0.0025 (= d / 4)
                for blk in rm[off..off + len].chunks_exact_mut(144) {
                    blk[2..4].copy_from_slice(&half_dmin);
                }
            } else if ty == GgmlType::Q6K {
                let small_d = 0x181Fu16.to_le_bytes(); // ~0.001 in f16
                for blk in rm[off..off + len].chunks_exact_mut(210) {
                    blk[208..210].copy_from_slice(&small_d);
                }
            }
        }
        *cur = (*cur + len + 4095) & !4095;
        (off, len)
    };
    let alloc_f32_vec =
        |region: &mut Option<&mut [u8]>, cur: &mut usize, vals: &[f32]| -> (usize, usize) {
            let len = vals.len() * 4;
            let off = *cur;
            if let Some(rm) = region.as_deref_mut() {
                for (i, &v) in vals.iter().enumerate() {
                    rm[off + i * 4..off + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            *cur = (*cur + len + 4095) & !4095;
            (off, len)
        };

    let wq = alloc_qmat(&mut region, &mut cur, GgmlType::Q4K, q_dim, hidden);
    let wk = alloc_qmat(&mut region, &mut cur, GgmlType::Q4K, kv_dim, hidden);
    let wv = alloc_qmat(&mut region, &mut cur, GgmlType::Q6K, kv_dim, hidden);
    let wo = alloc_qmat(&mut region, &mut cur, GgmlType::Q4K, hidden, q_dim);
    let wo_mha = alloc_qmat(&mut region, &mut cur, GgmlType::Q4K, hidden, kv_dim);
    let wg = alloc_qmat(&mut region, &mut cur, GgmlType::Q4K, ffn, hidden);
    let wu = alloc_qmat(&mut region, &mut cur, GgmlType::Q4K, ffn, hidden);
    let wd = alloc_qmat(&mut region, &mut cur, GgmlType::Q6K, hidden, ffn);
    let out = alloc_qmat(&mut region, &mut cur, GgmlType::Q6K, vocab, hidden);

    let attn_norm_f: Vec<f32> = (0..hidden).map(|i| 0.9 + (i % 31) as f32 * 0.005).collect();
    let ffn_norm_f: Vec<f32> = (0..hidden)
        .map(|i| 0.85 + (i % 29) as f32 * 0.005)
        .collect();
    let out_norm_f: Vec<f32> = (0..hidden)
        .map(|i| 0.95 + (i % 23) as f32 * 0.004)
        .collect();
    let q_norm_f: Vec<f32> = (0..hd).map(|i| 0.88 + i as f32 * 0.001).collect();
    let k_norm_f: Vec<f32> = (0..hd).map(|i| 0.92 + i as f32 * 0.001).collect();
    let an = alloc_f32_vec(&mut region, &mut cur, &attn_norm_f);
    let fn_ = alloc_f32_vec(&mut region, &mut cur, &ffn_norm_f);
    let on = alloc_f32_vec(&mut region, &mut cur, &out_norm_f);
    assert!(
        cur <= (56 << 20),
        "rope_norm fixtures exceeded [44..56 MiB]"
    );

    RopeNormFixtures {
        hidden,
        n_heads,
        n_kv,
        hd,
        q_dim,
        kv_dim,
        ffn,
        vocab,
        eps,
        wq,
        wk,
        wv,
        wo,
        wo_mha,
        wg,
        wu,
        wd,
        out,
        an,
        fn_,
        on,
        attn_norm_f,
        ffn_norm_f,
        out_norm_f,
        q_norm_f,
        k_norm_f,
    }
}

/// Deterministic layout and (when `region` is `Some`, before `gpu::attach`)
/// initialisation of `[58 MiB .. 63 MiB]` for the 10-format GPU embed test.
fn init_embed_fixtures(
    region: Option<&mut [u8]>,
) -> (usize, usize, usize, usize, usize, usize, [GgmlType; 11]) {
    let hidden = 512usize;
    let vocab = 64usize;
    let n_tokens = 6usize;
    let norm_off = 58 << 20;
    let out_off = 59 << 20;
    let embd_base_off = 60 << 20;
    let formats = [
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Q8_0,
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q5_0,
        GgmlType::F16,
        GgmlType::F32,
        GgmlType::BF16,
        GgmlType::Iq4Nl,
    ];
    if let Some(rm) = region {
        for (i, c) in rm[norm_off..norm_off + hidden * 4]
            .chunks_exact_mut(4)
            .enumerate()
        {
            c.copy_from_slice(&(0.75f32 + (i % 7) as f32 * 0.05).to_le_bytes());
        }
        tame_scales(rm, GgmlType::Q4K, out_off, vocab, hidden);
        for (idx, ty) in formats.into_iter().enumerate() {
            let off = embd_base_off + idx * (256 << 10);
            let rb = ty.expected_bytes(hidden).unwrap();
            let total = n_tokens * rb;
            match ty {
                GgmlType::F32 => tame_scales(rm, ty, off, n_tokens, hidden),
                GgmlType::F16 => {
                    for (i, c) in rm[off..off + total].chunks_exact_mut(2).enumerate() {
                        let h = allpaka_dtype::f32_to_f16(((i % 31) as f32 - 15.0) * 0.04);
                        c.copy_from_slice(&h.to_le_bytes());
                    }
                }
                GgmlType::BF16 => {
                    for (i, c) in rm[off..off + total].chunks_exact_mut(2).enumerate() {
                        let b = allpaka_dtype::f32_to_bf16(((i % 29) as f32 - 14.0) * 0.05);
                        c.copy_from_slice(&b.to_le_bytes());
                    }
                }
                GgmlType::Q5_0 => {
                    let half = 0x211Fu16.to_le_bytes();
                    for r in 0..n_tokens {
                        for blk in 0..hidden / 32 {
                            let at = off + r * rb + blk * 22;
                            rm[at] = half[0];
                            rm[at + 1] = half[1];
                        }
                    }
                }
                other => tame_scales(rm, other, off, n_tokens, hidden),
            }
        }
    }
    (
        hidden,
        vocab,
        n_tokens,
        norm_off,
        out_off,
        embd_base_off,
        formats,
    )
}

/// End-to-end GPU vs CPU parity for `RopeStyle::Norm` (`rope_norm: true`)
/// across `QuantMat::prefill_attn_block`, `QuantMat::attn_block`, and
/// `gpu::decode_token` (`m = 1` and `m = 3` verify).
#[test]
fn rope_norm_end_to_end_gpu_paths_match_cpu() {
    use allpaka_backend::ops::{self, f16};

    let Some(region) = attached_region() else {
        return;
    };
    let fx = init_rope_norm_fixtures(None);
    let hidden = fx.hidden;
    let n_heads = fx.n_heads;
    let n_kv = fx.n_kv;
    let hd = fx.hd;
    let q_dim = fx.q_dim;
    let kv_dim = fx.kv_dim;
    let ffn = fx.ffn;
    let vocab = fx.vocab;
    let eps = fx.eps;
    let (wq_off, wq_len) = fx.wq;
    let (wk_off, wk_len) = fx.wk;
    let (wv_off, wv_len) = fx.wv;
    let (wo_off, wo_len) = fx.wo;
    let (wo_mha_off, wo_mha_len) = fx.wo_mha;
    let (wg_off, wg_len) = fx.wg;
    let (wu_off, wu_len) = fx.wu;
    let (wd_off, wd_len) = fx.wd;
    let (out_off, out_len) = fx.out;
    let (an_off, an_len) = fx.an;
    let (fn_off, fn_len) = fx.fn_;
    let (on_off, on_len) = fx.on;
    let attn_norm_f = fx.attn_norm_f;
    let ffn_norm_f = fx.ffn_norm_f;
    let out_norm_f = fx.out_norm_f;
    let q_norm_f = fx.q_norm_f;
    let k_norm_f = fx.k_norm_f;

    let wq_g = QuantMat::new(
        &region[wq_off..wq_off + wq_len],
        GgmlType::Q4K,
        q_dim,
        hidden,
    )
    .unwrap();
    let wk_g = QuantMat::new(
        &region[wk_off..wk_off + wk_len],
        GgmlType::Q4K,
        kv_dim,
        hidden,
    )
    .unwrap();
    let wv_g = QuantMat::new(
        &region[wv_off..wv_off + wv_len],
        GgmlType::Q6K,
        kv_dim,
        hidden,
    )
    .unwrap();
    let wo_g = QuantMat::new(
        &region[wo_off..wo_off + wo_len],
        GgmlType::Q4K,
        hidden,
        q_dim,
    )
    .unwrap();
    let wg_g = QuantMat::new(&region[wg_off..wg_off + wg_len], GgmlType::Q4K, ffn, hidden).unwrap();
    let wu_g = QuantMat::new(&region[wu_off..wu_off + wu_len], GgmlType::Q4K, ffn, hidden).unwrap();
    let wd_g = QuantMat::new(&region[wd_off..wd_off + wd_len], GgmlType::Q6K, hidden, ffn).unwrap();
    let out_g = QuantMat::new(
        &region[out_off..out_off + out_len],
        GgmlType::Q6K,
        vocab,
        hidden,
    )
    .unwrap();

    // Exact dequantised rows for CPU reference.
    let deq =
        |qm: &QuantMat| -> Vec<Vec<f32>> { (0..qm.n_out).map(|j| qm.row(j).unwrap()).collect() };
    let wq_r = deq(&wq_g);
    let wk_r = deq(&wk_g);
    let wv_r = deq(&wv_g);
    let wo_r = deq(&wo_g);
    let wg_r = deq(&wg_g);
    let wu_r = deq(&wu_g);
    let wd_r = deq(&wd_g);
    let out_r = deq(&out_g);
    let dot_rows = |rows: &[Vec<f32>], x: &[f32]| -> Vec<f32> {
        rows.iter()
            .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    };
    let round_f16 = |v: f32| f16::to_f32(f16::scalar_from_f32(v));
    let dot_rows_mm = |rows: &[Vec<f32>], x: &[f32]| -> Vec<f32> {
        let xr: Vec<f32> = x.iter().map(|&v| round_f16(v)).collect();
        rows.iter()
            .map(|r| r.iter().zip(&xr).map(|(&a, &b)| round_f16(a) * b).sum())
            .collect()
    };

    // Page-aligned KV cache wrapped for GPU + separate Vec<u16> for CPU.
    let cap = 256usize;
    let kv_elems = 2 * cap * kv_dim;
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
    let mut cpu_kv = vec![0u16; kv_elems];
    let k_off = 0usize;
    let v_off = cap * kv_dim;
    let scale = (hd as f32).sqrt().recip();
    let group = n_heads / n_kv;

    let inv_freq = ops::rope_inv_freq(hd, 500_000.0);
    let make_ropes = |base: usize, m: usize| -> Vec<[f32; 2]> {
        let mut out = Vec::with_capacity(m * (hd / 2));
        let mut buf = Vec::new();
        for r in 0..m {
            ops::rope_sin_cos((base + r) as u32, &inv_freq, &mut buf);
            out.extend(buf.iter().map(|&(s, c)| [s, c]));
        }
        out
    };

    let cpu_attn_step =
        |h_in: &[f32], pos: usize, rope: &[[f32; 2]], kv: &mut [u16], mm_half: bool| -> Vec<f32> {
            let proj = |rows: &[Vec<f32>], x: &[f32]| {
                if mm_half {
                    dot_rows_mm(rows, x)
                } else {
                    dot_rows(rows, x)
                }
            };
            let mut q = proj(&wq_r, h_in);
            let mut k = proj(&wk_r, h_in);
            let v = proj(&wv_r, h_in);
            for h in 0..n_heads {
                let sl = &mut q[h * hd..(h + 1) * hd];
                ops::rmsnorm(sl, &q_norm_f, eps);
                ops::rope_norm_cached_from_array(sl, rope);
                if mm_half {
                    for qe in sl.iter_mut() {
                        *qe = round_f16(*qe);
                    }
                }
            }
            for h in 0..n_kv {
                let sl = &mut k[h * hd..(h + 1) * hd];
                ops::rmsnorm(sl, &k_norm_f, eps);
                ops::rope_norm_cached_from_array(sl, rope);
            }
            for d in 0..kv_dim {
                kv[k_off + pos * kv_dim + d] = f16::scalar_from_f32(k[d]);
                kv[v_off + pos * kv_dim + d] = f16::scalar_from_f32(v[d]);
            }
            let n_pos = pos + 1;
            let mut attn = vec![0.0f32; q_dim];
            for qh in 0..n_heads {
                let kvh = qh / group;
                let qv = &q[qh * hd..(qh + 1) * hd];
                let mut sc = vec![0.0f32; n_pos];
                let mut mx = f32::NEG_INFINITY;
                for t in 0..n_pos {
                    let ks =
                        &kv[k_off + t * kv_dim + kvh * hd..k_off + t * kv_dim + (kvh + 1) * hd];
                    let s = qv
                        .iter()
                        .zip(ks)
                        .map(|(&qe, &ke)| qe * f16::to_f32(ke))
                        .sum::<f32>()
                        * scale;
                    sc[t] = s;
                    mx = mx.max(s);
                }
                let mut den = 0.0f32;
                for s in &mut sc {
                    *s = (*s - mx).exp();
                    den += *s;
                }
                let dst = &mut attn[qh * hd..(qh + 1) * hd];
                for (t, &wgt) in sc.iter().enumerate() {
                    let p = wgt / den;
                    let vs =
                        &kv[v_off + t * kv_dim + kvh * hd..v_off + t * kv_dim + (kvh + 1) * hd];
                    for d in 0..hd {
                        dst[d] += p * f16::to_f32(vs[d]);
                    }
                }
            }
            proj(&wo_r, &attn)
        };

    // 1. Prefill (`m = 18`, `rope_norm = true`) via `QuantMat::prefill_attn_block`.
    let m_pf = 18usize;
    let hs_pf: Vec<f32> = (0..m_pf * hidden)
        .map(|i| ((i * 29 + 5) % 67) as f32 * 0.02 - 0.65)
        .collect();
    let ropes_pf = make_ropes(0, m_pf);
    let got_pf = QuantMat::prefill_attn_block(
        &wq_g,
        &wk_g,
        &wv_g,
        &wo_g,
        &hs_pf,
        m_pf,
        Some(&q_norm_f),
        Some(&k_norm_f),
        &ropes_pf,
        hd,
        true,
        false,
        None,
        eps,
        &gpu_kv,
        (k_off, v_off),
        (kv_dim, hd, n_heads, n_kv),
        0,
        scale,
        None,
        None,
    )
    .expect("GPU must accept prefill_attn_block with rope_norm=true");

    let mut want_pf = vec![0.0f32; m_pf * hidden];
    for r in 0..m_pf {
        let out_r_vec = cpu_attn_step(
            &hs_pf[r * hidden..(r + 1) * hidden],
            r,
            &ropes_pf[r * (hd / 2)..(r + 1) * (hd / 2)],
            &mut cpu_kv,
            true,
        );
        want_pf[r * hidden..(r + 1) * hidden].copy_from_slice(&out_r_vec);
    }
    // Compare KV cache written by prefill_attn_block first!
    // SAFETY: `kv_slice` is a live page-aligned allocation holding at least
    // `kv_elems` u16 values; this read happens after the command completed.
    let gpu_kv_u16 =
        unsafe { std::slice::from_raw_parts(kv_slice.as_ptr().cast::<u16>(), kv_elems) };
    for r in 0..m_pf {
        for d in 0..kv_dim {
            let gk = f16::to_f32(gpu_kv_u16[k_off + r * kv_dim + d]);
            let wk = f16::to_f32(cpu_kv[k_off + r * kv_dim + d]);
            assert!(
                (gk - wk).abs() < 2e-2,
                "prefill K[r={r}, d={d}]: gpu {gk} vs cpu {wk}"
            );
            let gv = f16::to_f32(gpu_kv_u16[v_off + r * kv_dim + d]);
            let wv = f16::to_f32(cpu_kv[v_off + r * kv_dim + d]);
            assert!(
                (gv - wv).abs() < 2e-2,
                "prefill V[r={r}, d={d}]: gpu {gv} vs cpu {wv}"
            );
        }
    }
    for (i, (&g, &w)) in got_pf.iter().zip(&want_pf).enumerate() {
        assert!(
            (g - w).abs() < 3e-2 + 1.5e-2 * w.abs(),
            "prefill_attn_block(rope_norm=true)[{i}]: gpu {g} vs cpu {w}"
        );
    }

    // 1b. MHA (`n_heads == n_kv == 2`) prefill (`m = 18`, `rope_norm = true`) exercises
    // the two-dispatch `qk_prep_batch` + `attend_mm` path (`n_heads < 2 * n_kv`).
    let mha_heads = n_kv;
    let wq_mha_len = wq_len / 2;
    let wq_mha_g = QuantMat::new(
        &region[wq_off..wq_off + wq_mha_len],
        GgmlType::Q4K,
        kv_dim,
        hidden,
    )
    .unwrap();
    let wo_mha_g = QuantMat::new(
        &region[wo_mha_off..wo_mha_off + wo_mha_len],
        GgmlType::Q4K,
        hidden,
        kv_dim,
    )
    .unwrap();
    let wo_mha_r = deq(&wo_mha_g);
    // SAFETY: `kv_layout` is non-zero and page-aligned; the pointer is checked
    // for null below and freed with this layout after `gpu_kv_mha` is dropped.
    let mha_kv_ptr = unsafe { std::alloc::alloc_zeroed(kv_layout) };
    assert!(!mha_kv_ptr.is_null());
    // SAFETY: `mha_kv_ptr` owns `kv_bytes` zeroed bytes from the allocation
    // above and lives until `dealloc`; nothing aliases the slice meanwhile.
    let mha_kv_slice = unsafe { std::slice::from_raw_parts_mut(mha_kv_ptr, kv_bytes) };
    // SAFETY: `mha_kv_ptr` stays alive until `dealloc` after `drop(gpu_kv_mha)`.
    let gpu_kv_mha =
        unsafe { gpu::wrap_region(mha_kv_slice) }.expect("page-aligned MHA KV must wrap");
    let got_mha = QuantMat::prefill_attn_block(
        &wq_mha_g,
        &wk_g,
        &wv_g,
        &wo_mha_g,
        &hs_pf,
        m_pf,
        Some(&q_norm_f),
        Some(&k_norm_f),
        &ropes_pf,
        hd,
        true,
        false,
        None,
        eps,
        &gpu_kv_mha,
        (k_off, v_off),
        (kv_dim, hd, mha_heads, n_kv),
        0,
        scale,
        None,
        None,
    )
    .expect("GPU must accept MHA prefill_attn_block with rope_norm=true");
    let mut cpu_kv_mha = vec![0u16; kv_elems];
    let proj_mm = |rows: &[Vec<f32>], x: &[f32]| dot_rows_mm(rows, x);
    let mut want_mha = vec![0.0f32; m_pf * hidden];
    for r in 0..m_pf {
        let h_in = &hs_pf[r * hidden..(r + 1) * hidden];
        let rope = &ropes_pf[r * (hd / 2)..(r + 1) * (hd / 2)];
        let mut q = proj_mm(&wq_r[..kv_dim], h_in);
        let mut k = proj_mm(&wk_r, h_in);
        let v = proj_mm(&wv_r, h_in);
        for h in 0..mha_heads {
            let sl = &mut q[h * hd..(h + 1) * hd];
            ops::rmsnorm(sl, &q_norm_f, eps);
            ops::rope_norm_cached_from_array(sl, rope);
            for qe in sl.iter_mut() {
                *qe = round_f16(*qe);
            }
            let ksl = &mut k[h * hd..(h + 1) * hd];
            ops::rmsnorm(ksl, &k_norm_f, eps);
            ops::rope_norm_cached_from_array(ksl, rope);
        }
        for d in 0..kv_dim {
            cpu_kv_mha[k_off + r * kv_dim + d] = f16::scalar_from_f32(k[d]);
            cpu_kv_mha[v_off + r * kv_dim + d] = f16::scalar_from_f32(v[d]);
        }
        let n_pos = r + 1;
        let mut attn = vec![0.0f32; kv_dim];
        for qh in 0..mha_heads {
            let qv = &q[qh * hd..(qh + 1) * hd];
            let mut sc = vec![0.0f32; n_pos];
            let mut mx = f32::NEG_INFINITY;
            for t in 0..n_pos {
                let ks =
                    &cpu_kv_mha[k_off + t * kv_dim + qh * hd..k_off + t * kv_dim + (qh + 1) * hd];
                let s = qv
                    .iter()
                    .zip(ks)
                    .map(|(&qe, &ke)| qe * f16::to_f32(ke))
                    .sum::<f32>()
                    * scale;
                sc[t] = s;
                mx = mx.max(s);
            }
            let mut den = 0.0f32;
            for s in &mut sc {
                *s = (*s - mx).exp();
                den += *s;
            }
            let dst = &mut attn[qh * hd..(qh + 1) * hd];
            for (t, &wgt) in sc.iter().enumerate() {
                let p = wgt / den;
                let vs =
                    &cpu_kv_mha[v_off + t * kv_dim + qh * hd..v_off + t * kv_dim + (qh + 1) * hd];
                for d in 0..hd {
                    dst[d] += p * f16::to_f32(vs[d]);
                }
            }
        }
        want_mha[r * hidden..(r + 1) * hidden].copy_from_slice(&proj_mm(&wo_mha_r, &attn));
    }
    for (i, (&g, &w)) in got_mha.iter().zip(&want_mha).enumerate() {
        assert!(
            (g - w).abs() < 3e-2 + 1.5e-2 * w.abs(),
            "prefill_attn_block MHA (rope_norm=true)[{i}]: gpu {g} vs cpu {w}"
        );
    }
    drop(gpu_kv_mha);
    // SAFETY: `mha_kv_ptr` came from `alloc_zeroed(kv_layout)` and its last
    // user, `gpu_kv_mha`, was just dropped.
    unsafe { std::alloc::dealloc(mha_kv_ptr, kv_layout) };

    // 2. Single-token `QuantMat::attn_block` (`pos = m_pf`, `rope_norm = true`).
    let h_dec: Vec<f32> = (0..hidden)
        .map(|i| ((i * 37 + 11) % 71) as f32 * 0.02 - 0.7)
        .collect();
    let rope_dec = make_ropes(m_pf, 1);
    let got_ab = QuantMat::attn_block(
        &wq_g,
        &wk_g,
        &wv_g,
        &wo_g,
        &h_dec,
        Some(&q_norm_f),
        Some(&k_norm_f),
        &rope_dec,
        true,
        eps,
        &gpu_kv,
        (k_off, v_off),
        (kv_dim, hd, n_heads, n_kv),
        m_pf,
        scale,
        None,
    )
    .expect("GPU must accept attn_block with rope_norm=true");
    let want_ab = cpu_attn_step(&h_dec, m_pf, &rope_dec, &mut cpu_kv, false);
    for (i, (&g, &w)) in got_ab.iter().zip(&want_ab).enumerate() {
        assert!(
            (g - w).abs() < 1e-2 + 5e-3 * w.abs(),
            "attn_block(rope_norm=true)[{i}]: gpu {g} vs cpu {w}"
        );
    }

    // 3. Whole-token `gpu::decode_token` (`m = 1` logits and `m = 3` verify) with `rope_norm = true`.
    let layer = gpu::TokenLayer {
        attn_norm: &region[an_off..an_off + an_len],
        ffn_norm: &region[fn_off..fn_off + fn_len],
        gdn: None,
        wq: (GgmlType::Q4K, &region[wq_off..wq_off + wq_len], q_dim),
        wk: (GgmlType::Q4K, &region[wk_off..wk_off + wk_len], kv_dim),
        wv: (GgmlType::Q6K, &region[wv_off..wv_off + wv_len], kv_dim),
        wo: (GgmlType::Q4K, &region[wo_off..wo_off + wo_len], hidden),
        q_bias: None,
        k_bias: None,
        v_bias: None,
        gate_in_q: false,
        q_norm: Some(&q_norm_f),
        k_norm: Some(&k_norm_f),
        k_off,
        v_off,
        ffn: gpu::TokenFfn::Dense {
            gate: (GgmlType::Q4K, &region[wg_off..wg_off + wg_len], ffn),
            up: (GgmlType::Q4K, &region[wu_off..wu_off + wu_len], ffn),
            down: (GgmlType::Q6K, &region[wd_off..wd_off + wd_len], hidden),
        },
        post_attn_norm: None,
        post_ffn_norm: None,
        gelu: false,
        swa_rope: false,
    };

    let cpu_full_step = |x_in: &[f32], pos: usize, rope: &[[f32; 2]], kv: &mut [u16]| {
        let mut x = x_in.to_vec();
        let mut h_a = x.clone();
        ops::rmsnorm(&mut h_a, &attn_norm_f, eps);
        let d_a = cpu_attn_step(&h_a, pos, rope, kv, false);
        for (xi, di) in x.iter_mut().zip(&d_a) {
            *xi += di;
        }
        let mut h_f = x.clone();
        ops::rmsnorm(&mut h_f, &ffn_norm_f, eps);
        let g = dot_rows(&wg_r, &h_f);
        let u = dot_rows(&wu_r, &h_f);
        let act: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(&gi, &ui)| (gi / (1.0 + (-gi).exp())) * ui)
            .collect();
        let d_f = dot_rows(&wd_r, &act);
        for (xi, di) in x.iter_mut().zip(&d_f) {
            *xi += di;
        }
        let mut normed = x;
        ops::rmsnorm(&mut normed, &out_norm_f, eps);
        let logits = dot_rows(&out_r, &normed);
        (normed, logits)
    };

    let pos1 = m_pf + 1;
    let x1: Vec<f32> = (0..hidden)
        .map(|i| ((i * 43 + 3) % 73) as f32 * 0.02 - 0.72)
        .collect();
    let rope1 = make_ropes(pos1, 1);
    let one = gpu::TokenReq {
        layers: std::slice::from_ref(&layer),
        output_norm: &region[on_off..on_off + on_len],
        output: (GgmlType::Q6K, &region[out_off..out_off + out_len], vocab),
        embd: None,
        token_id: None,
        x: &x1,
        m: 1,
        rope: &rope1,
        rot_dim: hd,
        rope_norm: true,
        eps,
        cache: &gpu_kv,
        cache_capacity: cap,
        ssm: None,
        ssm_slots: None,
        kv_dim,
        head_dim: hd,
        n_heads,
        n_kv_heads: n_kv,
        pos: pos1,
        scale,
        argmax: false,
    };
    let out1 = gpu::decode_token(&one).expect("GPU decode_token(m=1, rope_norm=true) must succeed");
    let gpu::TokenOut::Logits(got_logits1) = out1 else {
        panic!("expected TokenOut::Logits");
    };
    let (_, want_logits1) = cpu_full_step(&x1, pos1, &rope1, &mut cpu_kv);
    for (i, (&g, &w)) in got_logits1.iter().zip(&want_logits1).enumerate() {
        assert!(
            (g - w).abs() < 2e-2 + 1e-2 * w.abs(),
            "decode_token(m=1, rope_norm=true) logit[{i}]: gpu {g} vs cpu {w}"
        );
    }

    // m = 3 verify path.
    let pos3 = pos1 + 1;
    let m_v = 3usize;
    let x3: Vec<f32> = (0..m_v * hidden)
        .map(|i| ((i * 53 + 17) % 79) as f32 * 0.02 - 0.78)
        .collect();
    let rope3 = make_ropes(pos3, m_v);
    let out3 = gpu::decode_token(&gpu::TokenReq {
        layers: std::slice::from_ref(&layer),
        output_norm: &region[on_off..on_off + on_len],
        output: (GgmlType::Q6K, &region[out_off..out_off + out_len], vocab),
        embd: None,
        token_id: None,
        x: &x3,
        m: m_v,
        rope: &rope3,
        rot_dim: hd,
        rope_norm: true,
        eps,
        cache: &gpu_kv,
        cache_capacity: cap,
        ssm: None,
        ssm_slots: None,
        kv_dim,
        head_dim: hd,
        n_heads,
        n_kv_heads: n_kv,
        pos: pos3,
        scale,
        argmax: true,
    })
    .expect("GPU decode_token(m=3, rope_norm=true) must succeed");
    let gpu::TokenOut::Rows {
        argmax: got_am3,
        hidden: got_hid3,
    } = out3
    else {
        panic!("expected TokenOut::Rows");
    };
    for r in 0..m_v {
        let (want_hid, want_logits) = cpu_full_step(
            &x3[r * hidden..(r + 1) * hidden],
            pos3 + r,
            &rope3[r * (hd / 2)..(r + 1) * (hd / 2)],
            &mut cpu_kv,
        );
        let want_winner = want_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as u32;
        assert_eq!(
            got_am3[r], want_winner,
            "verify row {r} argmax mismatch (gpu {} vs cpu {})",
            got_am3[r], want_winner
        );
        for d in 0..hidden {
            let g = got_hid3[r * hidden + d];
            let w = want_hid[d];
            assert!(
                (g - w).abs() < 3e-2 + 1e-2 * w.abs(),
                "verify row {r} hidden[{d}]: gpu {g} vs cpu {w}"
            );
        }
    }

    // Continue the same KV stream across the matvec / matrix boundary and
    // both FP32 tiles. Only the last row produces logits, but every row
    // must be visible to subsequent requests.
    let mut pos = pos3 + m_v;
    for m in [2, 3, 8, 9, 15, 16] {
        let x: Vec<f32> = (0..m * hidden)
            .map(|i| ((i * 29 + pos) % 71) as f32 * 0.02 - 0.7)
            .collect();
        let rope = make_ropes(pos, m);
        let prompt = gpu::TokenReq {
            x: &x,
            rope: &rope,
            m,
            pos,
            ..one
        };
        if m == 16 {
            assert!(gpu::try_prompt_tokens(&gpu::TokenReq {
                rope: &rope[..rope.len() - 1],
                ..prompt
            })
            .unwrap()
            .is_none());
            assert!(gpu::try_decode_token(&prompt).unwrap().is_none());
        }
        let Some(gpu::TokenOut::Logits(got)) = gpu::try_prompt_tokens(&prompt).unwrap() else {
            panic!("short prefill declined {m} rows");
        };
        assert_eq!(got.len(), vocab);
        for (r, row) in x.chunks_exact(hidden).enumerate() {
            let pairs = &rope[r * (hd / 2)..(r + 1) * (hd / 2)];
            let (_, want) = cpu_full_step(row, pos + r, pairs, &mut cpu_kv);
            if r + 1 == m {
                for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (g - w).abs() < 2e-2 + 1e-2 * w.abs(),
                        "short prefill({m} rows at {pos}) logit[{i}]: GPU {g} vs CPU {w}"
                    );
                }
            }
        }
        pos += m;
    }

    // The same Q/K/V shapes also fit two 256-wide query heads sharing
    // one KV head. With zero Q and K, attention is a simple mean. Repeat
    // the same 128-row V pattern twice, with all signal in lanes 128..255.
    // A merge that launches only 128 lanes leaves a stale high half.
    kv_slice.fill(0);
    let mut value = [0u16];
    f16::from_f32(&[0.25], &mut value);
    for t in 0..cap {
        if (1..127).contains(&(t % 128)) {
            for d in 128..256 {
                let at = (v_off + t * kv_dim + d) * 2;
                kv_slice[at..at + 2].copy_from_slice(&value[0].to_ne_bytes());
            }
        }
    }
    let wide = gpu::TokenLayer {
        q_norm: None,
        k_norm: None,
        ..layer
    };
    let zeros = vec![0.0; hidden];
    let attend = |pos| {
        let req = gpu::TokenReq {
            layers: std::slice::from_ref(&wide),
            x: &zeros,
            pos,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 256,
            scale: 1.0 / 16.0,
            rope_norm: false,
            rope: &[[0., 1.]; 32],
            rot_dim: 64,
            ..one
        };
        let gpu::TokenOut::Logits(logits) = gpu::decode_token(&req).expect("256-wide attention")
        else {
            panic!("expected logits");
        };
        logits
    };
    let reference = attend(127);
    assert!(reference.iter().any(|x| x.abs() > 1e-3));
    let _ = attend(0); // overwrite scratch with the all-zero attention result
    let split = attend(255);
    for (&got, &want) in split.iter().zip(&reference) {
        assert!(
            (got - want).abs() < 1e-4 + 1e-4 * want.abs(),
            "split head: {got} vs {want}"
        );
    }

    // Gemma 3 uses full-width NeoX rotation on both local and global
    // layers, sandwich norms and GeGLU. The current row has a zero value.
    // The window includes it, even at a split-attention boundary.
    let gemma = gpu::TokenLayer {
        post_attn_norm: Some(&attn_norm_f),
        post_ffn_norm: Some(&ffn_norm_f),
        gelu: true,
        swa_rope: true,
        ..wide
    };
    let local = [[0., 1.]; 128];
    for (pos, window) in [(127usize, 64usize), (128, 2), (255, 127), (255, 1)] {
        let req = gpu::TokenReq {
            layers: std::slice::from_ref(&gemma),
            x: &zeros,
            pos,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 256,
            scale: 1. / 16.,
            rope_norm: false,
            rope: &local,
            rot_dim: 256,
            ..one
        };
        assert!(gpu::try_decode_token(&req).unwrap().is_none());
        let gpu::TokenOut::Logits(got) = gpu::try_decode_token_swa(&req, &local, window)
            .unwrap()
            .expect("local attention")
        else {
            panic!("expected logits")
        };
        let count = (pos + 1 - window..=pos)
            .filter(|t| (1..127).contains(&(t % 128)))
            .count();
        let mean = 0.25 * count as f32 / window as f32;
        let avg: Vec<_> = (0..512)
            .map(|i| if i % 256 >= 128 { mean } else { 0. })
            .collect();
        let mut x = dot_rows(&wo_r, &avg);
        ops::rmsnorm(&mut x, &attn_norm_f, eps);
        let mut h = x.clone();
        ops::rmsnorm(&mut h, &ffn_norm_f, eps);
        let mut g = dot_rows(&wg_r, &h);
        ops::geglu_tanh(&mut g, &dot_rows(&wu_r, &h));
        let mut f = dot_rows(&wd_r, &g);
        ops::rmsnorm(&mut f, &ffn_norm_f, eps);
        for (x, v) in x.iter_mut().zip(f) {
            *x += v;
        }
        ops::rmsnorm(&mut x, &out_norm_f, eps);
        assert_eq!(got.len(), vocab);
        for (i, (&a, b)) in got.iter().zip(dot_rows(&out_r, &x)).enumerate() {
            assert!(
                (a - b).abs() < 2e-2 + 1e-2 * b.abs(),
                "window {window} at {pos}, logit {i}: GPU {a} vs CPU {b}"
            );
        }
    }

    drop(gpu_kv);
    // SAFETY: `kv_ptr` came from `alloc_zeroed(kv_layout)` and its last user,
    // `gpu_kv`, was just dropped.
    unsafe { std::alloc::dealloc(kv_ptr, kv_layout) };
}

#[test]
fn gpu_embed_decode_token_matches_cpu_for_all_supported_formats() {
    let Some(region) = attached_region() else {
        return;
    };
    let (hidden, vocab, n_tokens, norm_off, out_off, embd_base_off, formats) =
        init_embed_fixtures(None);
    let out_bytes = vocab * hidden / 256 * 144;

    // SAFETY: `region` outlives `cache` in this function.
    let cache = unsafe { gpu::wrap_region(&region[0..PAGE]) }.expect("wrap_region");
    let rope = vec![[0.0f32, 1.0f32]; 64];

    for (idx, ty) in formats.into_iter().enumerate() {
        let off = embd_base_off + idx * (256 << 10);
        let rb = ty.expected_bytes(hidden).unwrap();
        let total = n_tokens * rb;

        let embd_slice = &region[off..off + total];
        let embd_cpu = QuantMat::new(embd_slice, ty, n_tokens, hidden).unwrap();
        let tok_id = 3u32;
        let x_ref = embd_cpu.row(tok_id as usize).unwrap();

        let run_decode =
            |embd: Option<(GgmlType, &[u8], usize)>, token_id: Option<u32>, x: &[f32]| {
                gpu::decode_token(&gpu::TokenReq {
                    layers: &[],
                    output_norm: &region[norm_off..norm_off + hidden * 4],
                    output: (GgmlType::Q4K, &region[out_off..out_off + out_bytes], vocab),
                    embd,
                    token_id,
                    x,
                    m: 1,
                    rope: &rope,
                    rot_dim: 128,
                    rope_norm: false,
                    eps: 1e-5,
                    cache: &cache,
                    cache_capacity: 8,
                    ssm: None,
                    ssm_slots: None,
                    kv_dim: 256,
                    head_dim: 128,
                    n_heads: 4,
                    n_kv_heads: 2,
                    pos: 0,
                    scale: 1.0 / 128.0f32.sqrt(),
                    argmax: false,
                })
            };

        let Some(gpu::TokenOut::Logits(got)) =
            run_decode(Some((ty, embd_slice, hidden)), Some(tok_id), &[])
        else {
            panic!("GPU decode_token declined gpu embed for {ty:?}");
        };
        let Some(gpu::TokenOut::Logits(want)) = run_decode(None, None, &x_ref) else {
            panic!("GPU decode_token declined cpu-staged x for {ty:?}");
        };

        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() < 1e-4 + 1e-4 * w.abs(),
                "gpu embed {ty:?} logit {i}: {g} vs {w}"
            );
        }
    }
}

/// Regression for D4 (`ALLPAKA_VERIFY_DEBUG` bounds): a 2-layer dense model with
/// `hidden = 512 < 2048`, `max_slots = 1` (< 9), and `max_expert = 1` (< 256)
/// must dump layer 1 safely without reading past region bounds or panicking.
#[test]
fn verify_debug_dense_small_hidden_is_sound() {
    if std::env::var_os("ALLPAKA_TEST_VERIFY_DEBUG_CHILD").is_none() {
        let exe = std::env::current_exe().expect("current_exe");
        let output = std::process::Command::new(exe)
            .args([
                "--exact",
                "verify_debug_dense_small_hidden_is_sound",
                "--nocapture",
            ])
            .env("ALLPAKA_VERIFY_DEBUG", "1")
            .env("ALLPAKA_TEST_VERIFY_DEBUG_CHILD", "1")
            .output()
            .expect("spawn verify debug child");
        assert!(
            output.status.success(),
            "ALLPAKA_VERIFY_DEBUG child failed ({:?}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        if attached_region().is_some() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains("verify layer 1 in:"),
                "expected ALLPAKA_VERIFY_DEBUG dump on layer 1, got: {stderr}"
            );
        }
        return;
    }
    let Some(region) = attached_region() else {
        return;
    };
    let fx = init_rope_norm_fixtures(None);
    let hidden = fx.hidden;
    let hd = fx.hd;
    let q_dim = fx.q_dim;
    let kv_dim = fx.kv_dim;
    let ffn = fx.ffn;
    let vocab = fx.vocab;
    let eps = fx.eps;
    let (wq_off, wq_len) = fx.wq;
    let (wk_off, wk_len) = fx.wk;
    let (wv_off, wv_len) = fx.wv;
    let (wo_off, wo_len) = fx.wo;
    let (wg_off, wg_len) = fx.wg;
    let (wu_off, wu_len) = fx.wu;
    let (wd_off, wd_len) = fx.wd;
    let (out_off, out_len) = fx.out;
    let (an_off, an_len) = fx.an;
    let (fn_off, fn_len) = fx.fn_;
    let (on_off, on_len) = fx.on;

    let cap = 16usize;
    let kv_bytes = (2 * cap * kv_dim * 2 + PAGE - 1) & !(PAGE - 1);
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

    let layer = |k_off: usize, v_off: usize| gpu::TokenLayer {
        attn_norm: &region[an_off..an_off + an_len],
        ffn_norm: &region[fn_off..fn_off + fn_len],
        gdn: None,
        wq: (GgmlType::Q4K, &region[wq_off..wq_off + wq_len], q_dim),
        wk: (GgmlType::Q4K, &region[wk_off..wk_off + wk_len], kv_dim),
        wv: (GgmlType::Q6K, &region[wv_off..wv_off + wv_len], kv_dim),
        wo: (GgmlType::Q4K, &region[wo_off..wo_off + wo_len], hidden),
        q_bias: None,
        k_bias: None,
        v_bias: None,
        gate_in_q: false,
        q_norm: Some(&fx.q_norm_f),
        k_norm: Some(&fx.k_norm_f),
        k_off,
        v_off,
        ffn: gpu::TokenFfn::Dense {
            gate: (GgmlType::Q4K, &region[wg_off..wg_off + wg_len], ffn),
            up: (GgmlType::Q4K, &region[wu_off..wu_off + wu_len], ffn),
            down: (GgmlType::Q6K, &region[wd_off..wd_off + wd_len], hidden),
        },
        post_attn_norm: None,
        post_ffn_norm: None,
        gelu: false,
        swa_rope: false,
    };
    let layers = [layer(0, cap * kv_dim), layer(0, cap * kv_dim)];
    let m = 3usize;
    let x = vec![0.05f32; m * hidden];
    let rope = vec![[0.0f32, 1.0f32]; m * (hd / 2)];
    let out = gpu::decode_token(&gpu::TokenReq {
        layers: &layers,
        output_norm: &region[on_off..on_off + on_len],
        output: (GgmlType::Q6K, &region[out_off..out_off + out_len], vocab),
        embd: None,
        token_id: None,
        x: &x,
        m,
        rope: &rope,
        rot_dim: hd,
        rope_norm: true,
        eps,
        cache: &gpu_kv,
        cache_capacity: cap,
        ssm: None,
        ssm_slots: None,
        kv_dim,
        head_dim: hd,
        n_heads: fx.n_heads,
        n_kv_heads: fx.n_kv,
        pos: 0,
        scale: (hd as f32).sqrt().recip(),
        argmax: true,
    })
    .expect("2-layer dense verify with ALLPAKA_VERIFY_DEBUG=1 must succeed");
    assert!(matches!(out, gpu::TokenOut::Rows { .. }));
    drop(gpu_kv);
    // SAFETY: `kv_ptr` came from `alloc_zeroed(kv_layout)` and its last user,
    // `gpu_kv`, was just dropped.
    unsafe { std::alloc::dealloc(kv_ptr, kv_layout) };
}

#[test]
fn metal_rope_prefix_is_keyed_by_geometry_and_position() {
    if attached_region().is_none() {
        return;
    }
    fn table(theta: f32, pairs: usize, start: usize, rows: usize) -> Vec<[f32; 2]> {
        let mut values = vec![[f32::NAN; 2]; pairs * rows];
        gpu::rope_table(theta, pairs, start, &mut values).expect("valid Metal RoPE request");
        assert!(values.iter().flatten().all(|x| x.is_finite()));
        values
    }
    let base = 1e6;
    let full = table(base, 64, 0, 320);
    assert_eq!(table(base, 64, 0, 7), full[..7 * 64]);
    assert_eq!(table(base, 64, 120, 7), full[120 * 64..127 * 64]);
    assert_eq!(&table(base, 64, 0, 640)[..full.len()], full.as_slice());
    let shorter = table(base, 32, 0, 12);
    assert_eq!(shorter[32..], table(base, 32, 1, 11));
    assert_ne!(shorter, full[..12 * 32]);
    let local = table(1e4, 32, 0, 12);
    assert_ne!(shorter, local);
    assert_eq!(local[32..], table(1e4, 32, 1, 11));
    assert_eq!(table(base, 64, 0, 320), full);

    // Alternate Gemma's two bases across a cache boundary. An extension
    // requested at position 300 must never serve the rows starting at 0.
    let global = table(base, 128, 0, 640);
    let window = table(1e4, 128, 300, 1);
    assert_ne!(window, global[300 * 128..301 * 128]);
    assert_eq!(table(base, 128, 299, 7), global[299 * 128..306 * 128]);
    let end = table(1e4, 128, 555, 1);
    let local = table(1e4, 128, 0, 640);
    assert_eq!(window, local[300 * 128..301 * 128]);
    assert_eq!(end, local[555 * 128..556 * 128]);
    assert_eq!(table(1e4, 128, 550, 90), local[550 * 128..]);
    assert_eq!(
        table(base, 128, 640, 2),
        table(base, 128, 0, 642)[640 * 128..]
    );
    // A request close to the maximum representable position can still
    // use the last row even though a full 256-row extension would wrap.
    assert_eq!(table(1e4, 128, u32::MAX as usize - 1, 1).len(), 128);

    let mut one = [[3.0; 2]; 64];
    for (theta, pairs, offset) in [
        (f32::NAN, 64, 0),
        (-1., 64, 0),
        (0., 64, 0),
        (base, 0, 0),
        (base, 16, 0),
        (base, 256, 0),
        (base, 64, u32::MAX as usize),
    ] {
        assert!(gpu::rope_table(theta, pairs, offset, &mut one).is_none());
    }
    assert!(gpu::rope_table(base, 64, 0, &mut one[..63]).is_none());
    assert_eq!(one, [[3.; 2]; 64]);
}
