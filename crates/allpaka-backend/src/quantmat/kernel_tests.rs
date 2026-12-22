//! Every CPU dot kernel against the dequantizer: the float kernels must match
//! `dequant(row) . x`, and the Q8-activation kernels must match
//! `dequant(row) . q8(x)`, where q8(x) is the activation as the kernel sees
//! it after quantization. Rows are random bytes with tamed f16 scales, so the
//! packed fields (scales, mins, high bits) take arbitrary values.

use super::dot_f32::*;
use super::q8_acts::*;
use allpaka_dtype::{dequant, GgmlType};

const N_IN: usize = 512;

fn random_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 56) as u8
        })
        .collect()
}

/// A row of `ty` with every f16 scale at `scale_offsets` set to ~0.01.
fn row(ty: GgmlType, block_bytes: usize, block_elems: usize, scale_offsets: &[usize]) -> Vec<u8> {
    let mut row = random_bytes(
        N_IN / block_elems * block_bytes,
        0x5EED ^ block_bytes as u64,
    );
    for block in row.chunks_exact_mut(block_bytes) {
        for &at in scale_offsets {
            block[at..at + 2].copy_from_slice(&0x211Fu16.to_le_bytes());
        }
    }
    assert_eq!(ty.expected_bytes(N_IN).unwrap(), row.len());
    row
}

fn activations() -> Vec<f32> {
    (0..N_IN)
        .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.03)
        .collect()
}

#[test]
fn tiled_float_products_match_each_scalar_dot() {
    use super::QuantMat;

    for (ty, bytes, offsets) in [
        (GgmlType::Q2K, 84, &[80, 82][..]),
        (GgmlType::Q3K, 110, &[108][..]),
        (GgmlType::Q4K, 144, &[0, 2][..]),
        (GgmlType::Q5K, 176, &[0, 2][..]),
        (GgmlType::Q6K, 210, &[208][..]),
        (GgmlType::Q8_0, 34, &[0][..]),
    ] {
        let block_size = if ty == GgmlType::Q8_0 { 32 } else { 256 };
        let mut weights = row(ty, bytes, block_size, offsets).repeat(5);
        for (i, block) in weights.chunks_exact_mut(bytes).enumerate() {
            block[32] = i as u8;
        }
        let mat = QuantMat::new(&weights, ty, 5, N_IN).unwrap();
        // The last batch crosses the scratch limit, then ends in a
        // partial tile with unused lanes from a previous iteration.
        let x: Vec<_> = (0..2051 * N_IN)
            .map(|i| ((i * 373) % 997) as f32 * 0.001 - 0.25)
            .collect();
        for rows in [0, 2, 3, 4, 7, 8, 9, 12, 15, 16, 33, 2051] {
            let input = &x[..rows * N_IN];
            let actual = mat.matmul(input, rows).unwrap();
            assert_eq!(actual.len(), rows * mat.n_out);
            for (i, token) in input.chunks_exact(N_IN).enumerate() {
                for j in 0..mat.n_out {
                    assert_eq!(
                        actual[i * mat.n_out + j].to_bits(),
                        mat.row_dot(j, token).to_bits(),
                        "{ty:?} batch={rows} token={i} channel={j}"
                    );
                }
            }
        }
    }
}

#[test]
fn mixed_projections_share_inputs_only_with_compatible_kernels() {
    use super::QuantMat;

    let weights = row(GgmlType::Q4K, 144, 256, &[0, 2]);
    let floats: Vec<_> = activations()
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let quant = QuantMat::new(&weights, GgmlType::Q4K, 1, N_IN).unwrap();
    let plain = QuantMat::new(&floats, GgmlType::F32, 1, N_IN).unwrap();
    let x = activations();
    for items in [[&quant, &plain, &quant], [&plain, &quant, &plain]] {
        let expected = items.map(|mat| mat.matmul(&x, 1).unwrap());
        let actual = QuantMat::matmul_many(&items.map(|mat| (mat, x.as_slice()))).unwrap();
        assert_eq!(actual, expected);
    }
}

#[test]
fn projection_tiles_can_cross_rows_and_end_in_partial_rows() {
    use super::QuantMat;

    let weights = row(GgmlType::Q4K, 144, 256, &[0, 2]).repeat(521);
    let mut down = row(GgmlType::Q6K, 210, 256, &[208]).repeat(359);
    for (index, block) in down.chunks_exact_mut(210).enumerate() {
        block[0] = index as u8;
    }
    let gate = QuantMat::new(&weights, GgmlType::Q4K, 521, N_IN).unwrap();
    let down = QuantMat::new(&down, GgmlType::Q6K, 359, N_IN).unwrap();
    let x: Vec<_> = (0..N_IN * 7)
        .map(|i| (i % 83) as f32 * 0.013 - 0.5)
        .collect();
    let items = [(&gate, x.as_slice()), (&down, &x[..5 * N_IN])];
    let actual = QuantMat::matmul_many(&items).unwrap();
    for (result, (mat, input)) in actual.iter().zip(items) {
        let expected: Vec<_> = input
            .chunks_exact(N_IN)
            .flat_map(|row| mat.matmul(row, 1).unwrap())
            .collect();
        assert_eq!(*result, expected);
    }
}

#[test]
fn shared_q8_tiles_preserve_every_single_token_dot() {
    use super::QuantMat;
    use GgmlType::*;

    let formats: &[(GgmlType, usize, usize, &[usize])] = &[
        (Q8_0, 34, 32, &[0]),
        (Q5_0, 22, 32, &[0]),
        (Q2K, 84, 256, &[80, 82]),
        (Q3K, 110, 256, &[108]),
        (Q4K, 144, 256, &[0, 2]),
        (Q5K, 176, 256, &[0, 2]),
        (Q6K, 210, 256, &[208]),
    ];
    let weights: Vec<_> = formats
        .iter()
        .map(|&(ty, size, elems, scales)| {
            let mut data = row(ty, size, elems, scales).repeat(12);
            for (i, b) in data.chunks_exact_mut(size).enumerate() {
                b[9] ^= i as u8;
                // Give adjacent columns different scales, including subnormals.
                let scale = [0x211Fu16, 0xa3ef, 0, 1, 0x03ff, 0x9abc][i / (N_IN / elems) % 6];
                b[scales[0]..scales[0] + 2].copy_from_slice(&scale.to_le_bytes());
            }
            (ty, data)
        })
        .collect();
    let mats: Vec<_> = weights
        .iter()
        .map(|(ty, data)| QuantMat::new(data, *ty, 12, N_IN).unwrap())
        .collect();
    let x: Vec<_> = (0..N_IN * 33)
        .map(|i| {
            if i < N_IN {
                0.
            } else {
                (i * 173 % 2029) as f32 * 0.001 - 1.
            }
        })
        .collect();
    let expected: Vec<Vec<_>> = mats
        .iter()
        .map(|mat| {
            x.chunks_exact(N_IN)
                .flat_map(|row| mat.matmul(row, 1).unwrap())
                .map(f32::to_bits)
                .collect()
        })
        .collect();
    for rows in [4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
        let items: Vec<_> = mats.iter().map(|w| (w, &x[..rows * N_IN])).collect();
        let results = QuantMat::matmul_many_cpu(&items).unwrap();
        for (idx, values) in results.into_iter().enumerate() {
            let bits: Vec<_> = values.into_iter().map(f32::to_bits).collect();
            assert_eq!(
                bits,
                expected[idx][..rows * 12],
                "{:?}, {rows} tokens",
                mats[idx].ty
            );
        }
    }
}

#[test]
fn q8_activation_codes_round_before_narrowing_the_scale() {
    let mut x = [0f32; 96];
    x[..8].copy_from_slice(&[127., 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -127.]);
    x[32] = 1.;
    x[33] = 0.50001;
    let acts = Q8Acts::for_q8_0(&x);
    assert_eq!(acts.q[..8], [127, 0, 2, 2, 0, -2, -2, -127]);
    assert_eq!(acts.q[32..34], [127, 64]);
    assert_eq!(acts.d[0], 1.);
    assert_eq!(acts.d[1], crate::ops::f16::to_f32(0x2008));
    assert!(acts.d[2] == 0. && acts.q[64..].iter().all(|&v| v == 0));
    // The K-quant activation cache keeps its own rounding and sums.
    let other = Q8Acts::from_f32(&x);
    assert_eq!(other.q[1], 1);
    assert_eq!(other.d[1], 1. / 127.);
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_feature = "dotprod")
))]
#[test]
fn integer_projection_tiles_match_decode_at_partial_rows_and_columns() {
    use super::QuantMat;
    let x: Vec<_> = (0..N_IN * 33)
        .map(|i| ((i * 337) % 1009) as f32 / 337. - 1.)
        .collect();
    for (ty, bytes, block, offsets) in [
        (GgmlType::Q8_0, 34, 32, &[0][..]),
        (GgmlType::Q5_0, 22, 32, &[0][..]),
        (GgmlType::Q2K, 84, 256, &[80, 82][..]),
        (GgmlType::Q3K, 110, 256, &[108][..]),
        (GgmlType::Q4K, 144, 256, &[0, 2][..]),
        (GgmlType::Q5K, 176, 256, &[0, 2][..]),
        (GgmlType::Q6K, 210, 256, &[208][..]),
    ] {
        for n in [7, 8, 12] {
            let mut w = row(ty, bytes, block, offsets).repeat(n);
            for (index, chunk) in w.chunks_exact_mut(bytes).enumerate() {
                chunk[21] ^= index as u8;
            }
            let mat = QuantMat::new(&w, ty, n, N_IN).unwrap();
            let serial: Vec<_> = x
                .chunks_exact(N_IN)
                .flat_map(|v| mat.matmul(v, 1).unwrap())
                .collect();
            for m in [2, 3, 5, 6, 7, 8, 9, 16, 31, 33] {
                let input = &x[..m * N_IN];
                let packed = QuantMat::matmul_many_cpu(&[(&mat, input)]).unwrap();
                assert_eq!(packed[0], serial[..m * n], "{ty:?}, {m}x{n}");
                if ty == GgmlType::Q8_0 {
                    assert_eq!(mat.project_rows(input, m).unwrap(), serial[..m * n]);
                }
            }
        }
    }
}

#[test]
fn projection_batches_handle_empty_outputs_and_reject_empty_input_width() {
    use super::QuantMat;

    assert!(QuantMat::matmul_many(&[]).unwrap().is_empty());
    let empty = QuantMat::new(&[], GgmlType::Q8_0, 0, N_IN).unwrap();
    let x = activations();
    let result = QuantMat::matmul_many(&[(&empty, &x)]).unwrap();
    assert_eq!(result.len(), 1);
    assert!(result[0].is_empty());
    let zero_width = QuantMat::new(&[], GgmlType::Q8_0, 1, 0).unwrap();
    assert!(QuantMat::matmul_many(&[(&zero_width, &x)]).is_err());
}

fn check(name: &str, got: f32, w: &[f32], x: &[f32]) {
    let want: f32 = w.iter().zip(x).map(|(a, b)| a * b).sum();
    let mag: f32 = w.iter().zip(x).map(|(a, b)| (a * b).abs()).sum();
    assert!(
        (got - want).abs() <= 1e-4 * mag + 1e-5,
        "{name}: kernel {got} vs reference {want} (sum|w*x| {mag})"
    );
}

type FloatDot = fn(&[u8], &[f32]) -> f32;
type Q8Dot = fn(&[u8], &Q8ActsSlice<'_>) -> f32;

#[test]
fn float_dot_kernels_match_the_dequantizer() {
    let x = activations();
    let cases: [(GgmlType, usize, usize, &[usize], FloatDot); 8] = [
        (GgmlType::Iq4Nl, 18, 32, &[0], dot_iq4_nl),
        (GgmlType::Q5_0, 22, 32, &[0], dot_q5_0),
        (GgmlType::Q8_0, 34, 32, &[0], dot_q8_0),
        (GgmlType::Q2K, 84, 256, &[80, 82], dot_q2_k),
        (GgmlType::Q3K, 110, 256, &[108], dot_q3_k),
        (GgmlType::Q4K, 144, 256, &[0, 2], dot_q4_k),
        (GgmlType::Q5K, 176, 256, &[0, 2], dot_q5_k),
        (GgmlType::Q6K, 210, 256, &[208], dot_q6_k),
    ];
    for (ty, bb, be, scales, dot) in cases {
        let r = row(ty, bb, be, scales);
        let w = dequant::dequant(ty, &r, N_IN).unwrap();
        check(&format!("{ty:?}"), dot(&r, &x), &w, &x);
    }
    let values: Vec<f32> = (0..N_IN).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    let f16: Vec<u8> = values
        .iter()
        .flat_map(|v| allpaka_dtype::f32_to_f16(*v).to_le_bytes())
        .collect();
    let w = dequant::dequant(GgmlType::F16, &f16, N_IN).unwrap();
    check("F16", dot_f16(&f16, &x), &w, &x);
    let bf16: Vec<u8> = values
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let w = dequant::dequant(GgmlType::BF16, &bf16, N_IN).unwrap();
    check("BF16", dot_bf16(&bf16, &x), &w, &x);
}

#[test]
fn q8_activation_kernels_match_the_dequantizer_on_quantized_activations() {
    let x = activations();
    let acts = Q8Acts::from_f32(&x);
    let slice = acts.row(0, N_IN);
    let seen: Vec<f32> = (0..N_IN)
        .map(|i| acts.d[i / 32] * acts.q[i] as f32)
        .collect();
    let cases: [(GgmlType, usize, usize, &[usize], Q8Dot); 7] = [
        (GgmlType::Q5_0, 22, 32, &[0], dot_q5_0_i8),
        (GgmlType::Q8_0, 34, 32, &[0], dot_q8_0_i8),
        (GgmlType::Q2K, 84, 256, &[80, 82], dot_q2_k_i8),
        (GgmlType::Q3K, 110, 256, &[108], dot_q3_k_i8),
        (GgmlType::Q4K, 144, 256, &[0, 2], dot_q4_k_i8),
        (GgmlType::Q5K, 176, 256, &[0, 2], dot_q5_k_i8),
        (GgmlType::Q6K, 210, 256, &[208], dot_q6_k_i8),
    ];
    for (ty, bb, be, scales, dot) in cases {
        let r = row(ty, bb, be, scales);
        let w = dequant::dequant(ty, &r, N_IN).unwrap();
        // The K-quant min terms use the exact f32 block sums, not q8(x).
        let got = dot(&r, &slice);
        let want_q8: f32 = w.iter().zip(&seen).map(|(a, b)| a * b).sum();
        let want_f32: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
        let mag: f32 = w.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
        let tol = 2e-3 * mag + 1e-4;
        assert!(
            (got - want_q8).abs() <= tol || (got - want_f32).abs() <= tol,
            "{ty:?}: kernel {got} vs q8 reference {want_q8} / f32 {want_f32} (sum|w*x| {mag})"
        );
    }
}

// ARM has always accumulated each half of Q2_K separately.
#[cfg(target_arch = "aarch64")]
fn dot_q2_k_reference(row: &[u8], acts: &Q8ActsSlice<'_>) -> f32 {
    let mut total = 0.0;
    for (bi, block) in row.chunks_exact(84).enumerate() {
        let d = dequant::f16_to_f32(u16::from_le_bytes([block[80], block[81]]));
        let dmin = dequant::f16_to_f32(u16::from_le_bytes([block[82], block[83]]));
        for half in 0..2 {
            let mut subtotal = 0.0;
            for idx in 0..8 {
                let scale = block[8 * half + idx];
                let xb = bi * 8 + half * 4 + idx / 2;
                let off = (idx % 2) * 16;
                let mut sum = 0i32;
                let mut dot = 0i32;
                for i in off..off + 16 {
                    let x = acts.block(xb)[i] as i32;
                    let q = (block[16 + half * 32 + i] >> (2 * (idx / 2))) & 3;
                    sum += x;
                    dot += x * q as i32;
                }
                subtotal += (d * (scale & 15) as f32) * (dot as f32 * acts.d[xb])
                    - (dmin * (scale >> 4) as f32) * (sum as f32 * acts.d[xb]);
            }
            total += subtotal;
        }
    }
    total
}

#[test]
fn scaled_integer_dots_preserve_addition_order() {
    let inputs: Vec<f32> = (0..3 * N_IN)
        .map(|i| ((i * 173) % 9923) as f32 / 137.0 - 34.0)
        .collect();
    let acts = Q8Acts::from_f32(&inputs);
    for seed in 0..64 {
        let slice = acts.row(seed % 3, N_IN);
        let cases: &[(usize, &[usize], Q8Dot, Q8Dot)] = &[
            #[cfg(target_arch = "aarch64")]
            (84, &[80, 82], dot_q2_k_i8, dot_q2_k_reference),
            (22, &[0], dot_q5_0_i8, dot_q5_0_scalar),
            (34, &[0], dot_q8_0_i8, dot_q8_0_scalar),
            (110, &[108], dot_q3_k_i8, dot_q3_k_scalar),
            (144, &[0, 2], dot_q4_k_i8, dot_q4_q5_k_scalar::<false>),
            (176, &[0, 2], dot_q5_k_i8, dot_q4_q5_k_scalar::<true>),
            (210, &[208], dot_q6_k_i8, dot_q6_k_scalar),
        ];
        for &(bytes, offsets, kernel, reference) in cases {
            // Cover incomplete groups of four as well as the SDOT path.
            let blocks = if matches!(bytes, 22 | 34) {
                N_IN / 32 - seed % 4
            } else {
                N_IN / 256
            };
            let mut weights = random_bytes(bytes * blocks, seed as u64);
            for block in weights.chunks_exact_mut(bytes) {
                // Vary the scales and minima independently and keep them finite.
                for &offset in offsets {
                    block[offset + 1] = 0x18 + (block[offset + 1] & 15);
                }
            }
            let actual = kernel(&weights, &slice);
            let expected = reference(&weights, &slice);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{bytes} bytes, seed {seed}"
            );
        }
    }
}

#[test]
fn integer_dot_is_exact() {
    let a: Vec<i8> = (0..64).map(|i| (i * 37 % 255) as u8 as i8).collect();
    let b: Vec<i8> = (0..64).map(|i| (i * 11 % 255) as u8 as i8).collect();
    for n in 0..=64 {
        let pairs = a[..n].iter().zip(&b[..n]);
        let want: i32 = pairs.map(|(x, y)| *x as i32 * *y as i32).sum();
        assert_eq!(dot_i8(&a[..n], &b[..n]), want, "{n} elements");
    }
    // The product that saturates a kernel summing pairs in i16.
    assert_eq!(dot_i8(&[-128; 32], &[-128; 32]), 32 * 128 * 128);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod inference {
    use super::super::QuantMat;
    use super::*;
    use crate::ops::f16::{scalar_from_f32, to_f32};

    #[test]
    fn signed_q8_k_scales_follow_the_first_maximum() {
        let mut x = [0.; 768];
        x[0] = 127.;
        x[255] = -127.;
        x[32] = 0.5;
        x[33] = -1.5;
        x[256] = -254.;
        x[257] = 254.;
        x[270] = 3.;
        let acts = Q8Acts::for_k(&x);
        assert_eq!(acts.d[..8], [-1.; 8]);
        assert_eq!(acts.d[8..16], [2.; 8]);
        assert_eq!(acts.d[16..], [0.; 8]);
        assert_eq!(acts.q[32..34], [0, 2]);
        assert_eq!(acts.sum[1], 2.);
        assert_eq!(acts.sum[8], 2.);
        assert!(acts.q[512..].iter().all(|&q| q == 0));
        for (block, &sum) in acts.q.chunks_exact(32).zip(&acts.sum) {
            assert_eq!(sum, block.iter().map(|&c| f32::from(c)).sum::<f32>());
        }
    }

    #[test]
    fn signed_k_extremes_across_lanes_preserve_first_sign() {
        let mut x = [0.; 256];
        for i in 0..256 {
            x.fill(0.125);
            x[i] = 8.;
            let j = (i + 173) % 256;
            x[j] = -8.;
            let peak = if i < j { 8. } else { -8. };
            let acts = Q8Acts::for_k(&x);
            assert_eq!(acts.d, [1. / (-127. / peak); 8]);
            assert_eq!(acts.q[i], if i < j { -127 } else { 127 });
            assert_eq!(acts.q[j], -acts.q[i]);
        }
    }

    // Use the scalar GGUF dequantizer with unit scales to read the two
    // independent integer coefficients. This does not use any of the
    // projection unpackers, packed activations, or NEON reductions.
    fn reference(ty: GgmlType, weights: &[u8], x: &[f32], batch: bool) -> f32 {
        let mut val = 0.;
        let stride = ty.block_bytes().unwrap() as usize;
        for (w, src) in weights.chunks_exact(stride).zip(x.chunks_exact(256)) {
            let peak = src
                .iter()
                .copied()
                .fold(0f32, |a, b| if b.abs() > a.abs() { b } else { a });
            if peak == 0. {
                continue;
            }
            let inv = -127. / peak;
            let dx = 1. / inv;
            let offset = if ty == GgmlType::Q6K { 208 } else { 0 };
            let mut block = w.to_vec();
            let mut terms = [[0i32; 8]; 2];
            let mut scales = [0.; 2];
            let count = if offset == 0 { 2 } else { 1 };
            for part in 0..count {
                let at = offset + 2 * part;
                scales[part] = dx * to_f32(u16::from_le_bytes([w[at], w[at + 1]]));
                block[offset..offset + 2 * count].fill(0);
                block[at..at + 2].copy_from_slice(&scalar_from_f32(1.).to_le_bytes());
                for (j, (integer, &x)) in dequant::dequant(ty, &block, 256)
                    .unwrap()
                    .into_iter()
                    .zip(src)
                    .enumerate()
                {
                    terms[part][j / 32] += integer as i32 * (x * inv).round_ties_even() as i32;
                }
            }
            let sum = |v: &[i32]| v.iter().sum::<i32>() as f32;
            if batch {
                val = scales[1].mul_add(sum(&terms[1]), val);
                val = scales[0].mul_add(sum(&terms[0]), val);
            } else if ty == GgmlType::Q6K {
                val += scales[0] * sum(&terms[0]);
            } else {
                for i in (0..8).step_by(2) {
                    val = scales[0].mul_add(terms[0][i] as f32, val);
                    val = scales[0].mul_add(terms[0][i + 1] as f32, val);
                    if ty == GgmlType::Q5K {
                        val = scales[1].mul_add(sum(&terms[1][i..i + 2]), val);
                    }
                }
                if ty == GgmlType::Q4K {
                    val = scales[1].mul_add(sum(&terms[1]), val);
                }
            }
        }
        val
    }

    #[test]
    fn k_quant_batch_and_single_row_suffix_have_their_own_reductions() {
        let x: Vec<_> = random_bytes(N_IN * 17, 113)
            .into_iter()
            .map(|b| (f32::from(b) - 123.) * 0.019)
            .collect();
        for (ty, size, off) in [
            (GgmlType::Q4K, 144, 0),
            (GgmlType::Q5K, 176, 0),
            (GgmlType::Q6K, 210, 208),
        ] {
            let mut w = random_bytes(size * 2 * 8, 42);
            for (i, block) in w.chunks_exact_mut(size).enumerate() {
                block[off..off + 2].copy_from_slice(&(0x2103u16 + i as u16).to_le_bytes());
                if off == 0 {
                    block[2..4].copy_from_slice(&0x25c5u16.to_le_bytes());
                }
            }
            let mat = QuantMat::new(&w, ty, 8, N_IN).unwrap().for_cpu_inference();
            let mut batch = Vec::new();
            let mut single = Vec::new();
            for v in x.chunks_exact(N_IN) {
                for weights in w.chunks_exact(size * 2) {
                    single.push(reference(ty, weights, v, false));
                    batch.push(reference(ty, weights, v, true));
                }
            }
            assert_ne!(batch, single);
            for m in [1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17] {
                let y = mat.project_rows(&x[..N_IN * m], m).unwrap();
                let full = m / 4 * 4 * 8;
                assert_eq!(&y[..full], &batch[..full], "{ty:?} m={m}");
                assert_eq!(&y[full..], &single[full..m * 8], "{ty:?} m={m}");
            }
        }
    }

    #[test]
    fn adjacent_rows_match_scalar_reductions_for_unaligned_tasks() {
        for (ty, size) in [
            (GgmlType::Q4K, 144),
            (GgmlType::Q5K, 176),
            (GgmlType::Q8_0, 34),
        ] {
            for blocks in [1, 3, 8, 27] {
                let width = blocks * ty.block_elements().unwrap() as usize;
                let mut w = random_bytes(size * blocks * 16, 13);
                for (i, block) in w.chunks_exact_mut(size).enumerate() {
                    block[..2].copy_from_slice(&(0x2145u16 + i as u16).to_le_bytes());
                    block[2..4].copy_from_slice(&(0x1971u16 + 7 * i as u16).to_le_bytes());
                }
                let mat = QuantMat::new(&w, ty, 16, width)
                    .unwrap()
                    .for_cpu_inference();
                let x: Vec<_> = random_bytes(width, 71)
                    .into_iter()
                    .map(|v| (f32::from(v) - 128.) * 0.037)
                    .collect();
                let acts = mat.quantized_acts(&x).unwrap();
                let input = acts.row(0, width);
                let want: Vec<_> = (0..16)
                    .map(|i| mat.row_dot_dispatch(i, &x, Some(&input)))
                    .collect();
                for start in 0..4 {
                    for end in start..=16 {
                        let mut got = vec![0.0; end - start];
                        mat.cpu_rows(start, &x, Some(&input), &mut got);
                        assert_eq!(got, want[start..end], "{ty:?} {width} {start}..{end}");
                    }
                }
            }
        }
    }

    #[test]
    fn q5_prompt_uses_the_original_floats_at_the_batch_boundary() {
        let n = 137;
        let w = row(GgmlType::Q5_0, 22, 32, &[0]).repeat(n);
        let mut varied = w;
        for (i, b) in varied.chunks_exact_mut(22).enumerate() {
            b[15] ^= i as u8;
        }
        let mat = QuantMat::new(&varied, GgmlType::Q5_0, n, N_IN)
            .unwrap()
            .for_cpu_inference();
        let x: Vec<_> = random_bytes(N_IN * 33, 131)
            .into_iter()
            .map(|x| f32::from(x) * 0.013 - 1.04)
            .collect();
        for m in [31, 32, 33] {
            let y = mat.project_rows(&x[..m * N_IN], m).unwrap();
            for i in [0, m - 1] {
                let v = &x[N_IN * i..N_IN * (i + 1)];
                if m == 31 {
                    assert_eq!(mat.matmul(v, 1).unwrap(), &y[n * i..n * (i + 1)]);
                } else {
                    for j in [0, 127, 128, n - 1] {
                        let row = mat.row(j).unwrap();
                        let expected = v.iter().zip(&row).fold(0., |a, (&b, &c)| b.mul_add(c, a));
                        assert_eq!(y[n * i + j], expected);
                    }
                }
            }
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn iq4_cpu_tiles_match_scalar_q8_dots_and_leave_float_projection_unchanged() {
    use super::QuantMat;
    for k in [32, 160, 512, 2048] {
        let mut x: Vec<_> = (0..33 * k)
            .map(|i| ((i * 769 + i / 13) % 991) as f32 / 131. - 4.)
            .collect();
        x[..32].fill(0.0);
        let acts = Q8Acts::for_q8_0(&x);
        for n in [1, 7, 12, 16, 32] {
            let mut data = random_bytes(1 + n * (k / 32) * 18, 0x0723 + n as u64);
            // Deliberately unaligned, with per-block signed scales.
            for (i, w) in data[1..].chunks_exact_mut(18).enumerate() {
                let d = (0x211fu16 + (i % 541) as u16) | if i % 3 == 0 { 0x8000 } else { 0 };
                w[..2].copy_from_slice(&d.to_le_bytes());
            }
            let weights = &data[1..];
            let plain = QuantMat::new(weights, GgmlType::Iq4Nl, n, k).unwrap();
            assert!(!plain.supports_q8_acts());
            let float_out = QuantMat::matmul_many_cpu(&[(&plain, &x[..k])]).unwrap();
            let reference = dequant::dequant(GgmlType::Iq4Nl, weights, k * n).unwrap();
            for j in 0..n {
                check(
                    "float IQ4",
                    float_out[0][j],
                    &reference[j * k..(j + 1) * k],
                    &x[..k],
                );
            }
            let packed = plain.for_cpu_inference();
            assert!(packed.supports_q8_acts());
            let mut expected = Vec::with_capacity(n * 33);
            for t in 0..33 {
                for row in weights.chunks_exact(k / 32 * 18) {
                    let mut y = 0.0;
                    for (b, w) in row.chunks_exact(18).enumerate() {
                        let d = dequant::f16_to_f32(u16::from_le_bytes([w[0], w[1]]));
                        let block = t * (k / 32) + b;
                        let mut dot = 0i32;
                        for i in 0..32 {
                            let code = if i < 16 {
                                w[i + 2] & 15
                            } else {
                                w[i - 16 + 2] >> 4
                            };
                            let value = dequant::IQ4_NL_VALUES[code as usize] as i32;
                            dot += value * i32::from(acts.q[block * 32 + i]);
                        }
                        y = (d * acts.d[block]).mul_add(dot as f32, y);
                    }
                    expected.push(y);
                }
            }
            for m in [1, 4, 7, 8, 15, 16, 17, 33] {
                let input = &x[..m * k];
                let actual = QuantMat::matmul_many_cpu(&[(&packed, input)]).unwrap();
                assert_eq!(actual[0], expected[..m * n], "m={m}, n={n}, k={k}");
            }
        }
    }
}
