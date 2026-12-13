//! CPU prefill with float activations. Transpose short runs of tokens so
//! each unpacked weight feeds a vector of independent dot products. Keeping
//! the accumulation order of `dot_f32` avoids a second activation quantization.

use super::QuantMat;
use crate::thread_pool::{cpu_threads, par_chunks_mut};
use allpaka_dtype::{dequant, GgmlType};

const LANES: usize = 8;
type Tile = [f32; LANES];

pub(super) fn product(mat: &QuantMat<'_>, x: &[f32], m: usize) -> Vec<f32> {
    let (k, n) = (mat.n_in, mat.n_out);
    let sum_width = match mat.ty {
        GgmlType::Q2K => 16,
        GgmlType::Q4K | GgmlType::Q5K => 32,
        _ => 0,
    };
    // Q8_0 on NEON shares vector loads across independent row-major
    // inputs, so it needs no transposed copy.
    let packed_rows = if mat.ty == GgmlType::Q8_0 { 0 } else { k };
    let threads = if x.len().saturating_mul(n) < 2 << 20 {
        1
    } else {
        cpu_threads()
    };
    // Reuse the buffers across long prompts. Allow at most 4 MiB of
    // scratch, or a single tile for exceptionally wide projections.
    let sum_blocks = k.checked_div(sum_width).unwrap_or(0);
    let capacity = ((4 << 20) / size_of::<Tile>() / (packed_rows + n + sum_blocks))
        .clamp(1, m.div_ceil(LANES));
    let mut packed = vec![[0.; LANES]; capacity * packed_rows];
    let mut sums = vec![[0.; LANES]; capacity * sum_blocks];
    let mut dots = vec![[0.; LANES]; capacity * n];
    let mut y = vec![0.; m * n];
    let batch = capacity * LANES;
    for (input, output) in x.chunks(batch * k).zip(y.chunks_mut(batch * n)) {
        let tiles = input.len().div_ceil(LANES * k);
        let values = &mut packed[..tiles * packed_rows];
        // Unused lanes in the last tile never participate in a reduction
        // across lanes and are skipped on the way back to row-major order.
        for (src, tile) in input.chunks(LANES * k).zip(values.chunks_exact_mut(k)) {
            for (lane, row) in src.chunks_exact(k).enumerate() {
                for (dst, &v) in tile.iter_mut().zip(row) {
                    dst[lane] = v;
                }
            }
        }
        // Each weight row in the tile reuses the same sums for its min correction.
        if sum_width != 0 {
            for (sum, block) in sums.iter_mut().zip(values.chunks_exact(sum_width)) {
                let mut acc = [0.; LANES];
                for x in block {
                    for i in 0..LANES {
                        acc[i] += x[i];
                    }
                }
                *sum = acc;
            }
        }
        let results = &mut dots[..tiles * n];
        par_chunks_mut(results, (tiles * n).div_ceil(threads), |_, start, part| {
            for (i, dst) in part.iter_mut().enumerate() {
                let tile = (start + i) / n;
                let off = ((start + i) % n) * mat.row_bytes;
                let w = &mat.data[off..off + mat.row_bytes];
                let x = &values[tile * packed_rows..(tile + 1) * packed_rows];
                let sums = &sums[tile * sum_blocks..];
                *dst = match mat.ty {
                    GgmlType::Q4K => q4_q5_dot::<false>(w, x, sums),
                    GgmlType::Q5K => q4_q5_dot::<true>(w, x, sums),
                    GgmlType::Q2K => q2_q3_dot::<false>(w, x, sums),
                    GgmlType::Q3K => q2_q3_dot::<true>(w, x, sums),
                    GgmlType::Q6K => q6_dot(w, x),
                    #[cfg(target_arch = "aarch64")]
                    GgmlType::Q8_0 => q8_dot(w, &input[tile * LANES * k..], k),
                    _ => unreachable!("unsupported batched format"),
                };
            }
        });
        for (dst, tile) in output.chunks_mut(n * LANES).zip(results.chunks_exact(n)) {
            for (lane, row) in dst.chunks_exact_mut(n).enumerate() {
                for (v, dot) in row.iter_mut().zip(tile) {
                    *v = dot[lane];
                }
            }
        }
    }
    y
}

// Q5_K stores an extra bit per value between the shared scale header
// and the same low-nibble layout used by Q4_K.
#[inline(always)]
fn q4_q5_dot<const Q5: bool>(w: &[u8], x: &[Tile], sums: &[Tile]) -> Tile {
    let mut total = [0.; LANES];
    let start = if Q5 { 48 } else { 16 };
    for (bi, block) in w.chunks_exact(start + 128).enumerate() {
        let d = dequant::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = dequant::f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let mut dot = [0.; LANES];
        let mut min = [0.; LANES];
        for pair in 0..4 {
            let first = (bi * 4 + pair) * 64;
            let v = &x[first..first + 64];
            let q = &block[start + 32 * pair..start + 32 * (pair + 1)];
            let (sc1, mn1) = dequant::scale_min_k4(2 * pair, &block[4..16]);
            let (sc2, mn2) = dequant::scale_min_k4(2 * pair + 1, &block[4..16]);
            let mut lo = [0.; LANES];
            let mut hi = [0.; LANES];
            for k in 0..32 {
                let high = if Q5 { block[16 + k] >> (pair * 2) } else { 0 };
                let a = ((q[k] & 15) | ((high & 1) << 4)) as f32;
                let b = ((q[k] >> 4) | ((high & 2) << 3)) as f32;
                for i in 0..LANES {
                    lo[i] += a * v[k][i];
                    hi[i] += b * v[k + 32][i];
                }
            }
            let sl = &sums[first / 32];
            let sh = &sums[first / 32 + 1];
            for i in 0..LANES {
                dot[i] += sc1 * lo[i] + sc2 * hi[i];
                min[i] += mn1 * sl[i] + mn2 * sh[i];
            }
        }
        for i in 0..LANES {
            total[i] += d * dot[i] - dmin * min[i];
        }
    }
    total
}

#[inline(always)]
fn q6_dot(w: &[u8], x: &[Tile]) -> Tile {
    let mut total = [0.; LANES];
    for (bi, block) in w.chunks_exact(210).enumerate() {
        let d = dequant::f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
        let mut sum = [0.; LANES];
        for half in 0..2 {
            let ql = &block[half * 64..half * 64 + 64];
            let qh = &block[128 + half * 32..160 + half * 32];
            let sc = &block[192 + half * 8..200 + half * 8];
            let start = bi * 256 + half * 128;
            let v = &x[start..start + 128];
            for quarter in 0..4 {
                let weight = |k: usize| {
                    let low = (ql[k + 32 * (quarter % 2)] >> ((quarter / 2) * 4)) & 15;
                    let high = (qh[k] >> (quarter * 2)) & 3;
                    (low | (high << 4)) as f32 - 32.
                };
                let mut lo = [0.; LANES];
                let mut hi = [0.; LANES];
                for k in 0..16 {
                    let a = weight(k);
                    let b = weight(k + 16);
                    for i in 0..LANES {
                        lo[i] += a * v[quarter * 32 + k][i];
                        hi[i] += b * v[quarter * 32 + k + 16][i];
                    }
                }
                let sc1 = sc[2 * quarter] as i8 as f32;
                let sc2 = sc[2 * quarter + 1] as i8 as f32;
                for i in 0..LANES {
                    sum[i] += sc1 * lo[i];
                    sum[i] += sc2 * hi[i];
                }
            }
        }
        for i in 0..LANES {
            total[i] += d * sum[i];
        }
    }
    total
}

// Both formats pack four 32-value stripes of low bits into 32 bytes.
// Q3_K has a sign plane and signed scales. Q2_K has unsigned nibbles
// for the scale and the correction applied to each group of 16 inputs.
#[inline(always)]
fn q2_q3_dot<const Q3: bool>(w: &[u8], x: &[Tile], sums: &[Tile]) -> Tile {
    let mut total = [0.; LANES];
    let start = if Q3 { 32 } else { 16 };
    for (bi, block) in w.chunks_exact(if Q3 { 110 } else { 84 }).enumerate() {
        let scale = if Q3 { 108 } else { 80 };
        let d = dequant::f16_to_f32(u16::from_le_bytes([block[scale], block[scale + 1]]));
        let dmin = if Q3 {
            0.
        } else {
            dequant::f16_to_f32(u16::from_le_bytes([block[82], block[83]]))
        };
        let scales = if Q3 {
            allpaka_dtype::unpack_q3_k_scales_raw(&block[96..108]).map(|v| v as u8)
        } else {
            block[..16].try_into().unwrap()
        };
        let mut dot = [0.; LANES];
        let mut min = [0.; LANES];
        for (g, &sc) in scales.iter().enumerate() {
            let first = bi * 16 + g;
            let v = &x[first * 16..first * 16 + 16];
            // Each stripe has two groups, at shifts 0, 2, 4 and 6.
            let p = (g / 8) * 32 + (g % 2) * 16;
            let q = &block[start + p..start + p + 16];
            let mut partial = [0.; LANES];
            for k in 0..16 {
                let low = (q[k] >> (g & 6)) & 3;
                let sign = if Q3 && block[(g % 2) * 16 + k] & (1 << (g / 2)) == 0 {
                    4
                } else {
                    0
                };
                let a = (low as i8 - sign) as f32;
                for i in 0..LANES {
                    partial[i] += a * v[k][i];
                }
            }
            let s = if Q3 {
                sc as f32 - 32.
            } else {
                (sc & 15) as f32
            };
            for i in 0..LANES {
                dot[i] += s * partial[i];
                if !Q3 {
                    min[i] += (sc >> 4) as f32 * sums[first][i];
                }
            }
        }
        for i in 0..LANES {
            total[i] += if Q3 {
                d * dot[i]
            } else {
                d * dot[i] - dmin * min[i]
            };
        }
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn q8_dot(w: &[u8], input: &[f32], k: usize) -> Tile {
    #[inline(always)]
    fn rows<const N: usize>(w: &[u8], input: &[f32], k: usize) -> [f32; N] {
        assert!(w.len() / 34 == k / 32 && k % 32 == 0 && input.len() / k >= N);
        let mut total = [0.; N];
        for (b, blk) in w.chunks_exact(34).enumerate() {
            let d = dequant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            // SAFETY: There are N rows with k floats each and k / 32 blocks.
            // Block b reads 32 floats from offset b * 32 in each of the rows.
            let dots =
                unsafe { super::dot_neon::dot_q8_0_block_neon::<N>(blk, &input[b * 32..], k) };
            for i in 0..N {
                total[i] += d * dots[i];
            }
        }
        total
    }
    if input.len() >= LANES * k {
        return rows(w, input, k);
    }
    let mut total = [0.; LANES];
    let first = if input.len() >= 4 * k {
        total[..4].copy_from_slice(&rows::<4>(w, input, k));
        4
    } else {
        0
    };
    for (v, row) in total[first..]
        .iter_mut()
        .zip(input[first * k..].chunks_exact(k))
    {
        *v = super::dot_f32::dot_q8_0(w, row);
    }
    total
}
