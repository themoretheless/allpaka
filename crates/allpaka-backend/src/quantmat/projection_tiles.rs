//! AArch64 SDOT for multiple projections sharing Q8 activations.
//! Each lane represents one token. A four-byte weight group is broadcast
//! across four tokens at a time. Integer products precede scaling in the
//! same order as the single-token kernels in `dot_neon` for 32-value scales.
//! Q8_K batches accumulate complete 256-value integer blocks before scaling.

#![allow(clippy::incompatible_msrv)]

use super::dot_neon::{
    unpack_q3_k_i8, unpack_q4_k_i8, unpack_q5_0_i8, unpack_q5_k_i8, unpack_q6_k_i8,
};
use super::{Q8Acts, QuantMat};
use crate::thread_pool::par_chunks_mut;
use allpaka_dtype::{dequant, scale_min_k4, GgmlType};
use std::arch::aarch64::*;

const TOKENS: usize = 8;
const COLS: usize = 4;

#[repr(align(16))]
#[derive(Clone)]
struct Panel {
    // q[group][4 * lane..4 * lane + 4] holds four adjacent input values.
    q: [[i8; 4 * TOKENS]; 8],
    d: [f32; TOKENS],
    sum: [f32; TOKENS],
}

fn pack(acts: &Q8Acts, k: usize, base: usize, m: usize) -> Vec<Panel> {
    let nb = k / 32;
    let mut data = vec![
        Panel {
            q: [[0; 4 * TOKENS]; 8],
            d: [0.; TOKENS],
            sum: [0.; TOKENS]
        };
        nb * m.div_ceil(TOKENS)
    ];
    for (t, panels) in data.chunks_exact_mut(nb).enumerate() {
        for lane in 0..TOKENS.min(m - t * TOKENS) {
            let row = acts.row(base + t * TOKENS + lane, k);
            for (i, panel) in panels.iter_mut().enumerate() {
                panel.d[lane] = row.d[i];
                panel.sum[lane] = row.sum[i];
                let src = row.block(i);
                for (offset, dest) in panel.q.iter_mut().enumerate() {
                    dest[lane * 4..lane * 4 + 4].copy_from_slice(&src[offset * 4..offset * 4 + 4]);
                }
            }
        }
    }
    data
}

type Acc = [float32x4_t; TOKENS / 4];

#[inline(always)]
unsafe fn add_dot(mut sum: int32x4_t, x: &[[i8; TOKENS * 4]], w: int8x16_t, m: usize) -> int32x4_t {
    // The caller passes four groups and an index into TOKENS / 4 vectors.
    debug_assert!(x.len() >= 4 && m < TOKENS / 4);
    sum = vdotq_laneq_s32::<0>(sum, vld1q_s8(x[0].as_ptr().add(m * 16)), w);
    sum = vdotq_laneq_s32::<1>(sum, vld1q_s8(x[1].as_ptr().add(m * 16)), w);
    sum = vdotq_laneq_s32::<2>(sum, vld1q_s8(x[2].as_ptr().add(m * 16)), w);
    vdotq_laneq_s32::<3>(sum, vld1q_s8(x[3].as_ptr().add(m * 16)), w)
}

#[inline(always)]
unsafe fn store(acc: Acc) -> [f32; TOKENS] {
    let mut out = [0.; TOKENS];
    for (dest, val) in out.chunks_exact_mut(4).zip(acc) {
        vst1q_f32(dest.as_mut_ptr(), val);
    }
    out
}
#[target_feature(enable = "dotprod")]
unsafe fn tile_q45<const Q5: bool>(w: &[u8], panels: &[Panel]) -> [f32; TOKENS] {
    let start = if Q5 { 48 } else { 16 };
    let mut acc = [vdupq_n_f32(0.0); TOKENS / 4];
    for (block, group) in w.chunks_exact(start + 128).zip(panels.chunks_exact(8)) {
        let d = dequant::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dm = dequant::f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        for index in 0..4 {
            let off = start + index * 32;
            let q = &block[off..off + 32];
            let mut lo = [0i8; 32];
            let mut hi = [0i8; 32];
            if Q5 {
                let shift = (index * 2) as u8;
                unpack_q5_k_i8(q, &block[16..48], shift, shift + 1, &mut lo, &mut hi);
            } else {
                unpack_q4_k_i8(q, &mut lo, &mut hi);
            }
            for (part, weights) in [&lo, &hi].into_iter().enumerate() {
                let j = index * 2 + part;
                let (sc, mn) = scale_min_k4(j, &block[4..16]);
                let panel = &group[j];
                let a = vld1q_s8(weights.as_ptr());
                let b = vld1q_s8(weights.as_ptr().add(16));
                for (m, c) in acc.iter_mut().enumerate() {
                    let s = add_dot(vdupq_n_s32(0), &panel.q, a, m);
                    let v = vcvtq_f32_s32(add_dot(s, &panel.q[4..], b, m));
                    let dx = vld1q_f32(panel.d.as_ptr().add(4 * m));
                    let sum = vld1q_f32(panel.sum.as_ptr().add(4 * m));
                    let term = vsubq_f32(
                        vmulq_n_f32(vmulq_f32(dx, v), sc * d),
                        vmulq_n_f32(sum, mn * dm),
                    );
                    *c = vaddq_f32(*c, term);
                }
            }
        }
    }
    store(acc)
}

#[target_feature(enable = "dotprod")]
unsafe fn tile_q36<const Q3: bool, const SUPER: bool>(w: &[u8], panels: &[Panel]) -> [f32; TOKENS] {
    let stride = if Q3 { 110 } else { 210 };
    let mut acc = [vdupq_n_f32(0.0); TOKENS / 4];
    for (block, group) in w.chunks_exact(stride).zip(panels.chunks_exact(8)) {
        let d = dequant::f16_to_f32(u16::from_le_bytes([block[stride - 2], block[stride - 1]]));
        let sc = if Q3 {
            allpaka_dtype::unpack_q3_k_scales_raw(&block[96..108]).map(|s| s - 32)
        } else {
            std::array::from_fn(|i| block[192 + i] as i8)
        };
        let mut dots = [vdupq_n_s32(0); TOKENS / 4];
        for half in 0..2 {
            let mut quarters = [[0i8; 32]; 4];
            if Q3 {
                let q = &block[32 + half * 32..64 + half * 32];
                for (i, dst) in quarters.iter_mut().enumerate() {
                    unpack_q3_k_i8(q, &block[..32], (2 * i) as u8, 1 << (4 * half + i), dst);
                }
            } else {
                unpack_q6_k_i8(
                    &block[half * 64..half * 64 + 64],
                    &block[128 + half * 32..160 + half * 32],
                    &mut quarters,
                );
            }
            for (part, weights) in quarters.iter().enumerate() {
                let j = half * 4 + part;
                let panel = &group[j];
                let a = vld1q_s8(weights.as_ptr());
                let b = vld1q_s8(weights.as_ptr().add(16));
                for (m, c) in acc.iter_mut().enumerate() {
                    if SUPER {
                        let v0 = add_dot(vdupq_n_s32(0), &panel.q, a, m);
                        let v1 = add_dot(vdupq_n_s32(0), &panel.q[4..], b, m);
                        dots[m] = vmlaq_n_s32(dots[m], v0, sc[2 * j] as i32);
                        dots[m] = vmlaq_n_s32(dots[m], v1, sc[2 * j + 1] as i32);
                        continue;
                    }
                    let v0 = vcvtq_f32_s32(add_dot(vdupq_n_s32(0), &panel.q, a, m));
                    let v1 = vcvtq_f32_s32(add_dot(vdupq_n_s32(0), &panel.q[4..], b, m));
                    let dot = vaddq_f32(
                        vmulq_n_f32(v0, sc[2 * j] as f32),
                        vmulq_n_f32(v1, sc[2 * j + 1] as f32),
                    );
                    let dx = vld1q_f32(panel.d.as_ptr().add(4 * m));
                    *c = vaddq_f32(*c, vmulq_f32(vmulq_n_f32(dx, d), dot));
                }
            }
        }
        if SUPER {
            for (m, c) in acc.iter_mut().enumerate() {
                let dx = vld1q_f32(group[0].d.as_ptr().add(4 * m));
                *c = vfmaq_f32(*c, vmulq_n_f32(dx, d), vcvtq_f32_s32(dots[m]));
            }
        }
    }
    store(acc)
}

#[target_feature(enable = "dotprod")]
unsafe fn tile_q2(w: &[u8], panels: &[Panel]) -> [f32; TOKENS] {
    let mut acc = [vdupq_n_f32(0.); TOKENS / 4];
    for (block, group) in w.chunks_exact(84).zip(panels.chunks_exact(8)) {
        let d = dequant::f16_to_f32(u16::from_le_bytes([block[80], block[81]]));
        let dm = dequant::f16_to_f32(u16::from_le_bytes([block[82], block[83]]));
        for half in 0..2 {
            // Q2_K sums each half separately, with a minimum correction
            // computed from quantized groups of 16 values.
            let mut partial = [vdupq_n_f32(0.); TOKENS / 4];
            for part in 0..4 {
                let j = half * 4 + part;
                let panel = &group[j];
                for i in 0..2 {
                    let q = vld1q_u8(block.as_ptr().add(16 + half * 32 + i * 16));
                    let plane = vreinterpretq_s8_u8(vandq_u8(
                        vshlq_u8(q, vdupq_n_s8(-2 * (part as i8))),
                        vdupq_n_u8(3),
                    ));
                    let sm = block[2 * j + i];
                    let sc = d * (sm & 15) as f32;
                    let mn = dm * (sm >> 4) as f32;
                    for (m, c) in partial.iter_mut().enumerate() {
                        let x = &panel.q[4 * i..];
                        let dx = vld1q_f32(panel.d.as_ptr().add(4 * m));
                        let dot = vcvtq_f32_s32(add_dot(vdupq_n_s32(0), x, plane, m));
                        let sum = vcvtq_f32_s32(add_dot(vdupq_n_s32(0), x, vdupq_n_s8(1), m));
                        *c = vaddq_f32(
                            *c,
                            vsubq_f32(
                                vmulq_n_f32(vmulq_f32(dx, dot), sc),
                                vmulq_n_f32(vmulq_f32(dx, sum), mn),
                            ),
                        );
                    }
                }
            }
            for (c, v) in acc.iter_mut().zip(partial) {
                *c = vaddq_f32(*c, v);
            }
        }
    }
    store(acc)
}

#[target_feature(enable = "dotprod")]
unsafe fn tile_q8<const Q5: bool, const IQ4: bool>(
    w: &[u8],
    panels: &[Panel],
) -> [[f32; TOKENS]; COLS] {
    // Four columns share each load and widen their binary16 scales together.
    let stride = if IQ4 {
        18
    } else if Q5 {
        22
    } else {
        34
    };
    let row_bytes = panels.len() * stride;
    assert_eq!(w.len(), row_bytes * COLS);
    let mut acc = [[vdupq_n_f32(0.0); TOKENS / 4]; COLS];
    for (i, panel) in panels.iter().enumerate() {
        let mut scales = [0u16; 4];
        for (j, scale) in scales.iter_mut().enumerate() {
            let k = j * row_bytes + i * stride;
            *scale = u16::from_le_bytes([w[k], w[k + 1]]);
        }
        let scale = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(scales.as_ptr())));
        let mut dw = [0.; 4];
        vst1q_f32(dw.as_mut_ptr(), scale);
        for (j, (column, da)) in acc.iter_mut().zip(dw).enumerate() {
            let offset = j * row_bytes + stride * i;
            let block = &w[offset..offset + stride];
            let mut unpacked = [0i8; 32];
            let q: *const u8 = if Q5 {
                let high = u32::from_le_bytes(block[2..6].try_into().unwrap());
                unpack_q5_0_i8(&block[6..22], high, &mut unpacked);
                unpacked.as_ptr().cast()
            } else {
                block.as_ptr().add(2)
            };
            let (a, b) = super::dot_neon::load_q8_pair::<IQ4>(q);
            for (m, c) in column.iter_mut().enumerate() {
                let s = add_dot(vdupq_n_s32(0), &panel.q, a, m);
                let sum = add_dot(s, &panel.q[4..], b, m);
                let dx = vld1q_f32(panel.d.as_ptr().add(4 * m));
                let scales = vmulq_n_f32(dx, da);
                let dots = vcvtq_f32_s32(sum);
                *c = if Q5 {
                    vaddq_f32(*c, vmulq_f32(scales, dots))
                } else {
                    vfmaq_f32(*c, dots, scales)
                };
            }
        }
    }
    acc.map(|column| store(column))
}

// Pair adjacent Q4_K or Q5_K rows so both use each eight-token input
// panel while it is hot. Keep 32-value dots in integers until all eight
// have contributed. GGML's ARM GEMM applies bias before the scaled dot.
#[target_feature(enable = "dotprod")]
unsafe fn tile_k45<const Q5: bool>(weights: &[u8], panels: &[Panel]) -> [[f32; TOKENS]; COLS] {
    let start = if Q5 { 48 } else { 16 };
    let block_len = start + 128;
    let row_len = panels.len() / 8 * block_len;
    debug_assert_eq!(weights.len(), COLS * row_len);
    let mut out = [[0.; TOKENS]; COLS];

    for (dest, pair) in out
        .chunks_exact_mut(2)
        .zip(weights.chunks_exact(2 * row_len))
    {
        let mut acc = [[vdupq_n_f32(0.); TOKENS / 4]; 2];
        let (first, next) = pair.split_at(row_len);
        let blocks = first
            .chunks_exact(block_len)
            .zip(next.chunks_exact(block_len));
        for ((a, b), input) in blocks.zip(panels.chunks_exact(8)) {
            let w = [a, b];
            let coeff = w.map(super::dot_neon::k4_coefficients);
            let mut dots = [[vdupq_n_s32(0); TOKENS / 4]; 2];
            for index in 0..4 {
                let pairs = w.map(|block| {
                    let offset = start + 32 * index;
                    let q = &block[offset..offset + 32];
                    let mut lo = [0i8; 32];
                    let mut hi = [0i8; 32];
                    if Q5 {
                        let shift = (index * 2) as u8;
                        unpack_q5_k_i8(q, &block[16..48], shift, shift + 1, &mut lo, &mut hi);
                    } else {
                        unpack_q4_k_i8(q, &mut lo, &mut hi);
                    }
                    [lo, hi]
                });
                for (half, panel) in input[2 * index..2 * index + 2].iter().enumerate() {
                    let j = 2 * index + half;
                    for r in 0..2 {
                        let a = vld1q_s8(pairs[r][half].as_ptr());
                        let b = vld1q_s8(pairs[r][half].as_ptr().add(16));
                        let scale = i32::from(coeff[r].0[j]);
                        for (m, dot) in dots[r].iter_mut().enumerate() {
                            let lo = add_dot(vdupq_n_s32(0), &panel.q, a, m);
                            let whole = add_dot(lo, &panel.q[4..], b, m);
                            *dot = vmlaq_n_s32(*dot, whole, scale);
                        }
                    }
                }
            }
            // The bias only needs each group's integer code sum.
            // Accumulate it separately to leave registers for both dots.
            let mut mins = [[vdupq_n_s32(0); TOKENS / 4]; 2];
            for (j, panel) in input.iter().enumerate() {
                for (m, sums) in panel.sum.chunks_exact(4).enumerate() {
                    let sum = vcvtq_s32_f32(vld1q_f32(sums.as_ptr()));
                    for r in 0..2 {
                        mins[r][m] = vmlaq_n_s32(mins[r][m], sum, i32::from(coeff[r].1[j]));
                    }
                }
            }
            for r in 0..2 {
                let d = dequant::f16_to_f32(u16::from_le_bytes([w[r][0], w[r][1]]));
                let dm = dequant::f16_to_f32(u16::from_le_bytes([w[r][2], w[r][3]]));
                for (m, c) in acc[r].iter_mut().enumerate() {
                    let dx = vld1q_f32(input[0].d.as_ptr().add(4 * m));
                    let scale = vmulq_n_f32(dx, d);
                    let min = vmulq_n_f32(dx, dm);
                    *c = vfmaq_f32(
                        vfmsq_f32(*c, min, vcvtq_f32_s32(mins[r][m])),
                        scale,
                        vcvtq_f32_s32(dots[r][m]),
                    );
                }
            }
        }
        dest[0] = store(acc[0]);
        dest[1] = store(acc[1]);
    }
    out
}

/// All matrices share the same input. Each job owns a strip of columns in
/// up to eight output rows. The final short panel leaves empty slices in
/// unused lanes. No transpose of the full result or cross-thread writes.
pub(super) fn product(
    items: &[(&QuantMat<'_>, &[f32])],
    acts: &Q8Acts,
    out: &mut [Vec<f32>],
    threads: usize,
) {
    let k = items[0].0.n_in;
    let m = items[0].1.len() / k;
    let grouped = items[0].0.scale == super::ActScale::Super256;
    let tiled = if grouped { m / 4 * 4 } else { m };
    let nb = k / 32;
    // Limit the extra copy of the quantized input to 4 MiB or one panel.
    let batch = ((4 << 20) / size_of::<Panel>() / nb).max(1) * TOKENS;
    for base in (0..tiled).step_by(batch) {
        let rows = (tiled - base).min(batch);
        let panels = pack(acts, k, base, rows);
        let mut work = Vec::new();
        for ((mat, _), y) in items.iter().zip(out.iter_mut()) {
            let n = mat.n_out;
            let cols = n.div_ceil(threads).next_multiple_of(COLS).clamp(32, 512);
            let tiles = y[base * n..(base + rows) * n].chunks_mut(TOKENS * n);
            for (input, tile) in panels.chunks_exact(nb).zip(tiles) {
                let mut ys = tile.chunks_exact_mut(n);
                let mut dest: [&mut [f32]; TOKENS] =
                    std::array::from_fn(|_| ys.next().unwrap_or_default());
                for weights in mat.data[..mat.row_bytes * n].chunks(cols * mat.row_bytes) {
                    let width = weights.len() / mat.row_bytes;
                    let slices = dest.each_mut().map(|row| {
                        let width = width.min(row.len());
                        let (first, rest) = std::mem::take(row).split_at_mut(width);
                        *row = rest;
                        first
                    });
                    work.push((input, weights, slices, mat.ty, mat.row_bytes));
                }
            }
        }
        crate::thread_pool::par_tiles_mut(&mut work, 1, threads, |_, jobs| {
            for (input, data, dest, ty, bytes) in jobs {
                for (i, weights) in data.chunks_exact(COLS * *bytes).enumerate() {
                    // SAFETY: This module requires SDOT. Each tile contains
                    // COLS complete weight rows with one input panel per 32
                    // elements. The packer always initializes all TOKENS lanes.
                    let values = unsafe {
                        match ty {
                            GgmlType::Q4K if grouped => tile_k45::<false>(weights, input),
                            GgmlType::Q5K if grouped => tile_k45::<true>(weights, input),
                            GgmlType::Q8_0 => tile_q8::<false, false>(weights, input),
                            GgmlType::Iq4Nl => tile_q8::<false, true>(weights, input),
                            GgmlType::Q5_0 => tile_q8::<true, false>(weights, input),
                            _ => std::array::from_fn::<_, COLS, _>(|i| {
                                let start = i * *bytes;
                                let row = &weights[start..start + *bytes];
                                match ty {
                                    GgmlType::Q4K => tile_q45::<false>(row, input),
                                    GgmlType::Q5K => tile_q45::<true>(row, input),
                                    GgmlType::Q3K => tile_q36::<true, false>(row, input),
                                    GgmlType::Q6K if grouped => tile_q36::<false, true>(row, input),
                                    GgmlType::Q6K => tile_q36::<false, false>(row, input),
                                    GgmlType::Q2K => tile_q2(row, input),
                                    _ => unreachable!("unsupported Q8 activation kernel"),
                                }
                            }),
                        }
                    };
                    for (lane, row) in dest.iter_mut().enumerate() {
                        if !row.is_empty() {
                            let dst = &mut row[i * COLS..(i + 1) * COLS];
                            for (slot, column) in dst.iter_mut().zip(&values) {
                                *slot = column[lane];
                            }
                        }
                    }
                }
            }
        });
    }

    if tiled < m {
        product_tail(items, acts, out, threads, tiled);
    }
}

/// A final group of one to three K-quant rows follows the single-token
/// order, including the placement of the Q4_K and Q5_K bias terms.
pub(super) fn product_tail(
    items: &[(&QuantMat<'_>, &[f32])],
    acts: &Q8Acts,
    out: &mut [Vec<f32>],
    threads: usize,
    tiled: usize,
) {
    let k = items[0].0.n_in;
    for ((w, x), y) in items.iter().zip(out) {
        let n = w.n_out;
        let suffix = &mut y[tiled * n..];
        let chunk = suffix.len().div_ceil(threads);
        par_chunks_mut(suffix, chunk, |_, offset, dst| {
            for (i, v) in dst.iter_mut().enumerate() {
                let row = tiled + (offset + i) / n;
                let start = row * k;
                *v = w.row_dot_dispatch(
                    (offset + i) % n,
                    &x[start..start + k],
                    Some(&acts.row(row, k)),
                );
            }
        });
    }
}
