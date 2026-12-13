//! AArch64 NEON kernels for quantised dot products and Q8 activation quantisation.

#![cfg(target_arch = "aarch64")]

use super::q8_acts::Q8ActsSlice;
use allpaka_dtype::dequant;
use std::arch::aarch64::*;

#[inline(always)]
pub(super) unsafe fn dot_bf16_neon(row: &[u8], x: &[f32]) -> f32 {
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    let n = x.len();
    let rp = row.as_ptr();
    let xp = x.as_ptr();
    while i + 8 <= n {
        let bits = vld1q_u16(rp.add(i * 2) as *const u16);
        let f0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(bits)));
        let f1 = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(bits));
        acc0 = vfmaq_f32(acc0, f0, vld1q_f32(xp.add(i)));
        acc1 = vfmaq_f32(acc1, f1, vld1q_f32(xp.add(i + 4)));
        i += 8;
    }
    let mut total = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < n {
        let c0 = *rp.add(i * 2);
        let c1 = *rp.add(i * 2 + 1);
        total += dequant::bf16_to_f32(u16::from_le_bytes([c0, c1])) * *xp.add(i);
        i += 1;
    }
    total
}

#[inline(always)]
/// Each block supplies 32 signed bytes starting at offset 2. The caller
/// supplies N readable 32-float windows of xs, spaced by stride floats.
pub(super) unsafe fn dot_q8_0_block_neon<const N: usize>(
    block: &[u8],
    xs: &[f32],
    stride: usize,
) -> [f32; N] {
    let mut acc0 = [vdupq_n_f32(0.0); N];
    let mut acc1 = [vdupq_n_f32(0.0); N];
    let qp = block.as_ptr().add(2) as *const i8;
    let xp = xs.as_ptr();
    for seg in [0usize, 16] {
        let q8 = vld1q_s8(qp.add(seg));
        let q16_lo = vmovl_s8(vget_low_s8(q8));
        let q16_hi = vmovl_high_s8(q8);
        let qf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_lo)));
        let qf1 = vcvtq_f32_s32(vmovl_high_s16(q16_lo));
        let qf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_hi)));
        let qf3 = vcvtq_f32_s32(vmovl_high_s16(q16_hi));
        for row in 0..N {
            let v = xp.add(row * stride + seg);
            acc0[row] = vfmaq_f32(acc0[row], qf0, vld1q_f32(v));
            acc1[row] = vfmaq_f32(acc1[row], qf1, vld1q_f32(v.add(4)));
            acc0[row] = vfmaq_f32(acc0[row], qf2, vld1q_f32(v.add(8)));
            acc1[row] = vfmaq_f32(acc1[row], qf3, vld1q_f32(v.add(12)));
        }
    }
    std::array::from_fn(|i| vaddvq_f32(vaddq_f32(acc0[i], acc1[i])))
}

#[inline(always)]
pub(super) unsafe fn q8_block_amax_sum(xs: &[f32]) -> (f32, f32) {
    let mut vmax0 = vdupq_n_f32(0.0);
    let mut vmax1 = vdupq_n_f32(0.0);
    let mut vsum0 = vdupq_n_f32(0.0);
    let mut vsum1 = vdupq_n_f32(0.0);
    let xp = xs.as_ptr();
    for k in (0..32).step_by(8) {
        let v0 = vld1q_f32(xp.add(k));
        let v1 = vld1q_f32(xp.add(k + 4));
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(v0));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(v1));
        vsum0 = vaddq_f32(vsum0, v0);
        vsum1 = vaddq_f32(vsum1, v1);
    }
    (
        vmaxvq_f32(vmaxq_f32(vmax0, vmax1)),
        vaddvq_f32(vaddq_f32(vsum0, vsum1)),
    )
}

#[inline(always)]
pub(super) unsafe fn quantize_q8_block<const Q8_0: bool>(xs: &[f32], id: f32, qp: *mut i8) {
    let round = |v| {
        if Q8_0 {
            vcvtnq_s32_f32(v)
        } else {
            vcvtaq_s32_f32(v)
        }
    };
    let vid = vdupq_n_f32(id);
    let xp = xs.as_ptr();
    for k in (0..32).step_by(16) {
        let s0 = round(vmulq_f32(vld1q_f32(xp.add(k)), vid));
        let s1 = round(vmulq_f32(vld1q_f32(xp.add(k + 4)), vid));
        let s2 = round(vmulq_f32(vld1q_f32(xp.add(k + 8)), vid));
        let s3 = round(vmulq_f32(vld1q_f32(xp.add(k + 12)), vid));
        let h01 = vcombine_s16(vqmovn_s32(s0), vqmovn_s32(s1));
        let h23 = vcombine_s16(vqmovn_s32(s2), vqmovn_s32(s3));
        let b0123 = vcombine_s8(vqmovn_s16(h01), vqmovn_s16(h23));
        vst1q_s8(qp.add(k), b0123);
    }
}

#[inline(always)]
pub(super) unsafe fn unpack_q5_0_i8(qs: &[u8], qh: u32, qw: &mut [i8; 32]) {
    let qv = vld1q_u8(qs.as_ptr());
    let mask_0f = vdupq_n_u8(0x0f);
    let bias_16 = vdupq_n_s8(16);
    let bit_mask: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let vbm = vld1q_u8(bit_mask.as_ptr());
    let qh_b0 = vdupq_n_u8((qh & 0xff) as u8);
    let qh_b1 = vdupq_n_u8(((qh >> 8) & 0xff) as u8);
    let qh_b2 = vdupq_n_u8(((qh >> 16) & 0xff) as u8);
    let qh_b3 = vdupq_n_u8(((qh >> 24) & 0xff) as u8);
    let qh_lo_bytes = vcombine_u8(vget_low_u8(qh_b0), vget_low_u8(qh_b1));
    let qh_hi_bytes = vcombine_u8(vget_low_u8(qh_b2), vget_low_u8(qh_b3));
    let h0 = vandq_u8(vtstq_u8(qh_lo_bytes, vbm), vdupq_n_u8(0x10));
    let h1 = vandq_u8(vtstq_u8(qh_hi_bytes, vbm), vdupq_n_u8(0x10));
    let x0 = vsubq_s8(
        vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qv, mask_0f), h0)),
        bias_16,
    );
    let x1 = vsubq_s8(
        vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qv, 4), h1)),
        bias_16,
    );
    vst1q_s8(qw.as_mut_ptr(), x0);
    vst1q_s8(qw.as_mut_ptr().add(16), x1);
}

// Accumulate four independent 32-element blocks with SDOT. Keep the
// horizontal reductions and rescaling in registers until the ordered sum.

#[cfg(any(target_os = "macos", target_feature = "dotprod"))]
#[target_feature(enable = "dotprod")]
#[allow(clippy::incompatible_msrv)]
#[inline]
pub(super) unsafe fn dot_q5_q8_quads<const Q5: bool, const HALF: bool>(
    row: &[u8],
    acts: &Q8ActsSlice<'_>,
) -> f32 {
    let mut total = 0.;
    let size = if Q5 { 22 } else { 34 };
    let mut sums = [vdupq_n_f32(0.); 2];
    debug_assert_eq!(row.len() % (4 * size), 0);
    for (i, tile) in row.chunks_exact(4 * size).enumerate() {
        let mut d = [0u16; 4];
        let mut dot = [vdupq_n_s32(0); 4];
        let x = &acts.q[i * 128..i * 128 + 128];
        let dx = &acts.d[i * 4..i * 4 + 4];
        for (j, acc) in dot.iter_mut().enumerate() {
            let b = &tile[size * j..size * j + size];
            d[j] = u16::from_le_bytes([b[0], b[1]]);
            let mut unpacked = [0i8; 32];
            let q = if Q5 {
                let high = u32::from_le_bytes(b[2..6].try_into().unwrap());
                unpack_q5_0_i8(&b[6..22], high, &mut unpacked);
                unpacked.as_ptr()
            } else {
                b.as_ptr().add(2).cast()
            };
            let a = x.as_ptr().add(32 * j);
            let lo = vdotq_s32(vdupq_n_s32(0), vld1q_s8(q), vld1q_s8(a));
            *acc = vdotq_s32(lo, vld1q_s8(q.add(16)), vld1q_s8(a.add(16)));
        }
        let dots = vcvtq_f32_s32(vpaddq_s32(
            vpaddq_s32(dot[0], dot[1]),
            vpaddq_s32(dot[2], dot[3]),
        ));
        // FCVTL widens all four little-endian binary16 scales exactly.
        let scales = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d.as_ptr())));
        let factors = vmulq_f32(scales, vld1q_f32(dx.as_ptr()));
        if HALF {
            // GGML Q5_0 keeps alternating blocks in two independent
            // vectors until the final horizontal reduction.
            sums[0] = vfmaq_laneq_f32::<0>(sums[0], vcvtq_f32_s32(dot[0]), factors);
            sums[1] = vfmaq_laneq_f32::<1>(sums[1], vcvtq_f32_s32(dot[1]), factors);
            sums[0] = vfmaq_laneq_f32::<2>(sums[0], vcvtq_f32_s32(dot[2]), factors);
            sums[1] = vfmaq_laneq_f32::<3>(sums[1], vcvtq_f32_s32(dot[3]), factors);
        } else if Q5 {
            let mut acc = [0.; 4];
            vst1q_f32(acc.as_mut_ptr(), vmulq_f32(factors, dots));
            for v in acc {
                total += v;
            }
        } else {
            // Keep the block order of the scalar dot and SDOT panel.
            let mut coeff = [0.; 4];
            let mut sums = [0.; 4];
            vst1q_f32(coeff.as_mut_ptr(), factors);
            vst1q_f32(sums.as_mut_ptr(), dots);
            for (factor, dot) in coeff.into_iter().zip(sums) {
                total = factor.mul_add(dot, total);
            }
        }
    }
    if HALF {
        return vaddvq_f32(sums[0]) + vaddvq_f32(sums[1]);
    }
    total
}

// The two 16-value groups in each plane have independent scales and minima.
// Reduce pairs of planes together, then add each contribution in plane order.
#[inline]
#[cfg_attr(
    any(target_os = "macos", target_feature = "dotprod"),
    target_feature(enable = "dotprod")
)]
#[allow(clippy::incompatible_msrv)]
pub(super) unsafe fn dot_q2_k_half_i8(
    q: &[u8],
    scales: &[u8],
    d: f32,
    dmin: f32,
    bi: usize,
    half: usize,
    acts: &Q8ActsSlice<'_>,
) -> f32 {
    let mut total = 0.0f32;
    let q0 = vld1q_u8(q.as_ptr());
    let q1 = vld1q_u8(q.as_ptr().add(16));
    let m3 = vdupq_n_u8(3);
    let planes = [
        (
            vreinterpretq_s8_u8(vandq_u8(q0, m3)),
            vreinterpretq_s8_u8(vandq_u8(q1, m3)),
        ),
        (
            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q0, 2), m3)),
            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q1, 2), m3)),
        ),
        (
            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q0, 4), m3)),
            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q1, 4), m3)),
        ),
        (
            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q0, 6), m3)),
            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q1, 6), m3)),
        ),
    ];

    #[cfg(any(target_os = "macos", target_feature = "dotprod"))]
    {
        let bits = &scales[half * 8..half * 8 + 8];
        let scales8 = vmovl_u8(vld1_u8(bits.as_ptr()));
        let zero = vdupq_n_s32(0);
        let ones = vdupq_n_s8(1);
        for part in 0..2 {
            let mut dots = [zero; 2];
            let mut sums = [zero; 2];
            let first = bi * 8 + half * 4 + part * 2;
            for i in 0..2 {
                let x = acts.block(first + i).as_ptr();
                let a = vld1q_s8(x);
                let b = vld1q_s8(x.add(16));
                let (q0, q1) = planes[part * 2 + i];
                dots[i] = vpaddq_s32(vdotq_s32(zero, q0, a), vdotq_s32(zero, q1, b));
                sums[i] = vpaddq_s32(vdotq_s32(zero, ones, a), vdotq_s32(zero, ones, b));
            }
            let factor = vcombine_f32(vdup_n_f32(acts.d[first]), vdup_n_f32(acts.d[first + 1]));
            let dots = vmulq_f32(vcvtq_f32_s32(vpaddq_s32(dots[0], dots[1])), factor);
            let sums = vmulq_f32(vcvtq_f32_s32(vpaddq_s32(sums[0], sums[1])), factor);
            let sm = if part == 0 {
                vmovl_u16(vget_low_u16(scales8))
            } else {
                vmovl_high_u16(scales8)
            };
            let sc = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(sm, vdupq_n_u32(15))), d);
            let mn = vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32::<4>(sm)), dmin);
            let terms = vsubq_f32(vmulq_f32(sc, dots), vmulq_f32(mn, sums));
            let mut result = [0.; 4];
            vst1q_f32(result.as_mut_ptr(), terms);
            for term in result {
                total += term;
            }
        }
    }
    #[cfg(not(any(target_os = "macos", target_feature = "dotprod")))]
    {
        let mut qw = [0i8; 32];
        for (s_idx, &(p0, p1)) in planes.iter().enumerate() {
            let blk = bi * 8 + half * 4 + s_idx;
            let xq = acts.block(blk);
            let dx = acts.d[blk];
            vst1q_s8(qw.as_mut_ptr(), p0);
            vst1q_s8(qw.as_mut_ptr().add(16), p1);
            let xv0 = vld1q_s8(xq.as_ptr());
            let xv1 = vld1q_s8(xq.as_ptr().add(16));
            let sum0 = vaddlvq_s8(xv0) as f32 * dx;
            let sum1 = vaddlvq_s8(xv1) as f32 * dx;
            let dot0 = dot_i8_neon(&qw[0..16], &xq[0..16]) as f32 * dx;
            let dot1 = dot_i8_neon(&qw[16..32], &xq[16..32]) as f32 * dx;
            let sc0 = scales[half * 8 + 2 * s_idx];
            let sc1 = scales[half * 8 + 2 * s_idx + 1];
            total += (d * (sc0 & 0xf) as f32) * dot0 - (dmin * (sc0 >> 4) as f32) * sum0;
            total += (d * (sc1 & 0xf) as f32) * dot1 - (dmin * (sc1 >> 4) as f32) * sum1;
        }
    }
    total
}

#[inline(always)]
pub(super) unsafe fn unpack_q3_k_i8(q: &[u8], hmask: &[u8], shift: u8, m: u8, qw: &mut [i8; 32]) {
    let m3 = vdupq_n_u8(3);
    let vm = vdupq_n_u8(m);
    let four = vdupq_n_u8(4);
    let vsh = vdupq_n_s8(-(shift as i8));
    for seg in [0usize, 16] {
        let qv = vld1q_u8(q.as_ptr().add(seg));
        let hv = vld1q_u8(hmask.as_ptr().add(seg));
        let crumbs = vandq_u8(vshlq_u8(qv, vsh), m3);
        let sub4 = vbicq_u8(four, vtstq_u8(hv, vm));
        let val = vsubq_s8(vreinterpretq_s8_u8(crumbs), vreinterpretq_s8_u8(sub4));
        vst1q_s8(qw.as_mut_ptr().add(seg), val);
    }
}

#[inline(always)]
pub(super) unsafe fn unpack_q5_k_i8(
    q: &[u8],
    qh: &[u8],
    bit_shift1: u8,
    bit_shift2: u8,
    lo: &mut [i8; 32],
    hi: &mut [i8; 32],
) {
    let mask_0f = vdupq_n_u8(0x0f);
    let mask_10 = vdupq_n_u8(0x10);
    let bm1 = vdupq_n_u8(1u8 << bit_shift1);
    let bm2 = vdupq_n_u8(1u8 << bit_shift2);
    for seg in [0usize, 16] {
        let qv = vld1q_u8(q.as_ptr().add(seg));
        let qhv = vld1q_u8(qh.as_ptr().add(seg));
        let h1 = vandq_u8(vtstq_u8(qhv, bm1), mask_10);
        let h2 = vandq_u8(vtstq_u8(qhv, bm2), mask_10);
        let vlo = vorrq_u8(vandq_u8(qv, mask_0f), h1);
        let vhi = vorrq_u8(vshrq_n_u8(qv, 4), h2);
        vst1q_s8(lo.as_mut_ptr().add(seg), vreinterpretq_s8_u8(vlo));
        vst1q_s8(hi.as_mut_ptr().add(seg), vreinterpretq_s8_u8(vhi));
    }
}

#[inline(always)]
pub(super) unsafe fn unpack_q4_k_i8(q: &[u8], lo: &mut [i8; 32], hi: &mut [i8; 32]) {
    let mask = vdupq_n_u8(0x0f);
    let q0 = vld1q_u8(q.as_ptr());
    let q1 = vld1q_u8(q.as_ptr().add(16));
    vst1q_s8(lo.as_mut_ptr(), vreinterpretq_s8_u8(vandq_u8(q0, mask)));
    vst1q_s8(
        lo.as_mut_ptr().add(16),
        vreinterpretq_s8_u8(vandq_u8(q1, mask)),
    );
    vst1q_s8(hi.as_mut_ptr(), vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)));
    vst1q_s8(
        hi.as_mut_ptr().add(16),
        vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)),
    );
}

#[inline(always)]
pub(super) unsafe fn unpack_q6_k_i8(ql: &[u8], qh: &[u8], quarters: &mut [[i8; 32]; 4]) {
    let mask_0f = vdupq_n_u8(0x0f);
    let mask_30 = vdupq_n_u8(0x30);
    let bias_32 = vdupq_n_s8(32);
    for seg in [0usize, 16] {
        let ql_lo = vld1q_u8(ql.as_ptr().add(seg));
        let ql_hi = vld1q_u8(ql.as_ptr().add(32 + seg));
        let qh_v = vld1q_u8(qh.as_ptr().add(seg));

        let q0_u = vorrq_u8(
            vandq_u8(ql_lo, mask_0f),
            vandq_u8(vshlq_n_u8(qh_v, 4), mask_30),
        );
        let q1_u = vorrq_u8(
            vandq_u8(ql_hi, mask_0f),
            vandq_u8(vshlq_n_u8(qh_v, 2), mask_30),
        );
        let q2_u = vorrq_u8(vshrq_n_u8(ql_lo, 4), vandq_u8(qh_v, mask_30));
        let q3_u = vorrq_u8(vshrq_n_u8(ql_hi, 4), vandq_u8(vshrq_n_u8(qh_v, 2), mask_30));

        vst1q_s8(
            quarters[0].as_mut_ptr().add(seg),
            vsubq_s8(vreinterpretq_s8_u8(q0_u), bias_32),
        );
        vst1q_s8(
            quarters[1].as_mut_ptr().add(seg),
            vsubq_s8(vreinterpretq_s8_u8(q1_u), bias_32),
        );
        vst1q_s8(
            quarters[2].as_mut_ptr().add(seg),
            vsubq_s8(vreinterpretq_s8_u8(q2_u), bias_32),
        );
        vst1q_s8(
            quarters[3].as_mut_ptr().add(seg),
            vsubq_s8(vreinterpretq_s8_u8(q3_u), bias_32),
        );
    }
}

#[inline(always)]
pub(super) unsafe fn dot_i8_neon(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(any(target_os = "macos", target_feature = "dotprod"))]
    {
        dot_i8_sdot(a, b)
    }
    #[cfg(not(any(target_os = "macos", target_feature = "dotprod")))]
    {
        let mut acc = vdupq_n_s32(0);
        let mut i = 0;
        while i + 16 <= a.len() {
            let va = vld1q_s8(a.as_ptr().add(i));
            let vb = vld1q_s8(b.as_ptr().add(i));
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(va), vget_low_s8(vb)));
            acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(va), vget_high_s8(vb)));
            i += 16;
        }
        let mut total = vaddvq_s32(acc);
        while i < a.len() {
            total += a[i] as i32 * b[i] as i32;
            i += 1;
        }
        total
    }
}

#[cfg(any(target_os = "macos", target_feature = "dotprod"))]
#[target_feature(enable = "dotprod")]
#[allow(clippy::incompatible_msrv)]
#[inline]
unsafe fn dot_i8_sdot(a: &[i8], b: &[i8]) -> i32 {
    let mut acc = vdupq_n_s32(0);
    let mut i = 0;
    while i + 16 <= a.len() {
        let va = vld1q_s8(a.as_ptr().add(i));
        let vb = vld1q_s8(b.as_ptr().add(i));
        acc = vdotq_s32(acc, va, vb);
        i += 16;
    }
    let mut total = vaddvq_s32(acc);
    while i < a.len() {
        total += a[i] as i32 * b[i] as i32;
        i += 1;
    }
    total
}

// Four independent 32-value dot products become the lanes of a single
// vector. Apply the scales in parallel and add the terms in scalar order.
#[cfg(any(target_os = "macos", target_feature = "dotprod"))]
#[target_feature(enable = "dotprod")]
#[allow(clippy::incompatible_msrv)]
#[inline]
pub(super) unsafe fn dot_q4_q5_k_i8<const Q5: bool, const SUPER: bool>(
    row: &[u8],
    acts: &Q8ActsSlice<'_>,
) -> f32 {
    let mut total = 0f32;
    let start = if Q5 { 48 } else { 16 };
    for (bi, block) in row.chunks_exact(start + 128).enumerate() {
        let d = dequant::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = dequant::f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let (sc, mn) = k4_coefficients(block);
        let scales = vmovl_u8(vld1_u8(sc.as_ptr()));
        let minima = vmovl_u8(vld1_u8(mn.as_ptr()));
        let dx = &acts.d[bi * 8..bi * 8 + 8];
        let sums = &acts.sum[bi * 8..bi * 8 + 8];
        let x = &acts.q[bi * 256..bi * 256 + 256];
        let mut mins = vdupq_n_s32(0);
        for part in 0..2 {
            let mut pairs = [vdupq_n_s32(0); 2];
            for (p, pair) in pairs.iter_mut().enumerate() {
                let index = part * 2 + p;
                let off = start + index * 32;
                let q = &block[off..off + 32];
                let mut lo = [0i8; 32];
                let mut hi = [0i8; 32];
                // Both unpackers read and write complete 32-byte groups.
                if Q5 {
                    let shift = (index * 2) as u8;
                    unpack_q5_k_i8(q, &block[16..48], shift, shift + 1, &mut lo, &mut hi);
                } else {
                    unpack_q4_k_i8(q, &mut lo, &mut hi);
                }
                // index is 0..4, so both 32-byte windows lie in x.
                let a = x.as_ptr().add(64 * index);
                let low = vdotq_s32(vdupq_n_s32(0), vld1q_s8(lo.as_ptr()), vld1q_s8(a));
                let low = vdotq_s32(low, vld1q_s8(lo.as_ptr().add(16)), vld1q_s8(a.add(16)));
                let high = vdotq_s32(vdupq_n_s32(0), vld1q_s8(hi.as_ptr()), vld1q_s8(a.add(32)));
                let high = vdotq_s32(high, vld1q_s8(hi.as_ptr().add(16)), vld1q_s8(a.add(48)));
                *pair = vpaddq_s32(low, high);
            }
            if SUPER {
                // One scale per 256 codes. Match the Q4_K/Q5_K SDOT
                // accumulation order of ggml's ARM repacked GEMV: apply
                // the Q5 bias per pair, and the Q4 bias once at the end.
                let scales = if part == 0 {
                    vmovl_u16(vget_low_u16(scales))
                } else {
                    vmovl_high_u16(scales)
                };
                let minima = if part == 0 {
                    vmovl_u16(vget_low_u16(minima))
                } else {
                    vmovl_high_u16(minima)
                };
                let sum = vcvtq_s32_f32(vld1q_f32(sums.as_ptr().add(4 * part)));
                let prods = vcvtq_f32_s32(vmulq_s32(
                    vpaddq_s32(pairs[0], pairs[1]),
                    vreinterpretq_s32_u32(scales),
                ));
                let bias = vmulq_s32(sum, vreinterpretq_s32_u32(minima));
                let mut terms = [0f32; 4];
                vst1q_f32(terms.as_mut_ptr(), prods);
                let scale = dx[0] * d;
                let min = -dx[0] * dmin;
                total = scale.mul_add(terms[0], total);
                total = scale.mul_add(terms[1], total);
                if Q5 {
                    total = min.mul_add(vaddv_s32(vget_low_s32(bias)) as f32, total);
                }
                total = scale.mul_add(terms[2], total);
                total = scale.mul_add(terms[3], total);
                if Q5 {
                    total = min.mul_add(vaddv_s32(vget_high_s32(bias)) as f32, total);
                } else {
                    mins = vaddq_s32(mins, bias);
                }
                continue;
            }
            let dots = vcvtq_f32_s32(vpaddq_s32(pairs[0], pairs[1]));
            let convert = |v: uint16x8_t| {
                vcvtq_f32_u32(if part == 0 {
                    vmovl_u16(vget_low_u16(v))
                } else {
                    vmovl_high_u16(v)
                })
            };
            let scale = vmulq_n_f32(convert(scales), d);
            let min = vmulq_n_f32(convert(minima), dmin);
            // Each part reads four of the eight activation scales and sums.
            let factors = vld1q_f32(dx.as_ptr().add(4 * part));
            let bias = vld1q_f32(sums.as_ptr().add(4 * part));
            let terms = vsubq_f32(
                vmulq_f32(scale, vmulq_f32(factors, dots)),
                vmulq_f32(min, bias),
            );
            let mut result = [0f32; 4];
            vst1q_f32(result.as_mut_ptr(), terms);
            for term in result {
                total += term;
            }
        }
        if SUPER && !Q5 {
            total = (-dx[0] * dmin).mul_add(vaddvq_s32(mins) as f32, total);
        }
    }
    total
}

// Each block has eight 32-value groups, two signed scales per group.
// Keep four groups in separate lanes until the final ordered additions.
#[cfg(any(target_os = "macos", target_feature = "dotprod"))]
#[target_feature(enable = "dotprod")]
#[allow(clippy::incompatible_msrv)]
#[inline]
pub(super) unsafe fn dot_q3_q6_k_i8<const Q3: bool, const SUPER: bool>(
    row: &[u8],
    acts: &Q8ActsSlice<'_>,
) -> f32 {
    let mut total = 0f32;
    let stride = if Q3 { 110 } else { 210 };
    for (bi, block) in row.chunks_exact(stride).enumerate() {
        let d = dequant::f16_to_f32(u16::from_le_bytes([block[stride - 2], block[stride - 1]]));
        let sc = if Q3 {
            allpaka_dtype::unpack_q3_k_scales_raw(&block[96..108]).map(|s| s - 32)
        } else {
            std::array::from_fn(|i| block[192 + i] as i8)
        };
        let dx = &acts.d[bi * 8..bi * 8 + 8];
        let x = &acts.q[bi * 256..bi * 256 + 256];
        let mut dots = vdupq_n_s32(0);
        for half in 0..2 {
            let mut quarters = [[0i8; 32]; 4];
            // Each half supplies four complete 32-value quarters. Q3_K
            // has a shared 32-byte sign plane. Q6_K stores separate
            // 64-byte low and 32-byte high planes for each half.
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
            // The four dot products visit consecutive 32-byte windows
            // of the current 128-byte half of the input.
            let mut pairs = [vdupq_n_s32(0); 4];
            for (i, q) in quarters.iter().enumerate() {
                let a = x.as_ptr().add(128 * half + 32 * i);
                let lo = vdotq_s32(vdupq_n_s32(0), vld1q_s8(q.as_ptr()), vld1q_s8(a));
                let hi = vdotq_s32(
                    vdupq_n_s32(0),
                    vld1q_s8(q.as_ptr().add(16)),
                    vld1q_s8(a.add(16)),
                );
                pairs[i] = vpaddq_s32(lo, hi);
            }
            // Each half reads eight signed group scales and four f32
            // activation scales from the 16 and 8 elements above.
            let scales = vmovl_s8(vld1_s8(sc.as_ptr().add(8 * half)));
            if SUPER {
                dots = vmlaq_s32(
                    dots,
                    vpaddq_s32(pairs[0], pairs[1]),
                    vmovl_s16(vget_low_s16(scales)),
                );
                dots = vmlaq_s32(dots, vpaddq_s32(pairs[2], pairs[3]), vmovl_high_s16(scales));
                continue;
            }
            let low = vcvtq_f32_s32(vpaddq_s32(pairs[0], pairs[1]));
            let high = vcvtq_f32_s32(vpaddq_s32(pairs[2], pairs[3]));
            let q0 = vmulq_f32(low, vcvtq_f32_s32(vmovl_s16(vget_low_s16(scales))));
            let q1 = vmulq_f32(high, vcvtq_f32_s32(vmovl_high_s16(scales)));
            let scale = vmulq_n_f32(vld1q_f32(dx.as_ptr().add(4 * half)), d);
            let terms = vmulq_f32(scale, vpaddq_f32(q0, q1));
            let mut values = [0.; 4];
            vst1q_f32(values.as_mut_ptr(), terms);
            for v in values {
                total += v;
            }
        }
        // The repacked Q6_K matvec rounds the product before adding.
        if SUPER {
            total += dx[0] * d * (vaddvq_s32(dots) as f32);
        }
    }
    total
}

#[inline(always)]
pub(super) fn k4_coefficients(block: &[u8]) -> ([u8; 8], [u8; 8]) {
    // In each byte, the low six bits describe one of groups 0..4.
    // The top two bits extend the nibbles for the other four groups.
    let sc = u32::from_le_bytes(block[4..8].try_into().unwrap());
    let mn = u32::from_le_bytes(block[8..12].try_into().unwrap());
    let hi = u32::from_le_bytes(block[12..16].try_into().unwrap());
    let expand = |lo: u32, high: u32| {
        let last = (high & 0x0f0f0f0f) | ((lo & 0xc0c0c0c0) >> 2);
        ((lo & 0x3f3f3f3f) as u64 | ((last as u64) << 32)).to_le_bytes()
    };
    (expand(sc, hi), expand(mn, hi >> 4))
}

/// Four output channels share each load of the quantized input. Each
/// f32 lane follows a single row's FMA order, including the Q5_K bias
/// after every pair of 32-element dots.
///
/// # Safety
/// Requires SDOT, four complete consecutive Q4_K or Q5_K rows matching
/// the const parameter, one Q8_K input and four writable outputs.
#[cfg(target_os = "macos")]
#[allow(
    clippy::incompatible_msrv,
    reason = "SDOT on the project nightly, as in the single-row kernel"
)]
#[target_feature(enable = "dotprod")]
pub(super) unsafe fn gemv_k4_rows<const Q5: bool>(
    w: &[u8],
    acts: &Q8ActsSlice<'_>,
    out: &mut [f32],
) {
    let nb = acts.q.len() / 256;
    let start = if Q5 { 48 } else { 16 };
    let stride = (start + 128) * nb;
    debug_assert_eq!(w.len(), 4 * stride);
    debug_assert_eq!(out.len(), 4);
    debug_assert_eq!(acts.q.len(), nb * 256);
    debug_assert_eq!(acts.d.len(), nb * 8);
    debug_assert_eq!(acts.sum.len(), nb * 8);
    let mut sum = vdupq_n_f32(0.);
    for b in 0..nb {
        let at = b * (start + 128);
        let weights: [_; 4] = std::array::from_fn(|r| {
            let i = r * stride + at;
            &w[i..i + start + 128]
        });
        // Four neighbouring GGUF rows, each with two half scales and
        // twelve scale bytes. Zip the rows in two stages so each
        // half-vector contains the same two columns for all four rows.
        let [r0, r1, r2, r3] = weights.map(|v| vld1q_u16(v.as_ptr().cast()));
        let ab = vzipq_u16(r0, r1);
        let cd = vzipq_u16(r2, r3);
        let lower = vzipq_u32(vreinterpretq_u32_u16(ab.0), vreinterpretq_u32_u16(cd.0));
        let upper = vzipq_u32(vreinterpretq_u32_u16(ab.1), vreinterpretq_u32_u16(cd.1));
        let ds = vreinterpretq_u16_u32(lower.0);
        let scale = vmulq_n_f32(
            crate::ops::f16::widen4(vget_low_u16(ds)),
            *acts.d.get_unchecked(8 * b),
        );
        let min = vmulq_n_f32(
            crate::ops::f16::widen4(vget_high_u16(ds)),
            *acts.d.get_unchecked(8 * b),
        );
        // Bytes 8..11 store the low four bits of scales and minima
        // 4..7. The other two bits are in bytes 0..7 of the header.
        let last = vreinterpretq_u8_u32(upper.1);
        let expand = |coeff: uint8x16_t, hi: uint8x16_t| {
            let low = vandq_u8(coeff, vdupq_n_u8(63));
            let high = vorrq_u8(
                vshrq_n_u8::<2>(vandq_u8(coeff, vdupq_n_u8(192))),
                vandq_u8(hi, vdupq_n_u8(15)),
            );
            [vreinterpretq_u16_u8(low), vreinterpretq_u16_u8(high)]
        };
        let sc = expand(vreinterpretq_u8_u32(lower.1), last);
        let mn = expand(vreinterpretq_u8_u32(upper.0), vshrq_n_u8::<4>(last));
        let get = |i: usize, co: &[uint16x8_t; 2]| {
            let v = co[i / 2];
            let pair = if i & 1 == 0 {
                vget_low_u16(v)
            } else {
                vget_high_u16(v)
            };
            [
                vreinterpret_s16_u16(vand_u16(pair, vdup_n_u16(255))),
                vreinterpret_s16_u16(vshr_n_u16::<8>(pair)),
            ]
        };
        let mut mins = vdupq_n_s32(0);

        for i in 0..4 {
            let a = acts.q.as_ptr().add(256 * b + i * 64);
            let ax: [_; 4] = std::array::from_fn(|j| vld1q_s8(a.add(16 * j)));
            let pairs = weights.map(|block| {
                let off = start + 32 * i;
                let q = &block[off..off + 32];
                let mut lo = [0i8; 32];
                let mut hi = [0i8; 32];
                if Q5 {
                    unpack_q5_k_i8(
                        q,
                        &block[16..48],
                        (i * 2) as u8,
                        (i * 2 + 1) as u8,
                        &mut lo,
                        &mut hi,
                    );
                } else {
                    unpack_q4_k_i8(q, &mut lo, &mut hi);
                }
                let l = vdotq_s32(vdupq_n_s32(0), vld1q_s8(lo.as_ptr()), ax[0]);
                let l = vdotq_s32(l, vld1q_s8(lo.as_ptr().add(16)), ax[1]);
                let h = vdotq_s32(vdupq_n_s32(0), vld1q_s8(hi.as_ptr()), ax[2]);
                let h = vdotq_s32(h, vld1q_s8(hi.as_ptr().add(16)), ax[3]);
                vpaddq_s32(l, h)
            });
            // Reduce each low/high pair horizontally and transpose it
            // so the four independent dot products line up with scales.
            let left = vpaddq_s32(pairs[0], pairs[1]);
            let right = vpaddq_s32(pairs[2], pairs[3]);
            let res = vuzpq_s32(left, right);
            let [s0, s1] = get(i, &sc);
            let lo = vcvtq_f32_s32(vmulq_s32(res.0, vmovl_s16(s0)));
            let hi = vcvtq_f32_s32(vmulq_s32(res.1, vmovl_s16(s1)));
            sum = vfmaq_f32(sum, scale, lo);
            sum = vfmaq_f32(sum, scale, hi);
            let [m0, m1] = get(i, &mn);
            let ptr = acts.sum.as_ptr().add(8 * b + 2 * i);
            let pair = vmovn_s32(vcombine_s32(vcvt_s32_f32(vld1_f32(ptr)), vdup_n_s32(0)));
            mins = vmlal_lane_s16::<0>(mins, m0, pair);
            mins = vmlal_lane_s16::<1>(mins, m1, pair);
            if Q5 {
                sum = vfmsq_f32(sum, min, vcvtq_f32_s32(mins));
                mins = vdupq_n_s32(0);
            }
        }
        if !Q5 {
            sum = vfmsq_f32(sum, min, vcvtq_f32_s32(mins));
        }
    }
    vst1q_f32(out.as_mut_ptr(), sum);
}

/// Load one 32-value block after its two-byte scale. IQ4_NL packs
/// the first 16 indices in the low nibbles and the next 16 in the high ones.
///
/// # Safety
/// The input must contain 16 packed IQ4_NL bytes or 32 Q8_0 bytes.
#[cfg(any(target_os = "macos", target_feature = "dotprod"))]
#[inline]
pub(super) unsafe fn load_q8_pair<const IQ4: bool>(q: *const u8) -> (int8x16_t, int8x16_t) {
    if IQ4 {
        let indices = vld1q_u8(q);
        let lut = vld1q_s8(dequant::IQ4_NL_VALUES.as_ptr());
        (
            vqtbl1q_s8(lut, vandq_u8(indices, vdupq_n_u8(15))),
            vqtbl1q_s8(lut, vshrq_n_u8::<4>(indices)),
        )
    } else {
        (vld1q_s8(q.cast()), vld1q_s8(q.add(16).cast()))
    }
}

/// Tail rows follow the same 32-code dot and scale order as the four-row kernel.
/// Requires SDOT and one IQ4_NL row with a matching Q8 input.
#[cfg(target_os = "macos")]
#[allow(clippy::incompatible_msrv, reason = "SDOT on the project nightly")]
#[target_feature(enable = "dotprod")]
pub(super) unsafe fn dot_iq4_nl_i8(w: &[u8], acts: &Q8ActsSlice<'_>) -> f32 {
    debug_assert_eq!(w.len(), acts.d.len() * 18);
    debug_assert_eq!(acts.q.len(), acts.d.len() * 32);
    let mut total = 0.0;
    for (i, b) in w.chunks_exact(18).enumerate() {
        let (lo, hi) = load_q8_pair::<true>(b.as_ptr().add(2));
        let x = acts.q.as_ptr().add(32 * i);
        let a = vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(x));
        let sum = vaddvq_s32(vdotq_s32(a, hi, vld1q_s8(x.add(16))));
        let scale = dequant::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        total = (scale * acts.d[i]).mul_add(sum as f32, total);
    }
    total
}

/// One input block feeds four output rows. Reduce each 32-value dot
/// before applying either scale, in the same order as dot_q8_0_scalar.
///
/// # Safety
/// Requires SDOT and four full Q8_0 or IQ4_NL rows with one matching Q8 input.
#[cfg(target_os = "macos")]
#[allow(clippy::incompatible_msrv, reason = "SDOT on the project nightly")]
#[target_feature(enable = "dotprod")]
pub(super) unsafe fn gemv_q8_rows<const IQ4: bool>(
    w: &[u8],
    acts: &Q8ActsSlice<'_>,
    out: &mut [f32],
) {
    let bytes = if IQ4 { 18 } else { 34 };
    let stride = acts.d.len() * bytes;
    debug_assert_eq!(out.len(), 4);
    debug_assert_eq!(w.len(), 4 * stride);
    debug_assert_eq!(acts.q.len(), acts.d.len() * 32);
    let mut sum = vdupq_n_f32(0.);
    for (block, &dx) in acts.d.iter().enumerate() {
        let x = acts.q.as_ptr().add(block * 32);
        let lo = vld1q_s8(x);
        let hi = vld1q_s8(x.add(16));
        let mut scales = [0u16; 4];
        let dots: [_; 4] = std::array::from_fn(|row| {
            let weight = w.as_ptr().add(row * stride + bytes * block);
            scales[row] = weight.cast::<u16>().read_unaligned();
            let (a, b) = load_q8_pair::<IQ4>(weight.add(2));
            let part = vdotq_s32(vdupq_n_s32(0), a, lo);
            vdotq_s32(part, b, hi)
        });
        let sums = vpaddq_s32(vpaddq_s32(dots[0], dots[1]), vpaddq_s32(dots[2], dots[3]));
        let scale = crate::ops::f16::widen4(vld1_u16(scales.as_ptr()));
        sum = vfmaq_f32(sum, vmulq_n_f32(scale, dx), vcvtq_f32_s32(sums));
    }
    vst1q_f32(out.as_mut_ptr(), sum);
}
