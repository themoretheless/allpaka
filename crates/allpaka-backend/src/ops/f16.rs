//! Half-precision helpers for the KV cache.
//!
//! The cache is the one tensor the engine writes every step and reads in full
//! every step, so it is stored as f16: half the bytes for a format whose
//! precision is far beyond what attention scores need. The GPU reads `half`
//! natively; these are for the CPU path, which is the fallback for decode and
//! still carries the whole of prefill.
//!
//! Conversion is one instruction per four values on aarch64. A scalar loop
//! would give back more than the halved traffic wins - the same trap the
//! scalar `dot` was.

#![allow(clippy::incompatible_msrv)]

/// Convert `src` to half, in place into `dst`. Lengths must match.
#[inline]
pub fn from_f32(src: &[f32], dst: &mut [u16]) {
    allpaka_dtype::f32_to_f16_slice(src, dst);
}

/// Widen four raw binary16 values in one NEON instruction.
#[cfg(target_arch = "aarch64")]
#[inline]
pub fn widen4(bits: std::arch::aarch64::uint16x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // SAFETY: NEON is enabled on this target. Reinterpreting raw
    // binary16 input as a half vector preserves all bit patterns.
    unsafe { vcvt_f32_f16(vreinterpret_f16_u16(bits)) }
}

/// `sum(a[i] * b[i])` with `b` in half.
pub fn dot(a: &[f32], b: &[u16]) -> f32 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `n = min(a.len(), b.len())`; loads read 16 or 4 elements at `i` only
    // while `i + 16 <= n` / `i + 4 <= n`, from typed slices (aligned). The
    // reinterpretation preserves all binary16 bit patterns.
    unsafe {
        use std::arch::aarch64::*;
        // Four independent accumulators hide FMA latency. Fold
        // consecutive 64-channel blocks in order before the scalar tail.
        let mut total = 0f64;
        let mut i = 0;
        while i + 4 <= n {
            let end = (n - i).min(64) + i;
            let mut acc = [vdupq_n_f32(0.); 4];
            while i + 16 <= end {
                for (lane, dot) in acc.iter_mut().enumerate() {
                    let idx = i + 4 * lane;
                    let h = vld1_u16(b.as_ptr().add(idx));
                    *dot = vfmaq_f32(*dot, vld1q_f32(a.as_ptr().add(idx)), widen4(h));
                }
                i += 16;
            }
            while i + 4 <= end {
                let h = vld1_u16(b.as_ptr().add(i));
                acc[0] = vfmaq_f32(acc[0], vld1q_f32(a.as_ptr().add(i)), widen4(h));
                i += 4;
            }
            total += vaddvq_f32(vaddq_f32(
                vaddq_f32(acc[0], acc[2]),
                vaddq_f32(acc[1], acc[3]),
            )) as f64;
        }
        for k in i..n {
            total += (a[k] * to_f32(b[k])) as f64;
        }
        total as f32
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut total = 0.0;
        for k in 0..n {
            total += a[k] * to_f32(b[k]);
        }
        total
    }
}

/// `acc += p * v`, with `v` in half.
pub fn axpy(acc: &mut [f32], p: f32, v: &[u16]) {
    let n = acc.len().min(v.len());
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `n = min(acc.len(), v.len())` bounds every load/store (16 or 4 wide,
    // guarded by `i + 16 <= n` / `i + 4 <= n`); `acc` is a unique borrow, so the
    // stores cannot alias `v`. The transmutes are same-size vector reinterpretations.
    unsafe {
        use std::arch::aarch64::*;
        let pv = vdupq_n_f32(p);
        let mut i = 0;
        while i + 16 <= n {
            let u01 = vld1q_u16(v.as_ptr().add(i));
            let u23 = vld1q_u16(v.as_ptr().add(i + 8));
            let h0: float16x4_t = std::mem::transmute(vget_low_u16(u01));
            let h1: float16x4_t = std::mem::transmute(vget_high_u16(u01));
            let h2: float16x4_t = std::mem::transmute(vget_low_u16(u23));
            let h3: float16x4_t = std::mem::transmute(vget_high_u16(u23));
            let a0 = vld1q_f32(acc.as_ptr().add(i));
            let a1 = vld1q_f32(acc.as_ptr().add(i + 4));
            let a2 = vld1q_f32(acc.as_ptr().add(i + 8));
            let a3 = vld1q_f32(acc.as_ptr().add(i + 12));
            vst1q_f32(acc.as_mut_ptr().add(i), vfmaq_f32(a0, pv, vcvt_f32_f16(h0)));
            vst1q_f32(
                acc.as_mut_ptr().add(i + 4),
                vfmaq_f32(a1, pv, vcvt_f32_f16(h1)),
            );
            vst1q_f32(
                acc.as_mut_ptr().add(i + 8),
                vfmaq_f32(a2, pv, vcvt_f32_f16(h2)),
            );
            vst1q_f32(
                acc.as_mut_ptr().add(i + 12),
                vfmaq_f32(a3, pv, vcvt_f32_f16(h3)),
            );
            i += 16;
        }
        while i + 4 <= n {
            let h: float16x4_t = std::mem::transmute(vld1_u16(v.as_ptr().add(i)));
            let a = vld1q_f32(acc.as_ptr().add(i));
            vst1q_f32(acc.as_mut_ptr().add(i), vfmaq_f32(a, pv, vcvt_f32_f16(h)));
            i += 4;
        }
        for k in i..n {
            acc[k] += p * to_f32(v[k]);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for k in 0..n {
        acc[k] += p * to_f32(v[k]);
    }
}

/// Match the query precision of the Metal attention path. Keep the
/// original buffer so a mixed CPU/GPU call needs no staging allocation.
#[cfg(target_os = "macos")]
#[inline]
pub fn round_in_place(values: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    let values = {
        use std::arch::aarch64::*;
        let mut vectors = values.chunks_exact_mut(4);
        for v in &mut vectors {
            // SAFETY: NEON is available on this target. Every slice
            // contains four initialized floats and is uniquely borrowed.
            unsafe {
                let lanes = vld1q_f32(v.as_ptr());
                vst1q_f32(v.as_mut_ptr(), vcvt_f32_f16(vcvt_f16_f32(lanes)));
            }
        }
        vectors.into_remainder()
    };
    for v in values {
        *v = to_f32(scalar_from_f32(*v));
    }
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn query_rounding_matches_scalar_for_vectors_and_tails() {
    let inputs = [
        0.,
        -0.,
        1.0004883,
        0.0000001,
        -1.0014648,
        -0.013,
        3.14e-5,
        65504.,
        -65536.,
        1.0625,
        f32::INFINITY,
    ];
    for n in 0..=inputs.len() {
        let mut actual = inputs;
        round_in_place(&mut actual[..n]);
        for (i, &x) in inputs.iter().enumerate() {
            let expected = if i < n { to_f32(scalar_from_f32(x)) } else { x };
            assert_eq!(
                actual[i].to_bits(),
                expected.to_bits(),
                "length {n}, index {i}"
            );
        }
    }
}

/// One value back to f32; the arbiter for the vector paths above.
#[inline]
pub fn to_f32(h: u16) -> f32 {
    allpaka_dtype::f16_to_f32(h)
}

/// One value to half, round-to-nearest-even, with overflow to infinity
/// and subnormals preserved.
#[inline]
pub fn scalar_from_f32(x: f32) -> u16 {
    allpaka_dtype::f32_to_f16(x)
}
