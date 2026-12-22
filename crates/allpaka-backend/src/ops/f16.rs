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
        #[cfg(target_arch = "x86_64")]
        if x86::detected() {
            // SAFETY: `detected` verified every feature the function enables.
            return unsafe { x86::dot(&a[..n], &b[..n]) };
        }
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
    {
        #[cfg(target_arch = "x86_64")]
        if x86::detected() {
            // SAFETY: `detected` verified every feature the function enables.
            return unsafe { x86::axpy(&mut acc[..n], p, &v[..n]) };
        }
        for k in 0..n {
            acc[k] += p * to_f32(v[k]);
        }
    }
}

/// The same kernels on F16C and FMA. One 256-bit register holds two of the
/// NEON lanes and they are folded in the same order, so a cache gives the same
/// bits on both architectures.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::to_f32;
    use std::arch::x86_64::*;

    #[inline]
    pub fn detected() -> bool {
        std::arch::is_x86_feature_detected!("avx")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
    }

    /// Both slices must have the same length.
    #[target_feature(enable = "avx,fma,f16c")]
    pub fn dot(a: &[f32], b: &[u16]) -> f32 {
        assert_eq!(a.len(), b.len());
        let n = a.len();
        let mut total = 0f64;
        let mut i = 0;
        // SAFETY: both slices hold `n` elements; loads read 16 or 4 of them at `i`
        // only while `i + 16 <= end` / `i + 4 <= end`, with `end <= n`. Every load
        // is an unaligned one.
        unsafe {
            while i + 4 <= n {
                let end = (n - i).min(64) + i;
                let mut acc = [_mm256_setzero_ps(); 2];
                while i + 16 <= end {
                    for (lane, dot) in acc.iter_mut().enumerate() {
                        let idx = i + 8 * lane;
                        let h = _mm256_cvtph_ps(_mm_loadu_si128(b.as_ptr().add(idx).cast()));
                        *dot = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(idx)), h, *dot);
                    }
                    i += 16;
                }
                let mut low = _mm256_castps256_ps128(acc[0]);
                while i + 4 <= end {
                    let h = _mm_cvtph_ps(_mm_loadl_epi64(b.as_ptr().add(i).cast()));
                    low = _mm_fmadd_ps(_mm_loadu_ps(a.as_ptr().add(i)), h, low);
                    i += 4;
                }
                let sum = _mm256_add_ps(_mm256_insertf128_ps::<0>(acc[0], low), acc[1]);
                let sum = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps::<1>(sum));
                let sum = _mm_hadd_ps(sum, sum);
                total += _mm_cvtss_f32(_mm_hadd_ps(sum, sum)) as f64;
            }
        }
        for k in i..n {
            total += (a[k] * to_f32(b[k])) as f64;
        }
        total as f32
    }

    /// Both slices must have the same length.
    #[target_feature(enable = "avx,fma,f16c")]
    pub fn axpy(acc: &mut [f32], p: f32, v: &[u16]) {
        assert_eq!(acc.len(), v.len());
        let n = acc.len();
        let mut i = 0;
        // SAFETY: both slices hold `n` elements; loads and stores touch 8 or 4 of
        // them at `i` only while `i + 8 <= n` / `i + 4 <= n`, all unaligned. `acc`
        // is a unique borrow, so the stores cannot alias `v`.
        unsafe {
            let pv = _mm256_set1_ps(p);
            while i + 8 <= n {
                let h = _mm256_cvtph_ps(_mm_loadu_si128(v.as_ptr().add(i).cast()));
                let out = acc.as_mut_ptr().add(i);
                _mm256_storeu_ps(out, _mm256_fmadd_ps(pv, h, _mm256_loadu_ps(out)));
                i += 8;
            }
            if i + 4 <= n {
                let h = _mm_cvtph_ps(_mm_loadl_epi64(v.as_ptr().add(i).cast()));
                let out = acc.as_mut_ptr().add(i);
                _mm_storeu_ps(out, _mm_fmadd_ps(_mm_set1_ps(p), h, _mm_loadu_ps(out)));
                i += 4;
            }
        }
        for k in i..n {
            acc[k] += p * to_f32(v[k]);
        }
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

/// The vector kernels against their definition written out lane by lane, for
/// every tail length: four lanes of four, folded once per 64 elements.
#[cfg(test)]
#[test]
fn vector_kernels_match_their_lane_order_bit_for_bit() {
    #[cfg(target_arch = "x86_64")]
    if !x86::detected() {
        eprintln!("SKIP: no F16C and FMA on this CPU");
        return;
    }
    let value = |i: usize, salt: u32| {
        let bits = (i as u32 + 1).wrapping_mul(2654435761).wrapping_add(salt);
        (bits >> 8) as f32 / (1 << 23) as f32 - 1.0
    };
    for n in (0..=150).chain([1024, 1031]) {
        let a: Vec<f32> = (0..n).map(|i| value(i, 7)).collect();
        let b: Vec<u16> = (0..n).map(|i| scalar_from_f32(value(i, 99))).collect();

        let whole = n / 4 * 4;
        let mut total = 0f64;
        for start in (0..whole).step_by(64) {
            let end = (start + 64).min(whole);
            let wide = start + (end - start) / 16 * 16;
            let mut lanes = [[0f32; 4]; 4];
            for i in start..end {
                let register = if i < wide { (i - start) / 4 % 4 } else { 0 };
                let sum = &mut lanes[register][i % 4];
                *sum = a[i].mul_add(to_f32(b[i]), *sum);
            }
            let fold: Vec<f32> = (0..4)
                .map(|k| (lanes[0][k] + lanes[2][k]) + (lanes[1][k] + lanes[3][k]))
                .collect();
            total += ((fold[0] + fold[1]) + (fold[2] + fold[3])) as f64;
        }
        for i in whole..n {
            total += (a[i] * to_f32(b[i])) as f64;
        }
        assert_eq!(dot(&a, &b).to_bits(), (total as f32).to_bits(), "dot, {n}");

        let mut acc = a.clone();
        axpy(&mut acc, 0.37, &b);
        for i in 0..n {
            let want = if i < whole {
                0.37f32.mul_add(to_f32(b[i]), a[i])
            } else {
                a[i] + 0.37 * to_f32(b[i])
            };
            assert_eq!(acc[i].to_bits(), want.to_bits(), "axpy, {i} of {n}");
        }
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
