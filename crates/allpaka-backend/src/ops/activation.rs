//! Nonlinearities (`softmax`, `silu`, `sigmoid`, `swiglu`, `softplus`) with aarch64 NEON vectorization.

/// Softmax in place over one row, with the usual max subtraction so large
/// logits do not overflow to infinity.
pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv_sum = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv_sum;
    }
}

/// SiLU: `x * sigmoid(x)`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `ln(1 + e^x)`, the delta-net's dt activation.
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Sigmoid in place over one row: the GLM-family MoE router scores each
/// expert independently instead of softmaxing across them.
pub fn sigmoid(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = 1.0 / (1.0 + (-*v).exp());
    }
}

/// GeGLU with the tanh GELU (Gemma's FFN): `gelu_tanh(gate) * up`,
/// elementwise into `gate`; the same formula as ggml's `ggml_gelu`.
pub fn geglu_tanh(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len());
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    for (g, &u) in gate.iter_mut().zip(up) {
        let x = *g;
        *g = 0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + 0.044_715 * x * x)).tanh()) * u;
    }
}

/// GGML CPU GeGLU rounds each tanh-GELU input and result through
/// binary16. Build the lookup once and keep the up product in FP32.
pub fn geglu_tanh_f16(gate: &mut [f32], up: &[f32]) {
    use super::f16::{scalar_from_f32, to_f32};
    use std::sync::OnceLock;
    static GELU: OnceLock<Box<[f32]>> = OnceLock::new();
    assert_eq!(gate.len(), up.len());
    let lut = GELU.get_or_init(|| {
        (0..=u16::MAX)
            .map(|bits| {
                let x = to_f32(bits);
                let t = 0.797_884_6 * x * (0.044_715 * x).mul_add(x, 1.);
                to_f32(scalar_from_f32(0.5 * x * (1. + t.tanh())))
            })
            .collect()
    });
    for (g, u) in gate.iter_mut().zip(up) {
        *g = if *g <= -10. {
            0.
        } else if *g >= 10. {
            *g * *u
        } else {
            lut[scalar_from_f32(*g) as usize] * *u
        };
    }
}

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::float32x4_t;

/// Vector exponential for a bounded sigmoid argument or nonpositive
/// softmax logits. Values below the normal range contribute zero.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn exp4(neg_g: float32x4_t) -> float32x4_t {
    use std::arch::aarch64::*;
    let one = vdupq_n_f32(1.);
    let exp_hi = vdupq_n_f32(88.376_26);
    let exp_lo = vdupq_n_f32(-88.376_26_f32);
    let log2e = vdupq_n_f32(std::f32::consts::LOG2_E);
    // Cody-Waite split of ln(2) = c1 + c2
    let ln2_hi = vdupq_n_f32(0.693_145_75_f32);
    let ln2_lo = vdupq_n_f32(1.428_606_8e-6_f32);
    // Arm's degree-five approximation to exp(r)-1 on ±ln(2)/2.
    // Use the same single-precision grouping as ggml on AArch64.
    let shift = vdupq_n_f32(12_582_912.);
    let c1 = vdupq_n_f32(0.999_999_4_f32);
    let c2 = vdupq_n_f32(0.499_991_27_f32);
    let c3 = vdupq_n_f32(0.166_683_96_f32);
    let c4 = vdupq_n_f32(0.041_899_767_f32);
    let c5 = vdupq_n_f32(0.008_247_39_f32);

    let x = vmaxq_f32(vminq_f32(neg_g, exp_hi), exp_lo);
    let rounded = vfmaq_f32(shift, x, log2e);
    let fx = vsubq_f32(rounded, shift);
    let r = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
    let r2 = vmulq_f32(r, r);
    let low = vfmaq_f32(c2, c3, r);
    let high = vfmaq_f32(c4, c5, r);
    let poly = vfmaq_f32(vmulq_f32(r, c1), vfmaq_f32(low, high, r2), r2);
    let exp_bits = vshlq_n_u32(vreinterpretq_u32_f32(rounded), 23);
    let power = vreinterpretq_f32_u32(vaddq_u32(vreinterpretq_u32_f32(one), exp_bits));
    vfmaq_f32(power, power, poly)
}

/// Apply exp(x - peak) to a row, summing four lanes at a time in f64.
#[cfg(target_arch = "aarch64")]
pub fn exp_shifted_sum(row: &mut [f32], peak: f32) -> f64 {
    let mut sum = 0f64;
    let mut tiles = row.chunks_exact_mut(4);
    for tile in tiles.by_ref() {
        // SAFETY: tile is an exclusive four-element slice.
        unsafe {
            use std::arch::aarch64::*;
            let p = exp4(vsubq_f32(vld1q_f32(tile.as_ptr()), vdupq_n_f32(peak)));
            vst1q_f32(tile.as_mut_ptr(), p);
            sum += vaddvq_f32(p) as f64;
        }
    }
    let tail = tiles.into_remainder();
    if !tail.is_empty() {
        let mut padded = [f32::NEG_INFINITY; 4];
        padded[..tail.len()].copy_from_slice(tail);
        // SAFETY: padded is an exclusive four-element array.
        unsafe {
            use std::arch::aarch64::*;
            let p = exp4(vsubq_f32(vld1q_f32(padded.as_ptr()), vdupq_n_f32(peak)));
            vst1q_f32(padded.as_mut_ptr(), p);
            sum += vaddvq_f32(p) as f64;
        }
        tail.copy_from_slice(&padded[..tail.len()]);
    }
    sum
}

/// SwiGLU: `silu(gate) * up`, elementwise into `gate`.
///
/// This is the FFN nonlinearity of every model this engine targets; the two
/// inputs are the gate and up projections of the same activation row.
pub fn swiglu(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len());
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `gate.len() == up.len()` (asserted above); the vector loop reads and
    // writes 4 f32 at `i` only while `i + 4 <= n`, and the scalar tail stops at
    // `n`, so every access through `gp`/`up_p` is inside its slice. `gate` is a
    // unique borrow, so writing through `gp` cannot alias `up`.
    unsafe {
        use std::arch::aarch64::*;
        let n = gate.len();
        let gp = gate.as_mut_ptr();
        let up_p = up.as_ptr();
        let one = vdupq_n_f32(1.0);
        let zero = vdupq_n_f32(0.0);
        let exp_hi = vdupq_n_f32(88.376_26_f32);
        let mut i = 0usize;
        while i + 4 <= n {
            let g = vld1q_f32(gp.add(i));
            let u = vld1q_f32(up_p.add(i));
            let neg_g = vnegq_f32(g);
            let exp_neg_g = exp4(neg_g);
            let silu_g = vbslq_f32(
                vcgtq_f32(neg_g, exp_hi),
                zero,
                vdivq_f32(g, vaddq_f32(one, exp_neg_g)),
            );
            vst1q_f32(gp.add(i), vmulq_f32(silu_g, u));
            i += 4;
        }
        while i < n {
            *gp.add(i) = silu(*gp.add(i)) * *up_p.add(i);
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (g, u) in gate.iter_mut().zip(up) {
        *g = silu(*g) * u;
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn shifted_exponential_handles_masked_lanes_and_short_tiles() {
    for len in 1..=131 {
        let mut row: Vec<_> = (0..len)
            .map(|i| {
                if i % 9 == 0 {
                    f32::NEG_INFINITY
                } else {
                    8. - (i as f32 * 0.777)
                }
            })
            .collect();
        let expected: Vec<_> = row.iter().map(|v| (*v - 8.).exp()).collect();
        let sum = exp_shifted_sum(&mut row, 8.);
        for (v, w) in row.iter().zip(expected) {
            assert!((v - w).abs() <= 4e-7 * w + f32::MIN_POSITIVE, "{v}, {w}");
        }
        assert!((sum - row.iter().map(|&v| v as f64).sum::<f64>()).abs() <= 2e-7 * sum);
    }
    let mut values = [
        -1e5, -88.376_26, -88.376_25, -88., 0., 88., 88.376_26, 1e5, 0.125,
    ];
    let expected = values.map(silu);
    swiglu(&mut values, &[1.; 9]);
    for (v, w) in values.iter().zip(expected) {
        assert!((v - w).abs() <= 5e-7 * w.abs() + 1e-30, "{v}, {w}");
    }
}
