//! Q8 activation quantisation and integer `i8×i8` dot product kernels.

use allpaka_dtype::dequant;

/// Activations quantised to signed 8-bit in blocks of 32:
/// `x[b*32+l] ≈ d[b] * q[b*32+l]`.
///
/// This is llama.cpp's Q8 trick: the weight side is already integers, so
/// quantising the activation side once per matvec turns every inner product
/// into i8×i8 integer math. Ordinary blocks keep the original FP32
/// sums for affine weights. Q8_K repeats its scale over eight adjacent
/// groups and stores sums of the integer codes for the minimum terms.
pub(super) struct Q8Acts {
    pub(super) d: Vec<f32>,
    pub(super) sum: Vec<f32>,
    pub(super) q: Vec<i8>,
}

#[derive(Clone, Copy)]
pub(super) struct Q8ActsSlice<'a> {
    pub(super) d: &'a [f32],
    pub(super) sum: &'a [f32],
    pub(super) q: &'a [i8],
}

impl Q8Acts {
    /// Q8_K uses the sign of the first absolute maximum in each 256
    /// elements. Round with the original inverse scale, then save its
    /// reciprocal. See ggml's quantize_row_q8_K_ref (third_party).
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn for_k(x: &[f32]) -> Self {
        use std::arch::aarch64::*;
        debug_assert_eq!(x.len() % 256, 0);
        let mut d = vec![0.; x.len() / 32];
        let mut sum = vec![0.; d.len()];
        let mut q = vec![0i8; x.len()];
        for (b, values) in x.chunks_exact(256).enumerate() {
            let max = signed_peak_k(values);
            if max == 0. || !max.is_finite() {
                continue;
            }
            let inv = -127. / max;
            if !inv.is_finite() {
                continue;
            }
            d[b * 8..b * 8 + 8].fill(1. / inv);
            for (j, sub) in values.chunks_exact(32).enumerate() {
                let i = b * 8 + j;
                // SAFETY: sub and the corresponding q span each
                // contain exactly 32 elements, read as two halves.
                unsafe {
                    let dst = q.as_mut_ptr().add(i * 32);
                    super::dot_neon::quantize_q8_block::<true>(sub, inv, dst);
                    sum[i] =
                        f32::from(vaddlvq_s8(vld1q_s8(dst)) + vaddlvq_s8(vld1q_s8(dst.add(16))));
                }
            }
        }
        Self { d, sum, q }
    }

    pub(super) fn from_f32(x: &[f32]) -> Self {
        Self::quantize::<false>(x)
    }

    /// Q8_0 stores a binary16 scale. Compute the inverse before narrowing
    /// and round the integer codes to nearest, ties to even.
    pub(super) fn for_q8_0(x: &[f32]) -> Self {
        Self::quantize::<true>(x)
    }

    fn quantize<const Q8_0: bool>(x: &[f32]) -> Self {
        debug_assert_eq!(x.len() % 32, 0);
        let blocks = x.len() / 32;
        let mut d = vec![0f32; blocks];
        let mut sum = vec![0f32; blocks];
        let mut q = vec![0i8; x.len()];
        for b in 0..blocks {
            let xs = &x[b * 32..b * 32 + 32];
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `xs` is exactly 32 floats, which is all the kernel reads.
            let (amax, block_sum) = unsafe { super::dot_neon::q8_block_amax_sum(xs) };
            #[cfg(not(target_arch = "aarch64"))]
            let (amax, block_sum) = (
                xs.iter().fold(0f32, |m, v| m.max(v.abs())),
                xs.iter().sum::<f32>(),
            );
            let db = if amax.is_finite() { amax / 127.0 } else { 0.0 };
            let id = if db > 0.0 && db.is_finite() {
                1.0 / db
            } else {
                0.0
            };
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `q` has `x.len() >= blocks * 32` elements, so `b * 32 + 32 <= q.len()`
            // and the kernel's 32 i8 stores at `q[b * 32..]` are in bounds; `xs` is 32
            // floats.
            unsafe {
                super::dot_neon::quantize_q8_block::<Q8_0>(xs, id, q.as_mut_ptr().add(b * 32));
            }
            #[cfg(not(target_arch = "aarch64"))]
            for (slot, v) in q[b * 32..b * 32 + 32].iter_mut().zip(xs) {
                let y = v * id;
                *slot = if Q8_0 { y.round_ties_even() } else { y.round() } as i8;
            }
            d[b] = if Q8_0 {
                let scale = crate::ops::f16::to_f32(crate::ops::f16::scalar_from_f32(db));
                if scale.is_finite() {
                    scale
                } else {
                    db
                }
            } else {
                db
            };
            sum[b] = block_sum;
        }
        Self { d, sum, q }
    }

    #[inline]
    pub(super) fn row(&self, row: usize, n_in: usize) -> Q8ActsSlice<'_> {
        let blocks = n_in / 32;
        let first = row * blocks;
        Q8ActsSlice {
            d: &self.d[first..first + blocks],
            sum: &self.sum[first..first + blocks],
            q: &self.q[first * 32..(first + blocks) * 32],
        }
    }
}

impl Q8ActsSlice<'_> {
    #[inline]
    pub(super) fn block(&self, b: usize) -> &[i8] {
        &self.q[b * 32..b * 32 + 32]
    }
}

/// Q8_0 × Q8 activations: `Σ_blocks d_w * d_x * Σ q_w · q_x`.
#[inline(always)]
pub(super) fn dot_q8_0_i8(row: &[u8], acts: &Q8ActsSlice<'_>) -> f32 {
    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_feature = "dotprod")
    ))]
    if row.len() % (4 * 34) == 0 {
        // SAFETY: SDOT is available. All four blocks and their activation
        // slices are checked before the 16-byte loads.
        return unsafe { super::dot_neon::dot_q5_q8_quads::<false, false>(row, acts) };
    }
    dot_q8_0_scalar(row, acts)
}

#[inline(always)]
pub(super) fn dot_q8_0_scalar(row: &[u8], acts: &Q8ActsSlice<'_>) -> f32 {
    let mut total = 0f32;
    for (bi, block) in row.chunks_exact(34).enumerate() {
        let d = dequant::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        // SAFETY: i8 and u8 share size and alignment; construct a 32-element i8 slice from pointer.
        let qw: &[i8] =
            unsafe { std::slice::from_raw_parts(block[2..34].as_ptr() as *const i8, 32) };
        let factor = d * acts.d[bi];
        let dot = dot_i8(qw, acts.block(bi)) as f32;
        #[cfg(target_arch = "aarch64")]
        {
            total = factor.mul_add(dot, total);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            total += factor * dot;
        }
    }
    total
}

/// Q5_0 × Q8 activations: 32 5-bit signed values (`q - 16`) per 22-byte block.
#[inline(always)]
pub(super) fn dot_q5_0_i8(row: &[u8], acts: &Q8ActsSlice<'_>) -> f32 {
    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_feature = "dotprod")
    ))]
    if row.len() % (4 * 22) == 0 {
        // SAFETY: SDOT is available. All four blocks and their activation
        // slices are checked before the 16-byte loads.
        return unsafe { super::dot_neon::dot_q5_q8_quads::<true, false>(row, acts) };
    }
    dot_q5_0_scalar(row, acts)
}

#[inline(always)]
pub(super) fn dot_q5_0_scalar(row: &[u8], acts: &Q8ActsSlice<'_>) -> f32 {
    let mut total = 0f32;
    for (bi, block) in row.chunks_exact(22).enumerate() {
        let d = dequant::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qh = u32::from_le_bytes(block[2..6].try_into().unwrap());
        let qs = &block[6..22];
        let mut qw = [0i8; 32];
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `qs` is 16 bytes (`block[6..22]` of a 22-byte chunk), the 16-byte
        // load the kernel does; `qw` is a 32-element array.
        unsafe {
            super::dot_neon::unpack_q5_0_i8(qs, qh, &mut qw);
        }
        #[cfg(not(target_arch = "aarch64"))]
        for j in 0..16 {
            let x0 = ((qs[j] & 0x0f) | ((((qh >> j) & 1) as u8) << 4)) as i8 - 16;
            let x1 = ((qs[j] >> 4) | ((((qh >> (j + 16)) & 1) as u8) << 4)) as i8 - 16;
            qw[j] = x0;
            qw[j + 16] = x1;
        }
        total += d * acts.d[bi] * dot_i8(&qw, acts.block(bi)) as f32;
    }
    total
}

/// Q2_K × Q8 activations: 256 2-bit weights per 84-byte super-block.
#[inline(always)]
pub(super) fn dot_q2_k_i8(row: &[u8], acts: &Q8ActsSlice<'_>) -> f32 {
    let mut total = 0f32;
    for (bi, block) in row.chunks_exact(84).enumerate() {
        let scales = &block[0..16];
        let qs = &block[16..80];
        let d = dequant::f16_to_f32(u16::from_le_bytes([block[80], block[81]]));
        let dmin = dequant::f16_to_f32(u16::from_le_bytes([block[82], block[83]]));

        #[cfg(not(target_arch = "aarch64"))]
        let mut is = 0;
        for half in 0..2 {
            let q = &qs[half * 32..half * 32 + 32];
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `q` is 32 bytes (the kernel's two 16-byte loads). The kernel indexes
            // `scales` and `acts` with bounds checks, so their lengths need no unsafe proof.
            unsafe {
                total += super::dot_neon::dot_q2_k_half_i8(q, scales, d, dmin, bi, half, acts);
            }
            #[cfg(not(target_arch = "aarch64"))]
            for (s_idx, shift) in [0u8, 2, 4, 6].into_iter().enumerate() {
                let blk = bi * 8 + half * 4 + s_idx;
                let xq = acts.block(blk);
                let dx = acts.d[blk];
                let mut qw = [0i8; 32];
                for l in 0..32 {
                    qw[l] = ((q[l] >> shift) & 3) as i8;
                }
                for group in 0..2 {
                    let sc = scales[is];
                    let dl = d * (sc & 0xf) as f32;
                    let ml = dmin * (sc >> 4) as f32;
                    let dotq = dot_i8(
                        &qw[group * 16..group * 16 + 16],
                        &xq[group * 16..group * 16 + 16],
                    ) as f32
                        * dx;
                    let sum_x = xq[group * 16..group * 16 + 16]
                        .iter()
                        .map(|&v| v as i32)
                        .sum::<i32>() as f32
                        * dx;
                    total += dl * dotq - ml * sum_x;
                    is += 1;
                }
            }
        }
    }
    total
}

/// Q3_K × Q8 activations: 256 signed 3-bit weights per 110-byte super-block.
#[inline(always)]
pub(super) fn dot_q3_k_i8(row: &[u8], acts: &Q8ActsSlice<'_>) -> f32 {
    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_feature = "dotprod")
    ))]
    // SAFETY: SDOT is available on Apple Silicon or is enabled at compile time.
    unsafe {
        super::dot_neon::dot_q3_q6_k_i8::<true, false>(row, acts)
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_feature = "dotprod")
    )))]
    dot_q3_k_scalar(row, acts)
}

#[cfg(any(
    test,
    not(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_feature = "dotprod")
    ))
))]
#[inline(always)]
pub(super) fn dot_q3_k_scalar(row: &[u8], acts: &Q8ActsSlice<'_>) -> f32 {
    let mut total = 0f32;
    for (bi, block) in row.chunks_exact(110).enumerate() {
        let hmask = &block[0..32];
        let qs = &block[32..96];
        let packed = &block[96..108];
        let d_all = dequant::f16_to_f32(u16::from_le_bytes([block[108], block[109]]));

        let raw_scales = allpaka_dtype::unpack_q3_k_scales_raw(packed);

        let mut is = 0;
        let mut m: u8 = 1;
        for half in 0..2 {
            let q = &qs[half * 32..half * 32 + 32];
            for (s_idx, shift) in [0u8, 2, 4, 6].into_iter().enumerate() {
                let blk = bi * 8 + half * 4 + s_idx;
                let xq = acts.block(blk);
                let dx = acts.d[blk];
                let mut qw = [0i8; 32];
                #[cfg(target_arch = "aarch64")]
                // SAFETY: `q` and `hmask` are 32 bytes each (two 16-byte loads apiece) and
                // `qw` is a 32-element array.
                unsafe {
                    super::dot_neon::unpack_q3_k_i8(q, hmask, shift, m, &mut qw);
                }
                #[cfg(not(target_arch = "aarch64"))]
                for l in 0..32 {
                    qw[l] = (((q[l] >> shift) & 3) as i8) - if hmask[l] & m != 0 { 0 } else { 4 };
                }
                let dot0 = dot_i8(&qw[0..16], &xq[0..16]) as f32;
                let dot1 = dot_i8(&qw[16..32], &xq[16..32]) as f32;
                let sc0 = (raw_scales[is] as i32 - 32) as f32;
                let sc1 = (raw_scales[is + 1] as i32 - 32) as f32;
                total += d_all * dx * (sc0 * dot0 + sc1 * dot1);
                is += 2;
                m <<= 1;
            }
        }
    }
    total
}

/// Q4_K and Q5_K have the same scale and minimum layout. Q5_K inserts
/// a 32-byte high-bit plane before the four pairs of nibble groups.
#[inline(always)]
pub(super) fn dot_q5_k_i8(row: &[u8], acts: &Q8ActsSlice<'_>) -> f32 {
    dot_q4_q5_k_i8::<true>(row, acts)
}

#[inline(always)]
pub(super) fn dot_q4_k_i8(row: &[u8], acts: &Q8ActsSlice<'_>) -> f32 {
    dot_q4_q5_k_i8::<false>(row, acts)
}

#[inline(always)]
fn dot_q4_q5_k_i8<const Q5: bool>(row: &[u8], acts: &Q8ActsSlice<'_>) -> f32 {
    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_feature = "dotprod")
    ))]
    // SAFETY: Apple Silicon provides SDOT. Other ARM64 targets require
    // the feature at compile time, as in dot_i8_neon.
    unsafe {
        super::dot_neon::dot_q4_q5_k_i8::<Q5, false>(row, acts)
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_feature = "dotprod")
    )))]
    dot_q4_q5_k_scalar::<Q5>(row, acts)
}

#[cfg(any(
    test,
    not(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_feature = "dotprod")
    ))
))]
#[inline(always)]
pub(super) fn dot_q4_q5_k_scalar<const Q5: bool>(row: &[u8], acts: &Q8ActsSlice<'_>) -> f32 {
    let mut total = 0f32;
    let start = if Q5 { 48 } else { 16 };
    for (bi, block) in row.chunks_exact(start + 128).enumerate() {
        let d = dequant::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = dequant::f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let packed = &block[4..16];
        let qs = &block[start..];
        for pair in 0..4 {
            let q = &qs[pair * 32..pair * 32 + 32];
            let (sc1, mn1) = dequant::scale_min_k4(pair * 2, packed);
            let (sc2, mn2) = dequant::scale_min_k4(pair * 2 + 1, packed);
            let mut lo = [0i8; 32];
            let mut hi = [0i8; 32];
            #[cfg(target_arch = "aarch64")]
            // SAFETY: q and the optional high-bit plane each have 32 bytes
            // and both destinations hold the 32 unpacked values.
            unsafe {
                if Q5 {
                    let shift = (pair * 2) as u8;
                    super::dot_neon::unpack_q5_k_i8(
                        q,
                        &block[16..48],
                        shift,
                        shift + 1,
                        &mut lo,
                        &mut hi,
                    );
                } else {
                    super::dot_neon::unpack_q4_k_i8(q, &mut lo, &mut hi);
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            for l in 0..32 {
                let high = if Q5 { block[16 + l] >> (pair * 2) } else { 0 };
                lo[l] = ((q[l] & 15) | ((high & 1) << 4)) as i8;
                hi[l] = ((q[l] >> 4) | ((high & 2) << 3)) as i8;
            }
            let b_lo = bi * 8 + pair * 2;
            let b_hi = b_lo + 1;
            let dot_lo = dot_i8(&lo, acts.block(b_lo)) as f32 * acts.d[b_lo];
            let dot_hi = dot_i8(&hi, acts.block(b_hi)) as f32 * acts.d[b_hi];
            total += d * sc1 * dot_lo - dmin * mn1 * acts.sum[b_lo];
            total += d * sc2 * dot_hi - dmin * mn2 * acts.sum[b_hi];
        }
    }
    total
}

/// Q6_K × Q8 activations. Scales cover 16 elements, so each quarter's
/// 32-value dot splits into two 16-lane integer dots against the halves of
/// one activation block.
#[inline(always)]
pub(super) fn dot_q6_k_i8(row: &[u8], acts: &Q8ActsSlice<'_>) -> f32 {
    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_feature = "dotprod")
    ))]
    // SAFETY: SDOT is available on Apple Silicon or is enabled at compile time.
    unsafe {
        super::dot_neon::dot_q3_q6_k_i8::<false, false>(row, acts)
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_feature = "dotprod")
    )))]
    dot_q6_k_scalar(row, acts)
}

#[cfg(any(
    test,
    not(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_feature = "dotprod")
    ))
))]
#[inline(always)]
pub(super) fn dot_q6_k_scalar(row: &[u8], acts: &Q8ActsSlice<'_>) -> f32 {
    let mut total = 0f32;
    for (bi, block) in row.chunks_exact(210).enumerate() {
        let ql = &block[0..128];
        let qh = &block[128..192];
        let scales = &block[192..208];
        let d = dequant::f16_to_f32(u16::from_le_bytes([block[208], block[209]]));

        for half in 0..2 {
            let ql = &ql[half * 64..half * 64 + 64];
            let qh = &qh[half * 32..half * 32 + 32];
            let sc = &scales[half * 8..half * 8 + 8];

            let mut quarters = [[0i8; 32]; 4];
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `ql` is 64 bytes (loads at 0, 16, 32, 48) and `qh` 32 bytes
            // (loads at 0 and 16); the four outputs are 32-element arrays.
            unsafe {
                super::dot_neon::unpack_q6_k_i8(ql, qh, &mut quarters);
            }
            #[cfg(not(target_arch = "aarch64"))]
            for l in 0..32 {
                quarters[0][l] = (((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i8) - 32;
                quarters[1][l] = (((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i8) - 32;
                quarters[2][l] = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8) - 32;
                quarters[3][l] = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8) - 32;
            }
            for (qi, qq) in quarters.iter().enumerate() {
                let blk = bi * 8 + half * 4 + qi;
                let xq = acts.block(blk);
                let dot0 = dot_i8(&qq[0..16], &xq[0..16]) as f32;
                let dot1 = dot_i8(&qq[16..32], &xq[16..32]) as f32;
                let sc0 = (sc[2 * qi] as i8) as f32;
                let sc1 = (sc[2 * qi + 1] as i8) as f32;
                total += d * acts.d[blk] * (sc0 * dot0 + sc1 * dot1);
            }
        }
    }
    total
}

/// i8×i8 dot product over equal-length slices, accumulated in i32.
///
/// On aarch64 with `dotprod` (ARMv8.2+, all Apple Silicon M1–M4), uses
/// `vdotq_s32` (`SDOT`) to compute 16 `i8×i8` products per instruction. On
/// x86-64 with AVX2, widens to i16 and sums pairs with `VPMADDWD`: unlike
/// `VPMADDUBSW` it cannot saturate, so the sum is exact for every input.
#[inline(always)]
pub(super) fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    // SAFETY: the kernel reads `a.len()` elements from both slices, so `b` must
    // be at least as long. This is a module-internal fn: every caller in this file
    // passes two 16- or 32-element slices of equal length (the debug assert checks it).
    // On macOS the `dotprod` path is unconditional, which every Apple Silicon has.
    unsafe {
        super::dot_neon::dot_i8_neon(a, b)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: avx2 was detected at runtime just above.
            return unsafe { dot_i8_avx2(a, b) };
        }
        a.iter().zip(b).map(|(&p, &q)| p as i32 * q as i32).sum()
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let (a16, b16) = (a.chunks_exact(16), b.chunks_exact(16));
    let tail = a16.remainder().iter().zip(b16.remainder());
    let mut acc = _mm256_setzero_si256();
    for (p, q) in a16.zip(b16) {
        // SAFETY: each chunk is 16 readable bytes, and the loads are unaligned.
        let (p, q) = unsafe {
            (
                _mm_loadu_si128(p.as_ptr().cast()),
                _mm_loadu_si128(q.as_ptr().cast()),
            )
        };
        let pairs = _mm256_madd_epi16(_mm256_cvtepi8_epi16(p), _mm256_cvtepi8_epi16(q));
        acc = _mm256_add_epi32(acc, pairs);
    }
    let half = _mm_add_epi32(
        _mm256_castsi256_si128(acc),
        _mm256_extracti128_si256::<1>(acc),
    );
    let half = _mm_add_epi32(half, _mm_shuffle_epi32::<0b01_00_11_10>(half));
    let sum = _mm_cvtsi128_si32(_mm_add_epi32(
        half,
        _mm_shuffle_epi32::<0b10_11_00_01>(half),
    ));
    sum + tail.map(|(&p, &q)| p as i32 * q as i32).sum::<i32>()
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[inline]
fn signed_peak_k(x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    debug_assert_eq!(x.len(), 256);
    // SAFETY: load four vectors per full 16-element chunk.
    let (min, max) = unsafe {
        let mut low = [vdupq_n_f32(0.); 4];
        let mut high = low;
        for group in x.chunks_exact(16) {
            for lane in 0..4 {
                let a = vld1q_f32(group.as_ptr().add(4 * lane));
                low[lane] = vminnmq_f32(low[lane], a);
                high[lane] = vmaxnmq_f32(high[lane], a);
            }
        }
        let [a, b, c, d] = low;
        let min = vminvq_f32(vminq_f32(vminq_f32(a, b), vminq_f32(c, d)));
        let [a, b, c, d] = high;
        let max = vmaxvq_f32(vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d)));
        (min, max)
    };
    if -min > max {
        min
    } else if -min < max || max == 0. {
        max
    } else {
        // Opposite signs can tie. Preserve the first sign in input order.
        x.iter().copied().find(|v| v.abs() == max).unwrap_or(0.)
    }
}
