//! Dequantisation of GGML block formats to f32.
//!
//! Layouts follow ggml's `ggml-common.h` / `dequantize_row_*` exactly; the
//! ordering of sub-blocks inside a K-quant superblock is deliberate on ggml's
//! side (it matches their SIMD kernels) and nothing here may "simplify" it.

use crate::{
    bf16_bytes_to_f32, f16_bytes_to_f32, f32_bytes_to_f32, unpack_q3_k_scales_raw, DtypeError,
    GgmlType,
};
pub use crate::{bf16_to_f32, f16_to_f32, scale_min_k4};

/// Dequantise `data` holding `elements` values of type `ty`.
pub fn dequant(ty: GgmlType, data: &[u8], elements: usize) -> Result<Vec<f32>, DtypeError> {
    let mut out = vec![0.0f32; elements];
    dequant_into(ty, data, &mut out)?;
    Ok(out)
}

/// Dequantise `data` holding `dst.len()` values of type `ty` into an existing slice without heap allocations.
pub fn dequant_into(ty: GgmlType, data: &[u8], dst: &mut [f32]) -> Result<(), DtypeError> {
    let elements = dst.len();
    let expected = ty.expected_bytes(elements)?;
    if data.len() != expected {
        return Err(DtypeError::ByteLengthMismatch {
            ty,
            elements,
            expected,
            got: data.len(),
        });
    }
    match ty {
        GgmlType::F32 => f32_bytes_to_f32(data, dst),
        GgmlType::F16 => f16_bytes_to_f32(data, dst),
        GgmlType::BF16 => bf16_bytes_to_f32(data, dst),
        GgmlType::Iq4Nl => {
            for (block, out) in data.chunks_exact(18).zip(dst.chunks_exact_mut(32)) {
                dequant_iq4_nl_block_slice(block, out);
            }
        }
        GgmlType::Q5_0 => {
            for (block, out) in data.chunks_exact(22).zip(dst.chunks_exact_mut(32)) {
                dequant_q5_0_block_slice(block, out);
            }
        }
        GgmlType::Q5_1 => {
            for (block, out) in data.chunks_exact(24).zip(dst.chunks_exact_mut(32)) {
                dequant_q5_1_block_slice(block, out);
            }
        }
        GgmlType::Q8_0 => {
            for (block, out) in data.chunks_exact(34).zip(dst.chunks_exact_mut(32)) {
                dequant_q8_0_block_slice(block, out);
            }
        }
        GgmlType::Q2K => {
            for (block, out) in data.chunks_exact(84).zip(dst.chunks_exact_mut(256)) {
                dequant_q2_k_block_slice(block, out);
            }
        }
        GgmlType::Q3K => {
            for (block, out) in data.chunks_exact(110).zip(dst.chunks_exact_mut(256)) {
                dequant_q3_k_block_slice(block, out);
            }
        }
        GgmlType::Q4K => {
            for (block, out) in data.chunks_exact(144).zip(dst.chunks_exact_mut(256)) {
                dequant_q4_k_block_slice(block, out);
            }
        }
        GgmlType::Q5K => {
            for (block, out) in data.chunks_exact(176).zip(dst.chunks_exact_mut(256)) {
                dequant_q5_k_block_slice(block, out);
            }
        }
        GgmlType::Q6K => {
            for (block, out) in data.chunks_exact(210).zip(dst.chunks_exact_mut(256)) {
                dequant_q6_k_block_slice(block, out);
            }
        }
        GgmlType::MlxQ4 | GgmlType::MlxQ8 | GgmlType::Other(_) => {
            return Err(DtypeError::UnsupportedType(ty));
        }
    }
    Ok(())
}

/// Q8_0: an f16 scale followed by 32 signed bytes. `x = d * q`.
pub fn dequant_q8_0_block_slice(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `block` has length >= 34 and `out` has length >= 32 (enforced by callers / assert).
    unsafe {
        assert!(block.len() >= 34 && out.len() >= 32);
        use std::arch::aarch64::*;
        let vd = vdupq_n_f32(d);
        let q_ptr = block.as_ptr().add(2) as *const i8;
        for g in 0..2 {
            let q16 = vld1q_s8(q_ptr.add(g * 16));
            let lo8 = vmovl_s8(vget_low_s8(q16));
            let hi8 = vmovl_s8(vget_high_s8(q16));
            let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo8)));
            let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo8)));
            let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi8)));
            let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi8)));
            let dst = out.as_mut_ptr().add(g * 16);
            vst1q_f32(dst, vmulq_f32(vd, f0));
            vst1q_f32(dst.add(4), vmulq_f32(vd, f1));
            vst1q_f32(dst.add(8), vmulq_f32(vd, f2));
            vst1q_f32(dst.add(12), vmulq_f32(vd, f3));
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (&q, slot) in block[2..34].iter().zip(out.iter_mut()) {
        *slot = d * (q as i8) as f32;
    }
}

/// GGML IQ4_NL codebook in nibble order.
pub const IQ4_NL_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Each byte holds two codes 16 positions apart. The half scale can be negative.
pub fn dequant_iq4_nl_block_slice(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for (j, &packed) in block[2..18].iter().enumerate() {
        out[j] = d * IQ4_NL_VALUES[(packed & 15) as usize] as f32;
        out[j + 16] = d * IQ4_NL_VALUES[(packed >> 4) as usize] as f32;
    }
}

/// Q5_0: an f16 scale, a 32-bit high-bit mask, then 16 bytes of nibbles.
pub fn dequant_q5_0_block_slice(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let qh = u32::from_le_bytes(block[2..6].try_into().unwrap());
    let qs = &block[6..22];
    for j in 0..16 {
        let x0 = ((qs[j] & 0x0f) as u32 | (((qh >> j) & 1) << 4)) as i32 - 16;
        let x1 = ((qs[j] >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4)) as i32 - 16;
        out[j] = d * x0 as f32;
        out[j + 16] = d * x1 as f32;
    }
}

/// Q5_1: an f16 scale, an f16 minimum, a 32-bit high-bit mask, then 16
/// bytes of nibbles; each value is `d * q + m` with `q` in `0..32`.
pub fn dequant_q5_1_block_slice(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let m = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let qh = u32::from_le_bytes(block[4..8].try_into().unwrap());
    let qs = &block[8..24];
    for j in 0..16 {
        let x0 = (qs[j] & 0x0f) as u32 | (((qh >> j) & 1) << 4);
        let x1 = (qs[j] >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4);
        out[j] = d * x0 as f32 + m;
        out[j + 16] = d * x1 as f32 + m;
    }
}

/// Quantise `src` (a multiple of 32 values) into Q8_0 blocks, the way ggml's
/// reference quantiser does: per block `d = amax / 127`, `q = round(x / d)`.
pub fn quantize_q8_0(src: &[f32], dst: &mut [u8]) {
    assert!(src.len() % 32 == 0 && dst.len() == src.len() / 32 * 34);
    for (xs, block) in src.chunks_exact(32).zip(dst.chunks_exact_mut(34)) {
        let amax = xs.iter().fold(0.0f32, |a, x| a.max(x.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        block[..2].copy_from_slice(&crate::f32_to_f16(d).to_le_bytes());
        for (q, &x) in block[2..].iter_mut().zip(xs) {
            *q = (x * id).round() as i8 as u8;
        }
    }
}

/// Q2_K: a 256-element superblock of 16 sub-blocks with 4-bit scales and mins.
pub fn dequant_q2_k_block_slice(block: &[u8], out: &mut [f32]) {
    let scales = &block[0..16];
    let qs = &block[16..80];
    let d = f16_to_f32(u16::from_le_bytes([block[80], block[81]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[82], block[83]]));

    let mut is = 0;
    let mut pos = 0;
    for half in 0..2 {
        let q = &qs[half * 32..half * 32 + 32];
        for shift in [0u8, 2, 4, 6] {
            for group in 0..2 {
                let sc = scales[is];
                let dl = d * (sc & 0xf) as f32;
                let ml = dmin * (sc >> 4) as f32;
                for l in 0..16 {
                    let quant = (q[group * 16 + l] >> shift) & 3;
                    out[pos + l] = dl * quant as f32 - ml;
                }
                pos += 16;
                is += 1;
            }
        }
    }
}

/// Q3_K: a 256-element superblock of 3-bit quants.
pub fn dequant_q3_k_block_slice(block: &[u8], out: &mut [f32]) {
    let hmask = &block[0..32];
    let qs = &block[32..96];
    let packed = &block[96..108];
    let d_all = f16_to_f32(u16::from_le_bytes([block[108], block[109]]));

    let scales_raw = unpack_q3_k_scales_raw(packed);

    let mut is = 0;
    let mut m: u8 = 1;
    let mut pos = 0;
    for half in 0..2 {
        let q = &qs[half * 32..half * 32 + 32];
        for shift in [0u8, 2, 4, 6] {
            for group in 0..2 {
                let dl = d_all * (scales_raw[is] as i32 - 32) as f32;
                for l in 0..16 {
                    let idx = group * 16 + l;
                    let quant =
                        ((q[idx] >> shift) & 3) as i32 - if hmask[idx] & m != 0 { 0 } else { 4 };
                    out[pos + l] = dl * quant as f32;
                }
                pos += 16;
                is += 1;
            }
            m <<= 1;
        }
    }
}

/// Q4_K: a 256-element superblock of 4-bit quants in 8 sub-blocks of 32.
pub fn dequant_q4_k_block_slice(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let packed = &block[4..16];
    let qs = &block[16..144];

    for pair in 0..4 {
        let q = &qs[pair * 32..pair * 32 + 32];
        let (sc1, mn1) = scale_min_k4(pair * 2, packed);
        let (sc2, mn2) = scale_min_k4(pair * 2 + 1, packed);
        let d_sc1 = d * sc1;
        let dm1 = dmin * mn1;
        let d_sc2 = d * sc2;
        let dm2 = dmin * mn2;
        let base = pair * 64;
        for (l, &b) in q.iter().enumerate() {
            out[base + l] = d_sc1 * (b & 0xf) as f32 - dm1;
            out[base + 32 + l] = d_sc2 * (b >> 4) as f32 - dm2;
        }
    }
}

/// Q5_K: Q4_K plus one extra bit per value from a separate 32-byte mask.
pub fn dequant_q5_k_block_slice(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let packed = &block[4..16];
    let qh = &block[16..48];
    let qs = &block[48..176];

    for pair in 0..4 {
        let q = &qs[pair * 32..pair * 32 + 32];
        let (sc1, mn1) = scale_min_k4(pair * 2, packed);
        let (sc2, mn2) = scale_min_k4(pair * 2 + 1, packed);
        let d_sc1 = d * sc1;
        let dm1 = dmin * mn1;
        let d_sc2 = d * sc2;
        let dm2 = dmin * mn2;
        let bit1 = 1u8 << (pair * 2);
        let bit2 = 1u8 << (pair * 2 + 1);
        let base = pair * 64;
        for (l, &b) in q.iter().enumerate() {
            let hi1 = if qh[l] & bit1 != 0 { 16 } else { 0 };
            let hi2 = if qh[l] & bit2 != 0 { 16 } else { 0 };
            out[base + l] = d_sc1 * ((b & 0xf) + hi1) as f32 - dm1;
            out[base + 32 + l] = d_sc2 * ((b >> 4) + hi2) as f32 - dm2;
        }
    }
}

/// Q6_K: a 256-element superblock of 6-bit quants with 16 signed 8-bit scales.
pub fn dequant_q6_k_block_slice(block: &[u8], out: &mut [f32]) {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));

    for half in 0..2 {
        let ql = &ql[half * 64..half * 64 + 64];
        let qh = &qh[half * 32..half * 32 + 32];
        let sc = &scales[half * 8..half * 8 + 8];
        let out_half = &mut out[half * 128..half * 128 + 128];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i8 as i32 - 32;
            let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i8 as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 as i32 - 32;
            out_half[l] = d * (sc[is] as i8) as f32 * q1 as f32;
            out_half[32 + l] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
            out_half[64 + l] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
            out_half[96 + l] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f32_to_f16;

    #[test]
    fn f16_round_trips_the_values_quantisation_uses() {
        for x in [1.0f32, -1.0, 0.5, 2.0, 65504.0, 0.099975586] {
            let back = f16_to_f32(f32_to_f16(x));
            assert!((back - x).abs() <= x.abs() * 1e-3, "{x} -> {back}");
        }
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x8000), -0.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7c01).is_nan());
        assert!((f16_to_f32(0x0001) - 2f32.powi(-24)).abs() < 1e-12);
    }

    #[test]
    fn iq4_nl_uses_all_codes_in_both_halves_and_checks_block_geometry() {
        let ty = GgmlType::from_id(20);
        assert_eq!(ty, GgmlType::Iq4Nl);
        assert_eq!(ty.expected_bytes(64), Ok(36));
        let mut bytes = vec![0u8];
        for scale in [1., -0.5] {
            bytes.extend(f32_to_f16(scale).to_le_bytes());
            bytes.extend((0u8..16).map(|i| i | ((15 - i) << 4)));
        }
        // ggml IQ4_NL to_float on 0xf0, 0xe1, ..., 0x0f at unit scale.
        let expected = [
            -127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89.,
            113.,
        ];
        let out = dequant(ty, &bytes[1..], 64).unwrap();
        for (i, x) in expected.into_iter().enumerate() {
            assert_eq!(out[i], x);
            assert_eq!(out[31 - i], x);
            assert_eq!(out[32 + i], -0.5 * x);
            assert_eq!(out[63 - i], -0.5 * x);
        }
        assert!(matches!(
            dequant(ty, &bytes[2..], 64),
            Err(DtypeError::ByteLengthMismatch { .. })
        ));
        assert!(matches!(
            dequant(ty, &bytes[1..], 63),
            Err(DtypeError::UnalignedElementCount { .. })
        ));
    }

    #[test]
    fn q8_0_is_scale_times_value() {
        let mut block = vec![0u8; 34];
        block[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        block[2] = 10i8 as u8;
        block[3] = -20i8 as u8;
        block[33] = 127i8 as u8;

        let out = dequant(GgmlType::Q8_0, &block, 32).unwrap();
        assert_eq!(out.len(), 32);
        assert_eq!(out[0], 5.0);
        assert_eq!(out[1], -10.0);
        assert_eq!(out[31], 63.5);
        assert_eq!(out[2], 0.0);
    }

    #[test]
    fn q2_k_applies_the_right_scale_to_the_right_sub_block() {
        let mut block = vec![0u8; 84];
        block[80..82].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        for (j, b) in block[..16].iter_mut().enumerate() {
            *b = j as u8;
        }
        for b in &mut block[16..80] {
            *b = 0b1110_0100;
        }

        let out = dequant(GgmlType::Q2K, &block, 256).unwrap();
        assert!(out[..16].iter().all(|&v| v == 0.0));
        assert!(out[32..48].iter().all(|&v| v == 2.0), "{:?}", &out[32..48]);
        assert!(out[112..128].iter().all(|&v| v == 21.0));
        assert!(out[128..144].iter().all(|&v| v == 0.0));
        assert!(out[240..256].iter().all(|&v| v == 45.0));
    }

    #[test]
    fn q2_k_min_is_subtracted() {
        let mut block = vec![0u8; 84];
        block[80..82].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        block[82..84].copy_from_slice(&f32_to_f16(2.0).to_le_bytes());
        block[0] = 0x51;
        let out = dequant(GgmlType::Q2K, &block, 256).unwrap();
        assert!(out[..16].iter().all(|&v| v == -10.0));
    }

    #[test]
    fn q6_k_reassembles_six_bit_values_from_the_right_bits() {
        let mut block = vec![0u8; 210];
        block[208..210].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        for s in &mut block[192..208] {
            *s = 1;
        }
        block[0] = 0x05;
        block[128] = 0b0000_0001;
        block[35] = 0x02;
        block[131] = 0b0000_1000;
        block[7] |= 0x90;
        block[135] |= 0b0001_0000;
        block[41] |= 0xf0;
        block[137] |= 0b1100_0000;

        let out = dequant(GgmlType::Q6K, &block, 256).unwrap();
        assert_eq!(out[0], -11.0);
        assert_eq!(out[32 + 3], 2.0);
        assert_eq!(out[64 + 7], -7.0);
        assert_eq!(out[96 + 9], 31.0);
        assert_eq!(out[1], -32.0);
        assert!(out[128..].iter().all(|&v| v == -32.0));
    }

    #[test]
    fn q6_k_negative_scales_flip_the_sign() {
        let mut block = vec![0u8; 210];
        block[208..210].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        block[192] = (-2i8) as u8;
        for s in &mut block[193..208] {
            *s = 0;
        }
        let out = dequant(GgmlType::Q6K, &block, 256).unwrap();
        assert_eq!(out[0], 32.0);
        assert_eq!(out[16], 0.0);
    }

    #[test]
    fn k4_scale_packing_reassembles_split_fields() {
        let mut packed = [0u8; 12];
        packed[0] = 33;
        packed[4] = 21;
        packed[9] = (0b1001 << 4) | 0b0110;
        packed[1] |= 0b10 << 6;
        packed[5] |= 0b01 << 6;

        assert_eq!(scale_min_k4(0, &packed), (33.0, 21.0));
        assert_eq!(scale_min_k4(5, &packed), (38.0, 25.0));
    }

    #[test]
    fn q4_k_low_and_high_nibbles_go_to_adjacent_sub_blocks() {
        let mut block = vec![0u8; 144];
        block[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        block[2..4].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        block[4] = 2;
        block[5] = 3;
        block[8] = 1;
        block[9] = 2;
        block[16] = 0x75;

        let out = dequant(GgmlType::Q4K, &block, 256).unwrap();
        assert_eq!(out[0], 2.0 * 5.0 - 1.0);
        assert_eq!(out[1], -1.0);
        assert_eq!(out[32], 3.0 * 7.0 - 2.0);
        assert_eq!(out[33], -2.0);
        assert!(out[64..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn q5_k_high_bit_adds_sixteen_for_the_owning_sub_block() {
        let mut block = vec![0u8; 176];
        block[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        block[2..4].copy_from_slice(&f32_to_f16(0.0).to_le_bytes());
        for j in 0..4 {
            block[4 + j] = 1;
        }
        for j in 0..4 {
            block[12 + j] = 0x01;
        }
        block[16] = 0b0000_1001;

        let out = dequant(GgmlType::Q5K, &block, 256).unwrap();
        assert_eq!(out[0], 16.0, "sub-block 0, element 0");
        assert_eq!(out[1], 0.0);
        assert_eq!(out[32], 0.0, "bit 1 not set: sub-block 1 unaffected");
        assert_eq!(out[96], 16.0, "sub-block 3, element 0");
        assert_eq!(out[97], 0.0);
    }

    #[test]
    fn q3_k_combines_mask_bits_and_packed_scales() {
        let mut block = vec![0u8; 110];
        block[108..110].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        for b in &mut block[96..104] {
            *b = 0x11;
        }
        for b in &mut block[104..108] {
            *b = 0b10_10_10_10;
        }
        for b in &mut block[0..32] {
            *b = 0xff;
        }
        let out = dequant(GgmlType::Q3K, &block, 256).unwrap();
        assert!(out.iter().all(|&v| v == 0.0));

        let mut block2 = block.clone();
        block2[0] = 0xfe;
        let out2 = dequant(GgmlType::Q3K, &block2, 256).unwrap();
        assert_eq!(out2[0], -4.0);
        assert!(out2[1..].iter().all(|&v| v == 0.0));

        let mut block3 = block.clone();
        block3[0] = !(1 << 4);
        let out3 = dequant(GgmlType::Q3K, &block3, 256).unwrap();
        assert_eq!(out3[128], -4.0, "{:?}", &out3[124..132]);
        assert!(out3[..128].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn q3_k_scale_bias_is_minus_32() {
        let mut block = vec![0u8; 110];
        block[108..110].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        block[96] = 0x02;
        block[104] = 0b10;
        block[32] = 0b10;
        let out = dequant(GgmlType::Q3K, &block, 256).unwrap();
        assert_eq!(out[0], 2.0 * (2.0 - 4.0));
    }

    #[test]
    fn a_wrong_byte_count_is_an_error_not_a_panic() {
        assert!(dequant(GgmlType::Q8_0, &[0u8; 33], 32).is_err());
        assert!(dequant(GgmlType::Q2K, &[0u8; 84], 255).is_err());
        assert!(dequant(GgmlType::Other(99), &[0u8; 4], 1).is_err());
    }

    #[test]
    fn q5_1_adds_the_block_minimum() {
        // d = 0.5, m = -2.0; element j gets q = j (low nibble j & 15, high bit j >> 4).
        let mut block = [0u8; 24];
        block[0..2].copy_from_slice(&crate::f32_to_f16(0.5).to_le_bytes());
        block[2..4].copy_from_slice(&crate::f32_to_f16(-2.0).to_le_bytes());
        let mut qh = 0u32;
        for j in 0..32 {
            if j >> 4 & 1 == 1 {
                qh |= 1 << j;
            }
        }
        block[4..8].copy_from_slice(&qh.to_le_bytes());
        for j in 0..16 {
            block[8 + j] = (j as u8 & 15) | (((j + 16) as u8 & 15) << 4);
        }
        let out = dequant(GgmlType::Q5_1, &block, 32).unwrap();
        for (j, v) in out.iter().enumerate() {
            assert_eq!(*v, 0.5 * j as f32 - 2.0, "element {j}");
        }
        assert!(dequant(GgmlType::Q5_1, &[0u8; 23], 32).is_err());
    }

    #[test]
    fn q8_0_requantisation_round_trips_within_half_a_step() {
        let src: Vec<f32> = (0..64)
            .map(|i| ((i * 37 % 64) as f32 - 31.5) * 0.013)
            .collect();
        let mut q = vec![0u8; 2 * 34];
        quantize_q8_0(&src, &mut q);
        let back = dequant(GgmlType::Q8_0, &q, 64).unwrap();
        for (b, (x, y)) in src.chunks(32).zip(back.chunks(32)).enumerate() {
            let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
            // Half a quantisation step, plus the f16 rounding of the scale
            // (relative 2^-11) carried by up to 127 steps.
            let bound = amax / 127.0 * 0.5 + amax * 2f32.powi(-11);
            for (a, c) in x.iter().zip(y) {
                assert!((a - c).abs() <= bound, "block {b}: {a} vs {c}");
            }
        }
    }
}
