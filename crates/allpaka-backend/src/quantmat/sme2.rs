//! Q8_0, IQ4_NL, Q4_K, Q5_K and Q6_K CPU prefill on Apple Silicon with SME2.
//! Consume the same quantized activations as the SDOT fallback. Repack
//! one 16-column strip at a time per worker, leaving the mmap intact.
use super::{ActScale, GgmlType, Q8Acts, QuantMat};
use crate::thread_pool::par_tiles;
use std::{
    ffi::{c_char, c_int, c_void, CStr},
    ptr,
    sync::OnceLock,
};

const LANES: usize = 16;

#[repr(C)]
#[derive(Clone)]
struct Panel {
    scales: [f32; LANES],
    codes: [[i8; 4 * LANES]; 8],
}
const ZERO: Panel = Panel {
    scales: [0.0; LANES],
    codes: [[0; 4 * LANES]; 8],
};

unsafe extern "C" {
    fn sysctlbyname(
        name: *const c_char,
        old: *mut c_void,
        len: *mut usize,
        new: *mut c_void,
        size: usize,
    ) -> c_int;
    fn allpaka_sme_columns() -> usize;
    fn allpaka_pack_q8(
        dst: *mut Panel,
        codes: *const i8,
        scales: *const f32,
        iq4_table: *const i8,
        blocks: usize,
        rows: usize,
    );
    fn allpaka_q8_mm16(
        weights: *const Panel,
        input: *const Panel,
        blocks: usize,
        rows: usize,
        output: *mut f32,
        stride: usize,
    );
}

fn feature(name: &CStr) -> bool {
    let mut value: c_int = 0;
    let mut len = size_of::<c_int>();
    // SAFETY: name is terminated, old is writable for len bytes. Null new
    // and zero size make this a read-only sysctl request.
    let status = unsafe {
        sysctlbyname(
            name.as_ptr(),
            ptr::from_mut(&mut value).cast(),
            &mut len,
            ptr::null_mut(),
            0,
        )
    };
    status == 0 && len == size_of::<c_int>() && value == 1
}

fn available() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        feature(c"hw.optional.arm.FEAT_SME2")
            && feature(c"hw.optional.arm.SME_I8I32") && feature(c"hw.optional.arm.SME_I16I32")
            && feature(c"hw.optional.arm.SME_F32F32")
            // SAFETY: the checks above guarantee that streaming mode is
            // available. This macOS kernel requires 16 lanes in each row.
            && unsafe { allpaka_sme_columns()==LANES }
    })
}

#[repr(C)]
#[derive(Clone)]
struct KPanel {
    d: [f32; LANES],
    sum: [[i16; 32]; 4],
    q: [[i8; 64]; 64],
}
impl Default for KPanel {
    fn default() -> Self {
        Self {
            d: [0.; 16],
            sum: [[0; 32]; 4],
            q: [[0; 64]; 64],
        }
    }
}
#[repr(C)]
#[derive(Clone, Default)]
struct KWeights {
    panel: KPanel,
    dm: [f32; LANES],
    sc: [[i32; LANES]; 16],
}

unsafe extern "C" {
    fn allpaka_k_mm16(
        w: *const KWeights,
        input: *const KPanel,
        blocks: usize,
        rows: usize,
        dest: *mut f32,
        stride: usize,
        q6: c_int,
    );
}
fn pack_k(ty: GgmlType, data: &[u8], weights: &mut [KWeights]) {
    use super::dot_neon::{k4_coefficients, unpack_q4_k_i8, unpack_q5_k_i8, unpack_q6_k_i8};
    let size = match ty {
        GgmlType::Q4K => 144,
        GgmlType::Q5K => 176,
        GgmlType::Q6K => 210,
        _ => unreachable!(),
    };
    for (lane, row) in data.chunks_exact(weights.len() * size).enumerate() {
        for (k, b) in row.chunks_exact(size).enumerate() {
            let output = &mut weights[k];
            let scale = |at: usize| {
                allpaka_dtype::dequant::f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
            };
            let mut put = |i: usize, values: &[i8; 32]| {
                for (j, p) in values.chunks_exact(4).enumerate() {
                    output.panel.q[8 * i + j][4 * lane..4 * lane + 4].copy_from_slice(p);
                }
            };
            if ty == GgmlType::Q6K {
                output.panel.d[lane] = scale(208);
                for (sc, v) in output.sc.iter_mut().zip(&b[192..208]) {
                    sc[lane] = *v as i8 as i32;
                }
                for h in 0..2 {
                    let mut v = [[0; 32]; 4];
                    // SAFETY: the two 64-byte low and 32-byte high regions are complete.
                    unsafe {
                        unpack_q6_k_i8(
                            &b[h * 64..h * 64 + 64],
                            &b[128 + h * 32..160 + h * 32],
                            &mut v,
                        );
                    }
                    for (i, q) in v.iter().enumerate() {
                        put(h * 4 + i, q);
                    }
                }
            } else {
                output.panel.d[lane] = scale(0);
                output.dm[lane] = scale(2);
                let (s, m) = k4_coefficients(b);
                for j in 0..8 {
                    output.sc[j][lane] = s[j] as i32;
                    output.panel.sum[j / 2][2 * lane + j % 2] = m[j] as i16;
                }
                for h in 0..4 {
                    let off = size - 128 + h * 32;
                    let q = &b[off..off + 32];
                    let (mut lo, mut hi) = ([0; 32], [0; 32]);
                    // SAFETY: q and the Q5_K high-bit plane each contain 32 bytes.
                    unsafe {
                        if ty == GgmlType::Q4K {
                            unpack_q4_k_i8(q, &mut lo, &mut hi)
                        } else {
                            unpack_q5_k_i8(
                                q,
                                &b[16..48],
                                (2 * h) as u8,
                                (2 * h + 1) as u8,
                                &mut lo,
                                &mut hi,
                            )
                        }
                    }
                    put(h * 2, &lo);
                    put(h * 2 + 1, &hi);
                }
            }
        }
    }
}
// On the Rust side each job owns a disjoint 16-column strip of every
// destination row. Both SME2 kernels take an explicit row stride and
// handle an incomplete final group of activation rows.
struct Strip<'a> {
    ty: GgmlType,
    data: &'a [u8],
    dst: std::sync::atomic::AtomicPtr<f32>,
    stride: usize,
}

pub(super) fn product(
    items: &[(&QuantMat<'_>, &[f32])],
    acts: &Q8Acts,
    out: &mut [Vec<f32>],
    threads: usize,
) -> bool {
    let Some(&(first, _)) = items.first() else {
        return false;
    };
    let width = first.n_in;
    if width == 0 || threads == 0 {
        return false;
    }
    let rows = items[0].1.len() / width;
    // Avoid repacking for small batches, tails in the output dimension,
    // and reference products using unrounded activation scales.
    let k_quant = first.scale == ActScale::Super256;
    let group = if k_quant { 256 } else { 32 };
    if rows < LANES
        || width % group != 0
        || !items.iter().all(|(w, x)| {
            w.n_in == width
                && x.len() == rows * width
                && w.n_out != 0
                && w.n_out % LANES == 0
                && w.ty.expected_bytes(width).ok() == Some(w.row_bytes)
                && w.row_bytes.checked_mul(w.n_out) == Some(w.data.len())
                && if k_quant {
                    w.scale == ActScale::Super256
                        && matches!(w.ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K)
                } else {
                    w.scale == ActScale::Half32 && matches!(w.ty, GgmlType::Q8_0 | GgmlType::Iq4Nl)
                }
        })
        || !available()
    {
        return false;
    }

    assert_eq!(acts.q.len(), rows * width);
    assert_eq!(acts.d.len(), rows * (width / 32));
    assert_eq!(items.len(), out.len());
    let mut jobs = Vec::new();
    for ((w, _), y) in items.iter().zip(out.iter_mut()) {
        let stride = w.n_out;
        assert_eq!(Some(y.len()), stride.checked_mul(rows));
        let start = y.as_mut_ptr();
        for (j, data) in w.data[..stride * w.row_bytes]
            .chunks_exact(LANES * w.row_bytes)
            .enumerate()
        {
            jobs.push(Strip {
                ty: w.ty,
                data,
                // Each pointer retains the provenance of its output allocation.
                dst: std::sync::atomic::AtomicPtr::new(start.wrapping_add(j * LANES)),
                stride,
            });
        }
    }

    // Bound the shared packed activation buffer to 4 MiB, or one
    // complete panel if larger. Each worker needs one weight panel.
    let blocks = width / group;
    let panel = if k_quant {
        size_of::<KPanel>()
    } else {
        size_of::<Panel>()
    };
    let batch = ((4 << 20) / panel / blocks).max(1) * LANES;
    let tiled = if k_quant { rows / 4 * 4 } else { rows };
    for base in (0..tiled).step_by(batch) {
        let count = batch.min(tiled - base);
        let size = count.div_ceil(LANES) * blocks;
        if k_quant {
            let mut input = vec![KPanel::default(); size];
            pack_activations(&mut input, acts, blocks, base, count);
            par_tiles(jobs.len(), threads, |a, b| {
                let mut weights = vec![KWeights::default(); blocks];
                for job in &jobs[a..b] {
                    pack_k(job.ty, job.data, &mut weights);
                    // SAFETY: the checked strips contain LANES whole columns,
                    // the packed buffers cover every block including padding,
                    // and each job writes only its own LANES columns of count
                    // rows. The synchronous dispatch retains all buffers.
                    unsafe {
                        allpaka_k_mm16(
                            weights.as_ptr(),
                            input.as_ptr(),
                            blocks,
                            count,
                            job.dst
                                .load(std::sync::atomic::Ordering::Relaxed)
                                .add(base * job.stride),
                            job.stride,
                            c_int::from(job.ty == GgmlType::Q6K),
                        );
                    }
                }
            });
        } else {
            let mut input = vec![ZERO; size];
            // SAFETY: the checked arrays contain count full vectors at base.
            // The trailing zero lanes of the final panel are never stored.
            unsafe {
                allpaka_pack_q8(
                    input.as_mut_ptr(),
                    acts.q[base * width..].as_ptr(),
                    acts.d[base * blocks..].as_ptr(),
                    ptr::null(),
                    blocks,
                    count,
                )
            };
            par_tiles(jobs.len(), threads, |a, b| {
                let mut weights = vec![ZERO; blocks];
                for job in &jobs[a..b] {
                    let table = if job.ty == GgmlType::Iq4Nl {
                        allpaka_dtype::dequant::IQ4_NL_VALUES.as_ptr()
                    } else {
                        ptr::null()
                    };
                    // SAFETY: each strip has LANES full rows of 18-byte IQ4_NL
                    // or 34-byte Q8_0 blocks. The table covers all 16 indices.
                    // The same output partition applies here.
                    unsafe {
                        allpaka_pack_q8(
                            weights.as_mut_ptr(),
                            job.data.as_ptr().cast(),
                            ptr::null(),
                            table,
                            blocks,
                            LANES,
                        );
                        allpaka_q8_mm16(
                            weights.as_ptr(),
                            input.as_ptr(),
                            blocks,
                            count,
                            job.dst
                                .load(std::sync::atomic::Ordering::Relaxed)
                                .add(base * job.stride),
                            job.stride,
                        );
                    }
                }
            });
        }
    }
    if tiled < rows {
        super::projection_tiles::product_tail(items, acts, out, threads, tiled);
    }
    true
}

// Superblock scales repeat over eight 32-code groups. The minimum
// correction uses signed sums (at most 32 * 128 in magnitude).
fn pack_activations(input: &mut [KPanel], acts: &Q8Acts, blocks: usize, base: usize, rows: usize) {
    for r in 0..rows {
        let lane = r % LANES;
        for b in 0..blocks {
            let panel = &mut input[r / LANES * blocks + b];
            let block = (base + r) * blocks + b;
            panel.d[lane] = acts.d[8 * block];
            for j in 0..8 {
                panel.sum[j / 2][2 * lane + j % 2] = acts.sum[8 * block + j] as i16;
            }
            for (t, v) in acts.q[block * 256..block * 256 + 256]
                .chunks_exact(4)
                .enumerate()
            {
                panel.q[t][4 * lane..4 * lane + 4].copy_from_slice(v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declines_unsupported_tiles_without_touching_output() {
        let x = [1.; 32 * 17];
        let acts = Q8Acts::for_q8_0(&x);
        let codes = [0; 34 * 17];
        let full = QuantMat::new(&codes[..34 * 16], GgmlType::Q8_0, 16, 32).unwrap();
        let packed = QuantMat::new(&codes[..34 * 16], GgmlType::Q8_0, 16, 32)
            .unwrap()
            .for_cpu_inference();
        let odd = QuantMat::new(&codes, GgmlType::Q8_0, 17, 32)
            .unwrap()
            .for_cpu_inference();
        let mut dst = [vec![22.0; 16 * 17]];
        for (q, rows) in [(&full, 17), (&packed, 15), (&odd, 17)] {
            assert!(!product(&[(q, &x[..32 * rows])], &acts, &mut dst, 2));
        }
        assert_eq!(dst[0], vec![22.0; 16 * 17]);
    }

    #[test]
    fn sme_matches_dotprod_with_short_and_partial_panels() {
        if !available() {
            eprintln!("SME2 unavailable, skipped");
            return;
        }
        for (m, n, k) in [
            (16, 16, 32),
            (17, 32, 1024),
            (19, 64, 512),
            (29, 48, 128),
            (32, 128, 1024),
            (47, 64, 3584),
            (480, 144, 896),
            (499, 128, 960),
            (529, 48, 8192),
        ] {
            let input: Vec<_> = (0..m * k)
                .map(|i| ((i * 171 + i / 11) % 211) as f32 / 107.0 - 1.0)
                .collect();
            let mut data: Vec<u8> = (0..n * k / 32 * 34)
                .map(|i| ((i * 71 + i / 13) % 256) as u8)
                .collect();
            for (i, b) in data.chunks_exact_mut(34).enumerate() {
                b[..2].copy_from_slice(&(0x2335u16 + (i % 0x103) as u16).to_le_bytes());
            }
            let q = QuantMat::new(&data, GgmlType::Q8_0, n, k)
                .unwrap()
                .for_cpu_inference();
            let act = Q8Acts::for_q8_0(&input);
            let items = [(&q, &input[..]), (&q, &input[..])];
            let mut expected = [vec![0.; m * n], vec![0.; m * n]];
            let mut actual = expected.clone();
            super::super::projection_tiles::product(&items, &act, &mut expected, 3);
            assert!(product(&items, &act, &mut actual, 3));
            for (a, b) in actual.iter().flatten().zip(expected.iter().flatten()) {
                assert_eq!(a.to_bits(), b.to_bits(), "m={m} n={n} k={k} {a} vs {b}");
            }
        }
    }

    #[test]
    fn sme_matches_k_products() {
        if !available() {
            eprintln!("SME2 unavailable, skipped");
            return;
        }
        for (m, n, k) in [
            (16, 16, 256),
            (17, 32, 256),
            (31, 16, 1792),
            (32, 32, 1024),
            (257, 16, 16384),
            (64, 48, 4096),
            (128, 64, 1536),
            (480, 32, 3584),
        ] {
            let input: Vec<_> = (0..m * k)
                .map(|i| ((i * 171 + i / 11) % 211) as f32 / 107.0 - 1.0)
                .collect();
            let act = Q8Acts::for_k(&input);
            let mut bank = Vec::new();
            for (size, at) in [(144, 0), (210, 208), (176, 0)] {
                let mut data: Vec<u8> = (0..n * k / 256 * size)
                    .map(|i| ((i * 71 + i / 13) % 256) as u8)
                    .collect();
                for (i, b) in data.chunks_exact_mut(size).enumerate() {
                    b[at..at + 2].copy_from_slice(&(0x2335u16 + (i % 0x103) as u16).to_le_bytes());
                    if at == 0 {
                        b[2..4].copy_from_slice(&(0x2437u16 + (i % 0x103) as u16).to_le_bytes());
                    }
                }
                bank.push(data);
            }
            let matrices: Vec<_> = bank
                .iter()
                .zip([GgmlType::Q4K, GgmlType::Q6K, GgmlType::Q5K])
                .map(|(data, ty)| QuantMat::new(data, ty, n, k).unwrap().for_cpu_inference())
                .collect();
            let items: Vec<_> = matrices.iter().map(|q| (q, &input[..])).collect();
            let mut expected = vec![vec![0.; m * n]; 3];
            let mut actual = expected.clone();
            super::super::projection_tiles::product(&items, &act, &mut expected, 3);
            assert!(product(&items, &act, &mut actual, 3));
            for (i, (a, b)) in actual
                .iter()
                .flatten()
                .zip(expected.iter().flatten())
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "m={m} n={n} k={k} at {i}: {a} vs {b}"
                );
            }
        }
    }
}
