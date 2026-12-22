//! Dequant matvec and tile-matmul dispatch: lane and tile geometry, kernel
//! choice per tensor format, and the batched matvec entry points.

use super::*;

/// Parallelize the input dimension of a dense projection when the prompt
/// fits in two 32-row tiles and the unsplit grid has at most 128 groups.
/// Each partial dot covers at least 1024 input channels. Restrict this to
/// dense layers: regrouping sums near a router tie can change the expert.
pub(super) struct SplitK {
    projection: ComputePipelineState,
    reduction: ComputePipelineState,
    parts: usize,
    rows: usize,
    columns: usize,
}

impl SplitK {
    fn parts(rows: usize, inputs: usize, columns: usize) -> Option<usize> {
        if !(17..=64).contains(&rows)
            || inputs < 4096
            || inputs % 256 != 0
            || columns < 4
            || columns % 4 != 0
        {
            return None;
        }
        // With one row tile even a wide projection can leave the GPU
        // underoccupied. A second row tile doubles the available work.
        let tiles = rows.div_ceil(32);
        if columns.div_ceil(64) > 128 / tiles {
            return None;
        }
        let parts = if inputs >= 8192 { 8 } else { 4 };
        Some(parts / tiles)
    }

    pub(super) fn new(
        gpu: &mut Gpu,
        ty: GgmlType,
        rows: usize,
        inputs: usize,
        columns: usize,
    ) -> Option<Self> {
        let parts = Self::parts(rows, inputs, columns)?;
        if !mm_ll() || !mm_pipe() || mm_k64() {
            return None;
        }
        let kernel = match ty {
            GgmlType::Q4K => "dense_split_q4_k",
            GgmlType::Q5K => "dense_split_q5_k",
            GgmlType::Q2K => "dense_split_q2_k",
            GgmlType::Q3K => "dense_split_q3_k",
            GgmlType::Iq4Nl => "dense_split_iq4_nl",
            GgmlType::Q6K => "dense_split_q6_k",
            _ => return None,
        };
        Some(Self {
            projection: gpu.pipeline(kernel, 1, 1)?.to_owned(),
            reduction: gpu.pipeline("dense_sum_parts", 1, 1)?.to_owned(),
            parts,
            rows,
            columns,
        })
    }

    /// The first slice occupies the usual output range.
    pub(super) fn extra_elements(&self) -> usize {
        (self.parts - 1) * self.rows * self.columns
    }

    /// Bindings 0..=6 match the ordinary dense matmul. The consumer's
    /// existing output barrier follows the second dispatch.
    pub(super) fn dispatch(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        y: &Buffer,
        byte_offset: u64,
    ) {
        enc.set_compute_pipeline_state(&self.projection);
        enc.dispatch_thread_groups(
            MTLSize::new(
                self.columns.div_ceil(64) as u64,
                self.rows.div_ceil(32) as u64,
                self.parts as u64,
            ),
            MTLSize::new(128, 1, 1),
        );
        enc.memory_barrier_with_resources(&[y]);
        enc.set_compute_pipeline_state(&self.reduction);
        let stride = (self.rows * self.columns / 4) as u32;
        let parts = self.parts as u32;
        enc.set_buffer(0, Some(y), byte_offset);
        enc.set_bytes(1, 4, (&stride as *const u32).cast());
        enc.set_bytes(2, 4, (&parts as *const u32).cast());
        enc.dispatch_thread_groups(
            MTLSize::new((stride as u64).div_ceil(128), 1, 1),
            MTLSize::new(128, 1, 1),
        );
    }
}

/// How many lanes cooperate on one output row, given how many quant blocks
/// that row holds. The lanes each take whole blocks, so more lanes than
/// blocks is pure waste; fewer means a lane walks several blocks, which is
/// fine. Rounded up to a power of two so the shuffle reduction stays inside
/// its lane group, and capped at the SIMD width.
pub(super) fn lanes_per_row(ty: GgmlType, n_in: usize) -> usize {
    let p = crate::runtime::get();
    // The llama-structure q2_k kernel has a fixed geometry: 8 threads per
    // output row (one 32-lane SIMD group per 4 rows), independent of the
    // block count. The old kernel also runs correctly at LPR 8, so the tile
    // fallbacks in pipeline_ex need no geometry special-casing.
    if ty == GgmlType::Q2K && q2_mv() && !p.q2_ilv {
        // 32 / NR0 threads per row; NR0=4 (LPR=8, llama's default) wins across
        // 235B gate [1536x4096]x8 (+9%), down-sw [4096x1536]x8 (+108%), and
        // dense [4096x4096] (+180%) once float4 + packed_uint2 vector loads
        // land. Sweepable via ALLPAKA_Q2_NR0 ∈ {1,2,4}.
        return 32 / p.q2_nr0;
    }
    // Q3 computes two independent row pairs per SIMD group. Each pair
    // consumes two superblocks per iteration using 16 lanes.
    if ty == GgmlType::Q3K && q3_mv() {
        return 8;
    }
    // The remaining kernels use NR0 = 32 / LPR rows per SIMD group.
    if ty == GgmlType::Q4K && q4_mv() {
        return 32 / p.q4_nr0;
    }
    if ty == GgmlType::Q5K && q5_mv() {
        return 32 / p.q5_nr0;
    }
    if ty == GgmlType::Q6K && q6_mv() {
        return 16;
    }
    if ty == GgmlType::Q8_0 && q8_mv() {
        return 32 / q8_nr0();
    }
    let be = ty.block_elements().unwrap_or(32) as usize;
    let blocks = (n_in / be.max(1)).max(1);
    let mut base = blocks.next_power_of_two().min(32);
    // With 44 blocks in a 1408-wide expert row, a half SIMD group
    // can process the next output while the last iteration drains.
    if matches!(ty, GgmlType::Iq4Nl | GgmlType::Q5_0) && blocks >= 16 {
        base = 16;
    }
    // The interleaved q2_k variant owns TWO blocks per lane at half the
    // lanes; the pipeline swap happens in the kernel-name maps below.
    if ty == GgmlType::Q2K && p.q2_ilv && base >= 2 {
        base /= 2;
    }
    // Sweep knob: fewer lanes per row means more rows per SIMD group and
    // more quant blocks in flight per lane - the occupancy-vs-ILP tradeoff
    // the ffn microbench measures. Power of two, so the shuffle reduction
    // stays intact.
    (base / p.lpr_div).max(1)
}

/// Threadgroup size for matvec dispatch. Default 128; sweep with
/// `ALLPAKA_MV_TG` ∈ {64,128,256} (geometry only — NR0 stays 2).
pub(super) fn mv_tg() -> u64 {
    crate::runtime::get().mv_tg
}

/// Llama-style `mul_mv_id` grid for INDEXED decode matvecs (`grid.z = slots`).
/// Default ON. `ALLPAKA_MV_ID=0` restores flat `n_out * slots` 1D packing.
pub(super) fn mv_id_grid() -> bool {
    crate::runtime::get().mv_id_grid
}

/// Dispatch geometry for a matvec pipeline (LPR × rows, TG via `mv_tg`).
pub(super) fn dispatch_mv(
    enc: &metal::ComputeCommandEncoderRef,
    ty: GgmlType,
    n_in: usize,
    n_rows: usize,
) {
    dispatch_mv_tg(enc, ty, n_in, n_rows, mv_tg());
}

pub(super) fn dispatch_mv_tg(
    enc: &metal::ComputeCommandEncoderRef,
    ty: GgmlType,
    n_in: usize,
    n_rows: usize,
    tg: u64,
) {
    let lpr = lanes_per_row(ty, n_in) as u64;
    enc.dispatch_thread_groups(
        MTLSize::new((n_rows as u64 * lpr).div_ceil(tg), 1, 1),
        MTLSize::new(tg, 1, 1),
    );
}

/// A flat SIMD group must stay within a single expert. Q3_K splits
/// the group into independent two-row halves. Keep the same fallback
/// when a matrix may later be used in a dual gate/up dispatch.
pub(super) fn indexed_kernel(
    kernel: &'static str,
    lpr: usize,
    n_out: usize,
    ordered: bool,
) -> &'static str {
    let rows = 32 / lpr;
    match kernel {
        "matvec_q2_k_mv" if n_out % rows != 0 => "matvec_q2_k",
        "matvec_q3_k_mv" if n_out % 2 != 0 => "matvec_q3_k",
        "matvec_q4_k_mv" if n_out % rows != 0 => "matvec_q4_k",
        "matvec_q5_k_mv" if n_out % rows != 0 => "matvec_q5_k",
        "matvec_q6_k_mv" if n_out % 2 != 0 => "matvec_q6_k",
        "matvec_q8_0_mv" if n_out % rows != 0 => "matvec_q8_0",
        "matvec_q4_k_mv" if ordered => "matvec_expert_q4_k_mv",
        "matvec_q6_k_mv" if ordered => "matvec_expert_q6_k_mv",
        k => k,
    }
}

/// Indexed MoE matvec: either llama `mul_mv_id` (`z = slots`) or flat 1D.
pub(super) fn dispatch_mv_indexed(
    enc: &metal::ComputeCommandEncoderRef,
    mat: &MatRef,
    n_in: usize,
    n_out: usize,
    slots: usize,
) {
    // Match the resolved pipeline, including odd-sized expert matrices
    // that required a flat fallback despite the global matvec preference.
    let ty = mat.ty;
    let uses_mv = mat.kernel.ends_with("_mv");
    if mv_id_grid() && uses_mv {
        let lpr = lanes_per_row(ty, n_in) as u64;
        let tg = mv_tg();
        enc.dispatch_thread_groups(
            MTLSize::new((n_out as u64 * lpr).div_ceil(tg), 1, slots as u64),
            MTLSize::new(tg, 1, 1),
        );
    } else {
        dispatch_mv(enc, ty, n_in, n_out * slots);
    }
}

/// Batch size from which the tile-matmul kernels beat the tiled matvecs.
/// Below this the [32 x 32] output tile is mostly padding and the matvec
/// path's exact tiles waste nothing.
pub(super) const MM_MIN_M: usize = 16;

/// Small Q8_0 grids need more independent groups than a 64x32 tile
/// provides. Four SIMD groups each produce 16 columns in registers.
/// At hidden widths up to 1024, keep that parallelism through five
/// 32-row tiles for the FFN and output projections.
fn q8_tile_height(m: usize, hidden: usize) -> Option<usize> {
    match m {
        17..=24 => Some(8),
        25..=64 => Some(16),
        65..=160 if hidden <= 1024 => Some(16),
        _ => None,
    }
}

pub(super) fn q8_register_rows(ty: GgmlType, m: usize, hidden: usize) -> Option<usize> {
    if ty != GgmlType::Q8_0 || !mm_ll() || !mm_pipe() || mm_k64() {
        return None;
    }
    q8_tile_height(m, hidden)
}

/// (Kernel name, output columns per group, prompt rows per group).
pub(super) fn mm_kernel_for(
    ty: GgmlType,
    m: usize,
    hidden: usize,
) -> Option<(&'static str, usize, usize)> {
    if let Some(rows) = q8_register_rows(ty, m, hidden) {
        return Some(("mm_register_q8_0", 64, rows));
    }
    #[derive(Clone, Copy, PartialEq)]
    enum Shape {
        Base,
        Tall,
        Wide,
    }
    let p = crate::runtime::get();
    let forced = if p.mm64 {
        Some(Shape::Tall)
    } else if p.mm_bn64 {
        Some(Shape::Wide)
    } else if p.mm_bn32 {
        Some(Shape::Base)
    } else {
        None
    };
    // 32x32 unconditionally: both alternatives MEASURED WORSE on this GPU,
    // even where their theory was strongest. Tall (64x32) lost 9% outright;
    // wide (64 columns) lost 6% forced everywhere AND ~3% when selected
    // per-m for the dense m=256 projections only - with concurrent encoders
    // the device is occupancy-bound, and fewer threadgroups hurt more than
    // halved weight re-reads help. The env pins stay for re-sweeping on
    // other hardware.
    // The llama.cpp-structure mm port (simdgroup MMA over half-staged
    // operands, 64x32 tile): `ALLPAKA_MM_LL=1` routes every quant format to
    // it; F32 (router only) keeps the old kernel.
    if mm_ll() {
        let k64 = mm_k64();
        let name = match (ty, k64) {
            (GgmlType::Q8_0, false) => {
                // The pipelined K-loop measured +9-11% over mmll_q8_0 on the
                // 35B forms (wqkv/zgate/ssm_out); ALLPAKA_MM_PIPE=0 reverts.
                if mm_pipe() {
                    "mmllp_q8_0"
                } else {
                    "mmll_q8_0"
                }
            }
            // Plain (non-indexed) Q5_0 mm: GLM shared / dense projections that
            // are not expert-indexed. Indexed MoE already had mmll_id_q5_0.
            (GgmlType::Q5_0, false) if mm_pipe() => "mmllp_q5_0",
            (GgmlType::Q5_0, false) => "mmll_q5_0",
            (GgmlType::Iq4Nl, false) if mm_pipe() => "mmllp_iq4_nl",
            (GgmlType::Iq4Nl, false) => "mmll_iq4_nl",
            (GgmlType::Q2K, false) => {
                if mm_pipe() {
                    "mmllp_q2_k"
                } else {
                    "mmll_q2_k"
                }
            }
            (GgmlType::Q3K, false) => {
                if mm_pipe() {
                    "mmllp_q3_k"
                } else {
                    "mmll_q3_k"
                }
            }
            (GgmlType::Q4K, false) => {
                // Software-pipelined double-buffer K-loop: mmbench on the
                // 30B forms measured 12.4 vs 11.4 TFLOPS loop and 8.9 vs
                // 8.0 one-shot against mmll_q4_k. `ALLPAKA_MM_PIPE=0`
                // reverts.
                if mm_pipe() {
                    "mmllp_q4_k"
                } else {
                    "mmll_q4_k"
                }
            }
            (GgmlType::Q5K, false) => {
                if mm_pipe() {
                    "mmllp_q5_k"
                } else {
                    "mmll_q5_k"
                }
            }
            (GgmlType::Q6K, false) => {
                // The 8B dense keeps attn_v + ffn_down on Q6_K for half its
                // layers (and the output head); the pipe halves the barrier
                // count on its 12288-long K loop. `ALLPAKA_MM_PIPE=0` reverts.
                if mm_pipe() {
                    if debug_qkv() {
                        eprintln!("debug-qkv: mmllp_q6_k selected");
                    }
                    "mmllp_q6_k"
                } else {
                    "mmll_q6_k"
                }
            }
            (GgmlType::Q8_0, true) => "mm64ll_q8_0",
            (GgmlType::Q5_0, true) => "mm64ll_q5_0",
            (GgmlType::Iq4Nl, true) => "mm64ll_iq4_nl",
            (GgmlType::Q2K, true) => "mm64ll_q2_k",
            (GgmlType::Q3K, true) => "mm64ll_q3_k",
            (GgmlType::Q4K, true) => "mm64ll_q4_k",
            (GgmlType::Q5K, true) => "mm64ll_q5_k",
            (GgmlType::Q6K, true) => "mm64ll_q6_k",
            // The router: f32 weights staged to half like everything else.
            // Top-8 expert selection tolerates the rounding; the f32_router
            // parity test and verify are the arbiters. Own kill switch for
            // clean A/B: ALLPAKA_MM_LL_F32=0.
            (GgmlType::F32, _) => {
                if p.mm_ll_f32 {
                    "mmll_f32"
                } else {
                    return Some(("matmul_f32", 32, 32));
                }
            }
            _ => return None,
        };
        return Some((name, 64, 32));
    }
    let shape = forced.unwrap_or(Shape::Base);
    let name = match (ty, shape) {
        (GgmlType::Q8_0, Shape::Base) => "matmul_q8_0",
        (GgmlType::Q2K, Shape::Base) => "matmul_q2_k",
        (GgmlType::Q3K, Shape::Base) => "matmul_q3_k",
        (GgmlType::Q4K, Shape::Base) => "matmul_q4_k",
        (GgmlType::Q5K, Shape::Base) => "matmul_q5_k",
        (GgmlType::Q6K, Shape::Base) => "matmul_q6_k",
        (GgmlType::F32, Shape::Base) => "matmul_f32",
        (GgmlType::Q8_0, Shape::Tall) => "matmul64_q8_0",
        (GgmlType::Q2K, Shape::Tall) => "matmul64_q2_k",
        (GgmlType::Q3K, Shape::Tall) => "matmul64_q3_k",
        (GgmlType::Q4K, Shape::Tall) => "matmul64_q4_k",
        (GgmlType::Q5K, Shape::Tall) => "matmul64_q5_k",
        (GgmlType::Q6K, Shape::Tall) => "matmul64_q6_k",
        (GgmlType::F32, Shape::Tall) => "matmul64_f32",
        (GgmlType::Q8_0, Shape::Wide) => "matmulw_q8_0",
        (GgmlType::Q2K, Shape::Wide) => "matmulw_q2_k",
        (GgmlType::Q3K, Shape::Wide) => "matmulw_q3_k",
        (GgmlType::Q4K, Shape::Wide) => "matmulw_q4_k",
        (GgmlType::Q5K, Shape::Wide) => "matmulw_q5_k",
        (GgmlType::Q6K, Shape::Wide) => "matmulw_q6_k",
        (GgmlType::F32, Shape::Wide) => "matmulw_f32",
        _ => return None,
    };
    let (bm, bn) = match shape {
        Shape::Base => (32, 32),
        Shape::Tall => (64, 32),
        Shape::Wide => (32, 64),
    };
    Some((name, bm, bn))
}

#[repr(C)]
pub(super) struct MmQkvArgs {
    pub(super) n_in: u32,
    pub(super) n_q: u32,
    pub(super) n_k: u32,
    pub(super) n_v: u32,
    pub(super) wq_off: u64,
    pub(super) wk_off: u64,
    pub(super) wv_off: u64,
    pub(super) q_off: u64,
    pub(super) k_off: u64,
    pub(super) v_off: u64,
    pub(super) m: u32,
    pub(super) pad: u32,
}

/// Fused QKV (or dual wqkv + zgate) prefill kernel when projections share the
/// same quantized format and their output widths are multiples of 64.
pub(super) fn mm_qkv_kernel_for(
    ty: GgmlType,
    m: usize,
    hidden: usize,
) -> Option<(&'static str, u64)> {
    if !mm_ll() || mm_k64() || crate::runtime::get().no_fused_qkv {
        return None;
    }
    if let Some(rows) = q8_register_rows(ty, m, hidden) {
        // The combined Q/K/V grid already spans all three projections.
        // Beyond 64 rows a single stage reuses weights across more tokens.
        if m > 64 {
            return Some(("mmll_qkv_q8_0", 32));
        }
        return Some(("mm_register_qkv_q8_0", rows as u64));
    }
    let name = match ty {
        GgmlType::Q8_0 => {
            if mm_pipe() {
                "mmllp_qkv_q8_0"
            } else {
                "mmll_qkv_q8_0"
            }
        }
        GgmlType::Q5_0 => "mmll_qkv_q5_0",
        GgmlType::Iq4Nl => "mmll_qkv_iq4_nl",
        GgmlType::Q2K => {
            if mm_pipe() {
                "mmllp_qkv_q2_k"
            } else {
                "mmll_qkv_q2_k"
            }
        }
        GgmlType::Q3K => {
            if mm_pipe() {
                "mmllp_qkv_q3_k"
            } else {
                "mmll_qkv_q3_k"
            }
        }
        GgmlType::Q4K => {
            if mm_pipe() {
                "mmllp_qkv_q4_k"
            } else {
                "mmll_qkv_q4_k"
            }
        }
        GgmlType::Q5K => {
            if mm_pipe() {
                "mmllp_qkv_q5_k"
            } else {
                "mmll_qkv_q5_k"
            }
        }
        GgmlType::Q6K => {
            if mm_pipe() {
                "mmllp_qkv_q6_k"
            } else {
                "mmll_qkv_q6_k"
            }
        }
        _ => return None,
    };
    Some((name, 32))
}

/// The compiled TILE specialisations, largest last. A batch is split into
/// tiles from this set, so every dispatch covers exactly the rows it claims.
pub(super) const TILES: &[usize] = &[1, 2, 4, 8];

/// Split `m` rows into `(start, tile)` dispatches, taking the largest
/// available tile first. Exact by construction: the tiles are powers of two
/// down to 1, so the remainder is always coverable and no dispatch ever
/// touches a row past `m`.
pub(super) fn tiles_for(m: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0;
    while start < m {
        let left = m - start;
        let tile = TILES
            .iter()
            .rev()
            .copied()
            .find(|&t| t <= left)
            .expect("TILES contains 1");
        out.push((start, tile));
        start += tile;
    }
    out
}

/// Run one matvec on the GPU. Returns None to mean "do it on the CPU".
pub fn matvec(ty: GgmlType, w: &[u8], n_in: usize, n_out: usize, x: &[f32]) -> Option<Vec<f32>> {
    matvec_batch(&[MatvecReq {
        ty,
        w,
        n_in,
        n_out,
        x,
        m: 1,
    }])
    .map(|mut v| v.pop().unwrap())
}

/// Run several independent matvecs as ONE command buffer with ONE wait.
///
/// This is where the GPU path earns its keep. Decode issues over a thousand
/// small matvecs per token, and a synchronous wait per dispatch costs more
/// than the arithmetic; batching the independent ones (q/k/v together, all
/// experts' gate+up together) collapses those waits to a handful per layer.
///
/// All-or-nothing: if any request has no kernel or foreign bytes, the whole
/// batch declines and the caller runs it on the CPU.
pub fn matvec_batch(reqs: &[MatvecReq]) -> Option<Vec<Vec<f32>>> {
    matvec_batch_inner(reqs, None)
}

pub fn matvec_shared(
    ty: GgmlType,
    w: &[u8],
    n_in: usize,
    n_out: usize,
    x: &SharedVector,
    offset: usize,
    m: usize,
) -> Option<Vec<f32>> {
    // Kernels use float4 loads. The staging path realigns arbitrary CPU
    // slices, but a direct binding must already satisfy that alignment.
    if offset % 4 != 0 || n_in % 4 != 0 || m == 0 {
        return None;
    }
    let end = offset.checked_add(m.checked_mul(n_in)?)?;
    let values = x.get(offset..end)?;
    let out = matvec_batch_inner(
        &[MatvecReq {
            ty,
            w,
            n_in,
            n_out,
            x: values,
            m,
        }],
        Some((x.buf.as_ref()?, offset.checked_mul(4)?)),
    )?
    .pop()?;
    SHARED_PROJECTION_BYTES.fetch_add((values.len() * 4) as u64, Ordering::Relaxed);
    Some(out)
}

/// The prompt encoder and standalone projections must agree on the
/// reduction order even when attention runs on the CPU.
#[derive(Clone, Copy)]
pub(super) struct ProjectionTile {
    pub(super) kernel: &'static str,
    columns: usize,
    rows: usize,
    threads: u64,
}

/// When extending a cache use the same FP32 scales as token-by-token
/// decoding. Fresh prompts match the batched prefill dequantization.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RowMode {
    Prompt,
    Direct,
    Verify,
}

thread_local! {
    static PROMPT_ROWS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Match the short command buffer's scale precision when the model
/// falls back to individual projections, including CPU attention. A
/// nested call and unwinding both restore the caller's precision.
pub fn prompt_projection_scope(pos: usize, rows: usize) -> impl Drop {
    struct Restore(bool, std::marker::PhantomData<std::rc::Rc<()>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PROMPT_ROWS.set(self.0);
        }
    }
    let active = pos == 0 && (3..=BatchHead::Last.max_rows()).contains(&rows);
    Restore(PROMPT_ROWS.replace(active), std::marker::PhantomData)
}

impl ProjectionTile {
    pub(super) fn short(
        ty: GgmlType,
        n_in: usize,
        m: usize,
        gate: bool,
        mode: RowMode,
    ) -> Option<Self> {
        if mode == RowMode::Verify {
            return None;
        }
        if !gate
            && m == 2
            && mode == RowMode::Prompt
            && ty == GgmlType::Q5_0
            && n_in != 0
            && n_in % 128 == 0
        {
            return Some(Self {
                kernel: "short_pair_q5_0",
                columns: if n_in % 256 == 0 { 8 } else { 16 },
                rows: 2,
                threads: 128,
            });
        }
        if ty == GgmlType::Q8_0 && (2..=8).contains(&m) && n_in > 0 && n_in % 32 == 0 {
            let kernel = if gate {
                "short_q8_block_swiglu"
            } else {
                "short_q8_block"
            };
            return Some(Self::q8_block(kernel, if gate { 8 } else { 16 }));
        }
        if m == 2 && !gate && n_in != 0 && n_in % 256 == 0 {
            return match ty {
                GgmlType::Q4K if q4_mv() => Some(Self {
                    kernel: "short_pair_q4_k",
                    columns: 8,
                    rows: 1,
                    threads: 128,
                }),
                GgmlType::Q5K => Some(Self::short_tile("short_mm_q5_k", 16)),
                GgmlType::Q6K => Some(Self::short_tile("short_mm_q6_k", 16)),
                _ => None,
            };
        }
        if !(3..=BatchHead::Last.max_rows()).contains(&m) || n_in == 0 {
            return None;
        }
        // For one activation tile, reuse its registers for a second
        // gate/up pair. Smaller K benefits more from the wider grid.
        if mode == RowMode::Prompt
            && gate
            && ty == GgmlType::Q4K
            && m <= 8
            && n_in >= 3072
            && n_in % 256 == 0
        {
            return Some(Self::short_tile("short_gate_up_q4_k_wide", 16));
        }
        let kernel = match (ty, gate) {
            (GgmlType::Q4K, false) if n_in % 256 == 0 => Some(if mode == RowMode::Prompt {
                "short_mm_q4_k_prompt"
            } else {
                "short_mm_q4_k"
            }),
            (GgmlType::Q5K, false) if n_in % 256 == 0 => Some("short_mm_q5_k"),
            (GgmlType::Q6K, false) if n_in % 256 == 0 => Some("short_mm_q6_k"),
            (GgmlType::Iq4Nl, false) if n_in % 64 == 0 => Some("short_mm_iq4_nl"),
            (GgmlType::Q5_0, false) if n_in % 64 == 0 => Some("short_mm_q5_0"),
            (GgmlType::Q2K, false) if n_in % 256 == 0 => Some("short_mm_q2_k"),
            (GgmlType::Q3K, false) if n_in % 256 == 0 => Some("short_mm_q3_k"),
            (GgmlType::Q8_0, false) if n_in % 64 == 0 => Some("short_mm_q8_0"),
            (GgmlType::Q4K, true) if n_in % 256 == 0 => Some(if mode == RowMode::Prompt {
                "short_gate_up_q4_k_prompt"
            } else {
                "short_gate_up_q4_k"
            }),
            (GgmlType::Q5K, true) if n_in % 256 == 0 => Some("short_gate_up_q5_k"),
            (GgmlType::Q6K, true) if n_in % 256 == 0 => Some("short_gate_up_q6_k"),
            (GgmlType::Iq4Nl, true) if n_in % 64 == 0 => Some("short_gate_up_iq4_nl"),
            (GgmlType::Q5_0, true) if n_in % 64 == 0 => Some("short_gate_up_q5_0"),
            (GgmlType::Q2K, true) if n_in % 256 == 0 => Some("short_gate_up_q2_k"),
            (GgmlType::Q3K, true) if n_in % 256 == 0 => Some("short_gate_up_q3_k"),
            (GgmlType::Q8_0, true) if n_in % 64 == 0 => Some("short_gate_up_q8_0"),
            _ => None,
        }?;
        Some(Self::short_tile(kernel, if gate { 8 } else { 16 }))
    }

    pub(super) fn geglu(ty: GgmlType, n_in: usize, rows: usize, mode: RowMode) -> Option<Self> {
        if mode == RowMode::Verify {
            return None;
        }
        if rows == 2
            && mode == RowMode::Prompt
            && ty == GgmlType::Q5_0
            && n_in != 0
            && n_in % 128 == 0
        {
            return Some(Self {
                kernel: "short_pair_geglu_q5_0",
                columns: if n_in % 256 == 0 { 8 } else { 16 },
                rows: 2,
                threads: 128,
            });
        }
        if ty == GgmlType::Q8_0 && (2..=8).contains(&rows) && n_in > 0 && n_in % 32 == 0 {
            return Some(Self::q8_block("short_q8_block_geglu", 8));
        }
        if !(3..=BatchHead::Last.max_rows()).contains(&rows) || n_in == 0 {
            return None;
        }
        let kernel = match ty {
            GgmlType::Q5_0 if n_in % 64 == 0 => "short_geglu_q5_0",
            GgmlType::Q4K if n_in % 256 == 0 => {
                if mode == RowMode::Prompt {
                    "short_geglu_q4_k_prompt"
                } else {
                    "short_geglu_q4_k"
                }
            }
            GgmlType::Q6K if n_in % 256 == 0 => "short_geglu_q6_k",
            GgmlType::Q8_0 if n_in % 64 == 0 => "short_geglu_q8_0",
            _ => return None,
        };
        let mut tile = Self::short_tile(kernel, 8);
        // Eight SIMD groups fold the wide Q5_0 gate/up in K order.
        if ty == GgmlType::Q5_0 {
            tile.threads = 256;
        }
        Some(tile)
    }

    pub(super) fn router(n_in: usize, rows: usize) -> Option<Self> {
        (n_in > 0 && n_in % 64 == 0 && (6..=BatchHead::Last.max_rows()).contains(&rows))
            .then(|| Self::short_tile("short_mm_f32", 16))
    }

    fn q8_block(kernel: &'static str, columns: usize) -> Self {
        Self {
            kernel,
            columns,
            rows: 8,
            threads: 512,
        }
    }

    fn short_tile(kernel: &'static str, columns: usize) -> Self {
        Self {
            kernel,
            columns,
            rows: 16,
            threads: 512,
        }
    }

    pub(super) fn for_batch(ty: GgmlType, n_in: usize, m: usize) -> Option<Self> {
        let mode = if PROMPT_ROWS.get() {
            RowMode::Prompt
        } else {
            RowMode::Direct
        };
        if let Some(tile) = Self::short(ty, n_in, m, false, mode) {
            return Some(tile);
        }
        if m < MM_MIN_M {
            return None;
        }
        let (kernel, columns, rows) = mm_kernel_for(ty, m, n_in)?;
        Some(Self {
            kernel,
            columns,
            rows,
            threads: 128,
        })
    }

    pub(super) fn dispatch(self, enc: &metal::ComputeCommandEncoderRef, n_out: usize, m: usize) {
        enc.set_bytes(6, 4, &(m as u32) as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(
                n_out.div_ceil(self.columns) as u64,
                m.div_ceil(self.rows) as u64,
                1,
            ),
            MTLSize::new(self.threads, 1, 1),
        );
    }
}

pub(super) fn matvec_batch_inner(
    reqs: &[MatvecReq],
    shared: Option<(&Buffer, usize)>,
) -> Option<Vec<Vec<f32>>> {
    if reqs.is_empty() {
        return Some(Vec::new());
    }
    let mut gpu = lock_gpu()?;

    // Validate everything up front: all-or-nothing keeps CPU/GPU results
    // from interleaving within one logical operation.
    let mut kernels = Vec::with_capacity(reqs.len());
    for r in reqs {
        // A format needs a matvec kernel below the mm threshold, an mm
        // kernel above it. F32 has only the latter: it exists for the MoE
        // router, whose prefill batches are large and whose decode matvec is
        // a rounding error on the CPU.
        let kernel = match r.ty {
            GgmlType::Q5_0 => Some("matvec_q5_0"),
            GgmlType::Iq4Nl => Some("matvec_iq4_nl"),
            GgmlType::Q8_0 => Some(q8_kernel()),
            GgmlType::Q2K => Some(q2_kernel()),
            GgmlType::Q3K => Some(q3_kernel()),
            GgmlType::Q4K => Some(q4_kernel()),
            GgmlType::Q5K => Some(q5_kernel()),
            GgmlType::Q6K => Some(q6_kernel()),
            _ => None,
        };
        let tile = ProjectionTile::for_batch(r.ty, r.n_in, r.m);
        if kernel.is_none() && tile.is_none() {
            return None;
        }
        if r.x.len() != r.m * r.n_in {
            return None;
        }
        let addr = r.w.as_ptr() as usize;
        // Not inside any attached mapping (e.g. a test matrix on the heap)
        // sends the whole batch to the CPU.
        let chunk = gpu.chunk_for(addr, r.w.len())?;
        kernels.push((kernel, chunk, (addr - gpu.chunks[chunk].start) as u64, tile));
    }

    // Bump-plan every dispatch's arena slices up front, then grow the arenas
    // once. Offsets are 256-aligned, which satisfies setBuffer:offset:.
    struct Slot {
        ri: usize,
        start_row: usize,
        rows: usize,
        x_off: usize,
        y_off: usize,
        /// Route this slot to the tile-matmul kernel instead of the matvec.
        tile: Option<ProjectionTile>,
    }
    let align = |n: usize| (n + 255) & !255;
    let mut x_need = 0usize;
    let mut y_need = 0usize;
    let mut slots = Vec::new();
    for (ri, r) in reqs.iter().enumerate() {
        // Supported batches go whole to a tiled kernel. Split the rest into
        // matvec dispatches, each running the tile specialisation that
        // matches its row count exactly.
        if let Some(tile) = kernels[ri].3 {
            slots.push(Slot {
                ri,
                start_row: 0,
                rows: r.m,
                x_off: x_need,
                y_off: y_need,
                tile: Some(tile),
            });
            x_need += align(r.m * r.n_in * 4);
            y_need += align(r.m * r.n_out * 4);
            continue;
        }
        for (start_row, rows) in tiles_for(r.m) {
            slots.push(Slot {
                ri,
                start_row,
                rows,
                x_off: x_need,
                y_off: y_need,
                tile: None,
            });
            x_need += align(rows * r.n_in * 4);
            y_need += align(rows * r.n_out * 4);
        }
    }
    gpu.ensure_arenas(x_need, y_need);

    // Specialise every dispatch's pipeline before encoding: the lookup may
    // compile a new variant and needs &mut, while the encoder below holds the
    // rest of `gpu` immutably.
    let mut states = Vec::with_capacity(slots.len());
    for s in &slots {
        if let Some(tile) = s.tile {
            states.push(gpu.pipeline(tile.kernel, 1, 1)?.to_owned());
        } else {
            let lpr = lanes_per_row(reqs[s.ri].ty, reqs[s.ri].n_in);
            states.push(gpu.pipeline(kernels[s.ri].0?, s.rows, lpr)?.to_owned());
        }
    }

    // Stage the activations into the shared arena: the only per-call copy.
    // SAFETY: the bump plan above called `ensure_arenas(x_need, y_need)`, so
    // every slot's `x_off + rows * n_in` bytes fit in the shared arena, which
    // is not reallocated while these copies run under the GPU lock.
    unsafe {
        let xp = gpu.x_arena.contents() as *mut u8;
        for s in &slots {
            if shared.is_some() {
                continue;
            }
            let r = &reqs[s.ri];
            let xs = &r.x[s.start_row * r.n_in..(s.start_row + s.rows) * r.n_in];
            std::ptr::copy_nonoverlapping(xs.as_ptr() as *const u8, xp.add(s.x_off), xs.len() * 4);
        }
    }

    // The autorelease pool matters: command buffers and encoders are
    // autoreleased ObjC objects, and without a pool on this thread they pile
    // up until some outer drain - slow and leaky at 200 calls per token.
    let gpu_failed = std::cell::Cell::new(false);
    let out = objc::rc::autoreleasepool(|| {
        // Encode + wait; see the identical structure in ffn_batch.
        let t_encode = std::time::Instant::now();
        let cmd = gpu.queue.new_command_buffer();
        // Concurrent: the slots read shared weights and disjoint x slices
        // and write disjoint y slices, so they can fill the GPU together. A
        // single expert-sized matvec is ~25k threads - a fraction of the
        // device - and the serial encoder was running them ONE AT A TIME:
        // that, not arithmetic, was the measured ceiling of the decode ffn.
        let enc =
            cmd.compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent);
        for (si, s) in slots.iter().enumerate() {
            let r = &reqs[s.ri];
            let (_, chunk, w_off, _) = &kernels[s.ri];
            enc.set_compute_pipeline_state(&states[si]);
            enc.set_buffer(0, Some(&gpu.chunks[*chunk].buf), 0);
            let (input, input_offset) = shared
                .map_or((&gpu.x_arena, s.x_off), |(buffer, offset)| {
                    (buffer, offset + s.start_row * r.n_in * 4)
                });
            enc.set_buffer(1, Some(input), input_offset as u64);
            enc.set_buffer(2, Some(&gpu.y_arena), s.y_off as u64);
            let n_in32 = r.n_in as u32;
            let n_out32 = r.n_out as u32;
            enc.set_bytes(3, 4, &n_in32 as *const u32 as *const _);
            enc.set_bytes(4, 4, &n_out32 as *const u32 as *const _);
            enc.set_bytes(5, 8, w_off as *const u64 as *const _);

            if let Some(tile) = s.tile {
                tile.dispatch(enc, r.n_out, s.rows);
            } else {
                // One lane group per output row, threadgroups of four SIMD
                // groups (see dispatch_mv).
                dispatch_mv(enc, r.ty, r.n_in, r.n_out);
            }
        }
        enc.end_encoding();
        ENCODE_NS.fetch_add(t_encode.elapsed().as_nanos() as u64, Ordering::Relaxed);

        let t_wait = std::time::Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        note_gpu_times(cmd);
        gpu_failed.set(crate::command::command_failed(cmd));
        WAIT_NS.fetch_add(t_wait.elapsed().as_nanos() as u64, Ordering::Relaxed);
        CALLS.fetch_add(1, Ordering::Relaxed);
        DISPATCHES.fetch_add(slots.len() as u64, Ordering::Relaxed);

        let mut out: Vec<Vec<f32>> = reqs
            .iter()
            .map(|r| Vec::with_capacity(r.m * r.n_out))
            .collect();
        let yp = gpu.y_arena.contents() as *const u8;
        for s in &slots {
            let n = s.rows * reqs[s.ri].n_out;
            let at = out[s.ri].len();
            out[s.ri].resize(at + n, 0.0);
            // SAFETY: the command writing these slots completed and the arena
            // is still locked; `out[s.ri]` was just resized for exactly `n`
            // f32 values and does not overlap the arena allocation.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    yp.add(s.y_off),
                    out[s.ri][at..].as_mut_ptr() as *mut u8,
                    n * 4,
                );
            }
        }
        out
    });
    if gpu_failed.get() {
        return None;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::{indexed_kernel, q8_tile_height, GgmlType, ProjectionTile, RowMode, SplitK};

    #[test]
    fn split_k_budget_counts_both_dimensions() {
        for rows in [17, 24, 32] {
            assert_eq!(SplitK::parts(rows, 5120, 5120), Some(4));
            assert_eq!(SplitK::parts(rows, 17408, 5120), Some(8));
            assert_eq!(SplitK::parts(rows, 8192, 8192), Some(8));
            assert_eq!(SplitK::parts(rows, 8192, 8196), None);
        }
        for rows in [33, 48, 64] {
            assert_eq!(SplitK::parts(rows, 4096, 4096), Some(2));
            assert_eq!(SplitK::parts(rows, 8192, 4096), Some(4));
            assert_eq!(SplitK::parts(rows, 8192, 4100), None);
        }
        for (rows, k, n) in [
            (16, 4096, 5120),
            (65, 4096, 4096),
            (32, 4096, 5119),
            (32, 4097, 5120),
            (32, 4096, 0),
            (32, 3072, 4096),
        ] {
            assert_eq!(SplitK::parts(rows, k, n), None);
        }
    }

    #[test]
    fn prompt_scale_precision_is_scoped_to_the_initial_rows() {
        fn selected() -> &'static str {
            ProjectionTile::for_batch(GgmlType::Q4K, 2048, 5)
                .unwrap()
                .kernel
        }
        assert_eq!(selected(), "short_mm_q4_k");
        {
            let _prompt = super::prompt_projection_scope(0, 5);
            assert_eq!(selected(), "short_mm_q4_k_prompt");
            assert_eq!(
                std::thread::spawn(selected).join().unwrap(),
                "short_mm_q4_k"
            );
            for (pos, rows) in [(12, 5), (0, 1), (0, 17)] {
                let _other = super::prompt_projection_scope(pos, rows);
                assert_eq!(selected(), "short_mm_q4_k");
            }
            assert_eq!(selected(), "short_mm_q4_k_prompt");
        }
        assert_eq!(selected(), "short_mm_q4_k");
        assert_eq!(
            ProjectionTile::geglu(GgmlType::Q4K, 2560, 3, RowMode::Prompt)
                .unwrap()
                .kernel,
            "short_geglu_q4_k_prompt"
        );
        assert_eq!(
            ProjectionTile::geglu(GgmlType::Q4K, 2560, 3, RowMode::Direct)
                .unwrap()
                .kernel,
            "short_geglu_q4_k"
        );
    }

    #[test]
    fn q5_prompt_pairs_have_matching_projection_and_geglu_tiles() {
        let ty = GgmlType::Q5_0;
        for (k, width) in [(640, 16), (768, 8), (1152, 16)] {
            let project = |mode| ProjectionTile::short(ty, k, 2, false, mode);
            let geglu = |mode| ProjectionTile::geglu(ty, k, 2, mode);
            for t in [
                project(RowMode::Prompt).unwrap(),
                geglu(RowMode::Prompt).unwrap(),
            ] {
                assert_eq!((t.columns, t.rows, t.threads), (width, 2, 128));
            }
            for mode in [RowMode::Verify, RowMode::Direct] {
                assert!(project(mode).is_none() && geglu(mode).is_none());
            }
        }
        for k in [0, 96, 224] {
            assert!(ProjectionTile::short(ty, k, 2, false, RowMode::Prompt).is_none());
            assert!(ProjectionTile::geglu(ty, k, 2, RowMode::Prompt).is_none());
        }
        for m in [3, 8, 16] {
            let t = ProjectionTile::geglu(ty, 1152, m, RowMode::Prompt).unwrap();
            assert_eq!(
                (t.kernel, t.columns, t.threads),
                ("short_geglu_q5_0", 8, 256)
            );
        }
    }

    #[test]
    fn short_prompts_and_cache_extensions_select_their_q4_scale_precision() {
        for rows in [3, 8, 9, 16] {
            for gate in [false, true] {
                let select = |mode| ProjectionTile::short(GgmlType::Q4K, 5120, rows, gate, mode);
                let initial = select(RowMode::Prompt).unwrap();
                let direct = select(RowMode::Direct).unwrap();
                if gate && rows <= 8 {
                    assert_eq!(initial.kernel, "short_gate_up_q4_k_wide");
                    assert_eq!(initial.columns, 16);
                    assert_eq!(direct.kernel, "short_gate_up_q4_k");
                } else {
                    assert_eq!(initial.kernel.strip_suffix("_prompt"), Some(direct.kernel));
                    assert_eq!(initial.columns, direct.columns);
                }
                assert_eq!(direct.columns, if gate { 8 } else { 16 });
                assert!(select(RowMode::Verify).is_none());
            }
        }
    }

    #[test]
    fn wide_gate_requires_one_activation_tile_and_a_full_q4_input() {
        for (k, m, width) in [
            (2048, 3, 8),
            (2816, 8, 8),
            (3072, 3, 16),
            (3584, 5, 16),
            (4096, 8, 16),
            (5120, 9, 8),
        ] {
            let tile = ProjectionTile::short(GgmlType::Q4K, k, m, true, RowMode::Prompt).unwrap();
            assert_eq!(tile.columns, width);
        }
        assert!(ProjectionTile::short(GgmlType::Q4K, 3073, 4, true, RowMode::Prompt).is_none());
    }

    #[test]
    fn q8_block_scaling_is_confined_to_one_prompt_tile() {
        for rows in [2, 3, 5, 8] {
            for mode in [RowMode::Prompt, RowMode::Direct] {
                for (gate, name, columns) in [
                    (false, "short_q8_block", 16),
                    (true, "short_q8_block_swiglu", 8),
                ] {
                    let t = ProjectionTile::short(GgmlType::Q8_0, 1056, rows, gate, mode).unwrap();
                    assert_eq!(
                        (t.kernel, t.columns, t.rows, t.threads),
                        (name, columns, 8, 512)
                    );
                }
                let gelu = ProjectionTile::geglu(GgmlType::Q8_0, 1056, rows, mode).unwrap();
                assert_eq!(gelu.kernel, "short_q8_block_geglu");
            }
            assert!(
                ProjectionTile::short(GgmlType::Q8_0, 1024, rows, true, RowMode::Verify).is_none()
            );
            assert!(ProjectionTile::geglu(GgmlType::Q8_0, 1024, rows, RowMode::Verify).is_none());
            for k in [0, 31, 1025] {
                assert!(
                    ProjectionTile::short(GgmlType::Q8_0, k, rows, false, RowMode::Prompt)
                        .is_none()
                );
            }
        }
        for rows in [9, 16] {
            let t =
                ProjectionTile::short(GgmlType::Q8_0, 1024, rows, false, RowMode::Prompt).unwrap();
            assert_eq!((t.kernel, t.rows), ("short_mm_q8_0", 16));
        }
    }

    #[test]
    fn register_tiles_cover_short_and_narrow_q8_projections() {
        for width in [1024, 2048] {
            assert_eq!(q8_tile_height(16, width), None);
            assert_eq!(q8_tile_height(17, width), Some(8));
            assert_eq!(q8_tile_height(24, width), Some(8));
            assert_eq!(q8_tile_height(25, width), Some(16));
            assert_eq!(q8_tile_height(64, width), Some(16));
        }
        for rows in [65, 96, 128, 160] {
            assert_eq!(q8_tile_height(rows, 1024), Some(16));
            assert_eq!(q8_tile_height(rows, 2048), None);
        }
        assert_eq!(q8_tile_height(161, 1024), None);
    }

    #[test]
    fn flat_expert_groups_do_not_span_experts() {
        for (kernel, fallback, lpr) in [
            ("matvec_q2_k_mv", "matvec_q2_k", 8),
            ("matvec_q3_k_mv", "matvec_q3_k", 8),
            ("matvec_q4_k_mv", "matvec_q4_k", 16),
            ("matvec_q5_k_mv", "matvec_q5_k", 8),
            ("matvec_q6_k_mv", "matvec_q6_k", 16),
            ("matvec_q8_0_mv", "matvec_q8_0", 16),
        ] {
            assert_eq!(indexed_kernel(kernel, lpr, 512, false), kernel);
            assert_eq!(indexed_kernel(kernel, lpr, 513, false), fallback);
            assert_eq!(indexed_kernel(kernel, lpr, 513, true), fallback);
        }
        assert_eq!(
            indexed_kernel("matvec_q3_k_mv", 8, 514, false),
            "matvec_q3_k_mv"
        );
        assert_eq!(
            indexed_kernel("matvec_q4_k_mv", 8, 514, true),
            "matvec_q4_k"
        );
        assert_eq!(
            indexed_kernel("matvec_q4_k_mv", 16, 514, true),
            "matvec_expert_q4_k_mv"
        );
        assert_eq!(
            indexed_kernel("matvec_q6_k_mv", 16, 514, true),
            "matvec_expert_q6_k_mv"
        );
    }
}
