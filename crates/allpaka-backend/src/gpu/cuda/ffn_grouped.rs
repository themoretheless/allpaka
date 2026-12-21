//! Device-resident feed-forward projections. The host selects the experts
//! from router logits. Only the compact row map has to travel back.

use super::*;
use crate::gpu::ffn_plan::{ExpertPlan, FfnLayout};

type Matrix<'a> = (GgmlType, &'a [u8]);

/// Resolve each expert slice independently. Its byte offset includes the
/// expert stride even if the full tensor spans multiple weight mappings.
pub(super) fn weight(
    gpu: &CudaGpu,
    (ty, bytes): Matrix<'_>,
    n_in: usize,
    n_out: usize,
    experts: usize,
    id: usize,
) -> Option<DevWeight> {
    let stride = row_bytes(ty, n_in)?.checked_mul(n_out)?;
    if id >= experts || bytes.len() != stride.checked_mul(experts)? || n_in == 0 || n_out == 0 {
        return None;
    }
    let (chunk, off) = resolve_w(gpu, &bytes[id * stride..(id + 1) * stride])?;
    Some(DevWeight {
        ty,
        loc: WeightLoc { chunk, off },
        n_in,
        n_out,
    })
}

fn base(gpu: &CudaGpu, buf: &CudaSlice<f32>) -> u64 {
    let (p, guard) = DevicePtr::device_ptr(buf, &gpu.stream);
    drop(guard);
    p
}

fn projection(
    gpu: &mut CudaGpu,
    w: DevWeight,
    m: usize,
    x_off: usize,
    y_off: usize,
    reuse_x: bool,
) -> Option<u64> {
    if m >= MM_MIN_M && dq_fmt(w.ty).is_some() {
        launch_gemm_dequant(
            gpu,
            &GemmReq {
                w,
                m,
                input: GemmInput::Y(x_off),
                y_off,
                reuse_x,
            },
        )?;
        Some(2)
    } else {
        ggml::prepare_for_cudarc();
        if !reuse_x {
            gpu.invalidate_q8();
        }
        let io = ArenaMatvec {
            y_base: base(gpu, &gpu.y_arena),
            x_off,
            y_off,
            m,
            add: false,
        };
        launch_matvec_y_ptr(gpu, w, io)?;
        Some(1)
    }
}

/// The activation kernels update the gate in place. Synchronize the
/// producer streams by event before handing their products to cudarc.
pub(super) fn activate_pair(
    gpu: &mut CudaGpu,
    gate: usize,
    up: usize,
    len: usize,
    gelu: bool,
) -> Option<()> {
    ggml::prepare_for_cudarc();
    let f = gpu.func_owned(if gelu { "geglu_tanh" } else { "swiglu" })?;
    let n = u32::try_from(len).ok()?;
    let cfg = CudaGpu::cfg_1d(n, 256);
    let (mut gates, ups) = gpu.y_arena.try_split_at_mut(up)?;
    let mut dst = gates.try_slice_mut(gate..gate.checked_add(len)?)?;
    let src = ups.try_slice(0..len)?;
    // SAFETY: the two disjoint ranges each hold len f32 activations.
    unsafe {
        gpu.stream
            .launch_builder_pdl(&f)
            .arg(&mut dst)
            .arg(&src)
            .arg(&n)
            .launch_pdl(cfg)
    }
    .ok()?;
    ggml::mark_cudarc_dirty();
    Some(())
}

struct Expert<'a> {
    weights: [Matrix<'a>; 3],
    hidden: usize,
    ffn: usize,
    count: usize,
}

impl Expert<'_> {
    /// Overwrite exactly this group's input rows with their down projection.
    fn run(
        &self,
        gpu: &mut CudaGpu,
        layout: FfnLayout,
        id: usize,
        start: usize,
        m: usize,
    ) -> Option<u64> {
        let x = start * self.hidden;
        let [gate, up, down] = self.weights;
        let gate = weight(gpu, gate, self.hidden, self.ffn, self.count, id)?;
        let up = weight(gpu, up, self.hidden, self.ffn, self.count, id)?;
        let down = weight(gpu, down, self.ffn, self.hidden, self.count, id)?;
        let mut calls = projection(gpu, gate, m, x, layout.gate, false)?;
        calls += projection(gpu, up, m, x, layout.up, true)?;
        activate_pair(gpu, layout.gate, layout.up, m * self.ffn, false)?;
        calls += projection(gpu, down, m, layout.gate, x, false)?;
        ggml::prepare_for_cudarc();
        Some(calls + 1)
    }
}

fn finish(gpu: &CudaGpu, start: Instant, calls: u64, len: usize) -> Option<Vec<f32>> {
    let enc = start.elapsed().as_nanos() as u64;
    let wait = Instant::now();
    gpu.sync()?;
    note_call(calls, enc, wait.elapsed().as_nanos() as u64);
    if len == 0 {
        return Some(Vec::new());
    }
    gpu.stream.clone_dtoh(&gpu.y_arena.slice(0..len)).ok()
}

pub fn ffn_batch(reqs: &[FfnReq]) -> Option<Vec<Vec<f32>>> {
    if reqs.is_empty() {
        return Some(Vec::new());
    }
    with_gpu(|gpu| {
        let mut out = Vec::with_capacity(reqs.len());
        for r in reqs {
            let len = r.m.checked_mul(r.hidden)?;
            if r.x.len() != len || gpu.pf_capturing {
                return None;
            }
            let layout = FfnLayout::new(len, r.m.checked_mul(r.ffn)?, 0)?;
            let expert = Expert {
                weights: [
                    (r.gate_ty, r.gate_w),
                    (r.up_ty, r.up_w),
                    (r.down_ty, r.down_w),
                ],
                hidden: r.hidden,
                ffn: r.ffn,
                count: 1,
            };
            let start = Instant::now();
            ggml::prepare_for_cudarc();
            gpu.pf_flush_add()?;
            gpu.ensure_arenas(0, layout.len * 4)?;
            gpu.stream
                .memcpy_htod(r.x, &mut gpu.y_arena.slice_mut(..len))
                .ok()?;
            let calls = expert.run(gpu, layout, 0, 0, r.m)?;
            out.push(finish(gpu, start, calls, len)?);
        }
        Some(out)
    })
}

pub fn ffn_batch_grouped(req: &GroupedFfnReq) -> Option<Vec<f32>> {
    if req.relu2 {
        return None;
    }
    if crate::gpu::types::dense_identity(req) {
        return try_dense_ffn_pf(req);
    }
    if req
        .fused
        .as_ref()
        .is_some_and(|c| c.gelu || c.post_norm.is_some())
        || req.hidden == 0
    {
        return None;
    }
    with_gpu(|gpu| {
        if gpu.pf_capturing {
            return None;
        }
        ggml::prepare_for_cudarc();
        let router = gpu.pf_router.take();
        let owned;
        let combine;
        let (groups, tok, fused) = if let Some(route) = &req.route {
            let m = req.fused.as_ref()?.m;
            let n = m.checked_mul(req.n_expert)?;
            if router != Some((m, req.hidden, req.n_expert))
                || !gpu.pf_active
                || m.checked_mul(req.hidden)? > gpu.pf_len
                || n > gpu.y_arena.len()
                || n == 0
                || !req.x.is_empty()
                || route.n_used.checked_mul(m)? != req.total_rows
            {
                return None;
            }
            let logits = gpu.stream.clone_dtoh(&gpu.y_arena.slice(..n)).ok()?;
            owned = route.group(&logits, m, req.n_expert, req.shared.is_some())?;
            combine = GroupedCombine {
                tok_off: &owned.tok_off,
                hit_row: &owned.hit_row,
                hit_w: &owned.hit_w,
                m,
                next_norm: None,
                post_norm: None,
                gelu: false,
            };
            (owned.table.as_slice(), owned.tok.as_slice(), Some(&combine))
        } else {
            (req.groups, req.tok, req.fused.as_ref())
        };
        if tok.len() != req.total_rows {
            return None;
        }
        let m = fused.map_or(req.x.len() / req.hidden, |c| c.m);
        let len = m.checked_mul(req.hidden)?;
        if fused.is_some() && (!gpu.pf_active || gpu.pf_len < len || gpu.pf_x.len() < len) {
            return None;
        }
        let device_input = req.x.is_empty();
        if device_input && (fused.is_none() || gpu.pf_hs.len() < len)
            || !device_input && req.x.len() != len
        {
            return None;
        }
        let plan = ExpertPlan::new(
            req.hidden,
            req.ffn,
            req.n_expert,
            m,
            groups,
            tok,
            req.shared.as_ref().map(|s| s.ffn),
            fused,
        )?;
        let layout = plan.layout;
        let start = Instant::now();
        gpu.pf_flush_add()?;
        let meta = if device_input { 0 } else { len };
        let x_len = meta.checked_add(plan.words.len())?;
        gpu.ensure_arenas(x_len.checked_mul(4)?, layout.len * 4)?;
        // x_arena also holds the prefill RoPE table on a preceding layer.
        gpu.pf_rope_n = 0;
        if !device_input {
            gpu.stream
                .memcpy_htod(req.x, &mut gpu.x_arena.slice_mut(..len))
                .ok()?;
        }
        gpu.stream
            .memcpy_htod(&plan.words, &mut gpu.x_arena.slice_mut(meta..x_len))
            .ok()?;
        let src = if device_input {
            &gpu.pf_hs
        } else {
            &gpu.x_arena
        };
        let x = base(gpu, src);
        let y = base(gpu, &gpu.y_arena);
        let ids = base(gpu, &gpu.x_arena) + (meta * 4) as u64;
        let hidden = req.hidden as u32;
        let rows = plan.rows as u32;
        let cfg = |n: u32| LaunchConfig {
            grid_dim: (hidden.div_ceil(256), n.min(65535), 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let f = gpu.func_owned("gather_rows_f32")?;
        // SAFETY: ExpertPlan checked every source token and destination
        // extent. The indices are the first rows u32 words at ids.
        unsafe {
            gpu.stream
                .launch_builder_pdl(&f)
                .arg(&y)
                .arg(&x)
                .arg(&ids)
                .arg(&rows)
                .arg(&hidden)
                .launch_pdl(cfg(rows))
        }
        .ok()?;
        let expert = Expert {
            weights: [req.gate, req.up, req.down],
            hidden: req.hidden,
            ffn: req.ffn,
            count: req.n_expert,
        };
        let mut calls = 1;
        for &[id, first, count] in groups {
            calls += expert.run(gpu, layout, id as usize, first as usize, count as usize)?;
        }
        let mut shared_gate = 0u64;
        if let Some(sh) = &req.shared {
            if let Some(mat) = sh.gate_out {
                let w = weight(gpu, mat, req.hidden, 1, 1, 0)?;
                calls += projection(gpu, w, m, tok.len() * req.hidden, layout.logits, false)?;
                shared_gate = y + (layout.logits * 4) as u64;
            }
            let shared = Expert {
                weights: [sh.gate, sh.up, sh.down],
                hidden: req.hidden,
                ffn: sh.ffn,
                count: 1,
            };
            calls += shared.run(gpu, layout, 0, tok.len(), m)?;
        }
        if fused.is_some() {
            let offsets = ids + (plan.rows * 4) as u64;
            let hit_row = ids + (plan.hit_row * 4) as u64;
            let hit_w = ids + (plan.hit_w * 4) as u64;
            let routed = tok.len() as u32;
            let f = gpu.func_owned("moe_combine_csr")?;
            let mut residual = gpu.pf_x.slice_mut(..len);
            // SAFETY: the checked CSR covers m rows. All hit indices are
            // in y[..rows*hidden]. A nonnull gate has m shared logits.
            unsafe {
                gpu.stream
                    .launch_builder_pdl(&f)
                    .arg(&mut residual)
                    .arg(&y)
                    .arg(&offsets)
                    .arg(&hit_row)
                    .arg(&hit_w)
                    .arg(&(m as u32))
                    .arg(&hidden)
                    .arg(&shared_gate)
                    .arg(&routed)
                    .launch_pdl(cfg(m as u32))
            }
            .ok()?;
            finish(gpu, start, calls + 1, 0)
        } else {
            finish(gpu, start, calls, plan.rows * req.hidden)
        }
    })
}
