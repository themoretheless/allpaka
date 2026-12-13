//! Short prompt prefill and speculative verification in one Metal pass.

use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProjectionKind {
    Linear,
    GateUp,
    GeGlu,
    SwigluDown,
}

/// A short projection covers 16 columns per group. The fused gate/up
/// kernels produce 8 or 16 products depending on the tile. Verification
/// keeps the per-row matvec reduction for near ties between draft tokens.
struct RowProjection {
    state: ComputePipelineState,
    dispatch: RowDispatch,
}

enum RowDispatch {
    Tile(ProjectionTile),
    Matvec,
    Grid(usize),
}

struct DenseRows {
    gate: RowProjection,
    up: Option<RowProjection>,
    down: RowProjection,
    activation: DenseActivation,
}

/// Sharing weights in a matrix tile changes the order of accumulation.
/// Reuse the generation kernel for each verification token across
/// independent grid rows, including the specialized Q6_K FFN dot.
fn decode_projection(
    gpu: &mut Gpu,
    mat: &MatRef,
    kernel: &'static str,
    n_in: usize,
    rows: usize,
    swiglu: bool,
) -> Option<RowProjection> {
    let lpr = lanes_per_row(mat.ty, n_in);
    if rows > 1
        && matches!(
            kernel,
            "matvec_q2_k_mv"
                | "matvec_q3_k_mv"
                | "matvec_q4_k_mv"
                | "matvec_q5_k_mv"
                | "matvec_q6_k_mv"
                | "matvec_q8_0_mv"
                | "matvec_q8_0_grouped"
                | "matvec_ffn_q6_k"
                | "matvec_gate_up_q4_k"
                | "matvec_geglu_q5_0"
                | "matvec_q5_0"
                | "matvec_iq4_nl"
        )
    {
        return Some(RowProjection {
            state: gpu.pipeline_rows(kernel, lpr, swiglu, false)?.to_owned(),
            dispatch: RowDispatch::Grid(lpr),
        });
    }
    Some(RowProjection {
        state: gpu
            .pipeline_full(kernel, rows, lpr, false, swiglu)?
            .to_owned(),
        dispatch: RowDispatch::Matvec,
    })
}

fn row_projection(
    gpu: &mut Gpu,
    mat: &MatRef,
    n_in: usize,
    rows: usize,
    mode: RowMode,
    kind: ProjectionKind,
) -> Option<RowProjection> {
    if kind == ProjectionKind::GeGlu {
        let tile = ProjectionTile::geglu(mat.ty, n_in, rows, mode)?;
        return Some(RowProjection {
            state: gpu.pipeline(tile.kernel, 1, 1)?.to_owned(),
            dispatch: RowDispatch::Tile(tile),
        });
    }
    let gate = kind == ProjectionKind::GateUp;
    let sw_fused = kind == ProjectionKind::SwigluDown;
    if !sw_fused {
        if let Some(tile) = ProjectionTile::short(mat.ty, n_in, rows, gate, mode) {
            return Some(RowProjection {
                state: gpu.pipeline(tile.kernel, 1, 1)?.to_owned(),
                dispatch: RowDispatch::Tile(tile),
            });
        }
    }
    // Only the F32 matvec reserves more than MAXT accumulators. The
    // quantized fallback must decline before any KV or SSM writes.
    if gate || (rows > BatchHead::Verify.max_rows() && mat.ty != GgmlType::F32) {
        return None;
    }
    let kernel = if !sw_fused {
        mat.vector_kernel(n_in)
    } else {
        mat.kernel
    };
    decode_projection(gpu, mat, kernel, n_in, rows, sw_fused)
}

struct ExpertRows {
    state: ComputePipelineState,
    groups: MTLSize,
}

impl ExpertRows {
    fn new(
        gpu: &mut Gpu,
        mat: &MatRef,
        n_in: usize,
        n_out: usize,
        rows: usize,
        slots: usize,
        swiglu: bool,
    ) -> Option<Self> {
        let lpr = lanes_per_row(mat.ty, n_in);
        let groups = match mat.kernel {
            // The 3D grid indexes (feature, token, selected expert) directly.
            "matvec_q4_k_mv"
            | "matvec_q6_k_mv"
            | "matvec_expert_q4_k_mv"
            | "matvec_expert_q6_k_mv" => MTLSize::new(
                (n_out * lpr).div_ceil(128) as u64,
                rows as u64,
                slots as u64,
            ),
            "matvec_q2_k_mv" | "matvec_q3_k_mv" | "matvec_q5_k" | "matvec_q5_k_mv"
            | "matvec_iq4_nl" | "matvec_q5_0" | "matvec_q6_k" | "matvec_q8_0"
            | "matvec_q8_0_mv" => {
                MTLSize::new((n_out * lpr * slots * rows).div_ceil(128) as u64, 1, 1)
            }
            _ => return None,
        };
        Some(Self {
            state: gpu.pipeline_rows(mat.kernel, lpr, swiglu, true)?.to_owned(),
            groups,
        })
    }
    fn dispatch(&self, enc: &metal::ComputeCommandEncoderRef) {
        enc.dispatch_thread_groups(self.groups, MTLSize::new(128, 1, 1));
    }
}

fn expert_rows(
    gpu: &mut Gpu,
    ffn: &FfnRefs,
    hidden: usize,
    rows: usize,
) -> Option<[ExpertRows; 3]> {
    let FfnRefs::Moe {
        mats,
        expert_ffn,
        n_used,
        sw_fused,
        ..
    } = ffn
    else {
        return None;
    };
    Some([
        ExpertRows::new(gpu, &mats[0], hidden, *expert_ffn, rows, *n_used, false)?,
        ExpertRows::new(gpu, &mats[1], hidden, *expert_ffn, rows, *n_used, false)?,
        ExpertRows::new(gpu, &mats[2], *expert_ffn, hidden, rows, *n_used, *sw_fused)?,
    ])
}

pub(super) fn encode_token_rows(
    req: &TokenReq,
    gpu: &mut Gpu,
    layers: &[LayerRefs],
    head: BatchHead,
    local: Option<LocalAttention>,
) -> Option<Result<TokenOut, &'static str>> {
    let verify = head == BatchHead::Verify;
    let m = req.m;
    let hidden = req.x.len() / m;
    let hd = req.head_dim;
    let q_dim = req.n_heads * hd;
    let kv = req.n_kv_heads * hd;
    let vocab = req.output.2;

    let out_norm = resolve_norm(gpu, req.output_norm, hidden)?;
    let out_mat = resolve(gpu, req.output.0, req.output.1)?;

    let sandwich_state = if local.is_some() {
        Some(gpu.pipeline("sandwich_norm", 1, 1)?.to_owned())
    } else {
        None
    };
    let norm_rows_state = gpu.pipelines[&("norm_rows", 1, 1)].to_owned();
    let combine_rows_state = gpu.pipelines[&("moe_combine_rows", 1, 1)].to_owned();
    // A short matrix product keeps router weights in registers across
    // prompt rows. Verification must retain the single-row reduction.
    let router_tile = if verify || !layers.iter().any(|l| matches!(&l.ffn, FfnRefs::Moe { .. })) {
        None
    } else {
        ProjectionTile::router(hidden, m)
    };
    let projected = if let Some(tile) = router_tile {
        Some((
            RowProjection {
                state: gpu.pipeline(tile.kernel, 1, 1)?.to_owned(),
                dispatch: RowDispatch::Tile(tile),
            },
            gpu.pipeline("select_router_rows", 1, 1)?.to_owned(),
        ))
    } else {
        None
    };
    let router_width = match (verify, m) {
        (false, 2) => 16u32,
        (false, 3..=5) => 8,
        _ => 32,
    };
    let resnorm_router_rows_state = gpu.pipelines[&("resnorm_router_rows", 1, 1)].to_owned();
    let swiglu_state = gpu.pipelines[&("swiglu", 1, 1)].to_owned();
    let attend_state = gpu.pipelines[&(attend_kernel(hd), 1, 1)].to_owned();
    let qk_prep_batch_state = gpu.pipelines[&("qk_prep_batch", 1, 1)].to_owned();
    let qk_prep_batch256_state = gpu.pipelines[&("qk_prep_batch256", 1, 1)].to_owned();
    let attend_rows256_state =
        if local.is_some() && req.layers.iter().any(|layer| layer.wq.0 == GgmlType::Q5_0) {
            gpu.pipeline("attend_rows256_aligned", 1, 1)?.to_owned()
        } else {
            gpu.pipelines[&("attend_rows256", 1, 1)].to_owned()
        };
    let gate_mul_state = gpu.pipelines[&("attn_gate_mul", 1, 1)].to_owned();
    let conv_state = gpu.pipelines[&("gdn_conv_batch", 1, 1)].to_owned();
    let step_state = gpu.pipelines[&("gdn_step_batch", 1, 1)].to_owned();
    let norm_out_state = gpu.pipelines[&("gdn_out_norm_batch", 1, 1)].to_owned();
    let argmax_state = gpu.pipelines[&("argmax_f32", 1, 1)].to_owned();
    let argmax_final_state = gpu.pipelines[&("argmax_final", 1, 1)].to_owned();

    // Resolve the entire graph before submitting work. The fused dense
    // gate and up tiles pay off at three prompt rows, or two for Q8_0.
    let mode = match head {
        BatchHead::Verify => RowMode::Verify,
        BatchHead::Last if req.pos == 0 => RowMode::Prompt,
        BatchHead::Last => RowMode::Direct,
    };
    let tstate = |gpu: &mut Gpu, mat: &MatRef, n_in: usize| {
        row_projection(gpu, mat, n_in, m, mode, ProjectionKind::Linear)
    };
    let mut t_attn = Vec::with_capacity(layers.len());
    let mut t_gdn = Vec::with_capacity(layers.len());
    let mut t_sgate = Vec::with_capacity(layers.len());
    let mut t_shared = Vec::with_capacity(layers.len());
    let mut t_dense = Vec::with_capacity(layers.len());
    for l in layers {
        match &l.ffn {
            FfnRefs::Moe {
                shared,
                shared_gate,
                sw_fused,
                expert_ffn,
                ..
            } => {
                t_sgate.push(match shared_gate {
                    Some((m0, _)) => Some(tstate(gpu, m0, hidden)?),
                    None => None,
                });
                t_shared.push(match shared {
                    Some((smats, _)) => Some([
                        tstate(gpu, &smats[0], hidden)?,
                        tstate(gpu, &smats[1], hidden)?,
                        row_projection(
                            gpu,
                            &smats[2],
                            *expert_ffn,
                            m,
                            mode,
                            if *sw_fused {
                                ProjectionKind::SwigluDown
                            } else {
                                ProjectionKind::Linear
                            },
                        )?,
                    ]),
                    None => None,
                });
            }
            _ => {
                t_sgate.push(None);
                t_shared.push(None);
            }
        }
    }
    // Resolve all three expert matrices together. If one cannot handle
    // a row grid, use the single-row kernels for the entire layer.
    // The last layer has already populated its cache before the FFN.
    // With independent experts it can project only the row we will read.
    let last_only = |li: usize| {
        !verify
            && li + 1 == layers.len()
            && matches!(
                &layers[li].ffn,
                FfnRefs::Moe { mats, shared: None, .. } if mats[0].kernel == "matvec_expert_q4_k_mv"
            )
    };
    let t_moe_rows: Vec<_> = layers
        .iter()
        .enumerate()
        .map(|(li, l)| expert_rows(gpu, &l.ffn, hidden, if last_only(li) { 1 } else { m }))
        .collect();
    // A logits-only prompt has already written every cache row. For
    // fused GeGLU use the generation pipelines for the last row only.
    let final_geglu = |li: usize| {
        !verify
            && local.is_some()
            && li + 1 == layers.len()
            && matches!(
                &layers[li].ffn,
                FfnRefs::Dense {
                    activation: DenseActivation::GateUp,
                    ..
                }
            )
    };
    for (li, l) in layers.iter().enumerate() {
        t_dense.push(match &l.ffn {
            FfnRefs::Dense { states, .. } if final_geglu(li) => {
                let single = |i: usize| RowProjection {
                    state: states[i].clone(),
                    dispatch: RowDispatch::Matvec,
                };
                Some(DenseRows {
                    gate: single(0),
                    up: None,
                    down: single(2),
                    activation: DenseActivation::GateUp,
                })
            }
            FfnRefs::Dense { mats, ffn_dim, .. }
                if !verify
                    && (m >= 3
                        || (m == 2
                            && ((mats[0].ty == GgmlType::Q8_0
                                && mats[1].ty == GgmlType::Q8_0)
                                || (local.is_some()
                                    && mode == RowMode::Prompt
                                    && mats[0].ty == GgmlType::Q5_0
                                    && hidden % 128 == 0)))) =>
            {
                if mats[0].ty != mats[1].ty {
                    return None;
                }
                Some(DenseRows {
                    gate: row_projection(
                        gpu,
                        &mats[0],
                        hidden,
                        m,
                        mode,
                        if local.is_some() {
                            ProjectionKind::GeGlu
                        } else {
                            ProjectionKind::GateUp
                        },
                    )?,
                    up: None,
                    down: tstate(gpu, &mats[2], *ffn_dim)?,
                    activation: DenseActivation::GateUp,
                })
            }
            FfnRefs::Dense {
                mats,
                ffn_dim,
                activation,
                ..
            } => {
                let project = |gpu: &mut Gpu, i: usize, n_in| {
                    decode_projection(
                        gpu,
                        &mats[i],
                        activation.kernel(
                            &mats[i],
                            i,
                            local.is_some() && mats[0].ty == GgmlType::Q5_0,
                        ),
                        n_in,
                        m,
                        i == 2 && *activation == DenseActivation::Down,
                    )
                };
                Some(DenseRows {
                    gate: project(gpu, 0, hidden)?,
                    up: if *activation == DenseActivation::GateUp {
                        None
                    } else {
                        Some(project(gpu, 1, hidden)?)
                    },
                    down: project(gpu, 2, *ffn_dim)?,
                    activation: *activation,
                })
            }
            _ => None,
        });
        t_attn.push(match &l.mats {
            Some(mats) => Some([
                tstate(gpu, &mats[0], hidden)?,
                tstate(gpu, &mats[1], hidden)?,
                tstate(gpu, &mats[2], hidden)?,
                tstate(gpu, &mats[3], q_dim)?,
            ]),
            None => None,
        });
        t_gdn.push(match &l.gdn {
            Some(g) => Some([
                tstate(gpu, &g.mats[0], hidden)?,
                tstate(gpu, &g.mats[1], hidden)?,
                tstate(gpu, &g.mats[2], hidden)?,
                tstate(gpu, &g.mats[3], hidden)?,
                tstate(gpu, &g.mats[4], g.value_dim)?,
            ]),
            None => None,
        });
    }
    let output_rows = if verify { m } else { 1 };
    let t_out = row_projection(
        gpu,
        &out_mat,
        hidden,
        output_rows,
        mode,
        ProjectionKind::Linear,
    )?;

    // Arena layout, element offsets over f32 (ids are u32-in-f32 slots).
    let align = |n: usize| (n + 63) & !63;
    let wq_max = req
        .layers
        .iter()
        .filter(|l| l.gdn.is_none())
        .map(|l| l.wq.2)
        .max()
        .unwrap_or(q_dim)
        .max(q_dim);
    let mut max_dense_ffn = 1usize;
    let mut max_moe_ffn = 1usize;
    let mut max_slots = 1usize;
    let mut max_expert = 1usize;
    let (mut max_channels, mut max_value_dim, mut max_heads_v) = (0usize, 0usize, 1usize);
    for l in layers {
        if let Some(g) = &l.gdn {
            max_channels = max_channels.max(g.channels);
            max_value_dim = max_value_dim.max(g.value_dim);
            max_heads_v = max_heads_v.max(g.heads_v as usize);
        }
        if let FfnRefs::Dense { ffn_dim, .. } = &l.ffn {
            max_dense_ffn = max_dense_ffn.max(*ffn_dim);
        }
        if let FfnRefs::Moe {
            expert_ffn,
            n_used,
            shared,
            n_expert,
            ..
        } = &l.ffn
        {
            max_moe_ffn = max_moe_ffn.max(*expert_ffn);
            max_slots = max_slots.max(*n_used + shared.is_some() as usize);
            max_expert = max_expert.max(*n_expert);
        }
    }
    let max_ffn = max_moe_ffn;
    // The batched MoE below packs the per-row expert scratch contiguously
    // and the row-batched kernels index it by the global maxima, so every
    // MoE layer must share one expert shape; anything else declines (the
    // caller falls back to the batch path). The router kernels are
    // single-threadgroup per row: n_expert <= 256.
    for l in layers {
        if let FfnRefs::Moe {
            expert_ffn,
            n_used,
            shared,
            n_expert,
            ..
        } = &l.ffn
        {
            if *n_used + shared.is_some() as usize != max_slots
                || *expert_ffn != max_ffn
                || *n_expert > 256
            {
                return None;
            }
        }
    }
    // Gate and up both survive until the batched activation has
    // consumed the last token. The activation count is a Metal uint.
    let dense_span = m.checked_mul(max_dense_ffn)?;
    u32::try_from(dense_span).ok()?;
    let gate_span = (m * max_slots * max_ffn).max(dense_span);
    let x_at = 0usize;
    let delta_at = x_at + align(m * hidden);
    let h_at = delta_at + align(m * hidden);
    let q_at = h_at + align(m * hidden);
    let qn_at = q_at + align(m * wq_max);
    let qgate_at = qn_at + align(m * q_dim);
    let k_at = qgate_at + align(m * q_dim);
    let v_at = k_at + align(m * kv);
    let attn_at = v_at + align(m * kv);
    let gqkv_at = attn_at + align(m * q_dim);
    let gqkc_at = gqkv_at + align(m * max_channels);
    let gz_at = gqkc_at + align(m * max_channels);
    let gab_at = gz_at + align(m * max_value_dim);
    let gy_at = gab_at + align(2 * m * max_heads_v);
    let logits_at = gy_at + align(m * max_value_dim);
    let ids_at = logits_at + align(m * max_expert);
    let wts_at = ids_at + align(m * max_slots);
    // The expert FFN scratch is per-row: every token's gate/up/down blocks
    // live side by side, so the whole MoE half dispatches stage-by-stage
    // (one barrier per stage) instead of token-by-token.
    let gate_at = wts_at + align(m * max_slots);
    let up_at = gate_at + align(gate_span);
    let downo_at = up_at + align(gate_span);
    // The shared expert runs as plain TILE=m matvecs over ALL rows (one
    // weight pass), so it gets its own contiguous regions instead of a slot
    // in the per-row blocks.
    let sgate_at = downo_at + align(m * max_slots * hidden);
    let sg_gate_at = sgate_at + align(m);
    let sg_up_at = sg_gate_at + align(m * max_ffn);
    let sg_down_at = sg_up_at + align(m * max_ffn);
    let out_logits_at = sg_down_at + align(m * hidden);
    let flag_at = out_logits_at + align(output_rows * vocab);
    let ctr_at = flag_at + align(1);
    let amax_at = ctr_at + align(1);
    // Sixteen 128-wide RoPE rows take 8 KiB, beyond Metal's inline
    // argument limit. Stage all sin/cos pairs once for the entire batch.
    let rope_at = amax_at + align(if verify { m * (64 * 2 + 1) } else { 0 });
    let local_at = rope_at + align(req.rope.len() * 2);
    let post_at = local_at.checked_add(align(local.map_or(0, |p| p.rope.len() * 2)))?;
    let total = if local.is_some() {
        post_at.checked_add(hidden.checked_mul(2)?.checked_mul(layers.len())?)?
    } else {
        post_at
    };
    gpu.ensure_arenas(4096, total.checked_mul(4)?);

    // SAFETY: `ensure_arenas(4096, total * 4)` reserved all offsets below
    // `total`. `req.x.len() == m * hidden` (the caller checked `len % m == 0`
    // and `hidden` is `len / m`), matching the `align(m * hidden)` x and delta
    // regions; `wts_at + i * max_slots + n_used` is inside the
    // `align(m * max_slots)` weights region since every MoE layer has
    // `n_used + 1 == max_slots` when it carries a shared expert. The y arena is
    // idle (arena rule, `Gpu::x_arena`).
    unsafe {
        let yp = gpu.y_arena.contents() as *mut f32;
        std::ptr::copy_nonoverlapping(req.x.as_ptr(), yp.add(x_at), req.x.len());
        std::ptr::copy_nonoverlapping(req.rope.as_ptr(), yp.add(rope_at).cast(), req.rope.len());
        if let Some(p) = local {
            // The layer layout and both rotary spans were validated
            // before projection selection. The post weights follow them.
            std::ptr::copy_nonoverlapping(p.rope.as_ptr(), yp.add(local_at).cast(), p.rope.len());
            copy_post_norms(
                req,
                hidden,
                std::slice::from_raw_parts_mut(yp.add(post_at), total - post_at),
            )?;
        }
        std::ptr::write_bytes(yp.add(delta_at), 0, m * hidden);
        std::ptr::write_bytes(yp.add(flag_at), 0, 1);
        std::ptr::write_bytes(yp.add(ctr_at), 0, 1);
        for l in layers {
            if let FfnRefs::Moe {
                n_used,
                shared: Some(_),
                shared_gate: None,
                ..
            } = &l.ffn
            {
                for i in 0..m {
                    *yp.add(wts_at + i * max_slots + *n_used) = 1.0;
                }
            }
        }
    }

    let out = objc::rc::autoreleasepool(|| {
        let t_encode = std::time::Instant::now();
        let mut cmd = gpu.queue.new_command_buffer();
        let mut enc =
            cmd.compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent);
        let y = &gpu.y_arena;
        let bar = |enc: &metal::ComputeCommandEncoderRef| enc.memory_barrier_with_resources(&[y]);
        let e = |off: usize| (off * 4) as u64;

        let bind_mv = |enc: &metal::ComputeCommandEncoderRef,
                       state: &ComputePipelineState,
                       mat: &MatRef,
                       n_in: usize,
                       n_out: usize,
                       x_off: usize,
                       y_off: usize| {
            enc.set_compute_pipeline_state(state);
            enc.set_buffer(0, Some(&gpu.chunks[mat.chunk].buf), 0);
            enc.set_buffer(1, Some(y), e(x_off));
            enc.set_buffer(2, Some(y), e(y_off));
            let a = n_in as u32;
            let b = n_out as u32;
            enc.set_bytes(3, 4, &a as *const u32 as *const _);
            enc.set_bytes(4, 4, &b as *const u32 as *const _);
            enc.set_bytes(5, 8, &mat.w_off as *const u64 as *const _);
        };
        let matvec = |enc: &metal::ComputeCommandEncoderRef,
                      projection: &RowProjection,
                      mat: &MatRef,
                      n_in: usize,
                      n_out: usize,
                      x_off: usize,
                      y_off: usize| {
            bind_mv(enc, &projection.state, mat, n_in, n_out, x_off, y_off);
            match projection.dispatch {
                RowDispatch::Tile(tile) => tile.dispatch(enc, n_out, m),
                RowDispatch::Matvec => dispatch_mv(enc, mat.ty, n_in, n_out),
                RowDispatch::Grid(lpr) => {
                    let tg = mv_tg();
                    enc.dispatch_thread_groups(
                        MTLSize::new(((n_out * lpr) as u64).div_ceil(tg), m as u64, 1),
                        MTLSize::new(tg, 1, 1),
                    );
                }
            }
        };
        let norm_rows = |enc: &metal::ComputeCommandEncoderRef,
                         norm: &NormRef,
                         offset: usize,
                         rows: usize,
                         stage: usize| {
            if let Some(state) = sandwich_state.as_ref().filter(|_| stage > 0) {
                enc.set_compute_pipeline_state(state);
                enc.set_buffer(6, Some(y), e(post_at + (stage - 1) * hidden));
            } else {
                enc.set_compute_pipeline_state(&norm_rows_state);
                enc.set_bytes(6, 4, (&1u32 as *const u32).cast());
            }
            enc.set_buffer(0, Some(y), e(x_at + offset));
            enc.set_buffer(1, Some(y), e(delta_at + offset));
            enc.set_buffer(2, Some(y), e(h_at + offset));
            enc.set_buffer(3, Some(&gpu.chunks[norm.chunk].buf), norm.off);
            let n = hidden as u32;
            enc.set_bytes(4, 4, &n as *const u32 as *const _);
            enc.set_bytes(5, 4, &req.eps as *const f32 as *const _);
            enc.dispatch_thread_groups(MTLSize::new(rows as u64, 1, 1), MTLSize::new(256, 1, 1));
        };
        let mut dispatched = 0u64;
        let vdbg = crate::runtime::get().metal_verify_debug;
        for (li, (l, refs)) in req.layers.iter().zip(layers).enumerate() {
            if vdbg {
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                if crate::command::command_failed(cmd) {
                    return Err("Metal verification layer failed");
                }
                // SAFETY: `ensure_arenas(4096, total * 4)` reserved at least
                // `total` f32 elements in `StorageModeShared` `y_arena`, and
                // `cmd.wait_until_completed()` retired all GPU writes before
                // the next command buffer is encoded.
                let arena = unsafe {
                    std::slice::from_raw_parts(gpu.y_arena.contents() as *const f32, total)
                };
                let x0 = &arena[x_at..x_at + hidden];
                let d0 = &arena[delta_at..delta_at + hidden];
                let sx: f64 = x0.iter().map(|&v| v as f64).sum();
                let sd: f64 = d0.iter().map(|&v| v as f64).sum();
                eprintln!("verify layer {li} in: sum_x={sx:.6} sum_delta={sd:.6}");
                if li == 1 {
                    let slots_n = (m * max_slots).min(9);
                    let wts = &arena[wts_at..wts_at + slots_n];
                    eprintln!("  wts[..]: {wts:?}");
                    let do0 = &arena[downo_at..downo_at + slots_n * hidden];
                    for (srow, r) in do0.chunks_exact(hidden).enumerate() {
                        let s: f64 = r.iter().map(|&v| v as f64).sum();
                        let first = r.first().copied().unwrap_or(0.0);
                        eprintln!("  downo[{srow}] sum={s:.6} head={first:.6}");
                    }
                    let h0 = &arena[h_at..h_at + hidden];
                    let hs: f64 = h0.iter().map(|&v| v as f64).sum();
                    eprintln!("  h_ffn_in sum={hs:.6}");
                    let h_head = &h0[..h0.len().min(3)];
                    let h_tail = &h0[h0.len().saturating_sub(3)..];
                    eprintln!("  h_ffn_in head={h_head:?} tail={h_tail:?}");
                    let logits_n = (m * max_expert).min(256);
                    let lg = &arena[logits_at..logits_at + logits_n];
                    let ls: f64 = lg.iter().map(|&v| v as f64).sum();
                    eprintln!("  router logits sum={ls:.6}");
                    let lg_head = &lg[..lg.len().min(4)];
                    eprintln!("  router logits head={lg_head:?}");
                }
                cmd = gpu.queue.new_command_buffer();
                enc = cmd
                    .compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent);
            }
            norm_rows(enc, &refs.attn_norm, 0, m, 2 * li);
            dispatched += 1;
            bar(enc);

            if let Some(g) = &refs.gdn {
                // Debug kill switch, mirrors the CPU path's gdn_forward:
                // zero the branch output (into delta) to isolate bugs.
                if crate::runtime::get().gdn_zero {
                    // SAFETY: (debug kill switch) `delta_at + m * hidden` is the delta region
                    // inside `total`. The write happens while encoding, before `cmd` is
                    // committed (or right after the per-layer debug wait), so no GPU work is
                    // running on the arena.
                    unsafe {
                        std::ptr::write_bytes(
                            (gpu.y_arena.contents() as *mut f32).add(delta_at),
                            0,
                            m * hidden,
                        );
                    }
                } else {
                    let tg = &l.gdn.as_ref().expect("gdn refs without gdn layer");
                    let ts = t_gdn[li].as_ref().expect("gdn tile states");
                    let ssm_buf = &req.ssm.expect("gdn layer without ssm region").buf;
                    // The four projections over all m rows, two weight passes.
                    matvec(enc, &ts[0], &g.mats[0], hidden, g.channels, h_at, gqkv_at);
                    matvec(enc, &ts[1], &g.mats[1], hidden, g.value_dim, h_at, gz_at);
                    matvec(
                        enc,
                        &ts[2],
                        &g.mats[2],
                        hidden,
                        g.heads_v as usize,
                        h_at,
                        gab_at,
                    );
                    matvec(
                        enc,
                        &ts[3],
                        &g.mats[3],
                        hidden,
                        g.heads_v as usize,
                        h_at,
                        gab_at + m * g.heads_v as usize,
                    );
                    bar(enc);
                    // Depthwise conv over the chunk (with rollback slots), then
                    // the session window commit.
                    enc.set_compute_pipeline_state(&conv_state);
                    enc.set_buffer(0, Some(y), e(gqkv_at));
                    enc.set_buffer(1, Some(y), e(gqkc_at));
                    enc.set_buffer(2, Some(ssm_buf), 0);
                    enc.set_buffer(3, Some(&gpu.chunks[g.conv1d.chunk].buf), g.conv1d.off);
                    let cargs = GdnConvBatchArgs {
                        channels: g.channels as u32,
                        d_conv: g.d_conv,
                        m: m as u32,
                        pad0: 0,
                        conv_off: g.conv_off,
                    };
                    enc.set_bytes(
                        4,
                        std::mem::size_of::<GdnConvBatchArgs>() as u64,
                        &cargs as *const GdnConvBatchArgs as *const _,
                    );
                    let (slots_buf, slot_total) = match req.ssm_slots {
                        Some((r, total)) => (r, total as u32),
                        None => (req.ssm.expect("ssm region"), 0u32),
                    };
                    enc.set_buffer(5, Some(&slots_buf.buf), 0);
                    enc.set_bytes(6, 4, &slot_total as *const u32 as *const _);
                    enc.dispatch_thread_groups(
                        MTLSize::new((g.channels as u64).div_ceil(256), m as u64, 1),
                        MTLSize::new(256, 1, 1),
                    );
                    enc.memory_barrier_with_resources(&[y, ssm_buf]);
                    // The last d_conv-1 raw rows become the next chunk's window.
                    enc.set_compute_pipeline_state(&gpu.pipelines[&("copy_f32", 1, 1)]);
                    let window_rows = g.d_conv as usize - 1;
                    let window_src = if m >= window_rows {
                        gqkv_at + (m - window_rows) * g.channels
                    } else {
                        let old = (window_rows - m) * g.channels;
                        enc.set_buffer(
                            0,
                            Some(ssm_buf),
                            (g.conv_off + m as u64 * g.channels as u64) * 4,
                        );
                        enc.set_buffer(1, Some(y), e(gate_at));
                        let old32 = old as u32;
                        enc.set_bytes(2, 4, &old32 as *const u32 as *const _);
                        enc.dispatch_thread_groups(
                            MTLSize::new((old as u64).div_ceil(256), 1, 1),
                            MTLSize::new(256, 1, 1),
                        );
                        enc.set_buffer(0, Some(y), e(gqkv_at));
                        enc.set_buffer(1, Some(y), e(gate_at + old));
                        let new32 = (m * g.channels) as u32;
                        enc.set_bytes(2, 4, &new32 as *const u32 as *const _);
                        enc.dispatch_thread_groups(
                            MTLSize::new((new32 as u64).div_ceil(256), 1, 1),
                            MTLSize::new(256, 1, 1),
                        );
                        enc.memory_barrier_with_resources(&[y, ssm_buf]);
                        gate_at
                    };
                    enc.set_buffer(0, Some(y), e(window_src));
                    enc.set_buffer(1, Some(ssm_buf), g.conv_off * 4);
                    let nwin = (window_rows * g.channels) as u32;
                    enc.set_bytes(2, 4, &nwin as *const u32 as *const _);
                    enc.dispatch_thread_groups(
                        MTLSize::new((nwin as u64).div_ceil(256), 1, 1),
                        MTLSize::new(256, 1, 1),
                    );
                    enc.memory_barrier_with_resources(&[y, ssm_buf]);
                    // The recurrence over the chunk, slots per row when armed.
                    enc.set_compute_pipeline_state(&step_state);
                    enc.set_buffer(0, Some(ssm_buf), 0);
                    enc.set_buffer(1, Some(y), e(gqkc_at));
                    enc.set_buffer(2, Some(y), e(gab_at));
                    enc.set_buffer(3, Some(y), e(gab_at + m * g.heads_v as usize));
                    let sargs = GdnStepBatchArgs {
                        heads_k: g.heads_k,
                        heads_v: g.heads_v,
                        d: g.d,
                        key_dim: g.heads_k * g.d,
                        m: m as u32,
                        eps: req.eps,
                        state_off: g.state_off,
                    };
                    enc.set_bytes(
                        4,
                        std::mem::size_of::<GdnStepBatchArgs>() as u64,
                        &sargs as *const GdnStepBatchArgs as *const _,
                    );
                    enc.set_bytes(5, (tg.a.len() * 4) as u64, tg.a.as_ptr() as *const _);
                    enc.set_bytes(6, (tg.dt.len() * 4) as u64, tg.dt.as_ptr() as *const _);
                    enc.set_buffer(7, Some(y), e(gy_at));
                    enc.set_buffer(8, Some(&slots_buf.buf), 0);
                    enc.set_bytes(9, 4, &slot_total as *const u32 as *const _);
                    enc.dispatch_thread_groups(
                        MTLSize::new((sargs.d / GDN_ROWS_PER_GROUP) as u64, g.heads_v as u64, 1),
                        MTLSize::new(32, 4, 1),
                    );
                    enc.memory_barrier_with_resources(&[y, ssm_buf]);
                    // Gated rmsnorm over the head outputs, times silu(z).
                    enc.set_compute_pipeline_state(&norm_out_state);
                    enc.set_buffer(0, Some(y), e(gy_at));
                    enc.set_buffer(1, Some(y), e(gz_at));
                    enc.set_bytes(
                        2,
                        (tg.ssm_norm.len() * 4) as u64,
                        tg.ssm_norm.as_ptr() as *const _,
                    );
                    let hv = g.heads_v;
                    let dd = g.d;
                    enc.set_bytes(3, 4, &hv as *const u32 as *const _);
                    enc.set_bytes(4, 4, &dd as *const u32 as *const _);
                    enc.set_bytes(5, 4, &req.eps as *const f32 as *const _);
                    enc.dispatch_thread_groups(
                        MTLSize::new(g.heads_v as u64, m as u64, 1),
                        MTLSize::new(32, 1, 1),
                    );
                    bar(enc);
                    matvec(
                        enc,
                        &ts[4],
                        &g.mats[4],
                        g.value_dim,
                        hidden,
                        gy_at,
                        delta_at,
                    );
                    bar(enc);
                    dispatched += 11;
                }
            } else {
                let amats = refs.mats.as_ref().expect("attention layer without mats");
                let ts = t_attn[li].as_ref().expect("attention tile states");
                let wq_out = if l.gate_in_q { 2 * q_dim } else { q_dim };
                matvec(enc, &ts[0], &amats[0], hidden, wq_out, h_at, q_at);
                matvec(enc, &ts[1], &amats[1], hidden, kv, h_at, k_at);
                matvec(enc, &ts[2], &amats[2], hidden, kv, h_at, v_at);
                bar(enc);
                // Projection rows are packed at wq_out, even when another
                // layer requested a larger Q scratch allocation.
                enc.set_buffer(0, Some(y), e(q_at));
                enc.set_buffer(1, Some(y), e(k_at));
                enc.set_buffer(2, Some(y), e(v_at));
                enc.set_buffer(3, Some(&req.cache.buf), 0);
                if hd == 256 {
                    enc.set_compute_pipeline_state(&qk_prep_batch256_state);
                    let args = QkPrepBatch256Args {
                        n_heads: req.n_heads as u32,
                        n_kv_heads: req.n_kv_heads as u32,
                        kv_dim: req.kv_dim as u32,
                        eps: req.eps,
                        base: req.pos as u32,
                        has_qk_norm: l.q_norm.is_some() as u32,
                        rot_dim: req.rot_dim as u32,
                        gate_in_q: l.gate_in_q as u32,
                        k_base: l.k_off as u64,
                        v_base: l.v_off as u64,
                        rope_norm: req.rope_norm as u32,
                        pad0: 0,
                    };
                    enc.set_bytes(
                        4,
                        std::mem::size_of::<QkPrepBatch256Args>() as u64,
                        &args as *const QkPrepBatch256Args as *const _,
                    );
                    enc.set_buffer(8, Some(y), e(qn_at));
                    enc.set_buffer(9, Some(y), e(qgate_at));
                } else {
                    enc.set_compute_pipeline_state(&qk_prep_batch_state);
                    let args = QkPrepArgs {
                        n_heads: req.n_heads as u32,
                        n_kv_heads: req.n_kv_heads as u32,
                        head_dim: hd as u32,
                        kv_dim: req.kv_dim as u32,
                        eps: req.eps,
                        pos: req.pos as u32,
                        has_qk_norm: l.q_norm.is_some() as u32,
                        rot_dim: req.rot_dim as u32,
                        k_base: l.k_off as u64,
                        v_base: l.v_off as u64,
                        has_bias: refs.q_bias.is_some() as u32,
                        rope_norm: req.rope_norm as u32,
                    };
                    enc.set_bytes(
                        4,
                        std::mem::size_of::<QkPrepArgs>() as u64,
                        &args as *const QkPrepArgs as *const _,
                    );
                    let dummy = &gpu.chunks[refs.attn_norm.chunk].buf;
                    for (index, b) in [(8u64, &refs.q_bias), (9, &refs.k_bias), (10, &refs.v_bias)]
                    {
                        match b {
                            Some(r) => enc.set_buffer(index, Some(&gpu.chunks[r.chunk].buf), r.off),
                            None => enc.set_buffer(index, Some(dummy), 0),
                        }
                    }
                }
                let ones = [1.0f32; 256];
                let qw = l.q_norm.unwrap_or(&ones);
                let kw = l.k_norm.unwrap_or(&ones);
                enc.set_bytes(5, (hd * 4) as u64, qw.as_ptr().cast());
                enc.set_bytes(6, (hd * 4) as u64, kw.as_ptr().cast());
                let position = if l.swa_rope { local_at } else { rope_at };
                enc.set_buffer(7, Some(y), e(position));
                enc.dispatch_thread_groups(
                    MTLSize::new((req.n_heads + 2 * req.n_kv_heads) as u64, m as u64, 1),
                    MTLSize::new(32, 1, 1),
                );
                enc.memory_barrier_with_resources(&[y, &req.cache.buf]);

                // The 256-wide kernel takes a zero-based position. The
                // 64/128-wide kernels take a count including the current row.
                let batched = hd != 128 || attend_kernel(hd) == "attend_mv";
                let rows = if batched { m } else { 1 };
                let base = req.pos + usize::from(hd != 256);
                let query = if hd == 256 { qn_at } else { q_at };
                let threads = if hd == 256 {
                    enc.set_compute_pipeline_state(&attend_rows256_state);
                    let heads = req.n_heads as u32;
                    enc.set_bytes(11, 4, (&heads as *const u32).cast());
                    let window = local.filter(|_| l.swa_rope).map_or(0, |p| p.window as u32);
                    enc.set_bytes(12, 4, (&window as *const u32).cast());
                    512
                } else {
                    enc.set_compute_pipeline_state(&attend_state);
                    if hd == 128 && batched && req.pos + m <= 32 {
                        32
                    } else {
                        attend_tg(hd)
                    }
                };
                enc.set_buffer(0, Some(&req.cache.buf), 0);
                enc.set_buffer(1, Some(&req.cache.buf), 0);
                for (index, value) in [
                    (4u64, req.kv_dim as u32),
                    (5, hd as u32),
                    (7, (req.n_heads / req.n_kv_heads) as u32),
                ] {
                    enc.set_bytes(index, 4, &value as *const u32 as *const _);
                }
                enc.set_bytes(8, 4, &req.scale as *const f32 as *const _);
                for (index, value) in [(9u64, l.k_off as u64), (10, l.v_off as u64)] {
                    enc.set_bytes(index, 8, &value as *const u64 as *const _);
                }
                for i in (0..m).step_by(rows) {
                    let pos = (base + i) as u32;
                    enc.set_buffer(2, Some(y), e(query + i * q_dim));
                    enc.set_buffer(3, Some(y), e(attn_at + i * q_dim));
                    enc.set_bytes(6, 4, (&pos as *const u32).cast());
                    enc.dispatch_thread_groups(
                        MTLSize::new(req.n_heads as u64, rows as u64, 1),
                        MTLSize::new(threads, 1, 1),
                    );
                }
                bar(enc);
                dispatched += 4 + (m / rows) as u64;
                if l.gate_in_q && hd == 256 {
                    dispatched += 1;
                    enc.set_compute_pipeline_state(&gate_mul_state);
                    enc.set_buffer(0, Some(y), e(attn_at));
                    enc.set_buffer(1, Some(y), e(qgate_at));
                    let n32 = (m * q_dim) as u32;
                    enc.set_bytes(2, 4, &n32 as *const u32 as *const _);
                    enc.dispatch_thread_groups(
                        MTLSize::new((n32 as u64).div_ceil(256), 1, 1),
                        MTLSize::new(256, 1, 1),
                    );
                    bar(enc);
                }
                // Debug kill switch, mirrors the CPU path: zero the
                // attention branch output (into delta).
                if crate::runtime::get().attn_zero {
                    // SAFETY: (debug kill switch) `delta_at + m * hidden` is the delta region
                    // inside `total`. The write happens while encoding, before `cmd` is
                    // committed (or right after the per-layer debug wait), so no GPU work is
                    // running on the arena.
                    unsafe {
                        std::ptr::write_bytes(
                            (gpu.y_arena.contents() as *mut f32).add(delta_at),
                            0,
                            m * hidden,
                        );
                    }
                } else {
                    matvec(enc, &ts[3], &amats[3], q_dim, hidden, attn_at, delta_at);
                    dispatched += 1;
                }
                bar(enc);
            }

            let last_expert_row = last_only(li);
            let projected = projected.as_ref().filter(|_| !last_expert_row);
            // With a matrix router the normalized activations feed a
            // second dispatch. The small vector path folds both into one.
            let first = if final_geglu(li) { m - 1 } else { 0 };
            let offset = first * hidden;
            if projected.is_some() || matches!(&refs.ffn, FfnRefs::Dense { .. }) {
                norm_rows(enc, &refs.ffn_norm, offset, m - first, 2 * li + 1);
                dispatched += 1;
                bar(enc);
            }
            // Debug kill switch, mirrors the CPU path's MOE_ZERO: zero the
            // FFN output (into delta), skipping the whole stage.
            if crate::runtime::get().moe_zero {
                // SAFETY: (debug kill switch) `delta_at + m * hidden` is the delta region
                // inside `total`. The write happens while encoding, before `cmd` is
                // committed (or right after the per-layer debug wait), so no GPU work is
                // running on the arena.
                unsafe {
                    std::ptr::write_bytes(
                        (gpu.y_arena.contents() as *mut f32).add(delta_at),
                        0,
                        m * hidden,
                    );
                }
                continue;
            }
            match &refs.ffn {
                FfnRefs::Dense { mats, ffn_dim, .. } => {
                    let rows = t_dense[li]
                        .as_ref()
                        .expect("dense projections not resolved");
                    rows.activation.bind_up(enc, gpu, &mats[1]);
                    matvec(
                        enc,
                        &rows.gate,
                        &mats[0],
                        hidden,
                        *ffn_dim,
                        h_at + offset,
                        gate_at,
                    );
                    if let Some(up) = &rows.up {
                        matvec(enc, up, &mats[1], hidden, *ffn_dim, h_at, up_at);
                        dispatched += 1;
                    }
                    bar(enc);
                    if rows.activation == DenseActivation::Separate {
                        enc.set_compute_pipeline_state(if l.gelu {
                            &gpu.pipelines[&("geglu_tanh", 1, 1)]
                        } else {
                            &swiglu_state
                        });
                        enc.set_buffer(0, Some(y), e(gate_at));
                        enc.set_buffer(1, Some(y), e(up_at));
                        let n = (m * *ffn_dim) as u32;
                        enc.set_bytes(2, 4, &n as *const u32 as *const _);
                        enc.dispatch_thread_groups(
                            MTLSize::new((n as u64).div_ceil(256), 1, 1),
                            MTLSize::new(256, 1, 1),
                        );
                        bar(enc);
                        dispatched += 1;
                    } else if rows.activation == DenseActivation::Down {
                        enc.set_buffer(8, Some(y), e(up_at));
                    }
                    matvec(
                        enc,
                        &rows.down,
                        &mats[2],
                        *ffn_dim,
                        hidden,
                        gate_at,
                        delta_at + offset,
                    );
                    dispatched += 2;
                    bar(enc);
                }
                FfnRefs::Moe {
                    router,
                    router_state: _,
                    router_bias,
                    n_expert,
                    mats,
                    states,
                    strides,
                    expert_ffn,
                    n_used,
                    sw_fused,
                    mega: _,
                    sigmoid,
                    shared,
                    shared_gate,
                    gu_dual: _,
                    down_tail: _,
                } => {
                    let offset = if last_expert_row { (m - 1) * hidden } else { 0 };
                    let m = if last_expert_row { 1 } else { m };
                    let x_at = x_at + offset;
                    let delta_at = delta_at + offset;
                    let width = if last_expert_row && hidden % 16 == 0 {
                        128u32
                    } else if mats[0].kernel == "matvec_expert_q4_k_mv" {
                        router_width
                    } else {
                        32
                    };
                    let n_slots = *n_used + shared.is_some() as usize;
                    if let Some((router_mm, select)) = projected {
                        matvec(enc, router_mm, router, hidden, *n_expert, h_at, logits_at);
                        bar(enc);
                        enc.set_compute_pipeline_state(select);
                        enc.set_buffer(0, Some(y), e(logits_at));
                        dispatched += 1;
                    } else {
                        enc.set_compute_pipeline_state(&resnorm_router_rows_state);
                        enc.set_buffer(0, Some(y), e(x_at));
                        enc.set_buffer(1, Some(y), e(delta_at));
                        enc.set_buffer(2, Some(y), e(h_at));
                        enc.set_buffer(
                            3,
                            Some(&gpu.chunks[refs.ffn_norm.chunk].buf),
                            refs.ffn_norm.off,
                        );
                        let hd = hidden as u32;
                        enc.set_bytes(4, 4, &hd as *const u32 as *const _);
                        enc.set_bytes(5, 4, &req.eps as *const f32 as *const _);
                        enc.set_buffer(6, Some(&gpu.chunks[router.chunk].buf), 0);
                        enc.set_bytes(7, 8, &router.w_off as *const u64 as *const _);
                        enc.set_bytes(16, 4, &width as *const u32 as *const _);
                    }
                    enc.set_buffer(8, Some(y), e(ids_at));
                    enc.set_buffer(9, Some(y), e(wts_at));
                    let n = *n_expert as u32;
                    let k = *n_used as u32;
                    enc.set_bytes(10, 4, &n as *const u32 as *const _);
                    enc.set_bytes(11, 4, &k as *const u32 as *const _);
                    match router_bias {
                        Some(rb) => enc.set_buffer(12, Some(&gpu.chunks[rb.chunk].buf), rb.off),
                        None => enc.set_buffer(12, Some(&gpu.chunks[router.chunk].buf), 0),
                    }
                    let sg = *sigmoid as u32;
                    let hb = router_bias.is_some() as u32;
                    enc.set_bytes(13, 4, &sg as *const u32 as *const _);
                    enc.set_bytes(14, 4, &hb as *const u32 as *const _);
                    enc.set_bytes(15, 4, &(max_slots as u32) as *const u32 as *const _);
                    enc.dispatch_thread_groups(
                        MTLSize::new(1, m as u64, 1),
                        MTLSize::new(if projected.is_some() { 32 } else { 256 }, 1, 1),
                    );
                    bar(enc);
                    // Stage 2: gate/up. Every row is independent (per-row
                    // scratch blocks), so the rows dispatch back to back with
                    // ONE barrier after the whole stage. The shared expert
                    // and its gate logit run as TILE matvecs over ALL rows
                    // (one weight pass each).
                    if let (Some((sg_mat, _)), Some(tsg)) = (shared_gate, t_sgate[li].as_ref()) {
                        matvec(enc, tsg, sg_mat, hidden, 1, h_at, sgate_at);
                    }
                    if let (Some((smats, _)), Some(tsh)) = (shared, t_shared[li].as_ref()) {
                        matvec(
                            enc,
                            &tsh[0],
                            &smats[0],
                            hidden,
                            *expert_ffn,
                            h_at,
                            sg_gate_at,
                        );
                        matvec(enc, &tsh[1], &smats[1], hidden, *expert_ffn, h_at, sg_up_at);
                    }
                    let a = hidden as u32;
                    let b = *expert_ffn as u32;
                    if crate::runtime::get().rows_debug && li == 0 {
                        eprintln!("verify rows pipelines: {}", t_moe_rows[li].is_some());
                    }
                    if let Some(rs) = &t_moe_rows[li] {
                        // ROWS: ONE dispatch per matrix covering every row's
                        // expert slots (per-output math identical to the
                        // per-row indexed dispatches).
                        for (mi, y_off) in [gate_at, up_at].into_iter().enumerate() {
                            enc.set_compute_pipeline_state(&rs[mi].state);
                            enc.set_buffer(0, Some(&gpu.chunks[mats[mi].chunk].buf), 0);
                            enc.set_buffer(1, Some(y), e(h_at));
                            enc.set_buffer(2, Some(y), e(y_off));
                            enc.set_bytes(3, 4, &a as *const u32 as *const _);
                            enc.set_bytes(4, 4, &b as *const u32 as *const _);
                            enc.set_bytes(5, 8, &mats[mi].w_off as *const u64 as *const _);
                            enc.set_buffer(6, Some(y), e(ids_at));
                            let idx = GpuIdxArgs {
                                stride: strides[mi],
                                slots: *n_used as u32,
                                x_stride: 0,
                                ids_stride: max_slots as u32,
                                x_row_stride: hidden as u32,
                                y_row_stride: (max_slots * max_ffn) as u32,
                                n_rows: m as u32,
                            };
                            enc.set_bytes(
                                7,
                                std::mem::size_of::<GpuIdxArgs>() as u64,
                                &idx as *const GpuIdxArgs as *const _,
                            );
                            rs[mi].dispatch(enc);
                        }
                    } else {
                        for i in 0..m {
                            let ids_off = ids_at + i * max_slots;
                            let gate_row = gate_at + i * max_slots * max_ffn;
                            let up_row = up_at + i * max_slots * max_ffn;
                            let x_off = h_at + i * hidden;
                            enc.set_compute_pipeline_state(&states[0]);
                            enc.set_buffer(0, Some(&gpu.chunks[mats[0].chunk].buf), 0);
                            enc.set_buffer(1, Some(y), e(x_off));
                            enc.set_buffer(2, Some(y), e(gate_row));
                            enc.set_bytes(3, 4, &a as *const u32 as *const _);
                            enc.set_bytes(4, 4, &b as *const u32 as *const _);
                            enc.set_bytes(5, 8, &mats[0].w_off as *const u64 as *const _);
                            enc.set_buffer(6, Some(y), e(ids_off));
                            let idx = GpuIdxArgs {
                                stride: strides[0],
                                slots: *n_used as u32,
                                x_stride: 0,
                                ids_stride: 0,
                                x_row_stride: 0,
                                y_row_stride: 0,
                                n_rows: 0,
                            };
                            enc.set_bytes(
                                7,
                                std::mem::size_of::<GpuIdxArgs>() as u64,
                                &idx as *const GpuIdxArgs as *const _,
                            );
                            dispatch_mv_indexed(enc, &mats[0], hidden, *expert_ffn, *n_used);
                            enc.set_compute_pipeline_state(&states[1]);
                            enc.set_buffer(0, Some(&gpu.chunks[mats[1].chunk].buf), 0);
                            enc.set_buffer(1, Some(y), e(x_off));
                            enc.set_buffer(2, Some(y), e(up_row));
                            enc.set_bytes(3, 4, &a as *const u32 as *const _);
                            enc.set_bytes(4, 4, &b as *const u32 as *const _);
                            enc.set_bytes(5, 8, &mats[1].w_off as *const u64 as *const _);
                            enc.set_buffer(6, Some(y), e(ids_off));
                            let idx = GpuIdxArgs {
                                stride: strides[1],
                                slots: *n_used as u32,
                                x_stride: 0,
                                ids_stride: 0,
                                x_row_stride: 0,
                                y_row_stride: 0,
                                n_rows: 0,
                            };
                            enc.set_bytes(
                                7,
                                std::mem::size_of::<GpuIdxArgs>() as u64,
                                &idx as *const GpuIdxArgs as *const _,
                            );
                            dispatch_mv_indexed(enc, &mats[1], hidden, *expert_ffn, *n_used);
                        }
                    }
                    bar(enc);
                    if !*sw_fused {
                        // One swiglu over ALL expert rows (contiguous uniform
                        // blocks), and one over the shared expert's rows.
                        enc.set_compute_pipeline_state(&swiglu_state);
                        enc.set_buffer(0, Some(y), e(gate_at));
                        enc.set_buffer(1, Some(y), e(up_at));
                        let n32 = (m * n_slots * *expert_ffn) as u32;
                        enc.set_bytes(2, 4, &n32 as *const u32 as *const _);
                        enc.dispatch_thread_groups(
                            MTLSize::new((n32 as u64).div_ceil(256), 1, 1),
                            MTLSize::new(256, 1, 1),
                        );
                        if shared.is_some() {
                            enc.set_buffer(0, Some(y), e(sg_gate_at));
                            enc.set_buffer(1, Some(y), e(sg_up_at));
                            let nsg = (m * *expert_ffn) as u32;
                            enc.set_bytes(2, 4, &nsg as *const u32 as *const _);
                            enc.dispatch_thread_groups(
                                MTLSize::new((nsg as u64).div_ceil(256), 1, 1),
                                MTLSize::new(256, 1, 1),
                            );
                        }
                        bar(enc);
                    }
                    // Stage 3: down projections (the fused-swiglu variants
                    // read the up block through buffer 8).
                    let a2 = *expert_ffn as u32;
                    let b2 = hidden as u32;
                    if let Some(rs) = &t_moe_rows[li] {
                        if *sw_fused {
                            enc.set_buffer(8, Some(y), e(up_at));
                        }
                        enc.set_compute_pipeline_state(&rs[2].state);
                        enc.set_buffer(0, Some(&gpu.chunks[mats[2].chunk].buf), 0);
                        enc.set_buffer(1, Some(y), e(gate_at));
                        enc.set_buffer(2, Some(y), e(downo_at));
                        enc.set_bytes(3, 4, &a2 as *const u32 as *const _);
                        enc.set_bytes(4, 4, &b2 as *const u32 as *const _);
                        enc.set_bytes(5, 8, &mats[2].w_off as *const u64 as *const _);
                        enc.set_buffer(6, Some(y), e(ids_at));
                        let idx = GpuIdxArgs {
                            stride: strides[2],
                            slots: *n_used as u32,
                            x_stride: *expert_ffn as u32,
                            ids_stride: max_slots as u32,
                            x_row_stride: (max_slots * max_ffn) as u32,
                            y_row_stride: (max_slots * hidden) as u32,
                            n_rows: m as u32,
                        };
                        enc.set_bytes(
                            7,
                            std::mem::size_of::<GpuIdxArgs>() as u64,
                            &idx as *const GpuIdxArgs as *const _,
                        );
                        rs[2].dispatch(enc);
                    } else {
                        for i in 0..m {
                            let ids_off = ids_at + i * max_slots;
                            let gate_row = gate_at + i * max_slots * max_ffn;
                            let up_row = up_at + i * max_slots * max_ffn;
                            let downo_row = downo_at + i * max_slots * hidden;
                            if *sw_fused {
                                enc.set_buffer(8, Some(y), e(up_row));
                            }
                            enc.set_compute_pipeline_state(&states[2]);
                            enc.set_buffer(0, Some(&gpu.chunks[mats[2].chunk].buf), 0);
                            enc.set_buffer(1, Some(y), e(gate_row));
                            enc.set_buffer(2, Some(y), e(downo_row));
                            enc.set_bytes(3, 4, &a2 as *const u32 as *const _);
                            enc.set_bytes(4, 4, &b2 as *const u32 as *const _);
                            enc.set_bytes(5, 8, &mats[2].w_off as *const u64 as *const _);
                            enc.set_buffer(6, Some(y), e(ids_off));
                            let idx = GpuIdxArgs {
                                stride: strides[2],
                                slots: *n_used as u32,
                                x_stride: *expert_ffn as u32,
                                ids_stride: 0,
                                x_row_stride: 0,
                                y_row_stride: 0,
                                n_rows: 0,
                            };
                            enc.set_bytes(
                                7,
                                std::mem::size_of::<GpuIdxArgs>() as u64,
                                &idx as *const GpuIdxArgs as *const _,
                            );
                            dispatch_mv_indexed(enc, &mats[2], *expert_ffn, hidden, *n_used);
                        }
                    }
                    // The shared expert's down projection as one TILE matvec
                    // over all rows (the fused-swiglu variant reads the up
                    // rows through buffer 8).
                    if let (Some((smats, _)), Some(tsh)) = (shared, t_shared[li].as_ref()) {
                        if *sw_fused {
                            enc.set_buffer(8, Some(y), e(sg_up_at));
                        }
                        matvec(
                            enc,
                            &tsh[2],
                            &smats[2],
                            *expert_ffn,
                            hidden,
                            sg_gate_at,
                            sg_down_at,
                        );
                    }
                    bar(enc);
                    // Stage 4: the combine over ALL rows in ONE dispatch
                    // (moe_combine_rows; it OVERWRITES delta with the FFN
                    // output - the wo in delta is already absorbed into x,
                    // folding it again double-counts). The shared expert rides
                    // in its own regions: sig_last 0 = none, 1 = sigmoid gate,
                    // 2 = weight 1.
                    let comb_shared = if shared.is_none() {
                        0u32
                    } else if shared_gate.is_some() {
                        1
                    } else {
                        2
                    };
                    enc.set_compute_pipeline_state(&combine_rows_state);
                    enc.set_buffer(0, Some(y), e(downo_at));
                    enc.set_buffer(1, Some(y), e(wts_at));
                    enc.set_buffer(2, Some(y), e(delta_at));
                    let n = hidden as u32;
                    enc.set_bytes(3, 4, &n as *const u32 as *const _);
                    enc.set_bytes(4, 4, &(*n_used as u32) as *const u32 as *const _);
                    enc.set_bytes(5, 4, &comb_shared as *const u32 as *const _);
                    enc.set_bytes(6, 4, &(max_slots as u32) as *const u32 as *const _);
                    enc.set_buffer(7, Some(y), e(sgate_at));
                    enc.set_buffer(8, Some(y), e(sg_down_at));
                    enc.dispatch_thread_groups(
                        MTLSize::new((hidden as u64).div_ceil(256), m as u64, 1),
                        MTLSize::new(256, 1, 1),
                    );
                    bar(enc);
                    // Router selection and combine each dispatch once.
                    let matrix_calls = if t_moe_rows[li].is_some() {
                        1
                    } else {
                        m as u64
                    };
                    let shared_calls = u64::from(shared.is_some());
                    dispatched += 2
                        + 3 * (matrix_calls + shared_calls)
                        + u64::from(!*sw_fused) * (1 + shared_calls)
                        + u64::from(shared_gate.is_some());
                }
            }
        }
        // Prompt prefill normalizes and projects only the last row. Earlier
        // rows have already populated all attention and recurrent caches.
        let last = (m - output_rows) * hidden;
        norm_rows(enc, &out_norm, last, output_rows, 2 * layers.len());
        dispatched += 1;
        bar(enc);
        matvec(
            enc,
            &t_out,
            &out_mat,
            hidden,
            vocab,
            h_at + last,
            out_logits_at,
        );
        let winners = if verify { m } else { 0 };
        if verify {
            bar(enc);
        }
        for i in 0..winners {
            let slot = amax_at + i * (64 * 2 + 1);
            enc.set_compute_pipeline_state(&argmax_state);
            enc.set_buffer(0, Some(y), e(out_logits_at + i * vocab));
            let v32 = vocab as u32;
            enc.set_bytes(1, 4, &v32 as *const u32 as *const _);
            enc.set_buffer(2, Some(y), e(slot));
            enc.dispatch_thread_groups(MTLSize::new(64, 1, 1), MTLSize::new(256, 1, 1));
            bar(enc);
            enc.set_compute_pipeline_state(&argmax_final_state);
            enc.set_buffer(0, Some(y), e(slot));
            let np = 64u32;
            enc.set_bytes(1, 4, &np as *const u32 as *const _);
            enc.set_buffer(2, Some(y), e(slot + 64 * 2));
            enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(32, 1, 1));
            bar(enc);
        }
        enc.end_encoding();
        ENCODE_NS.fetch_add(t_encode.elapsed().as_nanos() as u64, Ordering::Relaxed);

        let t_wait = std::time::Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        note_gpu_times(cmd);
        WAIT_NS.fetch_add(t_wait.elapsed().as_nanos() as u64, Ordering::Relaxed);
        CALLS.fetch_add(1, Ordering::Relaxed);
        DISPATCHES.fetch_add(dispatched + 1 + 2 * winners as u64, Ordering::Relaxed);
        if crate::command::command_failed(cmd) {
            return Err("Metal multi-row command failed");
        }
        if !verify {
            // SAFETY: the command completed and the arena reserves exactly
            // one output row for prompt prefill at this f32 offset.
            let logits = unsafe {
                let yp = gpu.y_arena.contents() as *const f32;
                std::slice::from_raw_parts(yp.add(out_logits_at), vocab).to_vec()
            };
            return Ok(TokenOut::Logits(logits));
        }

        let mut argmax = Vec::with_capacity(m);
        let mut hidden_rows = vec![0f32; m * hidden];
        // SAFETY: `cmd` was committed and waited. Row `i`'s winner sits at
        // `amax_at + i * 129 + 128`, inside the `align(m * (64 * 2 + 1))` argmax
        // region (f32-unit offset, so the u32 read is aligned), and `h_at` heads the
        // `align(m * hidden)` region copied into `hidden_rows` of `m * hidden`.
        unsafe {
            let yp = gpu.y_arena.contents() as *const f32;
            for i in 0..m {
                argmax.push((yp.add(amax_at + i * (64 * 2 + 1) + 64 * 2) as *const u32).read());
            }
            std::ptr::copy_nonoverlapping(yp.add(h_at), hidden_rows.as_mut_ptr(), m * hidden);
        }
        Ok(TokenOut::Rows {
            argmax,
            hidden: hidden_rows,
        })
    });
    Some(out)
}
