//! The stages of one token in one Metal pass.
//!
//! `decode_steps` owns the step and layer loops and calls the stages of
//! [`TokenPass`] in order. The pass holds what stays fixed for the whole
//! command: weights, pipelines and arena offsets. What changes while encoding
//! lives in [`TokenEncoder`].

use super::*;

/// MoE output that is not summed yet. It is deferred into the next residual
/// norm: the following layer's attention norm, or the final one.
#[derive(Clone, Copy)]
pub(super) struct Combine {
    slots: u32,
    /// How the last slot is weighted: 0 routed, 1 raw gate logit
    /// (qwen35moe), 2 a shared expert with weight one.
    sig_last: u32,
}

/// Everything that stays fixed while one command is encoded.
pub(super) struct TokenPass<'a> {
    pub(super) gpu: &'a Gpu,
    req: &'a TokenReq<'a>,
    local: Option<LocalAttention<'a>>,
    excluded: &'a [u32],
    rope: &'a [[f32; 2]],
    embed: Option<GpuEmbed>,
    out_norm: NormRef,
    out_mat: MatRef,
    out_state: ComputePipelineState,
    st: TokenStates,
    at: TokenArena,
    hidden: usize,
    q_dim: usize,
    kv: usize,
    /// Threadgroup width of the plain projections.
    mv_width: u64,
    chain: bool,
}

impl<'a> TokenPass<'a> {
    /// Resolve pipelines, reserve the arena and place the inputs. `results`
    /// is the number of greedy tokens to keep, zero for a single token.
    pub(super) fn prepare(
        gpu: &'a mut Gpu,
        req: &'a TokenReq<'a>,
        shape: &'a TokenShape<'a>,
        resolved: &CachedDecodeLayers,
        local: Option<LocalAttention<'a>>,
        excluded: &'a [u32],
        results: usize,
    ) -> Option<Self> {
        let hidden = shape.hidden;
        let chain = results > 0;
        let out_norm = resolve_norm(gpu, req.output_norm, hidden)?;
        let out_mat = resolve(gpu, req.output.0, req.output.1)?;
        let out_state = gpu
            .pipeline(
                out_mat.vector_kernel(hidden),
                1,
                lanes_per_row(out_mat.ty, hidden),
            )?
            .to_owned();
        let st = TokenStates::resolve(gpu, req, shape, chain, !excluded.is_empty())?;
        let embed = if req.x.is_empty() {
            Some(GpuEmbed::resolve(gpu, req, hidden)?)
        } else {
            None
        };
        let max_split = if st.tiled.is_some() {
            32
        } else {
            split_count(shape.end)
        };
        let at = TokenArena::layout(req, shape, resolved, max_split, results)?;
        gpu.ensure_arenas(4096, at.total.checked_mul(4)?);

        // The seed and all greedy results share one arena region. The last
        // step writes at.tok + steps. Only the initial delta is zeroed by CPU.
        // SAFETY: `ensure_arenas` above sized the shared y_arena for every offset
        // used here (x, tok, history, argmax, logits), and the GPU lock is
        // held so no command reads these regions concurrently.
        unsafe {
            let yp = gpu.y_arena.contents() as *mut f32;
            if let Some(embed) = &embed {
                *(yp.add(at.tok) as *mut u32) = embed.seed;
            } else {
                std::ptr::copy_nonoverlapping(req.x.as_ptr(), yp.add(at.x), hidden);
            }
            if shape.sandwich {
                // SAFETY: both slices and the arena extent are checked above.
                copy_post_norms(
                    req,
                    hidden,
                    std::slice::from_raw_parts_mut(yp.add(at.post), at.total - at.post),
                )?;
            }
            std::ptr::write_bytes(yp.add(at.delta), 0, hidden);
            std::ptr::write_bytes(yp.add(at.flag), 0, 1);
            std::ptr::write_bytes(yp.add(at.ctr), 0, 1);
            // The shared expert's combine weight is a constant 1 in the slot past
            // the router-written ones - unless every layer carries qwen35moe's
            // gate projection, whose matvec overwrites it during the token.
            if let Some(n_used) = resolved.layers.iter().find_map(|l| match &l.ffn {
                FfnRefs::Moe(MoeRefs {
                    n_used,
                    shared: Some(_),
                    shared_gate: None,
                    ..
                }) => Some(*n_used),
                _ => None,
            }) {
                *yp.add(at.wts + n_used) = 1.0;
            }
        }
        // Two SIMD groups per threadgroup expose more parallel work on
        // dense projections. The lane mapping and reduction order stay fixed.
        let mv_width = if resolved.max_expert == 0 && !chain {
            crate::runtime::get().dense_mv_tg
        } else {
            mv_tg()
        };
        Some(Self {
            gpu,
            req,
            local,
            excluded,
            rope: &shape.rope,
            embed,
            out_norm,
            out_mat,
            out_state,
            st,
            at,
            hidden,
            q_dim: shape.q_dim,
            kv: shape.kv,
            mv_width,
            chain,
        })
    }

    /// One plain matvec: in and out are arena element offsets.
    #[allow(clippy::too_many_arguments)]
    fn matvec(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        state: &ComputePipelineState,
        mat: &MatRef,
        n_in: usize,
        n_out: usize,
        x: usize,
        y: usize,
    ) {
        self.gpu.bind_matvec(enc, state, mat, n_in, n_out, x, y);
        dispatch_mv_tg(enc, mat.ty, n_in, n_out, self.mv_width);
    }

    /// Project the selected experts: matrix `i` of gate, up and down. The
    /// grid covers all slots, `x_stride` separates their inputs.
    fn experts(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        moe: &MoeRefs,
        i: usize,
        (n_in, x, x_stride): (usize, usize, usize),
        (n_out, y): (usize, usize),
    ) {
        let mat = &moe.mats[i];
        let idx = GpuIdxArgs::one_row(moe.strides[i], moe.n_used, x_stride);
        let ids = self.at.ids;
        self.gpu
            .bind_experts(enc, &moe.states[i], mat, n_in, n_out, x, y, ids, idx);
        dispatch_mv_indexed(enc, mat, n_in, n_out, moe.n_used);
    }

    /// Dequantize the token's embedding row into `x`.
    pub(super) fn embed(&self, enc: &mut TokenEncoder, step: usize) {
        let Some(embed) = &self.embed else {
            return;
        };
        let Self {
            gpu, at, hidden, ..
        } = *self;
        let y = &gpu.y_arena;
        enc.set_compute_pipeline_state(&self.st.embed);
        enc.set_buffer(0, Some(&gpu.chunks[embed.chunk].buf), 0);
        enc.set_buffer(1, Some(y), byte_off(at.x));
        let h_u = hidden as u32;
        enc.set_bytes(2, 4, &h_u as *const u32 as *const _);
        enc.set_bytes(3, 8, &embed.base as *const u64 as *const _);
        enc.set_bytes(4, 4, &embed.row_bytes as *const u32 as *const _);
        enc.set_bytes(5, 4, &embed.fmt as *const u32 as *const _);
        enc.set_buffer(6, Some(y), byte_off(at.tok + step));
        let tok_idx = 0u32;
        enc.set_bytes(7, 4, &tok_idx as *const u32 as *const _);
        let n_tg = crate::gpu::common::embed_row_groups(embed.fmt, hidden) as u64;
        enc.dispatch_thread_groups(MTLSize::new(n_tg, 1, 1), MTLSize::new(32, 1, 1));
        if step != 0 && self.st.embedding_norm.is_none() {
            enc.set_compute_pipeline_state(&self.st.zero);
            enc.set_buffer(0, Some(y), byte_off(at.delta));
            gpu.dispatch_elements(enc, 1, hidden);
            enc.dispatched += 1;
        }
        enc.barrier(Drain::Other);
        enc.dispatched += 1;
    }

    /// h = rmsnorm(x + delta) * norm; x absorbs delta. `stage` counts the
    /// norms of a token: two per layer, then the final one.
    ///
    /// Each Gemma branch ends with a post-norm. Fold it into the next
    /// residual update, including the one before the output head. At the
    /// input embedding there is no preceding branch.
    fn resnorm(&self, enc: &metal::ComputeCommandEncoderRef, norm: &NormRef, stage: usize) {
        let Self {
            gpu,
            req,
            at,
            hidden,
            ..
        } = *self;
        let y = &gpu.y_arena;
        if let Some((state, scale)) = self.st.embedding_norm.as_ref().filter(|_| stage == 0) {
            enc.set_compute_pipeline_state(state);
            enc.set_bytes(1, 4, (scale as *const f32).cast());
        } else {
            if let Some(state) = self.st.sandwich.as_ref().filter(|_| stage > 0) {
                enc.set_compute_pipeline_state(state);
                enc.set_buffer(6, Some(y), byte_off(at.post + (stage - 1) * hidden));
            } else {
                enc.set_compute_pipeline_state(&self.st.resnorm);
            }
            enc.set_buffer(1, Some(y), byte_off(at.delta));
        }
        gpu.bind_norm(enc, norm, at.x, at.h, hidden, req.eps);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// The signalling form: publishes `epoch` to the flag word instead of
    /// relying on the barrier the caller then skips.
    fn resnorm_sig(&self, enc: &metal::ComputeCommandEncoderRef, norm: &NormRef, epoch: u32) {
        let Self {
            gpu,
            req,
            at,
            hidden,
            ..
        } = *self;
        let y = &gpu.y_arena;
        enc.set_compute_pipeline_state(&self.st.resnorm_sig);
        enc.set_buffer(1, Some(y), byte_off(at.delta));
        gpu.bind_norm(enc, norm, at.x, at.h, hidden, req.eps);
        enc.set_buffer(6, Some(y), byte_off(at.flag));
        enc.set_bytes(7, 4, &epoch as *const u32 as *const _);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// The norm at the head of a layer half, ordered by a barrier or, under
    /// `normflag`, by the flag that the following projections wait on.
    fn layer_norm(&self, enc: &TokenEncoder, normflag: bool, norm: &NormRef, stage: usize) {
        if normflag {
            let epoch = stage as u32 + 1;
            self.resnorm_sig(enc, norm, epoch);
            enc.set_buffer(9, Some(&self.gpu.y_arena), byte_off(self.at.flag));
            enc.set_bytes(10, 4, &epoch as *const u32 as *const _);
            if probe_skip("keepbar") {
                enc.barrier(Drain::Norm);
            }
        } else {
            self.resnorm(enc, norm, stage);
            enc.barrier(Drain::Norm);
        }
    }

    /// The MoE combine: delta = sum over slots of wts[s] * down[s].
    fn combine(&self, enc: &metal::ComputeCommandEncoderRef, c: Combine) {
        let Self {
            gpu, at, hidden, ..
        } = *self;
        let y = &gpu.y_arena;
        enc.set_compute_pipeline_state(&self.st.combine);
        enc.set_buffer(0, Some(y), byte_off(at.downo));
        enc.set_buffer(1, Some(y), byte_off(at.wts));
        enc.set_buffer(2, Some(y), byte_off(at.delta));
        enc.set_bytes(4, 4, &c.slots as *const u32 as *const _);
        enc.set_bytes(5, 4, &c.sig_last as *const u32 as *const _);
        gpu.dispatch_elements(enc, 3, hidden);
    }

    /// residual_norm with the combine folded in: one dispatch and one
    /// barrier less per MoE layer boundary.
    fn combine_resnorm(&self, enc: &metal::ComputeCommandEncoderRef, norm: &NormRef, c: Combine) {
        let Self {
            gpu,
            req,
            at,
            hidden,
            ..
        } = *self;
        let y = &gpu.y_arena;
        enc.set_compute_pipeline_state(&self.st.combine_resnorm);
        gpu.bind_norm(enc, norm, at.x, at.h, hidden, req.eps);
        enc.set_buffer(6, Some(y), byte_off(at.downo));
        enc.set_buffer(7, Some(y), byte_off(at.wts));
        enc.set_bytes(8, 4, &c.slots as *const u32 as *const _);
        enc.set_bytes(9, 4, &c.sig_last as *const u32 as *const _);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
    }

    /// Normalize the input of a layer's attention half. A deferred combine
    /// folds into the norm kernel; the normflag path keeps the separate
    /// combine (its norm has no fused sig variant).
    pub(super) fn attention_norm(
        &self,
        enc: &mut TokenEncoder,
        li: usize,
        refs: &LayerRefs,
        deferred: Option<Combine>,
    ) {
        match deferred {
            Some(c) if !refs.normflag => {
                self.combine_resnorm(enc, &refs.attn_norm, c);
                enc.barrier(Drain::Norm);
            }
            deferred => {
                if let Some(c) = deferred {
                    self.combine(enc, c);
                    enc.barrier(Drain::Other);
                }
                self.layer_norm(enc, refs.normflag, &refs.attn_norm, 2 * li);
            }
        }
        enc.mark("resnorm");
    }

    /// The gated-delta-net branch replaces the whole attention half.
    pub(super) fn gated_delta(&self, enc: &mut TokenEncoder, l: &TokenLayer, g: &GdnRefs) {
        let Self {
            gpu,
            req,
            at,
            hidden,
            ..
        } = *self;
        let (y, st) = (&gpu.y_arena, &self.st);
        let tg = &l.gdn.as_ref().expect("gdn refs without gdn layer");
        let ssm_buf = &req.ssm.expect("gdn layer without ssm region").buf;
        if !probe_skip("qkv") {
            self.matvec(
                enc,
                &g.states[0],
                &g.mats[0],
                hidden,
                g.channels,
                at.h,
                at.gqkv,
            );
            self.matvec(
                enc,
                &g.states[1],
                &g.mats[1],
                hidden,
                g.value_dim,
                at.h,
                at.gz,
            );
            self.matvec(
                enc,
                &g.states[2],
                &g.mats[2],
                hidden,
                g.heads_v as usize,
                at.h,
                at.gab,
            );
            self.matvec(
                enc,
                &g.states[3],
                &g.mats[3],
                hidden,
                g.heads_v as usize,
                at.h,
                at.gab + g.heads_v as usize,
            );
        }
        enc.barrier(Drain::Attention);
        enc.mark("qkv");
        if !probe_skip("attend") {
            // Depthwise conv (+silu), updating the window in place.
            enc.set_compute_pipeline_state(&st.gdn_conv);
            enc.set_buffer(0, Some(y), byte_off(at.gqkv));
            enc.set_buffer(1, Some(ssm_buf), 0);
            enc.set_buffer(2, Some(&gpu.chunks[g.conv1d.chunk].buf), g.conv1d.off);
            let cargs = GdnConvArgs {
                channels: g.channels as u32,
                d_conv: g.d_conv,
                pad0: 0,
                pad1: 0,
                conv_off: g.conv_off,
            };
            enc.set_bytes(
                3,
                std::mem::size_of::<GdnConvArgs>() as u64,
                &cargs as *const GdnConvArgs as *const _,
            );
            enc.dispatch_thread_groups(
                MTLSize::new((g.channels as u64).div_ceil(256), 1, 1),
                MTLSize::new(256, 1, 1),
            );
            enc.memory_barrier_with_resources(&[y, ssm_buf]);
            // The recurrence, l2 norms folded in, state in place.
            enc.set_compute_pipeline_state(&st.gdn_step);
            enc.set_buffer(0, Some(ssm_buf), 0);
            enc.set_buffer(1, Some(y), byte_off(at.gqkv));
            enc.set_buffer(2, Some(y), byte_off(at.gab));
            let sargs = GdnStepArgs {
                heads_k: g.heads_k,
                heads_v: g.heads_v,
                d: g.d,
                key_dim: g.heads_k * g.d,
                eps: req.eps,
                pad0: 0,
                state_off: g.state_off,
            };
            enc.set_bytes(
                3,
                std::mem::size_of::<GdnStepArgs>() as u64,
                &sargs as *const GdnStepArgs as *const _,
            );
            enc.set_bytes(4, (tg.a.len() * 4) as u64, tg.a.as_ptr() as *const _);
            enc.set_bytes(5, (tg.dt.len() * 4) as u64, tg.dt.as_ptr() as *const _);
            enc.set_buffer(6, Some(y), byte_off(at.gy));
            enc.dispatch_thread_groups(
                MTLSize::new((g.d / 4) as u64, g.heads_v as u64, 1),
                MTLSize::new(32, 4, 1),
            );
            enc.memory_barrier_with_resources(&[y, ssm_buf]);
            // Gated rmsnorm over the head outputs, times silu(z).
            enc.set_compute_pipeline_state(&st.gdn_norm);
            enc.set_buffer(0, Some(y), byte_off(at.gy));
            enc.set_buffer(1, Some(y), byte_off(at.gz));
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
                MTLSize::new(g.heads_v as u64, 1, 1),
                MTLSize::new(32, 1, 1),
            );
        }
        enc.mark("attend");
        enc.barrier(Drain::Attention);
        // ssm_out straight into delta.
        if !probe_skip("qkv") {
            self.matvec(
                enc,
                &g.states[4],
                &g.mats[4],
                g.value_dim,
                hidden,
                at.gy,
                at.delta,
            );
        }
        enc.barrier(Drain::Attention);
        enc.mark("wo");
    }

    /// Query, key and value projections of `h`.
    pub(super) fn project_qkv(
        &self,
        enc: &mut TokenEncoder,
        li: usize,
        l: &TokenLayer,
        refs: &LayerRefs,
    ) {
        let Self {
            gpu,
            at,
            hidden,
            kv,
            ..
        } = *self;
        let (y, st, decode_tg) = (&gpu.y_arena, &self.st, self.mv_width);
        let amats = refs.mats.as_ref().expect("attention layer without mats");
        let astates = refs
            .mat_states
            .as_ref()
            .expect("attention layer without mat states");
        if !probe_skip("qkv") {
            // One dispatch for wq+wk+wv when the layout is the
            // Q4_K_M one (q4k/q4k/q6k, even row splits); opt-in -
            // see qkv_mv_fuse.
            let fused_qkv = qkv_mv_fuse()
                && !refs.normflag
                && amats[0].kernel == "matvec_q4_k_mv"
                && amats[1].kernel == "matvec_q4_k_mv"
                && amats[2].kernel == "matvec_q6_k_mv"
                && l.wq.2 % 2 == 0
                && kv % 2 == 0;
            if fused_qkv {
                if li == 0 && debug_qkv() {
                    eprintln!("debug-qkv: decode fused qkv matvec_qkv_q4k_q6k");
                }
                let args = GpuMvQkvArgs {
                    n_in: hidden as u32,
                    n_q: l.wq.2 as u32,
                    n_k: kv as u32,
                    n_v: kv as u32,
                    wq_off: amats[0].w_off,
                    wk_off: amats[1].w_off,
                    wv_off: amats[2].w_off,
                    q_off: byte_off(at.q),
                    k_off: byte_off(at.k),
                    v_off: byte_off(at.v),
                };
                enc.set_compute_pipeline_state(&st.qkv_mv);
                enc.set_buffer(0, Some(&gpu.chunks[amats[0].chunk].buf), 0);
                enc.set_buffer(1, Some(&gpu.chunks[amats[1].chunk].buf), 0);
                enc.set_buffer(2, Some(&gpu.chunks[amats[2].chunk].buf), 0);
                enc.set_buffer(3, Some(y), byte_off(at.h));
                enc.set_buffer(4, Some(y), 0);
                enc.set_bytes(
                    5,
                    std::mem::size_of::<GpuMvQkvArgs>() as u64,
                    &args as *const GpuMvQkvArgs as *const _,
                );
                let rows = (l.wq.2 + 2 * kv) as u64;
                enc.dispatch_thread_groups(
                    MTLSize::new((rows * 16).div_ceil(decode_tg), 1, 1),
                    MTLSize::new(decode_tg, 1, 1),
                );
            } else {
                self.matvec(enc, &astates[0], &amats[0], hidden, l.wq.2, at.h, at.q);
                self.matvec(enc, &astates[1], &amats[1], hidden, kv, at.h, at.k);
                self.matvec(enc, &astates[2], &amats[2], hidden, kv, at.h, at.v);
            }
        }
        enc.barrier(Drain::Attention);
        enc.mark("qkv");
    }

    /// Normalize and rotate q and k, store k and v in the cache, then attend
    /// over every cached position.
    pub(super) fn attend(
        &self,
        enc: &mut TokenEncoder,
        step: usize,
        l: &TokenLayer,
        refs: &LayerRefs,
    ) {
        if !probe_skip("attend") {
            if self.req.head_dim == 256 {
                self.attend_wide(enc, step, l);
            } else {
                self.attend_heads(enc, step, l, refs);
            }
        }
        enc.mark("attend");
        enc.barrier(Drain::Attention);
    }

    /// One rotary row per position.
    fn rope_row<'t>(&self, table: &'t [[f32; 2]], step: usize) -> &'t [[f32; 2]] {
        let pairs = self.req.rot_dim / 2;
        &table[step * pairs..(step + 1) * pairs]
    }

    /// head_dim-256 path: qk_prep256 deinterleaves the fused gate and
    /// writes normed q to `qn`; the attention kernels run the scores; the
    /// sigmoid gate lands before wo.
    fn attend_wide(&self, enc: &TokenEncoder, step: usize, l: &TokenLayer) {
        let Self {
            gpu,
            req,
            at,
            q_dim,
            ..
        } = *self;
        let (y, st) = (&gpu.y_arena, &self.st);
        let pos = req.pos + step;
        let (rope_row, skip) = if l.swa_rope {
            let local = self.local.expect("local rotary table was validated");
            (
                self.rope_row(local.rope, step),
                (pos + 1).saturating_sub(local.window),
            )
        } else {
            (self.rope_row(self.rope, step), 0)
        };
        enc.set_compute_pipeline_state(&st.qk_prep256);
        enc.set_buffer(0, Some(y), byte_off(at.q));
        enc.set_buffer(1, Some(y), byte_off(at.k));
        enc.set_buffer(2, Some(y), byte_off(at.v));
        enc.set_buffer(3, Some(&req.cache.buf), 0);
        let args = QkPrep256Args {
            n_heads: req.n_heads as u32,
            n_kv_heads: req.n_kv_heads as u32,
            kv_dim: req.kv_dim as u32,
            eps: req.eps,
            pos: pos as u32,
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
            std::mem::size_of::<QkPrep256Args>() as u64,
            &args as *const QkPrep256Args as *const _,
        );
        let ones = [1.0f32; 256];
        let qw = l.q_norm.unwrap_or(&ones);
        let kw = l.k_norm.unwrap_or(&ones);
        enc.set_bytes(5, (256 * 4) as u64, qw.as_ptr() as *const _);
        enc.set_bytes(6, (256 * 4) as u64, kw.as_ptr() as *const _);
        enc.set_bytes(
            7,
            (rope_row.len() * 8) as u64,
            rope_row.as_ptr() as *const _,
        );
        enc.set_buffer(8, Some(y), byte_off(at.qn));
        enc.set_buffer(9, Some(y), byte_off(at.qgate));
        enc.dispatch_thread_groups(
            MTLSize::new((req.n_heads + 2 * req.n_kv_heads) as u64, 1, 1),
            MTLSize::new(32, 1, 1),
        );
        enc.memory_barrier_with_resources(&[y, &req.cache.buf]);
        let start = skip * req.kv_dim;
        gpu.bind_kv(enc, req, l.k_off + start, l.v_off + start);
        enc.set_buffer(2, Some(y), byte_off(at.qn));
        let visible = (pos + 1 - skip) as u32;
        enc.set_bytes(6, 4, &visible as *const u32 as *const _);
        if let Some((tiles, merge)) = st.tiled.as_ref().filter(|_| pos >= 255) {
            let (groups, parts, lead) = window_tiles(pos + 1, skip);
            enc.set_compute_pipeline_state(tiles);
            enc.set_buffer(3, Some(y), byte_off(at.sp_acc));
            enc.set_buffer(11, Some(y), byte_off(at.sp_md));
            enc.set_bytes(12, 4, (&(parts as u32) as *const u32).cast());
            enc.set_bytes(13, 4, (&(lead as u32) as *const u32).cast());
            enc.dispatch_thread_groups(
                MTLSize::new((req.n_heads * parts) as u64, 1, 1),
                MTLSize::new((groups * 32) as u64, 1, 1),
            );
            enc.memory_barrier_with_resources(&[y]);
            enc.set_compute_pipeline_state(merge);
            enc.set_buffer(0, Some(y), byte_off(at.sp_acc));
            enc.set_buffer(1, Some(y), byte_off(at.sp_md));
            enc.set_buffer(2, Some(y), byte_off(at.attn));
            enc.set_bytes(3, 4, (&(parts as u32) as *const u32).cast());
            enc.dispatch_thread_groups(
                MTLSize::new(req.n_heads as u64, 1, 1),
                MTLSize::new(512, 1, 1),
            );
        } else if split_count(pos + 1) > 1 {
            self.split_attention(enc, split_count(pos + 1));
        } else {
            enc.set_compute_pipeline_state(&st.attend256);
            enc.set_buffer(3, Some(y), byte_off(at.attn));
            enc.dispatch_thread_groups(
                MTLSize::new(req.n_heads as u64, 1, 1),
                MTLSize::new(512, 1, 1),
            );
        }
        if l.gate_in_q {
            enc.memory_barrier_with_resources(&[y]);
            gpu.gate_heads(enc, &st.gate_mul, at.attn, at.qgate, q_dim);
        }
    }

    /// 64- and 128-wide heads.
    fn attend_heads(&self, enc: &TokenEncoder, step: usize, l: &TokenLayer, refs: &LayerRefs) {
        let Self { gpu, req, at, .. } = *self;
        let (y, st, hd) = (&gpu.y_arena, &self.st, req.head_dim);
        let pos = req.pos + step;
        let rope_row = self.rope_row(self.rope, step);
        enc.set_compute_pipeline_state(&st.qk_prep);
        enc.set_buffer(0, Some(y), byte_off(at.q));
        enc.set_buffer(1, Some(y), byte_off(at.k));
        enc.set_buffer(2, Some(y), byte_off(at.v));
        enc.set_buffer(3, Some(&req.cache.buf), 0);
        let args = QkPrepArgs {
            n_heads: req.n_heads as u32,
            n_kv_heads: req.n_kv_heads as u32,
            head_dim: hd as u32,
            kv_dim: req.kv_dim as u32,
            eps: req.eps,
            pos: pos as u32,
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
        let ones = [1.0f32; ATTN_HEAD_DIM];
        let qw = l.q_norm.unwrap_or(&ones);
        let kw = l.k_norm.unwrap_or(&ones);
        enc.set_bytes(5, (hd * 4) as u64, qw.as_ptr() as *const _);
        enc.set_bytes(6, (hd * 4) as u64, kw.as_ptr() as *const _);
        enc.set_bytes(
            7,
            (rope_row.len() * 8) as u64,
            rope_row.as_ptr() as *const _,
        );
        // Bias buffers: real F32 regions when the model has them, any
        // valid buffer otherwise (the kernel skips them on has_bias == 0).
        let dummy = &gpu.chunks[refs.attn_norm.chunk].buf;
        for (index, b) in [(8u64, &refs.q_bias), (9, &refs.k_bias), (10, &refs.v_bias)] {
            match b {
                Some(r) => enc.set_buffer(index, Some(&gpu.chunks[r.chunk].buf), r.off),
                None => enc.set_buffer(index, Some(dummy), 0),
            }
        }
        enc.dispatch_thread_groups(
            MTLSize::new((req.n_heads + 2 * req.n_kv_heads) as u64, 1, 1),
            MTLSize::new(32, 1, 1),
        );
        enc.memory_barrier_with_resources(&[y, &req.cache.buf]);
        gpu.bind_kv(enc, req, l.k_off, l.v_off);
        enc.set_buffer(2, Some(y), byte_off(at.q));
        let visible = (pos + 1) as u32;
        enc.set_bytes(6, 4, &visible as *const u32 as *const _);
        if split_count(pos + 1) > 1 {
            self.split_attention(enc, split_count(pos + 1));
        } else {
            enc.set_compute_pipeline_state(&st.attend);
            enc.set_buffer(3, Some(y), byte_off(at.attn));
            enc.dispatch_thread_groups(
                MTLSize::new(req.n_heads as u64, 1, 1),
                MTLSize::new(attend_tg(hd), 1, 1),
            );
        }
    }

    /// Both head widths bind the KV, query and attention parameters in
    /// slots 0..=10. The partial outputs and merge use the same layout.
    fn split_attention(&self, enc: &metal::ComputeCommandEncoderRef, nsplit: usize) {
        let Self { gpu, req, at, .. } = *self;
        let (y, st, hd) = (&gpu.y_arena, &self.st, req.head_dim);
        let split_heads = st.split_heads;
        enc.set_compute_pipeline_state(&st.attend_split);
        enc.set_buffer(3, Some(y), byte_off(at.sp_acc));
        enc.set_buffer(11, Some(y), byte_off(at.sp_md));
        enc.set_bytes(12, 4, &(nsplit as u32) as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new((req.n_heads / split_heads * nsplit) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        enc.memory_barrier_with_resources(&[y]);
        enc.set_compute_pipeline_state(&st.attend_merge);
        enc.set_buffer(0, Some(y), byte_off(at.sp_acc));
        enc.set_buffer(1, Some(y), byte_off(at.sp_md));
        enc.set_buffer(2, Some(y), byte_off(at.attn));
        enc.set_bytes(3, 4, &(nsplit as u32) as *const u32 as *const _);
        enc.set_bytes(4, 4, &(hd as u32) as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new(req.n_heads as u64, 1, 1),
            // One float4 per lane, including the upper half of a 256-wide head.
            MTLSize::new((hd / 4).max(32) as u64, 1, 1),
        );
    }

    /// Output projection straight into delta.
    pub(super) fn project_attention(&self, enc: &mut TokenEncoder, refs: &LayerRefs) {
        let Self {
            at, hidden, q_dim, ..
        } = *self;
        let amats = refs.mats.as_ref().expect("attention layer without mats");
        let astates = refs
            .mat_states
            .as_ref()
            .expect("attention layer without mat states");
        if !probe_skip("qkv") {
            self.matvec(
                enc,
                &astates[3],
                &amats[3],
                q_dim,
                hidden,
                at.attn,
                at.delta,
            );
        }
        enc.barrier(Drain::Attention);
        enc.mark("wo");
    }

    /// The megakernel absorbs the whole FFN half, resnorm included. It covers
    /// softmax (Qwen) and sigmoid+bias gating with a shared-expert slot (GLM)
    /// when the quant formats have cores in the kernel. False when the layer
    /// has no megakernel and the ordinary stages must run.
    pub(super) fn mega_ffn(&self, enc: &mut TokenEncoder, li: usize, refs: &LayerRefs) -> bool {
        let Self {
            gpu,
            req,
            at,
            hidden,
            ..
        } = *self;
        let y = &gpu.y_arena;
        let FfnRefs::Moe(MoeRefs {
            mega: Some(mega_state),
            router,
            router_bias,
            mats,
            strides,
            n_expert,
            expert_ffn,
            n_used,
            sigmoid,
            shared,
            shared_gate,
            ..
        }) = &refs.ffn
        else {
            return false;
        };
        enc.set_compute_pipeline_state(mega_state);
        enc.set_buffer(0, Some(y), 0);
        enc.set_buffer(1, Some(&gpu.chunks[mats[0].chunk].buf), 0);
        enc.set_buffer(2, Some(&gpu.chunks[mats[1].chunk].buf), 0);
        enc.set_buffer(3, Some(&gpu.chunks[mats[2].chunk].buf), 0);
        enc.set_buffer(4, Some(&gpu.chunks[router.chunk].buf), 0);
        enc.set_buffer(
            5,
            Some(&gpu.chunks[refs.ffn_norm.chunk].buf),
            refs.ffn_norm.off,
        );
        let ntg = mega_tg();
        let margs = GpuMegaArgs {
            hidden: hidden as u32,
            ffn: *expert_ffn as u32,
            n_expert: *n_expert as u32,
            n_used: *n_used as u32,
            x_at: at.x as u32,
            delta_at: at.delta as u32,
            h_at: at.h as u32,
            logits_at: at.logits as u32,
            ids_at: at.ids as u32,
            wts_at: at.wts as u32,
            gate_at: at.gate as u32,
            up_at: at.up as u32,
            downo_at: at.downo as u32,
            ctr_at: at.ctr as u32,
            n_tg: ntg,
            ctr_base: (li as u32) * 6 * ntg,
            eps: req.eps,
            _pad: 0,
            gate_off: mats[0].w_off,
            up_off: mats[1].w_off,
            down_off: mats[2].w_off,
            router_off: router.w_off,
            gate_stride: strides[0],
            up_stride: strides[1],
            down_stride: strides[2],
            sigmoid: *sigmoid as u32,
            has_shared: match (shared.is_some(), shared_gate.is_some()) {
                (false, _) => 0,
                (true, false) => 1,
                (true, true) => 2,
            },
            sh_gate_off: shared.as_ref().map_or(0, |(m, _)| m[0].w_off),
            sh_up_off: shared.as_ref().map_or(0, |(m, _)| m[1].w_off),
            sh_down_off: shared.as_ref().map_or(0, |(m, _)| m[2].w_off),
            sh_gout_off: shared_gate.as_ref().map_or(0, |(m, _)| m.w_off),
            _tail: 0,
        };
        enc.set_bytes(
            6,
            std::mem::size_of::<GpuMegaArgs>() as u64,
            &margs as *const GpuMegaArgs as *const _,
        );
        // Buffers 7-11: router bias, shared expert weights, optional
        // shared-gate projection; dummies when unused.
        match router_bias {
            Some(rb) => enc.set_buffer(7, Some(&gpu.chunks[rb.chunk].buf), rb.off),
            None => enc.set_buffer(7, Some(y), 0),
        }
        match shared {
            Some((smats, _)) => {
                enc.set_buffer(8, Some(&gpu.chunks[smats[0].chunk].buf), 0);
                enc.set_buffer(9, Some(&gpu.chunks[smats[1].chunk].buf), 0);
                enc.set_buffer(10, Some(&gpu.chunks[smats[2].chunk].buf), 0);
            }
            None => {
                enc.set_buffer(8, Some(y), 0);
                enc.set_buffer(9, Some(y), 0);
                enc.set_buffer(10, Some(y), 0);
            }
        }
        match shared_gate {
            Some((sg, _)) => enc.set_buffer(11, Some(&gpu.chunks[sg.chunk].buf), 0),
            None => enc.set_buffer(11, Some(y), 0),
        }
        enc.dispatch_thread_groups(MTLSize::new(ntg as u64, 1, 1), MTLSize::new(256, 1, 1));
        enc.barrier(Drain::Ffn);
        enc.dispatched += 1;
        true
    }

    /// The residual norm fuses with the router into one dispatch. Not under
    /// normflag: that path orders the norm by spin-flag.
    /// Measured 2026-09-12: under normflag, RFUSE costs ~20-27% decode
    /// (GLM / qwen3-30b) despite fewer dispatches - keep gated off.
    fn norm_in_router(refs: &LayerRefs) -> bool {
        !refs.normflag && rfuse() && matches!(&refs.ffn, FfnRefs::Moe(_))
    }

    /// Normalize the input of a layer's FFN half, unless the router does it.
    pub(super) fn ffn_norm(&self, enc: &mut TokenEncoder, li: usize, refs: &LayerRefs) {
        if !Self::norm_in_router(refs) {
            self.layer_norm(enc, refs.normflag, &refs.ffn_norm, 2 * li + 1);
        }
        enc.mark("resnorm");
    }

    pub(super) fn dense_ffn(
        &self,
        enc: &mut TokenEncoder,
        gelu: bool,
        mats: &[MatRef; 3],
        states: &[ComputePipelineState; 3],
        ffn_dim: usize,
        activation: DenseActivation,
    ) {
        let Self {
            gpu, at, hidden, ..
        } = *self;
        let st = &self.st;
        activation.bind_up(enc, gpu, &mats[1]);
        self.matvec(enc, &states[0], &mats[0], hidden, ffn_dim, at.h, at.gate);
        if activation != DenseActivation::GateUp {
            self.matvec(enc, &states[1], &mats[1], hidden, ffn_dim, at.h, at.up);
            enc.dispatched += 1;
        }
        enc.mark("gate_up");
        enc.barrier(Drain::Other);
        if activation == DenseActivation::Separate {
            let state = if gelu { &st.geglu } else { &st.swiglu };
            gpu.activate(enc, state, at.gate, at.up, ffn_dim);
            enc.mark("swiglu");
            enc.barrier(Drain::Other);
            enc.dispatched += 1;
        } else if activation == DenseActivation::Down {
            enc.set_buffer(8, Some(&gpu.y_arena), byte_off(at.up));
        }
        self.matvec(
            enc, &states[2], &mats[2], ffn_dim, hidden, at.gate, at.delta,
        );
        enc.dispatched += 2;
        enc.mark("down");
    }

    /// Route, run the selected experts and sum them. Returns the sum when it
    /// is deferred into the next residual norm.
    pub(super) fn moe_ffn(
        &self,
        enc: &mut TokenEncoder,
        refs: &LayerRefs,
        moe: &MoeRefs,
    ) -> Option<Combine> {
        if !probe_skip("router") {
            self.route(enc, refs, moe);
        }
        enc.mark("router");
        // Barrier after router/ids. shared_gate only writes
        // wts[n_used] and rides with gate/up (same as verify);
        // serial-before-barrier measured as noise on GLM (2026-09-12).
        enc.barrier(Drain::Ffn);
        if !probe_skip("experts") {
            // Default: shared gate/up concurrent with expert gate/up.
            // Stagger (GLM): defer shared Q5 until after the barrier so
            // it rides with expert Q8 down instead of fighting Q4 BW.
            let stagger = moe.shared.is_some() && shared_stagger() && moe.down_tail.is_none();
            self.expert_gate_up(enc, moe, stagger);
            self.expert_activation(enc, moe, stagger);
            self.expert_down(enc, moe, stagger);
        }
        enc.mark("down");
        enc.barrier(Drain::Ffn);
        let combine = Combine {
            slots: (moe.n_used + moe.shared.is_some() as usize) as u32,
            sig_last: match (&moe.shared_gate, &moe.shared) {
                (Some(_), _) => 1,
                (None, Some(_)) => 2,
                (None, None) => 0,
            },
        };
        // No standalone combine under CFUSE: it folds into the next residual
        // norm (combine_resnorm), which the barrier above already orders
        // against the down writes.
        let deferred = cfuse().then_some(combine);
        if deferred.is_none() {
            self.combine(enc, combine);
            enc.dispatched += 1;
        }
        enc.mark("combine");
        deferred
    }

    /// Score the experts and keep the best `n_used`.
    fn route(&self, enc: &mut TokenEncoder, refs: &LayerRefs, moe: &MoeRefs) {
        let Self {
            gpu,
            req,
            at,
            hidden,
            ..
        } = *self;
        let (y, st) = (&gpu.y_arena, &self.st);
        let MoeRefs {
            router,
            router_state,
            router_bias,
            n_expert,
            n_used,
            sigmoid,
            ..
        } = moe;
        if Self::norm_in_router(refs) {
            // FFN residual norm + router matvec + gating + top-k
            // in ONE dispatch: both halves are single-threadgroup
            // kernels back to back, so the boundary between them
            // was pure launch and drain latency.
            enc.set_compute_pipeline_state(&st.resnorm_router);
            enc.set_buffer(1, Some(y), byte_off(at.delta));
            gpu.bind_norm(enc, &refs.ffn_norm, at.x, at.h, hidden, req.eps);
            gpu.bind_router(enc, router);
            gpu.bind_selection(enc, moe, at.ids, at.wts);
            enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
            enc.dispatched += 1;
        } else if !refs.normflag && rtopk_fused() {
            // Router matvec + gating + top-k in ONE dispatch: the
            // two tiny dispatches and the drain between them were
            // pure stage-boundary latency. Not under normflag:
            // that path orders the norm by spin-flag, which only
            // the router matvec's WAIT variant can wait on.
            enc.set_compute_pipeline_state(&st.rtopk);
            enc.set_buffer(0, Some(&gpu.chunks[router.chunk].buf), 0);
            enc.set_buffer(1, Some(y), byte_off(at.h));
            enc.set_buffer(2, Some(y), byte_off(at.ids));
            enc.set_buffer(3, Some(y), byte_off(at.wts));
            let hd = hidden as u32;
            let n = *n_expert as u32;
            let k = *n_used as u32;
            enc.set_bytes(4, 4, &hd as *const u32 as *const _);
            enc.set_bytes(5, 4, &n as *const u32 as *const _);
            enc.set_bytes(6, 4, &k as *const u32 as *const _);
            enc.set_bytes(7, 8, &router.w_off as *const u64 as *const _);
            match router_bias {
                Some(rb) => enc.set_buffer(8, Some(&gpu.chunks[rb.chunk].buf), rb.off),
                None => enc.set_buffer(8, Some(&gpu.chunks[router.chunk].buf), 0),
            }
            let sg = *sigmoid as u32;
            let hb = router_bias.is_some() as u32;
            enc.set_bytes(9, 4, &sg as *const u32 as *const _);
            enc.set_bytes(10, 4, &hb as *const u32 as *const _);
            enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
            enc.dispatched += 1;
        } else {
            self.matvec(
                enc,
                router_state,
                router,
                hidden,
                *n_expert,
                at.h,
                at.logits,
            );
            enc.barrier(Drain::Other);
            enc.set_compute_pipeline_state(&st.topk);
            enc.set_buffer(0, Some(y), byte_off(at.logits));
            enc.set_buffer(1, Some(y), byte_off(at.ids));
            enc.set_buffer(2, Some(y), byte_off(at.wts));
            let n = *n_expert as u32;
            let k = *n_used as u32;
            enc.set_bytes(3, 4, &n as *const u32 as *const _);
            enc.set_bytes(4, 4, &k as *const u32 as *const _);
            // Sigmoid gating may carry a router bias (GLM exp_probs_b);
            // the softmax kernel never reads past buffer 4.
            match router_bias {
                Some(rb) => {
                    enc.set_buffer(5, Some(&gpu.chunks[rb.chunk].buf), rb.off);
                    let one = 1u32;
                    enc.set_bytes(6, 4, &one as *const u32 as *const _);
                }
                None => {
                    enc.set_buffer(5, Some(&gpu.chunks[router.chunk].buf), 0);
                    let zero = 0u32;
                    enc.set_bytes(6, 4, &zero as *const u32 as *const _);
                }
            }
            enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(32, 1, 1));
            enc.dispatched += 2;
        }
    }

    /// The shared expert's gate and up, in the slot past the routed ones.
    fn shared_gate_up(
        &self,
        enc: &mut TokenEncoder,
        moe: &MoeRefs,
        mats: &[MatRef; 3],
        states: &[ComputePipelineState; 3],
    ) {
        let slot = moe.n_used * moe.expert_ffn;
        for (i, out) in [self.at.gate, self.at.up].into_iter().enumerate() {
            self.matvec(
                enc,
                &states[i],
                &mats[i],
                self.hidden,
                moe.expert_ffn,
                self.at.h,
                out + slot,
            );
        }
        enc.dispatched += 2;
    }

    fn expert_gate_up(&self, enc: &mut TokenEncoder, moe: &MoeRefs, stagger: bool) {
        let Self {
            gpu, at, hidden, ..
        } = *self;
        let MoeRefs {
            mats,
            strides,
            expert_ffn,
            n_used,
            shared,
            shared_gate,
            gu_dual,
            ..
        } = moe;
        if let Some((mat, state)) = shared_gate {
            self.matvec(enc, state, mat, hidden, 1, at.h, at.wts + n_used);
            enc.dispatched += 1;
        }
        match gu_dual {
            // gate + up in ONE dual-output indexed dispatch.
            Some(state) => {
                let idx = GpuIdxArgs::one_row(strides[0], *n_used, 0);
                gpu.bind_experts(
                    enc,
                    state,
                    &mats[0],
                    hidden,
                    *expert_ffn,
                    at.h,
                    at.gate,
                    at.ids,
                    idx,
                );
                enc.set_buffer(11, Some(&gpu.chunks[mats[1].chunk].buf), 0);
                enc.set_bytes(12, 8, &mats[1].w_off as *const u64 as *const _);
                enc.set_buffer(13, Some(&gpu.y_arena), byte_off(at.up));
                dispatch_mv(enc, mats[0].ty, hidden, *expert_ffn * *n_used * 2);
                enc.dispatched += 1;
            }
            None => {
                self.experts(enc, moe, 0, (hidden, at.h, 0), (*expert_ffn, at.gate));
                self.experts(enc, moe, 1, (hidden, at.h, 0), (*expert_ffn, at.up));
                enc.dispatched += 2;
            }
        }
        if let Some((mats, states)) = shared.as_ref().filter(|_| !stagger) {
            self.shared_gate_up(enc, moe, mats, states);
        }
        enc.mark("gate_up");
        enc.barrier(Drain::Ffn);
    }

    fn expert_activation(&self, enc: &mut TokenEncoder, moe: &MoeRefs, stagger: bool) {
        let at = self.at;
        if moe.sw_fused {
            // The down kernel reads raw gate (x) and raw up
            // (buffer 8) and applies swiglu on load.
            enc.set_buffer(8, Some(&self.gpu.y_arena), byte_off(at.up));
            return;
        }
        // Under stagger the shared gate/up slots are still
        // empty here - only silu the routed experts.
        let slots = moe.n_used + usize::from(moe.shared.is_some() && !stagger);
        self.gpu
            .activate(enc, &self.st.swiglu, at.gate, at.up, slots * moe.expert_ffn);
        enc.dispatched += 1;
        enc.mark("swiglu");
        enc.barrier(Drain::Ffn);
    }

    fn expert_down(&self, enc: &mut TokenEncoder, moe: &MoeRefs, stagger: bool) {
        let Self {
            gpu, at, hidden, ..
        } = *self;
        let y = &gpu.y_arena;
        let MoeRefs {
            mats,
            strides,
            expert_ffn,
            n_used,
            sw_fused,
            shared,
            down_tail,
            ..
        } = moe;
        if let (Some(tail), Some((shared, _))) = (down_tail, shared) {
            // Routed + shared Q8_0 down in one INDEXED launch.
            let idx = GpuIdxArgs::one_row(strides[2], n_used + 1, *expert_ffn);
            gpu.bind_experts(
                enc,
                tail,
                &mats[2],
                *expert_ffn,
                hidden,
                at.gate,
                at.downo,
                at.ids,
                idx,
            );
            if *sw_fused {
                enc.set_buffer(8, Some(y), byte_off(at.up));
            }
            enc.set_buffer(11, Some(&gpu.chunks[shared[2].chunk].buf), 0);
            enc.set_bytes(12, 8, &shared[2].w_off as *const u64 as *const _);
            dispatch_mv_indexed(enc, &mats[2], *expert_ffn, hidden, n_used + 1);
            enc.dispatched += 1;
            return;
        }
        self.experts(
            enc,
            moe,
            2,
            (*expert_ffn, at.gate, *expert_ffn),
            (hidden, at.downo),
        );
        enc.dispatched += 1;
        let Some((mats, states)) = shared else {
            return;
        };
        let slot = n_used * expert_ffn;
        if stagger {
            // Shared Q5 gate/up overlaps expert Q8 down (disjoint slots of
            // gate/up, different weight chunks).
            self.shared_gate_up(enc, moe, mats, states);
            enc.mark("shared_gu");
            enc.barrier(Drain::Ffn);
            if !*sw_fused {
                gpu.activate(
                    enc,
                    &self.st.swiglu,
                    at.gate + slot,
                    at.up + slot,
                    *expert_ffn,
                );
                enc.dispatched += 1;
                enc.barrier(Drain::Ffn);
            }
        }
        // The shared down reads its own raw up slot.
        if *sw_fused {
            enc.set_buffer(8, Some(y), byte_off(at.up + slot));
        }
        self.matvec(
            enc,
            &states[2],
            &mats[2],
            *expert_ffn,
            hidden,
            at.gate + slot,
            at.downo + n_used * hidden,
        );
        enc.dispatched += 1;
    }

    /// Final norm and the output projection, still in the same buffer. A
    /// deferred combine from the last MoE layer folds into the final norm.
    pub(super) fn project_output(&self, enc: &mut TokenEncoder, deferred: Option<Combine>) {
        match deferred {
            Some(c) => self.combine_resnorm(enc, &self.out_norm, c),
            None => self.resnorm(enc, &self.out_norm, 2 * self.req.layers.len()),
        }
        enc.mark("resnorm");
        enc.barrier(Drain::Other);
        if !probe_skip("head") {
            self.matvec(
                enc,
                &self.out_state,
                &self.out_mat,
                self.hidden,
                self.req.output.2,
                self.at.h,
                self.at.out_logits,
            );
        }
        enc.mark("head");
    }

    /// Greedy: the winner reduces on the GPU; the readback is one 32-bit
    /// word instead of the whole vocabulary.
    pub(super) fn select_token(&self, enc: &mut TokenEncoder, step: usize) {
        let Self {
            gpu, at, excluded, ..
        } = *self;
        let st = &self.st;
        enc.barrier(Drain::Other);
        if let Some(state) = &st.exclude {
            enc.set_compute_pipeline_state(state);
            enc.set_buffer(0, Some(&gpu.y_arena), byte_off(at.out_logits));
            enc.set_bytes(
                1,
                std::mem::size_of_val(excluded) as u64,
                excluded.as_ptr().cast(),
            );
            enc.set_bytes(2, 4, (&(excluded.len() as u32) as *const u32).cast());
            enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(32, 1, 1));
            enc.barrier(Drain::Other);
            enc.dispatched += 1;
        }
        gpu.argmax_pairs(enc, &st.argmax, at.out_logits, self.req.output.2, at.amax);
        enc.barrier(Drain::Other);
        // A chain writes the winner where the next step reads its token.
        let winner = if self.chain {
            at.tok + step + 1
        } else {
            at.amax + ARGMAX_PAIRS * 2
        };
        gpu.argmax_winner(enc, &st.argmax_final, at.amax, winner);
        enc.mark("argmax");
    }

    /// Copy the result out of the arena. The command completed and the arena
    /// is still locked. All readbacks are within the reserved logits, argmax
    /// and history regions.
    pub(super) fn read(&self, history: &mut [u32]) -> TokenOut {
        let at = self.at;
        let ptr = self.gpu.y_arena.contents() as *const f32;
        if let Some(last) = history.len().checked_sub(1) {
            // SAFETY: the command completed and the arena lock is held; the
            // reserved history region at `tok + 1` holds one u32 token per
            // chained step, and `history` is a distinct slice of that length.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    ptr.add(at.tok + 1).cast(),
                    history.as_mut_ptr(),
                    history.len(),
                );
            }
            TokenOut::Argmax(history[last])
        } else if self.req.argmax {
            // SAFETY: the reserved slot after the argmax pairs holds a u32
            // written by the command, and the arena is still locked.
            TokenOut::Argmax(unsafe { ptr.add(at.amax + ARGMAX_PAIRS * 2).cast::<u32>().read() })
        } else {
            let vocab = self.req.output.2;
            TokenOut::Logits(
                // SAFETY: the reserved logits region at `out_logits` holds
                // `vocab` f32 values written by the completed command; they are
                // copied before the arena lock is released.
                unsafe { std::slice::from_raw_parts(ptr.add(at.out_logits), vocab) }.to_vec(),
            )
        }
    }
}
