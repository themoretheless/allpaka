//! Single-token decode, multi-token GPU verification, and greedy chain execution.

use super::attention::{AttnInputs, AttnLayer, AttnMode};
use super::moe::RoutingPolicy;
use super::{
    attn_zero_enabled, moe::Ffn, moe_zero_enabled, skip_host_rope_enabled, tokenbuf_debug_enabled,
    Mixer, Model, Session,
};
use crate::config::{Gating, RopeStyle};
use crate::profile;
use allpaka_backend::{gpu::BatchHead, ops, quantmat::QuantMat};
use anyhow::{bail, Result};

fn argmax(logits: &[f32]) -> u32 {
    (0..logits.len())
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .unwrap_or(0) as u32
}

impl<'a> Model<'a> {
    /// Build the whole-token GPU request and run it; Ok(None) means the GPU
    /// declined and the caller should take the per-layer path. `argmax` asks
    /// for the greedy winner only (TokenOut::Argmax) instead of the full
    /// vocabulary logits.
    pub(crate) fn forward_token_gpu(
        &self,
        token: u32,
        s: &mut Session,
        pos: usize,
        argmax: bool,
    ) -> Result<Option<allpaka_backend::gpu::TokenOut>> {
        self.with_token_request(token, s, pos, 1, argmax, |request| {
            #[cfg(target_os = "macos")]
            if let Some(g) = &self.config.gemma {
                let local = self.local_rope_rows(pos, 1);
                return allpaka_backend::gpu::try_decode_token_swa(
                    request,
                    &local,
                    g.swa_window as usize,
                )
                .map_err(anyhow::Error::msg);
            }
            allpaka_backend::gpu::try_decode_token(request).map_err(anyhow::Error::msg)
        })
    }

    pub(super) fn local_cpu_rope(&self) -> Option<super::session::CpuRope> {
        self.cpu_rope.as_ref()?;
        Some(super::session::CpuRope {
            step: *self.rope_inv_freq_swa.get(1)?,
            scale: 1.,
            factors: None,
        })
    }

    pub(super) fn local_rope_rows(&self, pos: usize, rows: usize) -> Vec<[f32; 2]> {
        if self.rope_inv_freq_swa.is_empty() {
            return Vec::new();
        }
        #[cfg(target_os = "macos")]
        if let Some(g) = &self.config.gemma {
            // The loader constructs local frequencies from swa_rope_base
            // alone. Factors and linear scaling affect only global layers.
            let pairs = self.rope_inv_freq_swa.len();
            if pairs == 128 && allpaka_backend::gpu::is_attached() {
                let mut table = vec![[0.0; 2]; rows * pairs];
                if allpaka_backend::gpu::rope_table(g.swa_rope_base, pairs, pos, &mut table)
                    .is_some()
                {
                    return table;
                }
            }
        }
        (pos..pos + rows)
            .flat_map(|i| {
                self.rope_inv_freq_swa
                    .iter()
                    .map(move |&freq| (i as f32 * freq).sin_cos().into())
            })
            .collect()
    }

    fn with_token_request<T>(
        &self,
        token: u32,
        s: &mut Session,
        pos: usize,
        steps: usize,
        argmax: bool,
        run: impl FnOnce(&allpaka_backend::gpu::TokenReq) -> Result<Option<T>>,
    ) -> Result<Option<T>> {
        use allpaka_backend::gpu::TokenReq;
        let c = &self.config;
        let dbg = tokenbuf_debug_enabled();
        if self.output_norm_raw.is_empty() {
            if dbg {
                eprintln!("tokenbuf declined: output norm not raw F32");
            }
            return Ok(None);
        }
        // Metal offsets the KV reads on local layers. Other token kernels
        // can process these layers only while the full cache fits the window.
        if !cfg!(target_os = "macos")
            && c.gemma
                .as_ref()
                .is_some_and(|g| pos >= g.swa_window as usize)
        {
            if dbg {
                eprintln!("tokenbuf declined: past the sliding window");
            }
            return Ok(None);
        }
        // Keep host rope table by default; skip only when explicitly opted in.
        // Device freq rope still used inside CUDA when d_rope_freq is set.
        let skip_host_rope =
            allpaka_backend::gpu::has_device_rope_freq() && skip_host_rope_enabled();
        if !skip_host_rope {
            s.ensure_rope_cache(&self.rope_inv_freq, pos + steps);
        }
        let Some(layers) = self.token_layers(s)? else {
            if dbg {
                eprintln!("tokenbuf declined: token_layers");
            }
            return Ok(None);
        };
        let cache_capacity = s.kv.capacity();
        let (cache, _, _) = match s.kv.gpu_view_checked(0) {
            Ok(view) => view,
            Err(reason) => {
                if dbg {
                    eprintln!("tokenbuf declined: stage=kv-cache reason={reason}");
                }
                return Ok(None);
            }
        };
        // The GDN arch decodes on the GPU when the SSM region wraps; its
        // attention layers take the head_dim-256 kernels.
        let ssm_region = match s.ssm.as_mut() {
            Some(ssm) => match ssm.gpu_view() {
                Some(r) => Some(r),
                None => {
                    if dbg {
                        eprintln!("tokenbuf declined: no gpu ssm region");
                    }
                    return Ok(None);
                }
            },
            None => None,
        };
        let rope_table: &[[f32; 2]] = if skip_host_rope {
            &[]
        } else {
            &s.rope_cache[pos * s.rope_cache_pairs..(pos + steps) * s.rope_cache_pairs]
        };
        let embd = self.embedding()?;
        let (embd_ty, embd_bytes) = embd.raw();
        // Metal can scale the embedding in the first layer's RMSNorm
        // when a device-side chain supplies the next token index.
        let scaled_chain = cfg!(target_os = "macos") && steps > 1 && c.gemma.is_some();
        let use_gpu_embed = (self.embed_scale == 1.0 || scaled_chain)
            && allpaka_backend::gpu::can_embed_on_gpu(embd_ty, embd_bytes, embd.n_in);
        if steps > 1 && !use_gpu_embed {
            return Ok(None);
        }
        let x_host = if use_gpu_embed {
            None
        } else {
            Some(self.embed_token(token)?)
        };
        let x: &[f32] = x_host.as_deref().unwrap_or(&[]);
        let (out_ty, out_bytes) = self.output_head()?.raw();
        let request = TokenReq {
            rope_norm: false,
            x,
            m: 1,
            layers: &layers,
            cache,
            cache_capacity,
            ssm: ssm_region,
            ssm_slots: None,
            kv_dim: c.kv_dim(),
            head_dim: c.head_dim as usize,
            n_heads: c.n_heads as usize,
            n_kv_heads: c.n_kv_heads as usize,
            pos,
            scale: 1.0 / (c.head_dim as f32).sqrt(),
            rope: rope_table,
            rot_dim: c.rope_dim as usize,
            eps: c.rms_eps,
            output_norm: self.output_norm_raw,
            output: (out_ty, out_bytes, self.output_head()?.n_out),
            argmax,
            embd: use_gpu_embed.then_some((embd_ty, embd_bytes, embd.n_in)),
            token_id: Some(token),
        };
        run(&request)
    }

    /// The whole-token GPU request for a batch of `m` consecutive tokens
    /// (the speculative verify): one command buffer, per-row argmax and the
    /// output-normed hidden rows. Ok(None) declines to the batch path.
    pub fn verify_tokens(
        &self,
        tokens: &[u32],
        s: &mut Session,
    ) -> Result<Option<(Vec<u32>, Vec<f32>)>> {
        let _gpu_session = self.gpu_session();
        use allpaka_backend::gpu::TokenOut;
        match self.forward_rows_gpu(tokens, s, BatchHead::Verify)? {
            Some(TokenOut::Rows { argmax, hidden }) => Ok(Some((argmax, hidden))),
            Some(_) => bail!("verification returned a single-token result"),
            None => Ok(None),
        }
    }

    /// Build one multi-row request for verification or final-logit prefill.
    /// The caller holds the GPU session. Only a completed pass advances KV.
    pub(super) fn forward_rows_gpu(
        &self,
        tokens: &[u32],
        s: &mut Session,
        head: BatchHead,
    ) -> Result<Option<allpaka_backend::gpu::TokenOut>> {
        use allpaka_backend::gpu::{self, TokenReq};
        let dbg = tokenbuf_debug_enabled();
        let c = &self.config;
        let m = tokens.len();
        let pos = s.pos();
        // A one-token dispatch returns Argmax. It would also
        // advance recurrent state before the caller retries the batch.
        if !(2..=head.max_rows()).contains(&m)
            || m > s.capacity().saturating_sub(pos)
            || !matches!(c.rope_style, RopeStyle::Neox)
            || (self.embed_scale != 1.0 && c.gemma.is_none())
            || s.decode.cpu_attn
            || s.ssm
                .as_ref()
                .is_some_and(|st| !st.slots_fit(m) || st.needs_host_slots())
            || s.decode.no_tokenbuf
            || (!cfg!(target_os = "macos") && c.gemma.is_some())
            || self.output_norm_raw.is_empty()
        {
            return Ok(None);
        }
        s.ensure_rope_cache(&self.rope_inv_freq, pos + m);
        let Some(layers) = self.token_layers(s)? else {
            if dbg {
                eprintln!("tokenbuf declined: multi-row token_layers");
            }
            return Ok(None);
        };
        let cache_capacity = s.kv.capacity();
        let (cache, _, _) = match s.kv.gpu_view_checked(0) {
            Ok(view) => view,
            Err(reason) => {
                if dbg {
                    eprintln!("tokenbuf declined: stage=multi-row-kv-cache reason={reason}");
                }
                return Ok(None);
            }
        };
        let (ssm_region, slots) = match s.ssm.as_mut() {
            Some(ssm) => ssm.regions_for_gpu(),
            None => (None, None),
        };
        let rope_table = &s.rope_cache[pos * s.rope_cache_pairs..(pos + m) * s.rope_cache_pairs];
        let hidden_dim = c.hidden as usize;
        let mut x = vec![0.0f32; m * hidden_dim];
        let embd = self.embedding()?;
        for (ti, &t) in tokens.iter().enumerate() {
            if t >= c.vocab {
                bail!("token {t} out of vocabulary {}", c.vocab);
            }
            embd.row_into(t as usize, &mut x[ti * hidden_dim..(ti + 1) * hidden_dim])?;
        }
        if self.embed_scale != 1.0 {
            x.iter_mut().for_each(|v| *v *= self.embed_scale);
        }
        let (out_ty, out_bytes) = self.output_head()?.raw();
        let request = TokenReq {
            rope_norm: false,
            x: &x,
            m,
            layers: &layers,
            cache,
            cache_capacity,
            ssm: ssm_region,
            ssm_slots: slots,
            kv_dim: c.kv_dim(),
            head_dim: c.head_dim as usize,
            n_heads: c.n_heads as usize,
            n_kv_heads: c.n_kv_heads as usize,
            pos,
            scale: 1.0 / (c.head_dim as f32).sqrt(),
            rope: rope_table,
            rot_dim: c.rope_dim as usize,
            eps: c.rms_eps,
            output_norm: self.output_norm_raw,
            output: (out_ty, out_bytes, self.output_head()?.n_out),
            argmax: head == BatchHead::Verify,
            embd: None,
            token_id: None,
        };
        let run = match head {
            BatchHead::Verify => gpu::try_decode_token,
            #[cfg(target_os = "macos")]
            BatchHead::Last => gpu::try_prompt_tokens,
            #[cfg(not(target_os = "macos"))]
            BatchHead::Last => return Ok(None),
        };
        #[cfg(target_os = "macos")]
        let result = match &c.gemma {
            Some(g) => gpu::try_decode_rows_swa(
                &request,
                head,
                &self.local_rope_rows(pos, m),
                g.swa_window as usize,
            ),
            None => run(&request),
        };
        #[cfg(not(target_os = "macos"))]
        let result = run(&request);
        let result = result.map_err(anyhow::Error::msg)?;
        if result.is_some() {
            s.kv.commit(pos + m);
        }
        Ok(result)
    }

    /// The decode layers of the whole-token GPU paths, shared by
    /// forward_token_gpu and verify_tokens. None means "decline": a norm is
    /// not raw F32, the KV/SSM region is not wrapped, or the router's
    /// sigmoid gating carries a norm/scale the GPU top-k does not implement.
    pub(crate) fn token_layers<'b>(
        &'b self,
        s: &mut Session,
    ) -> Result<Option<Vec<allpaka_backend::gpu::TokenLayer<'b>>>> {
        use allpaka_backend::gpu::{TokenFfn, TokenGdn, TokenLayer};
        let c = &self.config;
        let dbg = tokenbuf_debug_enabled();
        let ssm_offsets: Option<Vec<(usize, usize)>> = s.ssm.as_ref().map(|ssm| {
            self.layers
                .iter()
                .enumerate()
                .map(|(li, layer)| {
                    if layer.mixer.gdn().is_some() {
                        (ssm.conv_off(li), ssm.state_off(li))
                    } else {
                        (0, 0)
                    }
                })
                .collect()
        });
        if !self.layers.is_empty() {
            if let Err(reason) = s.kv.gpu_view_checked(0) {
                if dbg {
                    eprintln!("tokenbuf declined: stage=token-layers reason={reason}");
                }
                return Ok(None);
            }
        }
        if let Some(reason) = self.token_path_decline {
            if dbg {
                eprintln!("tokenbuf declined: {reason}");
            }
            return Ok(None);
        }
        let mut layers = Vec::with_capacity(self.layers.len());
        for (li, layer) in self.layers.iter().enumerate() {
            let (k_off, v_off) = s.kv.layer_offsets(li);
            let ffn = match &layer.ffn {
                Ffn::Dense {
                    w_gate,
                    w_up,
                    w_down,
                    ..
                } => TokenFfn::Dense {
                    gate: w_gate.desc(),
                    up: w_up.desc(),
                    down: w_down.desc(),
                },
                Ffn::Moe {
                    router,
                    router_bias,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared,
                    routing: RoutingPolicy { gating, n_used, .. },
                    expert_ffn,
                    ..
                } => {
                    let (gt, gb) = gate_exps.raw();
                    let (ut, ub) = up_exps.raw();
                    let (dt, db) = down_exps.raw();
                    // Sigmoid gating with a norm/scale the GPU top-k kernels do
                    // not implement was ruled out at load (token_path_decline).
                    let sigmoid = matches!(gating, Gating::Sigmoid);
                    // qwen35moe: the shared expert's sigmoid gate
                    // (ffn_gate_inp_shexp), F32 [hidden] in the mmap.
                    let shared_gate =
                        shared
                            .as_ref()
                            .and_then(|sh| sh.gate_out.as_ref())
                            .map(|g| {
                                let (t, b) = g.raw();
                                debug_assert_eq!(t, allpaka_gguf::GgmlType::F32);
                                b
                            });
                    let shared = shared
                        .as_ref()
                        .map(|sh| [sh.gate.desc(), sh.up.desc(), sh.down.desc()]);
                    TokenFfn::Moe {
                        router: router.desc(),
                        router_bias: router_bias.as_ref().map(|b| b.1),
                        gate: (gt, gb),
                        up: (ut, ub),
                        down: (dt, db),
                        expert_ffn: *expert_ffn,
                        n_used: *n_used,
                        sigmoid,
                        shared,
                        shared_gate,
                    }
                }
                // Nemotron-H blocks were ruled out at load (token_path_decline).
                Ffn::Relu2(_) | Ffn::Relu2Moe(_) | Ffn::None => return Ok(None),
            };
            let gdn = layer.mixer.gdn().map(|g| {
                let (at, ab) = g.alpha.raw();
                let (bt, bb) = g.beta.raw();
                debug_assert_eq!(at, allpaka_gguf::GgmlType::F32);
                debug_assert_eq!(bt, allpaka_gguf::GgmlType::F32);
                let _ = (at, bt);
                let (conv_off, state_off) =
                    ssm_offsets.as_ref().expect("gdn layer without ssm cache")[li];
                let ssm = c.ssm.as_ref().expect("gdn arch");
                TokenGdn {
                    wqkv: g.wqkv.desc(),
                    zgate: g.zgate.desc(),
                    alpha: ab,
                    beta: bb,
                    conv1d: g.conv1d_raw,
                    a: &g.a,
                    dt: &g.dt,
                    ssm_norm: &g.ssm_norm,
                    ssm_out: g.ssm_out.desc(),
                    heads_k: ssm.n_group as usize,
                    heads_v: ssm.dt_rank as usize,
                    d: ssm.d_state as usize,
                    d_conv: ssm.d_conv as usize,
                    conv_off,
                    state_off,
                }
            });
            let (wq, wk, wv, wo) = match layer.mixer.attn() {
                Some(aw) => (aw.wq.desc(), aw.wk.desc(), aw.wv.desc(), aw.wo.desc()),
                None => (
                    (allpaka_gguf::GgmlType::F32, &[][..], 0),
                    (allpaka_gguf::GgmlType::F32, &[][..], 0),
                    (allpaka_gguf::GgmlType::F32, &[][..], 0),
                    (allpaka_gguf::GgmlType::F32, &[][..], 0),
                ),
            };
            layers.push(TokenLayer {
                attn_norm: layer.attn_norm_raw,
                ffn_norm: layer.ffn_norm_raw,
                wq,
                wk,
                wv,
                wo,
                q_norm: layer.q_norm.as_deref(),
                k_norm: layer.k_norm.as_deref(),
                gate_in_q: layer.mixer.attn().is_some_and(|aw| aw.gate_in_q),
                q_bias: layer.bias.as_ref().map(|b| b.q.1),
                k_bias: layer.bias.as_ref().map(|b| b.k.1),
                v_bias: layer.bias.as_ref().map(|b| b.v.1),
                k_off,
                v_off,
                gdn,
                ffn,
                post_attn_norm: layer.post_attn_norm.as_deref(),
                post_ffn_norm: layer.post_ffn_norm.as_deref(),
                gelu: matches!(layer.ffn, Ffn::Dense { gelu: true, .. }),
                swa_rope: layer.window.is_some(),
            });
        }
        Ok(Some(layers))
    }

    /// Consume one token, return logits over the vocabulary.
    pub fn forward(&self, token: u32, s: &mut Session) -> Result<Vec<f32>> {
        let _gpu_session = self.gpu_session();
        if let Some(logits) = self.try_token_logits(token, s)? {
            return Ok(logits);
        }
        let hidden = self.embed_token(token)?;
        let hidden = self.forward_layers(&hidden, s, 0, self.layers.len())?;
        self.finish_hidden(&hidden)
    }

    /// The caller holds the GPU session. A declined dispatch leaves the
    /// session untouched so the caller can use its normal fallback.
    pub(super) fn try_token_logits(&self, token: u32, s: &mut Session) -> Result<Option<Vec<f32>>> {
        let c = &self.config;
        if token >= c.vocab {
            bail!("token {token} out of vocabulary {}", c.vocab);
        }
        let pos = s.pos();

        #[cfg(target_os = "macos")]
        if c.architecture.single_op_blocks() && pos < s.capacity() {
            let row = self.embed_token(token)?;
            return self.hybrid_rows(&row, 1, s, true);
        }

        // The whole token as ONE GPU command buffer: every layer's attention
        // and FFN (routing included, on the GPU), through to the vocabulary
        // logits. Non-NEOX rope, a non-F32 norm or a disabled GPU can
        // all cause a decline.
        if matches!(c.rope_style, RopeStyle::Neox)
            && pos < s.kv.capacity()
            && !s.decode.cpu_attn
            && !s.decode.no_tokenbuf
        {
            let dbg = tokenbuf_debug_enabled();
            if let Some(allpaka_backend::gpu::TokenOut::Logits(logits)) =
                self.forward_token_gpu(token, s, pos, false)?
            {
                let _span = profile::span(profile::Phase::Attend);
                s.kv.advance();
                return Ok(Some(logits));
            } else if dbg {
                eprintln!("tokenbuf declined: forward_token_gpu for token {token} pos {pos}");
            }
        }

        Ok(None)
    }

    /// Embed a token at the head of a distributed pipeline.
    pub fn embed_token(&self, token: u32) -> Result<Vec<f32>> {
        if token >= self.config.vocab {
            bail!("token {token} out of vocabulary {}", self.config.vocab);
        }
        let mut row = self.embedding()?.row(token as usize)?;
        if self.embed_scale != 1.0 {
            row.iter_mut().for_each(|v| *v *= self.embed_scale);
        }
        Ok(row)
    }

    /// Execute a contiguous stage. Each stage owns a separate session and
    /// advances it once per token. Layer indices refer to the original model.
    pub fn forward_layers(
        &self,
        hidden: &[f32],
        s: &mut Session,
        first_layer: usize,
        end_layer: usize,
    ) -> Result<Vec<f32>> {
        let _gpu_session = self.gpu_session();
        let c = &self.config;
        if first_layer >= end_layer
            || first_layer < self.layer_start
            || end_layer > self.layer_start + self.layers.len()
        {
            bail!("invalid layer range {first_layer}..{end_layer}");
        }
        if hidden.len() != c.hidden as usize || hidden.iter().any(|v| !v.is_finite()) {
            bail!("invalid pipeline activation");
        }
        if s.pos() >= s.capacity() {
            bail!("pipeline session context exhausted");
        }
        let head_dim = c.head_dim as usize;
        let pos = s.pos();
        let mut x = hidden.to_vec();
        let mut h = vec![0.0f32; c.hidden as usize];
        s.ensure_rope_cache(&self.rope_inv_freq, pos + 1);
        let cpu_attn = s.decode.cpu_attn;
        // Gemma 3's local layers rotate with their own base: one row, here.
        let rope_swa = self.local_rope_rows(pos, 1);

        for (li, layer) in self
            .layers
            .iter()
            .enumerate()
            .take(end_layer - self.layer_start)
            .skip(first_layer - self.layer_start)
        {
            // A Nemotron-H feed-forward block mixes no tokens: its one norm
            // feeds the FFN directly.
            if matches!(layer.mixer, Mixer::None) {
                ffn_residual(layer, &mut x, &mut h, c.rms_eps, moe_zero_enabled())?;
                continue;
            }
            // Attention.
            {
                let _s = profile::span(profile::Phase::AttnNorm);
                ops::rmsnorm_into(&mut h, &x, &layer.attn_norm, c.rms_eps);
            }

            // The Mamba2 branch (Nemotron-H's recurrent blocks): the whole
            // block, there is no FFN behind it.
            if let Some(mamba) = layer.mixer.mamba() {
                let projected = self.mamba_forward(li, mamba, &h, 1, s)?;
                ops::add_assign_slice(&mut x, &projected);
                continue;
            }
            // The gated-delta-net branch (linear-attention layers).
            if let Some(g) = layer.mixer.gdn() {
                let projected = self.gdn_forward(li, g, &h, 1, s)?;
                ops::add_assign_slice(&mut x, &projected);
                ffn_residual(layer, &mut x, &mut h, c.rms_eps, false)?;
                continue;
            }
            let aw = layer.mixer.attn().expect("attention layer without weights");
            let rope_pairs = if layer.window.is_some() {
                rope_swa.as_slice()
            } else {
                &s.rope_cache[pos * s.rope_cache_pairs..(pos + 1) * s.rope_cache_pairs]
            };

            // The whole attention half - qkv, norms, rope, cache store,
            // attention, output projection - as one GPU command buffer. By
            // the GPU's own clock, five short buffers cost more in driver
            // scheduling than in execution, so the win here is the merge
            // itself. Declines (non-NEOX rope, no GPU) fall through to the
            // step-by-step path below. The block rotates q and k and adds no
            // biases, so a model without RoPE (Nemotron-H) or with projection
            // biases (Qwen2) skips it.
            if matches!(c.rope_style, RopeStyle::Neox)
                && c.rope_dim > 0
                && layer.bias.is_none()
                && layer.attn_out_bias.is_none()
                && !cpu_attn
                && pos < s.kv.capacity()
                && allpaka_backend::gpu::decode_attention_capacity_safe(s.kv.capacity())
            {
                let scale = 1.0 / (head_dim as f32).sqrt();
                let blocked = {
                    let _s = profile::span(profile::Phase::Attend);
                    s.kv.gpu_view(li).and_then(|(cache, k_off, v_off)| {
                        QuantMat::attn_block(
                            &aw.wq,
                            &aw.wk,
                            &aw.wv,
                            &aw.wo,
                            &h,
                            layer.q_norm.as_deref(),
                            layer.k_norm.as_deref(),
                            rope_pairs,
                            // Llama/Mistral are permuted to NEOX order at load.
                            false,
                            c.rms_eps,
                            cache,
                            (k_off, v_off),
                            (
                                c.kv_dim(),
                                head_dim,
                                c.n_heads as usize,
                                c.n_kv_heads as usize,
                            ),
                            pos,
                            scale,
                            layer.window,
                        )
                    })
                };
                if let Some(mut projected) = blocked {
                    if let Some(w) = &layer.post_attn_norm {
                        ops::rmsnorm(&mut projected, w, c.rms_eps);
                    }
                    ops::add_assign_slice(&mut x, &projected);
                    ffn_residual(layer, &mut x, &mut h, c.rms_eps, false)?;
                    continue;
                }
            }
            // q, k and v are independent: one batch, one GPU wait.
            let mut qkv = {
                let _s = profile::span(profile::Phase::Qkv);
                QuantMat::matmul_many(&[
                    (&aw.wq, h.as_slice()),
                    (&aw.wk, h.as_slice()),
                    (&aw.wv, h.as_slice()),
                ])?
            };
            let v = qkv.pop().expect("v");
            let k = qkv.pop().expect("k");
            let q = qkv.pop().expect("q");

            let mut projected = self.run_cpu_attention_from_qkv(
                AttnLayer {
                    aw,
                    q_norm: layer.q_norm.as_deref(),
                    k_norm: layer.k_norm.as_deref(),
                    bias: layer.bias.as_ref(),
                    window: layer.window,
                },
                AttnInputs {
                    q,
                    k,
                    v,
                    m: 1,
                    base_pos: pos,
                    rope_flat: rope_pairs,
                },
                &mut s.kv,
                li,
                AttnMode::Trunk {
                    trace_layer: None,
                    cpu_attn,
                },
            )?;
            if let Some(b) = &layer.attn_out_bias {
                ops::add_assign_slice(&mut projected, b);
            }
            if attn_zero_enabled() {
                projected.iter_mut().for_each(|v| *v = 0.0);
            }
            if let Some(w) = &layer.post_attn_norm {
                ops::rmsnorm(&mut projected, w, c.rms_eps);
            }
            ops::add_assign_slice(&mut x, &projected);

            // Feed-forward, dense or routed.
            ffn_residual(layer, &mut x, &mut h, c.rms_eps, moe_zero_enabled())?;
        }
        s.kv.advance();
        Ok(x)
    }

    /// Apply the output head only at the last pipeline stage.
    pub fn finish_hidden(&self, hidden: &[f32]) -> Result<Vec<f32>> {
        if hidden.len() != self.config.hidden as usize || hidden.iter().any(|v| !v.is_finite()) {
            bail!("invalid pipeline output activation");
        }
        let output = self.output_head()?;
        let mut x = hidden.to_vec();
        ops::rmsnorm(&mut x, &self.output_norm, self.config.rms_eps);
        output.matmul(&x, 1)
    }

    /// Consume one token, return the greedy (argmax) next token. The
    /// tokenbuf path runs the argmax on the GPU and reads back one word
    /// instead of the whole vocabulary; ties resolve to the higher index,
    /// matching the CPU `max_by` below. `ALLPAKA_NO_ARGMAX` forces the
    /// logits path.
    pub fn forward_greedy(&self, token: u32, s: &mut Session) -> Result<u32> {
        let _gpu_session = self.gpu_session();
        let c = &self.config;
        let pos = s.pos();
        if token < c.vocab
            && matches!(c.rope_style, RopeStyle::Neox)
            && pos < s.kv.capacity()
            && !s.decode.cpu_attn
            && !s.decode.no_tokenbuf
            && !s.decode.no_argmax
        {
            if let Some(allpaka_backend::gpu::TokenOut::Argmax(next)) =
                self.forward_token_gpu(token, s, pos, true)?
            {
                let _span = profile::span(profile::Phase::Attend);
                s.kv.advance();
                return Ok(next);
            }
        }
        let logits = self.forward(token, s)?;
        Ok(argmax(&logits))
    }

    /// Greedy decode of `n` tokens starting from `token`. Prefers an on-device
    /// chain when the device supports embedding and greedy reduction.
    pub fn forward_greedy_n(&self, token: u32, s: &mut Session, n: usize) -> Result<Vec<u32>> {
        self.forward_greedy_n_excluding(token, s, n, &[])
    }

    /// As in [`Self::forward_greedy_n`], with a fixed list of token IDs
    /// excluded from every prediction. The input token itself may be in
    /// the list. IDs must be strictly increasing and leave a valid choice.
    pub fn forward_greedy_n_excluding(
        &self,
        token: u32,
        s: &mut Session,
        n: usize,
        excluded: &[u32],
    ) -> Result<Vec<u32>> {
        if excluded.len() >= self.config.vocab as usize
            || excluded.last().is_some_and(|&id| id >= self.config.vocab)
            || excluded.windows(2).any(|w| w[0] >= w[1])
        {
            bail!("expected sorted unique exclusions and at least one available vocabulary ID");
        }
        let _gpu_session = self.gpu_session();
        if n == 0 {
            return Ok(Vec::new());
        }
        // Limit the number of Metal dispatches outstanding at once. Long
        // generations still keep their KV and recurrent state across chunks.
        let limit = if cfg!(target_os = "macos") { 32 } else { n };
        let mut out = Vec::new();
        let mut t = token;
        if s.decode.greedy_chain {
            while n - out.len() > 1 {
                let count = (n - out.len()).min(limit);
                let Some(ids) = self.try_forward_greedy_chain(t, s, count, excluded)? else {
                    break;
                };
                if count == n {
                    return Ok(ids);
                }
                t = ids[count - 1];
                out.extend(ids);
            }
        }
        out.reserve(n - out.len());
        while out.len() < n {
            t = if excluded.is_empty() {
                self.forward_greedy(t, s)?
            } else {
                // Backends without a masked reduction still consume each
                // input exactly once, using the same logits as sampling.
                let mut logits = self.forward(t, s)?;
                for &id in excluded {
                    logits[id as usize] = f32::NEG_INFINITY;
                }
                argmax(&logits)
            };
            out.push(t);
        }
        Ok(out)
    }

    /// Consume the pending token and a short greedy continuation in one
    /// GPU submission sequence. The returned tokens are in the cache and
    /// the next prediction is still pending. A caller may truncate at a
    /// stop token, so models with recurrent state decline this path.
    pub fn try_greedy_round(
        &self,
        token: u32,
        s: &mut Session,
        count: usize,
    ) -> Result<Option<crate::speculate::Round>> {
        if !s.decode.greedy_chain || s.ssm.is_some() || !(2..=32).contains(&count) {
            return Ok(None);
        }
        let _gpu_session = self.gpu_session();
        let Some(mut emitted) = self.try_forward_greedy_chain(token, s, count, &[])? else {
            return Ok(None);
        };
        // The chain returns predictions. Shift them by one to describe
        // the inputs consumed, including the caller's pending token.
        let next = emitted.pop().expect("non-empty greedy chain");
        emitted.insert(0, token);
        Ok(Some(crate::speculate::Round {
            emitted,
            next,
            drafted: 0,
            accepted: 0,
        }))
    }

    fn try_forward_greedy_chain(
        &self,
        token: u32,
        s: &mut Session,
        n: usize,
        excluded: &[u32],
    ) -> Result<Option<Vec<u32>>> {
        let c = &self.config;
        let pos = s.pos();
        if token >= c.vocab
            || (!cfg!(target_os = "macos") && (c.gemma.is_some() || !excluded.is_empty()))
            || !matches!(c.rope_style, RopeStyle::Neox)
            || n > s.kv.capacity().saturating_sub(pos)
            || s.decode.cpu_attn
            || s.decode.no_tokenbuf
            || s.decode.no_argmax
        {
            return Ok(None);
        }
        #[cfg(target_os = "macos")]
        {
            let result = self.with_token_request(token, s, pos, n, true, |request| {
                let local = c
                    .gemma
                    .as_ref()
                    .map(|g| (self.local_rope_rows(pos, n), g.swa_window as usize));
                allpaka_backend::gpu::decode_greedy_chain_excluding(
                    request,
                    n,
                    local
                        .as_ref()
                        .map(|(rope, window)| (rope.as_slice(), *window)),
                    excluded,
                )
                .map_err(anyhow::Error::msg)
            })?;
            if result.is_some() {
                for _ in 0..n {
                    s.kv.advance();
                }
            }
            Ok(result)
        }
        #[cfg(not(target_os = "macos"))]
        self.try_forward_cuda_chain(token, s, n, pos)
    }

    #[cfg(not(target_os = "macos"))]
    fn try_forward_cuda_chain(
        &self,
        token: u32,
        s: &mut Session,
        n: usize,
        pos: usize,
    ) -> Result<Option<Vec<u32>>> {
        // First token: normal GPU greedy (captures/replays graph, syncs).
        let Some(allpaka_backend::gpu::TokenOut::Argmax(first)) =
            self.forward_token_gpu(token, s, pos, true)?
        else {
            return Ok(None);
        };
        s.kv.advance();
        if n == 1 {
            return Ok(Some(vec![first]));
        }
        // Remaining tokens stay on GPU: embed(d_argmax) + d_pos++ + graph.
        // Preparation may also decline. The first token has already been
        // consumed, so all declines here must resume from 'first'.
        let rest = self.with_token_request(first, s, pos + 1, n - 1, true, |request| {
            Ok(allpaka_backend::gpu::decode_greedy_continue(request, n - 1))
        })?;
        match rest {
            Some(rest) => {
                for _ in 0..(n - 1) {
                    s.kv.advance();
                }
                let mut out = Vec::with_capacity(n);
                out.push(first);
                out.extend(rest);
                Ok(Some(out))
            }
            None => {
                if tokenbuf_debug_enabled() {
                    eprintln!("tokenbuf: greedy chain continue declined; falling back");
                }
                // First token already committed; finish the rest one-by-one.
                let mut out = Vec::with_capacity(n);
                out.push(first);
                let mut t = first;
                for _ in 1..n {
                    t = self.forward_greedy(t, s)?;
                    out.push(t);
                }
                Ok(Some(out))
            }
        }
    }
}

/// The second half of a decoder block: `x += ffn(rmsnorm(x))`, with `h` as
/// the normed scratch. `zero_ffn` replaces the FFN output with zeros (the
/// ALLPAKA_MOE_ZERO diagnostic) while keeping the norm and the add.
fn ffn_residual(
    layer: &super::Layer<'_>,
    x: &mut [f32],
    h: &mut [f32],
    eps: f32,
    zero_ffn: bool,
) -> Result<()> {
    // A Nemotron-H mixer block ends at its residual add.
    if matches!(layer.ffn, Ffn::None) {
        return Ok(());
    }
    {
        let _s = profile::span(profile::Phase::FfnNorm);
        ops::rmsnorm_into(h, x, &layer.ffn_norm, eps);
    }
    let mut down = if zero_ffn {
        vec![0f32; h.len()]
    } else {
        layer.ffn.forward(h)?
    };
    if let Some(w) = &layer.post_ffn_norm {
        ops::rmsnorm(&mut down, w, eps);
    }
    let _s = profile::span(profile::Phase::FfnCombine);
    ops::add_assign_slice(x, &down);
    Ok(())
}

/// Why the whole-token GPU decode can never take these layers, decided once
/// at load from the weights alone. Per-session conditions (KV and SSM
/// regions) are still checked per call in `token_layers`.
pub(crate) fn token_path_decline(layers: &[super::Layer<'_>]) -> Option<&'static str> {
    for layer in layers {
        if layer.attn_norm_raw.is_empty() || layer.ffn_norm_raw.is_empty() {
            return Some("a layer norm is not raw F32");
        }
        if let Ffn::Moe {
            routing:
                RoutingPolicy {
                    gating,
                    weights_norm,
                    weights_scale,
                    ..
                },
            ..
        } = &layer.ffn
        {
            // The GPU top-k kernels only implement renormalized weights with
            // scale 1; anything else stays on the CPU.
            if matches!(gating, Gating::Sigmoid) && (!*weights_norm || *weights_scale != 1.0) {
                return Some("sigmoid gating with norm/scale");
            }
        }
    }
    None
}
