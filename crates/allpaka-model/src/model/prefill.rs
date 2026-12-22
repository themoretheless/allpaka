//! Batched prompt prefill and speculative verification passes.

use super::attention::{AttnInputs, AttnLayer, AttnMode};
use super::moe::RoutingPolicy;
use super::{
    attn_zero_enabled, moe::Ffn, moe_zero_enabled, prefuse_enabled, trace, Mixer, Model, Session,
};
use crate::config::{Gating, RopeStyle};
use crate::profile;
use allpaka_backend::{activation::Activation, ops, quantmat::QuantMat};
use anyhow::{bail, Result};

#[derive(Clone, Copy, Eq, PartialEq)]
enum BatchOutput {
    All,
    Last,
    Cache,
    #[cfg(target_os = "macos")]
    Project,
}

// A projected vocabulary row and residual activations can have the
// same length. Carry the actual result through KV commit explicitly.
enum BatchValue {
    Residual(Activation),
    #[cfg(target_os = "macos")]
    Logits(Vec<f32>),
}

impl BatchValue {
    fn residual(self) -> Result<Activation> {
        match self {
            Self::Residual(xs) => Ok(xs),
            #[cfg(target_os = "macos")]
            Self::Logits(_) => bail!("expected prefill activations, received logits"),
        }
    }
}

/// Aborts any in-flight GPU prefill/capture on early exit or panic unless disarmed.
pub(super) struct PrefillGuard {
    active: bool,
}

impl PrefillGuard {
    pub(super) fn new() -> Self {
        Self { active: true }
    }

    pub(super) fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for PrefillGuard {
    fn drop(&mut self) {
        if self.active {
            allpaka_backend::gpu::prefill_abort();
        }
    }
}

fn configured_chunk() -> Option<usize> {
    static CHUNK: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *CHUNK.get_or_init(|| {
        std::env::var("ALLPAKA_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
    })
}

#[cfg(any(target_os = "macos", test))]
fn grouped_chunk(
    hidden: u32,
    moe: &crate::config::MoeConfig,
    ssm: Option<&crate::config::SsmConfig>,
    available: u64,
) -> usize {
    // Grouping more hits for each expert amortizes the weight reads. Budget
    // for gate, up and down per hit plus residual and normalized rows. Allow
    // for power-of-two arena growth and the old buffers during reallocation.
    let hits = u64::from(moe.n_used) + u64::from(moe.n_shared);
    let per_hit = u64::from(moe.expert_ffn) * 2 + u64::from(hidden);
    // The GDN block reuses the expert arena for raw and convolved QKV,
    // the Z gate, the recurrent output, two gates and the projection.
    let recurrent = ssm.map_or(0, |s| {
        let heads = u64::from(s.n_group) + u64::from(s.dt_rank);
        heads
            .saturating_mul(u64::from(s.d_state))
            .saturating_mul(4)
            .saturating_add(2 * u64::from(s.dt_rank) + u64::from(hidden) + u64::from(moe.n_expert))
    });
    let bytes_per_row = recurrent
        .max(hits.saturating_mul(per_hit))
        .saturating_add(u64::from(hidden) * 2)
        .saturating_mul(4 * size_of::<f32>() as u64);
    if bytes_per_row > 0 && available / bytes_per_row >= 2048 {
        2048
    } else {
        512
    }
}

impl<'a> Model<'a> {
    /// Default for clients without local model geometry, including TCP pipelines.
    pub fn prefill_chunk() -> usize {
        configured_chunk().unwrap_or_else(|| {
            let on_cuda = cfg!(not(target_os = "macos")) && allpaka_backend::gpu::is_attached();
            if on_cuda {
                2048
            } else {
                512
            }
        })
    }

    /// Larger Metal batches reuse expert weights across more prompt tokens.
    /// Dense models keep their original scheduling granularity.
    pub fn prompt_chunk_size(&self) -> usize {
        #[cfg(target_os = "macos")]
        if configured_chunk().is_none() {
            if let Some(moe) = &self.config.moe {
                return grouped_chunk(
                    self.config.hidden,
                    moe,
                    self.config.ssm.as_ref(),
                    allpaka_backend::gpu::prefill_headroom(),
                );
            }
        }
        Self::prefill_chunk()
    }

    /// Prefill a complete prompt, returning logits only at its end. Intermediate
    /// chunks advance the session without reading the vocabulary projection.
    pub fn forward_prompt(&self, tokens: &[u32], s: &mut Session) -> Result<Vec<f32>> {
        if tokens.len() > s.capacity().saturating_sub(s.pos()) {
            bail!("prompt exceeds remaining session capacity");
        }
        let mut chunks = tokens.chunks(self.prompt_chunk_size());
        let Some(last) = chunks.next_back() else {
            bail!("empty token batch");
        };
        // Reject a bad later chunk before committing an earlier one.
        if tokens.len() != last.len() {
            if let Some(t) = tokens.iter().find(|&&t| t >= self.config.vocab) {
                bail!("token {t} out of vocabulary {}", self.config.vocab);
            }
        }
        for chunk in chunks {
            self.forward_batch_kv_only(chunk, s)?;
        }
        self.forward_batch(last, s)
    }

    /// Advance the cache without materializing the hidden rows on the host.
    /// Dropping the activation also returns shared Metal storage to the pool.
    pub fn forward_batch_kv_only(&self, tokens: &[u32], s: &mut Session) -> Result<()> {
        self.batch_output(tokens, s, BatchOutput::Cache).map(drop)
    }

    /// Consume one batch of consecutive tokens and return the last token's logits.
    pub fn forward_batch(&self, tokens: &[u32], s: &mut Session) -> Result<Vec<f32>> {
        let _gpu_session = self.gpu_session();
        static DUMP_HIDDEN: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let dump = DUMP_HIDDEN.get_or_init(|| std::env::var("ALLPAKA_DUMP_HIDDEN").ok());
        let m = tokens.len();
        // Keep short prompts on the GPU through the final vocabulary
        // projection. Recording and hidden-state dumps need the full path.
        #[cfg(target_os = "macos")]
        use allpaka_backend::gpu::BatchHead;
        #[cfg(target_os = "macos")]
        if m <= BatchHead::Last.max_rows()
            && dump.is_none()
            && !s.ssm.as_ref().is_some_and(|st| st.recording_slots())
        {
            if let [token] = tokens {
                if s.pos() < s.capacity() {
                    if let Some(logits) = self.try_token_logits(*token, s)? {
                        return Ok(logits);
                    }
                }
            } else if m >= 2 {
                match self.forward_rows_gpu(tokens, s, BatchHead::Last)? {
                    Some(allpaka_backend::gpu::TokenOut::Logits(logits)) => return Ok(logits),
                    Some(_) => bail!("short prefill returned no logits"),
                    None => {}
                }
            }
        }
        let hidden = self.config.hidden as usize;
        #[cfg(target_os = "macos")]
        if dump.is_none() && m > 1 {
            if let Some(logits) = self.hybrid_prompt(tokens, s)? {
                return Ok(logits);
            }
        }
        #[cfg(target_os = "macos")]
        let _prompt = allpaka_backend::gpu::prompt_projection_scope(s.pos(), m);
        let output = BatchOutput::Last;
        // A dump needs the residual, and recording or recurrent layers
        // must retain their existing completion and replay semantics.
        #[cfg(target_os = "macos")]
        let output = if dump.is_none()
            && s.ssm.is_none()
            && !self.output_norm_raw.is_empty()
            && allpaka_backend::runtime::get().prefill_zero_copy
            && self
                .layers
                .last()
                .is_some_and(|l| matches!(l.ffn, Ffn::Dense { .. }))
        {
            BatchOutput::Project
        } else {
            output
        };
        let result = self.batch_output(tokens, s, output)?;
        #[cfg(target_os = "macos")]
        if let BatchValue::Logits(logits) = result {
            return Ok(logits);
        }
        let mut xs = result.residual()?;
        let last_offset = (m - 1) * hidden;
        let last = &mut xs[last_offset..];
        ops::rmsnorm(last, &self.output_norm, self.config.rms_eps);
        // Debug hook: dump the post-norm hidden state (the head's input) to
        // compare against llama.cpp's /embedding for the same context.
        if let Some(path) = dump {
            use std::io::Write as _;
            let body: Vec<String> = last.iter().map(|v| format!("{v:.8e}")).collect();
            std::fs::File::create(path)
                .and_then(|mut f| f.write_all(body.join(" ").as_bytes()))
                .unwrap_or_else(|e| eprintln!("ALLPAKA_DUMP_HIDDEN write failed: {e}"));
        }
        self.output_head()?.matmul_activation(&xs, last_offset, 1)
    }

    /// The shared body of the batch paths: every layer over every position,
    /// returning the residual stream `[m, hidden]` before the output norm.
    pub fn forward_batch_hidden(&self, tokens: &[u32], s: &mut Session) -> Result<Vec<f32>> {
        self.forward_batch_activations(tokens, s)
            .map(Activation::into_vec)
    }

    pub(crate) fn forward_batch_activations(
        &self,
        tokens: &[u32],
        s: &mut Session,
    ) -> Result<Activation> {
        self.batch_output(tokens, s, BatchOutput::All)?.residual()
    }

    fn batch_output(
        &self,
        tokens: &[u32],
        s: &mut Session,
        output: BatchOutput,
    ) -> Result<BatchValue> {
        let _gpu_session = self.gpu_session();
        let c = &self.config;
        let m = tokens.len();
        if m == 0 {
            bail!("empty token batch");
        }
        if m > s.capacity().saturating_sub(s.pos()) {
            bail!("batch exceeds remaining session capacity");
        }
        if s.ssm.as_ref().is_some_and(|st| !st.slots_fit(m)) {
            bail!("batch exceeds armed rollback slots");
        }
        for &t in tokens {
            if t >= c.vocab {
                bail!("token {t} out of vocabulary {}", c.vocab);
            }
        }
        let hidden = c.hidden as usize;
        let head_dim = c.head_dim as usize;
        let base = s.pos();

        let embed_span = profile::span(profile::Phase::Embed);
        let embd = self.embedding()?;
        let mut xs = vec![0.0f32; m * hidden];
        for (i, &t) in tokens.iter().enumerate() {
            embd.row_into(t as usize, &mut xs[i * hidden..(i + 1) * hidden])?;
        }
        if self.embed_scale != 1.0 {
            xs.iter_mut().for_each(|v| *v *= self.embed_scale);
        }
        s.ensure_rope_cache(&self.rope_inv_freq, base + m);
        // Gemma 3's local layers rotate with their own base.
        let rope_swa: Vec<[f32; 2]> = if let Some(cpu) = self.local_cpu_rope() {
            let pairs = self.rope_inv_freq_swa.len();
            let mut table = Vec::with_capacity(m * pairs);
            for pos in base..base + m {
                cpu.append(&mut table, pos, pairs);
            }
            table
        } else {
            self.local_rope_rows(base, m)
        };
        // Each backend checks the requested combination of norms, activation
        // and attention geometry before accepting a fused layer.
        // The fused blocks rotate q and k and know a block as attention plus
        // FFN; a model without RoPE (Nemotron-H) is neither.
        let attn_block_ok = matches!(c.rope_style, RopeStyle::Neox)
            && c.rope_dim > 0
            && !s.decode.cpu_attn
            && !s.decode.no_tokenbuf;
        // Gemma's local layers past the window need the flash-attention mask
        // to carry the window (`set_attn_window`); without it they fit only
        // while the window covers the chunk.
        let window_ok = c.gemma.as_ref().is_none_or(|g| {
            base + m <= g.swa_window as usize || allpaka_backend::gpu::set_attn_window(None)
        });
        let prefill_fused_ok =
            attn_block_ok && window_ok && !s.ssm.as_ref().is_some_and(|st| st.needs_host_slots());
        drop(embed_span);

        #[cfg(target_os = "macos")]
        if let Some(rows) = self.hybrid_rows(&xs, m, s, false)? {
            return Ok(BatchValue::Residual(rows.into()));
        }

        // The fully fused prefill: xs lives on the GPU for the whole chunk,
        // norms / residual adds / router / combine all run there, and the
        // CPU only routes tokens to experts between the two command buffers
        // of each layer. Any decline falls back to the per-layer path below
        // with the ORIGINAL xs - every cache write is recomputed
        // identically, so a mid-chunk decline costs time, not correctness.
        if prefill_fused_ok && prefuse_enabled() {
            if let Some(done) = self.forward_batch_fused(&xs, m, base, s, output) {
                s.kv.commit(base + m);
                return Ok(done);
            }
        }

        // One scratch for the normalised activations, reused by every layer:
        // the old per-layer `xs.clone()` cost an allocation and an extra
        // write pass over ~8 MB, twice per layer.
        let mut hs_scratch = vec![0f32; m * hidden];
        trace("input_embed", 0, &xs[..hidden]);
        for (li, layer) in self.layers.iter().enumerate() {
            // A Nemotron-H feed-forward block mixes no tokens: its one norm
            // feeds the FFN directly.
            if matches!(layer.mixer, Mixer::None) {
                {
                    let _s = profile::span(profile::Phase::FfnNorm);
                    ops::rmsnorm_rows_into(&mut hs_scratch, &xs, &layer.ffn_norm, c.rms_eps);
                    trace("ffn_norm", li, &hs_scratch[..hidden]);
                }
                let down = if moe_zero_enabled() {
                    vec![0f32; m * hidden]
                } else {
                    layer.ffn.forward_batch(&hs_scratch, m, hidden)?
                };
                trace("ffn_out", li, &down[..hidden]);
                {
                    let _s = profile::span(profile::Phase::FfnCombine);
                    ops::add_assign_par(&mut xs, &down);
                }
                trace("l_out", li, &xs[..hidden]);
                continue;
            }
            // Attention, batched projections.
            let hs = {
                let _s = profile::span(profile::Phase::AttnNorm);
                ops::rmsnorm_rows_into(&mut hs_scratch, &xs, &layer.attn_norm, c.rms_eps);
                trace("attn_norm", li, &hs_scratch[..hidden]);
                &hs_scratch
            };

            // The Mamba2 branch (Nemotron-H's recurrent blocks): sequential
            // like the gated delta net, and the whole block.
            if let Some(mamba) = layer.mixer.mamba() {
                let projected = self.mamba_forward(li, mamba, hs, m, s)?;
                {
                    let _s = profile::span(profile::Phase::AttnOut);
                    ops::add_assign_par(&mut xs, &projected);
                }
                trace("l_out", li, &xs[..hidden]);
                continue;
            }

            // The gated-delta-net branch (linear-attention layers): the
            // recurrence is sequential by construction, the projections stay
            // batched over the whole chunk.
            if let Some(g) = layer.mixer.gdn() {
                let projected = self.gdn_forward(li, g, hs, m, s)?;
                {
                    let _s = profile::span(profile::Phase::AttnOut);
                    ops::add_assign_par(&mut xs, &projected);
                }
                trace("attn_residual", li, &xs[..hidden]);
                let hs = {
                    let _s = profile::span(profile::Phase::FfnNorm);
                    ops::rmsnorm_rows_into(&mut hs_scratch, &xs, &layer.ffn_norm, c.rms_eps);
                    trace("attn_post_norm", li, &hs_scratch[..hidden]);
                    &hs_scratch
                };
                let down = layer.ffn.forward_batch(hs, m, hidden)?;
                trace("ffn_out", li, &down[..hidden]);
                {
                    let _s = profile::span(profile::Phase::FfnCombine);
                    ops::add_assign_par(&mut xs, &down);
                }
                trace("l_out", li, &xs[..hidden]);
                continue;
            }
            let aw = layer.mixer.attn().expect("attention layer without weights");
            let rope_flat = if layer.window.is_some() {
                rope_swa.as_slice()
            } else {
                &s.rope_cache[base * s.rope_cache_pairs..(base + m) * s.rope_cache_pairs]
            };
            // The whole attention half - qkv, per-row norm+rope, cache
            // store, causal attention, output projection - as one command
            // buffer, mirroring the decode token buffer. Declines fall to
            // the step-by-step path below. It has no sliding window, so a
            // Gemma local layer takes it only while the window covers the
            // whole chunk; the sandwich norms run on the host after it.
            let windowed = layer.window.filter(|&w| base + m > w);
            if attn_block_ok
                && (windowed.is_none() || allpaka_backend::gpu::set_attn_window(windowed))
            {
                let fused = {
                    let _s = profile::span(profile::Phase::Attend);
                    let scale = 1.0 / (head_dim as f32).sqrt();
                    s.kv.gpu_view(li).and_then(|(cache, k_off, v_off)| {
                        QuantMat::prefill_attn_block(
                            &aw.wq,
                            &aw.wk,
                            &aw.wv,
                            &aw.wo,
                            hs,
                            m,
                            layer.q_norm.as_deref(),
                            layer.k_norm.as_deref(),
                            rope_flat,
                            c.rope_dim as usize,
                            false,
                            aw.gate_in_q,
                            layer.bias.as_ref().map(|b| (b.q.1, b.k.1, b.v.1)),
                            c.rms_eps,
                            cache,
                            (k_off, v_off),
                            (
                                c.kv_dim(),
                                head_dim,
                                c.n_heads as usize,
                                c.n_kv_heads as usize,
                            ),
                            base,
                            scale,
                            None,
                            None,
                        )
                    })
                };
                if windowed.is_some() {
                    allpaka_backend::gpu::set_attn_window(None);
                }
                if let Some(mut projected) = fused {
                    if let Some(w) = &layer.post_attn_norm {
                        projected
                            .chunks_mut(hidden)
                            .for_each(|row| ops::rmsnorm(row, w, c.rms_eps));
                    }
                    {
                        let _s = profile::span(profile::Phase::AttnOut);
                        ops::add_assign_par(&mut xs, &projected);
                    }
                    let hs = {
                        let _s = profile::span(profile::Phase::FfnNorm);
                        ops::rmsnorm_rows_into(&mut hs_scratch, &xs, &layer.ffn_norm, c.rms_eps);
                        &hs_scratch
                    };
                    let mut down = layer.ffn.forward_batch(hs, m, hidden)?;
                    if let Some(w) = &layer.post_ffn_norm {
                        down.chunks_mut(hidden)
                            .for_each(|row| ops::rmsnorm(row, w, c.rms_eps));
                    }
                    {
                        let _s = profile::span(profile::Phase::FfnCombine);
                        ops::add_assign_par(&mut xs, &down);
                    }
                    continue;
                }
            }

            // Batch the three projection matrices together: on the GPU this is
            // one command buffer and one wait instead of three independent
            // decode passes, which matters a lot for prefill throughput.
            let qkv_span = profile::span(profile::Phase::Qkv);
            let mut qkv =
                QuantMat::matmul_many(&[(&aw.wq, &hs[..]), (&aw.wk, &hs[..]), (&aw.wv, &hs[..])])?;
            drop(qkv_span);
            let v = qkv.pop().expect("v");
            let k = qkv.pop().expect("k");
            let q = qkv.pop().expect("q");

            let mut projected = self.run_cpu_attention_from_qkv(
                AttnLayer {
                    window: layer.window,
                    aw,
                    q_norm: layer.q_norm.as_deref(),
                    k_norm: layer.k_norm.as_deref(),
                    bias: layer.bias.as_ref(),
                },
                AttnInputs {
                    q,
                    k,
                    v,
                    m,
                    base_pos: base,
                    rope_flat,
                },
                &mut s.kv,
                li,
                AttnMode::Trunk {
                    trace_layer: Some(li),
                    cpu_attn: s.decode.cpu_attn,
                },
            )?;
            if let Some(b) = &layer.attn_out_bias {
                super::loader::add_bias_rows(&mut projected, b);
            }
            if attn_zero_enabled() {
                projected.iter_mut().for_each(|v| *v = 0.0);
            }
            if let Some(w) = &layer.post_attn_norm {
                projected
                    .chunks_mut(hidden)
                    .for_each(|row| ops::rmsnorm(row, w, c.rms_eps));
            }
            trace("attn_output", li, &projected[..hidden]);
            ops::add_assign_slice(&mut xs, &projected);
            trace("attn_residual", li, &xs[..hidden]);
            // A Nemotron-H attention block ends at its residual add.
            if matches!(layer.ffn, Ffn::None) {
                continue;
            }

            // Every position has contributed its KV. For next-token
            // inference only the final row reaches the output head.
            let offset = if output != BatchOutput::All
                && li + 1 == self.layers.len()
                && super::arm_cpu()
                && matches!(layer.ffn, Ffn::Dense { .. })
            {
                (m - 1) * hidden
            } else {
                0
            };
            let xs = &mut xs[offset..];
            let hs_scratch = &mut hs_scratch[offset..];
            let m = xs.len() / hidden;
            // Feed-forward, batched.
            let hs = {
                let _s = profile::span(profile::Phase::FfnNorm);
                ops::rmsnorm_rows_into(hs_scratch, xs, &layer.ffn_norm, c.rms_eps);
                trace("attn_post_norm", li, &hs_scratch[..hidden]);
                &*hs_scratch
            };
            let mut down = if moe_zero_enabled() {
                vec![0f32; m * hidden]
            } else {
                layer.ffn.forward_batch(hs, m, hidden)?
            };
            if let Some(w) = &layer.post_ffn_norm {
                down.chunks_mut(hidden)
                    .for_each(|row| ops::rmsnorm(row, w, c.rms_eps));
            }
            trace("ffn_out", li, &down[..hidden]);
            {
                let _s = profile::span(profile::Phase::FfnCombine);
                ops::add_assign_par(xs, &down);
            }
            trace("l_out", li, &xs[..hidden]);
        }
        s.kv.commit(base + m);
        Ok(BatchValue::Residual(xs.into()))
    }

    /// The GPU-resident prefill chunk; `None` means "fall back to the
    /// per-layer path" and guarantees no partial state the fallback could
    /// trip over (the KV cache is rewritten identically from layer 0).
    fn forward_batch_fused(
        &self,
        xs: &[f32],
        m: usize,
        base: usize,
        s: &mut Session,
        output: BatchOutput,
    ) -> Option<BatchValue> {
        let hidden = self.config.hidden as usize;
        allpaka_backend::gpu::prefill_graph_key(self.prefill_graph_key(m, base, s));
        if let Some(done) = allpaka_backend::gpu::prefill_replay(xs) {
            return Some(BatchValue::Residual(done.into()));
        }
        allpaka_backend::gpu::prefill_begin(xs)?;
        let mut guard = PrefillGuard::new();
        // Deferred buffers of earlier layers may still be in flight when a
        // layer declines; wait them out before the CPU fallback runs.
        let done = self.forward_batch_fused_layers(xs, m, base, s, output);
        if self.config.gemma.is_some() {
            allpaka_backend::gpu::set_attn_window(None);
        }
        done?;
        #[cfg(target_os = "macos")]
        if output == BatchOutput::Project {
            if let Ok(head) = self.output_head() {
                let (ty, weights) = head.raw();
                if let Some(logits) =
                    allpaka_backend::gpu::prefill_project_last(m, hidden, ty, weights, head.n_out)
                {
                    guard.disarm();
                    return Some(BatchValue::Logits(logits));
                }
            }
        }
        let out = allpaka_backend::gpu::prefill_end_output(m * hidden)?;
        guard.disarm();
        Some(BatchValue::Residual(out))
    }

    /// Identity of a fused prefill chunk for CUDA graph replay: everything a
    /// captured chunk bakes in besides its residual input (model, chunk
    /// length, KV base, KV device buffer, RoPE table slice). 0 (no replay)
    /// for models with GDN or MoE layers, whose blocks synchronize mid-chunk.
    fn prefill_graph_key(&self, m: usize, base: usize, s: &mut Session) -> u64 {
        let dense_attn = self
            .layers
            .iter()
            .all(|l| l.mixer.gdn().is_none() && matches!(l.ffn, Ffn::Dense { .. }));
        // Small chunks gain nothing from a graph; keep them from evicting
        // the key of the large chunk in between (0 leaves graph state alone).
        // Gemma's local RoPE table is rebuilt per call, so it never replays.
        if !dense_attn || m < 64 || self.config.gemma.is_some() {
            return 0;
        }
        let Some((cache, _, _)) = s.kv.gpu_view(0) else {
            return 0;
        };
        let cache_id = cache.graph_id();
        if cache_id == 0 {
            return 0;
        }
        let pairs = s.rope_cache_pairs;
        let rope = s.rope_cache[base * pairs..].as_ptr() as u64;
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for v in [
            self as *const Self as u64,
            m as u64,
            base as u64,
            cache_id,
            rope,
            pairs as u64,
        ] {
            h = (h ^ v).wrapping_mul(0x0000_0100_0000_01b3);
            h ^= h >> 29;
        }
        h.max(1)
    }

    /// The per-layer loop of the fused prefill chunk, split out so a
    /// mid-chunk decline can drain the deferred buffers first.
    fn forward_batch_fused_layers(
        &self,
        xs: &[f32],
        m: usize,
        base: usize,
        s: &mut Session,
        output: BatchOutput,
    ) -> Option<()> {
        let c = &self.config;
        let hidden = c.hidden as usize;
        let head_dim = c.head_dim as usize;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let rope_global = &s.rope_cache[base * s.rope_cache_pairs..(base + m) * s.rope_cache_pairs];
        // Gemma 3's local layers rotate with their own base.
        let rope_swa = self.local_rope_rows(base, m);
        for (li, layer) in self.layers.iter().enumerate() {
            if layer.attn_norm_raw.is_empty() || layer.ffn_norm_raw.is_empty() {
                return None;
            }
            if (layer.post_attn_norm.is_some() && layer.post_attn_norm_raw.is_empty())
                || (layer.post_ffn_norm.is_some() && layer.post_ffn_norm_raw.is_empty())
            {
                return None;
            }
            let rope_flat = if layer.window.is_some() {
                rope_swa.as_slice()
            } else {
                rope_global
            };
            // Router bytes for the fused attention block: MoE layers have a
            // real F32 router; a leading Dense layer (GLM's layer 0) has
            // none and skips the router matmul entirely.
            let (router_raw, n_expert) = match &layer.ffn {
                Ffn::Moe { router, .. } => {
                    let (router_ty, router_raw) = router.raw();
                    if router_ty != allpaka_gguf::GgmlType::F32 {
                        return None;
                    }
                    (router_raw, router.n_out)
                }
                Ffn::Dense { .. } => (&[][..], 0),
                Ffn::Relu2(_) | Ffn::Relu2Moe(_) | Ffn::None => return None,
            };
            let (cache, k_off, v_off) = s.kv.gpu_view(li)?;
            // Every position still reaches the cache. On dense layers only
            // the final output tile is needed after that, whatever the
            // weight format. Routed batches keep the original schedule.
            let final_attention = cfg!(target_os = "macos")
                && output != BatchOutput::All
                && li + 1 == self.layers.len()
                && layer.mixer.attn().is_some();
            let last_dense = final_attention
                && matches!(head_dim, 64 | 128)
                && matches!(&layer.ffn, Ffn::Dense { .. });
            // Up to two tiles the suffix would take another attention kernel
            // and round differently, which only a discarded output allows.
            let first = if last_dense && (m > 64 || output == BatchOutput::Cache) {
                m.saturating_sub(32)
            } else {
                0
            };
            #[cfg(target_os = "macos")]
            if first != 0 {
                allpaka_backend::gpu::prefill_final_rows(first)?;
            }
            let fusion = Some(allpaka_backend::gpu::PrefillFusion {
                attn_norm: layer.attn_norm_raw,
                ffn_norm: layer.ffn_norm_raw,
                router: router_raw,
                n_expert,
                post_attn_norm: layer.post_attn_norm_raw,
            });
            // The gated-delta-net branch (qwen35moe linear-attention layers):
            // its own fused block, same contract as the attention one.
            let logits = if let Some(g) = layer.mixer.gdn() {
                let ssm = s.ssm.as_mut().expect("gdn layer without ssm cache");
                let (conv_off, state_off) = (ssm.conv_off(li), ssm.state_off(li));
                let (region, slots) = ssm.regions_for_gpu();
                let region = region?;
                let sc = c.ssm.as_ref().expect("gdn arch");
                let _s = profile::span(profile::Phase::Attend);
                QuantMat::prefill_gdn_block(
                    &g.wqkv,
                    &g.zgate,
                    &g.alpha,
                    &g.beta,
                    g.conv1d_raw,
                    &g.a,
                    &g.dt,
                    &g.ssm_norm,
                    &g.ssm_out,
                    (
                        sc.n_group as usize,
                        sc.dt_rank as usize,
                        sc.d_state as usize,
                        sc.d_conv as usize,
                    ),
                    hidden,
                    m,
                    c.rms_eps,
                    region,
                    slots,
                    (conv_off, state_off),
                    fusion,
                )?
            } else {
                let aw = layer.mixer.attn().expect("attn weights");
                let _s = profile::span(profile::Phase::Attend);
                let windowed = layer.window.filter(|&w| base + m > w);
                if !allpaka_backend::gpu::set_attn_window(windowed) && windowed.is_some() {
                    return None;
                }
                QuantMat::prefill_attn_block(
                    &aw.wq,
                    &aw.wk,
                    &aw.wv,
                    &aw.wo,
                    xs,
                    m,
                    layer.q_norm.as_deref(),
                    layer.k_norm.as_deref(),
                    rope_flat,
                    c.rope_dim as usize,
                    false,
                    aw.gate_in_q,
                    layer.bias.as_ref().map(|b| (b.q.1, b.k.1, b.v.1)),
                    c.rms_eps,
                    cache,
                    (k_off, v_off),
                    (
                        c.kv_dim(),
                        head_dim,
                        c.n_heads as usize,
                        c.n_kv_heads as usize,
                    ),
                    base,
                    scale,
                    fusion,
                    None,
                )?
            };

            // Post-normalized attention still has to populate the entire
            // cache. Only narrow the FFN after that work is encoded.
            // Keep the same 32-row reduction as a full GeGLU projection.
            let last_geglu = final_attention
                && head_dim == 256
                && matches!(
                    &layer.ffn,
                    Ffn::Dense { w_gate, w_up, w_down, gelu: true, .. }
                        if w_gate.raw().0 == allpaka_gguf::GgmlType::Q5_0
                            && w_up.raw().0 == w_gate.raw().0
                            && matches!(
                                w_down.raw().0,
                                allpaka_gguf::GgmlType::Q4K | allpaka_gguf::GgmlType::Q6K
                            )
                );
            if (last_dense || last_geglu) && output == BatchOutput::Cache {
                return Some(());
            }
            #[cfg(target_os = "macos")]
            let first = if last_geglu && matches!(m, 33..=96 | 256..) {
                allpaka_backend::gpu::prefill_final_rows(m - 32)?;
                m - 32
            } else {
                first
            };
            let m = m - first;

            // CPU routing between the two command buffers: gating + top-k
            // per token over the logits the attention buffer produced. A
            // Dense layer is one "group" covering every token with weight 1.
            let router_span = profile::span(profile::Phase::Router);
            let (gate_m, up_m, down_m, ffn_w, sh_m);
            let mut gpu_route = None;
            use allpaka_backend::gpu::{ExpertGroups, GroupedRoute};
            let (groups, total_rows) = match &layer.ffn {
                Ffn::Moe {
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared,
                    expert_ffn,
                    routing:
                        RoutingPolicy {
                            n_used,
                            gating,
                            weights_norm,
                            weights_scale,
                        },
                    router_bias,
                    ..
                } => {
                    gate_m = gate_exps;
                    up_m = up_exps;
                    down_m = down_exps;
                    ffn_w = *expert_ffn;
                    sh_m = shared
                        .as_ref()
                        .map(|sh| (&sh.gate, &sh.up, &sh.down, sh.gate_out.as_ref()));
                    let route = GroupedRoute {
                        n_used: *n_used,
                        norm: *weights_norm,
                        scale: *weights_scale,
                        bias: router_bias.as_ref().map(|b| b.0.as_slice()),
                        sigmoid: *gating == Gating::Sigmoid,
                    };
                    if logits.is_empty() {
                        // The backend builds both the row table and CSR
                        // and checks its own limit on experts per token.
                        gpu_route = Some(route);
                        (ExpertGroups::default(), m.checked_mul(*n_used)?)
                    } else {
                        // The per-token gate for a shared expert needs the
                        // normalized activations, which are still on the GPU.
                        if shared.as_ref().is_some_and(|sh| sh.gate_out.is_some()) {
                            return None;
                        }
                        let groups = route.group(&logits, m, n_expert, shared.is_some())?;
                        let rows = groups.tok.len();
                        (groups, rows)
                    }
                }
                Ffn::Dense {
                    w_gate,
                    w_up,
                    w_down,
                    ..
                } => {
                    gate_m = w_gate;
                    up_m = w_up;
                    down_m = w_down;
                    ffn_w = w_gate.n_out;
                    sh_m = None;
                    let rows = u32::try_from(m).ok()?;
                    (
                        ExpertGroups {
                            table: vec![[0, 0, rows]],
                            tok: (0..rows).collect(),
                            tok_off: (0..=rows).collect(),
                            hit_row: (0..rows).collect(),
                            hit_w: vec![1.; m],
                        },
                        m,
                    )
                }
                Ffn::Relu2(_) | Ffn::Relu2Moe(_) | Ffn::None => return None,
            };
            drop(router_span);

            let _f = profile::span(profile::Phase::Ffn);
            // Combine the residual with the next layer's attention norm.
            // When only final logits are requested, the last combine can
            // feed the vocabulary projection in the same command buffer.
            let next_norm = self
                .layers
                .get(li + 1)
                .map(|l| (l.attn_norm_raw, c.rms_eps))
                .filter(|(raw, _)| !raw.is_empty());
            #[cfg(target_os = "macos")]
            let next_norm = if li + 1 == self.layers.len() && output == BatchOutput::Project {
                Some((self.output_norm_raw, c.rms_eps))
            } else {
                next_norm
            };
            QuantMat::ffn_grouped(
                gate_m,
                up_m,
                down_m,
                n_expert.max(1),
                hidden,
                ffn_w,
                &groups.table,
                &[],
                &groups.tok,
                total_rows,
                Some(allpaka_backend::gpu::GroupedCombine {
                    tok_off: &groups.tok_off,
                    hit_row: &groups.hit_row,
                    hit_w: &groups.hit_w,
                    m,
                    next_norm,
                    post_norm: (!layer.post_ffn_norm_raw.is_empty())
                        .then_some((layer.post_ffn_norm_raw, c.rms_eps)),
                    gelu: matches!(layer.ffn, Ffn::Dense { gelu: true, .. }),
                }),
                sh_m,
                gpu_route,
            )?;
        }
        Some(())
    }

    /// [`forward_batch_full`] plus every row's output-normed hidden (the
    /// LM head's input): MTP speculation needs the trunk hidden at the
    /// accepted row to seed the next draft round (llama's t_h_nextn).
    pub fn forward_batch_full_hn(
        &self,
        tokens: &[u32],
        s: &mut Session,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let _gpu_session = self.gpu_session();
        let m = tokens.len();
        let hidden = self.config.hidden as usize;
        let mut xs = self.forward_batch_activations(tokens, s)?;
        for row in xs.chunks_mut(hidden) {
            ops::rmsnorm(row, &self.output_norm, self.config.rms_eps);
        }
        let logits = self.output_head()?.matmul_activation(&xs, 0, m)?;
        Ok((logits, xs.into_vec()))
    }

    /// Like [`forward_batch`], but returns the logits of EVERY position,
    /// `[m, vocab]` row-major.
    ///
    /// This is what speculative verification consumes: the target model runs
    /// the draft's tokens as one batch and needs its own next-token opinion
    /// at each of them, not just the last. The cost over `forward_batch` is
    /// m output projections instead of one - noise next to the layers.
    pub fn forward_batch_full(&self, tokens: &[u32], s: &mut Session) -> Result<Vec<f32>> {
        let _gpu_session = self.gpu_session();
        let m = tokens.len();
        let hidden = self.config.hidden as usize;
        let mut xs = self.forward_batch_activations(tokens, s)?;
        for row in xs.chunks_mut(hidden) {
            ops::rmsnorm(row, &self.output_norm, self.config.rms_eps);
        }
        self.output_head()?.matmul_activation(&xs, 0, m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires ALLPAKA_TEST_MODEL and Metal"]
    fn final_layer_suffix_preserves_all_cache_rows() {
        use allpaka_backend::gpu;
        let path = std::env::var("ALLPAKA_TEST_MODEL").unwrap();
        let file = allpaka_gguf::GgufFile::open(std::path::Path::new(&path)).unwrap();
        let model = Model::load(&file).unwrap();
        assert!(gpu::is_attached());
        let hidden = model.config.hidden as usize;
        let dim = model.config.head_dim as usize;
        // Cross a tile, start at an unaligned position, exercise padded
        // and exact-fit cache storage and reuse the session after prefill.
        for (base, count, pad) in [
            (0, 33, 7),
            (0, 64, 8),
            (19, 65, 8),
            (19, 67, 0),
            (32, 96, 8),
        ] {
            let end = base + count;
            let tokens: Vec<_> = (0..end)
                .map(|i| (733 * i as u32 + 17) % model.config.vocab.min(30000))
                .collect();
            let run = |mode| {
                let mut session = model.new_session(end + pad);
                if base != 0 {
                    model
                        .forward_batch_kv_only(&tokens[..base], &mut session)
                        .unwrap();
                }
                let before = gpu::shared_activation_stats().outputs;
                let output = model
                    .batch_output(&tokens[base..], &mut session, mode)
                    .unwrap()
                    .residual()
                    .unwrap();
                assert_eq!(session.pos(), end);
                assert!(
                    gpu::shared_activation_stats().outputs > before,
                    "expected fused prefill"
                );
                (session, output[(count - 1) * hidden..].to_vec())
            };
            let (mut full, expected) = run(BatchOutput::All);
            assert!(expected.iter().all(|x| x.is_finite()));
            let mut suffix = Vec::new();
            for mode in [BatchOutput::Last, BatchOutput::Cache] {
                let (short, last) = run(mode);
                if mode == BatchOutput::Last {
                    assert!(expected == last, "last hidden row at {base}+{count}");
                }
                for (l, layer) in model.layers.iter().enumerate() {
                    if layer.mixer.attn().is_none() {
                        continue;
                    }
                    for pos in 0..end {
                        for h in 0..model.config.n_kv_heads as usize {
                            assert!(
                                full.kv.k_at(l, pos, h, dim) == short.kv.k_at(l, pos, h, dim)
                                    && full.kv.v_at(l, pos, h, dim)
                                        == short.kv.v_at(l, pos, h, dim),
                                "layer {l}, position {pos}, KV head {h}"
                            );
                        }
                    }
                }
                if let Some(ssm) = full.ssm.as_ref() {
                    assert!(ssm.snapshot() == short.ssm.as_ref().unwrap().snapshot());
                }
                suffix.push(short);
            }
            if pad > 0 {
                let logits = model.forward(11, &mut full).unwrap();
                for mut short in suffix {
                    assert!(model.forward(11, &mut short).unwrap() == logits);
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires a dense ALLPAKA_TEST_MODEL and Metal"]
    fn final_projection_matches_residual_head_and_next_step() {
        let path = std::env::var("ALLPAKA_TEST_MODEL").unwrap();
        let file = allpaka_gguf::GgufFile::open(std::path::Path::new(&path)).unwrap();
        let model = Model::load(&file).unwrap();
        assert!(allpaka_backend::gpu::is_attached());
        let head = model.output_head().unwrap();
        let hidden = model.config.hidden as usize;
        for (base, rows) in [(0, 17), (0, 32), (11, 33), (19, 67), (0, 480)] {
            let end = base + rows;
            let tokens: Vec<_> = (0..end)
                .map(|i| (733 * i as u32 + 17) % model.config.vocab.min(30000))
                .collect();
            let run = |mode| {
                let mut session = model.new_session(end + 1);
                if base > 0 {
                    model
                        .forward_batch_kv_only(&tokens[..base], &mut session)
                        .unwrap();
                }
                let output = model
                    .batch_output(&tokens[base..], &mut session, mode)
                    .unwrap();
                assert_eq!(session.pos(), end);
                (session, output)
            };
            let (mut reference, output) = run(BatchOutput::Last);
            let mut residual = output.residual().unwrap();
            let offset = (rows - 1) * hidden;
            ops::rmsnorm(
                &mut residual[offset..],
                &model.output_norm,
                model.config.rms_eps,
            );
            let expected = head.matmul_activation(&residual, offset, 1).unwrap();
            let (mut projected, result) = run(BatchOutput::Project);
            let BatchValue::Logits(actual) = result else {
                panic!("head declined at {base}+{rows}")
            };
            assert_eq!(actual.len(), expected.len());
            for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    a.is_finite() && b.is_finite() && (a - b).abs() < 1e-4,
                    "logit {i} at {base}+{rows}: {a} vs {b}"
                );
            }
            assert!(
                model.forward(11, &mut reference).unwrap()
                    == model.forward(11, &mut projected).unwrap()
            );
        }
    }

    #[test]
    fn grouped_batches_respect_working_set_headroom() {
        let mut experts = crate::config::MoeConfig {
            n_expert: 128,
            n_used: 8,
            expert_ffn: 768,
            leading_dense: 0,
            n_shared: 0,
            gating: Gating::Softmax,
            weights_norm: true,
            weights_scale: 1.0,
        };
        assert_eq!(grouped_chunk(2048, &experts, None, 0), 512);
        assert_eq!(grouped_chunk(2048, &experts, None, 1 << 30), 2048);
        experts.n_shared = 1;
        assert_eq!(grouped_chunk(2048, &experts, None, 1 << 30), 512);
        assert_eq!(grouped_chunk(4096, &experts, None, 4 << 30), 2048);
        let mut ssm = crate::config::SsmConfig {
            d_inner: 4096,
            d_state: 128,
            dt_rank: 32,
            n_group: 16,
            d_conv: 4,
        };
        assert_eq!(grouped_chunk(2048, &experts, Some(&ssm), 2 << 30), 2048);
        ssm.dt_rank = 128;
        assert_eq!(grouped_chunk(2048, &experts, Some(&ssm), 2 << 30), 512);
    }
}
