//! Nemotron-H over the fused Metal pass: one submission for every block of a
//! token or a prompt chunk. Routed blocks join it for single-row decode; a
//! prompt chunk with routed blocks, and anything else the pass cannot express
//! (biases, latent experts, armed rollback slots), declines to the per-layer
//! path.

use super::{moe::Ffn, trace_enabled, Mixer, Model, Session};
use crate::config::Gating;
use crate::kv::Region;
use allpaka_backend::{gpu, quantmat::QuantMat};
use anyhow::{bail, Context, Result};

/// The norms, conv taps and per-head vectors of every block, copied once
/// into one GPU-visible region.
pub(crate) struct HybridWeights {
    // Declared before `_store` so the GPU wrapper drops before its memory.
    region: gpu::SharedRegion,
    _store: Region,
    /// Per block: the norm, a Mamba2 block's vectors, and a routed block's
    /// selection bias.
    layers: Vec<(usize, Option<gpu::MambaConsts>, Option<usize>)>,
    output_norm: usize,
}

struct Packer(Vec<f32>);

impl Packer {
    fn put(&mut self, v: &[f32]) -> usize {
        // Norms are bound by offset and read as float4.
        self.0.resize(self.0.len().next_multiple_of(64), 0.0);
        let at = self.0.len();
        self.0.extend_from_slice(v);
        at
    }
}

fn mat<'b>(w: &'b QuantMat<'_>) -> gpu::HybridMat<'b> {
    let (ty, bytes) = w.raw();
    (ty, bytes, w.n_in, w.n_out)
}

impl HybridWeights {
    fn new(model: &Model) -> Option<Self> {
        if !model.config.architecture.single_op_blocks()
            || !gpu::is_attached()
            || model.output_norm.is_empty()
            || model.embd.is_none()
        {
            return None;
        }
        let mut pack = Packer(Vec::new());
        let mut layers = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            layers.push(match (&layer.mixer, &layer.ffn) {
                (Mixer::None, Ffn::Relu2(mlp))
                    if mlp.up_bias.is_none() && mlp.down_bias.is_none() =>
                {
                    (pack.put(&layer.ffn_norm), None, None)
                }
                (Mixer::None, Ffn::Relu2Moe(moe))
                    if moe.latent_down.is_none()
                        && moe.latent_up.is_none()
                        && moe.routing.gating == Gating::Sigmoid
                        && moe
                            .shared
                            .as_ref()
                            .is_none_or(|sh| sh.up_bias.is_none() && sh.down_bias.is_none()) =>
                {
                    let norm = pack.put(&layer.ffn_norm);
                    (norm, None, moe.select_bias.as_deref().map(|b| pack.put(b)))
                }
                (Mixer::Attention(aw), Ffn::None)
                    if layer.bias.is_none()
                        && layer.attn_out_bias.is_none()
                        && layer.q_norm.is_none()
                        && layer.k_norm.is_none()
                        && layer.window.is_none()
                        && !aw.gate_in_q =>
                {
                    (pack.put(&layer.attn_norm), None, None)
                }
                (Mixer::Mamba2(b), Ffn::None) => {
                    let norm = pack.put(&layer.attn_norm);
                    let consts = gpu::MambaConsts {
                        taps: pack.put(&b.conv1d_t),
                        conv_bias: pack.put(&b.conv_bias),
                        dt_bias: pack.put(&b.dt_bias),
                        a: pack.put(&b.a),
                        d: pack.put(&b.d),
                        norm: pack.put(&b.norm),
                    };
                    (norm, Some(consts), None)
                }
                _ => return None,
            });
        }
        let output_norm = pack.put(&model.output_norm);
        let mut store = Region::zeroed(pack.0.len() * 2);
        for (to, v) in store.as_bytes_mut().chunks_exact_mut(4).zip(&pack.0) {
            to.copy_from_slice(&v.to_ne_bytes());
        }
        // SAFETY: `region` precedes `_store` in this struct, so the wrapped
        // memory outlives the wrapper, and nothing writes it again.
        let region = unsafe { gpu::wrap_region(store.as_bytes()) }?;
        Some(Self {
            region,
            _store: store,
            layers,
            output_norm,
        })
    }
}

impl Model<'_> {
    /// The last chunk of a prompt on the fused pass.
    pub(super) fn hybrid_prompt(
        &self,
        tokens: &[u32],
        s: &mut Session,
    ) -> Result<Option<Vec<f32>>> {
        if !self.config.architecture.single_op_blocks()
            || tokens.len() > s.capacity().saturating_sub(s.pos())
            || tokens.iter().any(|&t| t >= self.config.vocab)
        {
            return Ok(None);
        }
        let hidden = self.config.hidden as usize;
        let embd = self.embedding()?;
        let mut xs = vec![0.0f32; tokens.len() * hidden];
        for (row, &t) in xs.chunks_mut(hidden).zip(tokens) {
            embd.row_into(t as usize, row)?;
        }
        self.hybrid_rows(&xs, tokens.len(), s, true)
    }

    /// Run `m` embedded rows through every block and advance the session.
    /// Returns the last row's logits, or the residual rows without `logits`.
    /// `None` leaves the session untouched.
    pub(super) fn hybrid_rows(
        &self,
        xs: &[f32],
        m: usize,
        s: &mut Session,
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let c = &self.config;
        if !c.architecture.single_op_blocks()
            || s.decode.cpu_attn
            || s.decode.no_tokenbuf
            || trace_enabled()
            || super::moe_zero_enabled()
            || super::gdn_zero_enabled()
        {
            return Ok(None);
        }
        let Some(weights) = self.hybrid.get_or_init(|| HybridWeights::new(self)) else {
            return Ok(None);
        };
        let Some(shape) = c.ssm.as_ref() else {
            return Ok(None);
        };
        let pos = s.pos();
        let Some(ssm) = s.ssm.as_mut().filter(|ssm| !ssm.recording_slots()) else {
            return Ok(None);
        };
        if ssm.gpu_view().is_none() || s.kv.gpu_view(0).is_none() {
            return Ok(None);
        }
        let ssm = &*ssm;
        let mut layers = Vec::with_capacity(self.layers.len());
        for (li, (layer, &(norm, consts, bias))) in
            self.layers.iter().zip(&weights.layers).enumerate()
        {
            let op = match (&layer.mixer, &layer.ffn, consts) {
                (Mixer::Mamba2(b), _, Some(consts)) => gpu::HybridOp::Mamba {
                    w_in: mat(&b.w_in),
                    w_out: mat(&b.w_out),
                    consts,
                    conv_off: ssm.conv_off(li),
                    state_off: ssm.state_off(li),
                },
                (Mixer::Attention(aw), _, _) => {
                    let (k_off, v_off) = s.kv.layer_offsets(li);
                    gpu::HybridOp::Attention {
                        wq: mat(&aw.wq),
                        wk: mat(&aw.wk),
                        wv: mat(&aw.wv),
                        wo: mat(&aw.wo),
                        k_off,
                        v_off,
                    }
                }
                (Mixer::None, Ffn::Relu2(mlp), _) => gpu::HybridOp::Relu2 {
                    up: mat(&mlp.up),
                    down: mat(&mlp.down),
                },
                // The routed block runs one row at a time on the pass; a
                // prompt chunk takes the per-layer path.
                (Mixer::None, Ffn::Relu2Moe(_), _) if m != 1 => return Ok(None),
                (Mixer::None, Ffn::Relu2Moe(moe), _) => gpu::HybridOp::Relu2Moe {
                    router: mat(&moe.router),
                    bias,
                    up_exps: mat(&moe.up_exps),
                    down_exps: mat(&moe.down_exps),
                    shared: moe.shared.as_ref().map(|sh| (mat(&sh.up), mat(&sh.down))),
                    n_expert: moe.router.n_out,
                    n_used: moe.routing.n_used,
                    expert_ffn: moe.expert_ffn,
                    norm: moe.routing.weights_norm,
                    scale: moe.routing.weights_scale,
                },
                _ => return Ok(None),
            };
            layers.push(gpu::HybridLayer { norm, op });
        }
        let (cache, _, _) = s.kv.gpu_view_ref(0).context("unwrapped KV cache")?;
        let req = gpu::HybridReq {
            xs,
            m,
            hidden: c.hidden as usize,
            pos,
            eps: c.rms_eps,
            consts: &weights.region,
            ssm: ssm.gpu_view_ref().context("unwrapped SSM cache")?,
            cache,
            mamba: gpu::MambaShape {
                d_inner: shape.d_inner as usize,
                d_state: shape.d_state as usize,
                n_head: shape.dt_rank as usize,
                n_group: shape.n_group as usize,
                d_conv: shape.d_conv as usize,
            },
            kv_dim: c.kv_dim(),
            head_dim: c.head_dim as usize,
            n_heads: c.n_heads as usize,
            n_kv_heads: c.n_kv_heads as usize,
            layers: &layers,
            output_norm: weights.output_norm,
            head: match &self.output {
                Some(w) if logits => Some(mat(w)),
                None if logits => return Ok(None),
                _ => None,
            },
        };
        match gpu::hybrid_forward(&req) {
            Ok(Some(out)) => {
                s.kv.commit(pos + m);
                Ok(Some(out))
            }
            Ok(None) => Ok(None),
            // The scan states advance in place, so a failed pass cannot be
            // replayed on the host from this session.
            Err(reason) => bail!("{reason}; the session state is no longer valid"),
        }
    }
}
