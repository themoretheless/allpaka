//! What a single-token pass needs before it encodes anything: the checked
//! request shape, the pipelines and the arena layout. Nothing here submits
//! work, so every `None` is a safe decline.

use super::*;
use std::borrow::Cow;

/// Report why a request stays off this path (`ALLPAKA_TOKENBUF_DEBUG`).
pub(super) fn declined<T>(why: &str) -> Option<T> {
    if crate::runtime::get().tokenbuf_debug {
        eprintln!("tokenbuf declined: {why}");
    }
    None
}

fn decline_if(cond: bool, why: &str) -> Option<()> {
    if cond {
        declined(why)
    } else {
        Some(())
    }
}

/// The checked dimensions of a request.
pub(super) struct TokenShape<'a> {
    pub(super) hidden: usize,
    pub(super) q_dim: usize,
    /// Width of the key and value projections.
    pub(super) kv: usize,
    /// Cache elements per tensor once every step is written.
    pub(super) span: usize,
    /// Cache positions once every step is written.
    pub(super) end: usize,
    /// Gemma's post-norms close both halves of a layer.
    pub(super) sandwich: bool,
    /// Rotary rows, one per position.
    pub(super) rope: Cow<'a, [[f32; 2]]>,
}

impl<'a> TokenShape<'a> {
    /// `None` declines the request before anything is submitted.
    pub(super) fn check(
        req: &'a TokenReq<'a>,
        steps: Option<usize>,
        head: BatchHead,
        local: Option<LocalAttention>,
    ) -> Option<Self> {
        let chain = steps.is_some();
        let steps = steps.unwrap_or(1);
        macro_rules! why {
            ($cond:expr, $msg:expr) => {
                decline_if($cond, $msg)?
            };
        }
        let m = req.m;
        why!(
            chain && (!req.argmax || m != 1 || !req.x.is_empty()),
            "greedy inputs"
        );
        let end = req.pos.checked_add(m.max(steps))?;
        why!(end > req.cache_capacity, "capacity");
        why!(m == 0 || m > head.max_rows(), "m");
        let hidden = if req.x.is_empty() {
            why!(m != 1, "gpu embed m");
            let Some((_, _, h)) = req.embd else {
                why!(true, "gpu embed missing embd");
                return None;
            };
            why!(req.token_id.is_none(), "gpu embed missing token_id");
            h
        } else {
            why!(req.x.len() % m != 0, "m");
            req.x.len() / m
        };
        let hd = req.head_dim;
        why!(
            !matches!(hd, 64 | 128 | 256) || hidden == 0 || hidden % 4 != 0,
            "shape"
        );
        // Gemma uses full NeoX rotation on 256-wide heads. The hybrid GDN
        // path rotates just 64 dimensions. Never cross a head boundary.
        why!(
            !matches!(
                (hd, req.rot_dim),
                (64, 64) | (128, 64 | 128) | (256, 64 | 256)
            ) || (hd == 256 && req.rot_dim == 256 && req.rope_norm),
            "rot dim"
        );
        let rp = req.rot_dim / 2;
        let rope_len = m.max(steps).checked_mul(rp)?;
        let sandwich = req.layers.iter().any(|l| l.gemma_extras());
        if sandwich {
            why!(
                hd != 256
                    || req.rot_dim != 256
                    || req.x.is_empty() != chain
                    || ((chain || m > 1) && local.is_none()),
                "Gemma token shape"
            );
            if let Some(p) = local {
                why!(
                    p.rope.len() != rope_len || !(1..=u32::MAX as usize).contains(&p.window),
                    "local position table"
                );
            }
            for l in req.layers {
                why!(
                    l.gdn.is_some()
                        || l.gate_in_q
                        || !matches!(l.ffn, TokenFfn::Dense { .. })
                        || l.post_attn_norm.is_none_or(|w| w.len() != hidden)
                        || l.post_ffn_norm.is_none_or(|w| w.len() != hidden)
                        || !l.gelu
                        || (l.swa_rope && local.is_none()),
                    "Gemma layer layout"
                );
            }
        }
        // Low-level callers may supply only the seed and device frequencies.
        let rope = if chain && req.rope.len() < rope_len {
            let frequencies = ROPE_INV_FREQ.lock().ok()?;
            let inv = frequencies.get(..rp)?;
            let rows = (req.pos..end).flat_map(|p| {
                inv.iter().map(move |&f| {
                    let (s, c) = (p as f32 * f).sin_cos();
                    [s, c]
                })
            });
            Cow::Owned(rows.collect())
        } else {
            why!(!chain && req.rope.len() != rope_len, "rope table");
            Cow::Borrowed(req.rope.get(..rope_len)?)
        };
        let q_dim = req.n_heads.checked_mul(hd)?;
        let kv = req.n_kv_heads.checked_mul(hd)?;
        why!(
            req.n_heads == 0
                || req.n_kv_heads == 0
                || req.n_heads % req.n_kv_heads != 0
                || kv != req.kv_dim,
            "KV layout"
        );
        for layer in req.layers.iter().filter(|layer| layer.gdn.is_none()) {
            why!(
                (hd != 256 && layer.gate_in_q)
                    || (hd == 256
                        && (layer.q_bias.is_some()
                            || layer.k_bias.is_some()
                            || layer.v_bias.is_some()))
                    || layer.q_norm.is_some_and(|w| w.len() < hd)
                    || layer.k_norm.is_some_and(|w| w.len() < hd),
                "attention head layout"
            );
        }
        let span = end.checked_mul(req.kv_dim)?;
        // GDN layers need the shared SSM region; attention layers the KV cache.
        for g in req.layers.iter().filter_map(|l| l.gdn.as_ref()) {
            why!(g.d != 128 || g.heads_k == 0 || g.heads_v == 0, "gdn heads");
            let channels = g
                .heads_k
                .checked_mul(2)?
                .checked_add(g.heads_v)?
                .checked_mul(g.d)?;
            let conv = g.d_conv.checked_sub(1)?.checked_mul(channels)?;
            let state = g.heads_v.checked_mul(g.d)?.checked_mul(g.d)?;
            let end = g
                .conv_off
                .checked_add(conv)?
                .max(g.state_off.checked_add(state)?);
            why!(!req.ssm?.fits_gdn_rows(end, m, req.ssm_slots), "ssm span");
        }
        Some(Self {
            hidden,
            q_dim,
            kv,
            span,
            end,
            sandwich,
            rope,
        })
    }
}

/// Slices of one attention head's cached positions. Past a few hundred
/// positions one threadgroup per query head walks the KV cache too serially
/// (measured 86 us per layer at 544 tokens against ~2 us of cache bytes), so
/// they are split across threadgroups and the partials merged.
/// ALLPAKA_ATTN_SPLIT forces the fan-out, 1 disables the split path.
///
/// On M4 Max, twelve slices are consistently faster than sixteen once the
/// cache is long enough to saturate memory-level parallelism. Keep the
/// larger range available to explicit overrides for other GPUs.
pub(super) fn split_count(n_pos: usize) -> usize {
    crate::runtime::get()
        .attention_split
        .unwrap_or_else(|| if n_pos < 256 { 1 } else { (n_pos / 64).min(12) })
        .clamp(1, 16)
        .min(n_pos)
}

/// Pipelines of the single-token pass that do not depend on a layer.
pub(super) struct TokenStates {
    pub(super) embed: ComputePipelineState,
    pub(super) zero: ComputePipelineState,
    /// Gemma scales the embedding row by the square root of its width.
    pub(super) embedding_norm: Option<(ComputePipelineState, f32)>,
    pub(super) sandwich: Option<ComputePipelineState>,
    pub(super) resnorm: ComputePipelineState,
    pub(super) resnorm_sig: ComputePipelineState,
    pub(super) resnorm_router: ComputePipelineState,
    pub(super) qkv_mv: ComputePipelineState,
    pub(super) qk_prep: ComputePipelineState,
    pub(super) qk_prep256: ComputePipelineState,
    pub(super) attend: ComputePipelineState,
    pub(super) attend256: ComputePipelineState,
    pub(super) attend_split: ComputePipelineState,
    pub(super) attend_merge: ComputePipelineState,
    /// Query heads per threadgroup of `attend_split`.
    pub(super) split_heads: usize,
    /// Gemma's 32-key tiles and their merge.
    pub(super) tiled: Option<(ComputePipelineState, ComputePipelineState)>,
    pub(super) gate_mul: ComputePipelineState,
    pub(super) gdn_conv: ComputePipelineState,
    pub(super) gdn_step: ComputePipelineState,
    pub(super) gdn_norm: ComputePipelineState,
    pub(super) topk: ComputePipelineState,
    pub(super) rtopk: ComputePipelineState,
    pub(super) swiglu: ComputePipelineState,
    pub(super) geglu: ComputePipelineState,
    pub(super) combine: ComputePipelineState,
    pub(super) combine_resnorm: ComputePipelineState,
    pub(super) exclude: Option<ComputePipelineState>,
    pub(super) argmax: ComputePipelineState,
    pub(super) argmax_final: ComputePipelineState,
}

impl TokenStates {
    pub(super) fn resolve(
        gpu: &mut Gpu,
        req: &TokenReq,
        shape: &TokenShape,
        chain: bool,
        exclude: bool,
    ) -> Option<Self> {
        let hd = req.head_dim;
        let sandwich = shape.sandwich;
        let ready = |gpu: &Gpu, name| gpu.pipelines.get(&(name, 1, 1)).cloned();
        let (split_kernel, split_heads) = split_layout(hd, req.n_heads, req.n_kv_heads)?;
        let aligned =
            sandwich && hd == 256 && req.layers.iter().any(|layer| layer.wq.0 == GgmlType::Q5_0);
        // Up to 255 cached values fit comfortably in a single workgroup.
        // From 256 onward split the same 32-key tiles across workgroups.
        // A forced split still selects the generic diagnostic path.
        let forced_split = crate::runtime::get().attention_split.is_some();
        let tiled = aligned && !forced_split && shape.end >= 256;
        let sigmoid_gating = req
            .layers
            .iter()
            .any(|l| matches!(l.ffn, TokenFfn::Moe { sigmoid: true, .. }));
        Some(Self {
            embedding_norm: if sandwich && chain {
                Some((
                    gpu.pipeline("embedding_norm", 1, 1)?.to_owned(),
                    (shape.hidden as f32).sqrt(),
                ))
            } else {
                None
            },
            sandwich: if sandwich {
                Some(gpu.pipeline("sandwich_norm", 1, 1)?.to_owned())
            } else {
                None
            },
            attend256: if aligned {
                gpu.pipeline("attend_s32_256_aligned", 1, 1)?.to_owned()
            } else {
                ready(gpu, "attend_s32_256")?
            },
            tiled: if tiled {
                Some((
                    gpu.pipeline("gemma_parts", 1, 1)?.to_owned(),
                    gpu.pipeline("gemma_merge", 1, 1)?.to_owned(),
                ))
            } else {
                None
            },
            exclude: if exclude {
                Some(gpu.pipeline("exclude_logits", 1, 1)?.to_owned())
            } else {
                None
            },
            embed: ready(gpu, "embed_row_f32_dtoken")?,
            zero: ready(gpu, "zero_f32")?,
            resnorm: ready(gpu, "residual_norm")?,
            resnorm_sig: ready(gpu, "residual_norm_sig")?,
            resnorm_router: ready(gpu, "resnorm_router")?,
            qkv_mv: ready(gpu, "matvec_qkv_q4k_q6k")?,
            qk_prep: ready(gpu, "qk_prep")?,
            qk_prep256: ready(gpu, "qk_prep256")?,
            attend: ready(gpu, attend_kernel(hd))?,
            attend_split: ready(gpu, split_kernel)?,
            attend_merge: ready(gpu, "attend_merge")?,
            split_heads,
            gate_mul: ready(gpu, "attn_gate_mul")?,
            gdn_conv: ready(gpu, "gdn_conv")?,
            gdn_step: ready(gpu, "gdn_step")?,
            gdn_norm: ready(gpu, "gdn_out_norm")?,
            topk: ready(
                gpu,
                if sigmoid_gating {
                    "sigmoid_topk"
                } else {
                    "softmax_topk"
                },
            )?,
            rtopk: ready(gpu, "router_topk")?,
            swiglu: ready(gpu, "swiglu")?,
            geglu: ready(gpu, "geglu_tanh")?,
            combine: ready(gpu, "moe_combine")?,
            combine_resnorm: ready(gpu, "combine_resnorm")?,
            argmax: ready(gpu, "argmax_f32")?,
            argmax_final: ready(gpu, "argmax_final")?,
        })
    }
}

/// Element offsets in the shared f32 arena. Expert ids and tokens are u32
/// values in f32 slots.
#[derive(Clone, Copy)]
pub(super) struct TokenArena {
    pub(super) x: usize,
    pub(super) delta: usize,
    pub(super) h: usize,
    /// Raw query rows, twice as wide when the attention gate rides inside.
    pub(super) q: usize,
    /// Deinterleaved normed queries and raw gate rows (256-wide heads).
    pub(super) qn: usize,
    pub(super) qgate: usize,
    pub(super) k: usize,
    pub(super) v: usize,
    pub(super) attn: usize,
    /// GDN scratch: conv-mixed qkv row, z gate, alpha/beta, branch output.
    pub(super) gqkv: usize,
    pub(super) gz: usize,
    pub(super) gab: usize,
    pub(super) gy: usize,
    /// Router logits, then the selected experts and their weights.
    pub(super) logits: usize,
    pub(super) ids: usize,
    pub(super) wts: usize,
    pub(super) gate: usize,
    pub(super) up: usize,
    pub(super) downo: usize,
    pub(super) out_logits: usize,
    /// Epoch of the last signalling norm.
    pub(super) flag: usize,
    pub(super) ctr: usize,
    /// Partial sums and maxima of split attention.
    pub(super) sp_acc: usize,
    pub(super) sp_md: usize,
    /// Greedy reduction, `ARGMAX_SLOTS` wide.
    pub(super) amax: usize,
    /// The seed token, then every greedy result.
    pub(super) tok: usize,
    /// Gemma's post-norm weights. They can be owned f32 slices, and an
    /// inline binding is limited to 4 KiB on Metal.
    pub(super) post: usize,
    pub(super) total: usize,
}

impl TokenArena {
    pub(super) fn layout(
        req: &TokenReq,
        shape: &TokenShape,
        widths: &CachedDecodeLayers,
        max_split: usize,
        results: usize,
    ) -> Option<Self> {
        let align = |n: usize| (n + 63) & !63;
        let TokenShape {
            hidden, q_dim, kv, ..
        } = *shape;
        let CachedDecodeLayers {
            max_ffn,
            max_slots,
            max_expert,
            ..
        } = *widths;
        // Raw wq output can be 2x q_dim when the gate rides inside it; the GDN
        // scratch pads size off the largest deltanet branch.
        let wq_max = req
            .layers
            .iter()
            .filter(|l| l.gdn.is_none())
            .map(|l| l.wq.2)
            .fold(q_dim, usize::max);
        let (mut max_channels, mut max_value_dim, mut max_heads_v) = (0usize, 0usize, 1usize);
        for g in req.layers.iter().filter_map(|l| l.gdn.as_ref()) {
            max_channels = max_channels.max(g.heads_k * g.d * 2 + g.heads_v * g.d);
            max_value_dim = max_value_dim.max(g.heads_v * g.d);
            max_heads_v = max_heads_v.max(g.heads_v);
        }
        let mut next = 0usize;
        let mut take = |n: usize| {
            let start = next;
            next += align(n);
            start
        };
        let mut arena = Self {
            x: take(hidden),
            delta: take(hidden),
            h: take(hidden),
            q: take(wq_max),
            qn: take(q_dim),
            qgate: take(q_dim),
            k: take(kv),
            v: take(kv),
            attn: take(q_dim),
            gqkv: take(max_channels),
            gz: take(max_value_dim),
            gab: take(2 * max_heads_v),
            gy: take(max_value_dim),
            logits: take(max_expert.max(1)),
            ids: take(max_slots),
            wts: take(max_slots),
            gate: take(max_slots * max_ffn),
            up: take(max_slots * max_ffn),
            downo: take(max_slots * hidden),
            out_logits: take(req.output.2),
            flag: take(1),
            ctr: take(1),
            sp_acc: take(req.n_heads * max_split * req.head_dim),
            sp_md: take(req.n_heads * max_split * 2),
            amax: take(ARGMAX_SLOTS),
            tok: take(1 + results),
            post: 0,
            total: 0,
        };
        let post_stride = if shape.sandwich { 2 * hidden } else { 0 };
        arena.post = next;
        arena.total = next.checked_add(post_stride.checked_mul(req.layers.len())?)?;
        Some(arena)
    }
}

/// The embedding row the GPU dequantizes at the head of a token.
pub(super) struct GpuEmbed {
    pub(super) chunk: usize,
    pub(super) base: u64,
    pub(super) row_bytes: u32,
    pub(super) fmt: u32,
    pub(super) seed: u32,
}

impl GpuEmbed {
    pub(super) fn resolve(gpu: &Gpu, req: &TokenReq, hidden: usize) -> Option<Self> {
        let (ty, bytes, width) = req.embd?;
        decline_if(width != hidden, "gpu embed hidden")?;
        let seed = req.token_id?;
        let addr = bytes.as_ptr() as usize;
        let Some(chunk) = gpu.chunk_for(addr, bytes.len()) else {
            return declined("gpu embed chunk");
        };
        let Some(row_bytes) = row_bytes(ty, hidden) else {
            return declined("gpu embed row_bytes");
        };
        let Some(fmt) = dq_fmt(ty) else {
            return declined("gpu embed dq_fmt");
        };
        Some(Self {
            chunk,
            base: (addr - gpu.chunks[chunk].start) as u64,
            row_bytes: row_bytes as u32,
            fmt,
            seed,
        })
    }
}
