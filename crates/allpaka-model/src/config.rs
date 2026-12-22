//! The Llama-family hyperparameters, read from GGUF metadata.
//!
//! One config type covers Qwen3, Llama 3.x and Mistral because they are the
//! same transformer with different numbers; what genuinely differs between
//! them is captured in two switches (RoPE pairing style, presence of QK
//! norms), and both are decided here, once, from the file - not scattered
//! through the forward pass as architecture ifs.

use crate::arch::Architecture;
use crate::error::{bail, Context, Result};
use allpaka_gguf::GgufFile;

/// Which channels rotate together in RoPE. Getting this wrong produces
/// grammatical nonsense rather than an error, which is why it is decided from
/// the architecture string in exactly one place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeStyle {
    /// Adjacent pairs `(2i, 2i+1)`: Llama and Mistral.
    Norm,
    /// Split halves `(i, i+d/2)`: Qwen and most newer families.
    Neox,
}

/// How the MoE router turns logits into expert weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gating {
    /// Softmax over all experts, then top-k (Qwen3-MoE).
    Softmax,
    /// Sigmoid per expert, top-k by score, weights renormalised over the
    /// winners (GLM-4.5, `expert_gating_func = 2`).
    Sigmoid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSupport {
    Supported,
    Experimental,
    Unsupported,
}

#[derive(Debug, Clone, Copy)]
pub struct ModelCapability {
    pub support: ModelSupport,
    pub reason: &'static str,
}

/// Mixture-of-experts hyperparameters, present when the file declares experts.
#[derive(Debug, Clone)]
pub struct MoeConfig {
    pub n_expert: u32,
    pub n_used: u32,
    /// Hidden width of one expert's FFN (usually much narrower than a dense
    /// model's `ffn_hidden`).
    pub expert_ffn: u32,
    /// How many leading blocks are dense before routing starts (GLM: 1).
    pub leading_dense: u32,
    /// Always-on shared experts (GLM: 1); their FFN is `expert_ffn * shared`
    /// wide and its output is added unweighted.
    pub n_shared: u32,
    pub gating: Gating,
    /// Renormalise the winners' weights to sum to 1 (`expert_weights_norm`).
    pub weights_norm: bool,
    /// Multiplier on the final weights (`expert_weights_scale`).
    pub weights_scale: f32,
}

/// Gemma 3's departures from the Llama graph, all read from the file:
/// embeddings scaled by sqrt(hidden), sandwich norms around attention and
/// the FFN, GeGLU (tanh GELU) instead of SwiGLU, and sliding-window local
/// layers with their own RoPE base.
#[derive(Debug, Clone)]
pub struct GemmaConfig {
    /// Local layers attend over this many positions (`attention.sliding_window`).
    pub swa_window: u32,
    /// Every `swa_pattern`-th layer (index % pattern == pattern - 1) is
    /// global; the rest are local. llama.cpp's default is 6.
    pub swa_pattern: u32,
    /// RoPE base of the local layers (`rope.freq_base_swa`, default 10000,
    /// no scaling).
    pub swa_rope_base: f32,
    /// Linear RoPE scaling of the global layers (`rope.scaling.factor`):
    /// their frequencies are divided by it.
    pub rope_scale: f32,
}

impl GemmaConfig {
    pub fn is_local(&self, layer: usize) -> bool {
        self.swa_window > 0 && (layer as u32) % self.swa_pattern < self.swa_pattern - 1
    }
}

/// Recurrent (state space) layer parameters, shared by two layer kinds.
///
/// qwen35moe's gated delta net (linear attention): layers with
/// `(index + 1) % full_attention_interval != 0` are GDN; the rest are full
/// attention. `dt_rank` counts value heads and `n_group` key heads.
///
/// Nemotron-H's Mamba2 mixer: `dt_rank` counts the SSM heads of
/// `d_inner / dt_rank` channels each, and `n_group` the B/C groups they share.
#[derive(Debug, Clone)]
pub struct SsmConfig {
    pub d_inner: u32,
    pub d_state: u32,
    pub dt_rank: u32,
    pub n_group: u32,
    pub d_conv: u32,
}

impl SsmConfig {
    /// Channels of the depthwise conv, whose `d_conv - 1` previous input rows
    /// a session keeps per recurrent layer.
    pub fn conv_channels(&self) -> usize {
        (self.d_inner + 2 * self.n_group * self.d_state) as usize
    }
}

/// A per-block hyperparameter that converters write either once or as one
/// value per block. Nemotron-H writes head counts and FFN widths per block,
/// with zeros on the blocks that lack the operator.
pub(crate) fn meta_u32_at(f: &GgufFile, key: &str, block: usize) -> Option<u32> {
    match f.meta_u32_arr(key) {
        Some(values) => values.get(block).copied(),
        None => f.meta_u32(key),
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub architecture: Architecture,
    pub n_layers: u32,
    /// An MTP (nextn) speculative block sits past the trunk layers
    /// (qwen35moe: blk.n_layers); the trunk is `n_layers` deep.
    pub nextn: bool,
    pub hidden: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    /// Per-head dimension. Read from `attention.key_length` when present:
    /// Qwen3 uses 128 even where `hidden / n_heads` says otherwise.
    pub head_dim: u32,
    pub ffn_hidden: u32,
    pub vocab: u32,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub rope_style: RopeStyle,
    /// IMROPE frequency-band sizes (t,h,w,e) of qwen35 models; for text the
    /// per-band positions coincide, which collapses the bands to the plain
    /// partial-NEOX table - kept for documentation/verification.
    pub rope_sections: [u32; 4],
    /// Every Nth layer is full attention (qwen35moe: 4); 0 = every layer.
    pub full_attention_interval: u32,
    /// Gated delta net parameters when the model has linear-attention layers.
    pub ssm: Option<SsmConfig>,
    /// Qwen3 normalises each attention head's q and k before RoPE; Llama and
    /// Mistral do not. Decided by whether the tensors exist, not by name
    /// matching on the architecture.
    pub has_qk_norm: bool,
    /// q/k/v projection biases (GLM: attention_bias). Detected by tensor
    /// presence, like the QK norms.
    pub has_attn_bias: bool,
    /// Rotary width: GLM rotates only the first 64 of 128 head dims
    /// (`rope.dimension_count`); the rest pass through unchanged.
    pub rope_dim: u32,
    /// Present for a mixture of experts; the FFN then routes instead of being
    /// one dense block.
    pub moe: Option<MoeConfig>,
    /// Present for Gemma 3.
    pub gemma: Option<GemmaConfig>,
}

impl Config {
    pub fn capability(&self) -> ModelCapability {
        use Architecture as A;
        match self.architecture {
            // qwen2 (Qwen2.5 GGUF arch tag) shares the dense Neox+GQA graph with qwen3;
            // QK norms are detected from tensors, so absence on qwen2 is fine.
            A::Qwen2 | A::Qwen3 | A::Qwen3Moe | A::Qwen35Moe => ModelCapability {
                support: ModelSupport::Supported,
                reason: "Qwen dense, MoE, and hybrid GDN kernels are implemented",
            },
            A::Llama | A::Mistral => ModelCapability {
                support: ModelSupport::Supported,
                reason: "Llama-like dense graph with adjacent-pair RoPE is implemented",
            },
            A::Glm4Moe => ModelCapability {
                support: ModelSupport::Experimental,
                reason: "sigmoid MoE, shared experts, bias, and partial RoPE are implemented",
            },
            A::DeepSeek2 | A::DeepSeek3 => ModelCapability {
                support: ModelSupport::Unsupported,
                reason: "MLA KV cache and attention kernels are not implemented",
            },
            A::Gemma3 => ModelCapability {
                support: ModelSupport::Experimental,
                reason: "GeGLU, sandwich norms, sliding-window attention on the per-layer path",
            },
            A::Gemma4 => ModelCapability {
                support: ModelSupport::Unsupported,
                reason: "head_dim=512 attention kernels are not implemented",
            },
            A::NemotronH => ModelCapability {
                support: ModelSupport::Experimental,
                reason: "Mamba2, attention and ReLU^2 MLP blocks, fused into one pass on Metal",
            },
            A::NemotronHMoe => ModelCapability {
                support: ModelSupport::Experimental,
                reason: "Mamba2, attention and ReLU^2 MLP/MoE blocks, fused into one pass on Metal",
            },
            A::Nemotron => ModelCapability {
                support: ModelSupport::Unsupported,
                reason: "LayerNorm with bias (the dense Minitron graph) is not implemented",
            },
            A::Other(_) => ModelCapability {
                support: ModelSupport::Unsupported,
                reason: "architecture has no registered execution capability",
            },
        }
    }

    /// Recurrent state floats one SSM layer keeps across tokens: `dt_rank`
    /// square `d_state` matrices for a gated delta net, one `d_state` vector
    /// per inner channel for Mamba2.
    pub fn ssm_state_elems(&self) -> usize {
        let Some(s) = &self.ssm else { return 0 };
        if self.architecture.single_op_blocks() {
            (s.d_inner * s.d_state) as usize
        } else {
            (s.dt_rank * s.d_state * s.d_state) as usize
        }
    }

    pub fn from_gguf(f: &GgufFile) -> Result<Self> {
        let arch = f.architecture().to_string();
        if Architecture::parse(&arch).single_op_blocks() {
            return Self::nemotron_h_from_gguf(f);
        }
        let key = |suffix: &str| format!("{arch}.{suffix}");
        let need = |suffix: &str| -> Result<u32> {
            f.meta_u32(&key(suffix))
                .with_context(|| format!("GGUF has no {}", key(suffix)))
        };

        let n_expert = f.meta_u32(&key("expert_count")).unwrap_or(0);
        let moe = if n_expert > 0 {
            let n_used = f
                .meta_u32(&key("expert_used_count"))
                .with_context(|| format!("{arch} declares experts but no expert_used_count"))?;
            if n_used == 0 || n_used > n_expert {
                bail!("{arch} uses {n_used} of {n_expert} experts, which makes no sense");
            }
            // expert_gating_func: 0/absent = softmax, 2 = sigmoid (llama.cpp's
            // enum; 1 is softmax-with-groups, treated as softmax here).
            let gating = match f.meta_u32(&key("expert_gating_func")).unwrap_or(0) {
                2 => Gating::Sigmoid,
                _ => Gating::Softmax,
            };
            Some(MoeConfig {
                n_expert,
                n_used,
                expert_ffn: need("expert_feed_forward_length")?,
                leading_dense: f.meta_u32(&key("leading_dense_block_count")).unwrap_or(0),
                // qwen35moe omits expert_shared_count but ships the tensors.
                n_shared: f
                    .meta_u32(&key("expert_shared_count"))
                    .unwrap_or_else(|| u32::from(f.tensor("blk.0.ffn_up_shexp.weight").is_some())),
                gating,
                weights_norm: f.meta_bool(&key("expert_weights_norm")).unwrap_or(true),
                weights_scale: f.meta_f32(&key("expert_weights_scale")).unwrap_or(1.0),
            })
        } else {
            None
        };

        let n_heads = need("attention.head_count")?;
        let hidden = need("embedding_length")?;
        let head_dim = f
            .meta_u32(&key("attention.key_length"))
            .unwrap_or_else(|| hidden / n_heads.max(1));

        // Vocabulary size comes from the embedding tensor's shape, so no
        // tokenizer metadata is needed to produce logits.
        let embd = f
            .tensor("token_embd.weight")
            .context("GGUF has no token_embd.weight tensor")?;
        if embd.dims.len() != 2 || embd.dims[0] != hidden as u64 {
            bail!(
                "token_embd.weight has shape {:?}, expected [{hidden}, vocab]",
                embd.dims
            );
        }

        let rope_style = Architecture::parse(&arch).rope_style();

        // GLM rotates only `rope.dimension_count` of the head_dim channels.
        let rope_dim = f
            .meta_u32(&key("rope.dimension_count"))
            .unwrap_or(head_dim)
            .min(head_dim);
        if rope_dim == 0 || rope_dim % 2 != 0 {
            bail!("{arch}: rope.dimension_count {rope_dim} must be a positive even number");
        }

        // Some converters count speculative (MTP) blocks in block_count but do
        // not write their tensors (GLM-4.5's nextn layer); trim blocks whose
        // attention weights are absent rather than failing the load. When the
        // MTP block IS present (qwen35moe nextn), it is not a trunk layer:
        // subtract it - the trunk is layers 0..n_layers-nextn.
        let nextn = f.meta_u32(&key("nextn_predict_layers")).unwrap_or(0);
        let mut n_layers = need("block_count")?;
        while n_layers > 0
            && f.tensor(&format!("blk.{}.attn_q.weight", n_layers - 1))
                .is_none()
            && f.tensor(&format!("blk.{}.attn_qkv.weight", n_layers - 1))
                .is_none()
        {
            n_layers -= 1;
        }
        let nextn = nextn.min(n_layers);
        n_layers -= nextn;

        Ok(Config {
            n_layers,
            nextn: nextn > 0,
            n_kv_heads: f
                .meta_u32(&key("attention.head_count_kv"))
                .unwrap_or(n_heads),
            // Absent on linear-attention hybrids (qwen35moe has no dense FFN).
            ffn_hidden: f.meta_u32(&key("feed_forward_length")).unwrap_or(0),
            moe,
            vocab: embd.dims[1] as u32,
            rms_eps: f
                .meta_f32(&key("attention.layer_norm_rms_epsilon"))
                .unwrap_or(1e-5),
            rope_freq_base: f.meta_f32(&key("rope.freq_base")).unwrap_or(10000.0),
            rope_style,
            rope_sections: f
                .meta_u32_arr(&key("rope.dimension_sections"))
                .map(|s| {
                    [
                        s.first().copied().unwrap_or(0),
                        s.get(1).copied().unwrap_or(0),
                        s.get(2).copied().unwrap_or(0),
                        s.get(3).copied().unwrap_or(0),
                    ]
                })
                .unwrap_or([0, 0, 0, 0]),
            full_attention_interval: f.meta_u32(&key("full_attention_interval")).unwrap_or(0),
            ssm: match f.meta_u32(&key("ssm.inner_size")) {
                Some(d_inner) => Some(SsmConfig {
                    d_inner,
                    d_state: need("ssm.state_size")?,
                    dt_rank: need("ssm.time_step_rank")?,
                    n_group: need("ssm.group_count")?,
                    d_conv: need("ssm.conv_kernel")?,
                }),
                None => None,
            },
            // Probe beyond layer 0: qwen35moe's layer 0 is a gated-delta-net
            // layer, and only its full-attention layers carry q/k norms or biases.
            has_qk_norm: (0..n_layers as usize)
                .any(|i| f.tensor(&format!("blk.{i}.attn_q_norm.weight")).is_some()),
            has_attn_bias: (0..n_layers as usize)
                .any(|i| f.tensor(&format!("blk.{i}.attn_q.bias")).is_some()),
            rope_dim,
            gemma: (Architecture::parse(&arch) == Architecture::Gemma3).then(|| GemmaConfig {
                swa_window: f.meta_u32(&key("attention.sliding_window")).unwrap_or(0),
                swa_pattern: f
                    .meta_u32(&key("attention.sliding_window_pattern"))
                    .unwrap_or(6)
                    .max(1),
                swa_rope_base: f.meta_f32(&key("rope.freq_base_swa")).unwrap_or(10000.0),
                rope_scale: match f.meta_str(&key("rope.scaling.type")) {
                    Some("linear") => f.meta_f32(&key("rope.scaling.factor")).unwrap_or(1.0),
                    _ => 1.0,
                },
            }),
            architecture: Architecture::parse(&arch),
            n_heads,
            hidden,
            head_dim,
        })
    }

    /// Nemotron-H: every block is one operator (a Mamba2 mixer, attention
    /// or an FFN) behind one norm, so what a transformer states once arrives
    /// per block, with zeros on the blocks that lack the operator. There is
    /// no positional encoding at all: the recurrent blocks carry the order.
    fn nemotron_h_from_gguf(f: &GgufFile) -> Result<Self> {
        let arch = f.architecture().to_string();
        let key = |suffix: &str| format!("{arch}.{suffix}");
        let need = |suffix: &str| -> Result<u32> {
            f.meta_u32(&key(suffix))
                .with_context(|| format!("GGUF has no {}", key(suffix)))
        };

        let hidden = need("embedding_length")?;
        let embd = f
            .tensor("token_embd.weight")
            .context("GGUF has no token_embd.weight tensor")?;
        if embd.dims.len() != 2 || embd.dims[0] != hidden as u64 {
            bail!(
                "token_embd.weight has shape {:?}, expected [{hidden}, vocab]",
                embd.dims
            );
        }

        // An MTP draft block, when the file carries one, is appended and
        // counted in block_count; the trunk stops before it.
        let blocks = need("block_count")?;
        let nextn = f
            .meta_u32(&key("nextn_predict_layers"))
            .unwrap_or(0)
            .min(blocks);
        let n_layers = blocks - nextn;
        if n_layers == 0 {
            bail!("{arch}: no trunk blocks");
        }
        // The widest value of a per-block hyperparameter over the trunk.
        let widest = |suffix: &str| -> u32 {
            (0..n_layers as usize)
                .filter_map(|i| meta_u32_at(f, &key(suffix), i))
                .max()
                .unwrap_or(0)
        };

        let n_heads = widest("attention.head_count");
        let n_kv_heads = widest("attention.head_count_kv");
        let head_dim = need("attention.key_length")?;
        if n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || n_heads % n_kv_heads != 0 {
            bail!(
                "{arch}: attention geometry {n_heads} heads / {n_kv_heads} kv heads \
                 of {head_dim} makes no sense"
            );
        }
        if f.meta_u32(&key("attention.value_length"))
            .is_some_and(|v| v != head_dim)
        {
            bail!("{arch}: key and value head widths differ");
        }

        let ssm = SsmConfig {
            d_inner: need("ssm.inner_size")?,
            d_state: need("ssm.state_size")?,
            dt_rank: need("ssm.time_step_rank")?,
            n_group: need("ssm.group_count")?,
            d_conv: need("ssm.conv_kernel")?,
        };
        if ssm.dt_rank == 0
            || ssm.n_group == 0
            || ssm.d_state == 0
            || ssm.d_conv < 2
            || ssm.d_inner % ssm.dt_rank != 0
            || ssm.d_inner % ssm.n_group != 0
            || ssm.dt_rank % ssm.n_group != 0
        {
            bail!("{arch}: Mamba2 geometry {ssm:?} makes no sense");
        }

        let n_expert = f.meta_u32(&key("expert_count")).unwrap_or(0);
        let moe = if n_expert > 0 {
            if f.meta_u32(&key("expert_group_count")).unwrap_or(1) > 1 {
                bail!("{arch}: grouped expert selection is not implemented");
            }
            // Per block on Puzzle models; the widest block stands for the
            // model here and the loader reads each block's own values.
            let n_used = widest("expert_used_count");
            if n_used == 0 || n_used > n_expert {
                bail!("{arch} uses {n_used} of {n_expert} experts, which makes no sense");
            }
            let expert_ffn = match widest("expert_feed_forward_length") {
                0 => widest("feed_forward_length") / n_used,
                n => n,
            };
            Some(MoeConfig {
                n_expert,
                n_used,
                expert_ffn,
                leading_dense: 0,
                n_shared: f.meta_u32(&key("expert_shared_count")).unwrap_or(1),
                // Fixed by the graph, not read from the file.
                gating: Gating::Sigmoid,
                // llama.cpp's defaults for this family: the winners' weights
                // are used as they are, and a scale of 0 means "no scale".
                weights_norm: f.meta_bool(&key("expert_weights_norm")).unwrap_or(false),
                weights_scale: match f.meta_f32(&key("expert_weights_scale")) {
                    Some(scale) if scale != 0.0 => scale,
                    _ => 1.0,
                },
            })
        } else {
            None
        };

        let any_tensor = |part: &str| {
            (0..n_layers as usize).any(|i| f.tensor(&format!("blk.{i}.{part}")).is_some())
        };
        Ok(Config {
            n_layers,
            // The draft head is not run; a file that has one decodes without.
            nextn: false,
            hidden,
            n_heads,
            n_kv_heads,
            head_dim,
            ffn_hidden: widest("feed_forward_length"),
            vocab: embd.dims[1] as u32,
            rms_eps: f
                .meta_f32(&key("attention.layer_norm_rms_epsilon"))
                .unwrap_or(1e-5),
            rope_freq_base: 10000.0,
            rope_style: RopeStyle::Neox,
            rope_sections: [0; 4],
            full_attention_interval: 0,
            ssm: Some(ssm),
            has_qk_norm: false,
            has_attn_bias: any_tensor("attn_q.bias")
                || any_tensor("attn_k.bias")
                || any_tensor("attn_v.bias"),
            // No rotary embedding: nothing rotates, and no table is kept.
            rope_dim: 0,
            moe,
            gemma: None,
            architecture: Architecture::parse(&arch),
        })
    }

    pub fn q_dim(&self) -> usize {
        (self.n_heads * self.head_dim) as usize
    }

    pub fn kv_dim(&self) -> usize {
        (self.n_kv_heads * self.head_dim) as usize
    }

    /// How many query heads share one kv head under grouped-query attention.
    pub fn group_size(&self) -> usize {
        (self.n_heads / self.n_kv_heads.max(1)) as usize
    }
}

#[cfg(test)]
mod capability_tests {
    use super::*;

    fn config(arch: &str) -> Config {
        Config {
            architecture: arch.into(),
            n_layers: 1,
            nextn: false,
            hidden: 8,
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 8,
            ffn_hidden: 8,
            vocab: 8,
            rms_eps: 1e-5,
            rope_freq_base: 10000.0,
            rope_style: RopeStyle::Neox,
            rope_sections: [0; 4],
            full_attention_interval: 0,
            ssm: None,
            has_qk_norm: false,
            has_attn_bias: false,
            rope_dim: 8,
            moe: None,
            gemma: None,
        }
    }

    #[test]
    fn capability_follows_the_architecture() {
        for arch in [
            "qwen2",
            "qwen3",
            "qwen3moe",
            "qwen35moe",
            "llama",
            "mistral",
        ] {
            assert_eq!(
                config(arch).capability().support,
                ModelSupport::Supported,
                "{arch}"
            );
        }
        assert_eq!(
            config("glm4moe").capability().support,
            ModelSupport::Experimental
        );
        for arch in ["nemotron_h", "nemotron_h_moe"] {
            assert_eq!(
                config(arch).capability().support,
                ModelSupport::Experimental,
                "{arch}"
            );
        }
        for arch in ["deepseek2", "deepseek3", "gemma4", "nemotron", "phi3"] {
            assert_eq!(
                config(arch).capability().support,
                ModelSupport::Unsupported,
                "{arch}"
            );
        }
        // Families the engine runs are exactly the ones with requirements.
        for arch in [
            "qwen3",
            "qwen35moe",
            "llama",
            "glm4moe",
            "deepseek3",
            "nemotron_h",
            "nemotron_h_moe",
        ] {
            assert!(crate::requirements::ModelRequirements::for_architecture(arch).is_some());
        }
        assert!(crate::requirements::ModelRequirements::for_architecture("nemotron").is_none());
        assert!(crate::requirements::ModelRequirements::for_architecture("phi3").is_none());
    }

    #[test]
    fn hybrid_trailing_qkv_layer_short_rope_sections_and_nonzero_bias_are_detected() {
        fn w_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        fn kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
            w_str(buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes());
            w_str(buf, v);
        }
        fn kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
            w_str(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let mut raw = Vec::new();
        raw.extend_from_slice(b"GGUF");
        raw.extend_from_slice(&3u32.to_le_bytes());
        let tensor_names = [
            "token_embd.weight",
            "blk.0.attn_qkv.weight",
            "blk.1.attn_q.weight",
            "blk.1.attn_q.bias",
        ];
        raw.extend_from_slice(&(tensor_names.len() as u64).to_le_bytes());
        raw.extend_from_slice(&7u64.to_le_bytes());
        kv_str(&mut raw, "general.architecture", "qwen35moe");
        kv_u32(&mut raw, "qwen35moe.block_count", 2);
        kv_u32(&mut raw, "qwen35moe.embedding_length", 8);
        kv_u32(&mut raw, "qwen35moe.attention.head_count", 2);
        kv_u32(&mut raw, "qwen35moe.attention.key_length", 4);
        kv_u32(&mut raw, "qwen35moe.rope.dimension_count", 4);
        w_str(&mut raw, "qwen35moe.rope.dimension_sections");
        raw.extend_from_slice(&9u32.to_le_bytes());
        raw.extend_from_slice(&4u32.to_le_bytes());
        raw.extend_from_slice(&2u64.to_le_bytes()); // < 4 elements
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&3u32.to_le_bytes());

        let mut data_off = 0u64;
        for (i, name) in tensor_names.iter().enumerate() {
            w_str(&mut raw, name);
            if *name == "blk.1.attn_q.bias" {
                raw.extend_from_slice(&1u32.to_le_bytes());
                raw.extend_from_slice(&8u64.to_le_bytes());
            } else {
                raw.extend_from_slice(&2u32.to_le_bytes());
                raw.extend_from_slice(&8u64.to_le_bytes());
                raw.extend_from_slice(&8u64.to_le_bytes());
            }
            raw.extend_from_slice(&0u32.to_le_bytes()); // F32
            raw.extend_from_slice(&data_off.to_le_bytes());
            data_off += if i == 3 { 32 } else { 256 };
        }
        let aligned = raw.len().div_ceil(32) * 32;
        raw.resize(aligned + data_off as usize, 0);

        let path =
            std::env::temp_dir().join(format!("allpaka-config-d46-{}.gguf", std::process::id()));
        std::fs::write(&path, &raw).unwrap();
        let f = GgufFile::open(&path).unwrap();
        let cfg = Config::from_gguf(&f).unwrap();
        std::fs::remove_file(path).ok();

        assert_eq!(cfg.n_layers, 2);
        assert_eq!(cfg.rope_sections, [1, 3, 0, 0]);
        assert!(cfg.has_attn_bias);
    }
}
