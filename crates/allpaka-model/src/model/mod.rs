//! The forward pass: tokens in, logits out.
//!
//! Decomposed into focused submodules:
//! - [`session`]: `Session` KV/SSM/RoPE cache management.
//! - [`loader`]: GGUF weight loading, stage slicing, and BF16 router weight ownership.
//! - [`moe`]: Dense & Mixture-of-Experts FFNs and top-k routing.
//! - [`gdn`]: Gated Delta Net linear-attention recurrence (`qwen35moe`).
//! - [`mamba`]: Mamba2 selective state space mixer (`nemotron_h`).
//! - [`relu2`]: Gateless ReLU^2 MLP and routed experts (`nemotron_h`).
//! - [`mtp`]: Multi-Token Prediction (`nextn`) speculative draft block.
//! - [`attention`]: Causal grouped-query attention (`GQA`), QK-norm, RoPE, and KV store.
//! - [`prefill`]: Batched prompt prefill and GPU-fused prefill passes.
//! - [`decode`]: Single-token decode, multi-token verification, and greedy chain execution.

pub(crate) mod attention;
pub(crate) mod decode;
pub(crate) mod gdn;
#[cfg(target_os = "macos")]
mod hybrid;
pub(crate) mod loader;
pub(crate) mod mamba;
pub(crate) mod moe;
pub(crate) mod mtp;
pub(crate) mod multi;
pub(crate) mod prefill;
pub(crate) mod relu2;
pub(crate) mod session;

pub use moe::route;
pub use session::Session;

use crate::config::Config;
use allpaka_backend::QuantMat;
use gdn::GdnLayer;
use mamba::MambaLayer;
use moe::Ffn;
use mtp::MtpLayer;

/// q/k/v projection biases (GLM's attention_bias): the parsed vectors for the
/// CPU path, the raw F32 mmap bytes for GPU binds.
pub(crate) struct AttnBias<'a> {
    pub(crate) q: (Vec<f32>, &'a [u8]),
    pub(crate) k: (Vec<f32>, &'a [u8]),
    pub(crate) v: (Vec<f32>, &'a [u8]),
}

pub(crate) struct Layer<'a> {
    pub(crate) attn_norm: Vec<f32>,
    /// The same weights as raw F32 mmap bytes, for GPU binds (empty when the
    /// tensor is not plain F32 and the whole-token path then declines).
    pub(crate) attn_norm_raw: &'a [u8],
    pub(crate) ffn_norm_raw: &'a [u8],
    /// The token mixer: full attention, a gated delta net (qwen35moe's
    /// linear-attention layers) or Mamba2 (Nemotron-H). A Nemotron-H block
    /// holds one operator only: either a mixer with [`Ffn::None`], or
    /// [`Mixer::None`] with an FFN. Its single norm is `attn_norm` in the
    /// first case and `ffn_norm` in the second; the other is left empty.
    pub(crate) mixer: Mixer<'a>,
    pub(crate) bias: Option<AttnBias<'a>>,
    /// Bias of the attention output projection (Nemotron-H, optional).
    pub(crate) attn_out_bias: Option<Vec<f32>>,
    /// Qwen3 per-head norms, absent on Llama/Mistral.
    pub(crate) q_norm: Option<Vec<f32>>,
    pub(crate) k_norm: Option<Vec<f32>>,
    pub(crate) ffn_norm: Vec<f32>,
    pub(crate) ffn: Ffn<'a>,
    /// Gemma 3's sandwich norms: applied to the attention output and to the
    /// FFN output before each is added to the residual stream.
    pub(crate) post_attn_norm: Option<Vec<f32>>,
    pub(crate) post_ffn_norm: Option<Vec<f32>>,
    /// The same two norms as raw F32 mmap bytes for the fused prefill
    /// (empty when absent).
    pub(crate) post_attn_norm_raw: &'a [u8],
    pub(crate) post_ffn_norm_raw: &'a [u8],
    /// Gemma 3 local layer: sliding-window attention over this many
    /// positions, rotated with `Model::rope_inv_freq_swa`.
    pub(crate) window: Option<usize>,
}

#[allow(clippy::large_enum_variant)]
pub(crate) enum Mixer<'a> {
    Attention(AttnWeights<'a>),
    Gdn(GdnLayer<'a>),
    Mamba2(MambaLayer<'a>),
    /// A Nemotron-H feed-forward block mixes no tokens.
    None,
}

impl<'a> Mixer<'a> {
    pub(crate) fn attn(&self) -> Option<&AttnWeights<'a>> {
        match self {
            Mixer::Attention(aw) => Some(aw),
            _ => None,
        }
    }
    pub(crate) fn gdn(&self) -> Option<&GdnLayer<'a>> {
        match self {
            Mixer::Gdn(g) => Some(g),
            _ => None,
        }
    }
    pub(crate) fn mamba(&self) -> Option<&MambaLayer<'a>> {
        match self {
            Mixer::Mamba2(m) => Some(m),
            _ => None,
        }
    }
    /// Whether the layer keeps a conv window and a recurrence state in the
    /// session's `SsmCache`.
    pub(crate) fn is_recurrent(&self) -> bool {
        matches!(self, Mixer::Gdn(_) | Mixer::Mamba2(_))
    }
}

pub(crate) struct AttnWeights<'a> {
    pub(crate) wq: QuantMat<'a>,
    pub(crate) wk: QuantMat<'a>,
    pub(crate) wv: QuantMat<'a>,
    pub(crate) wo: QuantMat<'a>,
    /// The q projection's second half is a per-head output gate (qwen35):
    /// head h reads q from rows `[h*2*hd, h*2*hd+hd)` and the gate from
    /// `[h*2*hd+hd, h*2*hd+2hd)`.
    pub(crate) gate_in_q: bool,
}

/// A CPU-only Apple Silicon model can use the GGUF activation layouts
/// directly. Keep the unified Q/K layout for GPU and hybrid execution.
fn arm_cpu() -> bool {
    use allpaka_backend::capability::{BackendCapabilities, Feature};
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && !BackendCapabilities::current().supports(Feature::DenseFfn)
}

pub struct Model<'a> {
    pub config: Config,
    pub(crate) embd: Option<QuantMat<'a>>,
    pub(crate) layer_start: usize,
    pub(crate) layers: Vec<Layer<'a>>,
    /// The MTP (nextn) speculative block past the trunk, when the GGUF
    /// carries one (qwen35moe with nextn_predict_layers).
    pub(crate) mtp: Option<MtpLayer<'a>>,
    pub(crate) output_norm: Vec<f32>,
    pub(crate) output_norm_raw: &'a [u8],
    pub(crate) output: Option<QuantMat<'a>>,
    /// The small per-block vectors of a Nemotron-H model in GPU memory, built
    /// on first use; `None` inside when the model cannot take the fused pass.
    #[cfg(target_os = "macos")]
    pub(crate) hybrid: std::sync::OnceLock<Option<hybrid::HybridWeights>>,
    /// `base^(-2i/d)` per rotary pair, hoisted out of the per-head loops.
    pub(crate) rope_inv_freq: Vec<f32>,
    cpu_rope: Option<session::CpuRope>,
    /// The local layers' RoPE frequencies (Gemma 3), empty otherwise.
    pub(crate) rope_inv_freq_swa: Vec<f32>,
    /// Multiplier on the token embedding (Gemma: sqrt(hidden)), else 1.
    pub(crate) embed_scale: f32,
    /// File mappings this model handed to `gpu::attach`; released on drop.
    pub(crate) attached: Vec<&'a [u8]>,
    /// Set when the weights rule out the whole-token GPU decode.
    pub(crate) token_path_decline: Option<&'static str>,
    /// Owned F32 buffers converted from BF16 router/gate tensors at load time.
    /// Placed last so it is dropped after all `QuantMat<'a>` fields borrowing from it.
    pub(crate) _owned_weights: Vec<Box<[f32]>>,
}

impl Drop for Model<'_> {
    /// Give back every `gpu::attach` this model made. A backend that copies
    /// weights (CUDA) frees them, so a later model loaded at the same host
    /// address cannot run on stale device copies.
    fn drop(&mut self) {
        for mapping in &self.attached {
            allpaka_backend::gpu::detach(mapping);
        }
        for owned in &self._owned_weights {
            // SAFETY: the box is alive until this struct's fields drop, which
            // happens after `drop` returns; f32 has no invalid byte patterns.
            let bytes =
                unsafe { std::slice::from_raw_parts(owned.as_ptr() as *const u8, owned.len() * 4) };
            allpaka_backend::gpu::detach(bytes);
        }
    }
}

static TRACE_HOOK: std::sync::OnceLock<fn(&str)> = std::sync::OnceLock::new();

pub fn set_trace_hook(hook: fn(&str)) {
    let _ = TRACE_HOOK.set(hook);
}

#[inline]
pub(crate) fn trace_enabled() -> bool {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRACE.get_or_init(|| std::env::var_os("ALLPAKA_TRACE").is_some())
}

#[inline]
pub(crate) fn gdn_zero_enabled() -> bool {
    static Z: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *Z.get_or_init(|| std::env::var_os("ALLPAKA_GDN_ZERO").is_some())
}

/// Decode path toggles captured once per [`Session`] from the environment
/// (`ALLPAKA_CPU_ATTN`, `ALLPAKA_NO_TOKENBUF`, `ALLPAKA_NO_ARGMAX`,
/// `ALLPAKA_GREEDY_CHAIN`), avoiding per-token `std::env` locks on the hot path
/// while allowing tests to switch modes between sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeOptions {
    pub cpu_attn: bool,
    pub no_tokenbuf: bool,
    pub no_argmax: bool,
    pub greedy_chain: bool,
}

impl DecodeOptions {
    pub fn from_env() -> Self {
        Self {
            cpu_attn: std::env::var_os("ALLPAKA_CPU_ATTN").is_some(),
            no_tokenbuf: std::env::var_os("ALLPAKA_NO_TOKENBUF").is_some(),
            no_argmax: std::env::var_os("ALLPAKA_NO_ARGMAX").is_some(),
            greedy_chain: std::env::var("ALLPAKA_GREEDY_CHAIN")
                .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
                .unwrap_or(true),
        }
    }
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self::from_env()
    }
}

#[inline]
pub(crate) fn prefuse_enabled() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("ALLPAKA_PREFUSE").map_or(true, |v| v != "0"))
}

#[inline]
pub(crate) fn attn_zero_enabled() -> bool {
    static Z: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *Z.get_or_init(|| std::env::var_os("ALLPAKA_ATTN_ZERO").is_some())
}

#[inline]
pub(crate) fn moe_zero_enabled() -> bool {
    static Z: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *Z.get_or_init(|| std::env::var_os("ALLPAKA_MOE_ZERO").is_some())
}

#[inline]
pub(crate) fn tokenbuf_debug_enabled() -> bool {
    static D: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var_os("ALLPAKA_TOKENBUF_DEBUG").is_some())
}

#[inline]
pub(crate) fn skip_host_rope_enabled() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("ALLPAKA_SKIP_HOST_ROPE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

#[inline]
pub(crate) fn cpu_threads() -> usize {
    allpaka_backend::runtime::cpu_threads()
}

pub(crate) fn trace(name: &str, li: usize, v: &[f32]) {
    if trace_enabled() {
        let sum: f64 = v.iter().map(|&x| x as f64).sum();
        let head: Vec<String> = v.iter().take(3).map(|x| format!("{x:.6}")).collect();
        let tail: Vec<String> = v
            .iter()
            .rev()
            .take(3)
            .rev()
            .map(|x| format!("{x:.6}"))
            .collect();
        let line = format!(
            "trace {name}-{li} sum={sum:.6} head=[{}] tail=[{}]",
            head.join(" "),
            tail.join(" ")
        );
        trace_line(&line);
    }
}

/// One `ALLPAKA_TRACE` line: to the hook when one is installed, to stderr
/// otherwise.
pub(crate) fn trace_line(line: &str) {
    if let Some(hook) = TRACE_HOOK.get() {
        hook(line);
    } else {
        eprintln!("{line}");
    }
}

type GpuSettings = (Vec<f32>, Vec<f32>, bool);

fn update_gpu_settings(
    state: &mut Option<GpuSettings>,
    desired: (&[f32], &[f32], bool),
    swa_required: bool,
    setters: impl FnOnce() -> (bool, bool, bool),
) {
    if state
        .as_ref()
        .map(|(rope, swa, quant)| (rope.as_slice(), swa.as_slice(), *quant))
        == Some(desired)
    {
        return;
    }
    *state = None;
    let (rope_set, swa_set, _quant_set) = setters();
    if rope_set && (!swa_required || swa_set) {
        *state = Some((desired.0.to_vec(), desired.1.to_vec(), desired.2));
    }
}

#[cfg(test)]
mod gpu_settings_tests {
    use super::update_gpu_settings;

    #[test]
    fn unchanged_settings_skip_setters() {
        let mut state = Some((vec![1.0], vec![2.0], false));
        update_gpu_settings(&mut state, (&[1.0], &[2.0], false), true, || {
            panic!("unchanged settings must not call setters")
        });
        assert_eq!(state, Some((vec![1.0], vec![2.0], false)));
    }

    #[test]
    fn changed_tuple_reapplies_setters() {
        let mut state = Some((vec![1.0], vec![2.0], false));
        let mut calls = 0;
        for desired in [
            (&[3.0][..], &[2.0][..], false),
            (&[3.0][..], &[4.0][..], false),
            (&[3.0][..], &[4.0][..], true),
        ] {
            update_gpu_settings(&mut state, desired, true, || {
                calls += 1;
                (true, true, true)
            });
            assert_eq!(
                state,
                Some((desired.0.to_vec(), desired.1.to_vec(), desired.2))
            );
        }
        assert_eq!(calls, 3);
    }

    #[test]
    fn main_failure_retries() {
        for swa_required in [false, true] {
            let mut state = None;
            let mut calls = 0;
            for rope_set in [false, true] {
                update_gpu_settings(&mut state, (&[1.0], &[], false), swa_required, || {
                    calls += 1;
                    (rope_set, true, true)
                });
                assert_eq!(state.is_some(), rope_set);
            }
            assert_eq!(calls, 2);
        }
    }

    #[test]
    fn cuda_swa_failure_retries() {
        let mut state = None;
        let mut calls = 0;
        for swa_set in [false, true] {
            update_gpu_settings(&mut state, (&[1.0], &[2.0], false), true, || {
                calls += 1;
                (true, swa_set, true)
            });
            assert_eq!(state.is_some(), swa_set);
        }
        assert_eq!(calls, 2);
    }

    #[test]
    fn metal_unsupported_swa_and_quant_are_cached() {
        let mut state = None;
        let mut calls = 0;
        for _ in 0..2 {
            update_gpu_settings(&mut state, (&[1.0], &[], false), false, || {
                calls += 1;
                (true, false, false)
            });
            assert!(state.is_some());
        }
        assert_eq!(calls, 1);
    }

    #[test]
    fn cuda_absent_quant_bridge_is_cached() {
        let mut state = None;
        let mut calls = 0;
        for _ in 0..2 {
            update_gpu_settings(&mut state, (&[1.0], &[2.0], true), true, || {
                calls += 1;
                (true, true, false)
            });
            assert!(state.is_some());
        }
        assert_eq!(calls, 1);
    }

    #[test]
    fn partial_failure_invalidates_old_cache() {
        for result in [(false, true, true), (true, false, true)] {
            let mut state = Some((vec![1.0], vec![2.0], false));
            update_gpu_settings(&mut state, (&[3.0], &[4.0], true), true, || result);
            assert!(state.is_none());
            let mut calls = 0;
            update_gpu_settings(&mut state, (&[1.0], &[2.0], false), true, || {
                calls += 1;
                (true, true, true)
            });
            assert_eq!(calls, 1);
            assert_eq!(state, Some((vec![1.0], vec![2.0], false)));
        }
    }
}
static GPU_SESSION: std::sync::Mutex<Option<GpuSettings>> = std::sync::Mutex::new(None);
thread_local! {
    static GPU_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Holds the backend's shared state across a complete model operation.
/// Nested calls (for example, greedy fallback to forward) share the scope.
struct GpuSessionGuard {
    _exclusive: Option<std::sync::MutexGuard<'static, Option<GpuSettings>>>,
}

impl Drop for GpuSessionGuard {
    fn drop(&mut self) {
        GPU_DEPTH.with(|depth| depth.set(depth.get() - 1));
    }
}

impl Model<'_> {
    fn gpu_session(&self) -> GpuSessionGuard {
        let exclusive = if GPU_DEPTH.with(|depth| depth.get() == 0) {
            let mut state = GPU_SESSION.lock().unwrap_or_else(|err| err.into_inner());
            let quant_gemm = self.config.gemma.is_some();
            let desired = (
                self.rope_inv_freq.as_slice(),
                self.rope_inv_freq_swa.as_slice(),
                quant_gemm,
            );
            if allpaka_backend::gpu::is_attached() {
                update_gpu_settings(&mut state, desired, !cfg!(target_os = "macos"), || {
                    let rope_set = allpaka_backend::gpu::set_rope_inv_freq(desired.0);
                    let swa_set = allpaka_backend::gpu::set_rope_inv_freq_swa(desired.1);
                    let quant_set = allpaka_backend::gpu::set_quant_gemm(desired.2);
                    (rope_set, swa_set, quant_set)
                });
            }
            Some(state)
        } else {
            None
        };
        GPU_DEPTH.with(|depth| depth.set(depth.get() + 1));
        GpuSessionGuard {
            _exclusive: exclusive,
        }
    }
}
