//! An MLX checkpoint directory as a GGUF file the engine runs.
//!
//! MLX stores a quantised matrix as three tensors: `weight` (packed codes),
//! `scales` and `biases`, one pair per group of a row, value
//! `code * scale + bias`. That is what Q4_K stores too, up to the way it
//! rounds the pair, so codes of four bits or fewer move into Q4_K at the same
//! size, and every fast kernel applies. Wider codes go to Q8_0. Rows are
//! converted one at a time: no matrix is ever held as f32.

use crate::container::{load, tensor_data, MlxSafetensors, TensorInfo};
use crate::error::{MlxError, Result};
use allpaka_dtype::{bf16_to_f32, dequant::quantize_q8_0, f16_to_f32, f32_to_f16, GgmlType};
use serde_json::Value;
use std::io::{BufWriter, Write};
use std::path::Path;

macro_rules! bail {
    ($($arg:tt)*) => { return Err(MlxError::Import(format!($($arg)*))) };
}

/// What an import wrote.
#[derive(Debug)]
pub struct Imported {
    pub architecture: String,
    pub tensors: usize,
    pub bytes: u64,
}

/// Convert the checkpoint in `dir` into a GGUF at `out`, which must not exist.
pub fn import(dir: &Path, out: &Path) -> Result<Imported> {
    if out.exists() {
        bail!("{} already exists", out.display());
    }
    let config = json(dir, "config.json")?;
    let weights = load(dir)?;
    let model = Hyper::read(&config)?;
    let mut meta = Metadata::default();
    model.write(&mut meta, dir);
    tokenizer(dir, &config, &weights, &mut meta)?;
    let tensors = plan(&weights, &config, &model)?;

    let part = out.with_extension(format!("part{}", std::process::id()));
    let written = write_gguf(&part, &meta, &tensors)
        .and_then(|bytes| std::fs::rename(&part, out).map(|()| bytes).map_err(io(out)));
    if written.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    Ok(Imported {
        architecture: model.arch.into(),
        tensors: tensors.len(),
        bytes: written?,
    })
}

fn io(path: &Path) -> impl Fn(std::io::Error) -> MlxError + '_ {
    move |e| MlxError::io_at(path, e)
}

fn json(dir: &Path, name: &str) -> Result<Value> {
    let path = dir.join(name);
    Ok(serde_json::from_slice(
        &std::fs::read(&path).map_err(io(&path))?,
    )?)
}

// ---------------------------------------------------------------- metadata

#[derive(Default)]
struct Metadata {
    bytes: Vec<u8>,
    count: u64,
}

impl Metadata {
    fn string(bytes: &mut Vec<u8>, s: &str) {
        bytes.extend((s.len() as u64).to_le_bytes());
        bytes.extend(s.as_bytes());
    }
    fn key(&mut self, key: &str, kind: u32) {
        Self::string(&mut self.bytes, key);
        self.bytes.extend(kind.to_le_bytes());
        self.count += 1;
    }
    fn u32(&mut self, key: &str, v: u32) {
        self.key(key, 4);
        self.bytes.extend(v.to_le_bytes());
    }
    fn f32(&mut self, key: &str, v: f32) {
        self.key(key, 6);
        self.bytes.extend(v.to_le_bytes());
    }
    fn bool(&mut self, key: &str, v: bool) {
        self.key(key, 7);
        self.bytes.push(u8::from(v));
    }
    fn str(&mut self, key: &str, v: &str) {
        self.key(key, 8);
        Self::string(&mut self.bytes, v);
    }
    fn array(&mut self, key: &str, kind: u32, len: usize) {
        self.key(key, 9);
        self.bytes.extend(kind.to_le_bytes());
        self.bytes.extend((len as u64).to_le_bytes());
    }
    fn strings(&mut self, key: &str, v: &[String]) {
        self.array(key, 8, v.len());
        for s in v {
            Self::string(&mut self.bytes, s);
        }
    }
    fn i32s(&mut self, key: &str, v: &[i32]) {
        self.array(key, 5, v.len());
        self.bytes.extend(v.iter().flat_map(|x| x.to_le_bytes()));
    }
}

struct Hyper {
    arch: &'static str,
    layers: u32,
    hidden: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    ffn: u32,
    context: u32,
    eps: f32,
    rope_base: f32,
    /// Experts, experts per token, expert width, normalised weights.
    moe: Option<(u32, u32, u32, bool)>,
}

impl Hyper {
    fn read(c: &Value) -> Result<Self> {
        let kind = c["model_type"].as_str().unwrap_or_default();
        let arch = match kind {
            "qwen2" => "qwen2",
            "qwen3" => "qwen3",
            "qwen3_moe" => "qwen3moe",
            "llama" | "mistral" => "llama",
            _ => bail!("model_type {kind:?} has no MLX import (qwen2, qwen3, qwen3_moe, llama and mistral do)"),
        };
        for key in ["rope_scaling", "rope_parameters"] {
            let scaling = &c[key];
            let kind = scaling["rope_type"]
                .as_str()
                .or(scaling["type"].as_str())
                .unwrap_or("default");
            if kind != "default" {
                bail!("{key} of type {kind:?} is not supported by the MLX import");
            }
        }
        if c["use_sliding_window"].as_bool() == Some(true) {
            bail!("sliding-window attention is not supported by the MLX import");
        }
        if c["mlp_only_layers"]
            .as_array()
            .is_some_and(|l| !l.is_empty())
            || c["decoder_sparse_step"].as_u64().unwrap_or(1) != 1
        {
            bail!("a mix of dense and MoE layers is not supported by the MLX import");
        }
        let need = |key: &str| -> Result<u32> {
            c[key]
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or_else(|| MlxError::Import(format!("config.json has no usable {key}")))
        };
        let (hidden, heads) = (need("hidden_size")?, need("num_attention_heads")?);
        Ok(Self {
            arch,
            layers: need("num_hidden_layers")?,
            hidden,
            heads,
            kv_heads: need("num_key_value_heads").unwrap_or(heads),
            head_dim: need("head_dim").unwrap_or(hidden / heads),
            ffn: need("intermediate_size")?,
            context: need("max_position_embeddings").unwrap_or(4096),
            eps: c["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            rope_base: c["rope_theta"]
                .as_f64()
                .or(c["rope_parameters"]["rope_theta"].as_f64())
                .unwrap_or(10_000.0) as f32,
            moe: if arch == "qwen3moe" {
                Some((
                    need("num_experts")?,
                    need("num_experts_per_tok")?,
                    need("moe_intermediate_size")?,
                    c["norm_topk_prob"].as_bool().unwrap_or(false),
                ))
            } else {
                None
            },
        })
    }

    fn write(&self, m: &mut Metadata, dir: &Path) {
        let key = |k: &str| format!("{}.{k}", self.arch);
        m.str("general.architecture", self.arch);
        if let Some(name) = dir.file_name().and_then(|n| n.to_str()) {
            m.str("general.name", name);
        }
        m.u32("general.alignment", ALIGN as u32);
        m.u32(&key("block_count"), self.layers);
        m.u32(&key("context_length"), self.context);
        m.u32(&key("embedding_length"), self.hidden);
        m.u32(&key("feed_forward_length"), self.ffn);
        m.u32(&key("attention.head_count"), self.heads);
        m.u32(&key("attention.head_count_kv"), self.kv_heads);
        m.u32(&key("attention.key_length"), self.head_dim);
        m.u32(&key("attention.value_length"), self.head_dim);
        m.f32(&key("attention.layer_norm_rms_epsilon"), self.eps);
        m.f32(&key("rope.freq_base"), self.rope_base);
        m.u32(&key("rope.dimension_count"), self.head_dim);
        if let Some((experts, used, width, normed)) = self.moe {
            m.u32(&key("expert_count"), experts);
            m.u32(&key("expert_used_count"), used);
            m.u32(&key("expert_feed_forward_length"), width);
            m.bool(&key("expert_weights_norm"), normed);
        }
    }
}

// --------------------------------------------------------------- tokenizer

/// The splitting rules by the expression in `tokenizer.json`: GGUF names them,
/// Hugging Face spells them out.
fn rule_set(t: &Value) -> Result<&'static str> {
    let text = t["pre_tokenizer"].to_string();
    let words = text.contains(r"[^\\r\\n\\p{L}\\p{N}]?\\p{L}+");
    if words && text.contains(r"\\p{N}{1,3}") {
        Ok("llama-bpe")
    } else if words && text.contains(r"|\\p{N}|") {
        Ok("qwen2")
    } else {
        bail!(
            "the pre-tokenizer of tokenizer.json is none this import knows (Qwen and Llama 3 are)"
        )
    }
}

fn tokenizer(dir: &Path, config: &Value, w: &MlxSafetensors, m: &mut Metadata) -> Result<()> {
    let t = json(dir, "tokenizer.json")?;
    let vocab = t["model"]["vocab"]
        .as_object()
        .filter(|_| t["model"]["type"].as_str().unwrap_or("BPE") == "BPE")
        .ok_or_else(|| MlxError::Import("tokenizer.json holds no BPE vocabulary".into()))?;
    if t["model"]["byte_fallback"].as_bool() == Some(true) {
        bail!("SentencePiece-style vocabularies are not supported by the MLX import");
    }
    let pre = rule_set(&t)?;
    let rows = w
        .tensor_by_name("model.embed_tokens.weight")
        .and_then(|e| e.shape.first().copied())
        .ok_or_else(|| MlxError::Import("no model.embed_tokens.weight".into()))?
        as usize;
    // Rows past the vocabulary are padding: no text spells them.
    let mut pieces: Vec<Option<(String, i32)>> = vec![None; rows];
    let added = t["added_tokens"].as_array().into_iter().flatten();
    let added = added.map(|a| {
        let text = a["content"].as_str();
        // llama.cpp's converter takes a marker for a control token by its
        // looks as well: Qwen flags `<|fim_prefix|>` as an ordinary addition.
        let marker = text.is_some_and(|t| {
            t.starts_with("<|") && t.ends_with("|>") || t.starts_with("<｜") && t.ends_with("｜>")
        });
        let kind = if marker || a["special"].as_bool() == Some(true) {
            3
        } else {
            4
        };
        (text, a["id"].as_u64(), kind)
    });
    let plain = vocab
        .iter()
        .map(|(p, id)| (Some(p.as_str()), id.as_u64(), 1));
    for (piece, id, kind) in plain.chain(added) {
        let (Some(piece), Some(id)) = (piece, id) else {
            bail!("tokenizer.json has a malformed vocabulary entry");
        };
        let Some(slot) = pieces.get_mut(id as usize) else {
            bail!("token {piece:?} has id {id}, past the {rows} rows of the embedding");
        };
        *slot = Some((piece.to_owned(), kind));
    }
    let (pieces, types): (Vec<_>, Vec<_>) = pieces
        .into_iter()
        .enumerate()
        .map(|(id, slot)| slot.unwrap_or_else(|| (format!("[PAD{id}]"), 5)))
        .unzip();
    let merges = t["model"]["merges"].as_array().into_iter().flatten();
    let merges = merges.map(|rule| match rule {
        Value::String(s) => Some(s.clone()),
        pair => Some(format!("{} {}", pair[0].as_str()?, pair[1].as_str()?)),
    });
    let merges: Vec<String> = merges
        .collect::<Option<_>>()
        .ok_or_else(|| MlxError::Import("tokenizer.json has a malformed merge".into()))?;

    m.str("tokenizer.ggml.model", "gpt2");
    m.str("tokenizer.ggml.pre", pre);
    m.strings("tokenizer.ggml.tokens", &pieces);
    m.i32s("tokenizer.ggml.token_type", &types);
    m.strings("tokenizer.ggml.merges", &merges);

    let extra = json(dir, "tokenizer_config.json").unwrap_or(Value::Null);
    for (key, name) in [("eos", "eos_token"), ("bos", "bos_token")] {
        // The tokenizer's own choice first: `eos_token_id` of the config is
        // the base model's in some instruction-tuned checkpoints, or a list.
        let spelled = extra[name].as_str().or(extra[name]["content"].as_str());
        let id = spelled
            .and_then(|s| pieces.iter().position(|p| p == s))
            .map(|id| id as u64)
            .or_else(|| {
                let id = &config[format!("{key}_token_id")];
                id.as_u64().or(id[0].as_u64())
            });
        if let Some(id) = id {
            m.u32(&format!("tokenizer.ggml.{key}_token_id"), id as u32);
        }
    }
    let add_bos = extra["add_bos_token"].as_bool();
    m.bool(
        "tokenizer.ggml.add_bos_token",
        add_bos.unwrap_or(pre == "llama-bpe"),
    );
    let template = std::fs::read_to_string(dir.join("chat_template.jinja")).ok();
    if let Some(text) = template.as_deref().or(extra["chat_template"].as_str()) {
        m.str("tokenizer.chat_template", text);
    }
    Ok(())
}

// ----------------------------------------------------------------- tensors

/// Packed codes with a scale and a bias per `group` values of a row.
struct Affine<'a> {
    codes: &'a [u8],
    scales: Floats<'a>,
    biases: Floats<'a>,
    bits: usize,
    group: usize,
}

#[derive(Clone, Copy)]
struct Floats<'a> {
    bytes: &'a [u8],
    kind: GgmlType,
}

impl<'a> Floats<'a> {
    fn new(w: &'a MlxSafetensors, t: &TensorInfo) -> Result<Self> {
        let kind = match t.dtype.as_str() {
            "F32" => GgmlType::F32,
            "F16" => GgmlType::F16,
            "BF16" => GgmlType::BF16,
            other => bail!("tensor {} has dtype {other}, expected a float", t.name),
        };
        let bytes = tensor_data(w, t)?;
        Ok(Self { bytes, kind })
    }
    fn at(&self, i: usize) -> f32 {
        let b = self.bytes;
        match self.kind {
            GgmlType::F32 => {
                f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
            }
            GgmlType::F16 => f16_to_f32(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])),
            _ => bf16_to_f32(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])),
        }
    }
}

enum Source<'a> {
    Affine(Affine<'a>),
    Plain(Floats<'a>),
}

struct Planned<'a> {
    name: String,
    /// GGUF order: the row width first.
    dims: Vec<u64>,
    kind: GgmlType,
    source: Source<'a>,
    /// Heads whose rows are interleaved for the `llama` architecture.
    interleave: Option<usize>,
}

fn gguf_name(name: &str) -> Option<String> {
    let name = name.strip_prefix("model.").unwrap_or(name);
    match name {
        "embed_tokens.weight" => return Some("token_embd.weight".into()),
        "norm.weight" => return Some("output_norm.weight".into()),
        "lm_head.weight" => return Some("output.weight".into()),
        _ => {}
    }
    let (layer, rest) = name.strip_prefix("layers.")?.split_once('.')?;
    layer.parse::<u32>().ok()?;
    let (part, suffix) = rest.rsplit_once('.')?;
    let part = match part {
        "input_layernorm" => "attn_norm",
        "post_attention_layernorm" => "ffn_norm",
        "self_attn.q_proj" => "attn_q",
        "self_attn.k_proj" => "attn_k",
        "self_attn.v_proj" => "attn_v",
        "self_attn.o_proj" => "attn_output",
        "self_attn.q_norm" => "attn_q_norm",
        "self_attn.k_norm" => "attn_k_norm",
        "mlp.gate_proj" => "ffn_gate",
        "mlp.up_proj" => "ffn_up",
        "mlp.down_proj" => "ffn_down",
        "mlp.gate" => "ffn_gate_inp",
        "mlp.switch_mlp.gate_proj" => "ffn_gate_exps",
        "mlp.switch_mlp.up_proj" => "ffn_up_exps",
        "mlp.switch_mlp.down_proj" => "ffn_down_exps",
        _ => return None,
    };
    matches!(suffix, "weight" | "bias").then(|| format!("blk.{layer}.{part}.{suffix}"))
}

/// `group_size` of one matrix: `quantization` holds the default and, by module
/// name, what differs from it.
fn group_size(config: &Value, module: &str) -> Result<usize> {
    let q = [&config["quantization"], &config["quantization_config"]]
        .into_iter()
        .find(|q| q.is_object())
        .unwrap_or(&Value::Null);
    let group = q[module]["group_size"]
        .as_u64()
        .or(q["group_size"].as_u64());
    match group {
        Some(g @ (32 | 64 | 128)) => Ok(g as usize),
        other => bail!("{module}: quantization group_size {other:?} is not 32, 64 or 128"),
    }
}

fn plan<'a>(w: &'a MlxSafetensors, config: &Value, model: &Hyper) -> Result<Vec<Planned<'a>>> {
    let mut out = Vec::new();
    for t in w.tensors() {
        // The container prefixes a name with its shard: `0/model.safetensors/`.
        let raw = t.name.splitn(3, '/').nth(2).unwrap_or(&t.name);
        if raw.ends_with(".scales") || raw.ends_with(".biases") || raw.ends_with("inv_freq") {
            continue;
        }
        let Some(name) = gguf_name(raw) else {
            bail!(
                "tensor {raw:?} has no counterpart in a {} model",
                model.arch
            );
        };
        let module = raw.strip_suffix(".weight").unwrap_or(raw);
        let scales = w.tensor_by_name(&format!("{module}.scales"));
        let mut dims: Vec<u64> = t.shape.iter().rev().copied().collect();
        if dims.is_empty() || dims.contains(&0) {
            bail!("tensor {raw:?} has shape {:?}", t.shape);
        }
        let (source, kind) = if let Some(scales) = scales.filter(|_| raw != module) {
            let mode = &config["quantization"]["mode"];
            if mode.as_str().is_some_and(|m| m != "affine") {
                bail!("quantization mode {mode} is not supported by the MLX import");
            }
            let biases = w
                .tensor_by_name(&format!("{module}.biases"))
                .ok_or_else(|| MlxError::Import(format!("{module} has scales but no biases")))?;
            let group = group_size(config, module)?;
            let groups = scales.shape.last().copied().unwrap_or(0);
            let cols = groups * group as u64;
            let bits = (dims[0] * 32).checked_div(cols).unwrap_or(0);
            if t.dtype != "U32"
                || !(2..=8).contains(&bits)
                || dims[0] * 32 != bits * cols
                || scales.shape != biases.shape
                || scales.shape[..scales.shape.len() - 1] != t.shape[..t.shape.len() - 1]
            {
                bail!(
                    "{module}: {} words {:?} do not go with scales {:?} at group size {group}",
                    t.dtype,
                    t.shape,
                    scales.shape
                );
            }
            dims[0] = cols;
            let affine = Affine {
                codes: tensor_data(w, t)?,
                scales: Floats::new(w, scales)?,
                biases: Floats::new(w, biases)?,
                bits: bits as usize,
                group,
            };
            let kind = if bits <= 4 && cols % 256 == 0 {
                GgmlType::Q4K
            } else {
                GgmlType::Q8_0
            };
            (Source::Affine(affine), kind)
        } else {
            let floats = Floats::new(w, t)?;
            // The engine reads norms and biases as f32 only.
            let kind = if dims.len() == 1 {
                GgmlType::F32
            } else {
                floats.kind
            };
            (Source::Plain(floats), kind)
        };
        let heads = match name.rsplit('.').nth(1) {
            Some("attn_q") if model.arch == "llama" => Some(model.heads as usize),
            Some("attn_k") if model.arch == "llama" => Some(model.kv_heads as usize),
            _ => None,
        };
        if let Some(heads) = heads {
            let rows = *dims.last().unwrap_or(&0) as usize;
            if dims.len() != 2 || rows % (2 * heads) != 0 {
                bail!("{raw}: {rows} rows do not divide into {heads} heads");
            }
        }
        out.push(Planned {
            name,
            dims,
            kind,
            source,
            interleave: heads,
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

impl Planned<'_> {
    fn cols(&self) -> usize {
        self.dims[0] as usize
    }
    fn rows(&self) -> usize {
        self.dims[1..].iter().product::<u64>() as usize
    }
    fn row_bytes(&self) -> Result<usize> {
        self.kind
            .expected_bytes(self.cols())
            .map_err(|e| MlxError::Import(format!("{}: {e}", self.name)))
    }

    /// Row of the checkpoint that becomes row `r` of the file. Hugging Face
    /// rotates the two halves of a head, a `llama` GGUF adjacent pairs.
    fn source_row(&self, r: usize) -> usize {
        let Some(heads) = self.interleave else {
            return r;
        };
        let head = self.rows() / heads;
        let (h, i) = (r / head, r % head);
        h * head + (i % 2) * (head / 2) + i / 2
    }

    fn write_row(&self, r: usize, values: &mut [f32], out: &mut [u8]) {
        let (r, cols) = (self.source_row(r), self.cols());
        match &self.source {
            Source::Plain(f) if f.kind == self.kind => {
                out.copy_from_slice(&f.bytes[r * out.len()..(r + 1) * out.len()]);
            }
            Source::Plain(f) => {
                for (i, dst) in out.chunks_exact_mut(4).enumerate() {
                    dst.copy_from_slice(&f.at(r * cols + i).to_le_bytes());
                }
            }
            Source::Affine(a) => {
                a.row(r, values);
                if self.kind == GgmlType::Q8_0 {
                    quantize_q8_0(values, out);
                    return;
                }
                let groups = r * cols / a.group;
                for (b, (x, dst)) in values
                    .chunks_exact(256)
                    .zip(out.chunks_exact_mut(144))
                    .enumerate()
                {
                    pack_q4_k(x, dst, |sub| {
                        let g = groups + (b * 256 + sub * 32) / a.group;
                        (a.scales.at(g), a.biases.at(g), (1 << a.bits) - 1)
                    });
                }
            }
        }
    }
}

impl Affine<'_> {
    fn row(&self, r: usize, out: &mut [f32]) {
        let cols = out.len();
        let row = &self.codes[r * cols * self.bits / 8..(r + 1) * cols * self.bits / 8];
        let mask = (1u32 << self.bits) - 1;
        for (g, values) in out.chunks_exact_mut(self.group).enumerate() {
            let at = r * cols / self.group + g;
            let (scale, bias) = (self.scales.at(at), self.biases.at(at));
            for (i, value) in values.iter_mut().enumerate() {
                // Codes are a little-endian stream of `bits` bits each.
                let bit = (g * self.group + i) * self.bits;
                let low = u32::from(row[bit / 8]);
                let high = row.get(bit / 8 + 1).map_or(0, |&b| u32::from(b));
                let code = ((low | high << 8) >> (bit % 8)) & mask;
                *value = (code as f32).mul_add(scale, bias);
            }
        }
    }
}

/// One Q4_K block from 256 values whose sub-blocks of 32 are known to lie on
/// `code * scale + bias` with `code <= top`.
///
/// Q4_K writes `code * (s * sixth) - (m * sixth)`: a scale of either sign turns
/// into a positive one by counting the codes from the other end, and the scale
/// and minimum are rounded to six bits of the block's largest. The codes are
/// then taken anew against the rounded pair, which also covers the groups
/// whose values are all positive, where the format has no minimum to give.
fn pack_q4_k(x: &[f32], out: &mut [u8], group: impl Fn(usize) -> (f32, f32, u32)) {
    let mut pairs = [(0f32, 0f32); 8];
    for (sub, pair) in pairs.iter_mut().enumerate() {
        let (scale, bias, top) = group(sub);
        let low = bias + scale.min(0.0) * top as f32;
        *pair = if low <= 0.0 {
            (scale.abs(), -low)
        } else {
            let high = bias + scale.max(0.0) * top as f32;
            (high / 15.0, 0.0)
        };
    }
    let unit = |most: f32| f32_to_f16(most / 63.0);
    let scale = unit(pairs.iter().fold(0.0, |m, p| p.0.max(m)));
    let min = unit(pairs.iter().fold(0.0, |m, p| p.1.max(m)));
    out.fill(0);
    out[..2].copy_from_slice(&scale.to_le_bytes());
    out[2..4].copy_from_slice(&min.to_le_bytes());
    let (scale, min) = (f16_to_f32(scale), f16_to_f32(min));
    let sixth = |v: f32, unit: f32| {
        if unit > 0.0 {
            (v / unit).round().min(63.0) as u8
        } else {
            0
        }
    };
    for (sub, &(s, m)) in pairs.iter().enumerate() {
        let (s, m) = (sixth(s, scale), sixth(m, min));
        if sub < 4 {
            out[4 + sub] |= s;
            out[8 + sub] |= m;
        } else {
            out[4 + sub - 4] |= (s >> 4) << 6;
            out[8 + sub - 4] |= (m >> 4) << 6;
            out[12 + sub - 4] = (s & 15) | (m & 15) << 4;
        }
        let (step, low) = (scale * f32::from(s), min * f32::from(m));
        for (i, &v) in x[sub * 32..][..32].iter().enumerate() {
            let code = if step > 0.0 {
                ((v + low) / step).round().clamp(0.0, 15.0) as u8
            } else {
                0
            };
            out[16 + sub / 2 * 32 + i] |= code << (sub % 2 * 4);
        }
    }
}

// ---------------------------------------------------------------- the file

const ALIGN: usize = 32;

fn type_id(kind: GgmlType) -> u32 {
    match kind {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        GgmlType::BF16 => 30,
        GgmlType::Q8_0 => 8,
        GgmlType::Q4K => 12,
        _ => unreachable!("the import writes no other type"),
    }
}

fn write_gguf(path: &Path, meta: &Metadata, tensors: &[Planned]) -> Result<u64> {
    let mut head = Vec::new();
    head.extend(b"GGUF");
    head.extend(3u32.to_le_bytes());
    head.extend((tensors.len() as u64).to_le_bytes());
    head.extend(meta.count.to_le_bytes());
    head.extend(&meta.bytes);
    let mut offset = 0u64;
    for t in tensors {
        Metadata::string(&mut head, &t.name);
        head.extend((t.dims.len() as u32).to_le_bytes());
        head.extend(t.dims.iter().flat_map(|d| d.to_le_bytes()));
        head.extend(type_id(t.kind).to_le_bytes());
        head.extend(offset.to_le_bytes());
        offset += (t.rows() * t.row_bytes()?).next_multiple_of(ALIGN) as u64;
    }
    head.resize(head.len().next_multiple_of(ALIGN), 0);

    let file = std::fs::File::create_new(path).map_err(io(path))?;
    let mut file = BufWriter::new(file);
    file.write_all(&head).map_err(io(path))?;
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut buffer = Vec::new();
    for t in tensors {
        let (rows, width) = (t.rows(), t.row_bytes()?);
        // A slice of the tensor at a time, so that the memory in use does not
        // follow the size of the largest matrix.
        let slice = (CHUNK / width).clamp(1, rows);
        for first in (0..rows).step_by(slice) {
            let count = slice.min(rows - first);
            buffer.clear();
            buffer.resize(count * width, 0);
            let share = count.div_ceil(workers);
            std::thread::scope(|scope| {
                for (part, out) in buffer.chunks_mut(share * width).enumerate() {
                    scope.spawn(move || {
                        let mut values = vec![0f32; t.cols()];
                        for (i, row) in out.chunks_exact_mut(width).enumerate() {
                            t.write_row(first + part * share + i, &mut values, row);
                        }
                    });
                }
            });
            file.write_all(&buffer).map_err(io(path))?;
        }
        let pad = (rows * width).next_multiple_of(ALIGN) - rows * width;
        file.write_all(&[0; ALIGN][..pad]).map_err(io(path))?;
    }
    let file = file.into_inner().map_err(|e| io(path)(e.into_error()))?;
    file.sync_all().map_err(io(path))?;
    Ok(head.len() as u64 + offset)
}

const CHUNK: usize = 64 << 20;

#[cfg(test)]
mod tests {
    use super::*;
    use allpaka_dtype::dequant::dequant_q4_k_block_slice;

    /// Every value of a group lands within a fraction of the group's step,
    /// whichever sign its scale has.
    #[test]
    fn q4_k_keeps_the_values_of_an_affine_group() {
        // Scale and bias of the four 64-value groups of a block.
        let groups = [(0.02, -0.16), (-0.015, 0.11), (0.018, -0.12), (0.02, -0.15)];
        let code = |i: usize| (i * 7 + i / 16) % 16;
        let x: Vec<f32> = (0..256)
            .map(|i| code(i) as f32 * groups[i / 64].0 + groups[i / 64].1)
            .collect();
        let mut block = [0u8; 144];
        pack_q4_k(&x, &mut block, |sub| {
            (groups[sub / 2].0, groups[sub / 2].1, 15)
        });
        let mut back = [0f32; 256];
        dequant_q4_k_block_slice(&block, &mut back);
        for (i, (a, b)) in x.iter().zip(&back).enumerate() {
            let step = groups[i / 64].0.abs();
            assert!((a - b).abs() < 0.2 * step, "{i}: {a} became {b}");
        }
    }

    /// Q4_K cannot start above zero; the codes are refitted over the range.
    #[test]
    fn q4_k_refits_a_group_without_negative_values() {
        let x: Vec<f32> = (0..256).map(|i| 0.5 + (i % 16) as f32 * 0.01).collect();
        let mut block = [0u8; 144];
        pack_q4_k(&x, &mut block, |_| (0.01, 0.5, 15));
        let mut back = [0f32; 256];
        dequant_q4_k_block_slice(&block, &mut back);
        for (a, b) in x.iter().zip(&back) {
            assert!((a - b).abs() <= 0.65 / 15.0 / 2.0 + 1e-3, "{a} became {b}");
        }
    }

    #[test]
    fn codes_of_any_width_are_read_from_the_bit_stream() {
        for bits in 2..=8usize {
            let code = |i: usize| (i * 5 + 1) % (1 << bits);
            let mut codes = vec![0u8; 64 * bits / 8];
            for i in 0..64 {
                for b in 0..bits {
                    let at = i * bits + b;
                    codes[at / 8] |= ((code(i) >> b & 1) as u8) << (at % 8);
                }
            }
            let (one, zero) = (1f32.to_le_bytes(), 0f32.to_le_bytes());
            let floats = |bytes| Floats {
                bytes,
                kind: GgmlType::F32,
            };
            let a = Affine {
                codes: &codes,
                scales: floats(&one),
                biases: floats(&zero),
                bits,
                group: 64,
            };
            let mut row = [0f32; 64];
            a.row(0, &mut row);
            for (i, &v) in row.iter().enumerate() {
                assert_eq!(v, code(i) as f32, "{bits} bits, value {i}");
            }
        }
    }

    #[test]
    fn unknown_tensors_and_models_are_refused() {
        assert_eq!(
            gguf_name("model.layers.3.self_attn.q_proj.bias").unwrap(),
            "blk.3.attn_q.bias"
        );
        assert_eq!(gguf_name("model.layers.0.self_attn.rotary"), None);
        let error = Hyper::read(&serde_json::json!({"model_type": "mamba"}))
            .err()
            .unwrap();
        assert!(error.to_string().contains("mamba"));
        let scaled =
            serde_json::json!({"model_type": "llama", "rope_scaling": {"rope_type": "llama3"}});
        assert!(Hyper::read(&scaled).is_err());
    }
}
