//! GGUF header parsing: the KV section and the tensor table.
//!
//! Format reference: <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>

use crate::error::{GgufError, Result};
use crate::tensors::{GgmlType, TensorInfo};
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

const MAGIC: &[u8; 4] = b"GGUF";
/// Section alignment when the file does not carry `general.alignment`.
const DEFAULT_ALIGNMENT: u64 = 32;

/// The subset of GGUF metadata the planner needs.
#[derive(Debug, Clone)]
pub struct GgufInfo {
    pub architecture: String,
    pub block_count: u32,
    pub embedding_length: u32,
    /// Key/value heads. Equals `head_count` unless the model uses grouped
    /// query attention, in which case it is smaller and the KV cache shrinks
    /// proportionally.
    pub head_count_kv: u32,
    /// Key/value heads summed over every block. `head_count_kv * block_count`
    /// for an ordinary transformer; smaller for a hybrid that writes the
    /// count per block with zeros on its non-attention blocks (Nemotron-H).
    pub head_count_kv_total: u64,
    pub key_length: u32,
    pub value_length: u32,
    /// Size of the file on disk, which is the real weight footprint at this
    /// quantisation. Far more trustworthy than estimating from parameter count.
    pub file_bytes: u64,
    /// Total elements across every tensor: the parameter count, measured from
    /// the tensor shapes rather than trusted from a filename. Prefill cost is
    /// FLOPs, and FLOPs are parameters, not bytes.
    pub param_count: u64,
    /// Experts per layer, 0 for a dense model.
    pub expert_count: u32,
    /// Experts actually evaluated per token.
    pub expert_used_count: u32,
    /// Share of all model elements that live in expert tensors.
    ///
    /// Measured by summing tensor shapes from the GGUF header rather than
    /// guessed from the architecture. Element counts are used rather than
    /// bytes so that no quantisation block-size table is needed; that is exact
    /// when every tensor shares a quantisation and slightly off when attention
    /// is kept at higher precision than the experts.
    pub expert_element_fraction: f64,
}

impl GgufInfo {
    /// Fraction of the weights that must be read to decode one token.
    ///
    /// A dense model reads everything, so this is 1.0. A mixture of experts
    /// reads its attention and shared layers in full but touches only the
    /// experts the router selected, which is what makes a huge MoE decode at
    /// the speed of a far smaller dense model. Capacity still needs the whole
    /// file resident - only the streaming cost shrinks.
    pub fn active_weight_fraction(&self) -> f64 {
        if self.expert_count == 0 || self.expert_used_count >= self.expert_count {
            return 1.0;
        }
        let used = self.expert_used_count as f64 / self.expert_count as f64;
        let f = self.expert_element_fraction.clamp(0.0, 1.0);
        (1.0 - f) + f * used
    }

    /// KV cache bytes for one token in one layer, at the given cache dtype size
    /// in bytes (2 for f16, 1 for q8_0).
    pub fn kv_bytes_per_token_per_layer(&self, cache_dtype_bytes: u64) -> u64 {
        let per_head = self.key_length as u64 + self.value_length as u64;
        // Averaged over the blocks, so that multiplying by `block_count`
        // gives the cache of a hybrid whose attention blocks are a minority.
        let heads = self
            .head_count_kv_total
            .div_ceil(u64::from(self.block_count).max(1));
        per_head * heads * cache_dtype_bytes
    }
}

/// A GGUF metadata value. Numeric variants are collapsed to `u64`/`f64`
/// because every field this tool reads is a small unsigned integer.
pub(crate) enum Value {
    Uint(u64),
    Int(i64),
    Float(f64),
    Str(String),
    /// A string array the caller asked to keep (vocabulary, merges).
    StrArray(Vec<String>),
    /// SentencePiece merge priorities. Each score corresponds to a vocabulary ID.
    Scores(Vec<f32>),
    /// A small u32 array (rope dimension sections and the like); large
    /// arrays are still skipped rather than materialised.
    U32Array(Vec<u32>),
    /// Arrays are otherwise skipped rather than materialised - most are large
    /// and nothing reads them.
    Skipped,
}

impl Value {
    fn as_u32(&self) -> Option<u32> {
        match self {
            Value::Uint(v) => u32::try_from(*v).ok(),
            Value::Int(v) => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    /// One-line rendering for census output. Arrays are summarised rather than
    /// dumped: image-mean/std vectors and rope tables are long and unreadable
    /// in a terminal, and their length is the fact that matters here.
    pub(crate) fn describe(&self) -> String {
        match self {
            Value::Uint(v) => v.to_string(),
            Value::Int(v) => v.to_string(),
            Value::Float(v) => {
                if v.fract() == 0.0 && v.abs() < 1e15 {
                    format!("{v:.1}")
                } else {
                    v.to_string()
                }
            }
            Value::Str(v) => format!("\"{v}\""),
            Value::StrArray(items) => format!("[{} strings]", items.len()),
            Value::Scores(items) => format!("[{} scores]", items.len()),
            Value::U32Array(items) => {
                let head = items
                    .iter()
                    .take(4)
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                let more = if items.len() > 4 { ", …" } else { "" };
                format!("[{head}{more}] ({} values)", items.len())
            }
            Value::Skipped => "array (not read)".to_string(),
        }
    }
}

/// Everything the header holds, parsed in one pass.
pub(crate) struct Header {
    pub architecture: String,
    pub tensors: Vec<TensorInfo>,
    /// Absolute file offset where the aligned data section starts. Tensor
    /// offsets in the table are relative to this.
    pub data_offset: u64,
    /// The vocabulary pieces, materialised despite their size because the
    /// tokenizer needs them.
    pub tokens: Option<Vec<String>>,
    /// BPE merge rules, in rank order.
    pub merges: Option<Vec<String>>,
    fields: Vec<(String, Value)>,
    field_index: std::collections::HashMap<String, usize>,
}

impl Header {
    fn get_u32(&self, suffix: &str) -> Option<u32> {
        let full = format!("{}.{suffix}", self.architecture);
        self.field_u32(&full)
    }

    /// A hyperparameter that hybrid converters write once per block, with
    /// zeros on the blocks that lack the operator: its largest value and its
    /// sum over `blocks`. A scalar counts for every block.
    fn get_u32_blocks(&self, suffix: &str, blocks: u32) -> Option<(u32, u64)> {
        let full = format!("{}.{suffix}", self.architecture);
        match self.field(&full)? {
            Value::U32Array(values) => Some((
                values.iter().copied().max().unwrap_or(0),
                values.iter().map(|&v| u64::from(v)).sum(),
            )),
            other => other
                .as_u32()
                .map(|v| (v, u64::from(v) * u64::from(blocks))),
        }
    }

    /// Look up a field by its full key in O(1), e.g. `qwen3.rope.freq_base`.
    #[inline]
    pub(crate) fn field(&self, key: &str) -> Option<&Value> {
        self.field_index.get(key).map(|&idx| &self.fields[idx].1)
    }

    pub(crate) fn field_u32(&self, key: &str) -> Option<u32> {
        self.field(key).and_then(Value::as_u32)
    }

    pub(crate) fn field_f32(&self, key: &str) -> Option<f32> {
        match self.field(key)? {
            Value::Float(v) => Some(*v as f32),
            Value::Uint(v) => Some(*v as f32),
            Value::Int(v) => Some(*v as f32),
            _ => None,
        }
    }

    /// A small u32 array field by full key, e.g. `qwen35moe.rope.dimension_sections`.
    pub(crate) fn field_u32_arr(&self, key: &str) -> Option<&[u32]> {
        match self.field(key)? {
            Value::U32Array(v) => Some(v),
            _ => None,
        }
    }

    pub(crate) fn scores(&self) -> Option<&[f32]> {
        match self.field("tokenizer.ggml.scores")? {
            Value::Scores(values) => Some(values),
            _ => None,
        }
    }

    /// A string field by full key, e.g. `tokenizer.chat_template`.
    pub(crate) fn field_str(&self, key: &str) -> Option<&str> {
        match self.field(key)? {
            Value::Str(v) => Some(v),
            _ => None,
        }
    }

    /// Every header field, in file order, for callers that census a file
    /// instead of reading a known model shape (mmproj/clip files).
    pub(crate) fn fields(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.fields.iter().map(|(k, v)| (k.as_str(), v))
    }
}

/// Whether the header's reader is going to tokenise anything.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Vocabulary {
    Keep,
    /// Step over the per-token arrays: a planner or a census asks for sizes
    /// and names, and those are hundreds of thousands of strings.
    Skip,
}

pub(crate) fn parse(r: &mut (impl Read + Seek), vocabulary: Vocabulary) -> Result<Header> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)
        .map_err(|e| GgufError::io_ctx("reading GGUF magic", e))?;
    if &magic != MAGIC {
        return Err(GgufError::InvalidMagic);
    }

    let version = read_u32(r)?;
    if version < 2 {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = read_u64(r)?;
    let kv_count = read_u64(r)?;

    let mut arch: Option<String> = None;
    let mut alignment = DEFAULT_ALIGNMENT;
    let cap = kv_count.min(4096) as usize;
    let mut fields: Vec<(String, Value)> = Vec::with_capacity(cap);
    let mut field_index: std::collections::HashMap<String, usize> =
        std::collections::HashMap::with_capacity(cap);
    let mut tokens: Option<Vec<String>> = None;
    let mut merges: Option<Vec<String>> = None;

    for i in 0..kv_count {
        let key = read_string(r).map_err(|e| e.with_context(format!("reading key {i}")))?;
        // Avoid materialising scores that byte-level BPE has no use for.
        // Metadata order is arbitrary, so keep the array if model is still unknown.
        let unwanted = match key.as_str() {
            "tokenizer.ggml.tokens" | "tokenizer.ggml.merges" | "tokenizer.ggml.token_type" => {
                vocabulary == Vocabulary::Skip
            }
            "tokenizer.ggml.scores" => {
                vocabulary == Vocabulary::Skip
                    || field_index.get("tokenizer.ggml.model").is_some_and(
                        |i| matches!(&fields[*i].1, Value::Str(model) if model != "llama"),
                    )
            }
            _ => false,
        };
        let key_to_keep = if unwanted { "" } else { &key };
        let value = read_value(r, key_to_keep)
            .map_err(|e| e.with_context(format!("reading value for {key:?}")))?;
        if let Value::StrArray(items) = value {
            if key == "tokenizer.ggml.tokens" {
                tokens = Some(items);
            } else {
                merges = Some(items);
            }
            continue;
        }
        if key == "general.architecture" {
            if let Value::Str(s) = &value {
                arch = Some(s.clone());
            }
        }
        if key == "general.alignment" {
            if let Value::Uint(v) = &value {
                if *v > 0 {
                    alignment = *v;
                }
            }
        }
        let idx = fields.len();
        field_index.insert(key.clone(), idx);
        fields.push((key, value));
    }

    // Later parts of a multi-file split carry no metadata kv at all; the
    // first part's architecture is the one callers see.
    let architecture = arch.unwrap_or_default();

    let mut tensors = Vec::with_capacity(tensor_count.min(1 << 20) as usize);
    for i in 0..tensor_count {
        let name =
            read_string(r).map_err(|e| e.with_context(format!("reading tensor name {i}")))?;
        let n_dims = read_u32(r)?;
        if n_dims > 4 {
            return Err(GgufError::Tensor {
                name,
                detail: format!("claims {n_dims} dimensions; GGUF allows at most 4"),
            });
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(read_u64(r)?);
        }
        let type_id = read_u32(r)?;
        let offset = read_u64(r)?;
        tensors.push(TensorInfo {
            name,
            dims,
            ggml_type: GgmlType::from_id(type_id),
            offset,
            part: 0,
        });
    }

    // The data section starts at the next aligned position after the header.
    if alignment == 0 {
        return Err(GgufError::Format("invalid GGUF alignment 0".to_string()));
    }
    let here = r.stream_position()?;
    let data_offset = here
        .div_ceil(alignment)
        .checked_mul(alignment)
        .ok_or_else(|| GgufError::Format("GGUF data_offset alignment overflow".to_string()))?;

    Ok(Header {
        architecture,
        tensors,
        data_offset,
        tokens,
        merges,
        fields,
        field_index,
    })
}

/// Open one GGUF file and parse its header without the vocabulary. Shared by
/// the planner view and the mmproj census, so the format is read in exactly one
/// place.
pub(crate) fn parse_file(path: &Path) -> Result<Header> {
    let file = File::open(path)
        .map_err(|e| GgufError::io_ctx(format!("opening {}", path.display()), e))?;
    let mut r = BufReader::new(file);
    parse(&mut r, Vocabulary::Skip)
        .map_err(|e| e.with_context(format!("parsing {}", path.display())))
}

/// Read the planner's view of a model. Only the header is touched.
pub fn read(path: &Path) -> Result<GgufInfo> {
    let header = parse_file(path)?;
    let file_bytes = std::fs::metadata(path)?.len();

    let block_count = header
        .get_u32("block_count")
        .ok_or_else(|| GgufError::MissingField(format!("{}.block_count", header.architecture)))?;
    let embedding_length = header.get_u32("embedding_length").ok_or_else(|| {
        GgufError::MissingField(format!("{}.embedding_length", header.architecture))
    })?;
    let heads = header
        .get_u32_blocks("attention.head_count", block_count)
        .unwrap_or((0, 0));
    let head_count = heads.0;
    let (head_count_kv, head_count_kv_total) = header
        .get_u32_blocks("attention.head_count_kv", block_count)
        .unwrap_or(heads);

    // Most models omit key_length/value_length and imply embedding / heads.
    let implied = embedding_length.checked_div(head_count).unwrap_or(0);
    let key_length = header.get_u32("attention.key_length").unwrap_or(implied);
    let value_length = header.get_u32("attention.value_length").unwrap_or(implied);

    let expert_count = header.get_u32("expert_count").unwrap_or(0);
    // Per block on models with a different top-k per layer; the widest
    // routing is the one that bounds the weights a token reads.
    let expert_used_count = header
        .get_u32_blocks("expert_used_count", block_count)
        .map_or(0, |v| v.0);

    // Parameters and the expert share both come from the tensor shapes.
    // llama.cpp names the fused expert weights `..._exps.weight`; the router
    // itself (`ffn_gate_inp`) is tiny and runs for every token, so it is
    // deliberately not counted as expert weight.
    let mut total: u128 = 0;
    let mut expert: u128 = 0;
    for t in &header.tensors {
        total += t.elements() as u128;
        if t.name.contains("_exps") {
            expert += t.elements() as u128;
        }
    }
    let expert_element_fraction = if total > 0 {
        expert as f64 / total as f64
    } else {
        0.0
    };

    Ok(GgufInfo {
        architecture: header.architecture,
        block_count,
        embedding_length,
        head_count_kv,
        head_count_kv_total,
        key_length,
        value_length,
        file_bytes,
        param_count: u64::try_from(total).unwrap_or(u64::MAX),
        expert_count,
        expert_used_count,
        expert_element_fraction,
    })
}

const MAX_ARRAY_DEPTH: usize = 32;

fn read_value(r: &mut (impl Read + Seek), key: &str) -> Result<Value> {
    let kind = read_u32(r)?;
    Ok(match kind {
        0 => Value::Uint(read_exact_n::<1>(r)?[0] as u64),
        1 => Value::Int(read_exact_n::<1>(r)?[0] as i8 as i64),
        2 => Value::Uint(u16::from_le_bytes(read_exact_n::<2>(r)?) as u64),
        3 => Value::Int(i16::from_le_bytes(read_exact_n::<2>(r)?) as i64),
        4 => Value::Uint(read_u32(r)? as u64),
        5 => Value::Int(i32::from_le_bytes(read_exact_n::<4>(r)?) as i64),
        6 => Value::Float(f32::from_le_bytes(read_exact_n::<4>(r)?) as f64),
        7 => Value::Int(read_exact_n::<1>(r)?[0] as i64),
        8 => Value::Str(read_string(r)?),
        9 if matches!(key, "tokenizer.ggml.tokens" | "tokenizer.ggml.merges") => {
            let elem_type = read_u32(r)?;
            if elem_type != 8 {
                return Err(GgufError::Format(format!(
                    "expected a string array, found element type {elem_type}"
                )));
            }
            let len = read_u64(r)?;
            if len > 4 << 20 {
                return Err(GgufError::Format(format!(
                    "implausible vocabulary size {len}"
                )));
            }
            // The count is untrusted: grow past a modest initial capacity.
            let mut items = Vec::with_capacity(len.min(65536) as usize);
            for _ in 0..len {
                items.push(read_string(r)?);
            }
            Value::StrArray(items)
        }
        9 => {
            let elem_type = read_u32(r)?;
            let len = read_u64(r)?;
            if key == "tokenizer.ggml.scores" && elem_type == 6 && len <= 4 << 20 {
                let mut items = Vec::with_capacity(len.min(65536) as usize);
                for _ in 0..len {
                    items.push(f32::from_le_bytes(read_exact_n::<4>(r)?));
                }
                return Ok(Value::Scores(items));
            }
            if (elem_type == 4 && len <= 1024)
                || (key == "tokenizer.ggml.token_type"
                    && matches!(elem_type, 4 | 5)
                    && len <= 4 << 20)
            {
                let mut items = Vec::with_capacity(len.min(65536) as usize);
                for _ in 0..len {
                    items.push(read_u32(r)?);
                }
                return Ok(Value::U32Array(items));
            }
            // gguf-py writes a list of Python ints as INT32, which is how the
            // per-block hyperparameters of hybrid models arrive (Nemotron-H's
            // head counts and FFN widths). A negative entry is not one of
            // those, so such an array stays unread.
            if elem_type == 5 && len <= 1024 {
                let mut items = Vec::with_capacity(len as usize);
                let mut unsigned = true;
                for _ in 0..len {
                    let v = i32::from_le_bytes(read_exact_n::<4>(r)?);
                    unsigned &= v >= 0;
                    items.push(v as u32);
                }
                return Ok(if unsigned {
                    Value::U32Array(items)
                } else {
                    Value::Skipped
                });
            }
            skip_array_body(r, elem_type, len, 0)?;
            Value::Skipped
        }
        10 => Value::Uint(read_u64(r)?),
        11 => Value::Int(i64::from_le_bytes(read_exact_n::<8>(r)?)),
        12 => Value::Float(f64::from_le_bytes(read_exact_n::<8>(r)?)),
        other => {
            return Err(GgufError::Format(format!(
                "unknown GGUF value type {other}"
            )))
        }
    })
}

/// Advance past an array without allocating it, guarding nested array depth.
fn skip_array(r: &mut (impl Read + Seek), depth: usize) -> Result<()> {
    if depth >= MAX_ARRAY_DEPTH {
        return Err(GgufError::Format(format!(
            "GGUF nested array depth exceeded limit ({MAX_ARRAY_DEPTH})"
        )));
    }
    let elem_type = read_u32(r)?;
    let len = read_u64(r)?;
    skip_array_body(r, elem_type, len, depth)
}

fn skip_array_body(
    r: &mut (impl Read + Seek),
    elem_type: u32,
    len: u64,
    depth: usize,
) -> Result<()> {
    // Fixed-width elements can be skipped with a single seek. A relative one:
    // `seek` empties a `BufReader`, which would refill for every string.
    let width = match elem_type {
        0 | 1 | 7 => Some(1u64),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    };
    match width {
        Some(w) => {
            let skip_bytes = len
                .checked_mul(w)
                .and_then(|b| i64::try_from(b).ok())
                .ok_or_else(|| GgufError::Format("GGUF array skip size overflow".to_string()))?;
            r.seek_relative(skip_bytes)?;
        }
        None if elem_type == 8 => {
            // Strings are length-prefixed, so each must be stepped over in turn.
            for _ in 0..len {
                let n = read_u64(r)?;
                let skip_bytes = i64::try_from(n)
                    .map_err(|_| GgufError::Format("GGUF string skip size overflow".to_string()))?;
                r.seek_relative(skip_bytes)?;
            }
        }
        None if elem_type == 9 => {
            for _ in 0..len {
                skip_array(r, depth + 1)?;
            }
        }
        None => {
            return Err(GgufError::Format(format!(
                "unknown GGUF array element type {elem_type}"
            )))
        }
    }
    Ok(())
}

fn read_string(r: &mut impl Read) -> Result<String> {
    let len = read_u64(r)?;
    if len > 1 << 20 {
        return Err(GgufError::Format(format!(
            "implausible GGUF string length {len}"
        )));
    }
    // Grow while reading so a lying length cannot force a large allocation.
    let mut buf = Vec::with_capacity(len.min(4096) as usize);
    r.by_ref().take(len).read_to_end(&mut buf)?;
    if buf.len() as u64 != len {
        return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into());
    }
    Ok(String::from_utf8(buf)
        .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    Ok(u32::from_le_bytes(read_exact_n::<4>(r)?))
}

fn read_u64(r: &mut impl Read) -> Result<u64> {
    Ok(u64::from_le_bytes(read_exact_n::<8>(r)?))
}

fn read_exact_n<const N: usize>(r: &mut impl Read) -> Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a GGUF header byte by byte so the parser is checked against the
    /// spec rather than against itself.
    struct Builder {
        kvs: Vec<u8>,
        count: u64,
    }

    impl Builder {
        fn new() -> Self {
            Self {
                kvs: Vec::new(),
                count: 0,
            }
        }

        fn key(&mut self, k: &str) {
            self.kvs.extend_from_slice(&(k.len() as u64).to_le_bytes());
            self.kvs.extend_from_slice(k.as_bytes());
        }

        fn string(mut self, k: &str, v: &str) -> Self {
            self.key(k);
            self.kvs.extend_from_slice(&8u32.to_le_bytes());
            self.kvs.extend_from_slice(&(v.len() as u64).to_le_bytes());
            self.kvs.extend_from_slice(v.as_bytes());
            self.count += 1;
            self
        }

        fn u32(mut self, k: &str, v: u32) -> Self {
            self.key(k);
            self.kvs.extend_from_slice(&4u32.to_le_bytes());
            self.kvs.extend_from_slice(&v.to_le_bytes());
            self.count += 1;
            self
        }

        /// A vocabulary-shaped array of strings, which the parser must step
        /// over without reading into memory.
        fn string_array(mut self, k: &str, items: &[&str]) -> Self {
            self.key(k);
            self.kvs.extend_from_slice(&9u32.to_le_bytes());
            self.kvs.extend_from_slice(&8u32.to_le_bytes()); // element type: string
            self.kvs
                .extend_from_slice(&(items.len() as u64).to_le_bytes());
            for s in items {
                self.kvs.extend_from_slice(&(s.len() as u64).to_le_bytes());
                self.kvs.extend_from_slice(s.as_bytes());
            }
            self.count += 1;
            self
        }

        fn u32_array(mut self, k: &str, items: &[u32]) -> Self {
            self.key(k);
            self.kvs.extend_from_slice(&9u32.to_le_bytes());
            self.kvs.extend_from_slice(&4u32.to_le_bytes());
            self.kvs
                .extend_from_slice(&(items.len() as u64).to_le_bytes());
            for v in items {
                self.kvs.extend_from_slice(&v.to_le_bytes());
            }
            self.count += 1;
            self
        }

        /// A list of ints as gguf-py writes it: element type INT32.
        fn i32_array(mut self, k: &str, items: &[i32]) -> Self {
            self.key(k);
            self.kvs.extend_from_slice(&9u32.to_le_bytes());
            self.kvs.extend_from_slice(&5u32.to_le_bytes());
            self.kvs
                .extend_from_slice(&(items.len() as u64).to_le_bytes());
            for v in items {
                self.kvs.extend_from_slice(&v.to_le_bytes());
            }
            self.count += 1;
            self
        }

        fn finish(self) -> Vec<u8> {
            self.finish_with_tensors(&[])
        }

        /// `tensors` is a list of (name, element count).
        fn finish_with_tensors(self, tensors: &[(&str, u64)]) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(MAGIC);
            out.extend_from_slice(&3u32.to_le_bytes()); // version
            out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            out.extend_from_slice(&self.count.to_le_bytes());
            out.extend_from_slice(&self.kvs);
            for (name, elements) in tensors {
                out.extend_from_slice(&(name.len() as u64).to_le_bytes());
                out.extend_from_slice(name.as_bytes());
                out.extend_from_slice(&1u32.to_le_bytes()); // n_dims
                out.extend_from_slice(&elements.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes()); // type
                out.extend_from_slice(&0u64.to_le_bytes()); // offset
            }
            out
        }
    }

    fn write_temp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("allpaka-test-{name}.gguf"));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn qwen_like() -> Builder {
        Builder::new()
            .string("general.architecture", "qwen3")
            .string_array("tokenizer.ggml.tokens", &["hello", "world", "<|im_start|>"])
            .u32("qwen3.block_count", 64)
            .u32("qwen3.embedding_length", 5120)
            .u32("qwen3.attention.head_count", 40)
            .u32("qwen3.attention.head_count_kv", 8)
            .u32_array("qwen3.some.list", &[1, 2, 3, 4])
    }

    #[test]
    fn reads_architecture_fields_past_skipped_arrays() {
        let path = write_temp("basic", &qwen_like().finish());
        let info = read(&path).unwrap();
        assert_eq!(info.architecture, "qwen3");
        assert_eq!(info.block_count, 64);
        assert_eq!(info.embedding_length, 5120);
        assert_eq!(info.head_count_kv, 8);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn head_dim_is_implied_when_key_length_is_absent() {
        let path = write_temp("implied", &qwen_like().finish());
        let info = read(&path).unwrap();
        assert_eq!(info.key_length, 5120 / 40);
        assert_eq!(info.value_length, 128);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn explicit_key_length_wins_over_the_implied_one() {
        let path = write_temp(
            "explicit",
            &qwen_like().u32("qwen3.attention.key_length", 256).finish(),
        );
        let info = read(&path).unwrap();
        assert_eq!(info.key_length, 256);
        assert_eq!(info.value_length, 128); // still implied
        std::fs::remove_file(path).ok();
    }

    /// A hybrid writes its head counts per block, zero where the block has
    /// no attention: the planner sees the real head count and a cache sized
    /// by the attention blocks alone.
    #[test]
    fn per_block_head_counts_size_the_cache_by_the_attention_blocks() {
        let bytes = Builder::new()
            .string("general.architecture", "nemotron_h")
            .u32("nemotron_h.block_count", 8)
            .u32("nemotron_h.embedding_length", 4096)
            .i32_array(
                "nemotron_h.attention.head_count",
                &[0, 0, 32, 0, 0, 0, 32, 0],
            )
            .i32_array(
                "nemotron_h.attention.head_count_kv",
                &[0, 0, 8, 0, 0, 0, 8, 0],
            )
            .u32("nemotron_h.attention.key_length", 128)
            .u32("nemotron_h.attention.value_length", 128)
            .i32_array("nemotron_h.expert_used_count", &[0, 6, 0, 4, 0, 6, 0, 2])
            .i32_array("nemotron_h.some.signed", &[1, -2])
            .finish();
        let path = write_temp("per-block", &bytes);
        let info = read(&path).unwrap();
        assert_eq!(info.head_count_kv, 8);
        assert_eq!(info.head_count_kv_total, 16);
        assert_eq!(info.expert_used_count, 6);
        // 16 kv heads over 8 blocks: 2 per block on average.
        assert_eq!(info.kv_bytes_per_token_per_layer(2), 2 * 256 * 2);
        std::fs::remove_file(path).ok();

        let header = parse(&mut std::io::Cursor::new(&bytes), Vocabulary::Keep).unwrap();
        assert_eq!(
            header.field_u32_arr("nemotron_h.attention.head_count_kv"),
            Some(&[0, 0, 8, 0, 0, 0, 8, 0][..])
        );
        assert!(header.field_u32_arr("nemotron_h.some.signed").is_none());
    }

    #[test]
    fn grouped_query_attention_shrinks_the_kv_cache() {
        let path = write_temp("gqa", &qwen_like().finish());
        let info = read(&path).unwrap();
        // 8 kv heads x (128 + 128) dims x 2 bytes
        assert_eq!(info.kv_bytes_per_token_per_layer(2), 8 * 256 * 2);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn file_size_is_reported_as_the_weight_footprint() {
        let bytes = qwen_like().finish();
        let path = write_temp("size", &bytes);
        let info = read(&path).unwrap();
        assert_eq!(info.file_bytes, bytes.len() as u64);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn a_dense_model_reads_all_of_its_weights() {
        let path = write_temp("dense", &qwen_like().finish());
        let info = read(&path).unwrap();
        assert_eq!(info.expert_count, 0);
        assert_eq!(info.active_weight_fraction(), 1.0);
        std::fs::remove_file(path).ok();
    }

    /// The measurement that matters for MoE: how much of the file is expert
    /// weight, taken from the tensor shapes rather than assumed.
    #[test]
    fn a_mixture_of_experts_reads_only_the_routed_share() {
        // 90% of elements in experts, 8 experts, 2 used per token.
        let bytes = qwen_like()
            .u32("qwen3.expert_count", 8)
            .u32("qwen3.expert_used_count", 2)
            .finish_with_tensors(&[
                ("blk.0.ffn_gate_exps.weight", 900),
                ("blk.0.attn_q.weight", 100),
            ]);
        let path = write_temp("moe", &bytes);
        let info = read(&path).unwrap();
        assert_eq!(info.expert_count, 8);
        assert_eq!(info.expert_used_count, 2);
        assert!((info.expert_element_fraction - 0.9).abs() < 1e-9);
        // 0.1 dense + 0.9 * (2/8) = 0.325
        assert!(
            (info.active_weight_fraction() - 0.325).abs() < 1e-9,
            "{}",
            info.active_weight_fraction()
        );
        std::fs::remove_file(path).ok();
    }

    /// The router itself runs for every token, so it is not expert weight.
    #[test]
    fn the_router_is_not_counted_as_expert_weight() {
        let bytes = qwen_like()
            .u32("qwen3.expert_count", 8)
            .u32("qwen3.expert_used_count", 2)
            .finish_with_tensors(&[
                ("blk.0.ffn_gate_exps.weight", 800),
                ("blk.0.ffn_gate_inp.weight", 200),
            ]);
        let path = write_temp("router", &bytes);
        let info = read(&path).unwrap();
        assert!((info.expert_element_fraction - 0.8).abs() < 1e-9);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn using_every_expert_is_the_same_as_being_dense() {
        let bytes = qwen_like()
            .u32("qwen3.expert_count", 8)
            .u32("qwen3.expert_used_count", 8)
            .finish_with_tensors(&[("blk.0.ffn_gate_exps.weight", 1000)]);
        let path = write_temp("allexperts", &bytes);
        assert_eq!(read(&path).unwrap().active_weight_fraction(), 1.0);
        std::fs::remove_file(path).ok();
    }

    /// Parameters come from the tensor shapes, dense models included.
    #[test]
    fn parameter_count_is_the_sum_of_tensor_elements() {
        let bytes = qwen_like()
            .finish_with_tensors(&[("blk.0.attn_q.weight", 700), ("blk.0.ffn_up.weight", 300)]);
        let path = write_temp("params", &bytes);
        assert_eq!(read(&path).unwrap().param_count, 1000);
        std::fs::remove_file(path).ok();
    }

    /// Without the vocabulary every other field and the tensor table read the
    /// same, also when the skipped arrays outgrow the read buffer.
    #[test]
    fn a_header_without_its_vocabulary_is_otherwise_the_same() {
        let long: Vec<String> = (0..5000).map(|i| format!("piece number {i}")).collect();
        let long: Vec<&str> = long.iter().map(String::as_str).collect();
        let bytes = qwen_like()
            .string("tokenizer.ggml.model", "llama")
            .string_array("tokenizer.ggml.merges", &long)
            .i32_array("tokenizer.ggml.token_type", &[1; 5000])
            .u32("tokenizer.ggml.bos_token_id", 7)
            .finish_with_tensors(&[("blk.0.attn_q.weight", 700)]);
        let header = |vocabulary| {
            let mut reader = BufReader::with_capacity(64, std::io::Cursor::new(&bytes));
            parse(&mut reader, vocabulary).unwrap()
        };
        let (full, brief) = (header(Vocabulary::Keep), header(Vocabulary::Skip));
        assert_eq!(full.merges.as_ref().map(Vec::len), Some(5000));
        assert!(full.field_u32_arr("tokenizer.ggml.token_type").is_some());
        assert!(brief.tokens.is_none() && brief.merges.is_none());
        assert!(brief.field_u32_arr("tokenizer.ggml.token_type").is_none());
        for header in [&full, &brief] {
            assert_eq!(header.field_u32("qwen3.block_count"), Some(64));
            assert_eq!(header.field_u32("tokenizer.ggml.bos_token_id"), Some(7));
            assert_eq!(header.tensors[0].name, "blk.0.attn_q.weight");
            assert_eq!(header.data_offset, full.data_offset);
        }
    }

    #[test]
    fn a_non_gguf_file_is_rejected() {
        let path = write_temp("notgguf", b"this is a text file");
        assert!(read(&path).is_err());
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn a_model_without_block_count_is_rejected() {
        let bytes = Builder::new()
            .string("general.architecture", "qwen3")
            .finish();
        let path = write_temp("noblocks", &bytes);
        let err = read(&path).unwrap_err().to_string();
        assert!(format!("{err:#}").contains("block_count") || err.contains("block_count"));
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn deeply_nested_array_skip_fails_cleanly_instead_of_recursing_forever() {
        let mut raw = Vec::new();
        for _ in 0..(MAX_ARRAY_DEPTH + 2) {
            raw.extend_from_slice(&9u32.to_le_bytes()); // nested array
            raw.extend_from_slice(&1u64.to_le_bytes()); // length 1
        }
        raw.extend_from_slice(&4u32.to_le_bytes()); // u32 leaf
        raw.extend_from_slice(&0u64.to_le_bytes());
        let mut cursor = std::io::Cursor::new(raw);
        let err = skip_array(&mut cursor, 0).unwrap_err().to_string();
        assert!(err.contains("depth"), "unexpected error: {err}");
    }
}
