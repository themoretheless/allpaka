//! An MLX checkpoint, imported and run.
//!
//! The checkpoint is written here in MLX's own layout: safetensors with packed
//! codes, `scales` and `biases`, Hugging Face names, `config.json` and
//! `tokenizer.json`. The reference is the same checkpoint with its weights
//! spelled out as f32, so that what differs is the repacking alone.

use allpaka_gguf::GgufFile;
use allpaka_model::{model::Model, tokenizer::Tokenizer};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const GROUP: usize = 64;

struct Dir(PathBuf);
impl Dir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("allpaka-mlx-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

type Tensors = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

/// Codes, scales and biases of `mx.quantize`: the end of the range that is
/// larger in magnitude is hit exactly, and gives the scale its sign.
fn affine(values: &[f32], bits: usize) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let top = ((1u32 << bits) - 1) as f32;
    let mut codes = vec![0u8; values.len() * bits / 8];
    let (mut scales, mut biases) = (Vec::new(), Vec::new());
    for (g, x) in values.chunks_exact(GROUP).enumerate() {
        let low = x.iter().copied().fold(f32::MAX, f32::min);
        let high = x.iter().copied().fold(f32::MIN, f32::max);
        let mut scale = ((high - low) / top).max(1e-7);
        let mut edge = high;
        if low.abs() > high.abs() {
            edge = low;
        } else {
            scale = -scale;
        }
        let zero = (edge / scale).round();
        let bias = if zero == 0.0 { 0.0 } else { edge };
        if zero != 0.0 {
            scale = edge / zero;
        }
        for (i, v) in x.iter().enumerate() {
            let code = ((v - bias) / scale).round().clamp(0.0, top) as u32;
            for b in 0..bits {
                let at = (g * GROUP + i) * bits + b;
                codes[at / 8] |= ((code >> b & 1) as u8) << (at % 8);
            }
        }
        scales.push(scale);
        biases.push(bias);
    }
    (codes, scales, biases)
}

/// What the packed weights stand for.
fn spelled_out(values: &[f32], bits: usize) -> Vec<f32> {
    let (codes, scales, biases) = affine(values, bits);
    (0..values.len())
        .map(|i| {
            let code = (0..bits).fold(0u32, |c, b| {
                let at = i * bits + b;
                c | u32::from(codes[at / 8] >> (at % 8) & 1) << b
            });
            code as f32 * scales[i / GROUP] + biases[i / GROUP]
        })
        .collect()
}

fn le(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// `packed`: store matrices as MLX does; otherwise the same values as f32.
fn write_checkpoint(
    dir: &Path,
    config: &Value,
    tokenizer: &Value,
    tensors: &Tensors,
    bits: usize,
    packed: bool,
) {
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    let mut put = |name: String, kind: &str, shape: &[usize], bytes: Vec<u8>| {
        let at = data.len();
        data.extend(bytes);
        header.insert(
            name,
            json!({"dtype": kind, "shape": shape, "data_offsets": [at, data.len()]}),
        );
    };
    for (name, (shape, values)) in tensors {
        let cols = *shape.last().unwrap();
        if shape.len() == 1 {
            put(name.clone(), "F32", shape, le(values));
        } else if packed {
            let (codes, scales, biases) = affine(values, bits);
            let module = name.strip_suffix(".weight").unwrap();
            let mut words = shape.clone();
            *words.last_mut().unwrap() = cols * bits / 32;
            let mut groups = shape.clone();
            *groups.last_mut().unwrap() = cols / GROUP;
            put(name.clone(), "U32", &words, codes);
            put(format!("{module}.scales"), "F32", &groups, le(&scales));
            put(format!("{module}.biases"), "F32", &groups, le(&biases));
        } else {
            put(name.clone(), "F32", shape, le(&spelled_out(values, bits)));
        }
    }
    let mut header = Value::Object(header).to_string().into_bytes();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header);
    file.extend(data);
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    let mut config = config.clone();
    if packed {
        config["quantization"] = json!({"group_size": GROUP, "bits": bits});
    }
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
}

const QWEN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn tokenizer_json(pieces: &[String], kinds: &[u32], merges: &[String]) -> Value {
    let of = |kinds_wanted: &[u32]| {
        let wanted = kinds_wanted.to_vec();
        pieces
            .iter()
            .zip(kinds)
            .enumerate()
            .filter(move |(_, (_, k))| wanted.contains(k))
    };
    let vocab: serde_json::Map<String, Value> = of(&[1])
        .map(|(id, (p, _))| (p.clone(), json!(id)))
        .collect();
    let added: Vec<Value> = of(&[3, 4])
        .map(|(id, (p, k))| json!({"id": id, "content": p, "special": *k == 3}))
        .collect();
    json!({
        "added_tokens": added,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": QWEN}, "behavior": "Isolated"},
            {"type": "ByteLevel"}
        ]},
        "model": {"type": "BPE", "vocab": vocab, "merges": merges}
    })
}

/// Import `dir` and run `tokens` through it: the logits after the last one.
fn logits(dir: &Path, tokens: &[u32]) -> Vec<f32> {
    let gguf = dir.join("out.gguf");
    allpaka_mlx::import(dir, &gguf).unwrap();
    // A second import does not touch what the first one wrote.
    assert!(allpaka_mlx::import(dir, &gguf).is_err());
    let file = GgufFile::open(&gguf).unwrap();
    let model = Model::load(&file).unwrap();
    let mut session = model.new_session(tokens.len() + 8);
    model.forward_batch(tokens, &mut session).unwrap()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| -> f64 {
        x.iter()
            .zip(y)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum()
    };
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

fn random(seed: &mut u64) -> f32 {
    // A sum of uniforms: bell-shaped, like weights are.
    (0..4)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .sum::<f32>()
}

const EXPERTS: usize = 4;

/// Two layers of random weights; `moe` stacks experts as `switch_mlp` does.
fn tiny(kind: &str, moe: bool) -> (Value, Value, Tensors) {
    const HIDDEN: usize = 256;
    const HEADS: usize = 4;
    const FFN: usize = 512;
    let mut pieces = Tokenizer::byte_level_pieces();
    let mut kinds = vec![1; 256];
    for (piece, k) in [("ab", 1), ("<|im_end|>", 3), ("<think>", 4)] {
        pieces.push(piece.into());
        kinds.push(k);
    }
    // Rows past the tokenizer, as Qwen pads its embedding.
    let vocab = 264;
    let seed = &mut 7u64;
    let mut tensors = Tensors::new();
    let mut add = |name: &str, shape: &[usize], spread: f32| {
        let n = shape.iter().product();
        let values = (0..n).map(|_| random(seed) * spread).collect();
        tensors.insert(format!("model.{name}"), (shape.to_vec(), values));
    };
    add("embed_tokens.weight", &[vocab, HIDDEN], 1.0);
    for layer in 0..2 {
        let mut add =
            |name: &str, shape: &[usize]| add(&format!("layers.{layer}.{name}"), shape, 0.1);
        add("self_attn.q_proj.weight", &[HIDDEN, HIDDEN]);
        add("self_attn.k_proj.weight", &[HIDDEN / 2, HIDDEN]);
        add("self_attn.v_proj.weight", &[HIDDEN / 2, HIDDEN]);
        add("self_attn.o_proj.weight", &[HIDDEN, HIDDEN]);
        if moe {
            add("mlp.gate.weight", &[EXPERTS, HIDDEN]);
            add("mlp.switch_mlp.gate_proj.weight", &[EXPERTS, FFN, HIDDEN]);
            add("mlp.switch_mlp.up_proj.weight", &[EXPERTS, FFN, HIDDEN]);
            add("mlp.switch_mlp.down_proj.weight", &[EXPERTS, HIDDEN, FFN]);
        } else {
            add("mlp.gate_proj.weight", &[FFN, HIDDEN]);
            add("mlp.up_proj.weight", &[FFN, HIDDEN]);
            add("mlp.down_proj.weight", &[HIDDEN, FFN]);
        }
    }
    let mut norms = vec![("model.norm.weight".to_string(), HIDDEN)];
    for layer in 0..2 {
        for name in ["input_layernorm", "post_attention_layernorm"] {
            norms.push((format!("model.layers.{layer}.{name}.weight"), HIDDEN));
        }
        if moe {
            for name in ["q_norm", "k_norm"] {
                norms.push((
                    format!("model.layers.{layer}.self_attn.{name}.weight"),
                    HIDDEN / HEADS,
                ));
            }
        }
    }
    for (name, n) in norms {
        tensors.insert(name, (vec![n], vec![1.0; n]));
    }
    let config = json!({
        "model_type": kind, "hidden_size": HIDDEN, "num_hidden_layers": 2,
        "num_attention_heads": HEADS, "num_key_value_heads": HEADS / 2,
        "intermediate_size": FFN, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "max_position_embeddings": 512, "eos_token_id": [257],
        "num_experts": EXPERTS, "num_experts_per_tok": 2,
        "moe_intermediate_size": FFN, "norm_topk_prob": true
    });
    (
        config,
        tokenizer_json(&pieces, &kinds, &["a b".into()]),
        tensors,
    )
}

const PROMPT: [u32; 9] = [72, 101, 108, 108, 111, 32, 256, 10, 33];

#[test]
fn packed_weights_give_the_logits_of_the_values_they_stand_for() {
    for (kind, moe) in [("qwen2", false), ("llama", false), ("qwen3_moe", true)] {
        let (config, tokenizer, tensors) = tiny(kind, moe);
        for bits in [4, 8] {
            let run = |packed: bool| {
                let dir = Dir::new(&format!("{kind}-{bits}-{packed}"));
                write_checkpoint(&dir.0, &config, &tokenizer, &tensors, bits, packed);
                logits(&dir.0, &PROMPT)
            };
            let likeness = cosine(&run(false), &run(true));
            println!("{kind}, {bits} bits: cosine {likeness:.6}");
            assert!(likeness > 0.998, "{kind}, {bits} bits: cosine {likeness}");
        }
    }
}

/// `llama` rotates adjacent pairs and `qwen2` the halves of a head. Without
/// biases the two are otherwise the same graph, so the row order the import
/// gives a `llama` file must make their logits equal.
#[test]
fn a_llama_checkpoint_gets_the_row_order_its_architecture_rotates() {
    let run = |kind: &str| {
        let (config, tokenizer, tensors) = tiny(kind, false);
        let dir = Dir::new(&format!("order-{kind}"));
        write_checkpoint(&dir.0, &config, &tokenizer, &tensors, 8, false);
        logits(&dir.0, &PROMPT)
    };
    let (qwen, llama) = (run("qwen2"), run("llama"));
    for (i, (a, b)) in qwen.iter().zip(&llama).enumerate() {
        assert!((a - b).abs() < 1e-3, "logit {i}: {a} and {b}");
    }
}

/// The layer-by-layer decode a pipeline stage runs, and every session falls
/// back to when the whole-token pass declines. Its fused attention block takes
/// no q/k/v biases and once dropped Qwen2's in silence. It needs heads of 64,
/// which the smaller fixtures of `qwen2_attn_bias.rs` do not have.
#[test]
fn a_stage_decodes_with_the_projection_biases() {
    let (config, tokenizer, mut tensors) = tiny("qwen2", false);
    for layer in 0..2 {
        for (part, n) in [("q", 256), ("k", 128), ("v", 128)] {
            tensors.insert(
                format!("model.layers.{layer}.self_attn.{part}_proj.bias"),
                (vec![n], (0..n).map(|i| (i % 7) as f32 - 3.0).collect()),
            );
        }
    }
    let dir = Dir::new("stage");
    write_checkpoint(&dir.0, &config, &tokenizer, &tensors, 8, true);
    let gguf = dir.0.join("out.gguf");
    allpaka_mlx::import(&dir.0, &gguf).unwrap();
    let file = GgufFile::open(&gguf).unwrap();
    let model = Model::load(&file).unwrap();
    let layers = model.config.n_layers as usize;
    let (mut whole, mut staged) = (model.new_session(16), model.new_session(16));
    for token in PROMPT {
        let a = model.forward(token, &mut whole).unwrap();
        let hidden = model.embed_token(token).unwrap();
        let hidden = model
            .forward_layers(&hidden, &mut staged, 0, layers)
            .unwrap();
        let b = model.finish_hidden(&hidden).unwrap();
        let likeness = cosine(&a, &b);
        assert!(likeness > 0.9999, "token {token}: cosine {likeness}");
    }
}

#[test]
fn the_tokenizer_comes_along() {
    let (config, tokenizer, tensors) = tiny("qwen2", false);
    let dir = Dir::new("tokenizer");
    write_checkpoint(&dir.0, &config, &tokenizer, &tensors, 4, true);
    let gguf = dir.0.join("out.gguf");
    let done = allpaka_mlx::import(&dir.0, &gguf).unwrap();
    assert_eq!(done.architecture, "qwen2");
    let t = Tokenizer::from_gguf(&GgufFile::open(&gguf).unwrap()).unwrap();
    assert_eq!(t.encode("ab<think>1").unwrap(), [256, 258, u32::from(b'1')]);
    assert_eq!(t.encode("<|im_end|>").unwrap().len(), 10);
    assert_eq!(t.eos, Some(257));
}

/// A real model through the same road: `ALLPAKA_MLX_SOURCE` names a Qwen2 or
/// Qwen3 GGUF, whose weights are quantised the MLX way, packed and imported.
///
/// ```sh
/// ALLPAKA_MLX_SOURCE=qwen2.5-0.5b.gguf cargo test -p allpaka-model --release \
///     --test mlx_import -- --ignored --nocapture
/// ```
#[test]
#[ignore = "needs a model file and several times its size on disk"]
fn a_real_model_survives_the_import() {
    let source = std::env::var("ALLPAKA_MLX_SOURCE").expect("ALLPAKA_MLX_SOURCE");
    let file = GgufFile::open(Path::new(&source)).unwrap();
    let arch = file.architecture().to_owned();
    let u32_of = |key: &str| file.meta_u32(&format!("{arch}.{key}"));
    let f32_of = |key: &str| file.meta_f32(&format!("{arch}.{key}"));
    let config = json!({
        "model_type": arch, "hidden_size": u32_of("embedding_length"),
        "num_hidden_layers": u32_of("block_count"),
        "num_attention_heads": u32_of("attention.head_count"),
        "num_key_value_heads": u32_of("attention.head_count_kv"),
        "head_dim": u32_of("attention.key_length"),
        "intermediate_size": u32_of("feed_forward_length"),
        "max_position_embeddings": u32_of("context_length"),
        "rms_norm_eps": f32_of("attention.layer_norm_rms_epsilon"),
        "rope_theta": f32_of("rope.freq_base"),
        "eos_token_id": file.meta_u32("tokenizer.ggml.eos_token_id")
    });
    let mut tensors = Tensors::new();
    for t in file.tensors() {
        let name = t.name.clone();
        let name = match name.as_str() {
            "token_embd.weight" => "model.embed_tokens.weight".into(),
            "output_norm.weight" => "model.norm.weight".into(),
            "output.weight" => "lm_head.weight".into(),
            _ => {
                let mut parts = name.split('.').skip(1);
                let (layer, part, suffix) = (
                    parts.next().unwrap(),
                    parts.next().unwrap(),
                    parts.next().unwrap(),
                );
                let part = match part {
                    "attn_norm" => "input_layernorm",
                    "ffn_norm" => "post_attention_layernorm",
                    "attn_q" => "self_attn.q_proj",
                    "attn_k" => "self_attn.k_proj",
                    "attn_v" => "self_attn.v_proj",
                    "attn_output" => "self_attn.o_proj",
                    "attn_q_norm" => "self_attn.q_norm",
                    "attn_k_norm" => "self_attn.k_norm",
                    "ffn_gate" => "mlp.gate_proj",
                    "ffn_up" => "mlp.up_proj",
                    "ffn_down" => "mlp.down_proj",
                    other => panic!("{other}"),
                };
                format!("model.layers.{layer}.{part}.{suffix}")
            }
        };
        let shape: Vec<usize> = t.dims.iter().rev().map(|&d| d as usize).collect();
        tensors.insert(name, (shape, file.dequant(t).unwrap()));
    }
    let tokenizer = tokenizer_json(
        file.vocab_tokens().unwrap(),
        file.meta_u32_arr("tokenizer.ggml.token_type").unwrap(),
        file.merges().unwrap(),
    );
    let original = Tokenizer::from_gguf(&file).unwrap();
    let text = "The capital of France is Paris. The capital of Italy is";
    let tokens = original.encode(text).unwrap();
    let model = Model::load(&file).unwrap();
    let mut session = model.new_session(64);
    let before = model.forward_batch(&tokens, &mut session).unwrap();
    let best = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32;
    println!("source: {:?}", original.decode(&[best(&before)]));
    for bits in [4, 8] {
        let run = |packed: bool| {
            let dir = Dir::new(&format!("real-{bits}-{packed}"));
            write_checkpoint(&dir.0, &config, &tokenizer, &tensors, bits, packed);
            let out = logits(&dir.0, &tokens);
            let imported = GgufFile::open(&dir.0.join("out.gguf")).unwrap();
            let t = Tokenizer::from_gguf(&imported).unwrap();
            for probe in [
                text,
                "  if x:\n\t\treturn 12  # ok",
                "<tool_call>{}</tool_call> don't",
            ] {
                assert_eq!(t.encode(probe).unwrap(), original.encode(probe).unwrap());
            }
            if packed {
                if let Ok(keep) = std::env::var("ALLPAKA_MLX_KEEP") {
                    std::fs::copy(dir.0.join("out.gguf"), format!("{keep}-{bits}bit.gguf"))
                        .unwrap();
                }
            }
            out
        };
        let (exact, packed) = (run(false), run(true));
        let most = exact
            .iter()
            .zip(&packed)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        println!(
            "{bits} bits: cosine {:.6}, largest logit difference {most:.3}, next {:?} and {:?}",
            cosine(&exact, &packed),
            original.decode(&[best(&exact)]),
            original.decode(&[best(&packed)])
        );
        assert_eq!(best(&exact), best(&packed));
        assert!(cosine(&exact, &packed) > 0.995);
    }
}
