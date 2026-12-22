//! Logit comparison against llama.cpp: the engine's acceptance test.
//!
//! The reference is a running `llama-server` with the same GGUF loaded. It
//! does the tokenisation too, so both sides are guaranteed to see the same
//! token ids and the comparison isolates exactly one thing: the forward pass.
//!
//! What "passing" means here: same argmax token, or a different one that the
//! reference itself rates within the tolerance of its own pick, and
//! log-probabilities of the reference's top tokens within a tolerance.
//! Bit-equality is not expected - llama.cpp keeps its KV cache in f16 and
//! orders its reductions differently - but disagreement beyond a few
//! centinats means a real bug, not noise.

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;

/// POST a JSON body over a fresh connection; plain HTTP/1.1, no keep-alive.
fn post(addr: &str, path: &str, body: &Value) -> Result<Value> {
    let mut stream = TcpStream::connect(addr)
        .with_context(|| format!("connecting to llama-server at {addr}"))?;
    let payload = body.to_string();
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(request.as_bytes())?;

    let mut response = Vec::new();
    stream.read_to_end(&mut response)?;
    let split_pos = response
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .with_context(|| format!("malformed HTTP response from {path}"))?;
    let head = String::from_utf8_lossy(&response[..split_pos]);
    let rest_bytes = &response[split_pos + 4..];
    let status = head.lines().next().unwrap_or("");
    if !status.contains("200") {
        let rest_preview = String::from_utf8_lossy(&rest_bytes[..rest_bytes.len().min(300)]);
        bail!("{path} returned {status}: {rest_preview}");
    }
    // With Connection: close the body is everything after the headers, but a
    // chunked response needs its framing stripped.
    let is_chunked = head.lines().skip(1).any(|line| {
        line.split_once(':').is_some_and(|(k, v)| {
            k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.trim().eq_ignore_ascii_case("chunked")
        })
    });
    let body_bytes = if is_chunked {
        crate::client::dechunk(rest_bytes)?
    } else {
        rest_bytes.to_vec()
    };
    serde_json::from_slice(&body_bytes).with_context(|| format!("parsing {path} response as JSON"))
}

/// Ask the server to tokenise the prompt, so both engines see identical ids.
fn tokenize(addr: &str, prompt: &str) -> Result<Vec<u32>> {
    let resp = post(
        addr,
        "/tokenize",
        &json!({ "content": prompt, "add_special": true }),
    )?;
    resp["tokens"]
        .as_array()
        .context("/tokenize returned no tokens array")?
        .iter()
        .map(|v| {
            // Some builds return plain ids, some return {id, piece} objects.
            v.as_u64()
                .or_else(|| v["id"].as_u64())
                .map(|t| t as u32)
                .context("unrecognised token entry")
        })
        .collect()
}

/// The reference's next-token distribution: (token id, logprob), best first.
fn reference_top(addr: &str, tokens: &[u32], n: usize) -> Result<Vec<(u32, f64)>> {
    let resp = post(
        addr,
        "/completion",
        &json!({
            "prompt": tokens,
            "n_predict": 1,
            "n_probs": n,
            "temperature": 0.0,
            "post_sampling_probs": false,
            // The server reuses its cached prefix by default, so each step
            // evaluates only the new token (its decode path);
            // ALLPAKA_VERIFY_NO_CACHE=1 recomputes the whole context as one
            // batch (its prefill path).
            "cache_prompt": std::env::var_os("ALLPAKA_VERIFY_NO_CACHE").is_none(),
        }),
    )?;
    // The shape has drifted across llama.cpp versions; walk the tree and
    // accept any array of {id/tok, logprob/prob} objects hanging off the
    // first generated position.
    let probs = resp["completion_probabilities"][0]["top_logprobs"]
        .as_array()
        .or_else(|| resp["completion_probabilities"][0]["probs"].as_array())
        .context("no completion_probabilities in /completion response")?;

    let mut out = Vec::with_capacity(probs.len());
    for p in probs {
        let id = p["id"]
            .as_u64()
            .or_else(|| p["tok"].as_u64())
            .context("prob entry has no id")? as u32;
        let lp = match (p["logprob"].as_f64(), p["prob"].as_f64()) {
            (Some(lp), _) => lp,
            (None, Some(pr)) if pr > 0.0 => pr.ln(),
            _ => bail!("prob entry has neither logprob nor prob"),
        };
        out.push((id, lp));
    }
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    Ok(out)
}

fn log_partition_and_argmax(logits: &[f32]) -> (f64, usize) {
    let mut max = f64::NEG_INFINITY;
    let mut argmax = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        let vf = v as f64;
        if vf.total_cmp(&max).is_gt() {
            max = vf;
            argmax = i;
        }
    }
    let sum: f64 = logits.iter().map(|&v| (v as f64 - max).exp()).sum();
    (max + sum.ln(), argmax)
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let (log_z, _) = log_partition_and_argmax(logits);
    logits.iter().map(|&v| v as f64 - log_z).collect()
}

/// How far below its own top pick the reference rates `pick`, by its
/// log-probs. Infinite when `pick` is outside the reference's list. A
/// different argmax is a near-tie, not a bug, while this stays within the
/// tolerance of the position.
fn reference_gap(theirs: &[(u32, f64)], pick: u32) -> f64 {
    let top = theirs.first().map_or(f64::INFINITY, |&(_, lp)| lp);
    theirs
        .iter()
        .find(|&&(id, _)| id == pick)
        .map_or(f64::INFINITY, |&(_, lp)| (top - lp).abs())
}

/// The decode-step tolerance. Dense models deeper than 32 layers get 0.9:
/// on Qwen3-32B llama.cpp's own decode and batch paths (same GPU, same
/// weights) disagree by up to 0.87 at a position, and allpaka's GPU path sits
/// inside that spread on three prompts
/// (docs/benchmarks/2026-11-14-verify-qwen3-32b-gpu-rtx5090.md). Otherwise
/// 1.6x the single-position tolerance.
fn decode_tolerance(config: &allpaka_model::config::Config, tolerance: f64, explicit: bool) -> f64 {
    if !explicit && config.moe.is_none() && config.n_layers > 32 {
        0.9
    } else {
        tolerance * 1.6
    }
}

pub fn run(
    model_path: &Path,
    addr: &str,
    prompt: &str,
    top: usize,
    tolerance: Option<f64>,
    decode: usize,
) -> Result<()> {
    // Offline mode: `--addr dump:1,2,3` skips llama-server entirely, runs the
    // forward on the given token ids and prints our own top tokens. Two runs
    // (ALLPAKA_NO_GPU=1 vs GPU) then compare engine paths against each other
    // without needing the reference server up.
    if let Some(ids) = addr.strip_prefix("dump:") {
        let tokens: Vec<u32> = ids
            .split(',')
            .map(|s| s.trim().parse().context("bad token id in dump: list"))
            .collect::<Result<_>>()?;
        let file = allpaka_gguf::GgufFile::open(model_path)?;
        let model = allpaka_model::Model::load(&file)?;
        let mut session = model.new_session(tokens.len() + 1);
        let logits = model.forward_batch(&tokens, &mut session)?;
        if std::env::var_os("ALLPAKA_PHASES").is_some() {
            let t = allpaka_model::profile::take();
            for (i, ns) in t.iter().enumerate() {
                eprintln!(
                    "  phase {}: {:.3} ms",
                    allpaka_model::profile::NAMES[i],
                    *ns as f64 / 1e6
                );
            }
        }
        let ours = log_softmax(&logits);
        let mut order: Vec<usize> = (0..ours.len()).collect();
        order.sort_by(|&a, &b| ours[b].total_cmp(&ours[a]));
        for &i in &order[..top.min(order.len())] {
            println!("{i} {:.4}", ours[i]);
        }
        return Ok(());
    }

    println!("reference: llama-server at {addr}");
    let tokens = tokenize(addr, prompt)?;
    println!("prompt tokenises to {} tokens: {tokens:?}", tokens.len());

    // Our side.
    let file = allpaka_gguf::GgufFile::open(model_path)?;
    let model = allpaka_model::Model::load(&file)?;

    // A MoE re-routes on numeric near-ties, so two correct implementations
    // legitimately drift further apart than two dense ones. llama.cpp's own
    // Metal and CPU backends disagree by up to ~0.45 on Qwen3-30B-A3B.
    // Deep dense models drift further too: on Qwen3-32B (64 layers) llama.cpp's
    // CPU and CUDA builds differ by up to 0.24 on the default prompt, where
    // Qwen2.5-7B (28 layers) stays within 0.15
    // (docs/benchmarks/matrix-cuda-rtx5090.md).
    let explicit = tolerance.is_some();
    let tolerance = tolerance.unwrap_or(if model.config.moe.is_some() {
        0.5
    } else if model.config.n_layers > 32 {
        // llama.cpp's own batch and token-by-token passes over a prompt
        // differ by up to 0.32 on Qwen3-32B
        // (docs/benchmarks/2026-11-14-verify-qwen3-32b-gpu-rtx5090.md).
        0.4
    } else {
        0.15
    });
    let mut session = model.new_session(tokens.len() + decode + 1);
    let t0 = std::time::Instant::now();
    let logits = model.forward_batch(&tokens, &mut session)?;
    println!(
        "our forward: {} tokens in {:.1} s (reference CPU path, speed is not the point)",
        tokens.len(),
        t0.elapsed().as_secs_f64()
    );
    let (log_z, our_argmax) = log_partition_and_argmax(&logits);

    // Reference side.
    let theirs = reference_top(addr, &tokens, top)?;
    let (ref_argmax, _) = *theirs.first().context("reference returned no tokens")?;

    println!(
        "\n{:>6}  {:>12}  {:>12}  {:>9}",
        "token", "llama.cpp", "allpaka", "diff"
    );
    let mut max_diff = 0f64;
    for &(id, ref_lp) in &theirs {
        let our_lp = logits
            .get(id as usize)
            .map_or(f64::NEG_INFINITY, |&v| v as f64 - log_z);
        let diff = (our_lp - ref_lp).abs();
        max_diff = max_diff.max(diff);
        println!("{id:>6}  {ref_lp:>12.4}  {our_lp:>12.4}  {diff:>9.4}");
    }

    println!();
    if our_argmax as u64 != ref_argmax as u64 {
        // The rule of a decode step and of `--replay`: a different pick is
        // drift only while the reference itself rates the two tokens within
        // the tolerance of each other.
        if reference_gap(&theirs, our_argmax as u32) > tolerance {
            bail!(
                "argmax disagrees: llama.cpp picks token {ref_argmax}, we pick {our_argmax}. \
                 That is a bug, not tolerance."
            );
        }
        println!(
            "near-tie argmax split (reference {ref_argmax}, ours {our_argmax}) - within tolerance"
        );
    } else {
        println!("argmax agrees: token {ref_argmax}");
    }
    println!(
        "max |log-prob diff| over the reference's top {}: {max_diff:.4}",
        theirs.len()
    );
    if max_diff > tolerance {
        bail!(
            "log-prob difference {max_diff:.4} exceeds the tolerance {tolerance}. \
             f16-vs-f32 KV noise sits well below this; suspect the forward pass."
        );
    }
    println!("prefill verdict: PASS (tolerance {tolerance})");

    // The decode phase: greedy steps through OUR single-token forward - the
    // fused GPU path that prefill never touches - with the emitted tokens
    // fed back to the reference as prompt extensions, so both sides always
    // score the identical context. This is the only end-to-end arbiter the
    // decode path has; the internal tests only compare our paths against
    // each other.
    // Decode steps drift more than a single prefill position, and the right
    // yardstick is llama.cpp against itself: its CPU and Metal backends,
    // measured at the same positions on Qwen3-30B-A3B, disagree by up to
    // 0.73 on exactly the steps where we read 0.70 - the spikes belong to
    // the positions (MoE re-routing on near-ties), not the implementation.
    // 1.6x the single-position tolerance covers that with the same margin.
    let decode_tolerance = decode_tolerance(&model.config, tolerance, explicit);
    let mut context = tokens.clone();
    let mut logits = logits;
    let mut worst = 0f64;
    for step in 0..decode {
        let (step_log_z, step_argmax) = log_partition_and_argmax(&logits);
        let our_argmax = step_argmax as u32;
        let theirs = reference_top(addr, &context, top)?;
        let (ref_argmax, _) = *theirs.first().context("reference returned nothing")?;

        let mut step_diff = 0f64;
        for &(id, ref_lp) in &theirs {
            let our_lp = logits
                .get(id as usize)
                .map_or(f64::NEG_INFINITY, |&v| v as f64 - step_log_z);
            step_diff = step_diff.max((our_lp - ref_lp).abs());
        }
        worst = worst.max(step_diff);
        println!(
            "  decode step {step}: max diff {step_diff:.4}, argmax ref {ref_argmax} ours {our_argmax}"
        );

        // A different argmax on a genuine near-tie is legitimate MoE drift;
        // a different argmax with a wide gap is a bug.
        if our_argmax != ref_argmax {
            if reference_gap(&theirs, our_argmax) > decode_tolerance {
                bail!(
                    "decode step {step}: argmax diverged beyond tolerance \
                     (reference {ref_argmax}, ours {our_argmax})"
                );
            }
            println!(
                "  decode step {step}: near-tie argmax split \
                 (reference {ref_argmax}, ours {our_argmax}) - within tolerance"
            );
        }
        if step_diff > decode_tolerance {
            bail!(
                "decode step {step}: log-prob difference {step_diff:.4} exceeds {decode_tolerance}"
            );
        }

        // Advance both sides with OUR pick.
        context.push(our_argmax);
        logits = model.forward(our_argmax, &mut session)?;
    }
    if decode > 0 {
        println!(
            "decode: {decode} greedy steps, max |log-prob diff| {worst:.4}: \
             PASS (tolerance {decode_tolerance})"
        );
    }
    println!("verdict: PASS (tolerance {tolerance})");
    Ok(())
}

/// `--record`: the reference alone. Tokenises the prompt, then walks the
/// reference's own greedy continuation for `decode` steps, keeping its top
/// log-probs at every position, and writes it all to `file`.
pub fn record(addr: &str, prompt: &str, top: usize, decode: usize, file: &Path) -> Result<()> {
    println!("reference: llama-server at {addr}");
    let tokens = tokenize(addr, prompt)?;
    let mut context = tokens.clone();
    let mut steps = Vec::with_capacity(decode + 1);
    for _ in 0..=decode {
        let theirs = reference_top(addr, &context, top)?;
        let (next, _) = *theirs.first().context("reference returned no tokens")?;
        steps.push(json!(theirs
            .iter()
            .map(|&(id, lp)| json!([id, lp]))
            .collect::<Vec<_>>()));
        context.push(next);
    }
    let record = json!({"prompt": prompt, "tokens": tokens, "steps": steps});
    std::fs::write(file, serde_json::to_vec_pretty(&record)?)?;
    println!(
        "recorded {} prompt tokens and {} positions to {}",
        tokens.len(),
        steps.len(),
        file.display()
    );
    Ok(())
}

/// `--replay`: our engine alone, on whatever path `Model::load` picks (the
/// GPU when it fits), fed the reference's tokens (teacher forcing): position
/// 0 is the prefill, then each decode step consumes the reference's greedy
/// pick, so both sides score identical contexts.
pub fn replay(model_path: &Path, file: &Path, tolerance: Option<f64>) -> Result<()> {
    let record: Value = serde_json::from_slice(&std::fs::read(file)?)
        .with_context(|| format!("reading {}", file.display()))?;
    let tokens: Vec<u32> = record["tokens"]
        .as_array()
        .context("record has no tokens")?
        .iter()
        .map(|v| v.as_u64().map(|t| t as u32).context("bad token"))
        .collect::<Result<_>>()?;
    let steps: Vec<Vec<(u32, f64)>> = record["steps"]
        .as_array()
        .context("record has no steps")?
        .iter()
        .map(|step| {
            step.as_array()
                .context("bad step")?
                .iter()
                .map(|pair| {
                    Ok((
                        pair[0].as_u64().context("bad id")? as u32,
                        pair[1].as_f64().context("bad logprob")?,
                    ))
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<_>>()?;
    let file_model = allpaka_gguf::GgufFile::open(model_path)?;
    let model = allpaka_model::Model::load(&file_model)?;
    let explicit = tolerance.is_some();
    let tolerance = tolerance.unwrap_or(if model.config.moe.is_some() {
        0.5
    } else if model.config.n_layers > 32 {
        // llama.cpp's own batch and token-by-token passes over a prompt
        // differ by up to 0.32 on Qwen3-32B
        // (docs/benchmarks/2026-11-14-verify-qwen3-32b-gpu-rtx5090.md).
        0.4
    } else {
        0.15
    });
    let decode_tolerance = decode_tolerance(&model.config, tolerance, explicit);
    println!(
        "replaying {} positions of {} on {}",
        steps.len(),
        file.display(),
        if allpaka_backend::gpu::is_attached() {
            "the GPU"
        } else {
            "the CPU"
        }
    );
    let mut session = model.new_session(tokens.len() + steps.len() + 1);
    // ALLPAKA_VERIFY_STEP_PROMPT=1 feeds the prompt one token at a time (the
    // decode path) instead of as one batch.
    let mut logits = if std::env::var_os("ALLPAKA_VERIFY_STEP_PROMPT").is_some() {
        let mut last = Vec::new();
        for &t in &tokens {
            last = model.forward(t, &mut session)?;
        }
        last
    } else {
        model.forward_batch(&tokens, &mut session)?
    };
    let mut worst = (0f64, 0f64);
    for (step, theirs) in steps.iter().enumerate() {
        let (log_z, ours) = log_partition_and_argmax(&logits);
        let (ref_argmax, _) = *theirs.first().context("empty step")?;
        let (mut diff, mut at) = (0f64, (0u32, 0f64, 0f64));
        for &(id, lp) in theirs {
            let our_lp = logits
                .get(id as usize)
                .map_or(f64::NEG_INFINITY, |&v| v as f64 - log_z);
            if (our_lp - lp).abs() > diff {
                diff = (our_lp - lp).abs();
                at = (id, lp, our_lp);
            }
        }
        let limit = if step == 0 {
            tolerance
        } else {
            decode_tolerance
        };
        println!(
            "  {} {step}: max diff {diff:.4} (token {} ref {:.3} ours {:.3}), argmax ref {ref_argmax} ours {ours}",
            if step == 0 { "prefill" } else { "decode step" },
            at.0,
            at.1,
            at.2
        );
        if ours as u32 != ref_argmax {
            if reference_gap(theirs, ours as u32) > limit {
                bail!("position {step}: argmax diverged beyond tolerance (reference {ref_argmax}, ours {ours})");
            }
            println!("    near-tie argmax split, within tolerance");
        }
        if diff > limit {
            bail!("position {step}: log-prob difference {diff:.4} exceeds {limit}");
        }
        if step == 0 {
            worst.0 = diff;
        } else {
            worst.1 = worst.1.max(diff);
        }
        if step + 1 < steps.len() {
            logits = model.forward(ref_argmax, &mut session)?;
        }
    }
    println!(
        "verdict: PASS (prefill {:.4} within {tolerance}, decode max {:.4} within {decode_tolerance})",
        worst.0, worst.1
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::reference_gap;

    // The reference's top of Nemotron 3 Nano 30B-A3B on `def fibonacci(n):`,
    // where allpaka picked 1850 over 1256.
    const TOP: &[(u32, f64)] = &[(1256, -2.1544), (1850, -2.2533), (2121, -2.6291)];

    #[test]
    fn a_pick_the_reference_rates_close_is_a_near_tie() {
        let gap = reference_gap(TOP, 1850);
        assert!((gap - 0.0989).abs() < 1e-9, "{gap}");
        assert!(gap <= 0.5);
    }

    #[test]
    fn the_reference_pick_has_no_gap() {
        assert_eq!(reference_gap(TOP, 1256), 0.0);
    }

    #[test]
    fn a_pick_outside_the_reference_list_never_passes() {
        assert_eq!(reference_gap(TOP, 7), f64::INFINITY);
        assert_eq!(reference_gap(&[], 7), f64::INFINITY);
    }

    #[test]
    fn the_tolerance_of_the_model_decides() {
        // 0.4747: a tie for a MoE (0.5), a bug for a shallow dense model (0.15).
        let gap = reference_gap(TOP, 2121);
        assert!(gap <= 0.5);
        assert!(gap > 0.15);
    }
}
