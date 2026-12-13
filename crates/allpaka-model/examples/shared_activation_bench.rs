//! Paired-process benchmark: ALLPAKA_PREFILL_ZERO_COPY=0/1; fixed token streams.
//! Prints raw samples and path counters. Requires a GGUF model and a GPU.
use allpaka_backend::gpu;
use allpaka_gguf::GgufFile;
use allpaka_model::Model;
use anyhow::{ensure, Result};
use serde_json::json;
use std::{io::Write, path::Path, time::Instant};

// Synchronize outside both timers. The final handshake keeps JSON encoding
// and GPU teardown out of the other process's last measured round.
fn wait_for_round(round: usize) -> Result<()> {
    println!("READY {round}");
    std::io::stdout().flush()?;
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    ensure!(line.trim() == round.to_string(), "invalid round request");
    Ok(())
}

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().collect();
    let cpu = args.len() > 4 && args.last().is_some_and(|s| s == "--cpu");
    if cpu {
        args.pop();
        ensure!(
            std::env::var_os("ALLPAKA_NO_GPU").is_some(),
            "CPU run requires ALLPAKA_NO_GPU"
        );
    }
    let file = GgufFile::open(Path::new(args.get(1).expect(
        "MODEL [PP=512] [ROUNDS=5] [--paced] [greedy|forced|forced-prompt|replay] [--cpu]",
    )))?;
    let model = Model::load(&file)?;
    let backend = if cpu {
        ensure!(!gpu::is_attached(), "unexpected GPU attachment");
        "cpu"
    } else if !gpu::is_attached() {
        anyhow::bail!("GPU required: {:?}", gpu::init_error());
    } else if cfg!(target_os = "macos") {
        "metal"
    } else {
        "cuda"
    };
    let pp: usize = args.get(2).map_or(Ok(512), |s| s.parse())?;
    let rounds: usize = args.get(3).map_or(Ok(5), |s| s.parse())?;
    ensure!((1..=32768).contains(&pp) && rounds > 0, "invalid sizes");
    let paced = args.get(4).is_some_and(|s| s == "--paced");
    let mode = args.get(4 + usize::from(paced)).map(String::as_str);
    let greedy = mode == Some("greedy");
    // Fixed inputs and full logits match scripts/llama-matched-bench.cpp,
    // avoiding a comparison of greedy vs random MoE expert selections.
    let replay = mode == Some("replay");
    let from_prompt = replay || mode == Some("forced-prompt");
    let forced = from_prompt || mode == Some("forced");
    ensure!(
        (args.len() <= 5 && !paced) || (args.len() == 6 && paced && forced),
        "expected a forced decode mode after --paced"
    );
    let depth = if from_prompt { pp } else { 1 };
    let seed = (!from_prompt).then_some(if greedy || forced { 1 } else { 17 });
    let (tokens, forced_inputs) = if replay {
        let stream = if paced {
            println!("READY input");
            std::io::stdout().flush()?;
            let mut line = String::new();
            std::io::stdin().read_line(&mut line)?;
            line
        } else {
            std::io::read_to_string(std::io::stdin())?
        };
        let mut ids = stream
            .split_whitespace()
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(
            ids.len() == pp + 32 && ids.iter().all(|&t| t < model.config.vocab),
            "expected PP + 32 token IDs within the vocabulary"
        );
        let continuation = ids.split_off(pp);
        (ids, continuation)
    } else {
        let offset = if greedy || forced { 32 } else { 0 };
        let token_at = |i: usize| ((i as u32 + offset) * 733 + 17) % model.config.vocab.min(30000);
        let start = if from_prompt { pp } else { 0 };
        let n = if forced { 32 } else { 0 };
        (
            (0..pp).map(token_at).collect(),
            (start..start + n).map(token_at).collect(),
        )
    };
    let mut prefill = Vec::new();
    let mut decode = Vec::new();
    let mut final_logits = Vec::new();
    let mut decode_final_logits = Vec::new();
    let mut warmup_argmax = Vec::new();
    let mut generated = Vec::new();
    let mut fast_path = Vec::new();
    let mut phase_costs = Vec::new();
    let stats_before = gpu::shared_activation_stats();
    let gpu_before = gpu::stats();
    for round in 0..=rounds {
        if paced {
            wait_for_round(round)?;
        }
        let mut session = model.new_session(pp + 33);
        let prefill_gpu = gpu::stats();
        let prefill_clock = gpu::gpu_time_stats();
        let start = Instant::now();
        let mut logits = model.forward_prompt(&tokens, &mut session)?;
        let seconds = start.elapsed().as_secs_f64();
        if round > 0 {
            phase_costs.push(costs("prefill", round, seconds, prefill_gpu, prefill_clock));
        }
        ensure!(
            !logits.is_empty() && logits.iter().all(|x| x.is_finite()),
            "invalid logits"
        );
        if round > 0 {
            prefill.push(pp as f64 / seconds);
        }
        final_logits = logits.clone();
        if let Some(token) = seed {
            session = model.new_session(33);
            logits = if greedy || forced {
                model.forward_batch(&[token], &mut session)?
            } else {
                model.forward(token, &mut session)?
            };
        }
        ensure!(session.pos() == depth, "wrong decode context");
        generated.clear();
        let greedy_seed = greedy.then(|| {
            logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32
        });
        let path_before = gpu::decode_path_stats();
        let decode_gpu = gpu::stats();
        let decode_clock = gpu::gpu_time_stats();
        let start = Instant::now();
        if forced {
            // Record every checkpoint during the untimed warm-up. Checking
            // only the last token misses divergences that later reconverge.
            if round == 0 {
                warmup_argmax.push(checked_argmax(&logits)?);
            }
            for &token in &forced_inputs {
                logits = model.forward(token, &mut session)?;
                if round == 0 {
                    warmup_argmax.push(checked_argmax(&logits)?);
                }
            }
        } else if let Some(seed) = greedy_seed {
            generated = model.forward_greedy_n(seed, &mut session, 32)?;
            ensure!(
                generated.len() == 32 && session.pos() == 33,
                "decode workload mismatch"
            );
        } else {
            for _ in 0..32 {
                let token = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;
                generated.push(token);
                logits = model.forward(token, &mut session)?;
            }
        }
        let seconds = start.elapsed().as_secs_f64();
        if round > 0 {
            phase_costs.push(costs("decode", round, seconds, decode_gpu, decode_clock));
        }
        let path_after = gpu::decode_path_stats();
        let attempts = path_after.attempts - path_before.attempts;
        let successes = path_after.successes - path_before.successes;
        let declines = path_after.declines - path_before.declines;
        if cpu {
            ensure!(
                successes == 0 && attempts == declines,
                "unexpected GPU decode"
            );
        } else if greedy || forced {
            ensure!(
                attempts == 32 && successes == 32 && declines == 0,
                "incomplete GPU decode coverage: {attempts}/{successes}/{declines}"
            );
        }
        fast_path.push(json!({"round": round, "attempts": attempts, "successes": successes, "declines": declines}));
        if round > 0 {
            decode.push(32.0 / seconds);
        }
        if forced {
            ensure!(
                session.pos() == depth + 32 && logits.iter().all(|v| v.is_finite()),
                "invalid forced decode"
            );
            decode_final_logits = logits;
        }
    }
    if paced {
        wait_for_round(rounds + 1)?;
    }
    let stats = gpu::shared_activation_stats();
    let gpu_after = gpu::stats();
    let device = if cpu {
        ensure!(
            gpu_after.1 == gpu_before.1 && !gpu::is_attached(),
            "unexpected GPU dispatch"
        );
        Some("host CPU".to_owned())
    } else {
        gpu::device_name()
    };
    println!(
        "{}",
        json!({
            "model": args[1], "backend": backend, "device": device,
            "cpu_threads": cpu.then(allpaka_backend::runtime::cpu_threads),
            "pp": pp, "rounds": rounds, "warmup_rounds": 1,
            "decode_kind": if forced { "forced_full_logits" } else if greedy { "forward_greedy_n" } else { "forward" },
            "decode_context_tokens": depth, "decode_tokens": 32, "kv_format": allpaka_model::KvCache::FORMAT,
            "prefill_chunk": model.prompt_chunk_size(), "decode_seed": seed,
            "prefill_inputs": tokens,
            "hidden": model.config.hidden, "architecture": model.config.architecture.as_str(),
            "layers": model.config.n_layers, "moe": model.config.moe.is_some(),
            "decode_fast_path": fast_path,
            "phase_costs": phase_costs,
            "zero_copy": std::env::var("ALLPAKA_PREFILL_ZERO_COPY").unwrap_or_else(|_| "1".into()),
            "prefill_tokens_per_second": prefill, "decode_tokens_per_second": decode,
            "generated": generated, "prefill_logits": final_logits,
            "decode_final_logits": decode_final_logits,
            "forced_decode_inputs": forced_inputs,
            "warmup_argmax": warmup_argmax,
            "shared_outputs": stats.outputs-stats_before.outputs,
            "handoff_bytes_avoided": stats.handoff_bytes-stats_before.handoff_bytes,
            "projection_bytes_avoided": stats.projection_bytes-stats_before.projection_bytes,
            "gpu_dispatches": gpu_after.1-gpu_before.1,
        })
    );
    Ok(())
}

fn checked_argmax(logits: &[f32]) -> Result<usize> {
    ensure!(!logits.is_empty(), "empty warm-up logits");
    let mut first_max = 0;
    for (i, &value) in logits.iter().enumerate() {
        ensure!(value.is_finite(), "nonfinite warm-up logits");
        if value > logits[first_max] {
            first_max = i;
        }
    }
    Ok(first_max)
}

// Encode and wait are CPU wall spans; GPU execution and scheduling can
// overlap them. These columns must not be summed into an additive split.
fn costs(
    phase: &str,
    round: usize,
    seconds: f64,
    before: (u64, u64, u64, u64),
    clock_before: (u64, u64),
) -> serde_json::Value {
    let after = gpu::stats();
    let clock = gpu::gpu_time_stats();
    json!({
        "phase": phase, "round": round, "wall_ms": seconds * 1e3,
        "calls": after.0 - before.0, "dispatches": after.1 - before.1,
        "encode_ms": (after.2 - before.2) as f64 / 1e6,
        "wait_ms": (after.3 - before.3) as f64 / 1e6,
        "gpu_busy_ms": (clock.0 - clock_before.0) as f64 / 1e6,
        "gpu_schedule_ms": (clock.1 - clock_before.1) as f64 / 1e6,
    })
}
