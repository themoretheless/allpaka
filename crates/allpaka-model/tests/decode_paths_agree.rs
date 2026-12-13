//! The fused GPU attention block against the step-by-step path, on a real
//! model, over several decoded tokens.
//!
//! `verify` arbitrates prefill against llama.cpp, but decode's fused path
//! (gpu::attn_block: qkv + norm + rope + cache store + attention + wo in one
//! command buffer) is not on the prefill path at all. This is its arbiter:
//! the same session decoded twice must produce the same logits within the
//! noise of rmsnorm's f32-vs-f64 accumulation.

#![cfg(target_os = "macos")]

use allpaka_gguf::GgufFile;
use allpaka_model::Model;

// Decode stats are process-global. Keep the counter checks isolated.
static DECODE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn test_model() -> std::path::PathBuf {
    std::env::var_os("ALLPAKA_TEST_MODEL")
        .map(Into::into)
        .unwrap_or_else(|| "../../models/qwen3-0.6b-Q8_0.gguf".into())
}

fn decode_logits(cpu_attn: bool) -> Vec<Vec<f32>> {
    let f = GgufFile::open(&test_model()).expect("0.6B model present");
    let model = Model::load(&f).unwrap();
    let mut session = model.new_session(64);
    let mut options = session.decode_options();
    options.cpu_attn = cpu_attn;
    session.set_decode_options(options);
    let prompt = [785u32, 6722, 315, 9625, 374];
    let mut logits = model.forward_batch(&prompt, &mut session).unwrap();
    let mut out = Vec::new();
    for _ in 0..4 {
        let next = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap();
        logits = model.forward(next, &mut session).unwrap();
        out.push(logits.clone());
    }
    out
}

#[test]
fn fused_decode_matches_the_step_by_step_path() {
    let _guard = DECODE.lock().unwrap_or_else(|e| e.into_inner());
    if !test_model().is_file() {
        eprintln!("SKIP: no test GGUF at {}", test_model().display());
        return;
    }
    let fused = decode_logits(false);
    let stepped = decode_logits(true);
    for (step, (f, s)) in fused.iter().zip(&stepped).enumerate() {
        let f_arg = f
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let s_arg = s
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(f_arg, s_arg, "argmax diverged at step {step}");
        let worst = f
            .iter()
            .zip(s)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst < 0.05, "step {step}: max logit diff {worst}");
    }
}

#[test]
fn greedy_chain_matches_the_step_by_step_path() {
    let _guard = DECODE.lock().unwrap_or_else(|e| e.into_inner());
    if !test_model().is_file() {
        eprintln!("SKIP: no test GGUF at {}", test_model().display());
        return;
    }
    let f = GgufFile::open(&test_model()).expect("0.6B model present");
    let model = Model::load(&f).unwrap();
    let prompt = [785u32, 6722, 315, 9625, 374];

    // Reference: step-by-step greedy with chain disabled
    let mut s1 = model.new_session(64);
    let mut opts = s1.decode_options();
    opts.greedy_chain = false;
    s1.set_decode_options(opts);
    let logits = model.forward_batch(&prompt, &mut s1).unwrap();
    let seed = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap();
    let ref_tokens = model.forward_greedy_n(seed, &mut s1, 4).unwrap();
    assert!(model.try_greedy_round(seed, &mut s1, 4).unwrap().is_none());
    assert_eq!(s1.pos(), prompt.len() + 4);

    // Candidate: GPU on-device chain with chain enabled
    let mut s2 = model.new_session(64);
    let mut opts = s2.decode_options();
    opts.greedy_chain = true;
    s2.set_decode_options(opts);
    let _ = model.forward_batch(&prompt, &mut s2).unwrap();
    let gpu_before = allpaka_backend::gpu::stats();
    let before = allpaka_backend::gpu::decode_path_stats();
    let chain_tokens = model.forward_greedy_n(seed, &mut s2, 4).unwrap();
    let after = allpaka_backend::gpu::decode_path_stats();
    let gpu_after = allpaka_backend::gpu::stats();
    let waits = gpu_after.0 - gpu_before.0;

    assert_eq!(
        ref_tokens, chain_tokens,
        "greedy chain output diverged from step-by-step"
    );
    assert_eq!(after.attempts - before.attempts, 4);
    assert_eq!(after.successes - before.successes, 4);
    assert_eq!(after.declines - before.declines, 0);
    assert_eq!(
        waits, 1,
        "expected a single Metal wait for the whole greedy chain"
    );
}

#[test]
fn excluded_greedy_tokens_match_explicit_mask_across_chain_boundaries() {
    let _guard = DECODE.lock().unwrap_or_else(|e| e.into_inner());
    if !test_model().is_file() {
        return;
    }
    let file = GgufFile::open(&test_model()).unwrap();
    let model = Model::load(&file).unwrap();
    let mut session = model.new_session(36);
    let prompt = [7, 12];
    let mut probe = model.new_session(36);
    model.forward_prompt(&prompt, &mut probe).unwrap();
    let best = model.forward_greedy(17, &mut probe).unwrap();

    for ids in [&[model.config.vocab][..], &[1, 1], &[2, 1]] {
        assert!(model
            .forward_greedy_n_excluding(17, &mut session, 1, ids)
            .is_err());
        assert_eq!(session.pos(), 0);
    }

    // More than one SIMD stripe, including the unconstrained first winner.
    let mut blocked: Vec<_> = (0..41).chain([best]).collect();
    blocked.sort_unstable();
    blocked.dedup();
    let mut reference = model.new_session(36);
    model.forward_prompt(&prompt, &mut reference).unwrap();
    let mut prev = 17;
    let mut expected = Vec::new();
    for _ in 0..33 {
        let logits = model.forward(prev, &mut reference).unwrap();
        prev = logits
            .iter()
            .enumerate()
            .filter(|(i, _)| blocked.binary_search(&(*i as u32)).is_err())
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        expected.push(prev);
    }
    assert_ne!(expected[0], best);
    for chain in [true, false] {
        let mut session = model.new_session(36);
        let mut opts = session.decode_options();
        opts.greedy_chain = chain;
        session.set_decode_options(opts);
        model.forward_prompt(&prompt, &mut session).unwrap();
        let before = allpaka_backend::gpu::decode_path_stats();
        let got = model
            .forward_greedy_n_excluding(17, &mut session, 33, &blocked)
            .unwrap();
        let after = allpaka_backend::gpu::decode_path_stats();
        assert_eq!(got, expected);
        assert_eq!(session.pos(), prompt.len() + 33);
        if chain {
            assert_eq!(after.successes - before.successes, 33);
            assert_eq!(after.declines, before.declines);
        }
    }
}

#[test]
fn greedy_round_can_stop_and_resume_at_the_emitted_prefix() {
    let _guard = DECODE.lock().unwrap_or_else(|e| e.into_inner());
    if !test_model().is_file() {
        return;
    }
    let f = GgufFile::open(&test_model()).unwrap();
    let model = Model::load(&f).unwrap();
    let prompt = [785, 6722, 315, 9625, 374];
    let mut session = model.new_session(prompt.len() + 6);
    let mut opts = session.decode_options();
    opts.greedy_chain = true;
    session.set_decode_options(opts);
    model.forward_prompt(&prompt, &mut session).unwrap();
    let seed = 17;
    for n in [0, 1, 7, 33] {
        assert!(model
            .try_greedy_round(seed, &mut session, n)
            .unwrap()
            .is_none());
        assert_eq!(session.pos(), prompt.len());
    }
    let result = model.try_greedy_round(seed, &mut session, 6).unwrap();
    if session.ssm.is_some() {
        assert!(result.is_none());
        assert_eq!(session.pos(), prompt.len());
        return;
    }
    let round = result.expect("Metal greedy round");
    assert_eq!(round.emitted[0], seed);
    assert_eq!(round.emitted.len(), 6);
    assert_eq!(session.pos(), prompt.len() + 6);
    let mut reference = model.new_session(prompt.len() + 6);
    model.forward_prompt(&prompt, &mut reference).unwrap();
    let mut next = seed;
    for &token in &round.emitted {
        assert_eq!(token, next);
        next = model.forward_greedy(token, &mut reference).unwrap();
    }
    assert_eq!(round.next, next);

    // Simulate a stop token at index two, then branch to a new ending.
    session.truncate(prompt.len() + 2);
    reference.truncate(prompt.len() + 2);
    let branch = (round.emitted[2] + 1) % model.config.vocab;
    let scores = model.forward(branch, &mut session).unwrap();
    assert_eq!(scores, model.forward(branch, &mut reference).unwrap());
}

#[test]
#[ignore = "requires Metal and ALLPAKA_TEST_HYBRID_MODEL"]
fn one_row_prefill_and_decode_initialize_identical_state() {
    let _guard = DECODE.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var_os("ALLPAKA_TEST_HYBRID_MODEL").expect("hybrid GGUF path");
    let file = GgufFile::open(std::path::Path::new(&path)).unwrap();
    let model = Model::load(&file).unwrap();
    assert!(allpaka_backend::gpu::is_attached());
    let mut batch = model.new_session(34);
    let mut single = model.new_session(34);
    assert!(model
        .forward_batch(&[model.config.vocab], &mut batch)
        .is_err());
    assert_eq!(batch.pos(), 0);
    for i in 0..34 {
        let token = if i == 0 {
            1
        } else {
            ((i + 31) * 733 + 17) % model.config.vocab.min(30000)
        };
        let logits = if i == 0 || i == 33 {
            model.forward_prompt(&[token], &mut batch).unwrap()
        } else {
            model.forward(token, &mut batch).unwrap()
        };
        let expected = model.forward(token, &mut single).unwrap();
        assert_eq!(batch.pos(), single.pos());
        assert_eq!(logits.len(), model.config.vocab as usize);
        assert!(
            logits
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
            "different logits at step {i}"
        );
        if i == 0 || i == 33 {
            let a = batch.ssm.as_ref().expect("hybrid model").snapshot();
            let b = single.ssm.as_ref().unwrap().snapshot();
            assert_eq!(a.len(), b.len());
            assert!(
                a.iter()
                    .zip(&b)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                "different recurrent state at step {i}"
            );
        }
    }
    assert!(model.forward_batch(&[1], &mut batch).is_err());
    assert_eq!(batch.pos(), 34);
}

/// Exercises the hybrid attention split at 256 and a second greedy command
/// after 32 tokens. A correct argmax alone would miss a stale SSM or KV.
#[test]
#[ignore = "requires Metal and ALLPAKA_TEST_HYBRID_MODEL"]
fn hybrid_chain_preserves_state_across_commands() {
    let _guard = DECODE.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var_os("ALLPAKA_TEST_HYBRID_MODEL").expect("hybrid GGUF path");
    let file = GgufFile::open(std::path::Path::new(&path)).unwrap();
    let model = Model::load(&file).unwrap();
    assert!(allpaka_backend::gpu::is_attached());
    let prompt: Vec<_> = (0..255)
        .map(|i| ((i + 32) * 733 + 17) % model.config.vocab.min(30000))
        .collect();
    let run = |chain| {
        let mut session = model.new_session(prompt.len() + 36);
        let mut opts = session.decode_options();
        opts.greedy_chain = chain;
        session.set_decode_options(opts);
        let scores = model.forward_batch(&prompt, &mut session).unwrap();
        let seed = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        let before = allpaka_backend::gpu::stats();
        let ids = model.forward_greedy_n(seed, &mut session, 35).unwrap();
        let calls = allpaka_backend::gpu::stats().0 - before.0;
        assert_eq!(calls, if chain { 2 } else { 35 });
        assert_eq!(session.pos(), prompt.len() + ids.len());
        let state = session.ssm.as_ref().expect("hybrid model").snapshot();
        let next = model.forward(ids[34], &mut session).unwrap();
        (ids, state, next)
    };
    let (ids, state, next) = run(false);
    let (chained, recurrent, continuation) = run(true);
    assert_eq!(ids, chained);
    let same = |a: &[f32], b: &[f32]| {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits())
    };
    assert!(same(&state, &recurrent), "recurrent state changed");
    assert!(same(&next, &continuation), "continuation logits changed");
}

/// Score short prompts after an existing prefix. The token after the
/// prompt also exercises every K/V row written by the batched pass.
#[test]
#[ignore = "requires Metal and a dense Q4_K, Q5_K, Q6_K or Q8_0 ALLPAKA_TEST_MODEL"]
fn short_dense_prefill_preserves_the_continuation() {
    use allpaka_backend::gpu;
    let _guard = DECODE.lock().unwrap_or_else(|e| e.into_inner());
    let f = GgufFile::open(&test_model()).unwrap();
    let model = Model::load(&f).unwrap();
    assert!(gpu::is_attached());
    let tokens: Vec<_> = (0..18)
        .map(|i| ((i + 32) * 733 + 17) % model.config.vocab.min(30000))
        .collect();
    let mut serial = model.new_session(tokens.len());
    let reference: Vec<_> = tokens
        .iter()
        .map(|&t| model.forward(t, &mut serial).unwrap())
        .collect();
    for m in [2, 3, 8, 9, 15, 16] {
        let mut session = model.new_session(tokens.len());
        model.forward(tokens[0], &mut session).unwrap();
        let before = gpu::decode_path_stats();
        let last = model.forward_prompt(&tokens[1..=m], &mut session).unwrap();
        assert_eq!(
            gpu::decode_path_stats().successes - before.successes,
            1,
            "m={m}"
        );
        assert_eq!(session.pos(), m + 1);
        let next = model.forward(tokens[m + 1], &mut session).unwrap();
        for (idx, got) in [(m, last), (m + 1, next)] {
            let want = &reference[idx];
            assert_eq!(got.len(), model.config.vocab as usize);
            assert!(got
                .iter()
                .zip(want)
                .all(|(a, b)| a.is_finite() && b.is_finite()));
            let worst = got
                .iter()
                .zip(want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                worst < 0.05,
                "m={m}, token={idx}, max logit difference {worst}"
            );
            let best = |scores: &[f32]| {
                scores
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0
            };
            assert_eq!(best(&got), best(want), "m={m}, token={idx}");
        }
    }
}

#[test]
#[ignore = "requires Metal and ALLPAKA_TEST_GEMMA_MODEL pointing to a Gemma 3 GGUF"]
fn local_attention_matches_the_same_prefix_across_the_window_boundary() {
    let _guard = DECODE.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var_os("ALLPAKA_TEST_GEMMA_MODEL").expect("Gemma 3 GGUF path");
    let file = GgufFile::open(std::path::Path::new(&path)).unwrap();
    let model = Model::load(&file).unwrap();
    let window = model.config.gemma.as_ref().unwrap().swa_window as usize;
    assert!(window > 0);
    let end = window + 33;
    let tokens: Vec<u32> = (0..end)
        .map(|i| (i as u32 * 733 + 17) % model.config.vocab.min(30000))
        .collect();
    let mut session = model.new_session(end);
    // The final chunk straddles the mask boundary. Visit the test positions
    // in reverse so both decoders always see the same prefill KV prefix.
    model
        .forward_batch_kv_only(&tokens[..window - 1], &mut session)
        .unwrap();
    model
        .forward_batch_kv_only(&tokens[window - 1..], &mut session)
        .unwrap();
    let mut options = session.decode_options();
    for pos in [end - 1, window + 1, window, window - 1] {
        session.truncate(pos);
        options.cpu_attn = false;
        session.set_decode_options(options);
        let before = allpaka_backend::gpu::decode_path_stats();
        let fused = model.forward(tokens[pos], &mut session).unwrap();
        let after = allpaka_backend::gpu::decode_path_stats();
        assert_eq!(
            after.successes - before.successes,
            1,
            "GPU declined at {pos}"
        );
        assert_eq!(session.pos(), pos + 1);
        session.truncate(pos);
        options.cpu_attn = true;
        session.set_decode_options(options);
        let reference = model.forward(tokens[pos], &mut session).unwrap();
        assert_eq!(session.pos(), pos + 1);
        assert_eq!(fused.len(), model.config.vocab as usize);
        assert_eq!(reference.len(), fused.len());
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        assert_eq!(argmax(&fused), argmax(&reference), "argmax at {pos}");
        for (id, (a, b)) in fused.iter().zip(reference).enumerate() {
            assert!((a - b).abs() < 0.05, "pos {pos}, token {id}: {a} vs {b}");
        }
    }
}

#[test]
#[ignore = "requires a Gemma 3 GGUF and Metal"]
fn gemma_chain_and_verify_cross_the_sliding_window() {
    let _guard = DECODE.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var_os("ALLPAKA_TEST_GEMMA_MODEL").expect("Gemma 3 GGUF path");
    let file = GgufFile::open(std::path::Path::new(&path)).unwrap();
    let model = Model::load(&file).unwrap();
    let window = model.config.gemma.as_ref().unwrap().swa_window as usize;
    let len = window - 2;
    let mut session = model.new_session(len + 34);
    let prefix: Vec<_> = (0..len)
        .map(|i| (i as u32 * 733 + 17) % model.config.vocab.min(30000))
        .collect();
    let logits = model.forward_prompt(&prefix, &mut session).unwrap();
    let best = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32
    };
    let seed = best(&logits);
    let mut options = session.decode_options();
    options.greedy_chain = false;
    session.set_decode_options(options);
    let expected = model.forward_greedy_n(seed, &mut session, 32).unwrap();
    let next = model.forward(expected[31], &mut session).unwrap();
    session.truncate(len);
    options.greedy_chain = true;
    session.set_decode_options(options);
    let before = allpaka_backend::gpu::stats();
    let generated = model.forward_greedy_n(seed, &mut session, 32).unwrap();
    assert_eq!(allpaka_backend::gpu::stats().0 - before.0, 1);
    assert_eq!(generated, expected);
    assert_eq!(session.pos(), len + 32);
    let resumed = model.forward(expected[31], &mut session).unwrap();
    assert_eq!(best(&next), best(&resumed));
    for (a, b) in next.iter().zip(resumed) {
        assert!((a - b).abs() < 0.05, "{} vs {}", a, b);
    }
    session.truncate(len);
    let mut batch = vec![seed];
    batch.extend(&expected[..7]);
    let (verified, hidden) = model
        .verify_tokens(&batch, &mut session)
        .unwrap()
        .expect("Gemma verification");
    assert_eq!(verified, expected[..8]);
    assert_eq!(hidden.len(), 8 * model.config.hidden as usize);
    assert!(hidden.iter().all(|x| x.is_finite()));
    assert_eq!(session.pos(), len + 8);
    session.truncate(len);
    let prompt = model.forward_batch(&batch, &mut session).unwrap();
    assert_eq!(best(&prompt), expected[7]);
    assert_eq!(session.pos(), len + 8);
}
