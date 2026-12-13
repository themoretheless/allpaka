//! The one-buffer GPU verify (`verify_tokens`, encode_token_rows) against
//! the CPU-reference batch path (`forward_batch_full_hn`): two fresh sessions
//! through the same prefill and the same 4-token batch must agree on row 0's
//! argmax (later rows run the batch path's half-precision tile matmuls, so
//! their argmax is a printed signal only). Hidden rows are printed as a
//! regression signal. Both forced and greedy inputs must match serial decode.
//! Set ALLPAKA_TEST_VERIFY_MODEL to a dense or hybrid GGUF to
//! exercise the same checks with a different projection layout.

#![cfg(target_os = "macos")]

use allpaka_gguf::GgufFile;
use allpaka_model::Model;

fn test_model() -> Option<std::path::PathBuf> {
    if let Some(path) = std::env::var_os("ALLPAKA_TEST_VERIFY_MODEL") {
        return Some(path.into());
    }
    let path = std::path::PathBuf::from("../../models/Qwen3.6-35B-A3B-MTP-UD-Q4_K_M.gguf");
    if !path.is_file() {
        eprintln!("SKIP: set ALLPAKA_TEST_VERIFY_MODEL to run GPU verification");
        return None;
    }
    Some(path)
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn verification_prompt(vocab: u32) -> [u32; 10] {
    // Preserve the original stream on Qwen while keeping the first
    // token inside Mistral's smaller vocabulary.
    [33963, 728, 264, 2716, 1103, 314, 2250, 5839, 7736, 13].map(|token| token % vocab)
}

#[test]
fn declined_verify_does_not_advance_the_session() {
    let Some(path) = test_model() else {
        return;
    };
    let f = GgufFile::open(&path).expect("verification GGUF");
    let model = Model::load(&f).unwrap();
    let mut session = model.new_session_mtp(2);
    let before = session.ssm.as_ref().map(|s| s.snapshot());
    if let Some(ssm) = session.ssm.as_mut() {
        ssm.arm_slots(1);
        let two = [271, 198];
        assert!(model.verify_tokens(&two, &mut session).unwrap().is_none());
        assert!(model.forward_batch_hidden(&two, &mut session).is_err());
        assert_eq!(session.pos(), 0);
        session.ssm.as_mut().unwrap().disarm_slots();
    }
    for input in [&[][..], &[271], &[271, 198, 13], &[271; 9]] {
        assert!(model.verify_tokens(input, &mut session).unwrap().is_none());
        assert_eq!(session.pos(), 0);
        if let Some(state) = &session.ssm {
            assert!(
                Some(&state.snapshot()) == before.as_ref(),
                "declined verify changed recurrent state for {} inputs",
                input.len()
            );
        }
    }
}

#[test]
fn gpu_verify_matches_the_batch_path() {
    let Some(path) = test_model() else {
        return;
    };
    let f = GgufFile::open(&path).expect("verification GGUF");
    let model = Model::load(&f).unwrap();
    let prompt = verification_prompt(model.config.vocab);
    let batch = [271u32, 198, 20052, 5044].map(|token| token % model.config.vocab);

    // Reference: fresh session, CPU batch path.
    let mut s1 = model.new_session_mtp(64);
    let _ = model.forward_batch_hidden(&prompt, &mut s1).unwrap();
    let hidden = model.config.hidden as usize;
    let (logits_ref, hidden_ref) = model.forward_batch_full_hn(&batch, &mut s1).unwrap();
    let vocab = model.config.vocab as usize;

    // GPU verify: fresh session, same prefill, same batch.
    let mut s2 = model.new_session_mtp(64);
    model.forward_batch_hidden(&prompt, &mut s2).unwrap();
    let (argmax_gpu, hidden_gpu) = model
        .verify_tokens(&batch, &mut s2)
        .unwrap()
        .expect("verify_tokens engages on this machine");

    assert_eq!(argmax_gpu.len(), batch.len());
    for (i, &a) in argmax_gpu.iter().enumerate() {
        let want = argmax(&logits_ref[i * vocab..(i + 1) * vocab]);
        // Only row 0 is asserted: the batch reference's tile-matmul kernels
        // stage weights/activations as half past row 0, so later rows'
        // argmax legitimately differs from the f32 decode kernels' on
        // near-ties. Row-exact decode parity is the second test below.
        if i == 0 {
            assert_eq!(a, want, "argmax diverged at row {i}");
        } else if a != want {
            eprintln!("row {i}: argmax {a} vs batch-path {want} (half-mm reference)");
        }
        let r_ref = &hidden_ref[i * hidden..(i + 1) * hidden];
        let r_gpu = &hidden_gpu[i * hidden..(i + 1) * hidden];
        let mut diffs: Vec<(usize, f32)> = r_ref
            .iter()
            .zip(r_gpu)
            .enumerate()
            .map(|(j, (a, b))| (j, (a - b).abs()))
            .collect();
        diffs.sort_by(|a, b| b.1.total_cmp(&a.1));
        eprintln!(
            "row {i}: top diffs {:?}",
            diffs
                .iter()
                .take(8)
                .map(|(j, d)| format!("{j}:{d:.4}(ref {:.3} gpu {:.3})", r_ref[*j], r_gpu[*j]))
                .collect::<Vec<_>>()
        );
        let big = diffs.iter().filter(|(_, d)| *d > 0.05).count();
        let worst = diffs[0].1;
        eprintln!("row {i}: channels >0.05: {big}/{hidden}, max diff {worst:.4}");
        // The reference is the CPU/batch path: beyond row 0 its tile-matmul
        // kernels stage weights and activations as HALF, so on hidden values
        // of magnitude ~30 the gap reaches ~5 - the hidden numbers above are
        // a printed regression signal, not an assertion. The argmax equality
        // is the hard check here; decode-exactness is the second test below.
    }
    // A rejected draft can contain tokens outside the greedy stream. Replay
    // precisely these inputs one at a time, including rows on which the
    // half-precision batch path made a different choice.
    let mut serial = model.new_session_mtp(64);
    model.forward_batch_hidden(&prompt, &mut serial).unwrap();
    for (row, (&input, &verified)) in batch.iter().zip(&argmax_gpu).enumerate() {
        let expected = argmax(&model.forward(input, &mut serial).unwrap());
        assert_eq!(verified, expected, "forced decode at row {row}");
    }
}

/// Teacher-forced row check at a CLEAN state (no rollback involved): decode
/// a plain greedy stream with `forward` (the one-buffer GPU decode path),
/// then replay the same tokens through `verify_tokens` from a fresh session.
/// Every verify row's argmax must equal the decode token at that position -
/// for row 0 in particular, since that is where the bench's k=4 run flips a
/// 0.27-gap argmax. Run with both m=5 and m=3 to catch any m-dependence in
/// the batched kernels.
#[test]
fn verify_rows_match_greedy_decode() {
    let Some(path) = test_model() else {
        return;
    };
    let f = GgufFile::open(&path).expect("verification GGUF");
    let model = Model::load(&f).unwrap();
    let prompt = verification_prompt(model.config.vocab);
    let hidden = model.config.hidden as usize;

    // One successor for every row, including the last row of a full tile.
    let mut sa = model.new_session_mtp(64);
    let xs = model.forward_batch_hidden(&prompt, &mut sa).unwrap();
    let mut logits = model
        .lm_head(&model.output_normed(&xs[(prompt.len() - 1) * hidden..]))
        .unwrap();
    let mut stream = Vec::new();
    for _ in 0..9 {
        let t = argmax(&logits);
        stream.push(t);
        logits = model.forward(t, &mut sa).unwrap();
    }
    eprintln!("stream: {stream:?}");

    for m in [8usize, 5, 3, 2] {
        let mut sb = model.new_session_mtp(64);
        model.forward_batch_hidden(&prompt, &mut sb).unwrap();
        let batch = &stream[..m];
        let (rows, states) = model
            .verify_tokens(batch, &mut sb)
            .unwrap()
            .expect("verify_tokens engages on this machine");
        assert_eq!(rows.len(), m);
        assert_eq!(sb.pos(), prompt.len() + m);
        assert_eq!(states.len(), m * hidden);
        assert!(states.iter().all(|x| x.is_finite()));
        eprintln!(
            "m={m}: batch {batch:?} rows {rows:?} want {:?}",
            &stream[1..=m]
        );
        for (r, &got) in rows.iter().enumerate() {
            // A caller accepting a draft uses these hidden rows for
            // the next prediction. Check their stride and normalization.
            let projected = model
                .lm_head(&states[r * hidden..(r + 1) * hidden])
                .unwrap();
            assert_eq!(argmax(&projected), got, "hidden row {r} at m={m}");
            let want = stream[r + 1];
            assert_eq!(got, want, "m={m} row {r}: verify {got} != decode {want}");
        }
    }
}
