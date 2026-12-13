//! Run explicitly with ALLPAKA_TEST_MODEL=/path/to/model.gguf.
#![cfg(target_os = "macos")]
use allpaka_backend::gpu;
use allpaka_gguf::GgufFile;
use allpaka_model::Model;
use std::io::{Read, Write};
use std::process::{Command, Stdio};

fn compare(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().chain(b).all(|x| x.is_finite()));
    let worst = a
        .iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(worst < 1e-4, "max logit/hidden difference {worst}");
}

// RuntimePolicy is read once. Give the other mode its own process and
// stream the reference in chunks, even for an entire 512-row logits tensor.
#[test]
#[ignore = "requires an actual GGUF model and Metal"]
fn shared_prefill_matches_copying_for_all_public_batch_outputs() {
    const CHILD: &str = "ALLPAKA_TEST_PREFILL_PEER";
    const CHUNK: usize = 4096;
    let shared = allpaka_backend::runtime::get().prefill_zero_copy;
    if let Ok(expected) = std::env::var(CHILD) {
        assert_eq!(shared, expected == "1");
        let mut input = std::io::stdin().lock();
        let mut bytes = [0; CHUNK * 4];
        let mut reference = [0.0; CHUNK];
        check_outputs(|output| {
            let mut len = [0; 8];
            input.read_exact(&mut len).unwrap();
            assert_eq!(u64::from_le_bytes(len), output.len() as u64);
            for row in output.chunks(CHUNK) {
                let buf = &mut bytes[..row.len() * 4];
                input.read_exact(buf).unwrap();
                for (v, b) in reference.iter_mut().zip(buf.chunks_exact(4)) {
                    *v = f32::from_le_bytes(b.try_into().unwrap());
                }
                compare(row, &reference[..row.len()]);
            }
        });
        assert_eq!(input.read(&mut bytes[..1]).unwrap(), 0);
        return;
    }

    let other = if shared { "0" } else { "1" };
    let mut peer = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "shared_prefill_matches_copying_for_all_public_batch_outputs",
            "--ignored",
        ])
        .env(CHILD, other)
        .env("ALLPAKA_PREFILL_ZERO_COPY", other)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    let pipe = peer.stdin.as_mut().unwrap();
    let mut bytes = [0; CHUNK * 4];
    check_outputs(|output| {
        pipe.write_all(&(output.len() as u64).to_le_bytes())
            .unwrap();
        for row in output.chunks(CHUNK) {
            for (v, b) in row.iter().zip(bytes.chunks_exact_mut(4)) {
                b.copy_from_slice(&v.to_le_bytes());
            }
            pipe.write_all(&bytes[..row.len() * 4]).unwrap();
        }
    });
    // wait() closes stdin first so the reader can check EOF.
    assert!(peer.wait().unwrap().success());
}

fn check_outputs(mut check: impl FnMut(&[f32])) {
    let path = std::env::var("ALLPAKA_TEST_MODEL").expect("ALLPAKA_TEST_MODEL is required");
    let file = GgufFile::open(std::path::Path::new(&path)).unwrap();
    let model = Model::load(&file).unwrap();
    assert!(gpu::is_attached());
    let before = gpu::shared_activation_stats();
    for m in [16, 33, 512] {
        let tokens: Vec<u32> = (0..m)
            .map(|i| (i as u32 * 733 + 17) % model.config.vocab.min(30000))
            .collect();
        for mode in [0, 1, 2, 3] {
            let mut session = model.new_session(m + 1);
            let output = match mode {
                0 => model.forward_batch(&tokens, &mut session).unwrap(),
                1 => model.forward_batch_hidden(&tokens, &mut session).unwrap(),
                2 => model.forward_batch_full(&tokens, &mut session).unwrap(),
                _ => {
                    let (mut logits, hidden) =
                        model.forward_batch_full_hn(&tokens, &mut session).unwrap();
                    logits.extend(hidden);
                    logits
                }
            };
            assert_eq!(session.pos(), m);
            check(&output);
        }
    }
    let after = gpu::shared_activation_stats();
    let shared = allpaka_backend::runtime::get().prefill_zero_copy;
    assert_eq!(after.outputs > before.outputs, shared, "shared output");
    assert_eq!(
        after.projection_bytes > before.projection_bytes,
        shared,
        "shared input to head"
    );
}

#[test]
#[ignore = "requires two GGUF models and Metal"]
fn concurrent_models_match_sequential_prefill_and_decode() {
    let first = GgufFile::open(std::path::Path::new(
        &std::env::var("ALLPAKA_TEST_MODEL").unwrap(),
    ))
    .unwrap();
    let second = GgufFile::open(std::path::Path::new(
        &std::env::var("ALLPAKA_TEST_SECOND_MODEL").unwrap(),
    ))
    .unwrap();
    let a = Model::load(&first).unwrap();
    let b = Model::load(&second).unwrap();
    assert!(gpu::is_attached());

    let infer = |model: &Model<'_>, seed: u32| {
        let prompt: Vec<_> = (0..128).map(|i| i * 17 + seed).collect();
        let mut session = model.new_session(160);
        let prefill = model.forward_batch(&prompt, &mut session).unwrap();
        let decode = model.forward_greedy_n(seed, &mut session, 5).unwrap();
        (prefill, decode)
    };
    let expected_a = infer(&a, 11);
    let expected_b = infer(&b, 19);
    let start = std::sync::Barrier::new(2);
    let (actual_a, actual_b) = std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            start.wait();
            infer(&a, 11)
        });
        start.wait();
        let second = infer(&b, 19);
        (first.join().unwrap(), second)
    });
    compare(&actual_a.0, &expected_a.0);
    compare(&actual_b.0, &expected_b.0);
    assert_eq!(actual_a.1, expected_a.1);
    assert_eq!(actual_b.1, expected_b.1);
}
