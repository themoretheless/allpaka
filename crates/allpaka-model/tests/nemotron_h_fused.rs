//! The fused Metal pass of Nemotron-H against the per-layer host path, which
//! `nemotron_h.rs` holds to an independent reference. The shapes here are
//! the smallest the GPU kernels accept, with weights they can read.
#![cfg(target_os = "macos")]

mod common;

use allpaka_gguf::GgufFile;
use allpaka_model::{Model, Session};
use common::{write_temp, FileBuilder, Rng};

const HIDDEN: u64 = 64;
const VOCAB: u64 = 96;
const D_INNER: u64 = 128;
const D_STATE: u64 = 128;
const SSM_HEADS: u64 = 8;
const GROUPS: u64 = 2;
const D_CONV: u64 = 4;
const CHANNELS: u64 = D_INNER + 2 * GROUPS * D_STATE;
// Whole Q8_0 rows are needed on the input side of each projection only.
const D_IN: u64 = D_INNER + CHANNELS + SSM_HEADS;
const HEADS: u64 = 4;
const KV_HEADS: u64 = 2;
const HEAD_DIM: u64 = 128;
const FFN: u64 = 160;

fn gguf() -> Vec<u8> {
    let mut rng = Rng(23);
    let mut vec =
        |n: u64, gain: f32| -> Vec<f32> { (0..n).map(|_| rng.next_f32() * gain).collect() };
    let per_block = |on: &[usize], v: u64| -> Vec<i32> {
        (0..5)
            .map(|i| if on.contains(&i) { v as i32 } else { 0 })
            .collect()
    };
    let mut b = FileBuilder::new()
        .str_kv("general.architecture", "nemotron_h")
        .u32_kv("nemotron_h.block_count", 5)
        .u32_kv("nemotron_h.embedding_length", HIDDEN as u32)
        .i32_array_kv("nemotron_h.attention.head_count", &per_block(&[2], HEADS))
        .i32_array_kv(
            "nemotron_h.attention.head_count_kv",
            &per_block(&[2], KV_HEADS),
        )
        .u32_kv("nemotron_h.attention.key_length", HEAD_DIM as u32)
        .u32_kv("nemotron_h.attention.value_length", HEAD_DIM as u32)
        .i32_array_kv("nemotron_h.feed_forward_length", &per_block(&[1, 3], FFN))
        .f32_kv("nemotron_h.attention.layer_norm_rms_epsilon", 1e-5)
        .u32_kv("nemotron_h.ssm.conv_kernel", D_CONV as u32)
        .u32_kv("nemotron_h.ssm.inner_size", D_INNER as u32)
        .u32_kv("nemotron_h.ssm.state_size", D_STATE as u32)
        .u32_kv("nemotron_h.ssm.time_step_rank", SSM_HEADS as u32)
        .u32_kv("nemotron_h.ssm.group_count", GROUPS as u32);
    for (name, n_out) in [("token_embd.weight", VOCAB), ("output.weight", VOCAB)] {
        b = b.tensor_q8_0(name, &[HIDDEN, n_out], vec(HIDDEN * n_out, 10.0));
    }
    let mut norm = |n: u64| -> Vec<f32> { vec(n, 3.0).iter().map(|v| 1.0 + v).collect() };
    let norms: Vec<Vec<f32>> = (0..6).map(|_| norm(HIDDEN)).collect();
    let ssm_norms = [norm(D_INNER), norm(D_INNER)];
    b = b.tensor("output_norm.weight", &[HIDDEN], norms[5].clone());
    for i in 0..5usize {
        let n = |part: &str| format!("blk.{i}.{part}");
        b = b.tensor(&n("attn_norm.weight"), &[HIDDEN], norms[i].clone());
        let mats: &[(&str, u64, u64)] = match i {
            0 | 4 => &[
                ("ssm_in.weight", HIDDEN, D_IN),
                ("ssm_out.weight", D_INNER, HIDDEN),
            ],
            2 => &[
                ("attn_q.weight", HIDDEN, HEADS * HEAD_DIM),
                ("attn_k.weight", HIDDEN, KV_HEADS * HEAD_DIM),
                ("attn_v.weight", HIDDEN, KV_HEADS * HEAD_DIM),
                ("attn_output.weight", HEADS * HEAD_DIM, HIDDEN),
            ],
            _ => &[
                ("ffn_up.weight", HIDDEN, FFN),
                ("ffn_down.weight", FFN, HIDDEN),
            ],
        };
        for &(part, n_in, n_out) in mats {
            b = b.tensor_q8_0(&n(part), &[n_in, n_out], vec(n_in * n_out, 3.0));
        }
        if matches!(i, 0 | 4) {
            if i == 0 {
                b = b.tensor(&n("ssm_conv1d.bias"), &[CHANNELS], vec(CHANNELS, 3.0));
            }
            b = b
                .tensor(
                    &n("ssm_conv1d.weight"),
                    &[D_CONV, CHANNELS],
                    vec(D_CONV * CHANNELS, 5.0),
                )
                .tensor(&n("ssm_dt.bias"), &[SSM_HEADS], vec(SSM_HEADS, 10.0))
                .tensor(
                    &n("ssm_a"),
                    &[1, SSM_HEADS],
                    vec(SSM_HEADS, 10.0).iter().map(|v| -v.exp()).collect(),
                )
                .tensor(&n("ssm_d"), &[1, SSM_HEADS], vec(SSM_HEADS, 10.0))
                .tensor(
                    &n("ssm_norm.weight"),
                    &[D_INNER / GROUPS, GROUPS],
                    ssm_norms[i / 4].clone(),
                );
        }
    }
    b.build()
}

fn host_session(model: &Model) -> Session {
    let mut s = model.new_session(128);
    let mut options = s.decode_options();
    options.no_tokenbuf = true;
    s.set_decode_options(options);
    s
}

#[track_caller]
fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(scale > 0.05, "{what}: degenerate logits");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 2e-3 * (1.0 + scale),
            "{what}[{i}]: fused {g} vs host {w}"
        );
    }
}

/// One file and one test: the decode counters are process-wide.
#[test]
fn the_fused_pass_follows_the_host_path() {
    let f = GgufFile::open(&write_temp("nemotron-h-fused", &gguf())).unwrap();
    let model = Model::load(&f).unwrap();
    if !allpaka_backend::gpu::is_attached() {
        return;
    }
    let tokens: Vec<u32> = (0..70u32).map(|i| (i * 37 + 5) % VOCAB as u32).collect();
    let mut host = host_session(&model);
    let want: Vec<Vec<f32>> = tokens
        .iter()
        .map(|&t| model.forward(t, &mut host).unwrap())
        .collect();

    let before = allpaka_backend::gpu::decode_path_stats();
    let mut s = model.new_session(128);
    for (i, &t) in tokens.iter().enumerate() {
        let got = model.forward(t, &mut s).unwrap();
        assert_close(&got, &want[i], &format!("decode step {i}"));
    }
    let after = allpaka_backend::gpu::decode_path_stats();
    assert_eq!(after.successes - before.successes, tokens.len() as u64);

    // Batches on both sides of the conv window, the short and the tiled
    // projections, each continuing a session that already has a state.
    for batches in [&[2usize, 3, 1, 17][..], &[40, 2, 20], &[70]] {
        let mut s = model.new_session(128);
        let mut at = 0;
        for &m in batches {
            let got = model.forward_batch(&tokens[at..at + m], &mut s).unwrap();
            at += m;
            assert_close(&got, &want[at - 1], &format!("{batches:?} after {at}"));
        }
        if let Some(&next) = tokens.get(at) {
            let got = model.forward(next, &mut s).unwrap();
            assert_close(&got, &want[at], &format!("{batches:?} then a token"));
        }
    }

    // A chunk whose logits nobody reads leaves the same state behind.
    let mut s = model.new_session(128);
    model.forward_batch_kv_only(&tokens[..33], &mut s).unwrap();
    let got = model.forward(tokens[33], &mut s).unwrap();
    assert_close(&got, &want[33], "after a cache-only chunk");
}
