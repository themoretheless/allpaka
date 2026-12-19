//! Nemotron-H end to end on synthetic GGUFs.
//!
//! No checkpoint is needed: each test writes a tiny hybrid, runs it through
//! the engine and compares the logits with a second implementation of the
//! graph kept in this file. That one is written in f64 straight from
//! llama.cpp's `nemotron-h.cpp` and `build_mamba2_layer`, with ggml's
//! `ssm_conv` / `ssm_scan` index conventions, and shares no code with the
//! engine.

mod common;

use allpaka_gguf::GgufFile;
use allpaka_model::{Architecture, Config, Model, ModelSupport};
use common::{tiny_model, write_temp, FileBuilder, Rng};

const HIDDEN: usize = 8;
const VOCAB: usize = 11;
const EPS: f32 = 1e-5;

// Mamba2 geometry.
const D_INNER: usize = 16;
const D_STATE: usize = 4;
const SSM_HEADS: usize = 4;
const GROUPS: usize = 2;
const D_CONV: usize = 4;
const CHANNELS: usize = D_INNER + 2 * GROUPS * D_STATE;
const D_IN: usize = 2 * D_INNER + 2 * GROUPS * D_STATE + SSM_HEADS;

// Attention geometry; the head width is per model.
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
/// Too narrow for any GPU attention kernel: the host path.
const NARROW: usize = 4;
/// The width of the real checkpoints, which the GPU kernels are written for.
const WIDE: usize = 128;

const EXPERTS: usize = 4;
const SHARED_FFN: usize = 8;

/// Row-major `[n_out][n_in]`: the bytes of a GGUF `{n_in, n_out}` tensor.
#[derive(Clone)]
struct Mat {
    n_out: usize,
    n_in: usize,
    w: Vec<f32>,
}

impl Mat {
    fn random(rng: &mut Rng, n_out: usize, n_in: usize, gain: f32) -> Self {
        Self {
            n_out,
            n_in,
            w: vector(rng, n_out * n_in, gain),
        }
    }

    fn apply(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.n_in);
        self.w
            .chunks(self.n_in)
            .map(|row| row.iter().zip(x).map(|(w, x)| f64::from(*w) * x).sum())
            .collect()
    }

    fn dims(&self) -> [u64; 2] {
        [self.n_in as u64, self.n_out as u64]
    }
}

fn vector(rng: &mut Rng, n: usize, gain: f32) -> Vec<f32> {
    (0..n).map(|_| rng.next_f32() * gain).collect()
}

/// Norm weights around one, so a dropped or misplaced weight shows.
fn norm_weights(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n).map(|_| 1.0 + rng.next_f32() * 3.0).collect()
}

struct Mamba {
    w_in: Mat,
    /// `[CHANNELS][D_CONV]`: a channel's taps are contiguous, oldest first.
    conv: Vec<f32>,
    conv_bias: Option<Vec<f32>>,
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    d: Vec<f32>,
    norm: Vec<f32>,
    w_out: Mat,
}

struct Attention {
    head_dim: usize,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    o_bias: Option<Vec<f32>>,
}

struct Mlp {
    up: Mat,
    down: Mat,
    up_bias: Option<Vec<f32>>,
    down_bias: Option<Vec<f32>>,
}

struct Moe {
    router: Mat,
    select_bias: Vec<f32>,
    /// `(down, up)`: into and out of the experts' latent space.
    latent: Option<(Mat, Mat)>,
    up: Vec<Mat>,
    down: Vec<Mat>,
    shared: Mlp,
    n_used: usize,
}

enum Block {
    Mamba(Mamba),
    Attention(Attention),
    Mlp(Mlp),
    Moe(Moe),
    /// A norm and nothing behind it: not a block any converter writes.
    Bare,
}

struct Net {
    arch: &'static str,
    embd: Mat,
    /// Each block behind its one norm.
    blocks: Vec<(Vec<f32>, Block)>,
    out_norm: Vec<f32>,
    /// `None` ties the head to the embedding.
    out: Option<Mat>,
    weights_norm: bool,
    weights_scale: f32,
    /// Write the MoE shape per block, as Puzzle models do.
    per_block_moe: bool,
    /// Trailing draft blocks counted in `block_count` and never run.
    draft_blocks: usize,
}

fn mamba(rng: &mut Rng, conv_bias: bool) -> Block {
    Block::Mamba(Mamba {
        w_in: Mat::random(rng, D_IN, HIDDEN, 4.0),
        conv: vector(rng, CHANNELS * D_CONV, 5.0),
        conv_bias: conv_bias.then(|| vector(rng, CHANNELS, 3.0)),
        dt_bias: vector(rng, SSM_HEADS, 10.0),
        // -exp(A_log): strictly negative decay rates.
        a: (0..SSM_HEADS)
            .map(|_| -(rng.next_f32() * 10.0).exp())
            .collect(),
        d: vector(rng, SSM_HEADS, 10.0),
        norm: norm_weights(rng, D_INNER),
        w_out: Mat::random(rng, HIDDEN, D_INNER, 4.0),
    })
}

fn attention(rng: &mut Rng, biased: bool, head_dim: usize) -> Block {
    let (q_dim, kv_dim) = (HEADS * head_dim, KV_HEADS * head_dim);
    Block::Attention(Attention {
        head_dim,
        q: Mat::random(rng, q_dim, HIDDEN, 6.0),
        k: Mat::random(rng, kv_dim, HIDDEN, 6.0),
        v: Mat::random(rng, kv_dim, HIDDEN, 6.0),
        o: Mat::random(rng, HIDDEN, q_dim, 6.0),
        q_bias: biased.then(|| vector(rng, q_dim, 5.0)),
        // Each projection bias is optional on its own.
        k_bias: None,
        v_bias: biased.then(|| vector(rng, kv_dim, 5.0)),
        o_bias: biased.then(|| vector(rng, HIDDEN, 5.0)),
    })
}

fn mlp(rng: &mut Rng, n_in: usize, width: usize, biased: bool) -> Mlp {
    Mlp {
        up: Mat::random(rng, width, n_in, 5.0),
        down: Mat::random(rng, n_in, width, 5.0),
        up_bias: biased.then(|| vector(rng, width, 3.0)),
        down_bias: biased.then(|| vector(rng, n_in, 3.0)),
    }
}

fn moe(rng: &mut Rng, n_used: usize, expert_ffn: usize, latent: Option<usize>) -> Block {
    let width = latent.unwrap_or(HIDDEN);
    Block::Moe(Moe {
        router: Mat::random(rng, EXPERTS, HIDDEN, 15.0),
        // Large enough to overrule the sigmoid scores now and then.
        select_bias: vector(rng, EXPERTS, 8.0),
        latent: latent.map(|w| {
            (
                Mat::random(rng, w, HIDDEN, 5.0),
                Mat::random(rng, HIDDEN, w, 5.0),
            )
        }),
        up: (0..EXPERTS)
            .map(|_| Mat::random(rng, expert_ffn, width, 6.0))
            .collect(),
        down: (0..EXPERTS)
            .map(|_| Mat::random(rng, width, expert_ffn, 6.0))
            .collect(),
        shared: mlp(rng, HIDDEN, SHARED_FFN, false),
        n_used,
    })
}

fn net(arch: &'static str, seed: u64, build: impl FnOnce(&mut Rng) -> Vec<Block>) -> Net {
    let mut rng = Rng(seed);
    let blocks = build(&mut rng);
    Net {
        arch,
        embd: Mat::random(&mut rng, VOCAB, HIDDEN, 10.0),
        blocks: blocks
            .into_iter()
            .map(|b| (norm_weights(&mut rng, HIDDEN), b))
            .collect(),
        out_norm: norm_weights(&mut rng, HIDDEN),
        out: Some(Mat::random(&mut rng, VOCAB, HIDDEN, 10.0)),
        weights_norm: false,
        weights_scale: 0.0,
        per_block_moe: false,
        draft_blocks: 0,
    }
}

/// Mamba2, MLP and attention blocks in the order of a dense Nemotron-H.
fn dense_hybrid() -> Net {
    dense_hybrid_with(NARROW)
}

fn dense_hybrid_with(head_dim: usize) -> Net {
    net("nemotron_h", 7, |rng| {
        vec![
            mamba(rng, true),
            Block::Mlp(mlp(rng, HIDDEN, 16, true)),
            attention(rng, true, head_dim),
            Block::Mlp(mlp(rng, HIDDEN, 16, false)),
            mamba(rng, false),
            attention(rng, false, head_dim),
        ]
    })
}

/// Nemotron 3 style: routed blocks of one shape, a tied head, renormalised
/// and scaled weights, and a draft block the trunk must stop before.
fn moe_hybrid() -> Net {
    let mut n = net("nemotron_h_moe", 11, |rng| {
        vec![
            mamba(rng, true),
            moe(rng, 2, 8, None),
            attention(rng, false, NARROW),
            moe(rng, 2, 8, None),
            mamba(rng, true),
        ]
    });
    n.out = None;
    n.weights_norm = true;
    n.weights_scale = 2.5;
    n.draft_blocks = 1;
    n
}

/// Puzzle style: every routed block has its own top-k and expert width, and
/// the experts work in a latent space narrower than the model.
fn puzzle_hybrid() -> Net {
    let mut n = net("nemotron_h_moe", 13, |rng| {
        vec![
            mamba(rng, true),
            moe(rng, 2, 8, Some(4)),
            attention(rng, true, NARROW),
            moe(rng, 1, 16, Some(4)),
        ]
    });
    n.per_block_moe = true;
    n
}

impl Net {
    fn gguf(&self) -> Vec<u8> {
        let arch = self.arch;
        let key = |suffix: &str| format!("{arch}.{suffix}");
        let n_blocks = self.blocks.len() + self.draft_blocks;
        // One value per block, zero where the block lacks the operator; a
        // draft block registers as both attention and FFN.
        let per_block = |value: &dyn Fn(&Block) -> usize, draft: usize| -> Vec<i32> {
            let mut v: Vec<i32> = self.blocks.iter().map(|(_, b)| value(b) as i32).collect();
            v.resize(n_blocks, draft as i32);
            v
        };
        let expert_ffn = |b: &Block| match b {
            Block::Moe(m) => m.up[0].n_out,
            _ => 0,
        };
        let n_used = |b: &Block| match b {
            Block::Moe(m) => m.n_used,
            _ => 0,
        };
        let ffn = |b: &Block| match b {
            Block::Mlp(m) => m.up.n_out,
            Block::Moe(m) => m.up[0].n_out,
            _ => 0,
        };
        let heads = |n: usize| {
            move |b: &Block| {
                if matches!(b, Block::Attention(_)) {
                    n
                } else {
                    0
                }
            }
        };
        let head_dim = self
            .blocks
            .iter()
            .find_map(|(_, b)| match b {
                Block::Attention(a) => Some(a.head_dim),
                _ => None,
            })
            .expect("a hybrid has attention blocks");

        let mut b = FileBuilder::new()
            .str_kv("general.architecture", arch)
            .u32_kv(&key("block_count"), n_blocks as u32)
            .u32_kv(&key("embedding_length"), HIDDEN as u32)
            .i32_array_kv(
                &key("attention.head_count"),
                &per_block(&heads(HEADS), HEADS),
            )
            .i32_array_kv(
                &key("attention.head_count_kv"),
                &per_block(&heads(KV_HEADS), KV_HEADS),
            )
            .u32_kv(&key("attention.key_length"), head_dim as u32)
            .u32_kv(&key("attention.value_length"), head_dim as u32)
            .i32_array_kv(&key("feed_forward_length"), &per_block(&ffn, 8))
            .f32_kv(&key("attention.layer_norm_rms_epsilon"), EPS)
            .u32_kv(&key("ssm.conv_kernel"), D_CONV as u32)
            .u32_kv(&key("ssm.inner_size"), D_INNER as u32)
            .u32_kv(&key("ssm.state_size"), D_STATE as u32)
            .u32_kv(&key("ssm.time_step_rank"), SSM_HEADS as u32)
            .u32_kv(&key("ssm.group_count"), GROUPS as u32);
        if self.draft_blocks > 0 {
            b = b.u32_kv(&key("nextn_predict_layers"), self.draft_blocks as u32);
        }
        if let Some(first) = self.blocks.iter().find_map(|(_, b)| match b {
            Block::Moe(m) => Some(m),
            _ => None,
        }) {
            b = b
                .u32_kv(&key("expert_count"), EXPERTS as u32)
                .u32_kv(&key("expert_shared_count"), 1)
                .u32_kv(&key("expert_shared_feed_forward_length"), SHARED_FFN as u32)
                .u32_kv(&key("expert_group_count"), 1)
                .bool_kv(&key("expert_weights_norm"), self.weights_norm)
                .f32_kv(&key("expert_weights_scale"), self.weights_scale);
            b = if self.per_block_moe {
                b.i32_array_kv(&key("expert_used_count"), &per_block(&n_used, 0))
                    .i32_array_kv(
                        &key("expert_feed_forward_length"),
                        &per_block(&expert_ffn, 0),
                    )
            } else {
                b.u32_kv(&key("expert_used_count"), first.n_used as u32)
                    .u32_kv(&key("expert_feed_forward_length"), first.up[0].n_out as u32)
            };
            if let Some((down, _)) = &first.latent {
                b = b.u32_kv(&key("moe_latent_size"), down.n_out as u32);
            }
        }

        b = b
            .tensor("token_embd.weight", &self.embd.dims(), self.embd.w.clone())
            .tensor(
                "output_norm.weight",
                &[HIDDEN as u64],
                self.out_norm.clone(),
            );
        if let Some(out) = &self.out {
            b = b.tensor("output.weight", &out.dims(), out.w.clone());
        }
        for (i, (norm, block)) in self.blocks.iter().enumerate() {
            let n = |part: &str| format!("blk.{i}.{part}");
            let mat = |b: FileBuilder, part: &str, m: &Mat| {
                b.tensor(&n(&format!("{part}.weight")), &m.dims(), m.w.clone())
            };
            let bias = |b: FileBuilder, part: &str, v: &Option<Vec<f32>>| match v {
                Some(v) => b.tensor(&n(&format!("{part}.bias")), &[v.len() as u64], v.clone()),
                None => b,
            };
            b = b.tensor(&n("attn_norm.weight"), &[HIDDEN as u64], norm.clone());
            match block {
                Block::Mamba(m) => {
                    b = mat(b, "ssm_in", &m.w_in);
                    b = b.tensor(
                        &n("ssm_conv1d.weight"),
                        &[D_CONV as u64, CHANNELS as u64],
                        m.conv.clone(),
                    );
                    b = bias(b, "ssm_conv1d", &m.conv_bias);
                    b = b
                        .tensor(&n("ssm_dt.bias"), &[SSM_HEADS as u64], m.dt_bias.clone())
                        .tensor(&n("ssm_a"), &[1, SSM_HEADS as u64], m.a.clone())
                        .tensor(&n("ssm_d"), &[1, SSM_HEADS as u64], m.d.clone())
                        .tensor(
                            &n("ssm_norm.weight"),
                            &[(D_INNER / GROUPS) as u64, GROUPS as u64],
                            m.norm.clone(),
                        );
                    b = mat(b, "ssm_out", &m.w_out);
                }
                Block::Attention(a) => {
                    for (part, m, v) in [
                        ("attn_q", &a.q, &a.q_bias),
                        ("attn_k", &a.k, &a.k_bias),
                        ("attn_v", &a.v, &a.v_bias),
                        ("attn_output", &a.o, &a.o_bias),
                    ] {
                        b = bias(mat(b, part, m), part, v);
                    }
                }
                Block::Mlp(m) => {
                    b = bias(mat(b, "ffn_up", &m.up), "ffn_up", &m.up_bias);
                    b = bias(mat(b, "ffn_down", &m.down), "ffn_down", &m.down_bias);
                }
                Block::Moe(m) => {
                    // Stacked expert-major: {n_in, n_out, n_expert}.
                    let stack = |b: FileBuilder, part: &str, ms: &[Mat]| {
                        b.tensor(
                            &n(&format!("{part}.weight")),
                            &[ms[0].n_in as u64, ms[0].n_out as u64, ms.len() as u64],
                            ms.iter().flat_map(|m| m.w.iter().copied()).collect(),
                        )
                    };
                    b = mat(b, "ffn_gate_inp", &m.router);
                    b = b.tensor(
                        &n("exp_probs_b.bias"),
                        &[EXPERTS as u64],
                        m.select_bias.clone(),
                    );
                    if let Some((down, up)) = &m.latent {
                        b = mat(mat(b, "ffn_latent_down", down), "ffn_latent_up", up);
                    }
                    b = stack(stack(b, "ffn_up_exps", &m.up), "ffn_down_exps", &m.down);
                    b = mat(b, "ffn_up_shexp", &m.shared.up);
                    b = mat(b, "ffn_down_shexp", &m.shared.down);
                }
                Block::Bare => {}
            }
        }
        b.build()
    }

    /// The reference graph: logits after each of `tokens`, in order.
    /// `half_queries` is the engine's one storage convention the graph does
    /// not state, see [`half`].
    fn logits(&self, tokens: &[u32], half_queries: bool) -> Vec<Vec<f64>> {
        let mut state: Vec<RefState> = self.blocks.iter().map(|_| RefState::default()).collect();
        let head = self.out.as_ref().unwrap_or(&self.embd);
        tokens
            .iter()
            .map(|&t| {
                let t = t as usize;
                let mut x: Vec<f64> = self.embd.w[t * HIDDEN..(t + 1) * HIDDEN]
                    .iter()
                    .map(|v| f64::from(*v))
                    .collect();
                for ((norm, block), st) in self.blocks.iter().zip(&mut state) {
                    let h = rms_norm(&x, norm);
                    let y = match block {
                        Block::Mamba(m) => m.step(&h, st),
                        Block::Attention(a) => a.step(&h, st, half_queries),
                        Block::Mlp(m) => m.apply(&h),
                        Block::Moe(m) => m.apply(&h, self.weights_norm, self.weights_scale),
                        Block::Bare => unreachable!("a bare block has no graph"),
                    };
                    for (x, y) in x.iter_mut().zip(y) {
                        *x += y;
                    }
                }
                head.apply(&rms_norm(&x, &self.out_norm))
            })
            .collect()
    }
}

#[derive(Default)]
struct RefState {
    /// The last `D_CONV - 1` raw `xBC` rows, oldest first.
    window: Vec<Vec<f64>>,
    /// `state[i0 + ii * D_STATE]`, as ggml's `ssm_scan` indexes it.
    scan: Vec<f64>,
    keys: Vec<Vec<f64>>,
    values: Vec<Vec<f64>>,
}

fn rms_norm(x: &[f64], w: &[f32]) -> Vec<f64> {
    let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let scale = 1.0 / (mean + f64::from(EPS)).sqrt();
    x.iter()
        .zip(w)
        .map(|(v, w)| v * scale * f64::from(*w))
        .collect()
}

/// Round to binary16 and back. The engine keeps every model's keys and
/// values in a half-precision cache, and next to a GPU the queries too, so
/// the reference has to see the same numbers; the graph is untouched.
fn half(x: &mut [f64]) {
    use allpaka_backend::ops::f16;
    for v in x {
        *v = f64::from(f16::to_f32(f16::scalar_from_f32(*v as f32)));
    }
}

/// Whether the engine attends with half-precision queries in this process.
fn half_queries() -> bool {
    cfg!(target_os = "macos") && allpaka_backend::gpu::is_attached()
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn add_bias(x: &mut [f64], bias: &Option<Vec<f32>>) {
    if let Some(b) = bias {
        for (x, b) in x.iter_mut().zip(b) {
            *x += f64::from(*b);
        }
    }
}

fn relu_sqr(x: &mut [f64]) {
    for v in x {
        *v = v.max(0.0).powi(2);
    }
}

impl Mamba {
    fn step(&self, h: &[f64], st: &mut RefState) -> Vec<f64> {
        if st.window.is_empty() {
            st.window = vec![vec![0.0; CHANNELS]; D_CONV - 1];
            st.scan = vec![0.0; D_INNER * D_STATE];
        }
        let head_dim = D_INNER / SSM_HEADS;
        let zxbcdt = self.w_in.apply(h);
        let z = &zxbcdt[..D_INNER];
        let dt = &zxbcdt[D_INNER + CHANNELS..];

        // ssm_conv over the window followed by this token's raw xBC.
        let mut conv_x = st.window.clone();
        conv_x.push(zxbcdt[D_INNER..D_INNER + CHANNELS].to_vec());
        let xbc: Vec<f64> = (0..CHANNELS)
            .map(|i1| {
                let mut sum: f64 = (0..D_CONV)
                    .map(|i0| conv_x[i0][i1] * f64::from(self.conv[i0 + i1 * D_CONV]))
                    .sum();
                if let Some(b) = &self.conv_bias {
                    sum += f64::from(b[i1]);
                }
                silu(sum)
            })
            .collect();
        st.window = conv_x.split_off(1);

        let x = &xbc[..D_INNER];
        let b = &xbc[D_INNER..D_INNER + GROUPS * D_STATE];
        let c = &xbc[D_INNER + GROUPS * D_STATE..];
        let mut y = [0.0; D_INNER];
        for head in 0..SSM_HEADS {
            let group = head / (SSM_HEADS / GROUPS);
            let dt_biased = dt[head] + f64::from(self.dt_bias[head]);
            let dt_soft = if dt_biased <= 20.0 {
                dt_biased.exp().ln_1p()
            } else {
                dt_biased
            };
            let decay = (dt_soft * f64::from(self.a[head])).exp();
            for i1 in 0..head_dim {
                let ii = i1 + head * head_dim;
                let x_dt = x[ii] * dt_soft;
                let mut sum = 0.0;
                for i0 in 0..D_STATE {
                    let s = st.scan[i0 + ii * D_STATE] * decay + b[i0 + group * D_STATE] * x_dt;
                    sum += s * c[i0 + group * D_STATE];
                    st.scan[i0 + ii * D_STATE] = s;
                }
                // y + x * D, then the gate silu(z) * y.
                y[ii] = (sum + x[ii] * f64::from(self.d[head])) * silu(z[ii]);
            }
        }
        // RMS norm over each group, weights in channel order.
        let group_dim = D_INNER / GROUPS;
        let normed: Vec<f64> = y
            .chunks(group_dim)
            .zip(self.norm.chunks(group_dim))
            .flat_map(|(group, w)| rms_norm(group, w))
            .collect();
        self.w_out.apply(&normed)
    }
}

impl Attention {
    /// Causal attention with no positional encoding at all.
    fn step(&self, h: &[f64], st: &mut RefState, half_queries: bool) -> Vec<f64> {
        let width = self.head_dim;
        let mut q = self.q.apply(h);
        let mut k = self.k.apply(h);
        let mut v = self.v.apply(h);
        add_bias(&mut q, &self.q_bias);
        add_bias(&mut k, &self.k_bias);
        add_bias(&mut v, &self.v_bias);
        if half_queries {
            half(&mut q);
        }
        half(&mut k);
        half(&mut v);
        st.keys.push(k);
        st.values.push(v);
        let mut mixed = vec![0.0; HEADS * width];
        for head in 0..HEADS {
            let kv = head / (HEADS / KV_HEADS) * width;
            let q = &q[head * width..(head + 1) * width];
            let scores: Vec<f64> = st
                .keys
                .iter()
                .map(|k| {
                    q.iter()
                        .zip(&k[kv..kv + width])
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
                        / (width as f64).sqrt()
                })
                .collect();
            let top = scores.iter().copied().fold(f64::MIN, f64::max);
            let total: f64 = scores.iter().map(|s| (s - top).exp()).sum();
            for (s, v) in scores.iter().zip(&st.values) {
                let p = (s - top).exp() / total;
                for d in 0..width {
                    mixed[head * width + d] += p * v[kv + d];
                }
            }
        }
        let mut out = self.o.apply(&mixed);
        add_bias(&mut out, &self.o_bias);
        out
    }
}

impl Mlp {
    fn apply(&self, h: &[f64]) -> Vec<f64> {
        let mut act = self.up.apply(h);
        add_bias(&mut act, &self.up_bias);
        relu_sqr(&mut act);
        let mut out = self.down.apply(&act);
        add_bias(&mut out, &self.down_bias);
        out
    }
}

impl Moe {
    /// The experts picked for `h`, best first, with their weights.
    fn route(&self, h: &[f64], norm: bool, scale: f32) -> Vec<(usize, f64)> {
        let probs: Vec<f64> = self
            .router
            .apply(h)
            .iter()
            .map(|l| 1.0 / (1.0 + (-l).exp()))
            .collect();
        // The bias steers the selection only; the weights stay unbiased.
        let mut order: Vec<usize> = (0..EXPERTS).collect();
        let biased = |e: usize| probs[e] + f64::from(self.select_bias[e]);
        order.sort_by(|a, b| biased(*b).total_cmp(&biased(*a)));
        order.truncate(self.n_used);
        let total: f64 = order.iter().map(|e| probs[*e]).sum();
        order
            .into_iter()
            .map(|e| {
                let mut w = probs[e];
                if norm {
                    w /= total.max(6.103515625e-5);
                }
                if scale != 0.0 && scale != 1.0 {
                    w *= f64::from(scale);
                }
                (e, w)
            })
            .collect()
    }

    fn apply(&self, h: &[f64], norm: bool, scale: f32) -> Vec<f64> {
        let latent = match &self.latent {
            Some((down, _)) => down.apply(h),
            None => h.to_vec(),
        };
        let mut mixed = vec![0.0; latent.len()];
        for (e, weight) in self.route(h, norm, scale) {
            let mut act = self.up[e].apply(&latent);
            relu_sqr(&mut act);
            for (m, v) in mixed.iter_mut().zip(self.down[e].apply(&act)) {
                *m += weight * v;
            }
        }
        let mut out = match &self.latent {
            Some((_, up)) => up.apply(&mixed),
            None => mixed,
        };
        // The shared expert reads the full-width activations.
        for (o, s) in out.iter_mut().zip(self.shared.apply(h)) {
            *o += s;
        }
        out
    }
}

fn open(name: &str, net: &Net) -> GgufFile {
    GgufFile::open(&write_temp(name, &net.gguf())).unwrap()
}

#[track_caller]
fn assert_close(got: &[f32], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    // A reference this flat would agree with almost any engine.
    assert!(scale > 0.05, "{what}: reference logits are degenerate");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (f64::from(*g) - w).abs() <= 2e-4 * (1.0 + scale),
            "{what}[{i}]: engine {g} vs reference {w}"
        );
    }
}

const TOKENS: [u32; 9] = [3, 1, 4, 1, 5, 9, 2, 6, 5];

/// Decode token by token, then prefill a prefix in one batch and decode the
/// rest: both must follow the reference, which also proves the batch leaves
/// the conv windows, scan states and KV rows a later token needs.
fn check_against_reference(name: &str, net: &Net) {
    let f = open(name, net);
    let model = Model::load(&f).unwrap();
    let want = net.logits(&TOKENS, half_queries());

    let mut s = model.new_session(32);
    for (i, &t) in TOKENS.iter().enumerate() {
        let got = model.forward(t, &mut s).unwrap();
        assert_close(&got, &want[i], &format!("{name} decode step {i}"));
    }

    for split in [1, 4, TOKENS.len()] {
        let mut s = model.new_session(32);
        let got = model.forward_prompt(&TOKENS[..split], &mut s).unwrap();
        assert_close(
            &got,
            &want[split - 1],
            &format!("{name} prefill of {split}"),
        );
        for (i, &t) in TOKENS.iter().enumerate().skip(split) {
            let got = model.forward(t, &mut s).unwrap();
            assert_close(
                &got,
                &want[i],
                &format!("{name} step {i} after prefill of {split}"),
            );
        }
    }
}

#[test]
fn dense_hybrid_follows_the_reference_graph() {
    check_against_reference("nemotron-h-dense", &dense_hybrid());
}

/// The head width of the real checkpoints, the one the GPU attention
/// kernels accept: next to a GPU the prompt's rows attend there, while a
/// decoded token still attends on the host.
#[test]
fn wide_heads_follow_the_reference_graph() {
    check_against_reference("nemotron-h-wide", &dense_hybrid_with(WIDE));
}

#[test]
fn routed_hybrid_follows_the_reference_graph() {
    check_against_reference("nemotron-h-moe", &moe_hybrid());
}

#[test]
fn per_block_expert_shapes_follow_the_reference_graph() {
    check_against_reference("nemotron-h-puzzle", &puzzle_hybrid());
}

/// The reference only proves the selection bias if the bias decides a pick
/// somewhere in the test data; make sure it does.
#[test]
fn the_selection_bias_decides_a_pick_in_the_test_data() {
    let net = moe_hybrid();
    let Block::Moe(first) = &net.blocks[1].1 else {
        panic!("block 1 is routed");
    };
    let unbiased = Moe {
        router: first.router.clone(),
        select_bias: vec![0.0; EXPERTS],
        latent: None,
        up: Vec::new(),
        down: Vec::new(),
        shared: mlp(&mut Rng(1), HIDDEN, SHARED_FFN, false),
        n_used: first.n_used,
    };
    let mut rng = Rng(99);
    let picks = |m: &Moe, h: &[f64]| -> Vec<usize> {
        let mut p: Vec<usize> = m.route(h, false, 0.0).into_iter().map(|(e, _)| e).collect();
        p.sort_unstable();
        p
    };
    let differs = (0..64).any(|_| {
        let h: Vec<f64> = (0..HIDDEN)
            .map(|_| f64::from(rng.next_f32() * 10.0))
            .collect();
        picks(first, &h) != picks(&unbiased, &h)
    });
    assert!(differs, "the selection bias never changes a pick");
}

#[test]
fn config_reads_the_trunk_from_per_block_arrays() {
    let f = open("nemotron-h-cfg", &moe_hybrid());
    let c = Config::from_gguf(&f).unwrap();
    assert_eq!(c.architecture, Architecture::NemotronHMoe);
    assert_eq!(c.capability().support, ModelSupport::Experimental);
    // Six blocks in the file, the last one a draft head that is not run.
    assert_eq!(c.n_layers, 5);
    assert!(!c.nextn);
    assert_eq!(
        (c.n_heads, c.n_kv_heads, c.head_dim),
        (HEADS as u32, KV_HEADS as u32, NARROW as u32)
    );
    assert_eq!(c.rope_dim, 0);
    let ssm = c.ssm.as_ref().unwrap();
    assert_eq!(ssm.conv_channels(), CHANNELS);
    assert_eq!(c.ssm_state_elems(), D_INNER * D_STATE);
    let moe = c.moe.as_ref().unwrap();
    assert_eq!((moe.n_expert, moe.n_used, moe.expert_ffn), (4, 2, 8));
    assert!(moe.weights_norm);
    assert_eq!(moe.weights_scale, 2.5);

    let model = Model::load(&f).unwrap();
    assert_eq!(model.kv_layer_count(), 1);
    assert_eq!(model.ssm_layer_count(), 2);
    assert!(!model.supports_multi());

    let dense = Config::from_gguf(&open("nemotron-h-cfg-dense", &dense_hybrid())).unwrap();
    assert_eq!(dense.architecture, Architecture::NemotronH);
    assert_eq!(dense.n_layers, 6);
    assert_eq!(dense.ffn_hidden, 16);
    assert!(dense.moe.is_none());
    assert!(dense.has_attn_bias);
}

/// What the serving layer relies on: a snapshot of the recurrent state plus
/// a KV truncation is the session at that prefix, exactly.
#[test]
fn a_recurrent_snapshot_restores_the_prefix() {
    let f = open("nemotron-h-snap", &dense_hybrid());
    let model = Model::load(&f).unwrap();
    let mut s = model.new_session(32);
    model.forward_prompt(&TOKENS[..3], &mut s).unwrap();
    let snapshot = s.ssm.as_ref().expect("recurrent session").snapshot();
    let first = model.forward(TOKENS[3], &mut s).unwrap();
    model.forward(TOKENS[4], &mut s).unwrap();

    s.ssm.as_mut().unwrap().restore(&snapshot);
    s.truncate(3);
    assert_eq!(model.forward(TOKENS[3], &mut s).unwrap(), first);
}

/// Armed rollback slots record the state after every row of a batch, so a
/// partial accept restores one slot instead of replaying the prefix.
#[test]
fn a_rollback_slot_holds_the_state_after_its_row() {
    let net = dense_hybrid();
    let f = open("nemotron-h-slots", &net);
    let model = Model::load(&f).unwrap();
    let want = net.logits(&TOKENS, half_queries());

    let mut s = model.new_session(32);
    model.forward_prompt(&TOKENS[..2], &mut s).unwrap();
    s.ssm.as_mut().unwrap().arm_slots(3);
    model.forward_batch(&TOKENS[2..5], &mut s).unwrap();
    // Keep rows 0 and 1 of the batch: tokens 2 and 3.
    s.ssm.as_mut().unwrap().restore_slot(1);
    s.truncate(4);
    for (i, &t) in TOKENS.iter().enumerate().skip(4) {
        let got = model.forward(t, &mut s).unwrap();
        assert_close(&got, &want[i], &format!("step {i} after the rollback"));
    }
}

#[test]
fn a_block_with_no_operator_tensors_is_refused() {
    let mut net = dense_hybrid();
    net.blocks[1].1 = Block::Bare;
    let err = Model::load(&open("nemotron-h-bare", &net))
        .err()
        .expect("a block of a norm alone loads");
    assert!(
        format!("{err:#}").contains("blk.1 carries no Mamba2, attention or feed-forward"),
        "unexpected error: {err:#}"
    );
}

/// The dense Minitron generation shares the name and nothing else; it must
/// say why it does not load rather than fail on a missing tensor.
#[test]
fn the_dense_generation_is_refused_with_its_reason() {
    let bytes = tiny_model("nemotron", false);
    let legacy = GgufFile::open(&write_temp("nemotron-legacy", &bytes)).unwrap();
    let err = Model::load(&legacy).err().expect("legacy nemotron loads");
    assert!(
        format!("{err:#}").contains("LayerNorm with bias"),
        "unexpected error: {err:#}"
    );
}
