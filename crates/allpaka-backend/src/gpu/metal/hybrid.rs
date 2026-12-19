//! Nemotron-H as one submission: Mamba2, ReLU^2 and attention blocks over a
//! batch of rows, from the embedded tokens to the last row's logits.
//!
//! The same encoder serves decode (one row) and prefill (a chunk). Nothing
//! returns to the host between blocks, so a token costs one wait.

use super::*;

/// A projection of a hybrid pass: type, bytes, input width, output width.
pub type HybridMat<'a> = (GgmlType, &'a [u8], usize, usize);

/// Mamba2 geometry shared by every recurrent block of a model.
#[derive(Clone, Copy, Debug)]
pub struct MambaShape {
    pub d_inner: usize,
    pub d_state: usize,
    pub n_head: usize,
    pub n_group: usize,
    pub d_conv: usize,
}

/// Float offsets of one Mamba2 block's small vectors in the constants region.
#[derive(Clone, Copy, Debug)]
pub struct MambaConsts {
    /// `[d_conv][channels]`, oldest tap first.
    pub taps: usize,
    pub conv_bias: usize,
    pub dt_bias: usize,
    pub a: usize,
    pub d: usize,
    pub norm: usize,
}

pub enum HybridOp<'a> {
    Mamba {
        w_in: HybridMat<'a>,
        w_out: HybridMat<'a>,
        consts: MambaConsts,
        /// Float offsets into the SSM region.
        conv_off: usize,
        state_off: usize,
    },
    Relu2 {
        up: HybridMat<'a>,
        down: HybridMat<'a>,
    },
    /// Attention without RoPE, biases or QK norms.
    Attention {
        wq: HybridMat<'a>,
        wk: HybridMat<'a>,
        wv: HybridMat<'a>,
        wo: HybridMat<'a>,
        k_off: usize,
        v_off: usize,
    },
}

/// One block: `x += op(rmsnorm(x) * norm)`, `norm` a constants offset.
pub struct HybridLayer<'a> {
    pub norm: usize,
    pub op: HybridOp<'a>,
}

/// Every block of a Nemotron-H model over `m` consecutive tokens, as one
/// submission. The conv windows, scan states and KV cache advance in place.
pub struct HybridReq<'a> {
    /// Embedded rows, `[m][hidden]`.
    pub xs: &'a [f32],
    pub m: usize,
    pub hidden: usize,
    pub pos: usize,
    pub eps: f32,
    pub consts: &'a SharedRegion,
    pub ssm: &'a SharedRegion,
    pub cache: &'a SharedRegion,
    pub mamba: MambaShape,
    pub kv_dim: usize,
    pub head_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub layers: &'a [HybridLayer<'a>],
    /// Constants offset of the final norm.
    pub output_norm: usize,
    /// With a head, the last row's logits come back; without one, the
    /// residual rows before the final norm.
    pub head: Option<HybridMat<'a>>,
}

#[repr(C)]
struct MambaArgs {
    d_inner: u32,
    d_in: u32,
    channels: u32,
    bc: u32,
    n_head: u32,
    head_dim: u32,
    heads_per_group: u32,
    group_dim: u32,
    d_conv: u32,
    m: u32,
    eps: f32,
    taps: u32,
    conv_bias: u32,
    dt_bias: u32,
    a: u32,
    d: u32,
    norm: u32,
    pad: u32,
    conv_off: u64,
    state_off: u64,
}

/// State floats per channel the scan kernel is written for.
const SCAN_STATE: usize = 128;
/// Channels one SIMD group of the scan carries.
const SCAN_CHANNELS: usize = 8;

/// Longest batch of one submission: past this a pass would hold the GPU for
/// seconds, so it goes block by block instead.
const MAX_ROWS: usize = 4096;

/// A projection resolved for the batch size.
struct Proj {
    mat: MatRef,
    n_in: usize,
    n_out: usize,
    tile: Option<ProjectionTile>,
    /// One pipeline for a tile, else one per `tiles_for(m)` entry.
    states: Vec<ComputePipelineState>,
}

enum Op {
    Mamba {
        w_in: Proj,
        w_out: Proj,
        args: MambaArgs,
    },
    Relu2 {
        up: Proj,
        down: Proj,
    },
    Attention {
        qkv: [Proj; 3],
        wo: Proj,
        k_off: usize,
        v_off: usize,
    },
}

fn set<T>(enc: &metal::ComputeCommandEncoderRef, index: u64, value: &T) {
    enc.set_bytes(
        index,
        std::mem::size_of::<T>() as u64,
        (value as *const T).cast(),
    );
}

fn resolve_proj(gpu: &mut Gpu, w: &HybridMat, n_in: usize, m: usize) -> Option<Proj> {
    let &(ty, bytes, width, n_out) = w;
    if width != n_in {
        return None;
    }
    let mat = resolve(gpu, ty, bytes)?;
    let tile = ProjectionTile::for_batch(ty, n_in, m);
    let mut states = Vec::new();
    match &tile {
        Some(tile) => states.push(gpu.pipeline(tile.kernel, 1, 1)?.to_owned()),
        None => {
            for (_, rows) in tiles_for(m) {
                states.push(
                    gpu.pipeline(mat.kernel, rows, lanes_per_row(ty, n_in))?
                        .to_owned(),
                );
            }
        }
    }
    Some(Proj {
        mat,
        n_in,
        n_out,
        tile,
        states,
    })
}

impl Proj {
    /// `y[y_at..] = w * y[x_at..]` for `m` rows; offsets in floats.
    fn encode(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        gpu: &Gpu,
        x_at: usize,
        y_at: usize,
        m: usize,
    ) {
        enc.set_buffer(0, Some(&gpu.chunks[self.mat.chunk].buf), 0);
        set(enc, 3, &(self.n_in as u32));
        set(enc, 4, &(self.n_out as u32));
        set(enc, 5, &self.mat.w_off);
        let bind = |row: usize| {
            enc.set_buffer(1, Some(&gpu.y_arena), ((x_at + row * self.n_in) * 4) as u64);
            enc.set_buffer(
                2,
                Some(&gpu.y_arena),
                ((y_at + row * self.n_out) * 4) as u64,
            );
        };
        if let Some(tile) = self.tile {
            enc.set_compute_pipeline_state(&self.states[0]);
            bind(0);
            tile.dispatch(enc, self.n_out, m);
            return;
        }
        for ((row, _), state) in tiles_for(m).into_iter().zip(&self.states) {
            enc.set_compute_pipeline_state(state);
            bind(row);
            dispatch_mv(enc, self.mat.ty, self.n_in, self.n_out);
        }
    }
}

/// The causal attention kernel over tiles of rows, and its tile height.
fn attend_tile(req: &HybridReq) -> (&'static str, u64) {
    if req.head_dim == 64 {
        ("attend_mm64", 8)
    } else {
        attend_mm_kernel(req.m)
    }
}

/// The tiled kernels read whole groups of eight positions, so both spans
/// must extend that far inside the cache. One row is faster on its own.
fn tiles_fit(req: &HybridReq, k_off: usize, v_off: usize) -> bool {
    let span = (req.pos + req.m).next_multiple_of(8) * req.kv_dim;
    req.m > 1 && attend_mm() && (k_off.max(v_off) + span) * 2 <= req.cache.len
}

/// Run the pass. `Ok(None)` declines before anything is written; `Err` means
/// the command failed after the session state may have changed.
pub fn hybrid_forward(req: &HybridReq) -> Result<Option<Vec<f32>>, &'static str> {
    let Some(mut gpu) = lock_gpu() else {
        return Ok(None);
    };
    let done = match plan(&mut gpu, req) {
        Some((ops, head)) => run(&mut gpu, req, &ops, head.as_ref()).map(Some),
        None => Ok(None),
    };
    // A single row with logits is a decode step, the unit `bench` and the
    // paired runs check GPU coverage in.
    if req.m == 1 && req.head.is_some() {
        DECODE_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
        let counter = if matches!(done, Ok(Some(_))) {
            &DECODE_SUCCESSES
        } else {
            &DECODE_DECLINES
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }
    done
}

fn plan(gpu: &mut Gpu, req: &HybridReq) -> Option<(Vec<Op>, Option<Proj>)> {
    let (m, hidden, s) = (req.m, req.hidden, &req.mamba);
    if m == 0
        || m > MAX_ROWS
        || req.xs.len() != m.checked_mul(hidden)?
        || s.n_head == 0
        || s.n_group == 0
    {
        return None;
    }
    let bc = s.n_group * s.d_state;
    let channels = s.d_inner + 2 * bc;
    let head_dim = s.d_inner / s.n_head;
    if s.d_state != SCAN_STATE
        || s.d_inner % s.n_head != 0
        || head_dim % SCAN_CHANNELS != 0
        || s.n_head % s.n_group != 0
        || !(2..=8).contains(&s.d_conv)
    {
        return None;
    }
    let fits = |region: &SharedRegion, at: usize, n: usize, size: usize| {
        at.checked_add(n)
            .and_then(|end| end.checked_mul(size))
            .is_some_and(|end| end <= region.len)
    };
    // The shaders take constants offsets as `uint`.
    if req.consts.len / 4 > u32::MAX as usize || !fits(req.consts, req.output_norm, hidden, 4) {
        return None;
    }
    let mut ops = Vec::with_capacity(req.layers.len());
    for layer in req.layers {
        if !fits(req.consts, layer.norm, hidden, 4) {
            return None;
        }
        ops.push(match &layer.op {
            HybridOp::Mamba {
                w_in,
                w_out,
                consts: c,
                conv_off,
                state_off,
            } => {
                let d_in = s.d_inner + channels + s.n_head;
                if w_in.3 != d_in
                    || w_out.3 != hidden
                    || !fits(req.ssm, *conv_off, (s.d_conv - 1) * channels, 4)
                    || !fits(req.ssm, *state_off, s.d_inner * s.d_state, 4)
                    || [
                        (c.taps, s.d_conv * channels),
                        (c.conv_bias, channels),
                        (c.dt_bias, s.n_head),
                        (c.a, s.n_head),
                        (c.d, s.n_head),
                        (c.norm, s.d_inner),
                    ]
                    .iter()
                    .any(|&(at, n)| !fits(req.consts, at, n, 4))
                {
                    return None;
                }
                Op::Mamba {
                    w_in: resolve_proj(gpu, w_in, hidden, m)?,
                    w_out: resolve_proj(gpu, w_out, s.d_inner, m)?,
                    args: MambaArgs {
                        d_inner: s.d_inner as u32,
                        d_in: d_in as u32,
                        channels: channels as u32,
                        bc: bc as u32,
                        n_head: s.n_head as u32,
                        head_dim: head_dim as u32,
                        heads_per_group: (s.n_head / s.n_group) as u32,
                        group_dim: (s.d_inner / s.n_group) as u32,
                        d_conv: s.d_conv as u32,
                        m: m as u32,
                        eps: req.eps,
                        taps: c.taps as u32,
                        conv_bias: c.conv_bias as u32,
                        dt_bias: c.dt_bias as u32,
                        a: c.a as u32,
                        d: c.d as u32,
                        norm: c.norm as u32,
                        pad: 0,
                        conv_off: *conv_off as u64,
                        state_off: *state_off as u64,
                    },
                }
            }
            HybridOp::Relu2 { up, down } => {
                if down.3 != hidden {
                    return None;
                }
                Op::Relu2 {
                    up: resolve_proj(gpu, up, hidden, m)?,
                    down: resolve_proj(gpu, down, up.3, m)?,
                }
            }
            HybridOp::Attention {
                wq,
                wk,
                wv,
                wo,
                k_off,
                v_off,
            } => {
                let q_dim = req.n_heads * req.head_dim;
                let rows = req.pos.checked_add(m)?.checked_mul(req.kv_dim)?;
                if req.n_kv_heads == 0
                    || req.n_heads % req.n_kv_heads != 0
                    || !matches!(req.head_dim, 64 | 128)
                    || req.kv_dim != req.n_kv_heads * req.head_dim
                    || (wq.3, wk.3, wv.3, wo.3) != (q_dim, req.kv_dim, req.kv_dim, hidden)
                    || !fits(req.cache, *k_off, rows, 2)
                    || !fits(req.cache, *v_off, rows, 2)
                {
                    return None;
                }
                Op::Attention {
                    qkv: [
                        resolve_proj(gpu, wq, hidden, m)?,
                        resolve_proj(gpu, wk, hidden, m)?,
                        resolve_proj(gpu, wv, hidden, m)?,
                    ],
                    wo: resolve_proj(gpu, wo, q_dim, m)?,
                    k_off: *k_off,
                    v_off: *v_off,
                }
            }
        });
    }
    let head = match &req.head {
        Some(w) => Some(resolve_proj(gpu, w, hidden, 1)?),
        None => None,
    };
    for name in [
        "norm_rows",
        "mamba_conv",
        "mamba_window",
        "mamba_scan",
        "mamba_group_norm",
        "relu_sqr",
        "store_kv_rows",
        attend_kernel(req.head_dim),
        attend_tile(req).0,
    ] {
        gpu.pipeline(name, 1, 1)?;
    }
    Some((ops, head))
}

fn run(
    gpu: &mut Gpu,
    req: &HybridReq,
    ops: &[Op],
    head: Option<&Proj>,
) -> Result<Vec<f32>, &'static str> {
    let (m, hidden) = (req.m, req.hidden);
    let align = |n: usize| (n + 63) & !63;
    // Arena plan, in floats: the residual, the normed rows, the block's
    // output, two scratch areas and the logits.
    let (mut wide, mut second) = (0, 0);
    for op in ops {
        let (a, b) = match op {
            Op::Mamba { w_in, args, .. } => (
                align(m * w_in.n_out) + align(m * args.channels as usize),
                m * args.d_inner as usize,
            ),
            Op::Relu2 { up, .. } => (m * up.n_out, 0),
            Op::Attention { qkv, .. } => (
                qkv.iter().map(|p| align(m * p.n_out)).sum(),
                m * qkv[0].n_out,
            ),
        };
        wide = wide.max(align(a));
        second = second.max(align(b));
    }
    let x_at = 0;
    let h_at = align(m * hidden);
    let out_at = h_at + align(m * hidden);
    let a_at = out_at + align(m * hidden);
    let b_at = a_at + wide;
    let logits_at = b_at + second;
    gpu.ensure_arenas(
        4,
        (logits_at + align(head.map_or(0, |head| head.n_out))) * 4,
    );
    let gpu = &*gpu;
    // SAFETY: the arena was just sized past `m * hidden` floats and is idle
    // while this thread holds the GPU lock; `xs` has exactly that many.
    unsafe {
        std::ptr::copy_nonoverlapping(
            req.xs.as_ptr(),
            (gpu.y_arena.contents() as *mut f32).add(x_at),
            m * hidden,
        );
    }

    let y = &gpu.y_arena;
    let at = |floats: usize| (floats * 4) as u64;
    let group = |n: usize| MTLSize::new(n as u64, 1, 1);
    objc::rc::autoreleasepool(|| {
        let t_encode = std::time::Instant::now();
        let mut dispatches = 0u64;
        let cmd = gpu.queue.new_command_buffer();
        let enc =
            cmd.compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent);
        let pipe = |name: &'static str| {
            enc.set_compute_pipeline_state(&gpu.pipelines[&(name, 1, 1)]);
        };
        let sync = || enc.memory_barrier_with_resources(&[y]);
        // Adds the previous block's output to the residual, then norms it.
        let norm = |weights: usize, add: bool| {
            pipe("norm_rows");
            enc.set_buffer(0, Some(y), at(x_at));
            enc.set_buffer(1, Some(y), at(out_at));
            enc.set_buffer(2, Some(y), at(h_at));
            enc.set_buffer(3, Some(&req.consts.buf), at(weights));
            set(enc, 4, &(hidden as u32));
            set(enc, 5, &req.eps);
            set(enc, 6, &u32::from(add));
            enc.dispatch_thread_groups(group(m), group(256));
            sync();
        };
        for (i, (layer, op)) in req.layers.iter().zip(ops).enumerate() {
            norm(layer.norm, i > 0);
            match op {
                Op::Mamba { w_in, w_out, args } => {
                    let channels = args.channels as usize;
                    let xbc_at = a_at + align(m * w_in.n_out);
                    w_in.encode(enc, gpu, h_at, a_at, m);
                    sync();
                    pipe("mamba_conv");
                    enc.set_buffer(0, Some(y), at(a_at));
                    enc.set_buffer(1, Some(y), at(xbc_at));
                    enc.set_buffer(2, Some(&req.ssm.buf), 0);
                    enc.set_buffer(3, Some(&req.consts.buf), 0);
                    set(enc, 4, args);
                    enc.dispatch_thread_groups(
                        MTLSize::new(channels.div_ceil(256) as u64, m as u64, 1),
                        group(256),
                    );
                    enc.memory_barrier_with_resources(&[y, &req.ssm.buf]);
                    // The window and the scan touch disjoint parts of the
                    // session state, so they run together.
                    pipe("mamba_window");
                    enc.set_buffer(0, Some(y), at(a_at));
                    enc.set_buffer(1, Some(&req.ssm.buf), 0);
                    set(enc, 2, args);
                    enc.dispatch_thread_groups(group(channels.div_ceil(256)), group(256));
                    pipe("mamba_scan");
                    enc.set_buffer(0, Some(&req.ssm.buf), 0);
                    enc.set_buffer(1, Some(y), at(a_at));
                    enc.set_buffer(2, Some(y), at(xbc_at));
                    enc.set_buffer(3, Some(y), at(b_at));
                    enc.set_buffer(4, Some(&req.consts.buf), 0);
                    set(enc, 5, args);
                    enc.dispatch_thread_groups(
                        group((args.d_inner as usize).div_ceil(4 * SCAN_CHANNELS)),
                        group(128),
                    );
                    enc.memory_barrier_with_resources(&[y, &req.ssm.buf]);
                    pipe("mamba_group_norm");
                    enc.set_buffer(0, Some(y), at(b_at));
                    enc.set_buffer(1, Some(&req.consts.buf), 0);
                    set(enc, 2, args);
                    enc.dispatch_thread_groups(
                        MTLSize::new(req.mamba.n_group as u64, m as u64, 1),
                        group(128),
                    );
                    sync();
                    w_out.encode(enc, gpu, b_at, out_at, m);
                    dispatches += 7;
                }
                Op::Relu2 { up, down } => {
                    up.encode(enc, gpu, h_at, a_at, m);
                    sync();
                    let n = m * up.n_out;
                    pipe("relu_sqr");
                    enc.set_buffer(0, Some(y), at(a_at));
                    set(enc, 1, &(n as u32));
                    enc.dispatch_thread_groups(group(n.div_ceil(256)), group(256));
                    sync();
                    down.encode(enc, gpu, a_at, out_at, m);
                    dispatches += 4;
                }
                Op::Attention {
                    qkv,
                    wo,
                    k_off,
                    v_off,
                } => {
                    let k_at = a_at + align(m * qkv[0].n_out);
                    let v_at = k_at + align(m * qkv[1].n_out);
                    for (p, to) in qkv.iter().zip([a_at, k_at, v_at]) {
                        p.encode(enc, gpu, h_at, to, m);
                    }
                    sync();
                    pipe("store_kv_rows");
                    for (from, off) in [(k_at, *k_off), (v_at, *v_off)] {
                        let n = m * req.kv_dim;
                        enc.set_buffer(0, Some(y), at(from));
                        enc.set_buffer(1, Some(&req.cache.buf), 0);
                        set(enc, 2, &((off + req.pos * req.kv_dim) as u64));
                        set(enc, 3, &(n as u32));
                        enc.dispatch_thread_groups(group(n.div_ceil(256)), group(256));
                    }
                    enc.memory_barrier_with_resources(&[y, &req.cache.buf]);
                    let one = |row: usize| AttnReq {
                        cache: req.cache,
                        k_off: *k_off,
                        v_off: *v_off,
                        q: &[],
                        kv_dim: req.kv_dim,
                        head_dim: req.head_dim,
                        n_q_heads: req.n_heads,
                        group: req.n_heads / req.n_kv_heads,
                        n_pos: req.pos + row + 1,
                        scale: 1.0 / (req.head_dim as f32).sqrt(),
                    };
                    if tiles_fit(req, *k_off, *v_off) {
                        let (kernel, rows) = attend_tile(req);
                        let a = one(0);
                        pipe(kernel);
                        enc.set_buffer(0, Some(&req.cache.buf), 0);
                        enc.set_buffer(1, Some(&req.cache.buf), 0);
                        enc.set_buffer(2, Some(y), at(a_at));
                        enc.set_buffer(3, Some(y), at(b_at));
                        set(enc, 4, &(a.kv_dim as u32));
                        set(enc, 5, &(a.head_dim as u32));
                        set(enc, 6, &(req.pos as u32));
                        set(enc, 7, &(a.group as u32));
                        set(enc, 8, &a.scale);
                        set(enc, 9, &(a.k_off as u64));
                        set(enc, 10, &(a.v_off as u64));
                        set(enc, 11, &(a.n_q_heads as u32));
                        set(enc, 12, &(m as u32));
                        enc.dispatch_thread_groups(
                            MTLSize::new(a.n_q_heads as u64, (m as u64).div_ceil(rows), 1),
                            group(128),
                        );
                        dispatches += 1;
                    } else {
                        for row in 0..m {
                            let skip = row * qkv[0].n_out;
                            encode_attend_from(
                                enc,
                                gpu,
                                &one(row),
                                y,
                                (a_at + skip) * 4,
                                (b_at + skip) * 4,
                            );
                        }
                        dispatches += m as u64;
                    }
                    sync();
                    wo.encode(enc, gpu, b_at, out_at, m);
                    dispatches += 7;
                }
            }
            sync();
        }
        norm(req.output_norm, !ops.is_empty());
        if let Some(head) = head {
            head.encode(enc, gpu, h_at + (m - 1) * hidden, logits_at, 1);
        }
        enc.end_encoding();
        ENCODE_NS.fetch_add(t_encode.elapsed().as_nanos() as u64, Ordering::Relaxed);

        let t_wait = std::time::Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        note_gpu_times(cmd);
        WAIT_NS.fetch_add(t_wait.elapsed().as_nanos() as u64, Ordering::Relaxed);
        CALLS.fetch_add(1, Ordering::Relaxed);
        DISPATCHES.fetch_add(dispatches, Ordering::Relaxed);
        if crate::command::command_failed(cmd) {
            return Err("hybrid pass failed on the GPU");
        }
        let (from, n) = match head {
            Some(head) => (logits_at, head.n_out),
            None => (x_at, m * hidden),
        };
        let mut out = vec![0f32; n];
        // SAFETY: the command completed, the arena is still locked, and the
        // plan above reserved `n` floats at `from`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (gpu.y_arena.contents() as *const f32).add(from),
                out.as_mut_ptr(),
                n,
            );
        }
        Ok(out)
    })
}
