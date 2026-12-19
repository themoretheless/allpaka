//! Device-resident prefill: residual stream upload and readback, fused
//! attention and GDN blocks, and the dense feed-forward fast path.

use super::*;

/// Announce the identity of the next prefill chunk for graph replay: a hash
/// of everything a captured prefill bakes in besides the residual input
/// (chunk length, KV base and cache, RoPE table, model). 0 disables replay
/// for that chunk. Consumed by the next [`prefill_replay`] / [`prefill_begin`].
pub fn prefill_graph_key(key: u64) {
    let _ = with_gpu(|gpu| {
        gpu.pf_graph_want = key;
        Some(())
    });
}

pub fn prefill_begin(xs: &[f32]) -> Option<()> {
    with_gpu(|gpu| {
        gpu.ensure_prefill(xs.len())?;
        // Default: ggml shares the cudarc stream (no cross-stream waits).
        // ALLPAKA_PREFILL_DUAL=1 puts ggml on a private stream (slower).
        let dual = crate::runtime::get().cuda_prefill_dual;
        if dual {
            crate::gpu::cuda::ggml::clear_shared_for_prefill();
        }
        let want = std::mem::take(&mut gpu.pf_graph_want);
        // want == 0 (tiny chunks, unsupported models) leaves the graph state
        // alone, so a one-token step between two equal chunks keeps it.
        if pf_graph_on() && want != 0 && (gpu.pf_graph_key != want || gpu.pf_graph_len != xs.len())
        {
            // A different chunk: the old graph's baked state is stale. Capture
            // only after one uncaptured run of the new key, which settles the
            // arenas and weight caches (no allocation inside a capture).
            gpu.drop_pf_graph();
            gpu.pf_graph_key = want;
            gpu.pf_graph_len = xs.len();
            gpu.pf_graph_seen = 0;
            gpu.pf_graph_failed = false;
        }
        gpu.stream
            .memcpy_htod(xs, &mut gpu.pf_x.slice_mut(0..xs.len()))
            .ok()?;
        gpu.pf_active = true;
        gpu.pf_pending_add = None;
        gpu.pf_len = xs.len();
        gpu.pf_router = None;
        gpu.pf_rope_n = 0;
        gpu.pf_rope_src = 0;
        // Prefill kernels overwrite arena addresses a decode matvec may have
        // quantised; the Q8 cache is keyed by pointer, so drop it.
        gpu.invalidate_q8();
        if pf_graph_on()
            && !dual
            && want != 0
            && gpu.pf_graph.is_none()
            && gpu.pf_graph_seen >= 1
            && !gpu.pf_graph_failed
            && gpu
                .stream
                .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
                .is_ok()
        {
            gpu.pf_capturing = true;
            gpu.pf_capture_bad = false;
        }
        Some(())
    })
}

/// Replay a captured prefill. `None` means the caller should run the normal path.
pub fn prefill_replay(xs: &[f32]) -> Option<Vec<f32>> {
    if !pf_graph_on() {
        return None;
    }
    with_gpu(|gpu| {
        let want = gpu.pf_graph_want;
        if want == 0
            || gpu.pf_graph_key != want
            || gpu.pf_graph_len != xs.len()
            || gpu.pf_graph.is_none()
        {
            return Some(None);
        }
        gpu.pf_graph_want = 0;
        gpu.ensure_prefill(xs.len())?;
        gpu.stream
            .memcpy_htod(xs, &mut gpu.pf_x.slice_mut(0..xs.len()))
            .ok()?;
        gpu.invalidate_q8();
        gpu.pf_graph.as_ref()?.launch().ok()?;
        crate::gpu::cuda::ggml::sync();
        gpu.sync()?;
        let mut out = vec![0f32; xs.len()];
        gpu.stream
            .memcpy_dtoh(&gpu.pf_x.slice(0..xs.len()), &mut out)
            .ok()?;
        gpu.pf_rope_n = 0;
        gpu.pf_rope_src = 0;
        gpu.invalidate_q8();
        crate::gpu::cuda::ggml::bind_peer_stream(&gpu.stream);
        Some(Some(out))
    })
    .flatten()
}

pub(super) fn pf_graph_on() -> bool {
    crate::runtime::get().cuda_pf_graph
}

pub fn prefill_end_output(len: usize) -> Option<crate::activation::Activation> {
    let mut out = vec![0.0; len];
    prefill_end(&mut out)?;
    Some(out.into())
}

pub fn prefill_end(xs: &mut [f32]) -> Option<()> {
    with_gpu(|gpu| {
        if !gpu.pf_active || xs.len() != gpu.pf_len {
            return None;
        }
        gpu.pf_flush_add()?;
        gpu.pf_router = None;
        if gpu.pf_capturing {
            gpu.pf_capturing = false;
            // See decode_fused.rs: no zero variant; AUTO_FREE_ON_LAUNCH is a no-op here.
            let graph_flags =
                CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH;
            let captured = match gpu.stream.end_capture(graph_flags) {
                Ok(Some(g)) => {
                    crate::gpu::cuda::pdl::debug_report_graph("prefill graph", &g);
                    Some(g)
                }
                Ok(None) => {
                    eprintln!("cuda: prefill graph empty");
                    None
                }
                Err(e) => {
                    eprintln!("cuda: prefill end_capture failed: {e}");
                    None
                }
            };
            // Capture only recorded the chunk; run it once for real. On any
            // failure the caller falls back and recomputes the chunk.
            match captured {
                Some(g) if !gpu.pf_capture_bad && g.launch().is_ok() => {
                    static LOGGED: std::sync::atomic::AtomicU32 =
                        std::sync::atomic::AtomicU32::new(0);
                    if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3 {
                        eprintln!("cuda: prefill graph captured ({} floats)", gpu.pf_len);
                    }
                    gpu.pf_graph = Some(g);
                    gpu.pf_graph_len = gpu.pf_len;
                }
                _ => {
                    eprintln!("cuda: prefill graph capture discarded; chunk reruns");
                    gpu.drop_pf_graph();
                    gpu.pf_graph_failed = true;
                    gpu.pf_active = false;
                    return None;
                }
            }
        }
        if gpu.pf_len == gpu.pf_graph_len {
            // Only runs of the keyed chunk shape count toward capture.
            gpu.pf_graph_seen = gpu.pf_graph_seen.saturating_add(1);
        }
        // Drain ggml private queue before sharing cudarc again (graph capture).
        crate::gpu::cuda::ggml::sync();
        gpu.sync()?;
        gpu.stream
            .memcpy_dtoh(&gpu.pf_x.slice(0..xs.len()), xs)
            .ok()?;
        gpu.pf_active = false;
        gpu.invalidate_q8();
        // Re-install shared stream for decode CUDA graphs + FA-inline.
        crate::gpu::cuda::ggml::bind_peer_stream(&gpu.stream);
        Some(())
    })
}

pub fn prefill_abort() {
    let _ = with_gpu(|gpu| {
        if gpu.pf_capturing {
            // Discard a partial capture; the caller reruns the chunk.
            eprintln!("cuda: prefill graph capture aborted; chunk reruns uncaptured");
            gpu.pf_capturing = false;
            gpu.pf_graph_failed = true;
            let flags = CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH;
            let _ = gpu.stream.end_capture(flags);
            gpu.drop_pf_graph();
        }
        gpu.pf_active = false;
        gpu.pf_router = None;
        gpu.pf_pending_add = None;
        Some(())
    });
}

/// Copy the RoPE table into `x_arena[at..]` through page-locked staging, so
/// the copy is legal (and replayable) inside a prefill graph capture.
///
/// A captured graph re-reads its staging on every replay, so only a capture
/// writes `pf_rope_pinned`. Uncaptured chunks stage through `pf_rope_scratch`:
/// sharing one buffer let a 32..63-token chunk (no graph key, so the graph of
/// the larger chunk survives it) leave its own positions there, and the next
/// replay rotated its first rows by them.
/// Most sessions one batched decode step takes (llama's MMVQ batches up to 8).
pub const MULTI_MAX: usize = 8;

/// Stage a batched decode step before [`prefill_replay`] or [`prefill_begin`]:
/// each row's position into the page-locked buffer the step copies to the
/// device, and, when the captured graph for `key` is the live one, the RoPE
/// rows into the staging its captured copy re-reads.
pub fn multi_stage(key: u64, positions: &[u32], ropes: &[f32]) -> Option<()> {
    if positions.is_empty() || positions.len() > MULTI_MAX {
        return None;
    }
    with_gpu(|gpu| {
        if gpu.multi_dpos_pinned == 0 {
            // SAFETY: plain page-locked allocation of MULTI_MAX u32, written
            // below before any copy reads it; kept for the process.
            gpu.multi_dpos_pinned =
                unsafe { cudarc::driver::result::malloc_host(MULTI_MAX * 4, 0) }.ok()? as usize;
        }
        if gpu.multi_dpos_dev.is_none() {
            gpu.multi_dpos_dev = Some(gpu.stream.alloc_zeros::<u32>(MULTI_MAX).ok()?);
        }
        // A replay launched earlier may still be copying from the staging.
        gpu.stream.synchronize().ok()?;
        // SAFETY: the allocation above holds MULTI_MAX u32 and no copy reads
        // it now (synchronized).
        unsafe {
            std::slice::from_raw_parts_mut(gpu.multi_dpos_pinned as *mut u32, positions.len())
                .copy_from_slice(positions);
        }
        let (ptr, cap) = gpu.pf_rope_pinned;
        if key != 0
            && gpu.pf_graph_key == key
            && gpu.pf_graph.is_some()
            && ptr != 0
            && cap >= ropes.len()
        {
            // SAFETY: live page-locked staging of `cap` f32, idle (synchronized).
            unsafe {
                std::slice::from_raw_parts_mut(ptr as *mut f32, ropes.len()).copy_from_slice(ropes);
            }
        }
        Some(())
    })
}

fn upload_rope_pinned(gpu: &mut CudaGpu, rope: &[f32], at: usize) -> Option<()> {
    let for_graph = gpu.pf_capturing;
    let (mut ptr, cap) = if for_graph {
        gpu.pf_rope_pinned
    } else {
        gpu.pf_rope_scratch
    };
    if cap < rope.len() {
        if ptr != 0 {
            // A capture only starts with no graph alive and the stream
            // drained by the previous chunk, so nothing reads the old graph
            // staging any more (and a capturing stream must not be
            // synchronized). The scratch is read by this chunk's own copies.
            if !for_graph {
                let _ = gpu.stream.synchronize();
            }
            // SAFETY: `ptr` came from `malloc_host` below and, per the
            // above, no pending copy still reads it.
            unsafe {
                let _ = cudarc::driver::result::free_host(ptr as *mut std::ffi::c_void);
            }
        }
        let n = rope.len().next_power_of_two();
        // SAFETY: plain page-locked allocation of `n` f32, written below
        // before any read.
        ptr = unsafe { cudarc::driver::result::malloc_host(n * 4, 0) }.ok()? as usize;
        if for_graph {
            gpu.pf_rope_pinned = (ptr, n);
        } else {
            gpu.pf_rope_scratch = (ptr, n);
        }
    }
    // SAFETY: `ptr` is a live page-locked allocation of at least `rope.len()`
    // f32 (checked above) that no Rust reference aliases; the destination is
    // a sub-range of `x_arena` the caller sized with `ensure_arenas`.
    unsafe {
        let staging = std::slice::from_raw_parts_mut(ptr as *mut f32, rope.len());
        staging.copy_from_slice(rope);
        let stream = Arc::clone(&gpu.stream);
        let (base, g) = DevicePtr::device_ptr(&gpu.x_arena, &stream);
        drop(g);
        cudarc::driver::result::memcpy_htod_async(
            base + (at * 4) as u64,
            staging,
            stream.cu_stream(),
        )
        .ok()?;
    }
    Some(())
}

/// Dense fused prefill attention: keep activations on device (Metal-style).
/// No mid-layer D2H; Q/K RMSNorm + RoPE + store_kv + attend + WO + residual
/// and FFN-norm all stream-ordered. An empty return keeps the normalized
/// rows and optional router logits resident for the grouped FFN.
pub(super) fn try_prefill_attn_fused_dev(
    req: &PrefillAttnReq,
    fusion: &PrefillFusion<'_>,
) -> Option<Vec<f32>> {
    let hidden = req.hs.len() / req.m.max(1);
    let hd = req.head_dim;
    let m = req.m;
    let q_dim = req.n_heads * hd;
    let kv = req.n_kv_heads * hd;
    let rot = req.rot_dim.min(hd);
    if rot == 0 || rot % 2 != 0 {
        return None;
    }
    let pairs = rot / 2;
    if req.ropes.len() < m * pairs {
        return None;
    }
    // Flatten [[sin,cos]; ...] without copy when layout matches.
    // SAFETY: `[f32; 2]` has the size and alignment of two consecutive `f32`s with no
    // padding, so `req.ropes` is a valid `[f32]` of twice its length. We read
    // `m * pairs * 2` floats, and `req.ropes.len() >= m * pairs` was checked just above.
    // The slice borrows from `req`, which outlives this function, and is read-only.
    let rope_host: &[f32] =
        unsafe { std::slice::from_raw_parts(req.ropes.as_ptr() as *const f32, m * pairs * 2) };

    with_gpu(|gpu| {
        if !gpu.pf_active || gpu.pf_len < m * hidden {
            return None;
        }
        let q_at = 0usize;
        let k_at = q_at + m * q_dim;
        let v_at = k_at + m * kv;
        let attn_at = v_at + m * kv;
        let proj_at = attn_at + m * q_dim;
        let y_need = (proj_at + m * hidden) * 4;
        let rope_at = m * hidden;
        let qn_at = rope_at + m * pairs * 2;
        let kn_at = qn_at + hd;
        let x_need = (kn_at + hd) * 4;
        gpu.ensure_arenas(x_need, y_need)?;

        // attn RMSNorm: pf_x -> pf_hs
        {
            rmsnorm_pf_x_into_hs(gpu, fusion.attn_norm, hidden, m, req.eps)?;
        }
        let rope_src = rope_host.as_ptr() as usize;
        if gpu.pf_rope_n != rope_host.len() || gpu.pf_rope_src != rope_src {
            if gpu.pf_rope_src == 0 {
                upload_rope_pinned(gpu, rope_host, rope_at)?;
            } else {
                // A second table mid-chunk (Gemma 3's local layers): a plain
                // copy, so the pinned staging of a copy still in flight is
                // not overwritten.
                gpu.stream
                    .memcpy_htod(
                        rope_host,
                        &mut gpu.x_arena.slice_mut(rope_at..rope_at + rope_host.len()),
                    )
                    .ok()?;
            }
            gpu.pf_rope_n = rope_host.len();
            gpu.pf_rope_src = rope_src;
        }

        let (wq_c, wq_o) = resolve_w(gpu, req.wq.1)?;
        let (wk_c, wk_o) = resolve_w(gpu, req.wk.1)?;
        let (wv_c, wv_o) = resolve_w(gpu, req.wv.1)?;
        let (wo_c, wo_o) = resolve_w(gpu, req.wo.1)?;
        launch_gemm_dequant(
            gpu,
            &GemmReq {
                w: DevWeight {
                    ty: req.wq.0,
                    loc: WeightLoc {
                        chunk: wq_c,
                        off: wq_o,
                    },
                    n_in: hidden,
                    n_out: q_dim,
                },
                m,
                input: GemmInput::Prefill,
                y_off: q_at,
                reuse_x: false,
            },
        )?;
        launch_gemm_dequant(
            gpu,
            &GemmReq {
                w: DevWeight {
                    ty: req.wk.0,
                    loc: WeightLoc {
                        chunk: wk_c,
                        off: wk_o,
                    },
                    n_in: hidden,
                    n_out: kv,
                },
                m,
                input: GemmInput::Prefill,
                y_off: k_at,
                reuse_x: true,
            },
        )?;
        launch_gemm_dequant(
            gpu,
            &GemmReq {
                w: DevWeight {
                    ty: req.wv.0,
                    loc: WeightLoc {
                        chunk: wv_c,
                        off: wv_o,
                    },
                    n_in: hidden,
                    n_out: kv,
                },
                m,
                input: GemmInput::Prefill,
                y_off: v_at,
                reuse_x: true,
            },
        )?;

        crate::gpu::cuda::ggml::prepare_for_cudarc();
        let stream = Arc::clone(&gpu.stream);
        // Head-norm weights: persistent device copies (no per-layer H2D).
        let qn_dev = match req.q_norm {
            Some(wn) if wn.len() >= hd => Some(dev_f32(gpu, wn.as_ptr() as usize, &wn[..hd])?),
            Some(_) => return None,
            None => None,
        };
        let kn_dev = match req.k_norm {
            Some(wn) if wn.len() >= hd => Some(dev_f32(gpu, wn.as_ptr() as usize, &wn[..hd])?),
            Some(_) => return None,
            None => None,
        };
        if let Some((qb, kb, vb)) = req.attn_bias {
            // Persistent device copies, like the head norms. The per-layer
            // pageable H2D into `x_arena` this replaces was not replayable:
            // every layer shared one destination and the source was a host
            // temporary, so a replayed prefill graph did not add the bias the
            // uncaptured run added (qwen2 prefill logits changed from run to
            // run; ALLPAKA_PF_GRAPH=0 was stable).
            let qb_dev = dev_norm_bytes(gpu, qb, q_dim)?;
            let kb_dev = dev_norm_bytes(gpu, kb, kv)?;
            let vb_dev = dev_norm_bytes(gpu, vb, kv)?;
            let f = gpu.func_owned("add_bias_rows_f32")?;
            let (ybase, _yg) = DevicePtr::device_ptr(&gpu.y_arena, &stream);
            let m_u = m as u32;
            for (off, bp, n) in [
                (q_at, qb_dev, q_dim),
                (k_at, kb_dev, kv),
                (v_at, vb_dev, kv),
            ] {
                let n_u = n as u32;
                let cfg = LaunchConfig {
                    grid_dim: (n_u.div_ceil(256), m_u, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let xp = ybase + (off * 4) as u64;
                // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                unsafe {
                    stream
                        .launch_builder_pdl(&f)
                        .arg(&xp)
                        .arg(&bp)
                        .arg(&m_u)
                        .arg(&n_u)
                        .launch_pdl(cfg)
                }
                .ok()?;
            }
        }

        {
            let (ybase, _yg) = DevicePtr::device_ptr(&gpu.y_arena, &stream);
            let (xbase, _xg) = DevicePtr::device_ptr(&gpu.x_arena, &stream);

            // Batched decode rows store K per session below, after RoPE.
            let fused_nr = req.multi.is_none()
                && crate::runtime::get().cuda_pf_norm_rope
                && matches!(
                    (hd, rot),
                    (128, 128) | (128, 64) | (64, 64) | (256, 256) | (256, 128)
                );
            if fused_nr {
                // Q in place; K straight into the f16 cache (replaces the
                // separate norm, rope and K store_kv launches).
                let f = gpu.func_owned("prefill_norm_rope")?;
                let rp = xbase + (rope_at * 4) as u64;
                let (cache_p, cg) = DevicePtr::device_ptr(&req.cache.buf, &stream);
                drop(cg);
                let m_u = m as u32;
                let hd_u = hd as u32;
                let rot_u = rot as u32;
                let eps = req.eps;
                let kv_u = kv as u32;
                let pos_u = req.base as u32;
                for (at, heads, wn, store, coff) in [
                    (q_at, req.n_heads, qn_dev, 0u32, 0u64),
                    (k_at, req.n_kv_heads, kn_dev, 1u32, req.k_off as u64),
                ] {
                    let xp = ybase + (at * 4) as u64;
                    let wp = wn.unwrap_or(0);
                    let has = wn.is_some() as u32;
                    let heads_u = heads as u32;
                    let threads = (m * heads * 32) as u32;
                    let cfg = LaunchConfig {
                        grid_dim: (threads.div_ceil(128), 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                    unsafe {
                        stream
                            .launch_builder_pdl(&f)
                            .arg(&xp)
                            .arg(&wp)
                            .arg(&rp)
                            .arg(&cache_p)
                            .arg(&coff)
                            .arg(&m_u)
                            .arg(&heads_u)
                            .arg(&hd_u)
                            .arg(&rot_u)
                            .arg(&eps)
                            .arg(&has)
                            .arg(&kv_u)
                            .arg(&pos_u)
                            .arg(&store)
                            .launch_pdl(cfg)
                    }
                    .ok()?;
                }
                let f = gpu.func_owned("store_kv_batch_f16")?;
                let cfg = LaunchConfig {
                    grid_dim: (kv_u.div_ceil(256), m_u, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let v_off = req.v_off as u64;
                let vp = ybase + (v_at * 4) as u64;
                // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                unsafe {
                    stream
                        .launch_builder_pdl(&f)
                        .arg(&req.cache.buf)
                        .arg(&vp)
                        .arg(&v_off)
                        .arg(&kv_u)
                        .arg(&m_u)
                        .arg(&pos_u)
                        .launch_pdl(cfg)
                }
                .ok()?;
            }

            if !fused_nr && req.q_norm.is_some() {
                let f = gpu.func_owned("rmsnorm_f32")?;
                let n_u = hd as u32;
                let rows_u = (m * req.n_heads) as u32;
                let eps = req.eps;
                let cfg = LaunchConfig {
                    grid_dim: (rows_u, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let xp = ybase + (q_at * 4) as u64;
                let wp = qn_dev?;
                // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                unsafe {
                    stream
                        .launch_builder_pdl(&f)
                        .arg(&xp)
                        .arg(&wp)
                        .arg(&n_u)
                        .arg(&eps)
                        .arg(&rows_u)
                        .launch_pdl(cfg)
                }
                .ok()?;
            }
            if !fused_nr {
                let f = gpu.func_owned("rope_neox_batch")?;
                let m_u = m as u32;
                let heads_u = req.n_heads as u32;
                let hd_u = hd as u32;
                let rot_u = rot as u32;
                let cfg = LaunchConfig {
                    grid_dim: (heads_u, m_u, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let xp = ybase + (q_at * 4) as u64;
                let rp = xbase + (rope_at * 4) as u64;
                // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                unsafe {
                    stream
                        .launch_builder_pdl(&f)
                        .arg(&xp)
                        .arg(&rp)
                        .arg(&m_u)
                        .arg(&heads_u)
                        .arg(&hd_u)
                        .arg(&rot_u)
                        .launch_pdl(cfg)
                }
                .ok()?;
            }
            if !fused_nr && req.k_norm.is_some() {
                let f = gpu.func_owned("rmsnorm_f32")?;
                let n_u = hd as u32;
                let rows_u = (m * req.n_kv_heads) as u32;
                let eps = req.eps;
                let cfg = LaunchConfig {
                    grid_dim: (rows_u, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let xp = ybase + (k_at * 4) as u64;
                let wp = kn_dev?;
                // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                unsafe {
                    stream
                        .launch_builder_pdl(&f)
                        .arg(&xp)
                        .arg(&wp)
                        .arg(&n_u)
                        .arg(&eps)
                        .arg(&rows_u)
                        .launch_pdl(cfg)
                }
                .ok()?;
            }
            if !fused_nr {
                let f = gpu.func_owned("rope_neox_batch")?;
                let m_u = m as u32;
                let heads_u = req.n_kv_heads as u32;
                let hd_u = hd as u32;
                let rot_u = rot as u32;
                let cfg = LaunchConfig {
                    grid_dim: (heads_u, m_u, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let xp = ybase + (k_at * 4) as u64;
                let rp = xbase + (rope_at * 4) as u64;
                // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                unsafe {
                    stream
                        .launch_builder_pdl(&f)
                        .arg(&xp)
                        .arg(&rp)
                        .arg(&m_u)
                        .arg(&heads_u)
                        .arg(&hd_u)
                        .arg(&rot_u)
                        .launch_pdl(cfg)
                }
                .ok()?;
            }
            if let Some(rows) = req.multi {
                // One decode token per session: store its K/V in that
                // session's cache and attend over that cache alone.
                if rows.len() != m {
                    return None;
                }
                let f_store = gpu.func_owned("store_kv_pair_f16_dpos")?;
                let f_attn = gpu.func_owned("attend_gqa_batch")?;
                let kv_u = kv as u32;
                let one = 1u32;
                let kv_dim = req.kv_dim as u32;
                let head_dim = hd as u32;
                let n_q = req.n_heads as u32;
                let group = (req.n_heads / req.n_kv_heads.max(1)) as u32;
                let scale = req.scale;
                // Each row's position on the device, from the staging
                // `multi_stage` filled: the K/V stores and the FA mask read it
                // there, so a captured step replays at new positions (and the
                // bridge's host-written mask cannot race queued rows).
                if gpu.multi_dpos_pinned == 0 || rows.len() > MULTI_MAX {
                    return None;
                }
                let d_pos_base = {
                    let dev = gpu.multi_dpos_dev.as_ref()?;
                    let (p, dg) = DevicePtr::device_ptr(dev, &stream);
                    drop(dg);
                    p
                };
                // SAFETY: page-locked staging of MULTI_MAX u32 (rows.len() checked).
                unsafe {
                    let staging =
                        std::slice::from_raw_parts(gpu.multi_dpos_pinned as *const u32, rows.len());
                    cudarc::driver::result::memcpy_htod_async(
                        d_pos_base,
                        staging,
                        stream.cu_stream(),
                    )
                }
                .ok()?;
                // Every row in one FA slot (the longest row's bucket): rows in
                // different slots corrupted one another's first step.
                let longest = rows.iter().map(|r| r.pos + 1).max().unwrap_or(1);
                let fa_one_slot = crate::gpu::cuda::ggml::enabled()
                    && crate::gpu::cuda::ggml::fa_set_min_kv(longest.next_power_of_two());
                let store_cfg = LaunchConfig {
                    grid_dim: (kv_u.div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                if !fa_one_slot && gpu.pf_capturing {
                    // The fallback attention below takes positions from the host.
                    gpu.pf_capture_bad = true;
                }
                for (i, row) in rows.iter().enumerate() {
                    let pos_u = row.pos as u32;
                    let k_off = row.k_off as u64;
                    let v_off = row.v_off as u64;
                    let kp = ybase + ((k_at + i * kv) * 4) as u64;
                    let vp = ybase + ((v_at + i * kv) * 4) as u64;
                    let dp = d_pos_base + (i * 4) as u64;
                    // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                    unsafe {
                        stream
                            .launch_builder_pdl(&f_store)
                            .arg(&row.cache.buf)
                            .arg(&kp)
                            .arg(&vp)
                            .arg(&k_off)
                            .arg(&v_off)
                            .arg(&dp)
                            .arg(&kv_u)
                            .arg(&kv_u)
                            .launch_pdl(store_cfg)
                    }
                    .ok()?;
                    let qp = ybase + ((q_at + i * q_dim) * 4) as u64;
                    let op = ybase + ((attn_at + i * q_dim) * 4) as u64;
                    // llama.cpp's split-KV flash attention, as the
                    // single-session decode uses; the prefill kernel below
                    // parallelises a single row poorly (387 us a call).
                    if fa_one_slot {
                        // Each row's mask from its own device position: the
                        // bridge skips the rebuild when the host base repeats.
                        crate::gpu::cuda::ggml::reset_mask_lim();
                        crate::gpu::cuda::ggml::prepare_from_cudarc(&stream);
                        let (cache_p, cg) = DevicePtr::device_ptr(&row.cache.buf, &stream);
                        drop(cg);
                        if crate::gpu::cuda::ggml::flash_attn(&FlashAttnReq {
                            q: qp,
                            k: cache_p + k_off * 2,
                            v: cache_p + v_off * 2,
                            out: op,
                            m: 1,
                            shape: FaShape {
                                head_dim: hd,
                                n_q_heads: req.n_heads,
                                n_kv_heads: req.n_kv_heads.max(1),
                                base: row.pos,
                                kv_dim: req.kv_dim,
                                scale,
                            },
                            d_pos: Some(d_pos_base + (i * 4) as u64),
                        }) {
                            crate::gpu::cuda::ggml::mark_cudarc_dirty();
                            continue;
                        }
                    }
                    // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                    unsafe {
                        stream
                            .launch_builder_pdl(&f_attn)
                            .arg(&qp)
                            .arg(&row.cache.buf)
                            .arg(&op)
                            .arg(&k_off)
                            .arg(&v_off)
                            .arg(&kv_dim)
                            .arg(&head_dim)
                            .arg(&n_q)
                            .arg(&group)
                            .arg(&one)
                            .arg(&pos_u)
                            .arg(&scale)
                            .launch_pdl(attend_gqa_launch_cfg(n_q, 1))
                    }
                    .ok()?;
                }
                if fa_one_slot {
                    crate::gpu::cuda::ggml::fa_set_min_kv(0);
                }
                crate::gpu::cuda::ggml::mark_cudarc_dirty();
            }
            if !fused_nr && req.multi.is_none() {
                let f = gpu.func_owned("store_kv_batch_f16")?;
                let kv_u = kv as u32;
                let m_u = m as u32;
                let pos_u = req.base as u32;
                let cfg = LaunchConfig {
                    grid_dim: (kv_u.div_ceil(256), m_u, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let k_off = req.k_off as u64;
                let v_off = req.v_off as u64;
                let kp = ybase + (k_at * 4) as u64;
                let vp = ybase + (v_at * 4) as u64;
                // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                unsafe {
                    stream
                        .launch_builder_pdl(&f)
                        .arg(&req.cache.buf)
                        .arg(&kp)
                        .arg(&k_off)
                        .arg(&kv_u)
                        .arg(&m_u)
                        .arg(&pos_u)
                        .launch_pdl(cfg)
                }
                .ok()?;
                // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                unsafe {
                    stream
                        .launch_builder_pdl(&f)
                        .arg(&req.cache.buf)
                        .arg(&vp)
                        .arg(&v_off)
                        .arg(&kv_u)
                        .arg(&m_u)
                        .arg(&pos_u)
                        .launch_pdl(cfg)
                }
                .ok()?;
            }
            if req.multi.is_none() {
                let group_usz = req.n_heads / req.n_kv_heads.max(1);
                let k_off = req.k_off as u64;
                let v_off = req.v_off as u64;
                let kv_dim = req.kv_dim as u32;
                let head_dim = hd as u32;
                let n_q = req.n_heads as u32;
                let group = group_usz as u32;
                let m_u = m as u32;
                let base = req.base as u32;
                let scale = req.scale;
                let qp = ybase + (q_at * 4) as u64;
                let op = ybase + (attn_at * 4) as u64;

                let mut used_fa = false;
                if crate::gpu::cuda::ggml::enabled() && m >= 32 && hd <= 256 && group_usz > 0 {
                    crate::gpu::cuda::ggml::prepare_from_cudarc(&stream);
                    let (cache_p, cg) = DevicePtr::device_ptr(&req.cache.buf, &stream);
                    drop(cg);
                    let k_dev = cache_p + k_off * 2;
                    let v_dev = cache_p + v_off * 2;
                    used_fa = crate::gpu::cuda::ggml::flash_attn(&FlashAttnReq {
                        q: qp,
                        k: k_dev,
                        v: v_dev,
                        out: op,
                        m,
                        shape: FaShape {
                            head_dim: hd,
                            n_q_heads: req.n_heads,
                            n_kv_heads: req.n_kv_heads.max(1),
                            base: req.base,
                            kv_dim: req.kv_dim,
                            scale,
                        },
                        d_pos: None,
                    });
                    if used_fa {
                        crate::gpu::cuda::ggml::mark_cudarc_dirty();
                    }
                }
                if !used_fa && ATTN_WINDOW.load(Ordering::Relaxed) != 0 {
                    // Only the flash-attention mask carries the window.
                    return None;
                }
                if !used_fa {
                    let use_kv = false && attend_use_kv_fused(hd, group_usz);
                    let f = if use_kv {
                        gpu.func_owned("attend_gqa_batch_kv")?
                    } else {
                        gpu.func_owned("attend_gqa_batch")?
                    };
                    let grid_x = if use_kv {
                        req.n_kv_heads.max(1) as u32
                    } else {
                        n_q
                    };
                    let cfg = if use_kv {
                        attend_gqa_kv_launch_cfg(grid_x, m_u, group, head_dim)
                    } else {
                        attend_gqa_launch_cfg(grid_x, m_u)
                    };
                    // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                    unsafe {
                        stream
                            .launch_builder_pdl(&f)
                            .arg(&qp)
                            .arg(&req.cache.buf)
                            .arg(&op)
                            .arg(&k_off)
                            .arg(&v_off)
                            .arg(&kv_dim)
                            .arg(&head_dim)
                            .arg(&n_q)
                            .arg(&group)
                            .arg(&m_u)
                            .arg(&base)
                            .arg(&scale)
                            .launch_pdl(cfg)
                    }
                    .ok()?;
                    crate::gpu::cuda::ggml::mark_cudarc_dirty();
                }
            }
        } // drop DevicePtr guards

        launch_gemm_dequant(
            gpu,
            &GemmReq {
                w: DevWeight {
                    ty: req.wo.0,
                    loc: WeightLoc {
                        chunk: wo_c,
                        off: wo_o,
                    },
                    n_in: q_dim,
                    n_out: hidden,
                },
                m,
                input: GemmInput::Y(attn_at),
                y_off: proj_at,
                reuse_x: false,
            },
        )?;
        crate::gpu::cuda::ggml::prepare_for_cudarc();
        // residual into pf_x + FFN RMSNorm into pf_hs, one launch
        {
            let proj_dev = {
                let (p, g) = DevicePtr::device_ptr(&gpu.y_arena, &stream);
                drop(g);
                p + (proj_at * 4) as u64
            };
            if !fusion.post_attn_norm.is_empty() {
                rmsnorm_rows_dev(gpu, proj_dev, fusion.post_attn_norm, hidden, m, req.eps)?;
            }
            if crate::runtime::get().cuda_pf_defer_add {
                add_rmsnorm_pf(gpu, proj_dev, fusion.ffn_norm, hidden, m, req.eps)?;
            } else {
                gpu.pf_flush_add()?;
                gpu.pf_pending_add = Some((proj_dev, m * hidden));
                gpu.pf_flush_add()?;
                rmsnorm_pf_x_into_hs(gpu, fusion.ffn_norm, hidden, m, req.eps)?;
            }
        }
        prefill_router(gpu, fusion, hidden, m)
    })
}

/// Leave the router output at the start of y_arena until the FFN consumes
/// it. Keep the same F32 matvec / cuBLASLt threshold as run_matvec, without
/// downloading and re-uploading m * hidden normalized activations.
fn prefill_router(
    gpu: &mut CudaGpu,
    fusion: &PrefillFusion,
    hidden: usize,
    m: usize,
) -> Option<Vec<f32>> {
    gpu.pf_router = None;
    let experts = fusion.n_expert;
    if experts == 0 {
        return Some(Vec::new());
    }
    let input = m.checked_mul(hidden)?;
    let output = m.checked_mul(experts)?;
    if gpu.pf_capturing || input == 0 || input > gpu.pf_len || input > gpu.pf_hs.len() {
        return None;
    }
    u32::try_from(input.max(output)).ok()?;
    let w = weight(gpu, (GgmlType::F32, fusion.router), hidden, experts, 1, 0)?;
    gpu.ensure_arenas(0, output.checked_mul(4)?)?;
    if m >= MM_MIN_M {
        launch_gemm_dequant(
            gpu,
            &GemmReq {
                w,
                m,
                input: GemmInput::Prefill,
                y_off: 0,
                reuse_x: false,
            },
        )?;
    } else {
        let f = gpu.func_owned("matvec_f32")?;
        let cfg = runtime::matvec_launch_cfg(w.ty, experts as u32, m as u32);
        let x = gpu.pf_hs.slice(..input);
        let mut y = gpu.y_arena.slice_mut(..output);
        // SAFETY: the validated F32 weight and the two separate buffers
        // cover all rows in this launch.
        unsafe {
            gpu.stream
                .launch_builder_pdl(&f)
                .arg(&gpu.chunks[w.loc.chunk].buf)
                .arg(&x)
                .arg(&mut y)
                .arg(&(hidden as u32))
                .arg(&(experts as u32))
                .arg(&w.loc.off)
                .arg(&(m as u32))
                .launch_pdl(cfg)
        }
        .ok()?;
    }
    gpu.pf_router = Some((m, hidden, experts));
    Some(Vec::new())
}

/// Dense FFN from `pf_hs` without D2H. The caller verified the identity CSR.
pub(super) fn try_dense_ffn_pf(req: &GroupedFfnReq) -> Option<Vec<f32>> {
    let comb = req.fused.as_ref()?;
    let m = comb.m;
    let hidden = req.hidden;
    let ffn = req.ffn;
    let len = m.checked_mul(hidden)?;
    let intermediate = m.checked_mul(ffn)?;
    u32::try_from(len.max(intermediate)).ok()?;
    if len == 0 || intermediate == 0 {
        return None;
    }
    let gate_at = 0usize;
    let up_at = intermediate.checked_add(3)? & !3;
    let down_at = up_at.checked_mul(2)?;
    with_gpu(|gpu| {
        if !gpu.pf_active || gpu.pf_len < len || gpu.pf_router.is_some() {
            return None;
        }
        let gate = weight(gpu, req.gate, hidden, ffn, 1, 0)?;
        let up = weight(gpu, req.up, hidden, ffn, 1, 0)?;
        let down = weight(gpu, req.down, ffn, hidden, 1, 0)?;
        gpu.pf_flush_add()?;
        gpu.ensure_arenas(0, down_at.checked_add(len)?.checked_mul(4)?)?;
        launch_gemm_dequant(
            gpu,
            &GemmReq {
                w: gate,
                m,
                input: GemmInput::Prefill,
                y_off: gate_at,
                reuse_x: false,
            },
        )?;
        launch_gemm_dequant(
            gpu,
            &GemmReq {
                w: up,
                m,
                input: GemmInput::Prefill,
                y_off: up_at,
                reuse_x: true,
            },
        )?;
        activate_pair(gpu, gate_at, up_at, intermediate, comb.gelu)?;
        let stream = Arc::clone(&gpu.stream);
        launch_gemm_dequant(
            gpu,
            &GemmReq {
                w: down,
                m,
                input: GemmInput::Y(gate_at),
                y_off: down_at,
                reuse_x: false,
            },
        )?;
        crate::gpu::cuda::ggml::prepare_for_cudarc();
        if let Some((w, eps)) = comb.post_norm {
            let p = {
                let (p, g) = DevicePtr::device_ptr(&gpu.y_arena, &stream);
                drop(g);
                p + (down_at * 4) as u64
            };
            rmsnorm_rows_dev(gpu, p, w, hidden, m, eps)?;
        }
        if crate::runtime::get().cuda_pf_defer_add {
            // Fold the residual into the next layer's attention RMSNorm.
            let (p, g) = DevicePtr::device_ptr(&gpu.y_arena, &stream);
            drop(g);
            gpu.pf_pending_add = Some((p + (down_at * 4) as u64, len));
        } else {
            let f_add = gpu.func_owned("residual_add")?;
            let n = (m * hidden) as u32;
            let cfg = CudaGpu::cfg_1d(n, 256);
            let mut a = gpu.pf_x.slice_mut(0..m * hidden);
            let b = gpu.y_arena.slice(down_at..down_at + m * hidden);
            // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
            unsafe {
                stream
                    .launch_builder_pdl(&f_add)
                    .arg(&mut a)
                    .arg(&b)
                    .arg(&n)
                    .launch_pdl(cfg)
            }
            .ok()?;
        }
        // Stream-ordered; prefill_end syncs once.
        Some(Vec::new())
    })
}

pub fn prefill_attn_block(req: &PrefillAttnReq) -> Option<Vec<f32>> {
    let hidden = req.hs.len() / req.m.max(1);
    let hd = req.head_dim;
    // A batched decode step (`multi`) is small by nature; the per-row
    // attention it needs exists only on the fused path below.
    if !matches!(hd, 64 | 128 | 256) || (req.m < MM_MIN_M && req.multi.is_none()) {
        return None;
    }
    let q_dim = req.n_heads * hd;
    let kv = req.n_kv_heads * hd;
    let wq_out = if req.gate_in_q { 2 * q_dim } else { q_dim };
    if req.wq.2 != wq_out || req.wk.2 != kv || req.wv.2 != kv || req.wo.2 != hidden {
        return None;
    }

    // Device-resident fused path: no mid-layer D2H for dense Qwen-style layers.
    // Attn bias (qwen2) is applied on-device after QKV GEMMs.
    if let Some(f) = &req.fusion {
        if !req.gate_in_q {
            if let Some(out) = try_prefill_attn_fused_dev(req, f) {
                return Some(out);
            }
            if req.multi.is_some() {
                return None;
            }
        }
        if !f.post_attn_norm.is_empty() {
            return None;
        }
    }
    // The paths below have no sliding window.
    if ATTN_WINDOW.load(Ordering::Relaxed) != 0 {
        return None;
    }

    let hs_owned = if let Some(f) = &req.fusion {
        with_gpu(|gpu| {
            if !gpu.pf_active || gpu.pf_len < req.m * hidden {
                return None;
            }
            rmsnorm_pf_x_into_hs(gpu, f.attn_norm, hidden, req.m, req.eps)?;
            gpu.sync()?;
            gpu.stream
                .clone_dtoh(&gpu.pf_hs.slice(0..req.m * hidden))
                .ok()
        })
    } else {
        None
    };
    let hs = hs_owned.as_deref().unwrap_or(req.hs);

    let mut qkv = matvec_batch(&[
        MatvecReq {
            ty: req.wq.0,
            w: req.wq.1,
            n_in: hidden,
            n_out: wq_out,
            x: hs,
            m: req.m,
        },
        MatvecReq {
            ty: req.wk.0,
            w: req.wk.1,
            n_in: hidden,
            n_out: kv,
            x: hs,
            m: req.m,
        },
        MatvecReq {
            ty: req.wv.0,
            w: req.wv.1,
            n_in: hidden,
            n_out: kv,
            x: hs,
            m: req.m,
        },
    ])?;
    let mut v = qkv.pop().unwrap();
    let mut k = qkv.pop().unwrap();
    let mut q = qkv.pop().unwrap();

    if let Some((qb, kb, vb)) = req.attn_bias {
        let qb = norm_f32_bytes(qb, wq_out)?;
        let kb = norm_f32_bytes(kb, kv)?;
        let vb = norm_f32_bytes(vb, kv)?;
        for row in 0..req.m {
            for i in 0..wq_out {
                q[row * wq_out + i] += qb[i];
            }
            for i in 0..kv {
                k[row * kv + i] += kb[i];
                v[row * kv + i] += vb[i];
            }
        }
    }

    let mut q_use = if req.gate_in_q {
        let mut qq = vec![0f32; req.m * q_dim];
        for row in 0..req.m {
            for h in 0..req.n_heads {
                let src = &q[row * wq_out + h * 2 * hd..];
                qq[row * q_dim + h * hd..row * q_dim + (h + 1) * hd].copy_from_slice(&src[..hd]);
            }
        }
        qq
    } else {
        q
    };

    let pairs = req.rot_dim / 2;
    for row in 0..req.m {
        let rope = &req.ropes[row * pairs..(row + 1) * pairs];
        for h in 0..req.n_heads {
            let qh = &mut q_use[row * q_dim + h * hd..row * q_dim + (h + 1) * hd];
            if let Some(wn) = req.q_norm {
                crate::ops::rmsnorm(qh, wn, req.eps);
            }
            crate::ops::rope_neox_cached_from_array(&mut qh[..req.rot_dim.min(hd)], rope);
        }
        for h in 0..req.n_kv_heads {
            let kh = &mut k[row * kv + h * hd..row * kv + (h + 1) * hd];
            if let Some(wn) = req.k_norm {
                crate::ops::rmsnorm(kh, wn, req.eps);
            }
            crate::ops::rope_neox_cached_from_array(&mut kh[..req.rot_dim.min(hd)], rope);
        }
    }
    store_kv_batch(req.cache, &k, req.k_off, req.base, req.kv_dim, req.m)?;
    store_kv_batch(req.cache, &v, req.v_off, req.base, req.kv_dim, req.m)?;

    let attn = with_gpu(|gpu| {
        let out_len = req.m * q_dim;
        gpu.ensure_arenas(q_use.len() * 4, out_len * 4)?;
        gpu.stream
            .memcpy_htod(&q_use, &mut gpu.x_arena.slice_mut(0..q_use.len()))
            .ok()?;
        let group_usz = req.n_heads / req.n_kv_heads.max(1);
        let use_kv = false && attend_use_kv_fused(hd, group_usz);
        let f = if use_kv {
            gpu.func_owned("attend_gqa_batch_kv")?
        } else {
            gpu.func_owned("attend_gqa_batch")?
        };
        let k_off = req.k_off as u64;
        let v_off = req.v_off as u64;
        let kv_dim = req.kv_dim as u32;
        let head_dim = hd as u32;
        let n_q = req.n_heads as u32;
        let group = group_usz as u32;
        let m_u = req.m as u32;
        let base = req.base as u32;
        let scale = req.scale;
        let grid_x = if use_kv {
            req.n_kv_heads.max(1) as u32
        } else {
            n_q
        };
        let cfg = if use_kv {
            attend_gqa_kv_launch_cfg(grid_x, m_u, group, head_dim)
        } else {
            attend_gqa_launch_cfg(grid_x, m_u)
        };
        let qv = gpu.x_arena.slice(0..q_use.len());
        let mut ov = gpu.y_arena.slice_mut(0..out_len);
        // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
        unsafe {
            gpu.stream
                .launch_builder_pdl(&f)
                .arg(&qv)
                .arg(&req.cache.buf)
                .arg(&mut ov)
                .arg(&k_off)
                .arg(&v_off)
                .arg(&kv_dim)
                .arg(&head_dim)
                .arg(&n_q)
                .arg(&group)
                .arg(&m_u)
                .arg(&base)
                .arg(&scale)
                .launch_pdl(cfg)
        }
        .ok()?;
        gpu.sync()?;
        gpu.stream.clone_dtoh(&gpu.y_arena.slice(0..out_len)).ok()
    })?;

    let proj = matvec_batch(&[MatvecReq {
        ty: req.wo.0,
        w: req.wo.1,
        n_in: q_dim,
        n_out: hidden,
        x: &attn,
        m: req.m,
    }])?
    .remove(0);

    if let Some(f) = &req.fusion {
        return with_gpu(|gpu| {
            if !gpu.pf_active {
                return None;
            }
            gpu.ensure_arenas(0, proj.len().checked_mul(4)?)?;
            gpu.pf_flush_add()?;
            gpu.stream
                .memcpy_htod(&proj, &mut gpu.y_arena.slice_mut(0..proj.len()))
                .ok()?;
            {
                let f_add = gpu.func_owned("residual_add")?;
                let n = (req.m * hidden) as u32;
                let cfg = CudaGpu::cfg_1d(n, 256);
                let mut a = gpu.pf_x.slice_mut(0..req.m * hidden);
                let b = gpu.y_arena.slice(0..proj.len());
                // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                unsafe {
                    gpu.stream
                        .launch_builder_pdl(&f_add)
                        .arg(&mut a)
                        .arg(&b)
                        .arg(&n)
                        .launch_pdl(cfg)
                }
                .ok()?;
            }
            rmsnorm_pf_x_into_hs(gpu, f.ffn_norm, hidden, req.m, req.eps)?;
            prefill_router(gpu, f, hidden, req.m)
        });
    }
    Some(proj)
}

pub fn prefill_gdn_block(req: &PrefillGdnReq) -> Option<Vec<f32>> {
    if !is_attached() {
        return None;
    }
    if crate::runtime::get().gdn_zero {
        // Mirror CPU/Metal kill switch: zero branch, still honor fusion residual path.
        if let Some(f) = &req.fusion {
            return with_gpu(|gpu| {
                if !gpu.pf_active || gpu.pf_len < req.m * req.hidden {
                    return None;
                }
                rmsnorm_pf_x_into_hs(gpu, f.ffn_norm, req.hidden, req.m, req.eps)?;
                prefill_router(gpu, f, req.hidden, req.m)
            });
        }
        return Some(vec![0f32; req.m * req.hidden]);
    }

    let hidden = req.hidden;
    let key_dim = req.heads_k * req.d;
    let value_dim = req.heads_v * req.d;
    let channels = key_dim * 2 + value_dim;
    if req.d != 128
        || req.d_conv < 2
        || req.wqkv.2 != channels
        || req.zgate.2 != value_dim
        || req.ssm_out.2 != hidden
        || req.m < MM_MIN_M
        || req.alpha.len() != hidden * req.heads_v * 4
        || req.beta.len() != hidden * req.heads_v * 4
        || req.conv1d.len() != channels * req.d_conv * 4
        || req.a.len() != req.heads_v
        || req.dt.len() != req.heads_v
        || req.ssm_norm.len() != req.d
    {
        return None;
    }
    let conv_span = req.conv_off + (req.d_conv - 1) * channels;
    let state_span = req.state_off + req.heads_v * req.d * req.d;
    if conv_span * 4 > req.ssm.len || state_span * 4 > req.ssm.len {
        return None;
    }
    let _ = with_gpu(|gpu| resolve_w(gpu, req.conv1d))?;

    let hs_owned = if let Some(f) = &req.fusion {
        with_gpu(|gpu| {
            if !gpu.pf_active || gpu.pf_len < req.m * hidden {
                return None;
            }
            rmsnorm_pf_x_into_hs(gpu, f.attn_norm, hidden, req.m, req.eps)?;
            gpu.sync()?;
            gpu.stream
                .clone_dtoh(&gpu.pf_hs.slice(0..req.m * hidden))
                .ok()
        })
    } else {
        None
    };
    // PrefillGdnReq has no host hs; fusion (attn-norm from pf_x) is required,
    // matching Metal's prefill_gdn_block contract.
    let hs = hs_owned.as_deref()?;

    let mut parts = matvec_batch(&[
        MatvecReq {
            ty: req.wqkv.0,
            w: req.wqkv.1,
            n_in: hidden,
            n_out: channels,
            x: hs,
            m: req.m,
        },
        MatvecReq {
            ty: req.zgate.0,
            w: req.zgate.1,
            n_in: hidden,
            n_out: value_dim,
            x: hs,
            m: req.m,
        },
        MatvecReq {
            ty: GgmlType::F32,
            w: req.alpha,
            n_in: hidden,
            n_out: req.heads_v,
            x: hs,
            m: req.m,
        },
        MatvecReq {
            ty: GgmlType::F32,
            w: req.beta,
            n_in: hidden,
            n_out: req.heads_v,
            x: hs,
            m: req.m,
        },
    ])?;
    let beta = parts.pop()?;
    let alpha = parts.pop()?;
    let z = parts.pop()?;
    let qkv = parts.pop()?;
    let conv_w = norm_f32_bytes(req.conv1d, channels * req.d_conv)?;

    let gy = with_gpu(|gpu| {
        let align = |n: usize| (n + 63) & !63;
        // x_arena: qkv | z | alpha | beta | a | dt | sn | cw | qkc | win
        // y_arena: temporary qkc during conv, then deltanet out
        let qkv_at = 0usize;
        let z_at = qkv_at + align(req.m * channels);
        let ab_a = z_at + align(req.m * value_dim);
        let ab_b = ab_a + align(req.m * req.heads_v);
        let a_at = ab_b + align(req.m * req.heads_v);
        let dt_at = a_at + align(req.heads_v);
        let sn_at = dt_at + align(req.heads_v);
        let cw_at = sn_at + align(req.d);
        let qkc_at = cw_at + align(conv_w.len());
        let win_at = qkc_at + align(req.m * channels);
        let window_rows = req.d_conv - 1;
        let x_need = win_at + align(window_rows * channels);
        let y_need = (req.m * channels).max(req.m * value_dim);
        gpu.ensure_arenas(x_need * 4, y_need * 4)?;

        let mut host = vec![0f32; x_need];
        host[qkv_at..qkv_at + qkv.len()].copy_from_slice(&qkv);
        host[z_at..z_at + z.len()].copy_from_slice(&z);
        host[ab_a..ab_a + alpha.len()].copy_from_slice(&alpha);
        host[ab_b..ab_b + beta.len()].copy_from_slice(&beta);
        host[a_at..a_at + req.a.len()].copy_from_slice(req.a);
        host[dt_at..dt_at + req.dt.len()].copy_from_slice(req.dt);
        host[sn_at..sn_at + req.ssm_norm.len()].copy_from_slice(req.ssm_norm);
        host[cw_at..cw_at + conv_w.len()].copy_from_slice(&conv_w);
        gpu.stream
            .memcpy_htod(&host, &mut gpu.x_arena.slice_mut(0..x_need))
            .ok()?;

        let channels_u = channels as u32;
        let d_conv_u = req.d_conv as u32;
        let m_u = req.m as u32;
        let conv_off = req.conv_off as u64;
        let state_off = req.state_off as u64;
        let heads_k = req.heads_k as u32;
        let heads_v = req.heads_v as u32;
        let d_u = req.d as u32;
        let key_dim_u = key_dim as u32;
        let slot_total = match req.ssm_slots {
            Some((_, total)) => total as u32,
            None => 0u32,
        };

        {
            let f = gpu.func_owned("gdn_conv_batch")?;
            let cfg = LaunchConfig {
                grid_dim: (channels_u.div_ceil(256), m_u, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let qkv_d = gpu.x_arena.slice(qkv_at..qkv_at + req.m * channels);
            let mut qkc = gpu.y_arena.slice_mut(0..req.m * channels);
            let w = gpu.x_arena.slice(cw_at..cw_at + conv_w.len());
            let slots_buf = match req.ssm_slots {
                Some((r, _)) => &r.buf,
                None => &req.ssm.buf,
            };
            // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
            unsafe {
                gpu.stream
                    .launch_builder_pdl(&f)
                    .arg(&qkv_d)
                    .arg(&mut qkc)
                    .arg(&req.ssm.buf)
                    .arg(&w)
                    .arg(slots_buf)
                    .arg(&channels_u)
                    .arg(&d_conv_u)
                    .arg(&m_u)
                    .arg(&conv_off)
                    .arg(&slot_total)
                    .launch_pdl(cfg)
            }
            .ok()?;
        }
        // Park conv output in x_arena so y can hold the recurrence out.
        {
            let f_copy = gpu.func_owned("copy_f32")?;
            let n = (req.m * channels) as u32;
            let cfg = CudaGpu::cfg_1d(n, 256);
            let src = gpu.y_arena.slice(0..req.m * channels);
            let mut dst = gpu.x_arena.slice_mut(qkc_at..qkc_at + req.m * channels);
            // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
            unsafe {
                gpu.stream
                    .launch_builder_pdl(&f_copy)
                    .arg(&mut dst)
                    .arg(&src)
                    .arg(&n)
                    .launch_pdl(cfg)
            }
            .ok()?;
        }

        // Session window := last d_conv-1 RAW qkv rows (or merged with prior window).
        {
            let f_store = gpu.func_owned("ssm_store_f32")?;
            let nwin = (window_rows * channels) as u32;
            let cfg = CudaGpu::cfg_1d(nwin, 256);
            if req.m >= window_rows {
                let src_at = qkv_at + (req.m - window_rows) * channels;
                let src = gpu.x_arena.slice(src_at..src_at + window_rows * channels);
                // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                unsafe {
                    gpu.stream
                        .launch_builder_pdl(&f_store)
                        .arg(&req.ssm.buf)
                        .arg(&src)
                        .arg(&conv_off)
                        .arg(&nwin)
                        .launch_pdl(cfg)
                }
                .ok()?;
            } else {
                let f_load = gpu.func_owned("ssm_load_f32")?;
                let old = (window_rows - req.m) * channels;
                let old_u = old as u32;
                let load_off = (req.conv_off + req.m * channels) as u64;
                let cfg_old = CudaGpu::cfg_1d(old_u, 256);
                {
                    let mut dst = gpu.x_arena.slice_mut(win_at..win_at + old);
                    // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                    unsafe {
                        gpu.stream
                            .launch_builder_pdl(&f_load)
                            .arg(&mut dst)
                            .arg(&req.ssm.buf)
                            .arg(&load_off)
                            .arg(&old_u)
                            .launch_pdl(cfg_old)
                    }
                    .ok()?;
                }
                {
                    let f_copy = gpu.func_owned("copy_f32")?;
                    let new_n = (req.m * channels) as u32;
                    let cfg_new = CudaGpu::cfg_1d(new_n, 256);
                    let src = gpu.x_arena.slice(qkv_at..qkv_at + req.m * channels);
                    // Copy into a side buffer then merge — avoid aliasing x_arena.
                    // SAFETY: cudarc's device allocation requires the caller to keep the returned pointer alive; the owned buffer stays in scope and is used only on this stream.
                    let mut tmp = unsafe { gpu.stream.alloc::<f32>(req.m * channels) }.ok()?;
                    // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                    unsafe {
                        gpu.stream
                            .launch_builder_pdl(&f_copy)
                            .arg(&mut tmp)
                            .arg(&src)
                            .arg(&new_n)
                            .launch_pdl(cfg_new)
                    }
                    .ok()?;
                    let mut dst = gpu
                        .x_arena
                        .slice_mut(win_at + old..win_at + old + req.m * channels);
                    // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                    unsafe {
                        gpu.stream
                            .launch_builder_pdl(&f_copy)
                            .arg(&mut dst)
                            .arg(&tmp)
                            .arg(&new_n)
                            .launch_pdl(cfg_new)
                    }
                    .ok()?;
                }
                let src = gpu.x_arena.slice(win_at..win_at + window_rows * channels);
                // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                unsafe {
                    gpu.stream
                        .launch_builder_pdl(&f_store)
                        .arg(&req.ssm.buf)
                        .arg(&src)
                        .arg(&conv_off)
                        .arg(&nwin)
                        .launch_pdl(cfg)
                }
                .ok()?;
            }
        }

        {
            let f = gpu.func_owned("gdn_step_batch")?;
            let cfg = LaunchConfig {
                grid_dim: (d_u / 4, heads_v, 1),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            };
            let qkc = gpu.x_arena.slice(qkc_at..qkc_at + req.m * channels);
            let alpha_d = gpu.x_arena.slice(ab_a..ab_a + req.m * req.heads_v);
            let beta_d = gpu.x_arena.slice(ab_b..ab_b + req.m * req.heads_v);
            let a_log = gpu.x_arena.slice(a_at..a_at + req.heads_v);
            let dt_bias = gpu.x_arena.slice(dt_at..dt_at + req.heads_v);
            let mut out = gpu.y_arena.slice_mut(0..req.m * value_dim);
            let slots_buf = match req.ssm_slots {
                Some((r, _)) => &r.buf,
                None => &req.ssm.buf,
            };
            let eps = req.eps;
            // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
            unsafe {
                gpu.stream
                    .launch_builder_pdl(&f)
                    .arg(&req.ssm.buf)
                    .arg(&qkc)
                    .arg(&alpha_d)
                    .arg(&beta_d)
                    .arg(&a_log)
                    .arg(&dt_bias)
                    .arg(&mut out)
                    .arg(slots_buf)
                    .arg(&heads_k)
                    .arg(&heads_v)
                    .arg(&d_u)
                    .arg(&key_dim_u)
                    .arg(&m_u)
                    .arg(&eps)
                    .arg(&state_off)
                    .arg(&slot_total)
                    .launch_pdl(cfg)
            }
            .ok()?;
        }
        {
            let f = gpu.func_owned("gdn_out_norm_batch")?;
            let cfg = LaunchConfig {
                grid_dim: (heads_v, m_u, 1),
                block_dim: (d_u, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut y = gpu.y_arena.slice_mut(0..req.m * value_dim);
            let z_d = gpu.x_arena.slice(z_at..z_at + req.m * value_dim);
            let wn = gpu.x_arena.slice(sn_at..sn_at + req.d);
            let eps = req.eps;
            // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
            unsafe {
                gpu.stream
                    .launch_builder_pdl(&f)
                    .arg(&mut y)
                    .arg(&z_d)
                    .arg(&wn)
                    .arg(&heads_v)
                    .arg(&d_u)
                    .arg(&eps)
                    .launch_pdl(cfg)
            }
            .ok()?;
        }
        gpu.sync()?;
        gpu.stream
            .clone_dtoh(&gpu.y_arena.slice(0..req.m * value_dim))
            .ok()
    })?;

    let proj = matvec_batch(&[MatvecReq {
        ty: req.ssm_out.0,
        w: req.ssm_out.1,
        n_in: value_dim,
        n_out: hidden,
        x: &gy,
        m: req.m,
    }])?
    .remove(0);

    if let Some(f) = &req.fusion {
        return with_gpu(|gpu| {
            if !gpu.pf_active {
                return None;
            }
            gpu.ensure_arenas(0, proj.len().checked_mul(4)?)?;
            gpu.pf_flush_add()?;
            gpu.stream
                .memcpy_htod(&proj, &mut gpu.y_arena.slice_mut(0..proj.len()))
                .ok()?;
            {
                let f_add = gpu.func_owned("residual_add")?;
                let n = (req.m * hidden) as u32;
                let cfg = CudaGpu::cfg_1d(n, 256);
                let mut a = gpu.pf_x.slice_mut(0..req.m * hidden);
                let b = gpu.y_arena.slice(0..proj.len());
                // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
                unsafe {
                    gpu.stream
                        .launch_builder_pdl(&f_add)
                        .arg(&mut a)
                        .arg(&b)
                        .arg(&n)
                        .launch_pdl(cfg)
                }
                .ok()?;
            }
            rmsnorm_pf_x_into_hs(gpu, f.ffn_norm, hidden, req.m, req.eps)?;
            prefill_router(gpu, f, hidden, req.m)
        });
    }
    Some(proj)
}
