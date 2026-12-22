//! Whole-token decode, short prefill, and on-device greedy chains.
//!
//! Routing and expert selection stay on the GPU. Early submission lets
//! the GPU start while the host encodes later layers.
//! The host waits only at the end of the token or greedy chain.

use super::*;

/// A resolved GDN branch's weights for the whole-token encoders
/// (decode_token and the speculative multi-token verify).
#[derive(Clone)]
pub(super) struct GdnRefs {
    pub(super) mats: [MatRef; 5], // wqkv, zgate, alpha, beta, ssm_out
    pub(super) states: [ComputePipelineState; 5],
    pub(super) conv1d: NormRef,
    pub(super) heads_k: u32,
    pub(super) heads_v: u32,
    pub(super) d: u32,
    pub(super) d_conv: u32,
    pub(super) conv_off: u64,
    pub(super) state_off: u64,
    pub(super) channels: usize,
    pub(super) value_dim: usize,
}

/// A resolved decode layer for the whole-token encoders.
#[derive(Clone)]
pub(super) struct LayerRefs {
    pub(super) attn_norm: NormRef,
    pub(super) ffn_norm: NormRef,
    /// None on GDN layers (no attention mats).
    pub(super) mats: Option<[MatRef; 4]>,
    pub(super) mat_states: Option<[ComputePipelineState; 4]>,
    pub(super) q_bias: Option<NormRef>,
    pub(super) k_bias: Option<NormRef>,
    pub(super) v_bias: Option<NormRef>,
    pub(super) gdn: Option<GdnRefs>,
    pub(super) ffn: FfnRefs,
    pub(super) normflag: bool,
}

#[derive(Clone)]
pub(super) struct CachedDecodeLayers {
    pub(super) key: u64,
    pub(super) layers: std::sync::Arc<[LayerRefs]>,
    pub(super) max_ffn: usize,
    pub(super) max_slots: usize,
    pub(super) max_expert: usize,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_decode_layers(
    gpu: &mut Gpu,
    req: &TokenReq,
    hidden: usize,
    q_dim: usize,
    kv: usize,
    span: usize,
    allow_normflag: bool,
    dbg: bool,
) -> Option<CachedDecodeLayers> {
    macro_rules! why {
        ($cond:expr, $msg:expr) => {
            if $cond {
                if dbg {
                    eprintln!("tokenbuf declined: {}", $msg);
                }
                return None;
            }
        };
    }

    for l in req.layers {
        why!(
            (l.k_off + span) * 2 > req.cache.len || (l.v_off + span) * 2 > req.cache.len,
            "cache span"
        );
    }

    let sw_fuse_env = std::env::var("ALLPAKA_SWFUSE").is_ok_and(|v| v == "1");
    let runtime_normflag = crate::runtime::get().normflag;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    #[inline(always)]
    fn mix(h: &mut u64, v: u64) {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    #[inline(always)]
    fn ty_code(ty: GgmlType) -> u64 {
        match ty {
            GgmlType::F32 => 1,
            GgmlType::F16 => 2,
            GgmlType::BF16 => 3,
            GgmlType::Q5_0 => 4,
            GgmlType::Q8_0 => 5,
            GgmlType::Q2K => 6,
            GgmlType::Q3K => 7,
            GgmlType::Q4K => 8,
            GgmlType::Q5K => 9,
            GgmlType::Q6K => 10,
            GgmlType::MlxQ4 => 11,
            GgmlType::MlxQ8 => 12,
            GgmlType::Iq4Nl => 13,
            GgmlType::Q5_1 => 14,
            GgmlType::Other(v) => 100 + v as u64,
        }
    }
    mix(&mut h, hidden as u64);
    mix(&mut h, q_dim as u64);
    mix(&mut h, kv as u64);
    let flags = (allow_normflag as u64)
        | ((runtime_normflag as u64) << 1)
        | ((sw_fuse_env as u64) << 2)
        | ((mega_enabled() as u64) << 3)
        | ((gufuse() as u64) << 4)
        | ((shared_tail() as u64) << 5);
    mix(&mut h, flags);
    mix(&mut h, gpu.chunks.len() as u64);
    mix(&mut h, req.layers.len() as u64);
    for l in req.layers {
        mix(&mut h, l.attn_norm.as_ptr() as u64);
        mix(&mut h, l.attn_norm.len() as u64);
        mix(&mut h, l.ffn_norm.as_ptr() as u64);
        mix(&mut h, l.ffn_norm.len() as u64);
        mix(&mut h, ty_code(l.wq.0));
        mix(&mut h, l.wq.1.as_ptr() as u64);
        mix(&mut h, l.wq.2 as u64);
        mix(&mut h, ty_code(l.wk.0));
        mix(&mut h, l.wk.1.as_ptr() as u64);
        mix(&mut h, l.wk.2 as u64);
        mix(&mut h, ty_code(l.wv.0));
        mix(&mut h, l.wv.1.as_ptr() as u64);
        mix(&mut h, l.wv.2 as u64);
        mix(&mut h, ty_code(l.wo.0));
        mix(&mut h, l.wo.1.as_ptr() as u64);
        mix(&mut h, l.wo.2 as u64);
        mix(&mut h, l.gate_in_q as u64);
        mix(&mut h, l.gelu as u64);
        mix(&mut h, l.q_bias.map_or(0, |b| b.as_ptr() as u64));
        mix(&mut h, l.k_bias.map_or(0, |b| b.as_ptr() as u64));
        mix(&mut h, l.v_bias.map_or(0, |b| b.as_ptr() as u64));
        if let Some(g) = &l.gdn {
            mix(&mut h, ty_code(g.wqkv.0));
            mix(&mut h, g.wqkv.1.as_ptr() as u64);
            mix(&mut h, g.wqkv.2 as u64);
            mix(&mut h, g.conv_off as u64);
            mix(&mut h, g.state_off as u64);
        }
        match &l.ffn {
            TokenFfn::Dense { gate, up, down } => {
                mix(&mut h, 0);
                mix(&mut h, ty_code(gate.0));
                mix(&mut h, gate.1.as_ptr() as u64);
                mix(&mut h, gate.2 as u64);
                mix(&mut h, ty_code(up.0));
                mix(&mut h, up.1.as_ptr() as u64);
                mix(&mut h, up.2 as u64);
                mix(&mut h, ty_code(down.0));
                mix(&mut h, down.1.as_ptr() as u64);
                mix(&mut h, down.2 as u64);
            }
            TokenFfn::Moe {
                router,
                gate,
                up,
                down,
                expert_ffn,
                n_used,
                sigmoid,
                ..
            } => {
                mix(&mut h, 1);
                mix(&mut h, router.1.as_ptr() as u64);
                mix(&mut h, router.2 as u64);
                mix(&mut h, ty_code(gate.0));
                mix(&mut h, gate.1.as_ptr() as u64);
                mix(&mut h, gate.1.len() as u64);
                mix(&mut h, ty_code(up.0));
                mix(&mut h, up.1.as_ptr() as u64);
                mix(&mut h, up.1.len() as u64);
                mix(&mut h, ty_code(down.0));
                mix(&mut h, down.1.as_ptr() as u64);
                mix(&mut h, down.1.len() as u64);
                mix(&mut h, *expert_ffn as u64);
                mix(&mut h, *n_used as u64);
                mix(&mut h, *sigmoid as u64);
            }
        }
    }
    let key = h;
    if let Some(cached) = &gpu.decode_cache {
        if cached.key == key && cached.layers.len() == req.layers.len() {
            return Some(cached.clone());
        }
    }

    let resolve_or_decline =
        |label: &str, ty: GgmlType, w: &[u8], dbg: bool, gpu: &mut Gpu| -> Option<MatRef> {
            let Some(mat) = resolve(gpu, ty, w) else {
                if dbg {
                    eprintln!("tokenbuf declined: {label} resolve");
                }
                return None;
            };
            Some(mat)
        };
    let resolve_f32_or_decline =
        |label: &str, b: &[u8], n: usize, dbg: bool, gpu: &mut Gpu| -> Option<MatRef> {
            let Some(norm) = resolve_f32(gpu, b, n) else {
                if dbg {
                    eprintln!("tokenbuf declined: {label} norm resolve");
                }
                return None;
            };
            Some(norm)
        };

    let mut layers = Vec::with_capacity(req.layers.len());
    let mut max_ffn = 0usize;
    let mut max_slots = 1usize;
    let mut max_expert = 0usize;
    for l in req.layers {
        let gdn = match &l.gdn {
            None => None,
            Some(g) => {
                let key_dim = g.heads_k * g.d;
                let value_dim = g.heads_v * g.d;
                let channels = key_dim * 2 + value_dim;
                why!(
                    g.wqkv.2 != channels || g.zgate.2 != value_dim || g.ssm_out.2 != hidden,
                    "gdn dims"
                );
                why!(
                    g.alpha.len() != hidden * g.heads_v * 4
                        || g.beta.len() != hidden * g.heads_v * 4,
                    "gdn ab dims"
                );
                why!(g.conv1d.len() != channels * g.d_conv * 4, "gdn conv dims");
                why!(
                    g.a.len() != g.heads_v || g.dt.len() != g.heads_v || g.ssm_norm.len() != g.d,
                    "gdn vec dims"
                );
                let mats = [
                    resolve_or_decline("gdn.wqkv", g.wqkv.0, g.wqkv.1, dbg, gpu)?,
                    resolve_or_decline("gdn.zgate", g.zgate.0, g.zgate.1, dbg, gpu)?,
                    resolve_f32_or_decline("gdn.alpha", g.alpha, hidden, dbg, gpu)?,
                    resolve_f32_or_decline("gdn.beta", g.beta, hidden, dbg, gpu)?,
                    resolve_or_decline("gdn.ssm_out", g.ssm_out.0, g.ssm_out.1, dbg, gpu)?,
                ];
                let mut states = Vec::with_capacity(5);
                for (mat, n_in) in mats.iter().zip([hidden, hidden, hidden, hidden, value_dim]) {
                    let lpr = lanes_per_row(mat.ty, n_in);
                    states.push(gpu.pipeline(mat.kernel, 1, lpr)?.to_owned());
                }
                let conv1d = {
                    let addr = g.conv1d.as_ptr() as usize;
                    if addr % 4 != 0 {
                        return None;
                    }
                    let chunk = gpu.chunk_for(addr, g.conv1d.len())?;
                    NormRef {
                        chunk,
                        off: (addr - gpu.chunks[chunk].start) as u64,
                    }
                };
                Some(GdnRefs {
                    mats,
                    states: states.try_into().ok()?,
                    conv1d,
                    heads_k: g.heads_k as u32,
                    heads_v: g.heads_v as u32,
                    d: g.d as u32,
                    d_conv: g.d_conv as u32,
                    conv_off: g.conv_off as u64,
                    state_off: g.state_off as u64,
                    channels,
                    value_dim,
                })
            }
        };
        let wq_out = if l.gate_in_q { 2 * q_dim } else { q_dim };
        let mats_pre = if gdn.is_none() {
            let dims = [
                (hidden, wq_out),
                (hidden, l.wk.2),
                (hidden, l.wv.2),
                (q_dim, l.wo.2),
            ];
            why!(
                l.wq.2 != wq_out || l.wk.2 != kv || l.wv.2 != kv || l.wo.2 != hidden,
                "attn dims"
            );
            let mats = [
                resolve_or_decline("attn.wq", l.wq.0, l.wq.1, dbg, gpu)?,
                resolve_or_decline("attn.wk", l.wk.0, l.wk.1, dbg, gpu)?,
                resolve_or_decline("attn.wv", l.wv.0, l.wv.1, dbg, gpu)?,
                resolve_or_decline("attn.wo", l.wo.0, l.wo.1, dbg, gpu)?,
            ];
            Some((mats, dims))
        } else {
            None
        };
        let normflag = allow_normflag
            && runtime_normflag
            && mats_pre.as_ref().is_some_and(|(m, _)| {
                m.iter()
                    .take(3)
                    .all(|m| matches!(m.kernel, "matvec_q2_k_mv" | "matvec_q4_k_mv"))
            })
            && matches!(l.ffn, TokenFfn::Moe { .. });
        let (mats, mat_states) = match mats_pre {
            Some((mats, dims)) => {
                let mut mat_states = Vec::with_capacity(4);
                for (i, (mat, &(n_in, _))) in mats.iter().zip(&dims).enumerate() {
                    let lpr = lanes_per_row(mat.ty, n_in);
                    let wait = normflag && i < 3;
                    mat_states.push(
                        gpu.pipeline_wait(mat.vector_kernel(n_in), 1, lpr, false, false, wait)?
                            .to_owned(),
                    );
                }
                (Some(mats), Some(mat_states.try_into().ok()?))
            }
            None => (None, None),
        };
        let ffn = match &l.ffn {
            TokenFfn::Dense { gate, up, down } => {
                if gate.2 != up.2 || down.2 != hidden {
                    return None;
                }
                let mats = [
                    resolve_or_decline("ffn.gate", gate.0, gate.1, dbg, gpu)?,
                    resolve_or_decline("ffn.up", up.0, up.1, dbg, gpu)?,
                    resolve_or_decline("ffn.down", down.0, down.1, dbg, gpu)?,
                ];
                let sw_capable = |k: &str| {
                    matches!(
                        k,
                        "matvec_q2_k"
                            | "matvec_q2_k_mv"
                            | "matvec_q3_k_mv"
                            | "matvec_q4_k_mv"
                            | "matvec_q5_k_mv"
                            | "matvec_q6_k"
                            | "matvec_q6_k_mv"
                            | "matvec_q8_0"
                            | "matvec_q8_0_mv"
                    )
                };
                let activation = if l.gelu {
                    if mats[0].ty == GgmlType::Q5_0
                        && mats[1].ty == GgmlType::Q5_0
                        && hidden % 32 == 0
                        && lanes_per_row(GgmlType::Q5_0, hidden) >= 8
                    {
                        DenseActivation::GateUp
                    } else {
                        DenseActivation::Separate
                    }
                } else if sw_capable(mats[2].kernel) && sw_fuse_env {
                    DenseActivation::Down
                } else if mats[0].kernel == "matvec_q4_k_mv"
                    && mats[1].kernel == "matvec_q4_k_mv"
                    && lanes_per_row(mats[0].ty, hidden) == 16
                {
                    DenseActivation::GateUp
                } else {
                    DenseActivation::Separate
                };
                let mut states = Vec::with_capacity(3);
                for (i, (mat, n_in)) in mats.iter().zip([hidden, hidden, gate.2]).enumerate() {
                    let lpr = lanes_per_row(mat.ty, n_in);
                    let swiglu = i == 2 && activation == DenseActivation::Down;
                    if swiglu && debug_qkv() {
                        eprintln!("debug-qkv: decode swiglu-fold on {}", mat.kernel);
                    }
                    let kernel = activation.kernel(mat, i, l.gelu && mats[0].ty == GgmlType::Q5_0);
                    states.push(gpu.pipeline_full(kernel, 1, lpr, false, swiglu)?.to_owned());
                }
                max_ffn = max_ffn.max(gate.2);
                FfnRefs::Dense {
                    mats,
                    states: states.try_into().ok()?,
                    ffn_dim: gate.2,
                    activation,
                }
            }
            TokenFfn::Moe {
                router,
                router_bias,
                gate,
                up,
                down,
                expert_ffn,
                n_used,
                sigmoid,
                shared,
                shared_gate,
            } => {
                why!(
                    router.0 != GgmlType::F32
                        || router.2 > 256
                        || *n_used == 0
                        || *n_used > 16.min(router.2),
                    "router shape"
                );
                why!(
                    shared_gate.is_some() && shared.is_none(),
                    "shared gate without shared expert"
                );
                let router_ref = resolve_f32_or_decline("router", router.1, hidden, dbg, gpu)?;
                let mut mats = [
                    resolve_or_decline("ffn.gate", gate.0, gate.1, dbg, gpu)?,
                    resolve_or_decline("ffn.up", up.0, up.1, dbg, gpu)?,
                    resolve_or_decline("ffn.down", down.0, down.1, dbg, gpu)?,
                ];
                // The router is sensitive to rounding in the preceding
                // experts. Keep plain Q4_K experts on the same reductions
                // as the attention projections, for decode and row batches.
                let ordered = shared.is_none()
                    && mats[0].kernel == "matvec_q4_k_mv"
                    && mats[1].kernel == "matvec_q4_k_mv"
                    && matches!(mats[2].kernel, "matvec_q4_k_mv" | "matvec_q6_k_mv");
                let router_state = gpu
                    .pipeline_wait(
                        if ordered {
                            "matvec_router_f32"
                        } else {
                            "matvec_f32"
                        },
                        1,
                        lanes_per_row(GgmlType::F32, hidden),
                        false,
                        false,
                        normflag,
                    )?
                    .to_owned();
                let n_expert = router.2;
                let strides = [
                    (gate.1.len() / n_expert) as u64,
                    (up.1.len() / n_expert) as u64,
                    (down.1.len() / n_expert) as u64,
                ];
                let mut states = Vec::with_capacity(3);
                let n_outs = [*expert_ffn, *expert_ffn, hidden];
                let mut sw_fused = false;
                let sw_capable = |k: &str| {
                    matches!(
                        k,
                        "matvec_q2_k"
                            | "matvec_q2_k_mv"
                            | "matvec_q3_k_mv"
                            | "matvec_q4_k_mv"
                            | "matvec_q5_k_mv"
                            | "matvec_q6_k"
                            | "matvec_q6_k_mv"
                            | "matvec_expert_q4_k_mv"
                            | "matvec_expert_q6_k_mv"
                            | "matvec_q8_0"
                            | "matvec_q8_0_mv"
                    )
                };
                let shared_down_sw = match shared {
                    Some(sh) => resolve_or_decline("ffn.shared.down", sh[2].0, sh[2].1, dbg, gpu)
                        .is_some_and(|m| sw_capable(m.kernel)),
                    None => true,
                };
                for (i, ((mat, n_in), n_out)) in mats
                    .iter_mut()
                    .zip([hidden, hidden, *expert_ffn])
                    .zip(n_outs)
                    .enumerate()
                {
                    let lpr = lanes_per_row(mat.ty, n_in);
                    let kernel = indexed_kernel(mat.kernel, lpr, n_out, ordered);
                    // The row encoder reuses the same format and tail guards.
                    mat.kernel = kernel;
                    let swiglu = i == 2 && sw_capable(kernel) && shared_down_sw && sw_fuse_env;
                    if swiglu {
                        sw_fused = true;
                    }
                    states.push(gpu.pipeline_full(kernel, 1, lpr, true, swiglu)?.to_owned());
                }
                max_ffn = max_ffn.max(*expert_ffn);
                let shared_refs = match shared {
                    Some(sh) => {
                        why!(
                            sh[0].2 != *expert_ffn || sh[1].2 != *expert_ffn || sh[2].2 != hidden,
                            "shared dims"
                        );
                        let smats = [
                            resolve_or_decline("ffn.shared.gate", sh[0].0, sh[0].1, dbg, gpu)?,
                            resolve_or_decline("ffn.shared.up", sh[1].0, sh[1].1, dbg, gpu)?,
                            resolve_or_decline("ffn.shared.down", sh[2].0, sh[2].1, dbg, gpu)?,
                        ];
                        let mut sstates = Vec::with_capacity(3);
                        for (i, (mat, n_in)) in
                            smats.iter().zip([hidden, hidden, *expert_ffn]).enumerate()
                        {
                            let lpr = lanes_per_row(mat.ty, n_in);
                            let swiglu = i == 2 && sw_fused && sw_capable(mat.kernel);
                            sstates.push(
                                gpu.pipeline_full(mat.kernel, 1, lpr, false, swiglu)?
                                    .to_owned(),
                            );
                        }
                        max_slots = max_slots.max(*n_used + 1);
                        Some((smats, sstates.try_into().ok()?))
                    }
                    None => {
                        max_slots = max_slots.max(*n_used);
                        None
                    }
                };
                max_expert = max_expert.max(n_expert);
                let mega = if allow_normflag && mega_enabled() && n_expert <= 256 {
                    let gf = mega_fmt(mats[0].ty);
                    let uf = mega_fmt(mats[1].ty);
                    let df = mega_fmt(mats[2].ty);
                    let (sgf, suf, sdf) = match &shared_refs {
                        Some((smats, _)) => (
                            mega_fmt(smats[0].ty),
                            mega_fmt(smats[1].ty),
                            mega_fmt(smats[2].ty),
                        ),
                        None => (Some(0), Some(0), Some(0)),
                    };
                    match (gf, uf, df, sgf, suf, sdf) {
                        (Some(g), Some(u), Some(d), Some(sg), Some(su), Some(sd))
                            if g == u && sg == su =>
                        {
                            gpu.mega_pipeline(g, d, sg, sd).map(|p| p.to_owned())
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let gu_dual_lpr = lanes_per_row(mats[0].ty, hidden);
                let gu_dual_nr0 = (32 / gu_dual_lpr.max(1)).max(1);
                let gu_dual = if gufuse()
                    && mats[0].kernel == mats[1].kernel
                    && matches!(
                        mats[0].kernel,
                        "matvec_q2_k_mv"
                            | "matvec_q3_k_mv"
                            | "matvec_q4_k_mv"
                            | "matvec_q5_k_mv"
                            | "matvec_q6_k_mv"
                            | "matvec_expert_q4_k_mv"
                            | "matvec_expert_q6_k_mv"
                            | "matvec_q8_0_mv"
                    )
                    && strides[0] == strides[1]
                    && (*expert_ffn * *n_used) % gu_dual_nr0 == 0
                {
                    gpu.pipeline_dual(mats[0].kernel, 1, gu_dual_lpr)
                        .map(|p| p.to_owned())
                } else {
                    None
                };
                let down_tail = match &shared_refs {
                    Some((smats, _))
                        if shared_tail()
                            && mats[2].kernel == "matvec_q8_0_mv"
                            && smats[2].kernel == "matvec_q8_0_mv"
                            && mats[2].ty == smats[2].ty
                            && (hidden * (*n_used + 1)) % 2 == 0 =>
                    {
                        let lpr = lanes_per_row(mats[2].ty, *expert_ffn);
                        gpu.pipeline_shared_tail("matvec_q8_0_mv", lpr, sw_fused)
                            .map(|p| p.to_owned())
                    }
                    _ => None,
                };
                FfnRefs::Moe(MoeRefs {
                    router: router_ref,
                    router_state,
                    router_bias: match router_bias {
                        Some(b) => Some(resolve_norm(gpu, b, n_expert)?),
                        None => None,
                    },
                    n_expert,
                    mats,
                    states: states.try_into().ok()?,
                    strides,
                    expert_ffn: *expert_ffn,
                    n_used: *n_used,
                    sw_fused,
                    mega,
                    sigmoid: *sigmoid,
                    shared: shared_refs,
                    shared_gate: match shared_gate {
                        Some(sg) => {
                            why!(sg.len() != hidden * 4, "shared gate dims");
                            let mat = resolve_f32_or_decline(
                                "ffn.shared.gate_out",
                                sg,
                                hidden,
                                dbg,
                                gpu,
                            )?;
                            let state = gpu
                                .pipeline("matvec_f32", 1, lanes_per_row(GgmlType::F32, hidden))?
                                .to_owned();
                            Some((mat, state))
                        }
                        None => None,
                    },
                    gu_dual,
                    down_tail,
                })
            }
        };
        let Some(attn_norm_ref) = resolve_norm(gpu, l.attn_norm, hidden) else {
            why!(true, "attn norm resolve");
            return None;
        };
        let Some(ffn_norm_ref) = resolve_norm(gpu, l.ffn_norm, hidden) else {
            why!(true, "ffn norm resolve");
            return None;
        };
        let bias_ref = |raw: Option<&[u8]>, n: usize, gpu: &Gpu| -> Option<Option<NormRef>> {
            match raw {
                Some(b) => Some(Some(resolve_norm(gpu, b, n)?)),
                None => Some(None),
            }
        };
        layers.push(LayerRefs {
            attn_norm: attn_norm_ref,
            ffn_norm: ffn_norm_ref,
            mats,
            mat_states,
            q_bias: bias_ref(l.q_bias, q_dim, gpu)?,
            k_bias: bias_ref(l.k_bias, kv, gpu)?,
            v_bias: bias_ref(l.v_bias, kv, gpu)?,
            gdn,
            ffn,
            normflag,
        });
    }

    let cached = CachedDecodeLayers {
        key,
        layers: std::sync::Arc::from(layers),
        max_ffn,
        max_slots,
        max_expert,
    };
    gpu.decode_cache = Some(cached.clone());
    Some(cached)
}

/// Split a 256-channel attention head into workgroups. One SIMD
/// group reduces a contiguous set of 32 keys. A moving local window
/// must preserve the grouping of the remaining keys even if its first
/// workgroup is partly masked.
pub(super) fn window_tiles(end: usize, skip: usize) -> (usize, usize, usize) {
    let groups = match end {
        ..=2048 => 1,
        2049..=4096 => 2,
        _ => 4,
    };
    let width = groups * 32;
    // Preserve the lane of each partial in the final 32-way
    // reduction when the window slides past an entire workgroup.
    let lead = skip % (width * 32);
    let parts = (end - skip + lead).div_ceil(width).min(32);
    (groups, parts, lead)
}

/// The activation is evaluated exactly once. GateUp stores the product in
/// the gate buffer, while Down reads both projections via SWIGLU_X.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DenseActivation {
    Separate,
    GateUp,
    Down,
}

impl DenseActivation {
    /// The fused gate and the FFN-specific Q6_K dot apply to both
    /// ordinary generation and every speculative verification row.
    pub(super) fn kernel(self, mat: &MatRef, i: usize, gelu: bool) -> &'static str {
        match mat.kernel {
            "matvec_q5_0" if i == 0 && self == DenseActivation::GateUp => "matvec_geglu_q5_0",
            "matvec_q4_k_mv" if i == 0 && self == DenseActivation::GateUp => "matvec_gate_up_q4_k",
            // A post-normalized GeGLU consumes the standard dot order.
            "matvec_q6_k_mv" if !gelu => "matvec_ffn_q6_k",
            other => other,
        }
    }

    pub(super) fn bind_up(self, enc: &metal::ComputeCommandEncoderRef, gpu: &Gpu, up: &MatRef) {
        if self == Self::GateUp {
            enc.set_buffer(7, Some(&gpu.chunks[up.chunk].buf), 0);
            enc.set_bytes(8, 8, (&up.w_off as *const u64).cast());
        }
    }
}

#[allow(clippy::large_enum_variant)]
#[derive(Clone)]
pub(super) enum FfnRefs {
    Dense {
        mats: [MatRef; 3],
        states: [ComputePipelineState; 3],
        ffn_dim: usize,
        activation: DenseActivation,
    },
    Moe(MoeRefs),
}

/// A resolved MoE feed-forward block.
#[derive(Clone)]
pub(super) struct MoeRefs {
    pub(super) router: MatRef,
    pub(super) router_state: ComputePipelineState,
    pub(super) router_bias: Option<NormRef>,
    pub(super) n_expert: usize,
    pub(super) mats: [MatRef; 3],
    pub(super) states: [ComputePipelineState; 3],
    pub(super) strides: [u64; 3],
    pub(super) expert_ffn: usize,
    pub(super) n_used: usize,
    pub(super) sw_fused: bool,
    pub(super) mega: Option<ComputePipelineState>,
    pub(super) sigmoid: bool,
    pub(super) shared: Option<([MatRef; 3], [ComputePipelineState; 3])>,
    /// qwen35moe's shared-expert gate projection (F32 [hidden]);
    /// its raw logit becomes the shared slot's weight.
    pub(super) shared_gate: Option<(MatRef, ComputePipelineState)>,
    /// gate + up as one dual-output indexed dispatch
    /// (ALLPAKA_DECODE_GUFUSE).
    pub(super) gu_dual: Option<ComputePipelineState>,
    /// Indexed down with SHARED_TAIL: routed + shared Q8_0 down in one
    /// launch (`ALLPAKA_SHARED_TAIL=1`).
    pub(super) down_tail: Option<ComputePipelineState>,
}

/// Compatibility API for callers that expect a diagnostic on decline.
pub fn decode_token_checked(req: &TokenReq) -> Result<TokenOut, DecodeDecline> {
    match try_decode_token(req) {
        Ok(Some(out)) => Ok(out),
        Ok(None) => Err(DecodeDecline {
            stage: "backend-decode",
            reason: "request shape, tensor format, or Metal pipeline is unsupported",
        }),
        Err(reason) => Err(DecodeDecline {
            stage: "metal-command",
            reason,
        }),
    }
}

/// Only a pre-submission decline permits a fallback. An execution error
/// can leave the recurrent state partially advanced.
pub fn try_decode_token(req: &TokenReq) -> Result<Option<TokenOut>, &'static str> {
    try_token_pass(req, BatchHead::Verify, None)
}

/// Local layers use a separate rotary table and a suffix of the same KV
/// cache. Keep both parameters scoped to the request, including retries.
pub fn try_decode_token_swa(
    req: &TokenReq,
    rope: &[[f32; 2]],
    window: usize,
) -> Result<Option<TokenOut>, &'static str> {
    try_token_pass(
        req,
        BatchHead::Verify,
        Some(LocalAttention { rope, window }),
    )
}

#[derive(Clone, Copy)]
pub(super) struct LocalAttention<'a> {
    pub(super) rope: &'a [[f32; 2]],
    pub(super) window: usize,
}

/// Consecutive Gemma inputs share one cache. The local table and
/// attention window are applied only to the sliding layers.
pub fn try_decode_rows_swa(
    req: &TokenReq,
    head: BatchHead,
    rope: &[[f32; 2]],
    window: usize,
) -> Result<Option<TokenOut>, &'static str> {
    if req.m < 2
        || req.argmax != (head == BatchHead::Verify)
        || req.ssm_slots.is_some()
        || !req.layers.iter().any(|l| l.gemma_extras())
    {
        return Ok(None);
    }
    try_token_pass(req, head, Some(LocalAttention { rope, window }))
}

pub(super) fn copy_post_norms(req: &TokenReq, hidden: usize, dst: &mut [f32]) -> Option<()> {
    let mut rows = dst.chunks_exact_mut(hidden);
    for layer in req.layers {
        rows.next()?.copy_from_slice(layer.post_attn_norm?);
        rows.next()?.copy_from_slice(layer.post_ffn_norm?);
    }
    Some(())
}

/// Score the final row of a short prompt. Unlike verification this never
/// materializes a vocabulary-sized output for each input token. A decline
/// happens before submission, so the normal prefill path may retry it.
pub fn try_prompt_tokens(req: &TokenReq) -> Result<Option<TokenOut>, &'static str> {
    if !(2..=BatchHead::Last.max_rows()).contains(&req.m) || req.argmax || req.ssm_slots.is_some() {
        return Ok(None);
    }
    try_token_pass(req, BatchHead::Last, None)
}

fn try_token_pass(
    req: &TokenReq,
    head: BatchHead,
    local: Option<LocalAttention>,
) -> Result<Option<TokenOut>, &'static str> {
    use std::sync::atomic::Ordering::Relaxed;
    DECODE_ATTEMPTS.fetch_add(1, Relaxed);
    match objc::rc::autoreleasepool(|| decode_steps(req, &mut [], head, local, &[])).transpose()? {
        Some(out) => {
            DECODE_SUCCESSES.fetch_add(1, Relaxed);
            Ok(Some(out))
        }
        None => {
            DECODE_DECLINES.fetch_add(1, Relaxed);
            Ok(None)
        }
    }
}

pub fn decode_token(req: &TokenReq) -> Option<TokenOut> {
    objc::rc::autoreleasepool(|| decode_steps(req, &mut [], BatchHead::Verify, None, &[]))
        .and_then(Result::ok)
}

/// A nonempty output slice chains consecutive greedy tokens with one host
/// wait. Each argmax lands at the next embedding's input offset. A missing
/// result means nothing was submitted. A failed command may have advanced
/// recurrent state, so a caller must not retry those steps in place.
fn decode_steps(
    req: &TokenReq,
    history: &mut [u32],
    head: BatchHead,
    local: Option<LocalAttention>,
    excluded: &[u32],
) -> Option<Result<TokenOut, &'static str>> {
    let chain = (!history.is_empty()).then_some(history.len());
    let shape = TokenShape::check(req, chain, head, local)?;
    let Some(Some(cell)) = GPU.get().map(|c| c.as_ref()) else {
        return declined("no gpu");
    };
    let mut gpu = lock_cell(cell);
    let resolved = resolve_decode_layers(
        &mut gpu,
        req,
        shape.hidden,
        shape.q_dim,
        shape.kv,
        shape.span,
        chain.is_none(),
        crate::runtime::get().tokenbuf_debug,
    )?;
    let layers = &*resolved.layers;
    // The batched pass resolves its own projection and attention pipelines.
    if req.m > 1 {
        return encode_token_rows(req, &mut gpu, layers, head, local);
    }

    let results = history.len();
    let pass = TokenPass::prepare(&mut gpu, req, &shape, &resolved, local, excluded, results)?;
    let mut enc = TokenEncoder::new(pass.gpu, layers, chain);
    let steps = chain.unwrap_or(1);
    for step in 0..steps {
        pass.embed(&mut enc, step);
        let mut deferred = None;
        for (li, (l, refs)) in req.layers.iter().zip(layers).enumerate() {
            pass.attention_norm(&mut enc, li, refs, deferred.take());
            if let Some(gdn) = &refs.gdn {
                pass.gated_delta(&mut enc, l, gdn);
            } else {
                pass.project_qkv(&mut enc, li, l, refs);
                pass.attend(&mut enc, step, l, refs);
                pass.project_attention(&mut enc, refs);
            }
            if pass.mega_ffn(&mut enc, li, refs) {
                continue;
            }
            pass.ffn_norm(&mut enc, li, refs);
            match &refs.ffn {
                FfnRefs::Dense {
                    mats,
                    states,
                    ffn_dim,
                    activation,
                } => pass.dense_ffn(&mut enc, l.gelu, mats, states, *ffn_dim, *activation),
                FfnRefs::Moe(moe) => deferred = pass.moe_ffn(&mut enc, refs, moe),
            }
            enc.end_layer(li, deferred.is_none());
        }
        pass.project_output(&mut enc, deferred);
        if req.argmax {
            pass.select_token(&mut enc, step);
            if step + 1 < steps {
                enc.next_token(req);
            }
        }
    }
    if !enc.finish(steps) {
        return Some(Err("Metal decode command failed"));
    }
    Some(Ok(pass.read(history)))
}

pub(super) use crate::gpu::common::{dq_fmt, row_bytes};

/// Encode all steps starting at the supplied seed. Metal does not need
/// a preceding single-token launch to capture a graph.
pub fn decode_greedy_chain_checked(
    req: &TokenReq,
    steps: usize,
) -> Result<Option<Vec<u32>>, &'static str> {
    decode_greedy_chain_excluding(req, steps, None, &[])
}

/// Decode a Gemma chain with one local rotary row per input position.
/// Global layers continue to use the full context and the request's table.
pub fn decode_greedy_chain_swa(
    req: &TokenReq,
    steps: usize,
    rope: &[[f32; 2]],
    window: usize,
) -> Result<Option<Vec<u32>>, &'static str> {
    decode_greedy_chain_excluding(req, steps, Some((rope, window)), &[])
}

/// Decode with a fixed set of token IDs suppressed at every greedy step.
/// Accept strictly increasing in-vocabulary IDs so the mask kernel never
/// writes outside the logits or races on a duplicate ID. Larger masks
/// decline before submission because inline Metal arguments fit 4 KiB.
pub fn decode_greedy_chain_excluding(
    req: &TokenReq,
    steps: usize,
    local: Option<(&[[f32; 2]], usize)>,
    excluded: &[u32],
) -> Result<Option<Vec<u32>>, &'static str> {
    if excluded.len() > 1024
        || excluded.len() >= req.output.2
        || excluded
            .last()
            .is_some_and(|&id| id as usize >= req.output.2)
        || excluded.windows(2).any(|w| w[0] >= w[1])
    {
        return Ok(None);
    }
    let local = local.map(|(rope, window)| LocalAttention { rope, window });
    if steps == 0 {
        return Ok(Some(Vec::new()));
    }
    if !is_attached()
        || req.embd.is_none()
        || steps > req.cache_capacity.saturating_sub(req.pos)
        || req.layers.iter().any(|l| l.gemma_extras()) != local.is_some()
    {
        return Ok(None);
    }
    let mut ids = vec![0u32; steps];
    let Some(result) = objc::rc::autoreleasepool(|| {
        decode_steps(req, &mut ids, BatchHead::Verify, local, excluded)
    }) else {
        return Ok(None);
    };
    DECODE_ATTEMPTS.fetch_add(steps as u64, Ordering::Relaxed);
    result?;
    DECODE_SUCCESSES.fetch_add(steps as u64, Ordering::Relaxed);
    Ok(Some(ids))
}

/// Compatibility entry point for attention-only chains. The checked call
/// is required for recurrent models so a failed update cannot be replayed.
pub fn decode_greedy_continue(req: &TokenReq, n_more: usize) -> Option<Vec<u32>> {
    if n_more > 0 && req.ssm.is_some() {
        return None;
    }
    decode_greedy_chain_checked(req, n_more).ok().flatten()
}

/// Each query tile must fit within a single KV head. With fewer than 64
/// heads, pairs leave more independent work for the GPU than quads do.
pub(super) fn split_layout(
    head_dim: usize,
    heads: usize,
    kv_heads: usize,
) -> Option<(&'static str, usize)> {
    let group = if heads == 0 && kv_heads == 0 {
        // A recurrent-only model does not dispatch attention.
        1
    } else {
        if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 {
            return None;
        }
        heads / kv_heads
    };
    match head_dim {
        64 if group % 2 == 0 => Some(("attend_split_64_pair", 2)),
        64 => Some(("attend_split_64", 1)),
        128 if heads >= 64 && group % 4 == 0 => Some(("attend_split_quad", 4)),
        128 if group % 2 == 0 => Some(("attend_split_pair", 2)),
        128 => Some(("attend_split", 1)),
        256 if group % 2 == 0 => Some(("attend_split_256_pair", 2)),
        256 => Some(("attend_split_256", 1)),
        _ => None,
    }
}
