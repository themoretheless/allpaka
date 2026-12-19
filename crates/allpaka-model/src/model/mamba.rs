//! Mamba2 selective state space mixer (Nemotron-H's recurrent blocks).
//!
//! The reference is llama.cpp's `build_mamba2_layer` with ggml's `ssm_conv`
//! and `ssm_scan`: one projection splits into a gate `z`, the conv input
//! `xBC` and a per-head step `dt`; a depthwise causal conv and SiLU turn
//! `xBC` into the scan's input `x` and its `B` / `C` read and write vectors;
//! the scan decays every channel's `d_state` vector by `exp(softplus(dt) * A)`
//! and reads it back through `C`.

use super::{trace, Model, Session};
use allpaka_backend::{ops, quantmat::QuantMat, thread_pool::par_chunks_mut};
use anyhow::Result;

pub(crate) struct MambaLayer<'a> {
    /// `hidden -> 2 * d_inner + 2 * n_group * d_state + n_head`: `z`, `xBC`
    /// and `dt`, in that order.
    pub(crate) w_in: QuantMat<'a>,
    /// Depthwise conv taps, pre-transposed to `[d_conv][channels]` so each
    /// tap is one contiguous row; the last tap meets the current token.
    pub(crate) conv1d_t: Vec<f32>,
    /// Conv bias per channel (zeros when the file has none).
    pub(crate) conv_bias: Vec<f32>,
    /// Per-head step bias, added before the softplus.
    pub(crate) dt_bias: Vec<f32>,
    /// Per-head decay rate, stored as `-exp(A_log)`.
    pub(crate) a: Vec<f32>,
    /// Per-head skip weight on the scan input.
    pub(crate) d: Vec<f32>,
    /// Grouped RMS norm weights, `d_inner` of them.
    pub(crate) norm: Vec<f32>,
    /// `d_inner -> hidden`.
    pub(crate) w_out: QuantMat<'a>,
}

/// `ln(1 + e^x)` as ggml's `ssm_scan` computes it: `log1p` keeps the small
/// steps that `ln(1 + e^x)` would round to zero.
#[inline]
fn softplus(x: f32) -> f32 {
    if x <= 20.0 {
        x.exp().ln_1p()
    } else {
        x
    }
}

/// The geometry of one Mamba2 block, read once per call.
struct Shape {
    d_inner: usize,
    d_state: usize,
    n_head: usize,
    d_conv: usize,
    head_dim: usize,
    heads_per_group: usize,
    group_dim: usize,
    /// `n_group * d_state`: the width of each of `B` and `C`.
    bc: usize,
    /// `d_inner + 2 * bc`: what the conv carries.
    channels: usize,
    /// The projection's row: `z`, `xBC`, `dt`.
    d_in: usize,
    eps: f32,
}

impl MambaLayer<'_> {
    /// Conv, scan, gate and norm over the consecutive rows of the input
    /// projection `proj`, advancing the block's conv window and scan state.
    /// `y` receives the normed rows, `d_inner` each.
    ///
    /// Rows depend on each other only through the window and the state, and
    /// a channel's state on nothing but its own history, so the conv runs
    /// one row per task and the scan one head per task, each head walking
    /// the rows in order. A single decoded token spreads over the cores the
    /// same way.
    fn rows(
        &self,
        g: &Shape,
        proj: &[f32],
        conv: &mut [f32],
        state: &mut [f32],
        y: &mut [f32],
        traced: Option<usize>,
    ) {
        let (channels, d_in, d_inner, d_state) = (g.channels, g.d_in, g.d_inner, g.d_state);
        let m = proj.len() / d_in;
        let raw = |row: usize| &proj[row * d_in + d_inner..row * d_in + d_inner + channels];

        // Depthwise causal conv, then SiLU. The taps of row `i` are the
        // `d_conv` raw `xBC` rows ending at it; the window holds the ones
        // that precede this call, oldest first.
        let kept = g.d_conv - 1;
        let mut xbc = vec![0f32; m * channels];
        {
            let window: &[f32] = conv;
            par_chunks_mut(&mut xbc, channels, |i, _, out| {
                out.copy_from_slice(&self.conv_bias);
                for j in 0..g.d_conv {
                    let src = match (i + j).checked_sub(kept) {
                        Some(row) => raw(row),
                        None => &window[(i + j) * channels..(i + j + 1) * channels],
                    };
                    let tap = &self.conv1d_t[j * channels..(j + 1) * channels];
                    for ((dst, &x), &w) in out.iter_mut().zip(src).zip(tap) {
                        *dst += x * w;
                    }
                }
                for v in out.iter_mut() {
                    *v = ops::silu(*v);
                }
            });
        }
        // The window moves on to the last `d_conv - 1` raw rows seen.
        let fresh = m.min(kept);
        conv.copy_within(fresh * channels.., 0);
        for (slot, row) in (kept - fresh..kept).zip(m - fresh..m) {
            conv[slot * channels..(slot + 1) * channels].copy_from_slice(raw(row));
        }

        // Each head's step and decay, per row.
        let mut steps = vec![0f32; m * g.n_head];
        let mut decays = vec![0f32; m * g.n_head];
        for i in 0..m {
            let dt = &proj[i * d_in + d_inner + channels..(i + 1) * d_in];
            for h in 0..g.n_head {
                let step = softplus(dt[h] + self.dt_bias[h]);
                steps[i * g.n_head + h] = step;
                decays[i * g.n_head + h] = (step * self.a[h]).exp();
            }
        }

        // The scan. A head owns `head_dim` channels of state and writes
        // their outputs channel-major, so both split into disjoint tasks.
        let mut scanned = vec![0f32; d_inner * m];
        {
            let (xbc, steps, decays) = (&xbc, &steps, &decays);
            let mut heads: Vec<(&mut [f32], &mut [f32])> = state
                .chunks_mut(g.head_dim * d_state)
                .zip(scanned.chunks_mut(g.head_dim * m))
                .collect();
            par_chunks_mut(&mut heads, 1, |h, _, head| {
                let (cells, outs) = &mut head[0];
                let group = h / g.heads_per_group;
                let (write, read) = (d_inner + group * d_state, d_inner + g.bc + group * d_state);
                let skip = self.d[h];
                for (c, (cell, out)) in cells
                    .chunks_mut(d_state)
                    .zip(outs.chunks_mut(m))
                    .enumerate()
                {
                    let ch = h * g.head_dim + c;
                    for (i, out) in out.iter_mut().enumerate() {
                        let row = &xbc[i * channels..(i + 1) * channels];
                        let x = row[ch];
                        let x_step = x * steps[i * g.n_head + h];
                        let decay = decays[i * g.n_head + h];
                        for (sv, &bv) in cell.iter_mut().zip(&row[write..write + d_state]) {
                            *sv = *sv * decay + bv * x_step;
                        }
                        let sum = ops::dot(cell, &row[read..read + d_state]);
                        // The skip connection, then the gate.
                        *out = (sum + x * skip) * ops::silu(proj[i * d_in + ch]);
                    }
                }
            });
        }

        // Back to rows, and the grouped norm.
        let scanned = &scanned;
        par_chunks_mut(y, d_inner, |i, _, y_row| {
            for (ch, v) in y_row.iter_mut().enumerate() {
                *v = scanned[ch * m + i];
            }
            if i == 0 {
                if let Some(li) = traced {
                    trace("mamba_conv", li, &xbc[..channels]);
                    trace("mamba_scan", li, y_row);
                }
            }
            for (group, w) in y_row
                .chunks_mut(g.group_dim)
                .zip(self.norm.chunks(g.group_dim))
            {
                ops::rmsnorm(group, w, g.eps);
            }
        });
    }
}

impl<'a> Model<'a> {
    /// The Mamba2 branch of one block over `m` consecutive tokens, updating
    /// the layer's conv window and scan state in the session. `hs` is the
    /// normed input rows; returns the branch output (before the residual
    /// add), `m * hidden`.
    pub(crate) fn mamba_forward(
        &self,
        li: usize,
        layer: &MambaLayer<'a>,
        hs: &[f32],
        m: usize,
        s: &mut Session,
    ) -> Result<Vec<f32>> {
        let c = &self.config;
        let ssm = c.ssm.as_ref().expect("mamba layer without ssm config");
        let (d_inner, d_state) = (ssm.d_inner as usize, ssm.d_state as usize);
        let (n_head, n_group) = (ssm.dt_rank as usize, ssm.n_group as usize);
        let bc = n_group * d_state;
        let g = Shape {
            d_inner,
            d_state,
            n_head,
            d_conv: ssm.d_conv as usize,
            head_dim: d_inner / n_head,
            heads_per_group: n_head / n_group,
            group_dim: d_inner / n_group,
            bc,
            channels: ssm.conv_channels(),
            d_in: 2 * d_inner + 2 * bc + n_head,
            eps: c.rms_eps,
        };

        let proj = layer.w_in.matmul(hs, m)?;
        trace("mamba_in", li, &proj[..g.d_in.min(proj.len())]);

        let st = s.ssm.as_mut().expect("mamba session without ssm cache");
        anyhow::ensure!(st.slots_fit(m), "batch exceeds armed rollback slots");
        let n_conv = (g.d_conv - 1) * g.channels;
        let n_state = d_inner * d_state;
        debug_assert_eq!(st.state_per_layer(), n_state);
        // Rollback slots: when armed, every row's window and state are also
        // mirrored into the row's slot, as the gated delta net does.
        let slot_ptrs = st.slot_write_ptrs(li);
        let slot = st.slot_of(li);
        let (conv_all, state_all) = st.both_mut();
        let conv = &mut conv_all[slot * n_conv..(slot + 1) * n_conv];
        let state = &mut state_all[slot * n_state..(slot + 1) * n_state];

        let mut y = vec![0f32; m * d_inner];
        match slot_ptrs {
            None => layer.rows(&g, &proj[..m * g.d_in], conv, state, &mut y, Some(li)),
            // A slot wants the window and state as they stand after its
            // own row, so the rows go one at a time.
            Some((_, _, dp, conv_off, state_off, ncv, nst, total)) => {
                debug_assert_eq!((conv.len(), state.len()), (ncv, nst));
                for i in 0..m {
                    layer.rows(
                        &g,
                        &proj[i * g.d_in..(i + 1) * g.d_in],
                        conv,
                        state,
                        &mut y[i * d_inner..(i + 1) * d_inner],
                        (i == 0).then_some(li),
                    );
                    // Copy from `conv` / `state` themselves, not through the
                    // source pointers `slot_write_ptrs` returned: those predate
                    // the `&mut` slices `both_mut` made over the same memory.
                    // SAFETY: the slot buffer was armed with one whole-region
                    // slot of `total` floats per chunk row and `slots_fit(m)`
                    // held above, so `i * total + conv_off + ncv` and
                    // `i * total + state_off + nst` are in bounds for `i < m`.
                    // `conv` / `state` are `ncv` / `nst` long and live in the
                    // store, a different allocation from the slot buffer.
                    unsafe {
                        let slot = dp.add(i * total);
                        std::ptr::copy_nonoverlapping(conv.as_ptr(), slot.add(conv_off), ncv);
                        std::ptr::copy_nonoverlapping(state.as_ptr(), slot.add(state_off), nst);
                    }
                }
            }
        }
        let projected = layer.w_out.matmul(&y, m)?;
        trace("mamba_out", li, &projected);
        Ok(projected)
    }
}
