//! Nemotron-H's feed-forward blocks: a gateless `down(relu(up x)^2)` MLP,
//! alone or as the experts of a routed block.
//!
//! The reference is llama.cpp's `build_ffn_layer` for `nemotron_h`. The
//! routed block scores every expert with a sigmoid, picks the top-k by score
//! plus a selection-only bias, runs the winners in an optional latent space
//! (`ffn_latent_down` in, `ffn_latent_up` out) and adds an always-on shared
//! MLP that reads the full-width activations.

use super::loader::add_bias_rows;
use super::moe::{route_gated_into_slice, RoutingPolicy};
use super::{trace_enabled, trace_line};
use crate::config::Gating;
use allpaka_backend::{ops, quantmat::QuantMat};
use anyhow::Result;
use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The experts one row picks, ascending, and how far the weakest of them
/// sits above the best expert left out, in the units of the selection (the
/// gated score plus the selection-only bias). A margin near zero is a pick
/// that numeric noise can flip.
fn route_margin(row: &[f32], k: usize, gating: Gating, bias: Option<&[f32]>) -> (Vec<usize>, f32) {
    let k = k.min(row.len());
    let mut top = vec![(0usize, 0f32); (k + 1).min(row.len())];
    // Unnormalised and unscaled, so every weight is the gated score itself.
    route_gated_into_slice(row, top.len(), gating, false, 1.0, bias, &mut top);
    let selection = |&(e, score): &(usize, f32)| score + bias.map_or(0.0, |b| b[e]);
    let margin = if k > 0 && top.len() > k {
        selection(&top[k - 1]) - selection(&top[k])
    } else {
        f32::INFINITY
    };
    let mut picks: Vec<usize> = top[..k].iter().map(|&(e, _)| e).collect();
    picks.sort_unstable();
    (picks, margin)
}

/// `x <- relu(x)^2`, the activation of every Nemotron FFN.
#[inline]
fn relu_sqr(x: &mut [f32]) {
    for v in x.iter_mut() {
        let r = v.max(0.0);
        *v = r * r;
    }
}

/// `down(relu(up x + b_up)^2) + b_down`: no gate projection at all.
pub(crate) struct Relu2Mlp<'a> {
    pub(crate) up: QuantMat<'a>,
    pub(crate) down: QuantMat<'a>,
    pub(crate) up_bias: Option<Vec<f32>>,
    pub(crate) down_bias: Option<Vec<f32>>,
}

impl Relu2Mlp<'_> {
    pub(crate) fn forward_batch(&self, hs: &[f32], m: usize) -> Result<Vec<f32>> {
        let mut act = self.up.matmul(hs, m)?;
        if let Some(b) = &self.up_bias {
            add_bias_rows(&mut act, b);
        }
        relu_sqr(&mut act);
        let mut out = self.down.matmul(&act, m)?;
        if let Some(b) = &self.down_bias {
            add_bias_rows(&mut out, b);
        }
        Ok(out)
    }
}

pub(crate) struct Relu2Moe<'a> {
    /// `hidden -> n_expert` on the full-width activations.
    pub(crate) router: QuantMat<'a>,
    /// Added to the sigmoid scores for the top-k selection only
    /// (`exp_probs_b`); the weights stay the unbiased scores.
    pub(crate) select_bias: Option<Vec<f32>>,
    /// `hidden -> width` in front of the experts (Nemotron 3 Super).
    pub(crate) latent_down: Option<QuantMat<'a>>,
    /// `width -> hidden` behind the weighted sum of the experts.
    pub(crate) latent_up: Option<QuantMat<'a>>,
    /// Stacked `[n_expert * expert_ffn, width]`; expert `e` is a row band.
    pub(crate) up_exps: QuantMat<'a>,
    /// Stacked `[n_expert * width, expert_ffn]`.
    pub(crate) down_exps: QuantMat<'a>,
    /// The always-on shared expert, added unweighted.
    pub(crate) shared: Option<Relu2Mlp<'a>>,
    pub(crate) routing: RoutingPolicy,
    pub(crate) expert_ffn: usize,
    /// What the experts read and write: the latent size, or `hidden`.
    pub(crate) width: usize,
}

impl Relu2Moe<'_> {
    /// Every routed expert of the chunk in one GPU submission, then the
    /// weighted combine on the host. `None` when the GPU declines.
    fn grouped(
        &self,
        latent: &[f32],
        m: usize,
        groups: &[Vec<(usize, f32)>],
        used: &[usize],
    ) -> Option<Vec<f32>> {
        let width = self.width;
        let mut table = Vec::with_capacity(used.len());
        let mut tok = Vec::new();
        for &e in used {
            table.push([e as u32, tok.len() as u32, groups[e].len() as u32]);
            tok.extend(groups[e].iter().map(|&(i, _)| i as u32));
        }
        let outs = QuantMat::relu2_grouped(
            &self.up_exps,
            &self.down_exps,
            self.router.n_out,
            width,
            self.expert_ffn,
            &table,
            &latent[..m * width],
            &tok,
        )?;
        if outs.len() != tok.len() * width {
            return None;
        }
        let mut mixed = vec![0f32; m * width];
        let mut row = 0;
        for &e in used {
            for &(i, weight) in &groups[e] {
                ops::add_scaled_slice(
                    &mut mixed[i * width..(i + 1) * width],
                    &outs[row * width..(row + 1) * width],
                    weight,
                );
                row += 1;
            }
        }
        Some(mixed)
    }

    pub(crate) fn forward_batch(&self, hs: &[f32], m: usize) -> Result<Vec<f32>> {
        let width = self.width;
        let n_expert = self.router.n_out;
        let k = self.routing.n_used.min(n_expert);
        let logits = self.router.matmul(hs, m)?;
        let mut picks = vec![(0usize, 0f32); m * k];
        if k > 0 {
            for (dst, row) in picks.chunks_mut(k).zip(logits.chunks(n_expert)) {
                route_gated_into_slice(
                    row,
                    k,
                    self.routing.gating,
                    self.routing.weights_norm,
                    self.routing.weights_scale,
                    self.select_bias.as_deref(),
                    dst,
                );
            }
        }
        if m > 0 && trace_enabled() {
            static CALL: AtomicUsize = AtomicUsize::new(0);
            let call = CALL.fetch_add(1, Ordering::Relaxed);
            // The last row is the position whose logits the caller reads.
            let (picks, margin) = route_margin(
                &logits[(m - 1) * n_expert..m * n_expert],
                k,
                self.routing.gating,
                self.select_bias.as_deref(),
            );
            trace_line(&format!(
                "trace relu2_route-{call} picks={picks:?} margin={margin:.6}"
            ));
        }

        // Tokens that picked the same expert share its matmuls, so an
        // expert's weights are read once per chunk.
        let mut groups: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_expert];
        if k > 0 {
            for (i, row) in picks.chunks(k).enumerate() {
                for &(e, weight) in row {
                    groups[e].push((i, weight));
                }
            }
        }
        let used: Vec<usize> = (0..n_expert).filter(|&e| !groups[e].is_empty()).collect();

        let latent: Cow<'_, [f32]> = match &self.latent_down {
            Some(w) => Cow::Owned(w.matmul(hs, m)?),
            None => Cow::Borrowed(hs),
        };
        if let Some(mixed) = self.grouped(&latent, m, &groups, &used) {
            let mut out = match &self.latent_up {
                Some(w) => w.matmul(&mixed, m)?,
                None => mixed,
            };
            if let Some(shared) = &self.shared {
                ops::add_assign_slice(&mut out, &shared.forward_batch(hs, m)?);
            }
            return Ok(out);
        }
        let mut ups = Vec::with_capacity(used.len());
        let mut downs = Vec::with_capacity(used.len());
        let mut gathered = Vec::with_capacity(used.len());
        for &e in &used {
            ups.push(
                self.up_exps
                    .slice_rows(e * self.expert_ffn, self.expert_ffn)?,
            );
            downs.push(self.down_exps.slice_rows(e * width, width)?);
            let mut rows = Vec::with_capacity(groups[e].len() * width);
            for &(i, _) in &groups[e] {
                rows.extend_from_slice(&latent[i * width..(i + 1) * width]);
            }
            gathered.push(rows);
        }
        let up_items: Vec<(&QuantMat, &[f32])> = ups
            .iter()
            .zip(&gathered)
            .map(|(w, x)| (w, x.as_slice()))
            .collect();
        let mut acts = QuantMat::matmul_many(&up_items)?;
        for act in &mut acts {
            relu_sqr(act);
        }
        let down_items: Vec<(&QuantMat, &[f32])> = downs
            .iter()
            .zip(&acts)
            .map(|(w, x)| (w, x.as_slice()))
            .collect();
        let outs = QuantMat::matmul_many(&down_items)?;

        let mut mixed = vec![0f32; m * width];
        for (gi, &e) in used.iter().enumerate() {
            for (row, &(i, weight)) in groups[e].iter().enumerate() {
                ops::add_scaled_slice(
                    &mut mixed[i * width..(i + 1) * width],
                    &outs[gi][row * width..(row + 1) * width],
                    weight,
                );
            }
        }
        let mut out = match &self.latent_up {
            Some(w) => w.matmul(&mixed, m)?,
            None => mixed,
        };
        if let Some(shared) = &self.shared {
            ops::add_assign_slice(&mut out, &shared.forward_batch(hs, m)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::{route_margin, Gating};

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    #[test]
    fn the_margin_is_the_gap_to_the_best_expert_left_out() {
        let row = [0.0, 2.0, 1.9, -1.0];
        let (picks, margin) = route_margin(&row, 2, Gating::Sigmoid, None);
        assert_eq!(picks, [1, 2]);
        assert!(
            (margin - (sigmoid(1.9) - sigmoid(0.0))).abs() < 1e-6,
            "{margin}"
        );
    }

    #[test]
    fn the_selection_bias_moves_both_the_picks_and_the_margin() {
        let row = [0.0, 2.0, 1.9, -1.0];
        let bias = [0.4, 0.0, 0.0, 0.0];
        let (picks, margin) = route_margin(&row, 2, Gating::Sigmoid, Some(&bias));
        assert_eq!(picks, [0, 1]);
        assert!(
            (margin - (sigmoid(2.0) - sigmoid(1.9))).abs() < 1e-6,
            "{margin}"
        );
    }

    #[test]
    fn picking_every_expert_leaves_nothing_to_flip() {
        let (picks, margin) = route_margin(&[0.5, -0.5], 2, Gating::Sigmoid, None);
        assert_eq!(picks, [0, 1]);
        assert_eq!(margin, f32::INFINITY);
    }
}
