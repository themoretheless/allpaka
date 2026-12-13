//! Host routing shared by the layer-by-layer and grouped prefill paths.
use super::types::GroupedRoute;
use crate::ops;
use std::borrow::Cow;

const STACK_EXPERTS: usize = 256;

/// Expert-major rows for matrix multiplication and token-major CSR for
/// combining their results. Shared rows, when present, follow the routed rows.
#[derive(Default)]
pub struct ExpertGroups {
    pub table: Vec<[u32; 3]>,
    pub tok: Vec<u32>,
    pub tok_off: Vec<u32>,
    pub hit_row: Vec<u32>,
    pub hit_w: Vec<f32>,
}

impl GroupedRoute<'_> {
    /// Write the highest scoring experts first. Bias affects selection only.
    /// Normalize the unbiased weights before applying the model's scale.
    /// As with the model's logits, a bias vector must cover all experts.
    #[inline]
    pub fn pick_into(&self, logits: &[f32], dst: &mut [(usize, f32)]) {
        let n = logits.len();
        let k = self.n_used.min(n).min(dst.len());
        if k == 0 {
            return;
        }

        assert!(
            self.bias.is_none_or(|b| b.len() >= n),
            "missing expert selection bias"
        );
        let mut scores_stack = [0.0f32; STACK_EXPERTS];
        let mut scores_vec;
        let scores: &mut [f32] = if n <= scores_stack.len() {
            scores_stack[..n].copy_from_slice(logits);
            &mut scores_stack[..n]
        } else {
            scores_vec = logits.to_vec();
            &mut scores_vec
        };

        if self.sigmoid {
            ops::sigmoid(scores);
        } else {
            ops::softmax(scores);
        }

        let mut sel_stack = [0.0f32; STACK_EXPERTS];
        let selection: Cow<'_, [f32]> = match self.bias {
            Some(b) if n <= sel_stack.len() => {
                for i in 0..n {
                    sel_stack[i] = scores[i] + b[i];
                }
                Cow::Borrowed(&sel_stack[..n])
            }
            Some(b) => Cow::Owned(scores.iter().zip(b).map(|(s, b)| s + b).collect()),
            None => Cow::Borrowed(scores),
        };

        let mut order_buf = [0usize; STACK_EXPERTS];
        let mut order_vec;
        let order: &mut [usize] = if n <= order_buf.len() {
            for (i, slot) in order_buf[..n].iter_mut().enumerate() {
                *slot = i;
            }
            &mut order_buf[..n]
        } else {
            order_vec = (0..n).collect::<Vec<usize>>();
            &mut order_vec
        };

        if k < order.len() {
            order.select_nth_unstable_by(k - 1, |&a, &b| selection[b].total_cmp(&selection[a]));
        }
        let top_k = &mut order[..k];
        top_k.sort_by(|&a, &b| selection[b].total_cmp(&selection[a]));
        let total: f32 = top_k.iter().map(|&e| scores[e]).sum();
        for (slot, &e) in dst[..k].iter_mut().zip(top_k.iter()) {
            let w = if self.norm && total > 0.0 {
                scores[e] / total
            } else if self.norm {
                1.0 / k as f32
            } else {
                scores[e]
            };
            *slot = (e, w * self.scale);
        }
    }

    /// Build both views in linear space, without a heap vector per token
    /// or per expert. Preserve the original ascending expert order in CSR.
    pub fn group(
        &self,
        logits: &[f32],
        m: usize,
        n_expert: usize,
        shared: bool,
    ) -> Option<ExpertGroups> {
        let k = self.n_used;
        if m == 0
            || k == 0
            || k > n_expert
            || logits.len() != m.checked_mul(n_expert)?
            || self.bias.is_some_and(|b| b.len() < n_expert)
        {
            return None;
        }
        let hits = k.checked_add(usize::from(shared))?;
        let n_hits = m.checked_mul(hits)?;
        u32::try_from(n_hits.max(n_expert)).ok()?;
        let total = m * k;
        let mut offsets = vec![0u32; n_expert];
        let mut out = ExpertGroups {
            table: Vec::with_capacity(n_expert.min(total)),
            tok: vec![0; total],
            tok_off: (0..=m).map(|i| (i * hits) as u32).collect(),
            hit_row: Vec::with_capacity(n_hits),
            hit_w: Vec::with_capacity(n_hits),
        };
        let mut picks = vec![(0, 0.); k];
        for (i, row) in logits.chunks_exact(n_expert).enumerate() {
            self.pick_into(row, &mut picks);
            picks.sort_unstable_by_key(|&(e, _)| e);
            for &(e, weight) in &picks {
                offsets[e] += 1;
                out.hit_row.push(e as u32);
                out.hit_w.push(weight);
            }
            if shared {
                out.hit_row.push((total + i) as u32);
                out.hit_w.push(1.);
            }
        }
        let mut start = 0;
        for (expert, offset) in offsets.iter_mut().enumerate() {
            let count = *offset;
            if count != 0 {
                out.table.push([expert as u32, start, count]);
                *offset = start;
                start += count;
            }
        }
        // Replace expert IDs with their row indices after the prefix sum.
        for (token, ids) in out.hit_row.chunks_exact_mut(hits).enumerate() {
            for id in &mut ids[..k] {
                let next = &mut offsets[*id as usize];
                out.tok[*next as usize] = token as u32;
                *id = *next;
                *next += 1;
            }
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn route() -> GroupedRoute<'static> {
        GroupedRoute {
            n_used: 2,
            norm: true,
            scale: 2.5,
            bias: None,
            sigmoid: false,
        }
    }
    #[test]
    fn bias_selects_experts_but_never_contributes_to_weights() {
        // Force two low-scoring experts to win. A multiplier before softmax
        // or before normalization changes the expected contributions.
        for sigmoid in [false, true] {
            for norm in [false, true] {
                let route = GroupedRoute {
                    bias: Some(&[0., 3., 2.]),
                    sigmoid,
                    norm,
                    ..route()
                };
                let a = route.group(&[4., -2., 1.], 1, 3, false).unwrap();
                assert_eq!(a.table, [[1, 0, 1], [2, 1, 1]]);
                assert_eq!(a.hit_row, [0, 1]);
                let mut scores = [4., -2., 1.];
                if sigmoid {
                    ops::sigmoid(&mut scores);
                } else {
                    ops::softmax(&mut scores);
                }
                let divisor = if norm { scores[1] + scores[2] } else { 1. };
                assert_eq!(
                    a.hit_w,
                    [
                        scores[1] / divisor * route.scale,
                        scores[2] / divisor * route.scale
                    ]
                );
            }
        }
    }
    #[test]
    fn grouped_rows_are_expert_major_and_combine_is_token_major() {
        let route = route();
        let a = route
            .group(
                &[1., -2., 3., -7., 4., 5., 0., -1., 2., 1., 4., -2.],
                3,
                4,
                true,
            )
            .unwrap();
        assert_eq!(a.table, [[0, 0, 3], [1, 3, 1], [2, 4, 2]]);
        assert_eq!(a.tok, [0, 1, 2, 1, 0, 2]);
        assert_eq!(a.tok_off, [0, 3, 6, 9]);
        assert_eq!(a.hit_row, [0, 4, 6, 1, 3, 7, 2, 5, 8]);
        for row in a.hit_w.chunks_exact(3) {
            assert!((row[0] + row[1] - route.scale).abs() < 1e-6);
            assert_eq!(row[2], 1.);
        }
    }
    #[test]
    fn group_rejects_missing_rows_and_invalid_top_k() {
        assert!(route().group(&[1.; 7], 2, 4, false).is_none());
        assert!(route().group(&[1.; 1], 1, 1, false).is_none());
        assert!(route().group(&[], usize::MAX, 2, false).is_none());
        let short = GroupedRoute {
            bias: Some(&[0.]),
            ..route()
        };
        assert!(short.group(&[0.; 3], 1, 3, false).is_none());
        let none = GroupedRoute {
            n_used: 0,
            ..route()
        };
        assert!(none.group(&[0.; 3], 1, 3, false).is_none());
    }
}
