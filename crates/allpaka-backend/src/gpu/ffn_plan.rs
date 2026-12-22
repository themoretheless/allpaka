//! Checked f32 offsets for the CUDA feed-forward passes. Host-only so the
//! routing, aliasing and overflow invariants can be tested without a GPU.

use super::types::GroupedCombine;

#[cfg(test)]
use super::types::{dense_identity, GroupedFfnReq};

/// The down projection replaces the input of the same expert. Only one
/// pair of intermediate projections is live, even with hundreds of experts.
#[derive(Clone, Copy, Debug)]
pub(super) struct FfnLayout {
    pub gate: usize,
    pub up: usize,
    pub logits: usize,
    pub len: usize,
}

impl FfnLayout {
    pub fn new(inputs: usize, intermediate: usize, gates: usize) -> Option<Self> {
        if inputs == 0 || intermediate == 0 {
            return None;
        }
        u32::try_from(inputs.max(intermediate)).ok()?;
        let align = |n: usize| n.checked_add(3).map(|v| v & !3);
        let gate = align(inputs)?;
        let stride = align(intermediate)?;
        let up = gate.checked_add(stride)?;
        let logits = up.checked_add(stride)?;
        let len = logits.checked_add(gates)?;
        len.checked_mul(4)?;
        Some(Self {
            gate,
            up,
            logits,
            len,
        })
    }
}

/// A single upload into x_arena stores the gather IDs followed by the
/// optional CSR. Integer entries retain their u32 representation.
pub(super) struct ExpertPlan {
    pub layout: FfnLayout,
    pub rows: usize,
    pub words: Vec<f32>,
    pub hit_row: usize,
    pub hit_w: usize,
}

impl ExpertPlan {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hidden: usize,
        ffn: usize,
        n_expert: usize,
        m: usize,
        groups: &[[u32; 3]],
        tok: &[u32],
        shared: Option<usize>,
        combine: Option<&GroupedCombine<'_>>,
    ) -> Option<Self> {
        if groups.is_empty()
            || tok.is_empty()
            || m == 0
            || hidden == 0
            || ffn == 0
            || shared == Some(0)
            || (shared.is_some() && combine.is_none())
            || tok.iter().any(|&t| t as usize >= m)
        {
            return None;
        }
        let shared_rows = if shared.is_some() { m } else { 0 };
        let rows = tok.len().checked_add(shared_rows)?;
        u32::try_from(rows.max(m)).ok()?;
        let mut peak = shared.unwrap_or_default().checked_mul(m)?;
        // A later group must never gather an earlier group's down output.
        // The table may be permuted, but its row ranges partition tok.
        let mut covered = vec![false; tok.len()];
        for &[expert, start, count] in groups {
            let start = start as usize;
            let count = count as usize;
            let range = covered.get_mut(start..start.checked_add(count)?)?;
            if expert as usize >= n_expert || count == 0 || range.contains(&true) {
                return None;
            }
            range.fill(true);
            peak = peak.max(count.checked_mul(ffn)?);
        }
        if covered.contains(&false) {
            return None;
        }
        let layout = FfnLayout::new(rows.checked_mul(hidden)?, peak, shared_rows)?;
        let csr = if let Some(c) = combine {
            c.tok_off
                .len()
                .checked_add(c.hit_row.len().checked_mul(2)?)?
        } else {
            0
        };
        let mut words = Vec::with_capacity(rows.checked_add(csr)?);
        words.extend(tok.iter().copied().map(f32::from_bits));
        words.extend((0..shared_rows as u32).map(f32::from_bits));
        let mut hit_row = 0;
        let mut hit_w = 0;
        if let Some(c) = combine {
            if c.m != m
                || c.tok_off.len() != m.checked_add(1)?
                || c.tok_off.first() != Some(&0)
                || c.tok_off.windows(2).any(|w| w[0] > w[1])
                || *c.tok_off.last()? as usize != c.hit_row.len()
                || c.hit_row.len() != c.hit_w.len()
                || c.hit_row.iter().any(|&r| r as usize >= rows)
            {
                return None;
            }
            words.extend(c.tok_off.iter().copied().map(f32::from_bits));
            hit_row = words.len();
            words.extend(c.hit_row.iter().copied().map(f32::from_bits));
            hit_w = words.len();
            words.extend_from_slice(c.hit_w);
        }
        Some(Self {
            layout,
            rows,
            words,
            hit_row,
            hit_w,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn direct_add_requires_identity_gather_and_unit_weight_combine() {
        let mat = (allpaka_dtype::GgmlType::F32, &[][..]);
        let mut req = GroupedFfnReq {
            gate: mat,
            up: mat,
            down: mat,
            hidden: 1,
            ffn: 1,
            n_expert: 1,
            groups: &[[0, 0, 2]],
            total_rows: 2,
            x: &[],
            tok: &[0, 1],
            shared: None,
            route: None,
            relu2: false,
            fused: Some(GroupedCombine {
                m: 2,
                tok_off: &[0, 1, 2],
                hit_row: &[0, 1],
                hit_w: &[1., 1.],
                next_norm: None,
                post_norm: None,
                gelu: false,
            }),
        };
        assert!(dense_identity(&req));
        req.x = &[1., 2.];
        assert!(!dense_identity(&req));
        req.x = &[];
        req.tok = &[1, 0];
        assert!(!dense_identity(&req));
        req.tok = &[0, 1];
        req.fused.as_mut().unwrap().hit_row = &[1, 0];
        assert!(!dense_identity(&req));
        req.fused.as_mut().unwrap().hit_row = &[0, 1];
        req.fused.as_mut().unwrap().hit_w = &[1., 0.9];
        assert!(!dense_identity(&req));
    }
    #[test]
    fn scratch_uses_the_largest_group_and_preserves_permutations() {
        let c = GroupedCombine {
            m: 2,
            tok_off: &[0, 3, 6],
            hit_row: &[0, 3, 4, 1, 2, 5],
            hit_w: &[0.125, 0.875, 1., 0.75, 0.25, 1.],
            next_norm: None,
            post_norm: None,
            gelu: false,
        };
        let plan = ExpertPlan::new(
            17,
            15,
            3,
            2,
            &[[2, 2, 2], [0, 0, 2]],
            &[0, 1, 1, 0],
            Some(40),
            Some(&c),
        )
        .unwrap();
        let a = plan.layout;
        assert_eq!((a.gate, a.up, a.logits, a.len), (104, 184, 264, 266));
        assert_eq!((plan.rows, plan.hit_row, plan.hit_w), (6, 9, 15));
        let ids: Vec<_> = plan.words[..plan.hit_w]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(ids, [0, 1, 1, 0, 0, 1, 0, 3, 6, 0, 3, 4, 1, 2, 5]);
        assert_eq!(&plan.words[plan.hit_w..], c.hit_w);
    }
    #[test]
    fn reject_aliases_overflow_and_invalid_gather_or_combine() {
        let plan = |table: &[[u32; 3]], ids: &[u32], c: Option<&GroupedCombine<'_>>| {
            ExpertPlan::new(8, 5, 2, 2, table, ids, None, c)
        };
        let ids = [1, 0, 0];
        for bad in [
            [[0, 0, 2], [1, 1, 1]],
            [[0, 0, 1], [1, 2, 1]],
            [[2, 0, 2], [0, 2, 1]],
            [[0, 0, 3], [0, 2, 2]],
        ] {
            assert!(plan(&bad, &ids, None).is_none());
        }
        let groups = [[1, 0, 3]];
        assert!(plan(&groups, &[1, 2, 0], None).is_none());
        let mut c = GroupedCombine {
            m: 2,
            tok_off: &[0, 1, 2],
            hit_row: &[0, 3],
            hit_w: &[1., 1.],
            next_norm: None,
            post_norm: None,
            gelu: false,
        };
        assert!(plan(&groups, &ids, Some(&c)).is_none());
        c.hit_row = &[0, 2];
        assert!(plan(&groups, &ids, Some(&c)).is_some());
        c.tok_off = &[0, 3, 2];
        assert!(plan(&groups, &ids, Some(&c)).is_none());
        assert!(FfnLayout::new(usize::MAX, 1, 0).is_none());
        assert!(FfnLayout::new(3, 2, usize::MAX).is_none());
    }
    #[test]
    fn routed_2048_uses_one_small_table_and_reuses_scratch() {
        let groups: Vec<_> = (0..128u32).map(|e| [e, e * 128, 128]).collect();
        let tok: Vec<_> = (0..16384u32).map(|r| r % 2048).collect();
        let plan = ExpertPlan::new(2048, 768, 128, 2048, &groups, &tok, None, None).unwrap();
        assert_eq!(plan.layout.gate, 16384 * 2048);
        assert_eq!(plan.layout.len, 16384 * 2048 + 2 * 128 * 768);
        assert_eq!((plan.words.len(), plan.rows), (16384, 16384));
        assert_eq!(plan.layout.up - plan.layout.gate, 128 * 768);
    }
}
