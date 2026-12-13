//! FP32 CPU prefill against the session's binary16 KV store.
//! One worker owns a KV head and all output slices for its query heads.
//! Pack at most 64 K/V rows at once, irrespective of context length.

use super::{ops, par_chunks_mut, Config, KvCache};
use std::arch::aarch64::*;

const KEYS: usize = 64;
const ROWS: usize = 4;

/// C += A B. The contiguous columns are keys in the score pass and
/// head channels in the value pass. Each output dot follows K order.
#[inline]
fn accumulate<const R: usize>(
    x: [&[f32]; R],
    mut y: [&mut [f32]; R],
    weights: &[f32],
    cols: usize,
) {
    let k = x[0].len();
    assert!(cols > 0 && cols % 16 == 0 && weights.len() / cols >= k);
    assert!(x.iter().all(|row| row.len() == k) && y.iter().all(|row| row.len() >= cols));
    // SAFETY: the dimensions above cover every contiguous 16-float
    // block. The result rows are independent exclusive borrows.
    unsafe {
        for j in (0..cols).step_by(16) {
            let mut acc = [[vdupq_n_f32(0.); 4]; R];
            for (row, dst) in acc.iter_mut().zip(&y) {
                for (v, a) in row.iter_mut().enumerate() {
                    *a = vld1q_f32(dst.as_ptr().add(j + 4 * v));
                }
            }
            for t in 0..k {
                let w: [_; 4] =
                    std::array::from_fn(|v| vld1q_f32(weights.as_ptr().add(t * cols + j + 4 * v)));
                for (row, src) in acc.iter_mut().zip(x) {
                    let a = *src.get_unchecked(t);
                    for (sum, b) in row.iter_mut().zip(w) {
                        *sum = vfmaq_n_f32(*sum, b, a);
                    }
                }
            }
            for (row, dst) in acc.iter().zip(&mut y) {
                for (v, &a) in row.iter().enumerate() {
                    vst1q_f32(dst.as_mut_ptr().add(j + 4 * v), a);
                }
            }
        }
    }
}

struct Head<'a> {
    kv: &'a KvCache,
    layer: usize,
    index: usize,
    width: usize,
}

impl Head<'_> {
    fn pack(&self, start: usize, count: usize, k: &mut [f32], v: &mut [f32]) {
        let d = self.width;
        assert!(d % 16 == 0 && count <= KEYS && k.len() == d * KEYS && v.len() == d * KEYS);
        for l in (0..count).step_by(4) {
            let keys: [_; 4] = std::array::from_fn(|r| {
                self.kv
                    .k_at(self.layer, start + (l + r).min(count - 1), self.index, d)
            });
            // SAFETY: k_at returns d values. Transpose one 4x4 tile
            // at a time, padding the final group with the last key.
            unsafe {
                for col in (0..d).step_by(4) {
                    let [a, b, c, e] = keys.map(|row| vld1_u16(row.as_ptr().add(col)));
                    let ab = vzip_u16(a, b);
                    let cd = vzip_u16(c, e);
                    let low = vzip_u32(vreinterpret_u32_u16(ab.0), vreinterpret_u32_u16(cd.0));
                    let high = vzip_u32(vreinterpret_u32_u16(ab.1), vreinterpret_u32_u16(cd.1));
                    for (j, t) in [low.0, low.1, high.0, high.1].into_iter().enumerate() {
                        let floats = ops::f16::widen4(vreinterpret_u16_u32(t));
                        vst1q_f32(k.as_mut_ptr().add((col + j) * KEYS + l), floats);
                    }
                }
            }
        }
        for (l, row) in v.chunks_exact_mut(d).take(count).enumerate() {
            let values = self.kv.v_at(self.layer, start + l, self.index, d);
            // SAFETY: the source and destination both span d values,
            // a multiple of four. Values retain their original layout.
            unsafe {
                for col in (0..d).step_by(4) {
                    let t = vld1_u16(values.as_ptr().add(col));
                    vst1q_f32(row.as_mut_ptr().add(col), ops::f16::widen4(t));
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Normalizer {
    peak: f32,
    mass: f32,
}
impl Normalizer {
    fn update(&mut self, scores: &mut [f32], out: &mut [f32], scale: f32) {
        let mut peak = self.peak;
        for s in scores.iter_mut() {
            *s *= scale;
            peak = peak.max(*s);
        }
        if peak > self.peak {
            let factor = (self.peak - peak).exp();
            for v in out {
                *v *= factor;
            }
            self.mass *= factor;
            self.peak = peak;
        }
        self.mass = (self.mass as f64 + ops::exp_shifted_sum(scores, peak)) as f32;
    }
}

struct Tile<'a> {
    q: &'a [f32],
    stride: usize,
    offset: usize,
    visible: usize,
    window: usize,
    count: usize,
    scale: f32,
    keys: &'a [f32],
    values: &'a [f32],
}

impl Tile<'_> {
    fn apply<const R: usize>(&self, states: &mut [Normalizer], out: &mut [&mut [f32]]) {
        let dim = self.keys.len() / KEYS;
        let mut scores = [[0.; KEYS]; R];
        let input = std::array::from_fn(|t| {
            let i = t * self.stride;
            &self.q[i..i + dim]
        });
        accumulate::<R>(
            input,
            scores.each_mut().map(|row| row.as_mut_slice()),
            self.keys,
            KEYS,
        );
        let mut rows = out.iter_mut();
        let mut dest: [&mut [f32]; R] =
            std::array::from_fn(|_| &mut rows.next().unwrap()[self.offset..self.offset + dim]);
        for (t, (score, dst)) in scores.iter_mut().zip(dest.iter_mut()).enumerate() {
            let span = (self.visible + t).min(self.count);
            // Keep the mask aligned to absolute key columns so that
            // four-lane exponential sums use the same panel boundaries.
            let skip = (self.visible + t).saturating_sub(self.window);
            debug_assert!(skip < span);
            score[..skip].fill(f32::NEG_INFINITY);
            states[t].update(&mut score[..span], dst, self.scale);
            score[span..].fill(0.);
        }
        accumulate::<R>(
            scores.each_ref().map(|row| &row[..self.count]),
            dest,
            self.values,
            dim,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prefill(
    c: &Config,
    kv: &KvCache,
    layer: usize,
    base: usize,
    window: Option<usize>,
    q: &[f32],
    attn: &mut [f32],
    scale: f32,
) {
    let d = c.head_dim as usize;
    let qdim = d * c.n_heads as usize;
    let window = window.unwrap_or(usize::MAX);
    // A single KV head can serve many queries. Give idle workers a
    // disjoint subset of those heads when KV parallelism is limited.
    let wanted = allpaka_backend::thread_pool::cpu_threads().div_ceil(c.n_kv_heads as usize);
    let splits = (1..=c.group_size())
        .find(|&n| n >= wanted && c.group_size() % n == 0)
        .unwrap_or(c.group_size());
    let group = c.group_size() / splits;
    let gh = d * group;
    let m = q.len() / qdim;
    let mut grouped: Vec<_> = (0..qdim / gh).map(|_| Vec::with_capacity(m)).collect();
    for row in attn.chunks_exact_mut(qdim) {
        for (head, dst) in grouped.iter_mut().zip(row.chunks_exact_mut(gh)) {
            head.push(dst);
        }
    }
    par_chunks_mut(&mut grouped, 1, |h, _, stripe| {
        let head = Head {
            kv,
            layer,
            index: h / splits,
            width: d,
        };
        let mut k = vec![0.; d * KEYS];
        let mut v = vec![0.; d * KEYS];
        let mut states = vec![
            Normalizer {
                peak: f32::NEG_INFINITY,
                mass: 0.
            };
            m * group
        ];
        let dst = &mut stripe[0];
        let first = (base + 1).saturating_sub(window) / KEYS * KEYS;
        for start in (first..base + m).step_by(KEYS) {
            let count = KEYS.min(base + m - start);
            head.pack(start, count, &mut k, &mut v);
            // This panel can contribute only to rows in [begin,end).
            let begin = start.saturating_sub(base);
            let end = (start + count)
                .saturating_add(window - 1)
                .saturating_sub(base)
                .min(m);
            for g in 0..group {
                for row in (begin..end).step_by(ROWS) {
                    let x = row * qdim + h * gh + g * d;
                    let tile = Tile {
                        q: &q[x..],
                        stride: qdim,
                        offset: g * d,
                        visible: base + row + 1 - start,
                        window,
                        count,
                        scale,
                        keys: &k,
                        values: &v,
                    };
                    let norm = &mut states[g * m + row..];
                    let out = &mut dst[row..end];
                    match out.len() {
                        1 => tile.apply::<1>(norm, out),
                        2 => tile.apply::<2>(norm, out),
                        3 => tile.apply::<3>(norm, out),
                        _ => tile.apply::<4>(norm, out),
                    }
                }
            }
        }
        for (r, output) in dst.iter_mut().enumerate() {
            for (g, part) in output.chunks_exact_mut(d).enumerate() {
                let inv = 1. / states[g * m + r].mass;
                for v in part {
                    *v *= inv;
                }
            }
        }
    });
}
