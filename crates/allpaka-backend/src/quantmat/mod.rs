//! A quantised weight matrix and its matmul.
//!
//! The whole reason decode is affordable is that weights stay quantised in
//! memory and are expanded row by row on the way through the dot product. A
//! reference that first dequantised the entire matrix to f32 would need more
//! RAM than the model itself and would not exercise the layout the real
//! kernels use.

mod batched;
pub(crate) mod dot_f32;
#[cfg(target_arch = "aarch64")]
pub(crate) mod dot_neon;
#[cfg(test)]
mod kernel_tests;
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_feature = "dotprod")
))]
mod projection_tiles;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod q5_batch;
pub(crate) mod q8_acts;
#[cfg(allpaka_sme2)]
mod sme2;

use crate::ops::dot;
use allpaka_dtype::dequant;
use allpaka_dtype::GgmlType;
use anyhow::{bail, Result};
use dot_f32::{
    as_f32, dot_bf16, dot_f16, dot_q2_k, dot_q3_k, dot_q4_k, dot_q5_0, dot_q5_k, dot_q6_k, dot_q8_0,
};
use q8_acts::{
    dot_q2_k_i8, dot_q3_k_i8, dot_q4_k_i8, dot_q5_0_i8, dot_q5_k_i8, dot_q6_k_i8, dot_q8_0_i8,
    Q8Acts, Q8ActsSlice,
};

// A projection can share a quantization only with other matrices that
// interpret its scales and group sums the same way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActScale {
    Block32,
    Half32,
    Super256,
}

/// A `[n_out, n_in]` weight matrix over quantised bytes, borrowed straight
/// from the GGUF mmap.
pub struct QuantMat<'a> {
    data: &'a [u8],
    ty: GgmlType,
    pub n_out: usize,
    pub n_in: usize,
    row_bytes: usize,
    scale: ActScale,
}

impl<'a> QuantMat<'a> {
    pub fn new(data: &'a [u8], ty: GgmlType, n_out: usize, n_in: usize) -> Result<Self> {
        let (be, bb) = match (ty.block_elements(), ty.block_bytes()) {
            (Some(be), Some(bb)) => (be as usize, bb as usize),
            _ => bail!("unsupported ggml type {ty:?}"),
        };
        if n_in % be != 0 {
            bail!("row length {n_in} is not a whole number of {be}-element blocks");
        }
        let row_bytes = n_in / be * bb;
        let expected = row_bytes
            .checked_mul(n_out)
            .filter(|&total| total == data.len());
        if expected.is_none() {
            bail!(
                "{n_out}x{n_in} of {ty:?} needs {} bytes, got {}",
                row_bytes * n_out,
                data.len()
            );
        }
        Ok(Self {
            data,
            ty,
            n_out,
            n_in,
            row_bytes,
            scale: ActScale::Block32,
        })
    }

    /// Select the activation format for a CPU-only GGUF model.
    /// The general matrix constructor keeps its 32-value FP32 scales.
    #[must_use]
    pub fn for_cpu_inference(mut self) -> Self {
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            self.scale = match self.ty {
                GgmlType::Q8_0 | GgmlType::Iq4Nl => ActScale::Half32,
                GgmlType::Q5_0 if self.n_in % 128 == 0 => ActScale::Half32,
                GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K if self.n_out % 8 == 0 => {
                    ActScale::Super256
                }
                _ => ActScale::Block32,
            };
        }
        self
    }

    /// One weight row dequantised to f32.
    pub fn row(&self, j: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.n_in];
        self.row_into(j, &mut out)?;
        Ok(out)
    }

    /// Dequantise weight row `j` directly into `dst` without allocating a new `Vec<f32>`.
    pub fn row_into(&self, j: usize, dst: &mut [f32]) -> Result<()> {
        if j >= self.n_out {
            bail!("row {j} out of {}", self.n_out);
        }
        if dst.len() != self.n_in {
            bail!(
                "row_into destination has {} elements, expected {}",
                dst.len(),
                self.n_in
            );
        }
        let bytes = &self.data[j * self.row_bytes..(j + 1) * self.row_bytes];
        dequant::dequant_into(self.ty, bytes, dst)?;
        Ok(())
    }

    /// A contiguous band of rows as its own matrix, borrowing the same bytes.
    ///
    /// This is how a stacked-expert tensor `[n_in, n_out, n_expert]` is
    /// addressed: expert `e` is `slice_rows(e * n_out, n_out)` of the whole
    /// stack, no copy involved.
    pub fn slice_rows(&self, start: usize, count: usize) -> Result<QuantMat<'a>> {
        if start + count > self.n_out {
            bail!("rows {start}..{} out of {}", start + count, self.n_out);
        }
        Ok(QuantMat {
            data: &self.data[start * self.row_bytes..(start + count) * self.row_bytes],
            ty: self.ty,
            n_out: count,
            n_in: self.n_in,
            row_bytes: self.row_bytes,
            scale: self.scale,
        })
    }

    /// `y = x · Wᵀ`: for `x` of shape `[m, n_in]`, produces `[m, n_out]`.
    /// Project owned activations directly from shared Metal storage when possible.
    /// CPU and unsupported-format fallbacks retain the ordinary slice contract.
    pub fn matmul_activation(
        &self,
        x: &crate::activation::Activation,
        offset: usize,
        m: usize,
    ) -> Result<Vec<f32>> {
        let end = offset
            .checked_add(
                m.checked_mul(self.n_in)
                    .ok_or_else(|| anyhow::anyhow!("activation shape overflow"))?,
            )
            .ok_or_else(|| anyhow::anyhow!("activation offset overflow"))?;
        let values = x
            .get(offset..end)
            .ok_or_else(|| anyhow::anyhow!("activation range out of bounds"))?;
        #[cfg(target_os = "macos")]
        if let crate::activation::Activation::Shared(shared) = x {
            if let Some(y) = crate::gpu::matvec_shared(
                self.ty, self.data, self.n_in, self.n_out, shared, offset, m,
            ) {
                return Ok(y);
            }
        }
        self.matmul(values, m)
    }

    /// Project a batch after attention or a dense FFN. Reuse the
    /// activation format selected for QKV and gate/up projections.
    /// The general matmul entry point keeps its FP32 batch contract.
    pub fn project_rows(&self, x: &[f32], m: usize) -> Result<Vec<f32>> {
        #[cfg(all(
            target_arch = "aarch64",
            any(target_os = "macos", target_feature = "dotprod")
        ))]
        if m > 1
            && (self.scale != ActScale::Block32 || self.ty == GgmlType::Q8_0)
            && self.n_in != 0
            && m.checked_mul(self.n_in) == Some(x.len())
        {
            return Self::matmul_many(&[(self, x)]).map(|mut rows| rows.remove(0));
        }
        self.matmul(x, m)
    }

    pub fn matmul(&self, x: &[f32], m: usize) -> Result<Vec<f32>> {
        if m.checked_mul(self.n_in) != Some(x.len()) {
            bail!("x has {} values, expected {m} x {}", x.len(), self.n_in);
        }
        if m == 0 || self.n_in == 0 || self.n_out == 0 {
            return Ok(Vec::new());
        }
        if m == 1 {
            return Ok(self.matvec(x));
        }
        // Batched: the GPU reads each weight row once for the whole batch.
        if let Some(y) = crate::gpu::matvec_batch(&[crate::gpu::MatvecReq {
            ty: self.ty,
            w: self.data,
            n_in: self.n_in,
            n_out: self.n_out,
            x,
            m,
        }]) {
            return Ok(y.into_iter().next().unwrap());
        }
        #[cfg(target_arch = "aarch64")]
        if self.ty == GgmlType::Q8_0 && m >= 4 {
            return Ok(batched::product(self, x, m));
        }
        // Vectorize across tokens, preserving the scalar order of each dot.
        // Q6_K benefits even from a single pair. The other packed
        // formats need at least half of the eight lanes occupied.
        if self.ty == GgmlType::Q6K
            || (m >= 4
                && matches!(
                    self.ty,
                    GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q4K | GgmlType::Q5K
                ))
        {
            return Ok(batched::product(self, x, m));
        }
        // CPU fallback: evaluate rows in parallel using fused f32 row_dot
        // without allocating a Vec<f32> per weight row.
        const PARALLEL_THRESHOLD_ELEMENTS: usize = 2 << 20;
        let mut y = vec![0f32; m * self.n_out];
        if m * self.n_out * self.n_in < PARALLEL_THRESHOLD_ELEMENTS {
            for i in 0..m {
                let xi = &x[i * self.n_in..(i + 1) * self.n_in];
                let y_row = &mut y[i * self.n_out..(i + 1) * self.n_out];
                for (j, out) in y_row.iter_mut().enumerate() {
                    *out = self.row_dot(j, xi);
                }
            }
            return Ok(y);
        }

        let threads = crate::thread_pool::cpu_threads();
        let n_out = self.n_out;
        let n_in = self.n_in;
        if m >= threads {
            crate::thread_pool::par_chunks_mut(&mut y, n_out, |i, _, row| {
                let xi = &x[i * n_in..(i + 1) * n_in];
                for (j, out) in row.iter_mut().enumerate() {
                    *out = self.row_dot(j, xi);
                }
            });
        } else {
            crate::thread_pool::par_tiles_mut(&mut y, 1, threads, |start, part| {
                for (offset, out) in part.iter_mut().enumerate() {
                    let flat = start + offset;
                    let i = flat / n_out;
                    let j = flat % n_out;
                    *out = self.row_dot(j, &x[i * n_in..(i + 1) * n_in]);
                }
            });
        }
        Ok(y)
    }

    /// The decode hot path: one activation row against every weight row,
    /// output rows split across all cores.
    ///
    /// For Q8_0/Q4_K/Q6_K the activations are quantised to Q8 once per call
    /// and every row dot runs on i8×i8 integer arithmetic - the same trick
    /// llama.cpp uses, worth several times over the f32-expansion path.
    /// Other formats dequantise row-by-row. Sizes were validated at
    /// construction, so per-row dequantisation cannot fail here.
    fn matvec(&self, x: &[f32]) -> Vec<f32> {
        if self.n_out == 0 || self.n_in == 0 {
            return Vec::new();
        }
        // The GPU takes any matvec whose weights live in the attached mmap
        // and whose format has a kernel; everything else falls through to
        // the CPU reference below.
        if let Some(y) = crate::gpu::matvec(self.ty, self.data, self.n_in, self.n_out, x) {
            return y;
        }
        let acts = self.quantized_acts(x);
        let acts = acts.as_ref().map(|acts| acts.row(0, self.n_in));
        // Threading pays for itself only on big matrices. A MoE decodes
        // through hundreds of small expert matvecs per token, and spawning a
        // thread team for each costs more than the arithmetic; those run
        // single-threaded here and get their parallelism one level up, across
        // experts.
        const PARALLEL_THRESHOLD_ELEMENTS: usize = 2 << 20;
        let threads = crate::thread_pool::cpu_threads();
        if self.n_out * self.n_in < PARALLEL_THRESHOLD_ELEMENTS || threads <= 1 {
            let mut y = vec![0f32; self.n_out];
            self.cpu_rows(0, x, acts.as_ref(), &mut y);
            return y;
        }

        let mut y = vec![0f32; self.n_out];
        crate::thread_pool::par_tiles_mut(&mut y, 1, threads, |start_row, y_chunk| {
            self.cpu_rows(start_row, x, acts.as_ref(), y_chunk);
        });
        y
    }

    fn cpu_rows(&self, start: usize, x: &[f32], acts: Option<&Q8ActsSlice<'_>>, out: &mut [f32]) {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let size = {
            // Four concurrent read streams help the small projections
            // and long down rows. A large Q8_0 head already saturates
            // memory bandwidth with several workers.
            let grouped = match self.ty {
                GgmlType::Iq4Nl => self.scale == ActScale::Half32,
                GgmlType::Q4K | GgmlType::Q5K => self.scale == ActScale::Super256,
                GgmlType::Q8_0 => {
                    self.scale == ActScale::Half32
                        && (self.n_in >= 8192
                            || self.data.len() <= 16 << 20
                            || (self.n_in <= 2048 && crate::thread_pool::cpu_threads() == 1))
                }
                _ => false,
            };
            if let Some(a) = acts.filter(|_| grouped) {
                let size = out.len() / 4 * 4;
                let w = &self.data[start * self.row_bytes..(start + size) * self.row_bytes];
                for (rows, y) in w
                    .chunks_exact(4 * self.row_bytes)
                    .zip(out[..size].chunks_exact_mut(4))
                {
                    // SAFETY: the constructor checks each row length.
                    // We pass exactly four full rows and four disjoint
                    // outputs. Apple Silicon provides SDOT.
                    unsafe {
                        match self.ty {
                            GgmlType::Q4K => dot_neon::gemv_k4_rows::<false>(rows, a, y),
                            GgmlType::Q5K => dot_neon::gemv_k4_rows::<true>(rows, a, y),
                            GgmlType::Q8_0 => dot_neon::gemv_q8_rows::<false>(rows, a, y),
                            GgmlType::Iq4Nl => dot_neon::gemv_q8_rows::<true>(rows, a, y),
                            _ => unreachable!(),
                        }
                    }
                }
                size
            } else {
                0
            }
        };
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let size = 0;
        for (i, v) in out[size..].iter_mut().enumerate() {
            *v = self.row_dot_dispatch(start + size + i, x, acts);
        }
    }

    /// Floating-point projections must bypass the activation cache even
    /// when they share their input with a quantized projection.
    fn supports_q8_acts(&self) -> bool {
        // Only the CPU model opts into IQ4_NL × Q8_0. Keep ordinary
        // QuantMat::new projections on their floating-point reference.
        if self.ty == GgmlType::Iq4Nl {
            return self.scale == ActScale::Half32;
        }
        self.n_in % 32 == 0
            && matches!(
                self.ty,
                GgmlType::Q8_0
                    | GgmlType::Q5_0
                    | GgmlType::Q2K
                    | GgmlType::Q3K
                    | GgmlType::Q4K
                    | GgmlType::Q5K
                    | GgmlType::Q6K
            )
    }

    fn quantized_acts(&self, x: &[f32]) -> Option<Q8Acts> {
        self.supports_q8_acts().then(|| match self.scale {
            ActScale::Block32 => Q8Acts::from_f32(x),
            ActScale::Half32 => Q8Acts::for_q8_0(x),
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            ActScale::Super256 => Q8Acts::for_k(x),
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            ActScale::Super256 => unreachable!("Q8_K requires Apple Silicon"),
        })
    }

    fn row_dot_dispatch(&self, j: usize, x: &[f32], acts: Option<&Q8ActsSlice<'_>>) -> f32 {
        match acts {
            Some(a) => {
                let bytes = &self.data[j * self.row_bytes..(j + 1) * self.row_bytes];
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                if self.scale != ActScale::Block32 {
                    // SAFETY: Apple Silicon has SDOT. These formats are
                    // selected only for whole input groups, and `bytes`
                    // holds exactly one complete row of this weight type.
                    unsafe {
                        match self.ty {
                            GgmlType::Q4K => {
                                return dot_neon::dot_q4_q5_k_i8::<false, true>(bytes, a)
                            }
                            GgmlType::Q5K => {
                                return dot_neon::dot_q4_q5_k_i8::<true, true>(bytes, a)
                            }
                            GgmlType::Q6K => {
                                return dot_neon::dot_q3_q6_k_i8::<false, true>(bytes, a)
                            }
                            GgmlType::Iq4Nl => return dot_neon::dot_iq4_nl_i8(bytes, a),
                            GgmlType::Q5_0 => {
                                return dot_neon::dot_q5_q8_quads::<true, true>(bytes, a)
                            }
                            _ => {}
                        }
                    }
                }
                match self.ty {
                    GgmlType::Q8_0 => dot_q8_0_i8(bytes, a),
                    GgmlType::Q5_0 => dot_q5_0_i8(bytes, a),
                    GgmlType::Q2K => dot_q2_k_i8(bytes, a),
                    GgmlType::Q3K => dot_q3_k_i8(bytes, a),
                    GgmlType::Q4K => dot_q4_k_i8(bytes, a),
                    GgmlType::Q5K => dot_q5_k_i8(bytes, a),
                    GgmlType::Q6K => dot_q6_k_i8(bytes, a),
                    _ => unreachable!("acts only exist for integer-kernel types"),
                }
            }
            None => self.row_dot(j, x),
        }
    }

    /// Run several independent matmuls at once. Each item's batch size is
    /// implied by its activation length: `m = x.len() / n_in`.
    ///
    /// On the GPU this is one command buffer and one wait for the whole set -
    /// the difference between the accelerator helping and the accelerator
    /// drowning in dispatch latency. Without a GPU the items run on parallel
    /// CPU threads instead.
    pub fn matmul_many(items: &[(&QuantMat<'_>, &[f32])]) -> Result<Vec<Vec<f32>>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        for (m, x) in items {
            if x.is_empty() || m.n_in == 0 || x.len() % m.n_in != 0 {
                bail!(
                    "x has {} values, expected a multiple of {}",
                    x.len(),
                    m.n_in
                );
            }
        }
        if crate::gpu::is_attached() {
            if items.len() <= 4 {
                // SAFETY: an array of `MaybeUninit` needs no initialisation.
                let mut stack_reqs: [std::mem::MaybeUninit<crate::gpu::MatvecReq>; 4] =
                    unsafe { std::mem::MaybeUninit::uninit().assume_init() };
                for (i, (m, x)) in items.iter().enumerate() {
                    stack_reqs[i].write(crate::gpu::MatvecReq {
                        ty: m.ty,
                        w: m.data,
                        n_in: m.n_in,
                        n_out: m.n_out,
                        x,
                        m: x.len() / m.n_in,
                    });
                }
                // SAFETY: `items.len() <= 4` and the loop above wrote `stack_reqs[i]` for every
                // `i < items.len()`, so the first `items.len()` elements are initialised;
                // `MaybeUninit<T>` has the layout of `T`, and the array outlives `reqs`.
                let reqs = unsafe {
                    std::slice::from_raw_parts(
                        stack_reqs.as_ptr() as *const crate::gpu::MatvecReq,
                        items.len(),
                    )
                };
                if let Some(out) = crate::gpu::matvec_batch(reqs) {
                    return Ok(out);
                }
            } else {
                let reqs: Vec<crate::gpu::MatvecReq> = items
                    .iter()
                    .map(|(m, x)| crate::gpu::MatvecReq {
                        ty: m.ty,
                        w: m.data,
                        n_in: m.n_in,
                        n_out: m.n_out,
                        x,
                        m: x.len() / m.n_in,
                    })
                    .collect();
                if let Some(out) = crate::gpu::matvec_batch(&reqs) {
                    return Ok(out);
                }
            }
        }
        Self::matmul_many_cpu(items)
    }

    fn matmul_many_cpu(items: &[(&QuantMat<'_>, &[f32])]) -> Result<Vec<Vec<f32>>> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            // For long Q5_0 prompts, unpack once per strip and multiply
            // the original FP32 input. Other projections keep sharing
            // cached inputs even in a mixed Q5_0 / Q8_0 layer.
            let wide = |(w, x): &(&QuantMat<'_>, &[f32])| {
                w.scale == ActScale::Half32
                    && w.ty == GgmlType::Q5_0
                    && x.len() / w.n_in >= 32
                    && w.n_out >= 32
            };
            if items.iter().any(wide) {
                let mut output = Vec::with_capacity(items.len());
                for part in items.chunk_by(|l, r| wide(l) == wide(r)) {
                    if wide(&part[0]) {
                        for &(w, x) in part {
                            let size = (x.len() / w.n_in)
                                .checked_mul(w.n_out)
                                .ok_or_else(|| anyhow::anyhow!("matrix output length overflow"))?;
                            let mut y = vec![0.; size];
                            q5_batch::product(w, x, &mut y);
                            output.push(y);
                        }
                    } else {
                        output.extend(Self::matmul_many_cpu(part)?);
                    }
                }
                return Ok(output);
            }
        }
        // FFN gate/up projections commonly share the same activation slice,
        // so retain one quantised copy for those items instead of repeating
        // the activation quantisation for every projection.
        // A mixed Q8_0/K-quant projection needs separate scales.
        let mut cached_acts: Vec<(_, Q8Acts)> = Vec::with_capacity(items.len());
        let mut act_indices: Vec<Option<usize>> = Vec::with_capacity(items.len());
        for (mat, x) in items {
            if !mat.supports_q8_acts() {
                act_indices.push(None);
                continue;
            }
            let key = (x.as_ptr() as usize, x.len(), mat.n_in, mat.scale);
            if let Some(idx) = cached_acts
                .iter()
                .position(|(existing, _)| *existing == key)
            {
                act_indices.push(Some(idx));
            } else {
                let quantized = mat.quantized_acts(x).unwrap();
                let idx = cached_acts.len();
                cached_acts.push((key, quantized));
                act_indices.push(Some(idx));
            }
        }
        let mut out = Vec::with_capacity(items.len());
        let mut total = 0usize;
        let mut cost = 0usize;
        for (mat, x) in items {
            let size = (x.len() / mat.n_in)
                .checked_mul(mat.n_out)
                .ok_or_else(|| anyhow::anyhow!("matrix output length overflow"))?;
            out.push(vec![0f32; size]);
            total += size;
            cost = cost.saturating_add(size.saturating_mul(mat.n_in));
        }
        if total == 0 {
            return Ok(out);
        }
        // A gate/up pair or QKV triple can use more workers than there are
        // matrices. Small products keep one task per item. Above the matvec
        // threshold, allow one worker per 512K multiply-adds, up to the pool
        // size. Extra tiles absorb the partial last row of each projection.
        let parallelism = if cost < 2 << 20 {
            items.len()
        } else {
            items.len().max(cost.div_ceil(512 * 1024))
        };
        let threads = crate::thread_pool::cpu_threads().min(parallelism);
        // Pack a common input once for adjacent compatible projections.
        // A mixed Q8_0/K-quant QKV can still tile each scale format.
        #[cfg(all(
            target_arch = "aarch64",
            any(target_os = "macos", target_feature = "dotprod")
        ))]
        if act_indices.iter().all(Option::is_some)
            && items.iter().all(|(w, x)| {
                w.n_out > 0
                    && w.n_out % 4 == 0
                    && !(w.ty == GgmlType::Q5_0 && w.scale == ActScale::Half32)
                    && x.len() / w.n_in >= if w.scale == ActScale::Super256 { 4 } else { 6 }
            })
        {
            let mut first = 0;
            for group in act_indices.chunk_by(|a, b| a == b) {
                let index = group[0].expect("all projections accepted Q8 activations");
                let end = first + group.len();
                #[cfg(allpaka_sme2)]
                if sme2::product(
                    &items[first..end],
                    &cached_acts[index].1,
                    &mut out[first..end],
                    threads,
                ) {
                    first = end;
                    continue;
                }
                projection_tiles::product(
                    &items[first..end],
                    &cached_acts[index].1,
                    &mut out[first..end],
                    threads,
                );
                first = end;
            }
            return Ok(out);
        }
        let tile = if items.len() >= threads {
            total
        } else {
            total.div_ceil(threads * 4)
        };
        // Split before dispatch so each worker owns disjoint output slices,
        // including tiles that straddle multiple activation rows.
        let mut work = Vec::with_capacity(if tile == total {
            items.len()
        } else {
            items.len() + 4 * threads
        });
        for (idx, y) in out.iter_mut().enumerate() {
            for (block, part) in y.chunks_mut(tile).enumerate() {
                work.push((idx, block * tile, part));
            }
        }
        crate::thread_pool::par_tiles_mut(&mut work, 1, threads, |_, tasks| {
            for (idx, offset, dst) in tasks {
                let (mat, x) = items[*idx];
                let acts = act_indices[*idx].map(|i| &cached_acts[i].1);
                let mut pos = *offset;
                let mut rest = &mut dst[..];
                while !rest.is_empty() {
                    let row = pos / mat.n_out;
                    let col = pos % mat.n_out;
                    let len = (mat.n_out - col).min(rest.len());
                    let (part, tail) = rest.split_at_mut(len);
                    let xi = &x[row * mat.n_in..(row + 1) * mat.n_in];
                    let row_acts = acts.map(|a| a.row(row, mat.n_in));
                    mat.cpu_rows(col, xi, row_acts.as_ref(), part);
                    rest = tail;
                    pos += len;
                }
            }
        });
        Ok(out)
    }

    /// Run whole FFNs `swiglu(x·Gᵀ, x·Uᵀ)·Dᵀ` on the GPU as one command
    /// buffer: gate, up, the elementwise swiglu and down encode together and
    /// pay a single wait. Items are `(gate, up, down, x)` with the batch size
    /// implied by `x.len()`.
    ///
    /// A mixed batch is not all-or-nothing: if the combined GPU dispatch
    /// declines, each item is retried independently and only unsupported
    /// items use the ordinary matmul + swiglu + matmul path.
    pub fn ffn_many(
        items: &[(&QuantMat<'_>, &QuantMat<'_>, &QuantMat<'_>, &[f32])],
    ) -> Option<Vec<Vec<f32>>> {
        if !crate::gpu::is_attached() {
            return None;
        }
        let mut reqs = Vec::with_capacity(items.len());
        for (gate, up, down, x) in items {
            let hidden = gate.n_in;
            let ffn = gate.n_out;
            if up.n_in != hidden
                || up.n_out != ffn
                || down.n_in != ffn
                || down.n_out != hidden
                || x.is_empty()
                || x.len() % hidden != 0
            {
                return None;
            }
            reqs.push(crate::gpu::FfnReq {
                gate_ty: gate.ty,
                gate_w: gate.data,
                up_ty: up.ty,
                up_w: up.data,
                down_ty: down.ty,
                down_w: down.data,
                hidden,
                ffn,
                x,
                m: x.len() / hidden,
            });
        }
        if let Some(out) = crate::gpu::ffn_batch(&reqs) {
            return Some(out);
        }

        let mut out = Vec::with_capacity(items.len());
        for (item, req) in items.iter().zip(&reqs) {
            if let Some(mut one) = crate::gpu::ffn_batch(std::slice::from_ref(req)) {
                out.push(one.pop().expect("one FFN result per request"));
                continue;
            }

            let (gate, up, down, x) = *item;
            let m = x.len() / gate.n_in;
            let mut activated = gate.matmul(x, m).ok()?;
            let up = up.matmul(x, m).ok()?;
            crate::ops::swiglu(&mut activated, &up);
            out.push(down.matmul(&activated, m).ok()?);
        }
        Some(out)
    }

    /// Attention for one decode step followed by this matrix as the output
    /// projection, in one command buffer. `self` is `wo`.
    ///
    /// Returns None when the GPU declines (no device, a head width the kernel
    /// is not written for, foreign bytes), and the caller then runs the CPU
    /// attention and an ordinary matmul.
    pub fn attend_project(&self, req: &crate::gpu::AttnReq) -> Option<Vec<f32>> {
        crate::gpu::attend_project(req, self.ty, self.data, self.n_out)
    }

    /// The raw quantised bytes and their format - what the GPU paths address.
    #[inline]
    pub const fn raw(&self) -> (GgmlType, &'a [u8]) {
        (self.ty, self.data)
    }

    /// `(ty, data, n_out)` descriptor tuple expected by GPU request structs.
    #[inline]
    pub const fn desc(&self) -> (GgmlType, &'a [u8], usize) {
        (self.ty, self.data, self.n_out)
    }

    /// `(ty, data, n_in)` descriptor tuple expected by GPU embedding lookups.
    #[inline]
    pub const fn embd_desc(&self) -> (GgmlType, &'a [u8], usize) {
        (self.ty, self.data, self.n_in)
    }

    /// One decode layer's whole attention half in one command buffer; see
    /// `gpu::attn_block`. The four matrices are `self`-less because the call
    /// spans all of them equally.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_block(
        wq: &QuantMat,
        wk: &QuantMat,
        wv: &QuantMat,
        wo: &QuantMat,
        x: &[f32],
        q_norm: Option<&[f32]>,
        k_norm: Option<&[f32]>,
        rope: &[[f32; 2]],
        rope_norm: bool,
        eps: f32,
        cache: &crate::gpu::SharedRegion,
        offs: (usize, usize),
        dims: (usize, usize, usize, usize),
        pos: usize,
        scale: f32,
        window: Option<usize>,
    ) -> Option<Vec<f32>> {
        let (kv_dim, head_dim, n_heads, n_kv_heads) = dims;
        crate::gpu::attn_block(&crate::gpu::AttnBlockReq {
            window,
            wq: wq.desc(),
            wk: wk.desc(),
            wv: wv.desc(),
            wo: wo.desc(),
            x,
            q_norm,
            k_norm,
            rope,
            rope_norm,
            eps,
            cache,
            k_off: offs.0,
            v_off: offs.1,
            kv_dim,
            head_dim,
            n_heads,
            n_kv_heads,
            pos,
            scale,
        })
    }

    /// A prefill chunk's attention half in one command buffer; see
    /// `gpu::prefill_attn_block`.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_attn_block(
        wq: &QuantMat,
        wk: &QuantMat,
        wv: &QuantMat,
        wo: &QuantMat,
        hs: &[f32],
        m: usize,
        q_norm: Option<&[f32]>,
        k_norm: Option<&[f32]>,
        ropes: &[[f32; 2]],
        rot_dim: usize,
        rope_norm: bool,
        gate_in_q: bool,
        attn_bias: Option<(&[u8], &[u8], &[u8])>,
        eps: f32,
        cache: &crate::gpu::SharedRegion,
        offs: (usize, usize),
        dims: (usize, usize, usize, usize),
        base: usize,
        scale: f32,
        fusion: Option<crate::gpu::PrefillFusion>,
        multi: Option<&[crate::gpu::MultiRow]>,
    ) -> Option<Vec<f32>> {
        let (kv_dim, head_dim, n_heads, n_kv_heads) = dims;
        crate::gpu::prefill_attn_block(&crate::gpu::PrefillAttnReq {
            wq: wq.desc(),
            wk: wk.desc(),
            wv: wv.desc(),
            wo: wo.desc(),
            hs,
            m,
            q_norm,
            k_norm,
            ropes,
            rot_dim,
            rope_norm,
            gate_in_q,
            attn_bias,
            eps,
            cache,
            k_off: offs.0,
            v_off: offs.1,
            kv_dim,
            head_dim,
            n_heads,
            n_kv_heads,
            base,
            scale,
            fusion,
            multi,
        })
    }

    /// A prefill chunk of one gated-delta-net layer; see
    /// `gpu::prefill_gdn_block`.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_gdn_block(
        wqkv: &QuantMat,
        zgate: &QuantMat,
        alpha: &QuantMat,
        beta: &QuantMat,
        conv1d_raw: &[u8],
        a: &[f32],
        dt: &[f32],
        ssm_norm: &[f32],
        ssm_out: &QuantMat,
        dims: (usize, usize, usize, usize),
        hidden: usize,
        m: usize,
        eps: f32,
        ssm: &crate::gpu::SharedRegion,
        ssm_slots: Option<(&crate::gpu::SharedRegion, usize)>,
        offs: (usize, usize),
        fusion: Option<crate::gpu::PrefillFusion>,
    ) -> Option<Vec<f32>> {
        let (heads_k, heads_v, d, d_conv) = dims;
        crate::gpu::prefill_gdn_block(&crate::gpu::PrefillGdnReq {
            wqkv: wqkv.desc(),
            zgate: zgate.desc(),
            alpha: alpha.data,
            beta: beta.data,
            conv1d: conv1d_raw,
            a,
            dt,
            ssm_norm,
            ssm_out: ssm_out.desc(),
            heads_k,
            heads_v,
            d,
            d_conv,
            hidden,
            m,
            eps,
            ssm,
            ssm_slots,
            conv_off: offs.0,
            state_off: offs.1,
            fusion,
        })
    }

    /// A prefill chunk's whole routed FFN in one command buffer; see
    /// `gpu::ffn_batch_grouped`. The three mats are the full stacked expert
    /// tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn ffn_grouped(
        gate: &QuantMat,
        up: &QuantMat,
        down: &QuantMat,
        n_expert: usize,
        hidden: usize,
        ffn: usize,
        groups: &[[u32; 3]],
        x: &[f32],
        tok: &[u32],
        total_rows: usize,
        fused: Option<crate::gpu::GroupedCombine>,
        shared: Option<(&QuantMat, &QuantMat, &QuantMat, Option<&QuantMat>)>,
        route: Option<crate::gpu::GroupedRoute>,
    ) -> Option<Vec<f32>> {
        let shared = shared.map(|(g, u, d, go)| crate::gpu::GroupedShared {
            gate: g.raw(),
            up: u.raw(),
            down: d.raw(),
            ffn: g.n_out,
            gate_out: go.map(QuantMat::raw),
        });
        crate::gpu::ffn_batch_grouped(&crate::gpu::GroupedFfnReq {
            gate: gate.raw(),
            up: up.raw(),
            down: down.raw(),
            n_expert,
            hidden,
            ffn,
            groups,
            x,
            tok,
            total_rows,
            fused,
            shared,
            route,
            relu2: false,
        })
    }

    /// Nemotron-H's routed experts for a host-routed chunk in one command
    /// buffer: `down(relu(up x)^2)` per gathered row, without a gate. Returns
    /// the down rows in table order, `total_rows * hidden`.
    #[allow(clippy::too_many_arguments)]
    pub fn relu2_grouped(
        up: &QuantMat,
        down: &QuantMat,
        n_expert: usize,
        hidden: usize,
        ffn: usize,
        groups: &[[u32; 3]],
        x: &[f32],
        tok: &[u32],
    ) -> Option<Vec<f32>> {
        crate::gpu::ffn_batch_grouped(&crate::gpu::GroupedFfnReq {
            gate: up.raw(),
            up: up.raw(),
            down: down.raw(),
            n_expert,
            hidden,
            ffn,
            groups,
            x,
            tok,
            total_rows: tok.len(),
            fused: None,
            shared: None,
            route: None,
            relu2: true,
        })
    }

    /// One output element: weight row `j` dotted with `x`, via the fused
    /// kernel for the format when one exists.
    fn row_dot(&self, j: usize, x: &[f32]) -> f32 {
        let bytes = &self.data[j * self.row_bytes..(j + 1) * self.row_bytes];
        match self.ty {
            GgmlType::Q8_0 => dot_q8_0(bytes, x),
            GgmlType::Iq4Nl => dot_f32::dot_iq4_nl(bytes, x),
            GgmlType::Q5_0 => dot_q5_0(bytes, x),
            GgmlType::Q2K => dot_q2_k(bytes, x),
            GgmlType::Q3K => dot_q3_k(bytes, x),
            GgmlType::Q4K => dot_q4_k(bytes, x),
            GgmlType::Q5K => dot_q5_k(bytes, x),
            GgmlType::Q6K => dot_q6_k(bytes, x),
            GgmlType::F16 => dot_f16(bytes, x),
            GgmlType::BF16 => dot_bf16(bytes, x),
            // The router of every MoE layer is F32, and it is on the decode
            // hot path: unpacking it a byte quadruple at a time cost more
            // than the whole routed FFN's CPU share.
            GgmlType::F32 => match as_f32(bytes) {
                Some(row) => dot(row, x),
                None => bytes
                    .chunks_exact(4)
                    .zip(x)
                    .map(|(c, xv)| f32::from_le_bytes(c.try_into().unwrap()) * xv)
                    .sum(),
            },
            _ => {
                let row = dequant::dequant(self.ty, bytes, self.n_in)
                    .expect("row geometry was validated at construction");
                dot(&row, x)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Quantise values to q8_0 in the test itself, so the matmul is checked
    /// against independently computed numbers rather than against the
    /// dequantiser.
    fn q8_0_block(values: &[f32; 32]) -> ([u8; 34], [f32; 32]) {
        let amax = values.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mut out = [0u8; 34];
        // f32 -> f16 for the scale, via the crate under test's inverse.
        let bits = half_bits(d);
        out[0..2].copy_from_slice(&bits.to_le_bytes());
        let mut exact = [0f32; 32];
        let d_back = allpaka_dtype::dequant::f16_to_f32(bits);
        for (i, v) in values.iter().enumerate() {
            let q = (v * id).round().clamp(-127.0, 127.0) as i8;
            out[2 + i] = q as u8;
            exact[i] = d_back * q as f32;
        }
        (out, exact)
    }

    /// Minimal f32 -> f16 for test scales (normal values only).
    fn half_bits(x: f32) -> u16 {
        if x == 0.0 {
            return 0;
        }
        let b = x.to_bits();
        let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
        assert!((1..31).contains(&e));
        (((b >> 31) as u16) << 15) | ((e as u16) << 10) | ((b >> 13) & 0x3ff) as u16
    }

    #[test]
    fn a_quantised_matmul_matches_the_hand_computed_product() {
        // Two weight rows of 32, times two activation rows.
        let mut w0 = [0f32; 32];
        let mut w1 = [0f32; 32];
        for i in 0..32 {
            w0[i] = (i as f32) - 16.0;
            w1[i] = 1.0;
        }
        let (b0, e0) = q8_0_block(&w0);
        let (b1, e1) = q8_0_block(&w1);
        let data: Vec<u8> = b0.iter().chain(b1.iter()).copied().collect();

        let mat = QuantMat::new(&data, GgmlType::Q8_0, 2, 32).unwrap();
        let x: Vec<f32> = (0..64).map(|i| (i % 7) as f32 * 0.25).collect();
        let y = mat.matmul(&x, 2).unwrap();

        for i in 0..2 {
            let xi = &x[i * 32..(i + 1) * 32];
            let want0: f32 = e0.iter().zip(xi).map(|(a, b)| a * b).sum();
            let want1: f32 = e1.iter().zip(xi).map(|(a, b)| a * b).sum();
            assert!((y[i * 2] - want0).abs() < 1e-4, "{} vs {want0}", y[i * 2]);
            assert!((y[i * 2 + 1] - want1).abs() < 1e-4);
        }
    }

    #[test]
    fn f32_weights_make_the_matmul_exact() {
        // 3x2 weight in "f32 quantisation": y = x . Wt.
        let w = [1f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mat = QuantMat::new(&bytes, GgmlType::F32, 3, 2).unwrap();
        let y = mat.matmul(&[1.0, 1.0], 1).unwrap();
        assert_eq!(y, vec![3.0, 7.0, 11.0]);
    }

    /// The fused Q4_K kernel must agree with dequantise-then-dot to float
    /// precision, on blocks with nontrivial scales, mins and both nibbles.
    #[test]
    fn fused_q4_k_dot_matches_dequant_then_dot() {
        // Build one 144-byte block with varied contents.
        let mut block = vec![0u8; 144];
        block[0..2].copy_from_slice(&half_bits(0.25).to_le_bytes()); // d
        block[2..4].copy_from_slice(&half_bits(0.5).to_le_bytes()); // dmin
        for j in 0..12 {
            block[4 + j] = (7 + j as u8 * 13) & 0x3f; // packed scales/mins
        }
        for (i, b) in block[16..144].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }

        let mat = QuantMat::new(&block, GgmlType::Q4K, 1, 256).unwrap();
        let x: Vec<f32> = (0..256).map(|i| ((i % 13) as f32 - 6.0) * 0.3).collect();

        let fused = mat.matmul(&x, 1).unwrap()[0];
        let row = mat.row(0).unwrap();
        let reference: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
        // The matvec path quantises activations to Q8, so the comparison
        // against the f32 reference carries that quantisation error too.
        assert!(
            (fused - reference).abs()
                < q8_act_error_bound(&row, &x) + 1e-3 * (1.0 + reference.abs()),
            "{fused} vs {reference}"
        );
    }

    #[test]
    fn fused_q2_k_dot_matches_dequant_then_dot() {
        let mut block = vec![0u8; 84];
        block[80..82].copy_from_slice(&half_bits(0.5).to_le_bytes()); // d
        block[82..84].copy_from_slice(&half_bits(0.25).to_le_bytes()); // dmin
        for (i, b) in block[0..80].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(41).wrapping_add(3);
        }

        let mat = QuantMat::new(&block, GgmlType::Q2K, 1, 256).unwrap();
        let x: Vec<f32> = (0..256).map(|i| ((i % 9) as f32 - 4.0) * 0.4).collect();

        let fused = mat.matmul(&x, 1).unwrap()[0];
        let row = mat.row(0).unwrap();
        let reference: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!(
            (fused - reference).abs()
                < q8_act_error_bound(&row, &x) + 1e-3 * (1.0 + reference.abs()),
            "{fused} vs {reference}"
        );
    }

    /// Worst-case error from rounding `x` to Q8 blocks of 32: half a
    /// quantisation step per element, weighted by |w|.
    fn q8_act_error_bound(w: &[f32], x: &[f32]) -> f32 {
        let mut bound = 0f32;
        for (wb, xb) in w.chunks(32).zip(x.chunks(32)) {
            let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
            let half_step = amax / 127.0 / 2.0;
            bound += half_step * wb.iter().map(|v| v.abs()).sum::<f32>();
        }
        bound
    }

    #[test]
    fn fused_q6_k_dot_matches_dequant_then_dot() {
        let mut block = vec![0u8; 210];
        block[208..210].copy_from_slice(&half_bits(0.125).to_le_bytes());
        for (i, b) in block[0..192].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(53).wrapping_add(7);
        }
        for (i, s) in block[192..208].iter_mut().enumerate() {
            *s = ((i as i32 * 17 % 97) - 48) as i8 as u8; // signed scales
        }

        let mat = QuantMat::new(&block, GgmlType::Q6K, 1, 256).unwrap();
        let x: Vec<f32> = (0..256).map(|i| ((i % 11) as f32 - 5.0) * 0.2).collect();

        let fused = mat.matmul(&x, 1).unwrap()[0];
        let row = mat.row(0).unwrap();
        let reference: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!(
            (fused - reference).abs()
                < q8_act_error_bound(&row, &x) + 1e-3 * (1.0 + reference.abs()),
            "{fused} vs {reference}"
        );
    }

    /// The integer Q8_0 matvec must stay within the activation-quantisation
    /// error bound of the exact dequantised product.
    #[test]
    fn integer_q8_0_matvec_matches_reference_within_bound() {
        let mut w0 = [0f32; 32];
        let mut w1 = [0f32; 32];
        for i in 0..32 {
            w0[i] = ((i as f32) - 16.0) * 0.11;
            w1[i] = ((i * 7 % 13) as f32 - 6.0) * 0.3;
        }
        let (b0, e0) = q8_0_block(&w0);
        let (b1, e1) = q8_0_block(&w1);
        let data: Vec<u8> = b0.iter().chain(b1.iter()).copied().collect();
        let mat = QuantMat::new(&data, GgmlType::Q8_0, 2, 32).unwrap();

        let x: Vec<f32> = (0..32).map(|i| ((i % 9) as f32 - 4.0) * 0.17).collect();
        let y = mat.matmul(&x, 1).unwrap();

        for (yi, exact) in y.iter().zip([&e0, &e1]) {
            let want: f32 = exact.iter().zip(&x).map(|(a, b)| a * b).sum();
            let bound = q8_act_error_bound(&exact[..], &x) + 1e-4;
            assert!((yi - want).abs() < bound, "{yi} vs {want} (bound {bound})");
        }
    }

    #[test]
    fn size_mismatches_are_errors_not_silent_wrap() {
        let bytes = vec![0u8; 34];
        assert!(
            QuantMat::new(&bytes, GgmlType::Q8_0, 2, 32).is_err(),
            "too few bytes"
        );
        assert!(
            QuantMat::new(&bytes, GgmlType::Q8_0, 1, 33).is_err(),
            "ragged row"
        );
        let mat = QuantMat::new(&bytes, GgmlType::Q8_0, 1, 32).unwrap();
        assert!(mat.matmul(&[0.0; 16], 1).is_err(), "x shorter than a row");
        assert!(mat.row(1).is_err());
    }
}
