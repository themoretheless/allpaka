//! Dispatches shared by the single-token pass and the multi-row pass.
//!
//! Both passes keep activations in one f32 arena and address it by element
//! offset. Row counts, scratch layouts and matrix kernels differ between
//! them, so only bindings and dispatches with one meaning live here.

use super::*;

/// Byte offset of an arena element.
pub(super) fn byte_off(element: usize) -> u64 {
    (element * 4) as u64
}

impl GpuIdxArgs {
    /// One token selects `slots` experts. Every expert reads the same input
    /// when `x_stride` is zero, otherwise its own block of that width.
    pub(super) fn one_row(stride: u64, slots: usize, x_stride: usize) -> Self {
        Self {
            stride,
            slots: slots as u32,
            x_stride: x_stride as u32,
            ids_stride: 0,
            x_row_stride: 0,
            y_row_stride: 0,
            n_rows: 0,
        }
    }
}

impl Gpu {
    /// Bind one matrix-vector product. The caller picks the dispatch grid.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind_matvec(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        state: &ComputePipelineState,
        mat: &MatRef,
        n_in: usize,
        n_out: usize,
        x: usize,
        y: usize,
    ) {
        enc.set_compute_pipeline_state(state);
        enc.set_buffer(0, Some(&self.chunks[mat.chunk].buf), 0);
        enc.set_buffer(1, Some(&self.y_arena), byte_off(x));
        enc.set_buffer(2, Some(&self.y_arena), byte_off(y));
        for (index, n) in [(3u64, n_in as u32), (4, n_out as u32)] {
            enc.set_bytes(index, 4, &n as *const u32 as *const _);
        }
        enc.set_bytes(5, 8, &mat.w_off as *const u64 as *const _);
    }

    /// The indexed form: `n_out` is per expert and `ids` holds the experts
    /// that the router selected.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind_experts(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        state: &ComputePipelineState,
        mat: &MatRef,
        n_in: usize,
        n_out: usize,
        x: usize,
        y: usize,
        ids: usize,
        idx: GpuIdxArgs,
    ) {
        self.bind_matvec(enc, state, mat, n_in, n_out, x, y);
        enc.set_buffer(6, Some(&self.y_arena), byte_off(ids));
        enc.set_bytes(
            7,
            std::mem::size_of::<GpuIdxArgs>() as u64,
            &idx as *const GpuIdxArgs as *const _,
        );
    }

    /// gate = act(gate) * up over `n` consecutive elements.
    pub(super) fn activate(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        state: &ComputePipelineState,
        gate: usize,
        up: usize,
        n: usize,
    ) {
        enc.set_compute_pipeline_state(state);
        enc.set_buffer(0, Some(&self.y_arena), byte_off(gate));
        enc.set_buffer(1, Some(&self.y_arena), byte_off(up));
        self.dispatch_elements(enc, 2, n);
    }

    /// attn *= sigmoid(gate) for models whose query projection carries a gate.
    pub(super) fn gate_heads(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        state: &ComputePipelineState,
        attn: usize,
        gate: usize,
        n: usize,
    ) {
        enc.set_compute_pipeline_state(state);
        enc.set_buffer(0, Some(&self.y_arena), byte_off(attn));
        enc.set_buffer(1, Some(&self.y_arena), byte_off(gate));
        self.dispatch_elements(enc, 2, n);
    }

    /// Bind the element count and cover it with 256-wide threadgroups.
    pub(super) fn dispatch_elements(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        count_index: u64,
        n: usize,
    ) {
        let count = n as u32;
        enc.set_bytes(count_index, 4, &count as *const u32 as *const _);
        enc.dispatch_thread_groups(
            MTLSize::new((n as u64).div_ceil(256), 1, 1),
            MTLSize::new(256, 1, 1),
        );
    }

    /// The residual norm reads `x`, writes `h` and scales by the layer's
    /// weights. Slot 1, the pending branch output, belongs to the caller.
    pub(super) fn bind_norm(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        norm: &NormRef,
        x: usize,
        h: usize,
        hidden: usize,
        eps: f32,
    ) {
        enc.set_buffer(0, Some(&self.y_arena), byte_off(x));
        enc.set_buffer(2, Some(&self.y_arena), byte_off(h));
        enc.set_buffer(3, Some(&self.chunks[norm.chunk].buf), norm.off);
        let n = hidden as u32;
        enc.set_bytes(4, 4, &n as *const u32 as *const _);
        enc.set_bytes(5, 4, &eps as *const f32 as *const _);
    }

    /// Cache and shape parameters of every attention kernel. The query,
    /// the output and the number of visible positions vary per dispatch.
    pub(super) fn bind_kv(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        req: &TokenReq,
        k_off: usize,
        v_off: usize,
    ) {
        enc.set_buffer(0, Some(&req.cache.buf), 0);
        enc.set_buffer(1, Some(&req.cache.buf), 0);
        for (index, value) in [
            (4u64, req.kv_dim as u32),
            (5, req.head_dim as u32),
            (7, (req.n_heads / req.n_kv_heads.max(1)) as u32),
        ] {
            enc.set_bytes(index, 4, &value as *const u32 as *const _);
        }
        enc.set_bytes(8, 4, &req.scale as *const f32 as *const _);
        for (index, value) in [(9u64, k_off as u64), (10, v_off as u64)] {
            enc.set_bytes(index, 8, &value as *const u64 as *const _);
        }
    }

    /// Router weights for the kernels that fold the residual norm into the
    /// router product. The norm itself is bound by `bind_norm`.
    pub(super) fn bind_router(&self, enc: &metal::ComputeCommandEncoderRef, router: &MatRef) {
        enc.set_buffer(6, Some(&self.chunks[router.chunk].buf), 0);
        enc.set_bytes(7, 8, &router.w_off as *const u64 as *const _);
    }

    /// Selected experts, their weights and the gating rule.
    pub(super) fn bind_selection(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        moe: &MoeRefs,
        ids: usize,
        wts: usize,
    ) {
        enc.set_buffer(8, Some(&self.y_arena), byte_off(ids));
        enc.set_buffer(9, Some(&self.y_arena), byte_off(wts));
        // The kernels skip the bias when its flag is zero, but Metal still
        // needs a valid buffer in the slot.
        let (bias, off) = moe
            .router_bias
            .as_ref()
            .map_or((moe.router.chunk, 0), |bias| (bias.chunk, bias.off));
        enc.set_buffer(12, Some(&self.chunks[bias].buf), off);
        for (index, value) in [
            (10u64, moe.n_expert as u32),
            (11, moe.n_used as u32),
            (13, moe.sigmoid as u32),
            (14, moe.router_bias.is_some() as u32),
        ] {
            enc.set_bytes(index, 4, &value as *const u32 as *const _);
        }
    }

    /// Reduce one row of logits to 64 (value, index) pairs. The caller puts
    /// a barrier between this and `argmax_winner`.
    pub(super) fn argmax_pairs(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        state: &ComputePipelineState,
        logits: usize,
        vocab: usize,
        pairs: usize,
    ) {
        enc.set_compute_pipeline_state(state);
        enc.set_buffer(0, Some(&self.y_arena), byte_off(logits));
        let n = vocab as u32;
        enc.set_bytes(1, 4, &n as *const u32 as *const _);
        enc.set_buffer(2, Some(&self.y_arena), byte_off(pairs));
        enc.dispatch_thread_groups(
            MTLSize::new(ARGMAX_PAIRS as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
    }

    pub(super) fn argmax_winner(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        state: &ComputePipelineState,
        pairs: usize,
        winner: usize,
    ) {
        enc.set_compute_pipeline_state(state);
        enc.set_buffer(0, Some(&self.y_arena), byte_off(pairs));
        let n = ARGMAX_PAIRS as u32;
        enc.set_bytes(1, 4, &n as *const u32 as *const _);
        enc.set_buffer(2, Some(&self.y_arena), byte_off(winner));
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(32, 1, 1));
    }
}

/// Partial results of the greedy reduction, one per threadgroup.
pub(super) const ARGMAX_PAIRS: usize = 64;
/// Arena slots of one reduction: the pairs, then the winning token.
pub(super) const ARGMAX_SLOTS: usize = ARGMAX_PAIRS * 2 + 1;
