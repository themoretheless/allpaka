//! Small device-side helpers for the fused decode chain: embedding row
//! dequant and the u32 counter and store kernels.

use super::*;

/// Dequant one `token_embd` row into `y_arena[y_off..y_off+n_in]` (no sync).
pub fn launch_embed_row(
    gpu: &mut CudaGpu,
    ty: GgmlType,
    w: &[u8],
    token: u32,
    n_in: usize,
    y_off: usize,
) -> Option<()> {
    let (chunk, base) = resolve_w(gpu, w)?;
    let rb = row_bytes(ty, n_in)?;
    let fmt = dq_fmt(ty)?;
    let w_off = base.checked_add(token as u64 * rb as u64)?;
    // Bounds: token row must lie inside the mapped chunk window.
    let end = w_off.checked_add(rb as u64)?;
    if end > gpu.chunks[chunk].len as u64 {
        return None;
    }
    gpu.ensure_arenas((y_off + n_in) * 4, (y_off + n_in) * 4)?;
    crate::gpu::cuda::ggml::prepare_for_cudarc();
    let f = gpu.func_owned("embed_row_f32")?;
    let n_in_u = n_in as u32;
    let fmt_u = fmt;
    let groups = crate::gpu::common::embed_row_groups(fmt, n_in);
    let cfg = LaunchConfig {
        grid_dim: (1, groups, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    };
    let stream = Arc::clone(&gpu.stream);
    let wbuf = &gpu.chunks[chunk].buf;
    let (ybase, yg) = DevicePtr::device_ptr(&gpu.y_arena, &stream);
    drop(yg);
    let out_p = ybase + (y_off * 4) as u64;
    // SAFETY: the launch arguments match the compiled kernel's parameter list: each `.arg` is a live device slice or scalar of the type the kernel expects, and the buffers stay allocated on this stream for the whole launch.
    unsafe {
        stream
            .launch_builder_pdl(&f)
            .arg(wbuf)
            .arg(&out_p)
            .arg(&n_in_u)
            .arg(&w_off)
            .arg(&fmt_u)
            .launch_pdl(cfg)
    }
    .ok()?;
    Some(())
}
