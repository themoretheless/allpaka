//! Caller-owned memory wrapped as a shared Metal buffer (the KV cache and
//! SSM state), with ranged upload and download for discrete-memory parity.

use super::*;

/// A CPU allocation the GPU reads in place.
///
/// The KV cache is written by the CPU every step and read by the attention
/// kernel; on unified memory neither needs a copy, so the cache is allocated
/// page-aligned and wrapped here exactly like the weight mapping is. Holding
/// the `Buffer` keeps the wrapper alive: dropping this releases it, and the
/// caller still owns the memory.
pub struct SharedRegion {
    pub(super) buf: Buffer,
    pub(super) len: usize,
}

impl SharedRegion {
    /// No prefill graphs on this backend.
    #[inline]
    pub fn graph_id(&self) -> u64 {
        0
    }

    /// Memory architecture backing this region (`UMA` zero-copy shared memory).
    #[inline]
    pub const fn architecture(&self) -> crate::memory::MemoryArchitecture {
        crate::memory::MemoryArchitecture::Uma
    }

    /// True because Metal `StorageModeShared` aliases the host allocation in
    /// unified physical memory without separate device VRAM storage.
    #[inline]
    pub const fn is_unified(&self) -> bool {
        true
    }

    /// False on UMA: host and GPU share the same physical bytes.
    #[inline]
    pub const fn is_discrete(&self) -> bool {
        false
    }
}

// The buffer is an ObjC refcounted handle; the region it wraps is owned by
// the caller, who is responsible for not writing it while a kernel reads it
// (the forward pass stores the step, then attends, in that order).
// SAFETY: `MTLBuffer` objects are documented thread-safe to retain, release
// and read `contents()` from any thread; the struct holds no thread-affine
// state. Moving it to another thread only moves the retained handle.
unsafe impl Send for SharedRegion {}
// SAFETY: every `&self` method only reads the handle or `len`; the bytes
// behind it are written only through `upload_region_range`, which takes
// `&mut SharedRegion`, or by kernels the caller orders against its own
// CPU accesses (see above), so shared references never race on the memory.
unsafe impl Sync for SharedRegion {}

impl Drop for SharedRegion {
    fn drop(&mut self) {
        if let Some(Some(cell)) = GPU.get() {
            let mut gpu = lock_cell(cell);
            gpu.unpin_buffer_in_residency(&self.buf);
        }
    }
}

/// Wrap a page-aligned allocation for the GPU. `region` must start on a page
/// boundary and span whole pages; anything else is declined rather than
/// silently mapped short.
pub fn wrap_region(region: &[u8]) -> Option<SharedRegion> {
    const PAGE: usize = 16384;
    if region.is_empty() || region.as_ptr() as usize % PAGE != 0 || region.len() % PAGE != 0 {
        return None;
    }
    let mut gpu = lock_gpu()?;
    let buf = gpu.device.new_buffer_with_bytes_no_copy(
        region.as_ptr() as *const _,
        region.len() as u64,
        MTLResourceOptions::StorageModeShared,
        None,
    );
    if buf.as_ptr().is_null() {
        return None;
    }
    gpu.pin_buffer_in_residency(&buf);
    Some(SharedRegion {
        buf,
        len: region.len(),
    })
}

pub fn upload_region_range(region: &mut SharedRegion, offset: usize, data: &[u8]) -> bool {
    if offset.saturating_add(data.len()) > region.len {
        return false;
    }
    if data.is_empty() {
        return true;
    }
    // SAFETY: `contents()` is the base of the caller's allocation wrapped
    // no-copy in `wrap_region`, `len` bytes long and alive while the region is
    // (the caller owns it and must outlive the wrapper). The check above keeps
    // `offset + data.len() <= len`, so both `add` and the copy stay in bounds;
    // u8 needs no alignment. `data` is either a different allocation or, as
    // every caller in kv.rs does on UMA, this exact range of the region itself,
    // which the `ptr::eq` test skips, so the copy never sees partial overlap.
    unsafe {
        let dst = (region.buf.contents() as *mut u8).add(offset);
        if !std::ptr::eq(dst, data.as_ptr()) {
            std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
        }
    }
    true
}

pub fn download_region_range(region: &SharedRegion, offset: usize, dst: &mut [u8]) -> bool {
    if offset.saturating_add(dst.len()) > region.len {
        return false;
    }
    if dst.is_empty() {
        return true;
    }
    // SAFETY: as in `upload_region_range`: `offset + dst.len() <= len` keeps
    // the read inside the wrapped allocation, and `dst` is either disjoint
    // from it or exactly the same range (UMA callers), which is skipped.
    unsafe {
        let src = (region.buf.contents() as *const u8).add(offset);
        if !std::ptr::eq(src, dst.as_ptr()) {
            std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len());
        }
    }
    true
}

pub fn decode_attention_capacity_safe(_capacity: usize) -> bool {
    true
}

pub fn minimum_kv_capacity() -> usize {
    1
}
