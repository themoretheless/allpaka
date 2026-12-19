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
    /// GDN stores each layer at the same offsets in the live state and
    /// every armed rollback row. The shaders index these floats with uint.
    pub(super) fn fits_gdn_rows(
        &self,
        end: usize,
        rows: usize,
        slots: Option<(&Self, usize)>,
    ) -> bool {
        if end > self.len / size_of::<f32>() || end > u32::MAX as usize {
            return false;
        }
        slots.is_none_or(|(buffer, stride)| {
            end <= stride
                && stride
                    .checked_mul(rows)
                    .is_some_and(|n| n <= buffer.len / size_of::<f32>() && n <= u32::MAX as usize)
        })
    }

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
///
/// # Safety
///
/// The allocation backed by `region` must remain alive, at the same address,
/// and unfreed until the returned [`SharedRegion`] is dropped and any GPU work
/// referencing it has completed.
pub unsafe fn wrap_region(region: &[u8]) -> Option<SharedRegion> {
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
    // u8 needs no alignment, and `ptr::copy` handles any overlap safely.
    unsafe {
        let dst = (region.buf.contents() as *mut u8).add(offset);
        if !std::ptr::eq(dst, data.as_ptr()) {
            std::ptr::copy(data.as_ptr(), dst, data.len());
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
    // the read inside the wrapped allocation, and `ptr::copy` handles any
    // overlap safely.
    unsafe {
        let src = (region.buf.contents() as *const u8).add(offset);
        if !std::ptr::eq(src, dst.as_ptr()) {
            std::ptr::copy(src, dst.as_mut_ptr(), dst.len());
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upload_and_download_region_range_handle_overlapping_slices() {
        const PAGE: usize = 16384;
        let layout = std::alloc::Layout::from_size_align(PAGE, PAGE).unwrap();
        // SAFETY: PAGE is non-zero and the alignment is a valid power of two;
        // the pointer is checked for null below and freed with this layout.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null());
        // SAFETY: `ptr` owns PAGE initialized bytes from the allocation above;
        // the slice is dropped before it is freed and nothing else aliases it.
        let slice = unsafe { std::slice::from_raw_parts_mut(ptr, PAGE) };
        slice[0..16].copy_from_slice(b"0123456789abcdef");

        // SAFETY: the slice is page-aligned (layout alignment PAGE), PAGE
        // bytes long, and lives longer than the region, which is dropped first.
        let maybe_region = unsafe { wrap_region(slice) };
        if let Some(mut region) = maybe_region {
            // Shifted overlapping slice inside the wrapped backing allocation:
            // read from [0..8] while writing to offset 4 ([4..12]).
            // SAFETY: `ptr` is the allocation base and 8 bytes fit in PAGE;
            // this shared slice is only used by the upload copy before the
            // mutable slice is touched again.
            let src_overlap = unsafe { std::slice::from_raw_parts(ptr, 8) };
            assert!(upload_region_range(&mut region, 4, src_overlap));
            assert_eq!(&slice[4..12], b"01234567");

            // SAFETY: `ptr.add(2)` stays inside the PAGE-byte allocation for
            // 8 more bytes and is only used by the download copy before the
            // slice is read again.
            let dst_overlap = unsafe { std::slice::from_raw_parts_mut(ptr.add(2), 8) };
            assert!(download_region_range(&region, 4, dst_overlap));
            assert_eq!(&slice[2..10], b"01234567");

            drop(region);
        }
        // SAFETY: `ptr` came from `alloc_zeroed` with this exact layout and
        // every slice and region derived from it has been dropped.
        unsafe { std::alloc::dealloc(ptr, layout) };
    }
}
