//! Dense Q5_0 projections on Apple Silicon. Expand a strip of weights at a
//! time and keep the input in FP32. Larger prompts amortize unpacking over
//! all their rows. The worker pool owns parallelism even when using BLAS.

use super::{dot_neon::unpack_q5_0_i8, QuantMat};
use crate::thread_pool::{cpu_threads, par_for_chunks};
use std::arch::aarch64::*;
use std::ffi::{c_char, c_void};
use std::sync::OnceLock;

#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        layout: i32,
        op_x: i32,
        op_w: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        x: *const f32,
        ldx: i32,
        w: *const f32,
        ldw: i32,
        beta: f32,
        y: *mut f32,
        ldy: i32,
    );
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

type GetMode = unsafe extern "C" fn() -> u32;
type SetMode = unsafe extern "C" fn(u32) -> i32;

struct SingleThread {
    set: SetMode,
    saved: u32,
}

impl SingleThread {
    fn enter() -> Option<Self> {
        // BLAS threading controls are thread-local and available since
        // macOS 15. Older systems use the bounded Rust fallback below.
        static MODES: OnceLock<Option<(GetMode, SetMode)>> = OnceLock::new();
        let &(get, set) = MODES
            .get_or_init(|| {
                const DEFAULT: *mut c_void = -2isize as *mut c_void;
                // SAFETY: Darwin RTLD_DEFAULT, static C strings and the two
                // function signatures from Accelerate's thread_api.h. The
                // framework stays linked for the lifetime of the process.
                unsafe {
                    let get = dlsym(DEFAULT, c"BLASGetThreading".as_ptr());
                    let set = dlsym(DEFAULT, c"BLASSetThreading".as_ptr());
                    if get.is_null() || set.is_null() {
                        return None;
                    }
                    Some((
                        std::mem::transmute::<*mut c_void, GetMode>(get),
                        std::mem::transmute::<*mut c_void, SetMode>(set),
                    ))
                }
            })
            .as_ref()?;
        // SAFETY: Both pointers refer to the checked exports above.
        let saved = unsafe { get() };
        const SINGLE_THREADED: u32 = 1;
        // SAFETY: SINGLE_THREADED is a valid BLAS_THREADING value.
        (unsafe { set(SINGLE_THREADED) } == 0).then_some(Self { set, saved })
    }
}
impl Drop for SingleThread {
    fn drop(&mut self) {
        // SAFETY: The previous mode was read on this worker at entry.
        unsafe {
            (self.set)(self.saved);
        }
    }
}

fn expand(weights: &[u8], dest: &mut [f32]) {
    for (block, out) in weights.chunks_exact(22).zip(dest.chunks_exact_mut(32)) {
        let d = allpaka_dtype::dequant::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let mut unpacked = [0i8; 32];
        // SAFETY: One complete 16-byte nibble plane, a 32-bit high-bit
        // mask and 32 outputs. Each half writes four groups of four.
        unsafe {
            unpack_q5_0_i8(
                &block[6..],
                u32::from_le_bytes(block[2..6].try_into().unwrap()),
                &mut unpacked,
            );
            for half in 0..2 {
                let v = vld1q_s8(unpacked.as_ptr().add(16 * half));
                let lo = vmovl_s8(vget_low_s8(v));
                let hi = vmovl_high_s8(v);
                for (j, q) in [
                    vmovl_s16(vget_low_s16(lo)),
                    vmovl_high_s16(lo),
                    vmovl_s16(vget_low_s16(hi)),
                    vmovl_high_s16(hi),
                ]
                .into_iter()
                .enumerate()
                {
                    vst1q_f32(
                        out.as_mut_ptr().add(half * 16 + j * 4),
                        vmulq_n_f32(vcvtq_f32_s32(q), d),
                    );
                }
            }
        }
    }
}

/// The caller has already validated the lengths and the output shape.
pub(super) fn product(mat: &QuantMat<'_>, x: &[f32], y: &mut [f32]) {
    let (k, n) = (mat.n_in, mat.n_out);
    let m = x.len() / k;
    assert_eq!(mat.ty, allpaka_dtype::GgmlType::Q5_0);
    assert_eq!(y.len(), n * m);
    let cols = ((1 << 20) / k).clamp(1, 128);
    let tiles = n.div_ceil(cols);
    let addr = y.as_mut_ptr() as usize;
    par_for_chunks(tiles, cpu_threads(), |_, a, b| {
        let mut w = vec![0.; cols * k];
        let mode = SingleThread::enter();
        for i in a..b {
            let start = i * cols;
            let count = cols.min(n - start);
            let weights = &mat.data[start * mat.row_bytes..(start + count) * mat.row_bytes];
            expand(weights, &mut w[..count * k]);
            // SAFETY: Worker i owns columns [start,start+count) of
            // every row. Reading x and w requires m*k and count*k
            // floats. The result has row stride n, checked at entry.
            unsafe {
                let dst = (addr as *mut f32).add(start);
                if mode.is_some() && m.max(n).max(k) <= i32::MAX as usize {
                    const ROW_MAJOR: i32 = 101;
                    const NO_TRANSPOSE: i32 = 111;
                    const TRANSPOSE: i32 = 112;
                    cblas_sgemm(
                        ROW_MAJOR,
                        NO_TRANSPOSE,
                        TRANSPOSE,
                        m as i32,
                        count as i32,
                        k as i32,
                        1.,
                        x.as_ptr(),
                        k as i32,
                        w.as_ptr(),
                        k as i32,
                        0.,
                        dst,
                        n as i32,
                    );
                } else {
                    for (lane, row) in x.chunks_exact(k).enumerate() {
                        for (col, weight) in w[..count * k].chunks_exact(k).enumerate() {
                            *dst.add(lane * n + col) = row
                                .iter()
                                .zip(weight)
                                .fold(0., |s, (&a, &b)| a.mul_add(b, s));
                        }
                    }
                }
            }
        }
    });
}
