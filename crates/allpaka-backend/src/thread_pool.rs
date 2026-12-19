//! Persistent CPU worker pool for parallel tensor operations.
//!
//! Workers are created on demand and reused across projections. Each
//! logical index runs once, including when a worker is slow to wake.

use std::any::Any;
use std::cell::Cell;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

thread_local! {
    static IN_WORKER: Cell<bool> = const { Cell::new(false) };
}

/// Erased stack-scoped closure pointer (`&dyn Fn(usize) + Sync`).
#[derive(Clone, Copy)]
struct TaskFn {
    data: *const (),
    call: unsafe fn(*const (), usize),
}

impl TaskFn {
    #[inline]
    unsafe fn invoke<F: Fn(usize) + Sync>(data: *const (), idx: usize) {
        // SAFETY: `data` was made by `from_ref::<F>` from a `&F` that lives on
        // the issuer's stack, and `call` was instantiated with the same `F`, so the
        // cast restores the original type. `par_workers` does not return (or unwind)
        // until the join completes, i.e. until every worker has finished this call, so the
        // reference is live; `F: Sync` makes calling it from several threads sound.
        let f = &*data.cast::<F>();
        f(idx);
    }

    #[inline]
    fn from_ref<F: Fn(usize) + Sync>(f: &F) -> Self {
        Self {
            data: std::ptr::from_ref(f).cast(),
            call: Self::invoke::<F>,
        }
    }

    #[inline]
    unsafe fn run(self, idx: usize) {
        (self.call)(self.data, idx);
    }
}

#[derive(Default)]
struct PoolState {
    parked: usize,
    panics: Vec<Box<dyn Any + Send>>,
}

// Keep workers hot across adjacent projections. A delayed worker
// can park without forcing the issuer to wait for it to wake.
const SPIN: usize = 1024;
// The high bit records an issuer waiting on done_cv. Every claim
// decrements the low bits exactly once, including after a panic.
const WAITING: usize = 1 << (usize::BITS - 1);

#[derive(Default)]
#[repr(align(128))]
struct Queue {
    next: AtomicUsize,
    task: AtomicPtr<TaskFn>,
    pending: AtomicUsize,
}

#[derive(Default)]
struct SharedPool {
    queue: Queue,
    state: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

impl SharedPool {
    fn state(&self) -> std::sync::MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    // A worker can join a newer batch directly. No pointer is loaded
    // before the claim. A successful CAS owns one pending completion,
    // so neither task nor closure can be reclaimed until the final completion.
    fn claim(&self) -> Option<usize> {
        let mut left = self.queue.next.load(Ordering::Relaxed);
        while left != 0 {
            match self.queue.next.compare_exchange_weak(
                left,
                left - 1,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(n) => return Some(n),
                Err(actual) => left = actual,
            }
        }
        None
    }

    fn help(&self) {
        let q = &self.queue;
        while let Some(i) = self.claim() {
            // SAFETY: the successful claim acquires the release sequence
            // started by the issuer's store of next. The issuer keeps
            // task alive and immutable until all claims have retired.
            let task = unsafe { *q.task.load(Ordering::Relaxed) };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // SAFETY: the claim above keeps the issuer's task alive and
                // immutable until this claim retires, and `i` is one of the
                // indices the issuer reserved for this batch.
                unsafe {
                    task.run(i);
                }
            }));
            if let Err(payload) = result {
                // Defer all user drops until no other worker borrows the issuer's stack.
                self.state().panics.push(payload);
            }
            if q.pending.fetch_sub(1, Ordering::AcqRel) == WAITING + 1 {
                let _state = self.state();
                self.done_cv.notify_one();
            }
        }
    }

    fn run(&'static self) {
        IN_WORKER.with(|v| v.set(true));
        let q = &self.queue;
        loop {
            if q.next.load(Ordering::Relaxed) == 0 {
                let mut state = self.state();
                state.parked += 1;
                while q.next.load(Ordering::Relaxed) == 0 {
                    state = self.work_cv.wait(state).unwrap_or_else(|e| e.into_inner());
                }
                state.parked -= 1;
            }
            self.help();
            for _ in 0..SPIN {
                if q.next.load(Ordering::Relaxed) != 0 {
                    break;
                }
                std::hint::spin_loop();
            }
        }
    }

    fn join(&self) -> Vec<Box<dyn Any + Send>> {
        let q = &self.queue;
        for _ in 0..SPIN {
            if q.pending.load(Ordering::Relaxed) == 0 {
                break;
            }
            std::hint::spin_loop();
        }
        // Check under the mutex used by the last worker to notify
        // done_cv. Acquire also joins workers that finished before
        // registration and therefore never touched the mutex.
        let mut state = self.state();
        if q.pending.fetch_or(WAITING, Ordering::AcqRel) > 0 {
            while q.pending.load(Ordering::Acquire) != WAITING {
                state = self.done_cv.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        }
        q.task.store(std::ptr::null_mut(), Ordering::Relaxed);
        std::mem::take(&mut state.panics)
    }
}

#[inline]
pub fn cpu_threads() -> usize {
    crate::runtime::cpu_threads()
}

/// Run each index once. Index zero always runs on the submitting thread.
/// Other indices are claimed on demand. An early finisher can take over
/// outstanding work from a worker that has not yet woken up.
pub fn par_workers<F: Fn(usize) + Sync>(n_workers: usize, f: F) {
    if n_workers <= 1 || IN_WORKER.with(|flag| flag.get()) {
        for i in 0..n_workers {
            f(i);
        }
        return;
    }
    assert!(n_workers <= WAITING);
    static POOL: OnceLock<SharedPool> = OnceLock::new();
    static DISPATCH: Mutex<usize> = Mutex::new(0);
    let pool = POOL.get_or_init(SharedPool::default);
    let mut spawned = DISPATCH.lock().unwrap_or_else(|e| e.into_inner());
    while *spawned < n_workers - 1 {
        let id = *spawned + 1;
        std::thread::Builder::new()
            .name(format!("allpaka-worker-{id}"))
            .spawn(move || pool.run())
            .expect("failed to spawn allpaka worker thread");
        *spawned = id;
    }

    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            IN_WORKER.with(|flag| flag.set(false));
        }
    }
    IN_WORKER.with(|flag| flag.set(true));
    let _guard = Guard;
    // The issuer owns the only publication slot until every claim
    // completes. Store the task before publishing any indices and
    // join even if f(0) panics.
    let task = TaskFn::from_ref(&f);
    let q = &pool.queue;
    {
        let state = pool.state();
        q.task
            .store(std::ptr::from_ref(&task).cast_mut(), Ordering::Relaxed);
        q.pending.store(n_workers - 1, Ordering::Relaxed);
        q.next.store(n_workers - 1, Ordering::Release);
        if state.parked != 0 {
            pool.work_cv.notify_all();
        }
    }
    let own = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(0)));
    pool.help();
    let mut worker = pool.join();
    drop(spawned);
    if let Err(payload) = own {
        std::panic::resume_unwind(payload);
    }
    if let Some(payload) = worker.pop() {
        std::panic::resume_unwind(payload);
    }
}

/// Partition `0..total_items` into up to `n_workers` contiguous chunks and
/// invoke `f(chunk_idx, start, end)` in parallel for each non-empty chunk.
#[inline]
pub fn par_for_chunks<F>(total_items: usize, n_workers: usize, f: F)
where
    F: Fn(usize, usize, usize) + Sync,
{
    if total_items == 0 || n_workers == 0 {
        return;
    }
    let nt = n_workers.min(total_items);
    if nt <= 1 {
        f(0, 0, total_items);
        return;
    }
    let items_per = total_items.div_ceil(nt);
    let actual_chunks = total_items.div_ceil(items_per);
    par_workers(actual_chunks, |tid| {
        let start = tid * items_per;
        let end = (start + items_per).min(total_items);
        if start < end {
            f(tid, start, end);
        }
    });
}

/// Hand out several disjoint ranges per worker for tensor operations
/// with uneven row costs. A worker can claim another range immediately
/// if another core is still waking up. Keep the public one-chunk-per-id
/// contract of `par_for_chunks` separate.
#[inline]
pub(crate) fn par_tiles<F>(total: usize, workers: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    let nt = total.min(workers);
    if nt == 0 {
        return;
    }
    if nt == 1 || IN_WORKER.with(Cell::get) {
        f(0, total);
        return;
    }
    let mut tile = total.div_ceil(nt.saturating_mul(4));
    // Keep the vectorized loops aligned on long dot products.
    if tile >= 32 {
        tile = tile.next_multiple_of(8);
    }
    let count = total.div_ceil(tile);
    let next = AtomicUsize::new(0);
    par_workers(nt.min(count), |_| loop {
        // Only allocates a unique index. par_workers publishes the
        // shared inputs and joins all writes before returning.
        let index = next.fetch_add(1, Ordering::Relaxed);
        if index >= count {
            break;
        }
        let start = index * tile;
        f(start, start.saturating_add(tile).min(total));
    });
}

/// Group `width`-element units into disjoint mutable slices. Only the
/// final unit can be short. Pass the starting element offset to `f`.
#[inline]
pub(crate) fn par_tiles_mut<T, F>(slice: &mut [T], width: usize, workers: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    if width == 0 || slice.is_empty() {
        return;
    }
    let len = slice.len();
    let base = AtomicPtr::new(slice.as_mut_ptr());
    par_tiles(len.div_ceil(width), workers, |first, last| {
        let start = first * width;
        let end = last.saturating_mul(width).min(len);
        // SAFETY: Each unit belongs to exactly one range. All subslices
        // are disjoint, remain inside the original borrowed slice, and
        // are joined before returning. T: Send permits moving the units.
        let part = unsafe {
            std::slice::from_raw_parts_mut(base.load(Ordering::Relaxed).add(start), end - start)
        };
        f(start, part);
    });
}

/// Split `slice` into mutable chunks of `chunk_size` elements and invoke
/// `f(chunk_idx, start_offset, chunk_slice)` on at most `cpu_threads()` threads.
#[inline]
pub fn par_chunks_mut<T, F>(slice: &mut [T], chunk_size: usize, f: F)
where
    T: Send,
    F: Fn(usize, usize, &mut [T]) + Sync,
{
    if slice.is_empty() || chunk_size == 0 {
        return;
    }
    if slice.len() <= chunk_size {
        f(0, 0, slice);
        return;
    }
    par_tiles_mut(slice, chunk_size, cpu_threads(), |base, part| {
        for (i, chunk) in part.chunks_mut(chunk_size).enumerate() {
            f(base / chunk_size + i, base + i * chunk_size, chunk);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_the_tail_and_keep_chunk_boundaries() {
        for (len, width) in [(0, 1), (3, 8), (79, 3), (4097, 1), (42, usize::MAX)] {
            let mut values = vec![None; len];
            par_tiles_mut(&mut values, width, 4, |base, part| {
                assert_eq!(base % width, 0);
                assert!(!part.is_empty());
                assert!(base + part.len() == len || part.len() % width == 0);
                for (index, value) in part.iter_mut().enumerate() {
                    assert!(value.replace(base + index).is_none());
                }
            });
            assert!(values.iter().copied().eq((0..len).map(Some)));
        }
        par_tiles(200, 0, |_, _| panic!("no workers"));
        par_tiles_mut(&mut [0; 7], 0, 4, |_, _| panic!("zero width"));
    }

    #[test]
    fn tile_indices_can_span_the_address_space() {
        let intervals = Mutex::new(Vec::new());
        par_tiles(usize::MAX, 3, |a, b| intervals.lock().unwrap().push((a, b)));
        let mut ranges = intervals.into_inner().unwrap();
        ranges.sort_unstable();
        let mut end = 0;
        for (a, b) in ranges {
            assert_eq!(a, end);
            assert!(a < b);
            end = b;
        }
        assert_eq!(end, usize::MAX);
    }

    #[test]
    fn par_chunks_mut_writes_disjoint_ranges() {
        let mut out = vec![0usize; 103];
        par_chunks_mut(&mut out, 16, |chunk_idx, start, sub| {
            for (i, slot) in sub.iter_mut().enumerate() {
                *slot = chunk_idx * 1000 + start + i;
            }
        });
        for (idx, &val) in out.iter().enumerate() {
            let chunk_idx = idx / 16;
            assert_eq!(val, chunk_idx * 1000 + idx);
        }
    }

    #[test]
    fn more_chunks_than_cpu_threads_use_the_configured_pool() {
        let limit = cpu_threads();
        let mut owners = vec![None; limit * 2 + 1];
        par_chunks_mut(&mut owners, 1, |index, start, chunk| {
            assert_eq!(index, start);
            assert_eq!(chunk.len(), 1);
            assert!(chunk[0].replace(std::thread::current().id()).is_none());
        });
        let threads: std::collections::HashSet<_> =
            owners.into_iter().map(Option::unwrap).collect();
        assert!(
            threads.len() <= limit,
            "{} threads, limit {limit}",
            threads.len()
        );
    }

    #[test]
    fn par_for_chunks_covers_all_elements() {
        let n = 257;
        let mut out = vec![0usize; n];
        let base = super::AtomicPtr::new(out.as_mut_ptr());
        par_for_chunks(n, 8, |_tid, start, end| {
            // SAFETY: par_for_chunks hands out disjoint ranges ending at `n = out.len()`,
            // and `out` outlives the call.
            let sub = unsafe {
                std::slice::from_raw_parts_mut(
                    base.load(super::Ordering::Relaxed).add(start),
                    end - start,
                )
            };
            for (i, slot) in sub.iter_mut().enumerate() {
                *slot = start + i + 1;
            }
        });
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, i + 1);
        }
    }

    #[test]
    fn nested_par_workers_does_not_deadlock() {
        let mut data = vec![0u32; 64];
        par_chunks_mut(&mut data, 16, |_cid, _start, chunk| {
            par_chunks_mut(chunk, 4, |_inner_cid, _inner_start, sub| {
                for v in sub.iter_mut() {
                    *v += 7;
                }
            });
        });
        assert!(data.iter().all(|&v| v == 7));
    }

    #[test]
    fn all_indices_complete_before_panic_propagates() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        for failed in [0, 1, 3] {
            let seen = AtomicUsize::new(0);
            let res = std::panic::catch_unwind(|| {
                par_workers(4, |i| {
                    seen.fetch_or(1 << i, Ordering::Relaxed);
                    if i == failed {
                        panic!("worker {failed}");
                    }
                })
            });
            assert!(res.is_err());
            assert_eq!(seen.load(Ordering::Relaxed), 15);
            par_workers(4, |i| {
                seen.fetch_add(i, Ordering::Relaxed);
            });
            assert_eq!(seen.load(Ordering::Relaxed), 21);
        }
    }

    #[test]
    fn busy_dispatchers_vary_batch_size_without_losing_or_repeating_work() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        std::thread::scope(|scope| {
            for shift in 0..4 {
                scope.spawn(move || {
                    let caller = std::thread::current().id();
                    for k in 0..256 {
                        let n = (k + shift) % 10;
                        let hits = [const { AtomicUsize::new(0) }; 10];
                        let input = format!("{shift}/{k}");
                        let key = input.as_bytes();
                        par_workers(n, |i| {
                            if i == 0 {
                                assert_eq!(std::thread::current().id(), caller);
                            }
                            assert!(i < n);
                            if (i + shift) % 5 == 0 {
                                std::thread::yield_now();
                            }
                            assert_eq!(key[0], b'0' + shift as u8);
                            assert_eq!(hits[i].fetch_add(1, Ordering::Relaxed), 0);
                        });
                        for (i, v) in hits.into_iter().enumerate() {
                            assert_eq!(v.into_inner(), usize::from(i < n));
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn each_worker_can_enter_nested_serial_batches() {
        par_workers(4, |_| {
            let tid = std::thread::current().id();
            let sum = std::sync::atomic::AtomicUsize::new(0);
            par_workers(5, |j| {
                assert_eq!(std::thread::current().id(), tid);
                sum.fetch_add(j, std::sync::atomic::Ordering::Relaxed);
            });
            assert_eq!(sum.into_inner(), 10);
        });
    }
}
