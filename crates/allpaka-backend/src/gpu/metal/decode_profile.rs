//! Optional stage timings for ALLPAKA_DECODE_SPLIT.

use super::Gpu;
use crate::command::{command_failed, CommandScope};
use crate::telemetry::{record_global, Phase};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

pub(super) fn warn_incomplete() {
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        eprintln!("decode profile skipped because the GPU counter data was incomplete");
    }
}

/// The decode command must have completed. A blit in the *same* command
/// buffer can resolve the final encoder's timestamp pair as two zeroes.
pub(super) fn record(
    gpu: &Gpu,
    counter: &metal::CounterSampleBufferRef,
    start: (u64, u64),
    labels: &[&str],
    steps: usize,
) -> bool {
    let mut end = (0, 0);
    gpu.device.sample_timestamps(&mut end.0, &mut end.1);
    // Each recorded encoder contributes a start and an end. The final
    // empty encoder has no associated stage and needs no readback.
    let n = labels.len() * 2;
    if n == 0 || steps == 0 {
        return false;
    }
    let resolved = gpu.device.new_buffer(
        (n * size_of::<u64>()) as u64,
        metal::MTLResourceOptions::StorageModeShared,
    );
    let cmd = CommandScope::new(gpu.queue.new_command_buffer());
    let blit = cmd.new_blit_command_encoder();
    blit.resolve_counters(counter, metal::NSRange::new(0, n as u64), &resolved, 0);
    blit.end_encoding();
    if command_failed(cmd.commit_and_wait()) {
        return false;
    }
    // SAFETY: the completed blit populated n timestamp slots in a
    // CPU-visible Metal allocation that outlives this read.
    let samples = unsafe { std::slice::from_raw_parts(resolved.contents() as *const u64, n) };
    let Some(stages) = stage_times(labels, samples, start, end) else {
        return false;
    };
    for &(label, ms) in &stages {
        let phase = match label {
            "resnorm" => Phase::Norm,
            "qkv" => Phase::Qkv,
            "attend" | "wo" => Phase::Attention,
            "router" => Phase::Router,
            "gate_up" | "swiglu" | "down" | "combine" => Phase::Experts,
            _ => Phase::Other,
        };
        record_global(phase, Duration::from_secs_f64(ms / 1e3));
    }
    static PRINTED: AtomicBool = AtomicBool::new(false);
    if !PRINTED.swap(true, Ordering::Relaxed) {
        let total: f64 = stages.iter().map(|entry| entry.1).sum();
        eprintln!("decode profile, ms/token (GPU counters, steps={steps})");
        for (label, ms) in stages {
            let per_token = ms / steps as f64;
            eprintln!(
                "  {label:<10} {per_token:6.3} ({:4.1}%)",
                ms / total * 100.0
            );
        }
    }
    true
}

/// Validate the whole profile before publishing any of it. Both clock
/// readings are (CPU nanoseconds, GPU ticks).
fn stage_times<'a>(
    labels: &[&'a str],
    samples: &[u64],
    start: (u64, u64),
    end: (u64, u64),
) -> Option<Vec<(&'a str, f64)>> {
    if end.0 <= start.0 || end.1 <= start.1 || labels.len() * 2 != samples.len() {
        return None;
    }
    let ms_per_tick = (end.0 - start.0) as f64 / (end.1 - start.1) as f64 / 1e6;
    let mut stages = Vec::<(&str, f64)>::new();
    for (&label, span) in labels.iter().zip(samples.chunks_exact(2)) {
        let (begin, finish) = (span[0], span[1]);
        if begin < start.1 || finish <= begin || finish > end.1 {
            return None;
        }
        let ms = (finish - begin) as f64 * ms_per_tick;
        match stages.iter_mut().find(|entry| entry.0 == label) {
            Some(entry) => entry.1 += ms,
            None => stages.push((label, ms)),
        }
    }
    Some(stages)
}

#[cfg(test)]
mod tests {
    use super::stage_times;

    #[test]
    fn aggregates_only_complete_calibrated_intervals() {
        let labels = ["qkv", "qkv", "head"];
        let check = |samples: &[u64]| stage_times(&labels, samples, (10, 80), (10_000_010, 100));
        assert_eq!(
            check(&[80, 82, 84, 88, 92, 100]),
            Some(vec![("qkv", 3.), ("head", 4.)])
        );
        assert!(check(&[80, 82, 84, 88]).is_none());
        for [begin, end] in [
            [0, 0],
            [88, 88],
            [90, 89],
            [0, 90],
            [90, 101],
            [91, u64::MAX],
        ] {
            assert!(check(&[80, 82, 84, 88, begin, end]).is_none());
        }
        assert!(stage_times(&["wo"], &[1, 2], (2, 0), (1, 3)).is_none());
        assert!(stage_times(&["wo"], &[1, 2], (0, 3), (2, 3)).is_none());
    }
}
