//! Optional stage timings for ALLPAKA_DECODE_SPLIT.

use super::Gpu;
use crate::command::{command_failed, CommandScope, ComputeEncoderScope};
use crate::telemetry::{record_global, Phase};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Counter slots of one command: a start and an end per stage.
const MAX_SAMPLES: u64 = 2048;

/// Timestamps at the stage boundaries of one command. Every stage gets its
/// own compute encoder, which is what this GPU can sample.
pub(super) struct StageProfile {
    counter: metal::CounterSampleBuffer,
    labels: Vec<&'static str>,
    next: u64,
    truncated: bool,
    /// CPU nanoseconds and GPU ticks when the command was started.
    start: (u64, u64),
}

impl StageProfile {
    /// `None` when the device cannot sample at encoder boundaries.
    pub(super) fn new(gpu: &Gpu) -> Option<Self> {
        if !gpu
            .device
            .supports_counter_sampling(metal::MTLCounterSamplingPoint::AtStageBoundary)
        {
            return None;
        }
        let sets = gpu.device.counter_sets();
        let desc = metal::CounterSampleBufferDescriptor::new();
        desc.set_storage_mode(metal::MTLStorageMode::Shared);
        desc.set_sample_count(MAX_SAMPLES);
        desc.set_counter_set(sets.iter().find(|set| set.name() == "timestamp")?);
        Some(Self {
            counter: gpu
                .device
                .new_counter_sample_buffer_with_descriptor(&desc)
                .ok()?,
            labels: Vec::new(),
            next: 0,
            truncated: false,
            start: (0, 0),
        })
    }

    /// Read both clocks and open the encoder of the first stage.
    pub(super) fn begin<'a>(
        &mut self,
        gpu: &Gpu,
        cmd: &CommandScope<'a>,
    ) -> ComputeEncoderScope<'a> {
        gpu.device
            .sample_timestamps(&mut self.start.0, &mut self.start.1);
        self.next = 2;
        self.encoder(cmd, 0)
    }

    /// Name the stage that just ended. Returns the first sample of the next
    /// one, or `None` when the buffer is full and the stage keeps going.
    pub(super) fn close(&mut self, label: &'static str) -> Option<u64> {
        if self.next + 1 >= MAX_SAMPLES {
            self.truncated = true;
            return None;
        }
        self.labels.push(label);
        self.next += 2;
        Some(self.next - 2)
    }

    pub(super) fn encoder<'a>(
        &self,
        cmd: &CommandScope<'a>,
        first: u64,
    ) -> ComputeEncoderScope<'a> {
        let desc = metal::ComputePassDescriptor::new();
        let attachment = desc
            .sample_buffer_attachments()
            .object_at(0)
            .expect("Metal compute counter attachment 0");
        attachment.set_sample_buffer(&self.counter);
        attachment.set_start_of_encoder_sample_index(first);
        attachment.set_end_of_encoder_sample_index(first + 1);
        cmd.compute_command_encoder_with_descriptor(desc)
    }

    /// Publish the stages of a completed command.
    pub(super) fn report(self, gpu: &Gpu, steps: usize) {
        if self.truncated || !record(gpu, &self.counter, self.start, &self.labels, steps) {
            warn_incomplete();
        }
    }
}

fn warn_incomplete() {
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        eprintln!("decode profile skipped because the GPU counter data was incomplete");
    }
}

/// The decode command must have completed. A blit in the *same* command
/// buffer can resolve the final encoder's timestamp pair as two zeroes.
fn record(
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
