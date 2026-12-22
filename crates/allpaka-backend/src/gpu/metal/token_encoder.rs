//! The command side of a single-token pass: the open encoder, barriers,
//! early submission, the stage profile and the final wait.

use super::decode_profile::StageProfile;
use super::*;
use crate::command::{CommandScope, ComputeEncoderScope};

/// What a barrier orders. `ALLPAKA_SKIP=bar` drops every barrier, `barn`,
/// `bara` and `barf` drop one class: values race, and the timing shows what
/// that class costs.
#[derive(Clone, Copy)]
pub(super) enum Drain {
    Norm,
    Attention,
    Ffn,
    Other,
}

/// The encoder being written and everything submitted before it.
pub(super) struct TokenEncoder<'a> {
    gpu: &'a Gpu,
    cmd: CommandScope<'a>,
    enc: ComputeEncoderScope<'a>,
    dispatch: metal::MTLDispatchType,
    /// Indexed by `Drain`.
    skip: [bool; 4],
    /// Submit after this many layers so the GPU starts on the first ones
    /// while the host encodes the rest.
    first_submission: Option<usize>,
    pending: Vec<metal::CommandBuffer>,
    profile: Option<StageProfile>,
    /// Layers that take the megakernel.
    mega: usize,
    started: std::time::Instant,
    pub(super) dispatched: u64,
}

impl std::ops::Deref for TokenEncoder<'_> {
    type Target = metal::ComputeCommandEncoderRef;

    fn deref(&self) -> &Self::Target {
        &self.enc
    }
}

impl<'a> TokenEncoder<'a> {
    pub(super) fn new(gpu: &'a Gpu, layers: &[LayerRefs], steps: Option<usize>) -> Self {
        let started = std::time::Instant::now();
        let cmd = CommandScope::new(gpu.queue.new_command_buffer());
        // ALLPAKA_DECODE_SERIAL=1: serial encoder, implicit ordering, all
        // explicit barriers skipped - probes whether the driver's own
        // hazard tracking beats our barrier drains per stage boundary.
        // Megakernel multi-TG sync busy-waits on a device atomic; concurrent
        // unrelated dispatches can starve sibling TGs and deadlock. Force
        // serial whenever any layer uses MEGA (still honor explicit SERIAL=1).
        let moe = || {
            layers.iter().filter_map(|l| match &l.ffn {
                FfnRefs::Moe(moe) => Some(moe),
                FfnRefs::Dense { .. } => None,
            })
        };
        let mega = moe().filter(|moe| moe.mega.is_some()).count();
        let serial = crate::runtime::get().decode_serial || mega > 0;
        if mega > 0 && mega_debug() {
            eprintln!(
                "mega: encode path n_tg={} serial={} layers={}",
                mega_tg(),
                serial,
                layers.len()
            );
        }
        let dispatch = if serial {
            metal::MTLDispatchType::Serial
        } else {
            metal::MTLDispatchType::Concurrent
        };
        // For a single token let the GPU consume the first layers while the
        // host encodes the rest. Greedy chains already overlap whole tokens.
        let split = crate::runtime::get().decode_split;
        let first = if moe().next().is_none() { 6 } else { 12 };
        let first_submission =
            (steps.is_none() && !split && layers.len() >= 2 * first).then_some(first);
        // ALLPAKA_DECODE_SPLIT=1: sample the GPU timestamp counter at existing
        // stage boundaries. Profile mode uses multiple compute encoders inside
        // the same command buffer. Production submits each token as soon as
        // encoded and only waits after the last token.
        let mut profile = if split { StageProfile::new(gpu) } else { None };
        let enc = match profile.as_mut() {
            Some(profile) => profile.begin(gpu, &cmd),
            None => cmd.compute_command_encoder_with_dispatch_type(dispatch),
        };
        let all = serial || probe_skip("bar");
        Self {
            gpu,
            cmd,
            enc,
            dispatch,
            skip: [
                all || probe_skip("barn"),
                all || probe_skip("bara"),
                all || probe_skip("barf"),
                all,
            ],
            first_submission,
            pending: Vec::with_capacity(
                steps.unwrap_or(1) - 1 + usize::from(first_submission.is_some()),
            ),
            profile,
            mega,
            started,
            dispatched: 0,
        }
    }

    /// Order later dispatches after every arena write so far.
    pub(super) fn barrier(&self, drain: Drain) {
        if !self.skip[drain as usize] {
            self.enc.memory_barrier_with_resources(&[&self.gpu.y_arena]);
        }
    }

    /// Close a stage of the profile. Without one this is a single branch.
    pub(super) fn mark(&mut self, label: &'static str) {
        let Some(profile) = self.profile.as_mut() else {
            return;
        };
        if let Some(span) = profile.close(label) {
            self.enc.finish();
            self.enc = profile.encoder(&self.cmd, span);
        }
    }

    /// Submit what is encoded and keep going in a new command. Tracked
    /// resources on one queue order KV, SSM and scratch reads. Every command
    /// stays alive so that its completion is checked before returning.
    fn submit(&mut self) {
        self.enc.finish();
        self.pending.push(self.cmd.raw().to_owned());
        self.cmd.raw().commit();
        self.cmd = CommandScope::new(self.gpu.queue.new_command_buffer());
        self.enc = self
            .cmd
            .compute_command_encoder_with_dispatch_type(self.dispatch);
    }

    /// Finish layer `li`. A deferred combine is already ordered by the down
    /// stage's barrier; only the plain paths still need the layer-end drain.
    pub(super) fn end_layer(&mut self, li: usize, combined: bool) {
        if combined {
            self.barrier(Drain::Other);
        }
        self.dispatched += 8;
        if self.first_submission == Some(li + 1) {
            self.submit();
        }
    }

    /// Separate consecutive tokens of a greedy chain.
    pub(super) fn next_token(&mut self, req: &TokenReq) {
        if self.profile.is_none() {
            self.submit();
            return;
        }
        // Reuse all scratch space only after the token, including its KV
        // writes and recurrent update, is complete.
        let y = &self.gpu.y_arena;
        if let Some(ssm) = req.ssm {
            self.enc
                .memory_barrier_with_resources(&[y, &req.cache.buf, &ssm.buf]);
        } else {
            self.enc.memory_barrier_with_resources(&[y, &req.cache.buf]);
        }
    }

    /// Submit the rest and wait for every command. False when one of them
    /// failed and the arena must not be read.
    pub(super) fn finish(self, steps: usize) -> bool {
        let debug = self.mega > 0 && mega_debug();
        self.enc.end_encoding();
        ENCODE_NS.fetch_add(self.started.elapsed().as_nanos() as u64, Ordering::Relaxed);

        let t_wait = std::time::Instant::now();
        if debug {
            eprintln!(
                "mega: encoded in {:.1} ms, committing ({} mega layers)",
                self.started.elapsed().as_secs_f64() * 1e3,
                self.mega
            );
        }
        let cmd = self.cmd.commit_and_wait();
        if debug {
            eprintln!(
                "mega: GPU wait {:.1} ms",
                t_wait.elapsed().as_secs_f64() * 1e3
            );
        }
        note_gpu_times(cmd);
        let mut failed = crate::command::command_failed(cmd);
        for submitted in self.pending {
            if submitted.status() != metal::MTLCommandBufferStatus::Completed {
                submitted.wait_until_completed();
            }
            failed |= crate::command::command_failed(&submitted);
            note_gpu_times(&submitted);
        }
        if let Some(profile) = self.profile.filter(|_| !failed) {
            profile.report(self.gpu, steps);
        }
        WAIT_NS.fetch_add(t_wait.elapsed().as_nanos() as u64, Ordering::Relaxed);
        CALLS.fetch_add(1, Ordering::Relaxed);
        DISPATCHES.fetch_add(self.dispatched + 2 * steps as u64, Ordering::Relaxed);
        !failed
    }
}
