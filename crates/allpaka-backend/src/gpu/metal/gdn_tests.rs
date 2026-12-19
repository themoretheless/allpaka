use super::{GdnStepArgs, GdnStepBatchArgs, GDN_ROWS_PER_GROUP, KERNELS};
use metal::*;
use std::mem::{size_of, size_of_val};

/// Every speculative prefix must be restorable, including the last row
/// handled by each SIMD group. Compare with ordinary one-token decoding.
#[test]
fn batch_matches_each_decode_state_and_rollback_slot() {
    let Some(device) = Device::system_default() else {
        return;
    };
    let queue = device.new_command_queue();
    let lib = device
        .new_library_with_source(KERNELS, &CompileOptions::new())
        .unwrap();
    let pipe = |name| {
        let f = lib.get_function(name, None).unwrap();
        device.new_compute_pipeline_state_with_function(&f).unwrap()
    };
    let buffer = |v: &[f32]| {
        device.new_buffer_with_data(
            v.as_ptr().cast(),
            size_of_val(v) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    let values = |n| {
        (0..n)
            .map(|i| ((i * 71 % 257) as f32 - 128.0) / 512.0)
            .collect::<Vec<_>>()
    };
    const M: usize = 5;
    const D: usize = 128;
    const H: usize = 4;
    const K: usize = 2;
    const C: usize = (2 * K + H) * D;
    // Leave guards at both ends and deliberately offset the state by
    // three floats. The next slot starts at a different alignment.
    const OFF: usize = 3;
    const STRIDE: usize = OFF + H * D * D + 2;
    let initial = values(STRIDE);
    let state = buffer(&initial);
    let sequential = buffer(&initial);
    let slots = buffer(&vec![-1.0; STRIDE * M]);
    // With the last key zero the corresponding state only decays. Amplify
    // a very small softplus input so log(1 + exp(x)) rounded to zero would
    // leave an observable error even after one step.
    let mut inputs = values(M * C);
    for row in inputs.chunks_exact_mut(C) {
        row[(2 * K - 1) * D..2 * K * D].fill(0.0);
    }
    let input = buffer(&inputs);
    let gates = values(M * H * 2);
    let ab = buffer(&gates);
    let a = buffer(&[-0.4, -0.1, -0.5, -5e6]);
    let bias = buffer(&[0.1, -1.0, 0.2, -18.0]);
    let out = buffer(&[0.0; M * H * D]);
    let single_out = buffer(&[0.0; H * D]);
    let args = GdnStepBatchArgs {
        heads_k: K as u32,
        heads_v: H as u32,
        d: D as u32,
        key_dim: (K * D) as u32,
        m: M as u32,
        eps: 1e-6,
        state_off: OFF as u64,
    };
    let single_args = GdnStepArgs {
        heads_k: args.heads_k,
        heads_v: args.heads_v,
        d: args.d,
        key_dim: args.key_dim,
        eps: args.eps,
        pad0: 0,
        state_off: args.state_off,
    };
    let step = pipe("gdn_step");
    let batch = pipe("gdn_step_batch");
    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&batch);
    enc.set_buffer(0, Some(&state), 0);
    enc.set_buffer(1, Some(&input), 0);
    enc.set_buffer(2, Some(&ab), 0);
    enc.set_buffer(3, Some(&ab), (M * H * 4) as u64);
    enc.set_bytes(
        4,
        size_of_val(&args) as u64,
        (&args as *const GdnStepBatchArgs).cast(),
    );
    enc.set_buffer(5, Some(&a), 0);
    enc.set_buffer(6, Some(&bias), 0);
    enc.set_buffer(7, Some(&out), 0);
    enc.set_buffer(8, Some(&slots), 0);
    let stride = STRIDE as u32;
    enc.set_bytes(9, size_of::<u32>() as u64, (&stride as *const u32).cast());
    let threads = MTLSize::new(32, 4, 1);
    enc.dispatch_thread_groups(
        MTLSize::new((args.d / GDN_ROWS_PER_GROUP) as u64, H as u64, 1),
        threads,
    );
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();
    assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);

    fn read(b: &BufferRef) -> &[f32] {
        // SAFETY: all commands writing this buffer have completed at each
        // read, and its shared allocation holds `length / 4` f32 values.
        unsafe { std::slice::from_raw_parts(b.contents().cast(), b.length() as usize / 4) }
    }
    // The standalone shader and the loop can contract different FP32
    // operations. The slot copy of the batch state itself must be exact.
    let compare = |got: &[f32], want: &[f32], t: usize| {
        assert_eq!(got.len(), want.len());
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= 2e-7,
                "step {t}, element {i}: batch {g}, single {w}"
            );
        }
    };
    let probe = OFF + (H - 1) * D * D;
    let mut decayed = f64::from(initial[probe]);
    for t in 0..M {
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&step);
        enc.set_buffer(0, Some(&sequential), 0);
        enc.set_buffer(1, Some(&input), (t * C * 4) as u64);
        let gate = &gates[t * H..(t + 1) * H];
        let beta = &gates[(M + t) * H..(M + t + 1) * H];
        enc.set_buffer(2, Some(&buffer(&[gate, beta].concat())), 0);
        enc.set_bytes(
            3,
            size_of_val(&single_args) as u64,
            (&single_args as *const GdnStepArgs).cast(),
        );
        enc.set_buffer(4, Some(&a), 0);
        enc.set_buffer(5, Some(&bias), 0);
        enc.set_buffer(6, Some(&single_out), 0);
        enc.dispatch_thread_groups(MTLSize::new((D / 4) as u64, H as u64, 1), threads);
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
        let slot = &read(&slots)[t * STRIDE..(t + 1) * STRIDE];
        let alpha = f64::from(gate[H - 1]) - 18.0;
        decayed *= (-5e6 * alpha.exp().ln_1p()).exp();
        assert!((f64::from(slot[probe]) - decayed).abs() < 3e-7);
        assert_eq!(&slot[..OFF], &[-1.0; OFF]);
        assert_eq!(&slot[STRIDE - 2..], &[-1.0; 2]);
        compare(
            &slot[OFF..STRIDE - 2],
            &read(&sequential)[OFF..STRIDE - 2],
            t,
        );
        compare(
            &read(&out)[t * H * D..(t + 1) * H * D],
            read(&single_out),
            t,
        );
    }
    let final_state = read(&state);
    assert_eq!(&final_state[..OFF], &initial[..OFF]);
    assert_eq!(&final_state[STRIDE - 2..], &initial[STRIDE - 2..]);
    let last = &read(&slots)[(M - 1) * STRIDE..];
    assert_eq!(&final_state[OFF..STRIDE - 2], &last[OFF..STRIDE - 2]);
}
