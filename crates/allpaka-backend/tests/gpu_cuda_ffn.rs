//! Exercise both device matvec and cuBLASLt FFNs, including inputs at
//! different offsets with identical shapes. Run with ALLPAKA_TEST_CUDA=1
//! to require the device instead of skipping on a CPU-only builder.
#![cfg(all(feature = "cuda", not(target_os = "macos")))]

use allpaka_backend::gpu;
use allpaka_dtype::GgmlType::F32;

#[test]
fn dense_experts_and_shared_gate_match_diagonal_reference() {
    const H: usize = 128;
    let len = H * H * 4;
    // Two experts per matrix. The gate and up weights differ so that a
    // swapped offset or a stale activation cannot pass by cancellation.
    let mut weights = vec![0u8; len * 7 + H * 8];
    for (n, d) in [1.0f32, -1., 2., 0.5, 0.25, -2.].into_iter().enumerate() {
        for i in 0..H {
            let off = n * len + (i * H + i) * 4;
            weights[off..off + 4].copy_from_slice(&d.to_le_bytes());
        }
    }
    weights[6 * len..6 * len + 4].copy_from_slice(&1f32.to_le_bytes());
    for v in weights[6 * len + H * 4..6 * len + H * 8].chunks_exact_mut(4) {
        v.copy_from_slice(&1f32.to_le_bytes());
    }
    if !gpu::attach(&weights) {
        assert!(
            std::env::var_os("ALLPAKA_TEST_CUDA").is_none(),
            "CUDA required"
        );
        eprintln!("SKIP: no CUDA device");
        return;
    }
    let check = |x: f32, got: f32, want: f32| {
        assert!((got - want).abs() < 0.001, "x={x}: {got} vs {want}");
    };
    let a = |v: f32| v / (1. + (-v).exp()) * v * 0.5;
    let b = |v: f32| v / (1. + v.exp()) * v;
    let gate = &weights[..2 * len];
    let up = &weights[2 * len..4 * len];
    let down = &weights[4 * len..6 * len];
    for m in [1, 31, 32, 47, 32, 2] {
        let x: Vec<_> = (0..m * H)
            .map(|i| ((i * 17 + m * 11) % 67) as f32 / 32. - 1.)
            .collect();
        let req = gpu::FfnReq {
            m,
            hidden: H,
            ffn: H,
            x: &x,
            gate_ty: F32,
            gate_w: &gate[..len],
            up_ty: F32,
            up_w: &up[..len],
            down_ty: F32,
            down_w: &down[..len],
        };
        let y = gpu::ffn_batch(&[req]).unwrap().pop().unwrap();
        assert_eq!(y.len(), m * H);
        for (&v, &result) in x.iter().zip(&y) {
            check(v, result, a(v));
        }
        let tok: Vec<_> = (0..m as u32).rev().chain(0..m as u32).collect();
        let table = [[1, m as u32, m as u32], [0, 0, m as u32]];
        let mut grouped = gpu::GroupedFfnReq {
            gate: (F32, gate),
            up: (F32, up),
            down: (F32, down),
            hidden: H,
            ffn: H,
            x: &x,
            n_expert: 2,
            total_rows: 2 * m,
            groups: &table,
            tok: &tok,
            fused: None,
            route: None,
            relu2: false,
            shared: None,
        };
        let y = gpu::ffn_batch_grouped(&grouped).unwrap();
        assert_eq!(y.len(), 2 * m * H);
        for (i, &v) in x.iter().enumerate() {
            check(v, y[(m - 1 - i / H) * H + i % H], a(v));
            check(v, y[m * H + i], b(v));
        }
        let offsets: Vec<_> = (0..=m as u32).map(|i| i * 3).collect();
        let hits: Vec<_> = (0..m as u32)
            .flat_map(|i| [m as u32 - 1 - i, m as u32 + i, 2 * m as u32 + i])
            .collect();
        let coeff = [0.25, 0.75, 1.0].repeat(m);
        grouped.fused = Some(gpu::GroupedCombine {
            tok_off: &offsets,
            hit_row: &hits,
            hit_w: &coeff,
            m,
            next_norm: None,
            post_norm: None,
            gelu: false,
        });
        grouped.shared = Some(gpu::GroupedShared {
            gate: (F32, &gate[..len]),
            up: (F32, &up[..len]),
            down: (F32, &down[..len]),
            ffn: H,
            gate_out: Some((F32, &weights[6 * len..6 * len + H * 4])),
        });
        let mut residual = vec![0.125; m * H];
        gpu::prefill_begin(&residual).unwrap();
        assert!(gpu::ffn_batch_grouped(&grouped).unwrap().is_empty());
        gpu::prefill_end(&mut residual).unwrap();
        for (i, &v) in x.iter().enumerate() {
            let shared = a(v) / (1. + (-x[i / H * H]).exp());
            check(v, residual[i], 0.125 + a(v) * 0.25 + b(v) * 0.75 + shared);
        }
        if m >= 32 {
            // A zero attention projection leaves the residual intact. Unit
            // RMS rows make the first two coordinates the router logits.
            // Alternating the sign switches the selected expert every row.
            #[repr(align(16384))]
            struct Cache([u8; 32768]);
            let storage = Box::new(Cache([0; 32768]));
            // SAFETY: the page-aligned cache outlives the wrapped region,
            // and 2 * 47 * 128 f16 elements fit inside the backing store.
            let cache = unsafe { gpu::wrap_region(&storage.0) }.unwrap();
            let mut xs: Vec<f32> = (0..m * H)
                .map(|i| if (i / H + i % H) % 2 == 0 { 1. } else { -1. })
                .collect();
            let mat = (F32, &weights[6 * len + H * 8..], H);
            let norm = &weights[6 * len + H * 4..6 * len + H * 8];
            gpu::prefill_begin(&xs).unwrap();
            let out = gpu::prefill_attn_block(&gpu::PrefillAttnReq {
                wq: mat,
                wk: mat,
                wv: mat,
                wo: mat,
                hs: &xs,
                m,
                q_norm: None,
                k_norm: None,
                ropes: &vec![[0., 1.]; m * H / 2],
                rot_dim: H,
                rope_norm: false,
                gate_in_q: false,
                attn_bias: None,
                eps: 1e-6,
                cache: &cache,
                k_off: 0,
                v_off: 64 * H,
                kv_dim: H,
                head_dim: H,
                n_heads: 1,
                n_kv_heads: 1,
                base: 0,
                scale: (H as f32).sqrt().recip(),
                fusion: Some(gpu::PrefillFusion {
                    attn_norm: norm,
                    ffn_norm: norm,
                    router: &gate[..2 * H * 4],
                    n_expert: 2,
                    post_attn_norm: &[],
                }),
                multi: None,
            })
            .unwrap();
            assert!(out.is_empty());
            grouped.route = Some(gpu::GroupedRoute {
                n_used: 1,
                norm: true,
                scale: 1.5,
                bias: None,
                sigmoid: false,
            });
            grouped.x = &[];
            grouped.groups = &[];
            grouped.tok = &[];
            grouped.total_rows = m;
            assert!(gpu::ffn_batch_grouped(&grouped).unwrap().is_empty());
            // The next layer cannot reuse the consumed router logits.
            assert!(gpu::ffn_batch_grouped(&grouped).is_none());
            gpu::prefill_end(&mut xs).unwrap();
            for (i, &result) in xs.iter().enumerate() {
                let sign = if (i / H) % 2 == 0 { 1.0f32 } else { -1. };
                let v = if i % 2 == 0 { sign } else { -sign };
                let routed = if sign > 0. { a(v) } else { b(v) };
                let shared = a(v) / (1. + (-sign).exp());
                check(v, result, v + routed * 1.5 + shared);
            }
        }
    }
    gpu::detach(&weights);
}
