# Metal Benchmark Round — 2026-11-30 (Apple M4 Max, 128 GB)

## Environment & Contention Conditions

- **Hardware:** Apple M4 Max, 128 GB unified memory (`137438953472` bytes), macOS Metal (`MTLCreateSystemDefaultDevice() = Apple M4 Max`).
- **Baselines:** `allpaka` release binary vs Homebrew `llama-bench` (`ggml 1.0.0`, embedded Metal library, tensor API disabled pre-M5), `pp=480`, `tg=32`, `-ngl 99 -ctk f16 -ctv f16`.
- **Machine state:** **Contended** (`Device Utilization %` 48–80% from concurrent external builds/tests and `Virtualization.framework`). All end-to-end numbers below are interleaved AB/BA pairs (`REPEATS=3`) so co-tenant load hits both engines symmetrically; quiet-machine (`top < 60%`, GPU idle `0%`) reruns are still required before closing `P5`/`P6`/`P7` DoDs.
- **Raw artifacts:** `.rbench/run-2026-11-30/`.

---

## 1. End-to-End Paired Matrix (`pp480 / tg32`, `REPEATS=3`, `ALLPAKA_PF_FQK=0`)

Artifacts: `.rbench/run-2026-11-30/matrix-3-nofqk/` and `.rbench/run-2026-11-30/235b/`.

| Model | Prefill `allpaka` (tok/s) | Prefill `llama.cpp` (tok/s) | Prefill (`allpaka / llama`) | Decode `allpaka` (tok/s) | Decode `llama.cpp` (tok/s) | Decode (`allpaka / llama`) | Logits / Tokens FNV |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-0.6B-Q8_0` | **8188.0** (6765–8951) | 2828.1 (1661–3299) | **2.90×** | **364.2** (347.8–374.4) | 251.1 (213.8–251.6) | **1.45×** | `fe346f3d8e300773` / `2a842e80f5bb12d3` |
| `Qwen3-8B-Q4_K_M` | 393.8 (348.7–476.4) | 429.2 (380.9–462.3) | **0.92×** | **66.7** (56.6–77.1) | 63.8 (50.2–67.8) | **1.05×** | `293c0f411d655d9a` / `b484aeb1903ed38f` |
| `Qwen3-30B-A3B-Q4_K_M` | 756.9 (750.9–766.1) | 832.4 (813.8–879.9) | **0.91×** | **104.0** (102.8–106.2) | 73.0 (63.3–81.2) | **1.42×** | `18259760d250fc77` / `2d5156538fde918f` |
| `Qwen3-235B-A22B-UD-Q2_K_XL` | 116.1 (115.2–124.7) | 153.0 (114.5–160.8) | **0.76×** | 18.3 (16.6–21.5) | 25.3 (24.0–27.4) | **0.72×** | `2abd77ab20c03f77` / `82dc1e3aed3d8ab2` |

All GPU fast-path decode checks passed with `attempts=32, successes=32, declines=0` on every model, including 4-window residency (`46.6 + 36.1 GiB`) on `235B`.

---

## 2. Key Diagnostic Finding: `attend_mm_fq` Spin-Wait Starvation Under GPU Contention

Comparing `.rbench/run-2026-11-30/matrix-3/` (default `ALLPAKA_PF_FQK=1`) against `.rbench/run-2026-11-30/matrix-3-nofqk/` (`ALLPAKA_PF_FQK=0`, barrier-backed `qk_prep_batch + attend_mm`) with bitwise-identical `logits-fnv`:

| Model (`pp480`) | `PF_FQK=1` (spin-wait) | `PF_FQK=0` (barrier) | Speedup of `PF_FQK=0` |
|---|---:|---:|---:|
| `Qwen3-0.6B-Q8_0` | 651.4 tok/s (`703 ms` GPU busy) | **8188.0 tok/s** (`53 ms` GPU busy) | **12.6×** |
| `Qwen3-8B-Q4_K_M` | 250.6 tok/s (`1950 ms` GPU busy) | **393.8 tok/s** (`1335 ms` GPU busy) | **1.57×** |
| `Qwen3-30B-A3B-Q4_K_M` | 749.1 tok/s (`668 ms` GPU busy) | **756.9 tok/s** (`614 ms` GPU busy) | **1.01×** (spot: `779.4 tok/s`, **+9%**) |

**Root cause:** `attend_mm_fq` launches `(n_q_heads, ceil(m/8))` threadgroups where `qh >= 2 * n_kv_heads` consumer groups spin on `atomic_load_explicit(&sync[gy], relaxed) < need` waiting for producer groups (`qh < 2 * n_kv_heads`) across all `0..=tg.y` row-blocks. When a co-tenant occupies Metal shader cores, consumer groups saturate available threadgroup slots and starve later row-blocks' producer groups for ~25 ms per layer (`ALLPAKA_PF_SPLIT=1` measured `attn attend = 27–30 ms/layer` on `0.6B` vs `<0.5 ms` with `PF_FQK=0`). `pf_fused_qk` (`ALLPAKA_PF_FQK`) should default to `false` (opt-in) rather than `true`.

---

## 3. Isolated Kernel Microbenchmarks

### 3.1 `mmbench` (`12288 -> 4096`, `m = 480`, `P6` check)

Artifacts: `.rbench/run-2026-11-30/mmbench-q6k-sane.txt`, `mmbench-q4k-sane.txt`, `mmbench-q6k-raw.txt`.

| Format & Fill | `ours mmll` | `ours mm64ll` | `ours mmllp` | `llama_mm` | Best `allpaka / llama` |
|---|---:|---:|---:|---:|---:|
| `q6_k` (`MM_SANE=1`)\* | **5.917 ms (8.17 TF)** | 6.816 ms (7.09 TF) | 8.372 ms (5.77 TF) | 7.659 ms (6.31 TF) | **1.29×** (`mmll_q6_k`) / **0.91×** (`mmllp_q6_k`) |
| `q6_k` (raw random) | **8.162 ms (5.92 TF)** | 8.884 ms (5.44 TF) | 9.532 ms (5.07 TF) | 9.377 ms (5.15 TF) | **1.15×** (`mmll_q6_k`) / **0.98×** (`mmllp_q6_k`) |
| `q4_k` (`MM_SANE=1`) | **7.568 ms (6.38 TF)** | 8.213 ms (5.88 TF) | 9.118 ms (5.30 TF) | 9.240 ms (5.23 TF) | **1.22×** (`mmll_q4_k`) / **1.01×** (`mmllp_q4_k`) |

\*Note: `mmbench.rs` `MM_SANE=1` currently uses `block = 144` for `q6_k` instead of `210` (`d` sits at bytes `208..210` in `block_q6_K`), so `q6_k` raw is the aligned block comparison; in both regimes `mmll_q6_k` beats `llama_mm_q6_K`, while double-buffered `mmllp_q6_k` is 2–9% behind `mmll_q6_k` in standalone dispatch due to extra register/threadgroup pressure.

### 3.2 `gpu_glm_mvbench` (`GLM-4.5-Air` decode shapes, `MV_ID` on vs off, `P4` check)

Artifacts: `.rbench/run-2026-11-30/glm-mvbench-on.txt`, `glm-mvbench-off.txt` (the `61 GiB` `GLM-4.5-Air` and `Qwen3.6-35B` GGUF files are not present in `~/.cache/allpaka/models/`).

| Shape | `MV_ID=on` (GPU-clock) | `MV_ID=off` (GPU-clock) | Ratio (`on / off`) |
|---|---:|---:|---:|
| `idx gate/up ×8` `Q4_K [1408, 4096]` | **263.3 GB/s** | 129.9 GB/s | **2.03×** |
| `idx down ×8` `Q8_0 [4096, 1408]` | **242.1 GB/s** | 236.8 GB/s | **1.02×** |

### 3.3 `gpu_ffnbench` (`Qwen3-235B` expert decode shapes, `P5` bottleneck)

Artifact: `.rbench/run-2026-11-30/ffnbench-235b.txt`.

- `Q8_0` control `[1536, 4096]`: **437.5 GB/s** GPU-clock.
- `down Q4_K [4096, 1536]`: median **294.4 GB/s** (best **374.5 GB/s**).
- `down Q3_K [4096, 1536]`: median **169.8 GB/s** (best **177.4 GB/s**) → **`q3_k / q4_k` byte-rate ratio = 0.577** (`0.474` best-of).
- **235B decode diagnosis:** Even after `matvec_q2_k_mv` vectorization (`230c42e`), `UD-Q2_K_XL` holds **25.46 GiB in `Q3_K`** (expert `ffn_down` projections), and `matvec_q3_k_mv` runs at half the byte bandwidth of `Q4_K` (`170` vs `294–375 GB/s`), keeping end-to-end `235B` decode at **0.72×** `llama.cpp` (`18.3` vs `25.3 tok/s`, best `21.5` vs `27.4 tok/s`). Closing `P5` (`>= 0.9×`) requires vectorizing `matvec_q3_k_mv` (`hmask` + `qs` packed loads + `NR0=2/4` sweep) before re-running on a quiet machine.
