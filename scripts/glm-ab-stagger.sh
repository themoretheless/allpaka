#!/bin/bash
# Cool-machine GLM A/B for mul_mv_id grid + SHARED_STAGGER.
# Must run outside Cursor agent (Metal=nil under seatbelt).
set -euo pipefail
export ALLPAKA_BENCH_SKIP_MTP=1 ALLPAKA_BENCH_PP=480 ALLPAKA_BENCH_TG=32
export ALLPAKA_PROFILE=max-performance
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODEL=${MODEL:-$ROOT/models/GLM-4.5-Air-Q4_K_M-00001-of-00002.gguf}
BIN=${BIN:-$ROOT/target/release/allpaka}
OUT=${OUT:-$ROOT/.airbug-bench/glm-mvid-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"

metal=$(swift -e 'import Metal; print(MTLCreateSystemDefaultDevice()?.name ?? "nil")')
echo "Metal: $metal" | tee "$OUT/metal.txt"
if [[ $metal == nil ]]; then
  echo "no Metal device — abort (do not trust CPU-fallback numbers)" >&2
  exit 1
fi

run_allpaka() {
  local label=$1
  shift
  echo "=== allpaka $label ==="
  env "$@" "$BIN" bench --engine "$MODEL" | tee "$OUT/allpaka-${label}.log"
}

{
  echo "=== mvbench (MV_ID on) ==="
  set +e
  (cd "$ROOT" && cargo test -p allpaka-backend --release --test gpu_glm_mvbench -- --ignored --nocapture) \
    >"$OUT/mvbench-on.log" 2>&1
  mvbench_status=$?
  set -e
  rg 'GB/s|SKIP|idx |error|panic' "$OUT/mvbench-on.log" || true
  (( mvbench_status == 0 )) || exit "$mvbench_status"

  run_allpaka mvid-on ALLPAKA_MV_ID=1 ALLPAKA_SHARED_STAGGER=0
  sleep 2
  run_allpaka mvid-off ALLPAKA_MV_ID=0 ALLPAKA_SHARED_STAGGER=0
  sleep 2
  run_allpaka stagger-on ALLPAKA_MV_ID=0 ALLPAKA_SHARED_STAGGER=1
  sleep 2
  echo "=== paired default vs llama.cpp (prefill >= 1.01x, decode >= 1.15x) ==="
  ALLPAKA_MV_ID=1 ALLPAKA_SHARED_STAGGER=0 ALLPAKA_BIN="$BIN" BENCH_OUTPUT_DIR="$OUT/default" \
    bash "$ROOT/scripts/bench-compare.sh" "$MODEL" 480 32 "${REPEATS:-5}"
  echo "DONE -> $OUT"
} 2>&1 | tee "$OUT/full.log"
