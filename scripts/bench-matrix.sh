#!/usr/bin/env bash
# Run paired allpaka vs llama.cpp benches across several GGUF models.
# Usage:
#   scripts/bench-matrix.sh models/qwen3-30b-a3b-Q4_K_M.gguf \
#       models/qwen3.5-35b-a3b-Q4_K_M.gguf models/glm-4.5-air-Q4_K_M.gguf
# Optional env: PP TG REPEATS BENCH_OUTPUT_DIR ALLPAKA_BIN LLAMA_BENCH
set -euo pipefail

[[ $# -ge 1 ]] || {
    echo "usage: $0 MODEL [MODEL...]" >&2
    exit 1
}

root=$(cd "$(dirname "$0")/.." && pwd)
compare=$root/scripts/bench-compare.sh

pp=${PP:-480}
tg=${TG:-32}
repeats=${REPEATS:-5}
out=${BENCH_OUTPUT_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/allpaka-matrix.XXXXXX")}
mkdir -p "$out"
out=$(cd "$out" && pwd)

entries=$out/entries.jsonl
: >"$entries"
: >"$out/matrix.json"

for model in "$@"; do
    [[ -f $model ]] || {
        echo "missing model: $model" >&2
        exit 1
    }
    name=$(basename "$model")
    name=${name%.gguf}
    # GGUF directories can contain checkpoints with the same basename.
    # Preserve every pair instead of overwriting the first model's artifacts.
    base=$name
    index=1
    while jq -e -s --arg name "$name" 'any(.[]; .name==$name)' "$entries" >/dev/null; do
        index=$((index + 1))
        name="$base-$index"
    done
    model_out=$out/$name
    mkdir -p "$model_out"
    printf '=== %s ===\n' "$name" >&2
    # Continue collecting all models after a speed miss. A failed measurement
    # has no usable result and must never fall back to a previous run.
    status=0
    BENCH_OUTPUT_DIR=$model_out \
        bash "$compare" "$model" "$pp" "$tg" "$repeats" | tee "$model_out/comparison.stdout.json" || status=$?
    if ((status != 0)); then
        [[ $status == 3 ]] && jq -e -s 'length == 1 and .[0].target_met == false' "$model_out/comparison.stdout.json" >/dev/null || exit "$status"
    fi
    # bench-compare writes comparison.json into BENCH_OUTPUT_DIR
    jq -n --arg name "$name" --slurpfile c "$model_out/comparison.json" \
        '{name:$name, comparison:$c[0]}' >>"$entries"
done

jq -n --argjson pp "$pp" --argjson tg "$tg" --slurpfile rows "$entries" '
  {
    pp: $pp,
    tg: $tg,
    minimum_ratios: $rows[0].comparison.minimum_ratios,
    target_met: all($rows[]; .comparison.target_met == true),
    models: [$rows[] | {
      name: .name,
      model: .comparison.model,
      backend: .comparison.backend,
      device_name: .comparison.device_name,
      kv_format: .comparison.kv_format,
      model_files: .comparison.model_files,
      allpaka_prefill_median: .comparison.allpaka_prefill.median,
      llama_prefill_median: .comparison.llama_prefill.median,
      prefill_ratio: .comparison.prefill_ratio,
      prefill_passed: .comparison.prefill_passed,
      allpaka_decode_median: .comparison.allpaka_decode.median,
      llama_decode_median: .comparison.llama_decode.median,
      decode_ratio: .comparison.decode_ratio,
      decode_passed: .comparison.decode_passed,
      target_met: .comparison.target_met
    }]
  }
' | tee "$out/matrix.json"

printf '\nMatrix artifacts: %s\n' "$out"
jq -e '.target_met' "$out/matrix.json" >/dev/null || exit 3
