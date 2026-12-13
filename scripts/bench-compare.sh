#!/usr/bin/env bash
set -euo pipefail

model=${1:?usage: bench-compare.sh MODEL [PP=480] [TG=32] [REPEATS=5]}
pp=${2:-480}
tg=${3:-32}
repeats=${4:-5}
allpaka=${ALLPAKA_BIN:-./target/release/allpaka}
llama=${LLAMA_BENCH:-llama-bench}
[[ "$pp" =~ ^[1-9][0-9]*$ && "$tg" =~ ^[1-9][0-9]*$ && "$repeats" =~ ^[1-9][0-9]*$ ]]
command -v jq >/dev/null
command -v "$llama" >/dev/null
[[ -x "$allpaka" ]]
for probe in ALLPAKA_SKIP ALLPAKA_PF_SKIP ALLPAKA_NO_STAGE_BARRIER ALLPAKA_NO_BARRIER \
    ALLPAKA_ATTN_ZERO ALLPAKA_GDN_ZERO ALLPAKA_MOE_ZERO ALLPAKA_BENCH_TOKENS; do
    if [[ -n ${!probe+x} ]]; then
        echo "Cannot compare the standard workload with $probe set" >&2
        exit 1
    fi
done
# Keep raw artifacts, including failed runs, for reproducibility.
out=${BENCH_OUTPUT_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/allpaka-bench.XXXXXX")}
mkdir -p "$out"
out=$(cd "$out" && pwd)
# An interrupted rerun must not leave an old passing summary in this directory.
: >"$out/comparison.json"
parts=("$model")
if [[ "$model" =~ ^(.*)-([0-9]{5})-of-([0-9]{5})\.gguf$ ]]; then
    prefix=${BASH_REMATCH[1]}
    first=${BASH_REMATCH[2]}
    count=$((10#${BASH_REMATCH[3]}))
    if [[ $first != 00001 ]] || ((count == 0)); then
        echo "Pass the first shard of a split GGUF" >&2
        exit 1
    fi
    for ((i=2; i<=count; i++)); do
        printf -v part '%s-%05d-of-%05d.gguf' "$prefix" "$i" "$count"
        [[ -f "$part" ]] || { echo "Missing shard $part" >&2; exit 1; }
        parts+=("$part")
    done
fi
files=$(
    for part in "${parts[@]}"; do
        if command -v openssl >/dev/null; then
            sha=$(openssl dgst -sha256 -r <"$part" | awk '{print $1}')
        else
            sha=$(shasum -a 256 <"$part" | awk '{print $1}')
        fi
        [[ "$sha" =~ ^[[:xdigit:]]{64}$ ]] || exit 1
        jq -n --arg name "${part##*/}" --arg sha "$sha" '{name:$name, sha256:$sha}'
    done | jq -s .
)

run_allpaka() {
    : >"$out/allpaka-$1.json"
    ALLPAKA_BENCH_SKIP_MTP=1 ALLPAKA_BENCH_PP="$pp" ALLPAKA_BENCH_TG="$tg" \
        ALLPAKA_BENCH_REPORT="$out/allpaka-$1.json" \
        "$allpaka" bench --engine "$model" >"$out/allpaka-$1.log" 2>&1
    jq -e -s --argjson pp "$pp" --argjson tg "$tg" '
      if length == 1 then .[0] else error("expected one allpaka report") end |
      def workload(phase; n; depth):
        [.measurements[] | select(.name==phase)] |
        if length == 1 then .[0] else error("missing or duplicate measurement") end |
        select(.tokens==n and .context_tokens==depth and (.input_tokens|length)==n);
      (.metadata.device == "metal" or .metadata.device == "cuda") and
      (.metadata.device_name | type == "string" and test("\\S")) and
      (.metadata.kv_format == "f16") and
      (workload("prefill"; $pp; 0) | true) and
      (workload("decode"; $tg; 1) |
       .fast_path.attempts==$tg and .fast_path.successes==$tg and .fast_path.declines==0)
    ' "$out/allpaka-$1.json" >/dev/null
}

run_llama() {
    "$llama" -m "$model" -p "$pp" -n 0 -d 0 -r 1 -ngl 99 -ctk f16 -ctv f16 -o json \
        >"$out/llama-pp-$1.json" 2>"$out/llama-pp-$1.log"
    "$llama" -m "$model" -p 0 -n "$tg" -d 1 -r 1 -ngl 99 -ctk f16 -ctv f16 -o json \
        >"$out/llama-tg-$1.json" 2>"$out/llama-tg-$1.log"
}

ap=() lp=() lt=()
for ((i=1; i<=repeats; i++)); do
    printf 'pair %s/%s\n' "$i" "$repeats" >&2
    if ((i % 2)); then run_allpaka "$i"; run_llama "$i";
    else run_llama "$i"; run_allpaka "$i"; fi
    ap+=("$out/allpaka-$i.json")
    lp+=("$out/llama-pp-$i.json")
    lt+=("$out/llama-tg-$i.json")
done

jq -n --arg model "$model" --argjson files "$files" --argjson pp "$pp" --argjson tg "$tg" \
    --argjson repeats "$repeats" \
    --slurpfile ap <(jq -s '.' "${ap[@]}") \
    --slurpfile lp <(jq -s '.' "${lp[@]}") \
    --slurpfile lt <(jq -s '.' "${lt[@]}") '
  def stats:
    if length != $repeats or any(.[]; type != "number" or (isfinite | not) or . <= 0)
    then error("missing or invalid throughput sample") else . end |
    . as $ordered | sort | {samples: $ordered, median: (if length%2==1 then .[length/2|floor]
    else (.[length/2-1]+.[length/2])/2 end), min: .[0], max: .[-1]};
  ([$ap[0][].metadata | {backend: .device, device_name, kv_format}] | unique |
   if length == 1 then .[0] else error("allpaka accelerator changed between pairs") end) as $gpu |
  def llama_backend:
    [.backends | ascii_downcase | split(",")[] | gsub("^\\s+|\\s+$"; "") |
     if . == "mtl" or . == "metal" then "metal" elif . == "cuda" then "cuda" else empty end]
    | unique | if length == 1 then .[0] else error("ambiguous llama-bench GPU backend") end;
  def llama(p; n; d):
    map(if type == "object" then [.] else . end |
        map(select(.n_prompt==p and .n_gen==n and .n_depth==d)) |
        if length == 1 then .[0] else error("expected one matching llama row per pair") end |
        if .type_k != "f16" or .type_v != "f16" or .n_gpu_layers != 99 or
           (.n_cpu_moe // 0) != 0 or (.no_kv_offload // false) != false or
           .gpu_info != $gpu.device_name or llama_backend != $gpu.backend
        then error("expected llama-bench on the same GPU with f16 KV and GPU offload") end |
        (if (.samples_ts | length)==0 then .avg_ts
         elif (.samples_ts | length)==1 then .samples_ts[0]
         else error("expected one llama sample per process") end) as $reported |
        # samples_ts is rounded by llama-bench. Prefer the raw duration.
        if ($reported | type != "number" or (isfinite | not) or . <= 0)
        then error("invalid llama throughput")
        elif .samples_ns == null then $reported
        elif (.samples_ns | type == "array" and length == 1) and
          (.samples_ns[0] | type == "number" and isfinite and . > 0 and . == floor)
        then (p + n) * 1e9 / .samples_ns[0]
        else error("expected one positive llama duration per process") end) | stats;
  $gpu + {model: $model, model_sha256: $files[0].sha256, model_files: $files,
   pp: $pp, tg: $tg, decode_context_tokens: 1,
   minimum_ratios: {prefill: 1.01, decode: 1.15},
   comparison_validated: false,
   limitations: ["llama-bench generates its own token stream. MoE routing is not identical."],
   allpaka_prefill: ([$ap[0][].measurements[]|select(.name=="prefill")|.summary.median]|stats),
   allpaka_decode: ([$ap[0][].measurements[]|select(.name=="decode")|.summary.median]|stats),
   llama_prefill: ($lp[0] | llama($pp; 0; 0)),
   llama_decode: ($lt[0] | llama(0; $tg; 1))}
  | .prefill_ratio = (.allpaka_prefill.median / .llama_prefill.median)
  | .decode_ratio = (.allpaka_decode.median / .llama_decode.median)
  | .prefill_passed = (.prefill_ratio >= .minimum_ratios.prefill)
  | .decode_passed = (.decode_ratio >= .minimum_ratios.decode)
  | .target_met = (.prefill_passed and .decode_passed)
' >"$out/comparison.json"
cat "$out/comparison.json"
printf '\nArtifacts: %s\n' "$out" >&2
if ! jq -e '.target_met' "$out/comparison.json" >/dev/null; then
    echo "Missed llama.cpp target on $model (prefill >= 1.01x, decode >= 1.15x)" >&2
    exit 3
fi
