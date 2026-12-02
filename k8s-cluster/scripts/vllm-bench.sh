#!/usr/bin/env bash
# Tokens/s of a vLLM deployment, measured INSIDE the serving pod with `vllm bench serve` (no port-forward, no laptop network).
# Same prompts and same output length for every run: random dataset with a fixed seed, --ignore-eos.
# Usage: scripts/vllm-bench.sh
#   VLLM_NS=vllm-dist  namespace                       (baseline 1 GPU: VLLM_NS=vllm TARGET=deploy/vllm OWNER=deploy/vllm)
#   TARGET=pod/vllm-dist-0  where the client runs      OWNER=statefulset/vllm-dist  object read to record the configuration
#   CONCURRENCY="1 16"  one run per value (1 = latency of a single stream, 16 = throughput)
#   NUM_PROMPTS=64  INPUT_LEN=512  OUTPUT_LEN=256  SEED=0  WARMUP_PROMPTS=8  BENCH_TIMEOUT=900 (seconds per run)
# Saves results/vllm-bench-<date>/ : config.json (exact configuration), <run>.json and <run>.txt for each concurrency.
# Sends requests to the model: no resource is created, but it keeps the GPUs busy.
set -uo pipefail
cd "$(dirname "$0")/.."

NS="${VLLM_NS:-vllm-dist}"
TARGET="${TARGET:-pod/vllm-dist-0}"
OWNER="${OWNER:-statefulset/vllm-dist}"
CONCURRENCY="${CONCURRENCY:-1 16}"
NUM_PROMPTS="${NUM_PROMPTS:-64}"
INPUT_LEN="${INPUT_LEN:-512}"
OUTPUT_LEN="${OUTPUT_LEN:-256}"
SEED="${SEED:-0}"
WARMUP_PROMPTS="${WARMUP_PROMPTS:-8}"
BENCH_TIMEOUT="${BENCH_TIMEOUT:-900}"
OUT="results/vllm-bench-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
k() { kubectl -n "$NS" "$@"; }

# Model served and vLLM version, read from the pod.
MODEL="${VLLM_MODEL:-$(k exec "$TARGET" -- python3 -c "import json,urllib.request; print(json.load(urllib.request.urlopen('http://localhost:8000/v1/models'))['data'][0]['id'])" 2>/dev/null)}"
[ -n "$MODEL" ] || { echo "ERROR: cannot read the served model from $TARGET (is vLLM ready? task vllm-dist:status)." >&2; exit 1; }

# The flags of vllm bench serve may differ between vLLM versions: check them before measuring.
HELP=$(k exec "$TARGET" -- vllm bench serve --help=all 2>&1 || k exec "$TARGET" -- vllm bench serve --help 2>&1)
for flag in --dataset-name --random-input-len --random-output-len --num-prompts --max-concurrency --ignore-eos --seed --save-result; do
  echo "$HELP" | grep -q -- "$flag" || { echo "ERROR: 'vllm bench serve' in this image does not list $flag. Adapt scripts/vllm-bench.sh to this vLLM version." >&2; exit 1; }
done

# Configuration of the run (what was deployed + bench parameters).
{
  k get "$OWNER" -o json | jq '{object: .metadata.name, replicas: .spec.replicas, image: .spec.template.spec.containers[0].image,
    hostNetwork: (.spec.template.spec.hostNetwork // false), privileged: (.spec.template.spec.containers[0].securityContext.privileged // false),
    gpu_per_pod: .spec.template.spec.containers[0].resources.limits["nvidia.com/gpu"],
    env: (.spec.template.spec.containers[0].env | map(select(.value != null) | {(.name): .value}) | add)}'
} > "$OUT/deploy.json"
VERSION=$(k exec "$TARGET" -- vllm --version 2>/dev/null | tail -1)
NODES=$(k get pods -o json | jq -c '[.items[] | {pod: .metadata.name, node: .spec.nodeName}]')
jq -n --slurpfile deploy "$OUT/deploy.json" --arg date "$(date -u +%FT%TZ)" --arg model "$MODEL" --arg version "$VERSION" --argjson nodes "$NODES" \
  --arg conc "$CONCURRENCY" --argjson n "$NUM_PROMPTS" --argjson i "$INPUT_LEN" --argjson o "$OUTPUT_LEN" --argjson seed "$SEED" \
  '{date: $date, model: $model, vllm: $version, nodes: $nodes, deployment: $deploy[0],
    bench: {dataset: "random", concurrency: $conc, num_prompts: $n, input_len: $i, output_len: $o, seed: $seed, ignore_eos: true}}' > "$OUT/config.json"
cat "$OUT/config.json"

run_bench() {  # run_bench <label> <num_prompts> <concurrency>
  local label="$1" n="$2" c="$3"
  echo; echo "===== $label: $n prompts, concurrency $c ====="
  timeout "$BENCH_TIMEOUT" kubectl -n "$NS" exec "$TARGET" -- vllm bench serve \
    --model "$MODEL" --host localhost --port 8000 --dataset-name random \
    --random-input-len "$INPUT_LEN" --random-output-len "$OUTPUT_LEN" --seed "$SEED" --ignore-eos \
    --num-prompts "$n" --max-concurrency "$c" \
    --save-result --result-dir /tmp --result-filename "bench-$label.json" 2>&1 | tee "$OUT/$label.txt"
  local rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || { echo "run $label failed or timed out (exit $rc, limit ${BENCH_TIMEOUT}s)" | tee -a "$OUT/$label.txt"; return; }
  k exec "$TARGET" -- cat "/tmp/bench-$label.json" > "$OUT/$label.json" 2>/dev/null || true
}

# Warm-up (CUDA graphs, caches): result discarded.
echo "Warm-up ($WARMUP_PROMPTS prompts, not recorded)"
timeout "$BENCH_TIMEOUT" kubectl -n "$NS" exec "$TARGET" -- vllm bench serve --model "$MODEL" --host localhost --port 8000 \
  --dataset-name random --random-input-len "$INPUT_LEN" --random-output-len "$OUTPUT_LEN" --seed "$SEED" --ignore-eos \
  --num-prompts "$WARMUP_PROMPTS" --max-concurrency 1 >/dev/null 2>&1 || echo "warm-up failed (continuing)"

for c in $CONCURRENCY; do run_bench "c$c" "$NUM_PROMPTS" "$c"; done

echo; echo "===== summary ====="
for c in $CONCURRENCY; do
  [ -s "$OUT/c$c.json" ] && jq -r --arg c "$c" '"concurrency \($c): output \(.output_throughput | floor) tok/s | total \(.total_token_throughput | floor) tok/s | TTFT median \(.median_ttft_ms | floor) ms | TPOT median \(.median_tpot_ms * 10 | floor / 10) ms"' "$OUT/c$c.json" || echo "concurrency $c: no result"
done | tee "$OUT/summary.txt"
echo "Saved in $OUT/"
