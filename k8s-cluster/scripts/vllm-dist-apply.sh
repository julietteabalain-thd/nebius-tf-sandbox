#!/usr/bin/env bash
# Renders and deploys vLLM distributed for one experiment: MODE (network) x TP x PP.
# Usage: [MODE=tcp] [TP=2] [PP=1] scripts/vllm-dist-apply.sh
#   MODE  tcp (default) | roce | ib | ib-hostnet | ib-8gpu     (overlay in k8s/vllm-distributed/overlays)
#   TP, PP, MODEL, MAX_MODEL_LEN   parallelism and model. Defaults depend on MODE (ib-8gpu: TP=8 PP=2, Qwen2.5-72B).
#   NCCL_SOCKET_NTHREADS, NCCL_NSOCKS_PERTHREAD, NCCL_EXTRA_ENV="K=V K=V"   optional NCCL settings, set only if given
#   DRY_RUN=1  only renders the manifest (needs no cluster); nothing is applied.
# The rendered manifest is saved in results/vllm-render-<mode>-tp<TP>-pp<PP>-<date>.yaml: it is the exact configuration.
# Applying creates billed resources (2 pods, 2 disks).
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${MODE:-tcp}"
OVERLAY="k8s/vllm-distributed/overlays/$MODE"
[ -f "$OVERLAY/kustomization.yaml" ] || { echo "Unknown MODE '$MODE'. Available: $(ls k8s/vllm-distributed/overlays | tr '\n' ' ')" >&2; exit 1; }

if [ "$MODE" = ib-8gpu ]; then
  DEF_TP=8; DEF_PP=2; DEF_MODEL="Qwen/Qwen2.5-72B-Instruct"
else
  DEF_TP=2; DEF_PP=1; DEF_MODEL="Qwen/Qwen2.5-7B-Instruct"
fi
TP="${TP:-$DEF_TP}"; PP="${PP:-$DEF_PP}"; MODEL="${MODEL:-$DEF_MODEL}"; MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"

# Pods: 2 (one per node). GPUs per pod: 8 for ib-8gpu, else 1. TP x PP must equal the number of GPUs.
GPUS_PER_POD=1; [ "$MODE" = ib-8gpu ] && GPUS_PER_POD=8
if [ $((TP * PP)) -ne $((2 * GPUS_PER_POD)) ]; then
  echo "TP x PP = $((TP * PP)) but the deployment has $((2 * GPUS_PER_POD)) GPUs (2 pods x $GPUS_PER_POD)." >&2
  exit 1
fi

# Extra env vars: patched on top of the overlay (strategic merge, by env name).
ENVS=("TP=$TP" "PP=$PP" "MODEL=$MODEL" "MAX_MODEL_LEN=$MAX_MODEL_LEN")
[ -n "${NCCL_SOCKET_NTHREADS:-}" ] && ENVS+=("NCCL_SOCKET_NTHREADS=$NCCL_SOCKET_NTHREADS")
[ -n "${NCCL_NSOCKS_PERTHREAD:-}" ] && ENVS+=("NCCL_NSOCKS_PERTHREAD=$NCCL_NSOCKS_PERTHREAD")
# shellcheck disable=SC2206
[ -n "${NCCL_EXTRA_ENV:-}" ] && ENVS+=(${NCCL_EXTRA_ENV})

STAMP="$(date +%Y%m%d-%H%M%S)"
RUN="tp${TP}-pp${PP}-${STAMP}"
DIR="results/render-$MODE-$RUN"          # results/ is ignored by git
mkdir -p "$DIR"
{
  echo "resources:"
  echo "  - ../../$OVERLAY"
  echo "patches:"
  echo "  - target:"
  echo "      kind: StatefulSet"
  echo "      name: vllm-dist"
  echo "    patch: |-"
  echo "      apiVersion: apps/v1"
  echo "      kind: StatefulSet"
  echo "      metadata:"
  echo "        name: vllm-dist"
  echo "      spec:"
  echo "        template:"
  echo "          spec:"
  echo "            containers:"
  echo "              - name: vllm"
  echo "                env:"
  for kv in "${ENVS[@]}"; do
    echo "                  - name: ${kv%%=*}"
    echo "                    value: \"${kv#*=}\""
  done
} > "$DIR/kustomization.yaml"
kubectl kustomize "$DIR" > "$DIR/rendered.yaml"
echo "MODE=$MODE TP=$TP PP=$PP MODEL=$MODEL MAX_MODEL_LEN=$MAX_MODEL_LEN EXTRA=${ENVS[*]:4}" | tee "$DIR/config.txt"
echo "Rendered manifest: $DIR/rendered.yaml"

if [ "${DRY_RUN:-0}" = 1 ]; then echo "DRY_RUN=1: nothing applied."; exit 0; fi
kubectl apply -f "$DIR/rendered.yaml"
