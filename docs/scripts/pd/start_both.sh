#!/usr/bin/env bash
# Start a "both" role instance (kv_producer + kv_consumer) for multi-instance testing.
# Multiple instances with kv_both share the same KV pool via Mooncake Store.
#
# Usage:
#   GPU_ID=0 PORT=8000 INSTANCE_ID=0 bash start_both.sh
#   GPU_ID=1 PORT=8001 INSTANCE_ID=1 bash start_both.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-8000}"
INSTANCE_ID="${INSTANCE_ID:-0}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export VLLM_RPC_BASE_PATH="/tmp/vllm_pd_both${INSTANCE_ID}_${USER}"

echo "Starting BOTH instance (id=${INSTANCE_ID}):"
echo "  GPU:    ${GPU_ID} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES})"
echo "  Port:   ${PORT}"
echo "  Model:  ${MODEL}"
echo "  Role:   kv_both (produces + consumes KV)"
echo "  Config: ${MOONCAKE_CONFIG_PATH}"
echo ""

cd "${BASE_DIR}/vllm"

exec vllm serve "${MODEL}" \
  --port "${PORT}" \
  --trust-remote-code \
  --block-size 16 \
  --max-model-len 8192 \
  --enforce-eager \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype auto \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config '{"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both", "kv_connector_extra_config": {"load_async": true}}' \
  --disable-uvicorn-access-log \
  "$@"
