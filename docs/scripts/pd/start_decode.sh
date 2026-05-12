#!/usr/bin/env bash
# Start decode instance for PD disaggregation.
# Uses MooncakeStoreConnector with kv_role=kv_consumer.
#
# Usage:
#   GPU_ID=1 bash start_decode.sh
#   GPU_ID=1 DECODE_PORT=8001 bash start_decode.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

GPU_ID="${GPU_ID:-1}"
PORT="${DECODE_PORT:-8001}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export VLLM_RPC_BASE_PATH="/tmp/vllm_pd_decode_${USER}"

echo "Starting DECODE instance:"
echo "  GPU:    ${GPU_ID} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES})"
echo "  Port:   ${PORT}"
echo "  Model:  ${MODEL}"
echo "  Role:   kv_consumer (loads KV from store)"
echo "  Config: ${MOONCAKE_CONFIG_PATH}"
echo ""

cd "${BASE_DIR}/vllm"

exec vllm serve "${MODEL}" \
  --port "${PORT}" \
  --trust-remote-code \
  --block-size 16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype auto \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config '{"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_consumer", "kv_connector_extra_config": {"load_async": true}}' \
  --disable-uvicorn-access-log \
  "$@"
