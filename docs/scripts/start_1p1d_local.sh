#!/usr/bin/env bash
# Start a single-node vLLM instance with Mooncake Store connector.
# This is a simplified single-node version of the blog's 1P1D setup.
#
# Usage:
#   source setup_env.sh
#   bash start_1p1d_local.sh [prefill|decode|both]
#
# For a full 1P1D setup, you need 3 nodes. This script demonstrates
# the configuration on a single node with Mooncake Store enabled.

set -euo pipefail

BASE_DIR="/home/lychee/mycode/vllm_mooncake"
CONFIG_DIR="${BASE_DIR}/config"
SCRIPT_DIR="${BASE_DIR}/scripts"

ROLE="${1:-both}"
MODEL="${MODEL:-nvidia/Kimi-K2.5-NVFP4}"
PORT="${PORT:-8000}"

# Mooncake
export MOONCAKE_CONFIG_PATH="${CONFIG_DIR}/mooncake_config.json"
export MC_STORE_CLIENT_METRIC="${MC_STORE_CLIENT_METRIC:-1}"
export MC_STORE_CLIENT_METRIC_INTERVAL="${MC_STORE_CLIENT_METRIC_INTERVAL:-5}"
export MC_TE_METRIC="${MC_TE_METRIC:-1}"
export MC_ENABLE_DEST_DEVICE_AFFINITY="${MC_ENABLE_DEST_DEVICE_AFFINITY:-1}"
export MC_WORKERS_PER_CTX="${MC_WORKERS_PER_CTX:-4}"
export MC_SLICE_SIZE="${MC_SLICE_SIZE:-524288}"

# NCCL / networking
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-300}"

# vLLM tuning
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
export VLLM_RPC_TIMEOUT="${VLLM_RPC_TIMEOUT:-600000}"
export VLLM_LOG_STATS_INTERVAL="${VLLM_LOG_STATS_INTERVAL:-1}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-42}"

cd "${BASE_DIR}/vllm"

case "${ROLE}" in
  prefill)
    echo "Starting vLLM as Prefill node with Mooncake Store..."
    exec vllm serve "${MODEL}" \
      --port "${PORT}" \
      --trust-remote-code \
      --language-model-only \
      --load-format fastsafetensors \
      -tp 4 \
      -O3 \
      --block-size 64 \
      --max-model-len 118400 \
      --enforce-eager \
      --gpu-memory-utilization 0.85 \
      --kv-cache-dtype fp8 \
      --enable-prefix-caching \
      --enable-chunked-prefill \
      --disable-hybrid-kv-cache-manager \
      --kv-transfer-config '{"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both", "kv_connector_extra_config": {"load_async": true, "enable_cross_layers_blocks": true}}' \
      --disable-uvicorn-access-log \
      --enable-sleep-mode \
      "$@"
    ;;
  decode)
    echo "Starting vLLM as Decode node with Mooncake Store..."
    exec vllm serve "${MODEL}" \
      --port "${PORT}" \
      --trust-remote-code \
      --language-model-only \
      --load-format fastsafetensors \
      -dp 4 \
      -ep \
      -O3 \
      --block-size 64 \
      --max-model-len 118400 \
      --data-parallel-size-local 4 \
      --gpu-memory-utilization 0.85 \
      --kv-cache-dtype fp8 \
      --enable-prefix-caching \
      --enable-chunked-prefill \
      --disable-hybrid-kv-cache-manager \
      --kv-transfer-config '{"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_producer", "kv_connector_extra_config": {"load_async": true, "enable_cross_layers_blocks": true}}' \
      --disable-uvicorn-access-log \
      --enable-sleep-mode \
      "$@"
    ;;
  both)
    # Single-node standalone with Mooncake Store (no PD disaggregation)
    echo "Starting vLLM with Mooncake Store (single-node, no PD disaggregation)..."
    exec vllm serve "${MODEL}" \
      --port "${PORT}" \
      --trust-remote-code \
      --language-model-only \
      --load-format fastsafetensors \
      -tp 4 \
      -O3 \
      --block-size 64 \
      --max-model-len 118400 \
      --enforce-eager \
      --gpu-memory-utilization 0.85 \
      --kv-cache-dtype fp8 \
      --enable-prefix-caching \
      --enable-chunked-prefill \
      --kv-transfer-config '{"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both", "kv_connector_extra_config": {"load_async": true, "enable_cross_layers_blocks": true}}' \
      --disable-uvicorn-access-log \
      "$@"
    ;;
  *)
    echo "Usage: $0 [prefill|decode|both]"
    echo "  prefill - Start as prefill instance (TP4)"
    echo "  decode  - Start as decode instance (DP4 + EP)"
    echo "  both    - Start single-node with Mooncake Store (TP4)"
    exit 1
    ;;
esac
