#!/usr/bin/env bash
# Environment setup for PD disaggregation testing with Qwen3-8B.
# Source this file before running any PD scripts:
#   source /home/lychee/mycode/vllm_mooncake/scripts/pd/env.sh

if [[ -z "${BASH_VERSION:-}" ]]; then
  echo "env.sh must be sourced from bash" >&2
  return 1 2>/dev/null || exit 1
fi

BASE_DIR="/home/lychee/mycode/vllm_mooncake"
VENV_DIR="${BASE_DIR}/.venv"

# Activate venv
source "${VENV_DIR}/bin/activate"

# CUDA
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
case ":${PATH}:" in
  *":${CUDA_HOME}/bin:"*) ;;
  *) export PATH="${CUDA_HOME}/bin:${PATH}" ;;
esac
case ":${LD_LIBRARY_PATH}:" in
  *":${CUDA_HOME}/lib64:"*) ;;
  *) export LD_LIBRARY_PATH="${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;;
esac

# Model
export MODEL="${MODEL:-/mnt/afs/models/Qwen/Qwen3-8B}"

# Mooncake
export MOONCAKE_CONFIG_PATH="${BASE_DIR}/config/mooncake_config_pd.json"
export MC_STORE_CLIENT_METRIC="${MC_STORE_CLIENT_METRIC:-1}"
export MC_STORE_CLIENT_METRIC_INTERVAL="${MC_STORE_CLIENT_METRIC_INTERVAL:-5}"
export MC_TE_METRIC="${MC_TE_METRIC:-1}"
export MC_ENABLE_DEST_DEVICE_AFFINITY="${MC_ENABLE_DEST_DEVICE_AFFINITY:-1}"
export MC_WORKERS_PER_CTX="${MC_WORKERS_PER_CTX:-4}"
export MC_SLICE_SIZE="${MC_SLICE_SIZE:-524288}"

# NCCL
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-300}"

# vLLM
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
export VLLM_RPC_TIMEOUT="${VLLM_RPC_TIMEOUT:-600000}"
export VLLM_LOG_STATS_INTERVAL="${VLLM_LOG_STATS_INTERVAL:-1}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-42}"

# Ports (defaults, override per-instance)
export PREFILL_PORT="${PREFILL_PORT:-8000}"
export DECODE_PORT="${DECODE_PORT:-8001}"

echo "=== PD Test Environment (Qwen3-8B + Mooncake Store) ==="
echo "  Model:           ${MODEL}"
echo "  MOONCAKE_CONFIG: ${MOONCAKE_CONFIG_PATH}"
echo "  Prefill port:    ${PREFILL_PORT}"
echo "  Decode port:     ${DECODE_PORT}"
echo "  CUDA_HOME:       ${CUDA_HOME}"
echo "========================================================"
