#!/usr/bin/env bash
# Environment setup for Mooncake Store reproduction on this machine.
# Source this file before running any benchmark scripts:
#   source /home/lychee/mycode/vllm_mooncake/scripts/setup_env.sh

if [[ -z "${BASH_VERSION:-}" ]]; then
  echo "setup_env.sh must be sourced from bash" >&2
  return 1 2>/dev/null || exit 1
fi

BASE_DIR="/home/lychee/mycode/vllm_mooncake"
VENV_DIR="${BASE_DIR}/.venv"
VLLM_REPO="${BASE_DIR}/vllm"
MOONCAKE_REPO="${BASE_DIR}/Mooncake"
ARTIFACTS_DIR="${VLLM_REPO}/scripts/mooncake/artifacts"
CONFIG_DIR="${BASE_DIR}/config"

# Activate venv
source "${VENV_DIR}/bin/activate"

# CUDA
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
prepend_path() {
  local var_name=$1
  local value=$2
  local current_value="${!var_name:-}"
  case ":${current_value}:" in
    *":${value}:"*) ;;
    *) export "${var_name}=${value}${current_value:+:${current_value}}" ;;
  esac
}
prepend_path PATH "${CUDA_HOME}/bin"
prepend_path LD_LIBRARY_PATH "${CUDA_HOME}/lib64"

# vLLM / Mooncake paths
export VLLM_REPO="${VLLM_REPO}"
export VLLM_BENCH_REPO="${VLLM_REPO}"

# Model & serving
export HF_HOME="${HF_HOME:-${BASE_DIR}/hf-models}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-false}"
export MODEL="${MODEL:-nvidia/Kimi-K2.5-NVFP4}"
export PORT="${PORT:-8000}"

# Mooncake config
export MOONCAKE_CONFIG_PATH="${CONFIG_DIR}/mooncake_config.json"

# Router
export ROUTER_PORT="${ROUTER_PORT:-8100}"
export PROMETHEUS_PORT="${PROMETHEUS_PORT:-29000}"

echo "=== Mooncake Store Reproduction Environment ==="
echo "  Python:          $(which python) ($(python --version 2>&1))"
echo "  vLLM version:    $(python -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo 'not found')"
echo "  Mooncake:        $(python -c 'import mooncake; print("OK")' 2>/dev/null || echo 'not found')"
echo "  VLLM_REPO:       ${VLLM_REPO}"
echo "  MOONCAKE_CONFIG: ${MOONCAKE_CONFIG_PATH}"
echo "  CUDA_HOME:       ${CUDA_HOME}"
echo "  MODEL:           ${MODEL}"
echo "  GPU:"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1
echo "================================================"
