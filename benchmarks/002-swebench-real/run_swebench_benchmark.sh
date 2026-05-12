#!/usr/bin/env bash
# SWE-bench real dataset benchmark: Two vLLM instances with round-robin routing.
#
# Uses codex_swebenchpro traces (real agentic coding sessions) instead of
# synthetic data. Tests Mooncake Store cache benefit with realistic workloads.
#
# Run A (baseline): Two instances with prefix caching only
# Run B (mooncake): Two instances sharing Mooncake Store pool (RDMA)
set -euo pipefail

BASE_DIR="/home/lychee/mycode/vllm_mooncake"
BENCH_DIR="${BASE_DIR}/benchmarks/002-swebench-real"
DATA_DIR="${BENCH_DIR}/data"

MODEL="/mnt/afs/models/Qwen/Qwen3-8B"
BLOCK_SIZE=64
MAX_MODEL_LEN=40960
TP=1
GPU_UTIL=0.90

PORT_A=8192
PORT_B=8193
PROXY_PORT=8190
GPU_A=0
GPU_B=1

MOONCAKE_CONFIG="${BASE_DIR}/config/mooncake_config.json"
MOONCAKE_MASTER_PORT=50051
METADATA_PORT=9090

MULTI_TURN_BENCH="${BASE_DIR}/vllm/benchmarks/multi_turn/benchmark_serving_multi_turn.py"

# Benchmark parameters
NUM_CLIENTS=10
MAX_ACTIVE_CONV=10
LIMIT_MIN_TOKENS=256
LIMIT_MAX_TOKENS=512
REQUEST_TIMEOUT=300

DATASET="${DATA_DIR}/swebench_40k_50trials.json"

# Bypass proxy for localhost
export no_proxy="${no_proxy:-},127.0.0.1,localhost"
export NO_PROXY="${NO_PROXY:-},127.0.0.1,localhost"

mkdir -p "${DATA_DIR}"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

wait_for_server() {
    local port=$1 timeout=${2:-600}
    log "Waiting for server on port ${port}..."
    for i in $(seq 1 "$timeout"); do
        if curl --noproxy '*' -sf "http://127.0.0.1:${port}/health" > /dev/null 2>&1; then
            log "Server ready on port ${port} (took ${i}s)"
            return 0
        fi
        sleep 1
    done
    log "ERROR: Server on port ${port} did not start within ${timeout}s" >&2
    return 1
}

kill_server() {
    local port=$1
    log "Stopping server on port ${port}..."
    local pids=$(lsof -ti :${port} 2>/dev/null || true)
    if [[ -n "$pids" ]]; then
        for pid in $pids; do
            kill -TERM "$pid" 2>/dev/null || true
        done
        sleep 3
        pids=$(lsof -ti :${port} 2>/dev/null || true)
        if [[ -n "$pids" ]]; then
            for pid in $pids; do
                kill -KILL "$pid" 2>/dev/null || true
            done
        fi
    fi
    sleep 2
}

kill_all() {
    kill_server "${PORT_A}"
    kill_server "${PORT_B}"
    kill_server "${PROXY_PORT}"
}

clean_gpu() {
    local gpu=$1
    log "Cleaning GPU ${gpu}..."
    local pids=$(nvidia-smi -i "${gpu}" --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)
    if [[ -n "$pids" ]]; then
        for pid in $pids; do
            kill -KILL "$pid" 2>/dev/null || true
        done
        sleep 2
    fi
}

# Common server args
SERVER_COMMON=(
    --model "${MODEL}"
    --trust-remote-code
    --block-size "${BLOCK_SIZE}"
    --max-model-len "${MAX_MODEL_LEN}"
    --gpu-memory-utilization "${GPU_UTIL}"
    --enable-prefix-caching
    --enable-chunked-prefill
    --disable-hybrid-kv-cache-manager
    --no-enable-log-requests
    --disable-uvicorn-access-log
    -tp "${TP}"
)

MC_EXTRA=(
    --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"load_async":true}}'
)

# ── Dataset check ──────────────────────────────────────────────────────────────
if [[ ! -f "$DATASET" ]]; then
    log "ERROR: Dataset not found: ${DATASET}" >&2
    log "Run: python3 ${BENCH_DIR}/prepare_swebench_dataset.py --output ${DATASET}" >&2
    exit 1
fi
log "Using dataset: ${DATASET}"

# ── Start round-robin proxy ───────────────────────────────────────────────────
start_proxy() {
    log "Starting round-robin proxy on port ${PROXY_PORT}..."
    python3 "${BASE_DIR}/benchmarks/001-mooncake-store-repro/round_robin_proxy.py" \
        --port "${PROXY_PORT}" \
        --backends "127.0.0.1:${PORT_A},127.0.0.1:${PORT_B}" &
    sleep 2
    if curl --noproxy '*' -sf "http://127.0.0.1:${PROXY_PORT}/proxy_stats" > /dev/null 2>&1; then
        log "Proxy ready on port ${PROXY_PORT}"
    else
        log "ERROR: Proxy failed to start" >&2
        return 1
    fi
}

# ── Run benchmark through proxy ───────────────────────────────────────────────
run_bench() {
    local label=$1
    local stats_file="${DATA_DIR}/${label}_stats.json"
    local log_file="${DATA_DIR}/${label}.log"

    log "Running benchmark: ${label}..."
    python3 "${MULTI_TURN_BENCH}" \
        --input-file "${DATASET}" \
        --model "${MODEL}" \
        --url "http://127.0.0.1:${PROXY_PORT}" \
        --num-clients "${NUM_CLIENTS}" \
        --max-active-conversations "${MAX_ACTIVE_CONV}" \
        --limit-min-tokens "${LIMIT_MIN_TOKENS}" \
        --limit-max-tokens "${LIMIT_MAX_TOKENS}" \
        --request-timeout-sec "${REQUEST_TIMEOUT}" \
        --stats-json-output "${stats_file}" \
        2>&1 | tee "${log_file}" || true

    log "Benchmark ${label} complete. Stats: ${stats_file}"
}

# ══════════════════════════════════════════════════════════════════════════════
#  RUN A: Two instances, prefix caching only (no Mooncake Store)
# ══════════════════════════════════════════════════════════════════════════════
run_a() {
    log "============================================"
    log "  Run A: Baseline (prefix cache only)"
    log "============================================"

    kill_all
    clean_gpu "${GPU_A}" || true
    clean_gpu "${GPU_B}" || true
    sleep 3

    # Instance A
    log "Starting Instance A (GPU ${GPU_A}, port ${PORT_A})..."
    PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES="${GPU_A}" \
        env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
        vllm serve "${SERVER_COMMON[@]}" --port "${PORT_A}" \
        > "${DATA_DIR}/baseline_inst0.log" 2>&1 &

    # Instance B
    log "Starting Instance B (GPU ${GPU_B}, port ${PORT_B})..."
    PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES="${GPU_B}" \
        env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
        vllm serve "${SERVER_COMMON[@]}" --port "${PORT_B}" \
        > "${DATA_DIR}/baseline_inst1.log" 2>&1 &

    wait_for_server "${PORT_A}" 600 && wait_for_server "${PORT_B}" 600 || {
        log "ERROR: Servers failed to start" >&2
        kill_all
        return 1
    }

    start_proxy || { kill_all; return 1; }

    run_bench "baseline_2inst"

    kill_all
    clean_gpu "${GPU_A}" || true
    clean_gpu "${GPU_B}" || true
    log "Run A complete."
}

# ══════════════════════════════════════════════════════════════════════════════
#  RUN B: Two instances, Mooncake Store shared pool (RDMA)
# ══════════════════════════════════════════════════════════════════════════════
run_b() {
    log "============================================"
    log "  Run B: Mooncake Store (RDMA)"
    log "============================================"

    kill_all
    clean_gpu "${GPU_A}" || true
    clean_gpu "${GPU_B}" || true
    sleep 3

    # Ensure Mooncake master is running
    if ! lsof -ti :${MOONCAKE_MASTER_PORT} > /dev/null 2>&1; then
        log "Starting Mooncake master..."
        bash "${BASE_DIR}/vllm/scripts/mooncake/start_mooncake_master.sh" --bg
        sleep 3
    fi
    if ! lsof -ti :${METADATA_PORT} > /dev/null 2>&1; then
        log "Starting metadata server on port ${METADATA_PORT}..."
        python3 "${BASE_DIR}/.venv/lib/python3.12/site-packages/mooncake/http_metadata_server.py" \
            --port "${METADATA_PORT}" --host 0.0.0.0 > /dev/null 2>&1 &
        sleep 2
    fi

    # Setup Mooncake env
    source "${BASE_DIR}/vllm/scripts/mooncake/setup_vllm_env.sh" --cpu-mem-size 80

    # Instance A
    log "Starting Instance A with Mooncake (GPU ${GPU_A}, port ${PORT_A})..."
    PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES="${GPU_A}" \
        env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
        vllm serve "${SERVER_COMMON[@]}" --port "${PORT_A}" \
        "${MC_EXTRA[@]}" \
        > "${DATA_DIR}/mooncake_inst0.log" 2>&1 &

    # Instance B
    log "Starting Instance B with Mooncake (GPU ${GPU_B}, port ${PORT_B})..."
    PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES="${GPU_B}" \
        env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
        vllm serve "${SERVER_COMMON[@]}" --port "${PORT_B}" \
        "${MC_EXTRA[@]}" \
        > "${DATA_DIR}/mooncake_inst1.log" 2>&1 &

    wait_for_server "${PORT_A}" 600 && wait_for_server "${PORT_B}" 600 || {
        log "ERROR: Mooncake servers failed to start" >&2
        kill_all
        return 1
    }

    start_proxy || { kill_all; return 1; }

    run_bench "mooncake_2inst"

    kill_all
    clean_gpu "${GPU_A}" || true
    clean_gpu "${GPU_B}" || true
    log "Run B complete."
}

# ── Main ──────────────────────────────────────────────────────────────────────
source "${BASE_DIR}/.venv/bin/activate"
source "${BASE_DIR}/scripts/setup_env.sh" > /dev/null 2>&1 || true

log "SWE-bench Real Dataset Benchmark"
log "  Model: ${MODEL}"
log "  max_model_len: ${MAX_MODEL_LEN}"
log "  Instance A: GPU ${GPU_A}, port ${PORT_A}"
log "  Instance B: GPU ${GPU_B}, port ${PORT_B}"
log "  Proxy: port ${PROXY_PORT}"
log "  Dataset: ${DATASET}"
log ""

# Accept run_a, run_b, or both as arguments
RUN="${1:-both}"
case "$RUN" in
    a|baseline)  run_a ;;
    b|mooncake)  run_b ;;
    both)        run_a; run_b ;;
    *)           log "Usage: $0 [a|b|both]"; exit 1 ;;
esac

log "All experiments complete."
log "Results in ${DATA_DIR}/"
log "Run analysis: python3 ${BENCH_DIR}/analyze_swebench_results.py"
