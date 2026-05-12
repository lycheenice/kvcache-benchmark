#!/usr/bin/env bash
# 003 PD Disaggregation Benchmark: 4 runs comparing multi-instance vs PD.
#
# Run A: 4 standalone instances, prefix cache only (baseline)
# Run B: 4 standalone instances, MooncakeStoreConnector kv_both
# Run C: PD 1P+1D, MooncakeStoreConnector
# Run D: PD 2P+2D, MooncakeStoreConnector
#
# All runs: 30 concurrent conversations, SWE-bench real dataset.
set -euo pipefail

BASE_DIR="/home/lychee/mycode/vllm_mooncake"
BENCH_DIR="${BASE_DIR}/benchmarks/003-pd-disagg"
DATA_DIR="${BENCH_DIR}/data"

MODEL="/mnt/afs/models/Qwen/Qwen3-8B"
BLOCK_SIZE=64
MAX_MODEL_LEN=40960
TP=1
GPU_UTIL=0.90

# Instance ports
PORT_0=8192
PORT_1=8193
PORT_2=8194
PORT_3=8195
PROXY_PORT=8190
GPUS=(0 1 2 3)

MOONCAKE_CONFIG="${BASE_DIR}/config/mooncake_config.json"
MOONCAKE_MASTER_PORT=50051
METADATA_PORT=9090

MULTI_TURN_BENCH="${BASE_DIR}/vllm/benchmarks/multi_turn/benchmark_serving_multi_turn.py"

# Benchmark parameters
NUM_CLIENTS=30
MAX_ACTIVE_CONV=30
LIMIT_MIN_TOKENS=256
LIMIT_MAX_TOKENS=512
REQUEST_TIMEOUT=600

DATASET="${BASE_DIR}/benchmarks/002-swebench-real/data/swebench_40k_50trials.json"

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
    kill_server "${PORT_0}"
    kill_server "${PORT_1}"
    kill_server "${PORT_2}"
    kill_server "${PORT_3}"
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

clean_all_gpus() {
    for gpu in "${GPUS[@]}"; do
        clean_gpu "${gpu}" || true
    done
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

MC_EXTRA_BOTH=(
    --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"load_async":true}}'
)

MC_EXTRA_CONSUMER=(
    --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"load_async":true}}'
)

# ── Dataset check ──────────────────────────────────────────────────────────────
if [[ ! -f "$DATASET" ]]; then
    log "ERROR: Dataset not found: ${DATASET}" >&2
    exit 1
fi
log "Using dataset: ${DATASET}"

# ── Start round-robin proxy (for runs A, B) ───────────────────────────────────
start_rr_proxy() {
    log "Starting round-robin proxy on port ${PROXY_PORT}..."
    python3 "${BASE_DIR}/benchmarks/001-mooncake-store-repro/round_robin_proxy.py" \
        --port "${PROXY_PORT}" \
        --backends "127.0.0.1:${PORT_0},127.0.0.1:${PORT_1},127.0.0.1:${PORT_2},127.0.0.1:${PORT_3}" &
    sleep 2
    if curl --noproxy '*' -sf "http://127.0.0.1:${PROXY_PORT}/proxy_stats" > /dev/null 2>&1; then
        log "Round-robin proxy ready on port ${PROXY_PORT}"
    else
        log "ERROR: Round-robin proxy failed to start" >&2
        return 1
    fi
}

# ── Start PD proxy (for runs C, D) ────────────────────────────────────────────
start_pd_proxy() {
    local prefill_urls=$1
    local decode_urls=$2
    log "Starting PD proxy on port ${PROXY_PORT}..."
    log "  Prefill: ${prefill_urls}"
    log "  Decode:  ${decode_urls}"
    python3 "${BENCH_DIR}/pd_lb_proxy.py" \
        --port "${PROXY_PORT}" \
        --prefill-urls "${prefill_urls}" \
        --decode-urls "${decode_urls}" &
    sleep 2
    if curl --noproxy '*' -sf "http://127.0.0.1:${PROXY_PORT}/health" > /dev/null 2>&1; then
        log "PD proxy ready on port ${PROXY_PORT}"
    else
        log "ERROR: PD proxy failed to start" >&2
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

# ── Ensure Mooncake infrastructure ────────────────────────────────────────────
ensure_mooncake() {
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
    source "${BASE_DIR}/vllm/scripts/mooncake/setup_vllm_env.sh" --cpu-mem-size 80
}

# ══════════════════════════════════════════════════════════════════════════════
#  RUN A: 4 standalone instances, prefix cache only (baseline)
# ══════════════════════════════════════════════════════════════════════════════
run_a() {
    log "============================================"
    log "  Run A: Baseline 4-inst (prefix cache)"
    log "============================================"

    kill_all; clean_all_gpus; sleep 3

    for i in 0 1 2 3; do
        local port=$((PORT_0 + i))
        local gpu=${GPUS[$i]}
        log "Starting instance ${i} (GPU ${gpu}, port ${port})..."
        PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES="${gpu}" \
            env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
            vllm serve "${SERVER_COMMON[@]}" --port "${port}" \
            > "${DATA_DIR}/baseline_inst${i}.log" 2>&1 &
    done

    for i in 0 1 2 3; do
        wait_for_server $((PORT_0 + i)) 600 || { kill_all; return 1; }
    done

    start_rr_proxy || { kill_all; return 1; }
    run_bench "baseline_4inst"
    kill_all; clean_all_gpus
    log "Run A complete."
}

# ══════════════════════════════════════════════════════════════════════════════
#  RUN B: 4 standalone instances, MooncakeStoreConnector kv_both
# ══════════════════════════════════════════════════════════════════════════════
run_b() {
    log "============================================"
    log "  Run B: Mooncake 4-inst (kv_both)"
    log "============================================"

    kill_all; clean_all_gpus; sleep 3
    ensure_mooncake

    for i in 0 1 2 3; do
        local port=$((PORT_0 + i))
        local gpu=${GPUS[$i]}
        log "Starting instance ${i} with Mooncake (GPU ${gpu}, port ${port})..."
        PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES="${gpu}" \
            env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
            vllm serve "${SERVER_COMMON[@]}" --port "${port}" \
            "${MC_EXTRA_BOTH[@]}" \
            > "${DATA_DIR}/mooncake_4inst_inst${i}.log" 2>&1 &
    done

    for i in 0 1 2 3; do
        wait_for_server $((PORT_0 + i)) 600 || { kill_all; return 1; }
    done

    start_rr_proxy || { kill_all; return 1; }
    run_bench "mooncake_4inst"
    kill_all; clean_all_gpus
    log "Run B complete."
}

# ══════════════════════════════════════════════════════════════════════════════
#  RUN C: PD 1P+1D, MooncakeStoreConnector
# ══════════════════════════════════════════════════════════════════════════════
run_c() {
    log "============================================"
    log "  Run C: PD 1P+1D"
    log "============================================"

    kill_all; clean_all_gpus; sleep 3
    ensure_mooncake

    # Prefill instance (GPU 0, port 8192, kv_both)
    log "Starting prefill (GPU 0, port ${PORT_0}, kv_both)..."
    PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES=0 \
        env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
        vllm serve "${SERVER_COMMON[@]}" --port "${PORT_0}" \
        "${MC_EXTRA_BOTH[@]}" \
        > "${DATA_DIR}/pd_1p1d_prefill.log" 2>&1 &

    # Decode instance (GPU 1, port 8193, kv_consumer)
    log "Starting decode (GPU 1, port ${PORT_1}, kv_consumer)..."
    PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES=1 \
        env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
        vllm serve "${SERVER_COMMON[@]}" --port "${PORT_1}" \
        "${MC_EXTRA_CONSUMER[@]}" \
        > "${DATA_DIR}/pd_1p1d_decode.log" 2>&1 &

    wait_for_server "${PORT_0}" 600 && wait_for_server "${PORT_1}" 600 || {
        kill_all; return 1
    }

    start_pd_proxy "http://127.0.0.1:${PORT_0}" "http://127.0.0.1:${PORT_1}" \
        || { kill_all; return 1; }
    run_bench "pd_1p1d"
    kill_all; clean_all_gpus
    log "Run C complete."
}

# ══════════════════════════════════════════════════════════════════════════════
#  RUN D: PD 2P+2D, MooncakeStoreConnector
# ══════════════════════════════════════════════════════════════════════════════
run_d() {
    log "============================================"
    log "  Run D: PD 2P+2D"
    log "============================================"

    kill_all; clean_all_gpus; sleep 3
    ensure_mooncake

    # Prefill 0 (GPU 0, port 8192, kv_both)
    log "Starting prefill 0 (GPU 0, port ${PORT_0}, kv_both)..."
    PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES=0 \
        env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
        vllm serve "${SERVER_COMMON[@]}" --port "${PORT_0}" \
        "${MC_EXTRA_BOTH[@]}" \
        > "${DATA_DIR}/pd_2p2d_prefill0.log" 2>&1 &

    # Prefill 1 (GPU 1, port 8193, kv_both)
    log "Starting prefill 1 (GPU 1, port ${PORT_1}, kv_both)..."
    PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES=1 \
        env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
        vllm serve "${SERVER_COMMON[@]}" --port "${PORT_1}" \
        "${MC_EXTRA_BOTH[@]}" \
        > "${DATA_DIR}/pd_2p2d_prefill1.log" 2>&1 &

    # Decode 0 (GPU 2, port 8194, kv_consumer)
    log "Starting decode 0 (GPU 2, port ${PORT_2}, kv_consumer)..."
    PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES=2 \
        env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
        vllm serve "${SERVER_COMMON[@]}" --port "${PORT_2}" \
        "${MC_EXTRA_CONSUMER[@]}" \
        > "${DATA_DIR}/pd_2p2d_decode0.log" 2>&1 &

    # Decode 1 (GPU 3, port 8195, kv_consumer)
    log "Starting decode 1 (GPU 3, port ${PORT_3}, kv_consumer)..."
    PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES=3 \
        env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
        vllm serve "${SERVER_COMMON[@]}" --port "${PORT_3}" \
        "${MC_EXTRA_CONSUMER[@]}" \
        > "${DATA_DIR}/pd_2p2d_decode1.log" 2>&1 &

    for i in 0 1 2 3; do
        wait_for_server $((PORT_0 + i)) 600 || { kill_all; return 1; }
    done

    start_pd_proxy \
        "http://127.0.0.1:${PORT_0},http://127.0.0.1:${PORT_1}" \
        "http://127.0.0.1:${PORT_2},http://127.0.0.1:${PORT_3}" \
        || { kill_all; return 1; }
    run_bench "pd_2p2d"
    kill_all; clean_all_gpus
    log "Run D complete."
}

# ── Main ──────────────────────────────────────────────────────────────────────
source "${BASE_DIR}/.venv/bin/activate"
source "${BASE_DIR}/scripts/setup_env.sh" > /dev/null 2>&1 || true

log "003 PD Disaggregation Benchmark"
log "  Model: ${MODEL}"
log "  max_model_len: ${MAX_MODEL_LEN}"
log "  Concurrency: ${NUM_CLIENTS} clients, ${MAX_ACTIVE_CONV} active conversations"
log "  Dataset: ${DATASET}"
log ""

RUN="${1:-all}"
case "$RUN" in
    a|baseline)  run_a ;;
    b|mooncake)  run_b ;;
    c|pd1)       run_c ;;
    d|pd2)       run_d ;;
    all)         run_a; run_b; run_c; run_d ;;
    *)           log "Usage: $0 [a|b|c|d|all]"; exit 1 ;;
esac

log "All experiments complete."
log "Results in ${DATA_DIR}/"
log "Run analysis: python3 ${BENCH_DIR}/analyze_pd_results.py"
