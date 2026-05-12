#!/usr/bin/env bash
# Master benchmark orchestration script for Mooncake Store reproduction.
# Runs all experiments, collects results, and generates comparison tables.
#
# Usage:
#   source /home/lychee/mycode/vllm_mooncake/scripts/setup_env.sh
#   bash benchmarks/001-mooncake-store-repro/run_benchmarks.sh [EXPERIMENT...]
#
# Experiments:
#   exp1  - Multi-turn baseline vs Mooncake Store (core comparison)
#   exp2  - Turn scaling study (3, 10, 20, 30 turns)
#   exp3  - Single-turn overhead measurement
#   all   - Run all experiments (default)
set -euo pipefail

# ── Configuration ────────────────────────────────────────────────────────────
BASE_DIR="/home/lychee/mycode/vllm_mooncake"
BENCH_DIR="${BASE_DIR}/benchmarks/001-mooncake-store-repro"
DATA_DIR="${BENCH_DIR}/data"
RESULT_DIR="${BENCH_DIR}/results"
CONFIG_DIR="${BENCH_DIR}/configs"

MODEL="/mnt/afs/models/Qwen/Qwen3-8B"
TOKENIZER="${MODEL}"
PORT=8192
GPU_IDS="6,7"  # Use GPUs 6 and 7 (mostly free)
MAX_MODEL_LEN=32768
BLOCK_SIZE=64
TP=1

# Mooncake config
MOONCAKE_CONFIG="${BASE_DIR}/config/mooncake_config.json"
MOONCAKE_MASTER_PORT=50051

# Multi-turn benchmark script
MULTI_TURN_BENCH="${BASE_DIR}/vllm/benchmarks/multi_turn/benchmark_serving_multi_turn.py"
DATASET_GEN="${BENCH_DIR}/generate_dataset.py"

mkdir -p "${DATA_DIR}" "${RESULT_DIR}" "${CONFIG_DIR}"

# Bypass proxy for localhost connections
export no_proxy="${no_proxy:-},127.0.0.1,localhost"
export NO_PROXY="${NO_PROXY:-},127.0.0.1,localhost"

# ── Helper functions ─────────────────────────────────────────────────────────
log() { echo "[$(date '+%H:%M:%S')] $*"; }

wait_for_server() {
    local port=$1
    local timeout=${2:-300}
    log "Waiting for server on port ${port}..."
    for i in $(seq 1 "$timeout"); do
        if curl --noproxy '*' -sf "http://127.0.0.1:${port}/health" > /dev/null 2>&1; then
            log "Server ready on port ${port} (took ${i}s)"
            return 0
        fi
        sleep 1
    done
    log "ERROR: Server did not start within ${timeout}s" >&2
    return 1
}

kill_server() {
    local port=$1
    log "Stopping server on port ${port}..."
    # Kill by port
    local pids=$(lsof -ti :${port} 2>/dev/null || true)
    if [[ -n "$pids" ]]; then
        for pid in $pids; do
            kill -TERM "$pid" 2>/dev/null || true
        done
        sleep 3
        # Force kill if still running
        pids=$(lsof -ti :${port} 2>/dev/null || true)
        if [[ -n "$pids" ]]; then
            for pid in $pids; do
                kill -KILL "$pid" 2>/dev/null || true
            done
        fi
    fi
    # Also kill any vllm process on the specified GPUs
    pkill -f "vllm serve.*--port ${port}" 2>/dev/null || true
    sleep 2
}

start_mooncake_master() {
    log "Starting Mooncake Store master..."
    # Check if master is already running
    if lsof -ti :${MOONCAKE_MASTER_PORT} > /dev/null 2>&1; then
        log "Mooncake master already running on port ${MOONCAKE_MASTER_PORT}"
        return 0
    fi
    bash "${BASE_DIR}/vllm/scripts/mooncake/start_mooncake_master.sh" --bg
    sleep 3
    if lsof -ti :${MOONCAKE_MASTER_PORT} > /dev/null 2>&1; then
        log "Mooncake master started on port ${MOONCAKE_MASTER_PORT}"
    else
        log "ERROR: Mooncake master failed to start" >&2
        return 1
    fi
}

stop_mooncake_master() {
    log "Stopping Mooncake Store master..."
    bash "${BASE_DIR}/vllm/scripts/mooncake/start_mooncake_master.sh" --stop 2>/dev/null || true
}

# Common server args
SERVER_COMMON=(
    --model "${MODEL}"
    --port "${PORT}"
    --trust-remote-code
    --block-size "${BLOCK_SIZE}"
    --max-model-len "${MAX_MODEL_LEN}"
    --gpu-memory-utilization 0.90
    --enable-prefix-caching
    --enable-chunked-prefill
    --disable-hybrid-kv-cache-manager
    --no-enable-log-requests
    --disable-uvicorn-access-log
    -tp "${TP}"
)

# Mooncake Store specific args
MC_SETUP_ARGS=(
    --cpu-mem-size 80  # 80 GB per rank CPU memory for store
)

MC_SERVER_EXTRA=(
    --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"load_async":true}}'
)

# ── Experiment 1: Multi-turn Baseline vs Mooncake Store ──────────────────────
run_exp1() {
    log "============================================"
    log "  Experiment 1: Multi-turn Baseline vs Mooncake Store"
    log "============================================"

    local NUM_CONVS=50
    local NUM_TURNS=30
    local GLOBAL_PREFIX=4096
    local PER_TURN_INPUT=1024
    local PER_TURN_OUTPUT=256
    local CONCURRENCY=16

    # Generate dataset
    local DATASET="${DATA_DIR}/exp1_dataset_${NUM_CONVS}conv_${NUM_TURNS}turns.json"
    if [[ ! -f "$DATASET" ]]; then
        log "Generating multi-turn dataset..."
        python3 "${DATASET_GEN}" \
            --tokenizer "${TOKENIZER}" \
            --num-conversations "${NUM_CONVS}" \
            --num-turns "${NUM_TURNS}" \
            --global-prefix-tokens "${GLOBAL_PREFIX}" \
            --per-turn-input-tokens "${PER_TURN_INPUT}" \
            --per-turn-output-tokens "${PER_TURN_OUTPUT}" \
            --output "${DATASET}"
    else
        log "Reusing existing dataset: ${DATASET}"
    fi

    # ── Run A: Baseline (prefix caching only) ──
    local LOG_A="${DATA_DIR}/exp1_baseline.log"
    local STATS_A="${DATA_DIR}/exp1_baseline_stats.json"

    log "Running Exp1-A: Baseline (prefix caching only)..."
    kill_server "${PORT}"
    sleep 2

    PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
        vllm serve "${SERVER_COMMON[@]}" \
        > "${LOG_A}" 2>&1 &
    local SERVER_PID=$!

    if wait_for_server "${PORT}" 600; then
        python3 "${MULTI_TURN_BENCH}" \
            --input-file "${DATASET}" \
            --model "${MODEL}" \
            --trust-remote-code \
            --url "http://127.0.0.1:${PORT}" \
            --num-clients "${NUM_CONVS}" \
            --max-active-conversations "${CONCURRENCY}" \
            --limit-min-tokens "${PER_TURN_OUTPUT}" \
            --limit-max-tokens "${PER_TURN_OUTPUT}" \
            --stats-json-output "${STATS_A}" \
            2>&1 | tee -a "${LOG_A}" || true
    else
        log "ERROR: Baseline server failed to start" >&2
        echo '{"status": "failed", "config_name": "baseline"}' > "${STATS_A}"
    fi

    kill_server "${PORT}"
    sleep 5

    # ── Run B: Mooncake Store ──
    local LOG_B="${DATA_DIR}/exp1_mooncake.log"
    local STATS_B="${DATA_DIR}/exp1_mooncake_stats.json"

    log "Running Exp1-B: Mooncake Store..."
    start_mooncake_master
    kill_server "${PORT}"
    sleep 2

    # Setup Mooncake env
    source "${BASE_DIR}/vllm/scripts/mooncake/setup_vllm_env.sh" "${MC_SETUP_ARGS[@]}"

    PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
        vllm serve "${SERVER_COMMON[@]}" \
        "${MC_SERVER_EXTRA[@]}" \
        > "${LOG_B}" 2>&1 &
    SERVER_PID=$!

    if wait_for_server "${PORT}" 600; then
        python3 "${MULTI_TURN_BENCH}" \
            --input-file "${DATASET}" \
            --model "${MODEL}" \
            --trust-remote-code \
            --url "http://127.0.0.1:${PORT}" \
            --num-clients "${NUM_CONVS}" \
            --max-active-conversations "${CONCURRENCY}" \
            --limit-min-tokens "${PER_TURN_OUTPUT}" \
            --limit-max-tokens "${PER_TURN_OUTPUT}" \
            --stats-json-output "${STATS_B}" \
            2>&1 | tee -a "${LOG_B}" || true
    else
        log "ERROR: Mooncake server failed to start" >&2
        echo '{"status": "failed", "config_name": "mooncake"}' > "${STATS_B}"
    fi

    kill_server "${PORT}"
    log "Experiment 1 complete."
}

# ── Experiment 2: Turn Scaling Study ────────────────────────────────────────
run_exp2() {
    log "============================================"
    log "  Experiment 2: Turn Scaling Study"
    log "============================================"

    local NUM_CONVS=30
    local GLOBAL_PREFIX=4096
    local PER_TURN_INPUT=1024
    local PER_TURN_OUTPUT=256
    local CONCURRENCY=10

    start_mooncake_master

    for NUM_TURNS in 3 10 20 30; do
        local DATASET="${DATA_DIR}/exp2_dataset_${NUM_CONVS}conv_${NUM_TURNS}turns.json"
        local LOG_FILE="${DATA_DIR}/exp2_mooncake_${NUM_TURNS}turns.log"
        local STATS_FILE="${DATA_DIR}/exp2_mooncake_${NUM_TURNS}turns_stats.json"

        if [[ -f "$STATS_FILE" ]]; then
            log "Skipping ${NUM_TURNS} turns - results already exist"
            continue
        fi

        # Generate dataset
        if [[ ! -f "$DATASET" ]]; then
            log "Generating dataset for ${NUM_TURNS} turns..."
            python3 "${DATASET_GEN}" \
                --tokenizer "${TOKENIZER}" \
                --num-conversations "${NUM_CONVS}" \
                --num-turns "${NUM_TURNS}" \
                --global-prefix-tokens "${GLOBAL_PREFIX}" \
                --per-turn-input-tokens "${PER_TURN_INPUT}" \
                --per-turn-output-tokens "${PER_TURN_OUTPUT}" \
                --output "${DATASET}"
        fi

        # Run with Mooncake Store
        log "Running Exp2: Mooncake Store with ${NUM_TURNS} turns..."
        kill_server "${PORT}"
        sleep 2

        source "${BASE_DIR}/vllm/scripts/mooncake/setup_vllm_env.sh" "${MC_SETUP_ARGS[@]}"

        PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
            vllm serve "${SERVER_COMMON[@]}" \
            "${MC_SERVER_EXTRA[@]}" \
            > "${LOG_FILE}" 2>&1 &
        local SERVER_PID=$!

        if wait_for_server "${PORT}" 600; then
            python3 "${MULTI_TURN_BENCH}" \
                --input-file "${DATASET}" \
                --model "${MODEL}" \
                --trust-remote-code \
                --url "http://127.0.0.1:${PORT}" \
                --num-clients "${NUM_CONVS}" \
                --max-active-conversations "${CONCURRENCY}" \
                --limit-min-tokens "${PER_TURN_OUTPUT}" \
                --limit-max-tokens "${PER_TURN_OUTPUT}" \
                --stats-json-output "${STATS_FILE}" \
                2>&1 | tee -a "${LOG_FILE}" || true
        else
            log "ERROR: Server failed for ${NUM_TURNS} turns" >&2
            echo "{\"status\": \"failed\", \"config_name\": \"mooncake_${NUM_TURNS}turns\"}" > "${STATS_FILE}"
        fi

        kill_server "${PORT}"
        sleep 5
    done

    log "Experiment 2 complete."
}

# ── Experiment 3: Single-turn Overhead ──────────────────────────────────────
run_exp3() {
    log "============================================"
    log "  Experiment 3: Single-turn Overhead Measurement"
    log "============================================"

    local INPUT_LEN=8192
    local OUTPUT_LEN=256
    local NUM_PROMPTS=200
    local REQUEST_RATE=2

    # ── Run A: Baseline ──
    local LOG_A="${DATA_DIR}/exp3_baseline.log"
    local STATS_A="${DATA_DIR}/exp3_baseline_stats.json"

    log "Running Exp3-A: Baseline single-turn..."
    kill_server "${PORT}"
    sleep 2

    PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
        vllm serve "${SERVER_COMMON[@]}" \
        > "${LOG_A}" 2>&1 &

    if wait_for_server "${PORT}" 600; then
        vllm bench serve \
            --backend openai \
            --model "${MODEL}" \
            --trust-remote-code \
            --base-url "http://127.0.0.1:${PORT}" \
            --dataset-name random \
            --random-input-len "${INPUT_LEN}" \
            --random-output-len "${OUTPUT_LEN}" \
            --num-prompts "${NUM_PROMPTS}" \
            --request-rate "${REQUEST_RATE}" \
            --save-result \
            --result-dir "${DATA_DIR}" \
            --result-filename "exp3_baseline_bench.json" \
            2>&1 | tee -a "${LOG_A}" || true
    else
        log "ERROR: Baseline server failed to start" >&2
    fi

    kill_server "${PORT}"
    sleep 5

    # ── Run B: Mooncake Store ──
    local LOG_B="${DATA_DIR}/exp3_mooncake.log"
    local STATS_B="${DATA_DIR}/exp3_mooncake_stats.json"

    log "Running Exp3-B: Mooncake Store single-turn..."
    start_mooncake_master
    kill_server "${PORT}"
    sleep 2

    source "${BASE_DIR}/vllm/scripts/mooncake/setup_vllm_env.sh" "${MC_SETUP_ARGS[@]}"

    PYTHONHASHSEED=42 CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
        vllm serve "${SERVER_COMMON[@]}" \
        "${MC_SERVER_EXTRA[@]}" \
        > "${LOG_B}" 2>&1 &

    if wait_for_server "${PORT}" 600; then
        vllm bench serve \
            --backend openai \
            --model "${MODEL}" \
            --trust-remote-code \
            --base-url "http://127.0.0.1:${PORT}" \
            --dataset-name random \
            --random-input-len "${INPUT_LEN}" \
            --random-output-len "${OUTPUT_LEN}" \
            --num-prompts "${NUM_PROMPTS}" \
            --request-rate "${REQUEST_RATE}" \
            --save-result \
            --result-dir "${DATA_DIR}" \
            --result-filename "exp3_mooncake_bench.json" \
            2>&1 | tee -a "${LOG_B}" || true
    else
        log "ERROR: Mooncake server failed to start" >&2
    fi

    kill_server "${PORT}"
    log "Experiment 3 complete."
}

# ── Main ─────────────────────────────────────────────────────────────────────
EXPERIMENTS="${*:-all}"

log "Mooncake Store Reproduction Benchmark Suite"
log "  Model: ${MODEL}"
log "  GPUs: ${GPU_IDS} (TP=${TP})"
log "  Max model len: ${MAX_MODEL_LEN}"
log "  Experiments: ${EXPERIMENTS}"
log ""

# Activate environment
source "${BASE_DIR}/.venv/bin/activate"
source "${BASE_DIR}/scripts/setup_env.sh" > /dev/null 2>&1 || true

case "${EXPERIMENTS}" in
    exp1)   run_exp1 ;;
    exp2)   run_exp2 ;;
    exp3)   run_exp3 ;;
    all)    run_exp1; run_exp2; run_exp3 ;;
    *)      log "Unknown experiment: ${EXPERIMENTS}"; exit 1 ;;
esac

# Cleanup
log "Cleaning up..."
kill_server "${PORT}" 2>/dev/null || true

log "All experiments complete. Results in ${DATA_DIR}/"
log "Run analysis: python3 ${BENCH_DIR}/analyze_results.py"
