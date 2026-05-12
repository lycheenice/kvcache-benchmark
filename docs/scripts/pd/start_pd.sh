#!/usr/bin/env bash
# All-in-one launcher for PD disaggregation testing.
# Starts Mooncake Master + prefill/decode instances with health checks.
#
# Usage:
#   bash start_pd.sh [scenario]
#
# Scenarios:
#   pd2    - Prefill (GPU 0) + Decode (GPU 1), 2 GPUs  [default]
#   multi2 - Two "both" instances (GPU 0, GPU 1), 2 GPUs
#   multi3 - Three "both" instances (GPU 0, 1, 2), 3 GPUs
#   pd3    - Prefill (GPU 0) + Decode DP2 (GPU 1,2), 3 GPUs
#
# After startup, test with:
#   python test_kv_share.py
#   python simple_proxy.py --port 9000 &
#   python test_pd_disagg.py

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

SCENARIO="${1:-pd2}"

LOG_DIR="/tmp/vllm_pd_logs"
mkdir -p "${LOG_DIR}"

PIDS=()

cleanup() {
    echo ""
    echo "Stopping all processes..."
    for pid in "${PIDS[@]}"; do
        kill "${pid}" 2>/dev/null || true
    done
    wait 2>/dev/null || true
    echo "All stopped."
}
trap cleanup EXIT INT TERM

wait_for_ready() {
    local port=$1 name=$2
    local max_wait=600
    local elapsed=0
    echo -n "  Waiting for ${name} on port ${port}..."
    while ! curl -sf "http://localhost:${port}/health" > /dev/null 2>&1; do
        sleep 3
        elapsed=$((elapsed + 3))
        if ((elapsed >= max_wait)); then
            echo " TIMEOUT after ${max_wait}s"
            echo "  Check log: ${LOG_DIR}/${name}.log"
            exit 1
        fi
        echo -n "."
    done
    echo " OK"
}

echo "=== PD Test Launcher ==="
echo "  Scenario: ${SCENARIO}"
echo "  Log dir:  ${LOG_DIR}"
echo ""

# Step 1: Start Mooncake Master
echo "[1/3] Starting Mooncake Store master..."
bash "${SCRIPT_DIR}/start_master.sh"
echo ""

# Step 2: Start instances based on scenario
echo "[2/3] Starting vLLM instances..."

case "${SCENARIO}" in
  pd2)
    echo "  Scenario: Prefill (GPU 0, port ${PREFILL_PORT}) + Decode (GPU 1, port ${DECODE_PORT})"

    GPU_ID=0 PREFILL_PORT="${PREFILL_PORT}" \
      bash "${SCRIPT_DIR}/start_prefill.sh" > "${LOG_DIR}/prefill.log" 2>&1 &
    PIDS+=($!)

    GPU_ID=1 DECODE_PORT="${DECODE_PORT}" \
      bash "${SCRIPT_DIR}/start_decode.sh" > "${LOG_DIR}/decode.log" 2>&1 &
    PIDS+=($!)
    ;;

  multi2)
    echo "  Scenario: Instance A (GPU 0, port 8000) + Instance B (GPU 1, port 8001)"

    GPU_ID=0 PORT=8000 INSTANCE_ID=0 \
      bash "${SCRIPT_DIR}/start_both.sh" > "${LOG_DIR}/instance_0.log" 2>&1 &
    PIDS+=($!)

    GPU_ID=1 PORT=8001 INSTANCE_ID=1 \
      bash "${SCRIPT_DIR}/start_both.sh" > "${LOG_DIR}/instance_1.log" 2>&1 &
    PIDS+=($!)
    ;;

  multi3)
    echo "  Scenario: Three instances (GPU 0/1/2, ports 8000/8001/8002)"

    for i in 0 1 2; do
      GPU_ID=$i PORT=$((8000 + i)) INSTANCE_ID=$i \
        bash "${SCRIPT_DIR}/start_both.sh" > "${LOG_DIR}/instance_${i}.log" 2>&1 &
      PIDS+=($!)
    done
    ;;

  pd3)
    echo "  Scenario: Prefill (GPU 0, port 8000) + Decode DP2 (GPU 1,2, port 8001)"
    echo "  NOTE: DP2 decode requires additional flags not yet in start_decode.sh"
    echo "  Falling back to pd2 scenario."
    echo ""

    GPU_ID=0 PREFILL_PORT=8000 \
      bash "${SCRIPT_DIR}/start_prefill.sh" > "${LOG_DIR}/prefill.log" 2>&1 &
    PIDS+=($!)

    GPU_ID=1 DECODE_PORT=8001 \
      bash "${SCRIPT_DIR}/start_decode.sh" > "${LOG_DIR}/decode.log" 2>&1 &
    PIDS+=($!)
    ;;

  *)
    echo "Unknown scenario: ${SCENARIO}"
    echo "Usage: $0 [pd2|multi2|multi3|pd3]"
    exit 1
    ;;
esac

echo "  PIDs: ${PIDS[*]}"
echo ""

# Step 3: Wait for readiness
echo "[3/3] Waiting for instances to be ready..."
case "${SCENARIO}" in
  pd2|pd3)
    wait_for_ready "${PREFILL_PORT}" "prefill"
    wait_for_ready "${DECODE_PORT}" "decode"
    ;;
  multi2)
    wait_for_ready 8000 "instance_0"
    wait_for_ready 8001 "instance_1"
    ;;
  multi3)
    for i in 0 1 2; do
      wait_for_ready $((8000 + i)) "instance_${i}"
    done
    ;;
esac

echo ""
echo "=== All instances ready! ==="
echo ""

case "${SCENARIO}" in
  pd2|pd3)
    echo "PD Disaggregation:"
    echo "  Prefill: http://localhost:${PREFILL_PORT}"
    echo "  Decode:  http://localhost:${DECODE_PORT}"
    echo ""
    echo "Quick test:"
    echo "  # Manual: send to prefill, then to decode"
    echo "  curl -s http://localhost:${PREFILL_PORT}/v1/completions -H 'Content-Type: application/json' -d '{\"model\":\"/mnt/afs/models/Qwen/Qwen3-8B\",\"prompt\":\"Hello world\",\"max_tokens\":1}'"
    echo "  curl -s http://localhost:${DECODE_PORT}/v1/completions -H 'Content-Type: application/json' -d '{\"model\":\"/mnt/afs/models/Qwen/Qwen3-8B\",\"prompt\":\"Hello world\",\"max_tokens\":32}'"
    echo ""
    echo "KV sharing test:"
    echo "  python ${SCRIPT_DIR}/test_kv_share.py"
    echo ""
    echo "PD proxy test:"
    echo "  python ${SCRIPT_DIR}/simple_proxy.py --port 9000 &"
    echo "  python ${SCRIPT_DIR}/test_pd_disagg.py"
    ;;
  multi2)
    echo "Multi-Instance KV Sharing:"
    echo "  Instance 0: http://localhost:8000"
    echo "  Instance 1: http://localhost:8001"
    echo ""
    echo "Test:"
    echo "  python ${SCRIPT_DIR}/test_multi_instance.py --urls http://localhost:8000,http://localhost:8001"
    ;;
  multi3)
    echo "Multi-Instance KV Sharing (3 instances):"
    for i in 0 1 2; do
      echo "  Instance ${i}: http://localhost:$((8000 + i))"
    done
    echo ""
    echo "Test:"
    echo "  python ${SCRIPT_DIR}/test_multi_instance.py --urls http://localhost:8000,http://localhost:8001,http://localhost:8002"
    ;;
esac

echo ""
echo "Logs: ${LOG_DIR}/"
echo "PIDs: ${PIDS[*]}"
echo ""
echo "Press Ctrl+C to stop all instances."

# Keep running until interrupted
wait
