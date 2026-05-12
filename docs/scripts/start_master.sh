#!/usr/bin/env bash
# Start the Mooncake Store master server.
# Usage: source setup_env.sh && bash start_master.sh
set -euo pipefail

BASE_DIR="/home/lychee/mycode/vllm_mooncake"
CONFIG_DIR="${BASE_DIR}/config"

echo "Starting Mooncake Store master..."
echo "  Config: ${CONFIG_DIR}/mooncake_master.json"

python -m mooncake.cli \
  --config "${CONFIG_DIR}/mooncake_master.json" \
  &
MASTER_PID=$!

echo "  Master PID: ${MASTER_PID}"
echo "  Waiting for master to be ready..."
sleep 3

# Verify master is running
if kill -0 "${MASTER_PID}" 2>/dev/null; then
  echo "  Mooncake Store master is running on port 50051"
else
  echo "  ERROR: Master process died" >&2
  exit 1
fi
