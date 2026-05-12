#!/usr/bin/env bash
# Start the Mooncake Store master for PD testing.
# Reuses the existing master config at config/mooncake_master.json.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

MASTER_PORT=50051
MASTER_CONFIG="${BASE_DIR}/config/mooncake_master.json"

# Check if master is already running
if python3 -c "
import socket
s = socket.socket()
s.settimeout(2)
try:
    s.connect(('100.76.128.11', ${MASTER_PORT}))
    s.close()
    exit(0)
except:
    exit(1)
" 2>/dev/null; then
  echo "Mooncake Store master already running on port ${MASTER_PORT}"
  exit 0
fi

echo "Starting Mooncake Store master..."
echo "  Config: ${MASTER_CONFIG}"

python3 -m mooncake.cli --config "${MASTER_CONFIG}" &
MASTER_PID=$!

echo "  Master PID: ${MASTER_PID}"
echo "  Waiting for master to be ready..."
sleep 3

if kill -0 "${MASTER_PID}" 2>/dev/null; then
  echo "  Mooncake Store master is running on port ${MASTER_PORT} (PID ${MASTER_PID})"
else
  echo "  ERROR: Master process died" >&2
  exit 1
fi
