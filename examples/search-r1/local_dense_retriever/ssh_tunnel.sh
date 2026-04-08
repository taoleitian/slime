#!/bin/bash
# SSH tunnel: forward a6000:LOCAL_PORT -> a100:8000
# Run this on a6000 (GCRSANDBOX328.redmond.corp.microsoft.com)
#
# Usage:
#   bash setup_tunnel.sh          # foreground (Ctrl+C to stop)
#   bash setup_tunnel.sh -d       # background daemon mode

LOCAL_PORT="${LOCAL_PORT:-8001}"
REMOTE_PORT="${REMOTE_PORT:-8000}"
A100_HOST="GCRAZGDL1550.westus3.cloudapp.azure.com"
A100_USER="v-leitiantao@microsoft.com"
SSH_KEY="$HOME/.ssh/id_ed25519"

DAEMON=false
if [[ "$1" == "-d" ]]; then
    DAEMON=true
fi

if $DAEMON; then
    echo "[INFO] Starting SSH tunnel in background..."
    ssh -f -N \
        -L "${LOCAL_PORT}:localhost:${REMOTE_PORT}" \
        -i "$SSH_KEY" \
        -o StrictHostKeyChecking=no \
        -o ServerAliveInterval=60 \
        -o ServerAliveCountMax=10 \
        -o ExitOnForwardFailure=yes \
        "${A100_USER}@${A100_HOST}"

    if [[ $? -eq 0 ]]; then
        echo "[OK] Tunnel started: localhost:${LOCAL_PORT} -> a100:${REMOTE_PORT}"
        echo "     To stop: kill \$(lsof -ti :${LOCAL_PORT} -sTCP:LISTEN)"
    else
        echo "[ERROR] Failed to start tunnel."
        exit 1
    fi
else
    echo "[INFO] Starting SSH tunnel (foreground, Ctrl+C to stop)..."
    echo "       localhost:${LOCAL_PORT} -> a100:${REMOTE_PORT}"
    ssh -N \
        -L "${LOCAL_PORT}:localhost:${REMOTE_PORT}" \
        -i "$SSH_KEY" \
        -o StrictHostKeyChecking=no \
        -o ServerAliveInterval=60 \
        -o ServerAliveCountMax=10 \
        -o ExitOnForwardFailure=yes \
        "${A100_USER}@${A100_HOST}"
fi
