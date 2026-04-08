#!/bin/bash
# Sync local slime directory to Kubernetes pod in real-time.
#
# Usage:
#   bash scripts/sync-to-pod.sh              # watch mode (continuous)
#   bash scripts/sync-to-pod.sh --once       # one-shot full sync
#   bash scripts/sync-to-pod.sh <PATH ...>   # one-shot sync specific file/dir
#
# Environment variables (with defaults):
#   NAMESPACE    bonete54
#   POD          tlt-search-master-0
#   LOCAL_DIR    /home/v-leitiantao/code/slime
#   REMOTE_DIR   /root/slime

set -euo pipefail

NAMESPACE="${NAMESPACE:-bonete54}"
POD="${POD:-tlt-search-master-0}"
LOCAL_DIR="${LOCAL_DIR:-/home/v-leitiantao/code/slime}"
REMOTE_DIR="${REMOTE_DIR:-/root/slime}"

EXCLUDES=(
    --exclude='.git'
    --exclude='wandb'
    --exclude='__pycache__'
    --exclude='*.pyc'
    --exclude='.egg-info'
    --exclude='node_modules'
)

full_sync() {
    echo "[$(date '+%H:%M:%S')] Full sync: ${LOCAL_DIR} -> ${POD}:${REMOTE_DIR}"
    tar cf - "${EXCLUDES[@]}" -C "$(dirname "$LOCAL_DIR")" "$(basename "$LOCAL_DIR")" | \
        kubectl exec -i -n "$NAMESPACE" "$POD" -- tar xf - -C "$(dirname "$REMOTE_DIR")"
    echo "[$(date '+%H:%M:%S')] Full sync done."
}

sync_path() {
    local rel_path="$1"
    if [ ! -e "${LOCAL_DIR}/${rel_path}" ]; then
        echo "[$(date '+%H:%M:%S')] DELETE ${rel_path}"
        kubectl exec -n "$NAMESPACE" "$POD" -- rm -rf "${REMOTE_DIR}/${rel_path}"
    else
        echo "[$(date '+%H:%M:%S')] SYNC   ${rel_path}"
        if ! tar cf - "${EXCLUDES[@]}" -C "$LOCAL_DIR" "$rel_path" 2>/dev/null | \
            kubectl exec -i -n "$NAMESPACE" "$POD" -- tar xf - -C "$REMOTE_DIR"; then
            echo "[$(date '+%H:%M:%S')] WARN   sync failed for ${rel_path}, retrying..."
            tar cf - "${EXCLUDES[@]}" -C "$LOCAL_DIR" "$rel_path" 2>/dev/null | \
                kubectl exec -i -n "$NAMESPACE" "$POD" -- tar xf - -C "$REMOTE_DIR" || \
                echo "[$(date '+%H:%M:%S')] ERROR  sync failed again for ${rel_path}, skipping"
        fi
    fi
}

watch_sync() {
    echo "[$(date '+%H:%M:%S')] Watching ${LOCAL_DIR} for changes... (Ctrl+C to stop)"
    inotifywait -mrq \
        --exclude '(^|/)(\.git|wandb|__pycache__|[^/]*\.egg-info)(/|$)|\.pyc$' \
        -e modify,create,delete,move \
        --format '%w%f' \
        "$LOCAL_DIR" | while read -r changed_file; do
        rel_path="${changed_file#${LOCAL_DIR}/}"
        sync_path "$rel_path"
    done
}

to_rel_path() {
    local input_path="$1"
    local abs_local_dir abs_input

    abs_local_dir="$(realpath -m "$LOCAL_DIR")"
    if [[ "$input_path" = /* ]]; then
        abs_input="$(realpath -m "$input_path")"
    else
        abs_input="$(realpath -m "$PWD/$input_path")"
    fi

    if [[ "$abs_input" == "$abs_local_dir" ]]; then
        echo "."
        return 0
    fi

    if [[ "$abs_input" == "$abs_local_dir/"* ]]; then
        echo "${abs_input#$abs_local_dir/}"
        return 0
    fi

    return 1
}

sync_targets_once() {
    local target rel_path
    for target in "$@"; do
        if ! rel_path="$(to_rel_path "$target")"; then
            echo "[$(date '+%H:%M:%S')] ERROR  path not under LOCAL_DIR (${LOCAL_DIR}): ${target}"
            exit 1
        fi
        sync_path "$rel_path"
    done
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<EOF
Usage:
  bash scripts/sync-to-pod.sh              # watch mode (continuous)
  bash scripts/sync-to-pod.sh --once       # one-shot full sync
  bash scripts/sync-to-pod.sh <PATH ...>   # one-shot sync specific file/dir
EOF
elif [[ "${1:-}" == "--once" ]]; then
    full_sync
elif [[ "$#" -gt 0 ]]; then
    sync_targets_once "$@"
else
    full_sync
    echo ""
    watch_sync
fi
