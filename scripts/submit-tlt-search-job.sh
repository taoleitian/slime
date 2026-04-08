#!/bin/bash
# Submit the Volcano Job that creates pod tlt-search-master-0 (see yaml/training.yaml).
#
# Prereqs: kubectl configured; namespace bonete54; Volcano (batch.volcano.sh) installed;
#          queue/resources match your quota (this job requests 8 GPUs, large mem).
#
# Related:
#   yaml/nfs-session.yaml  — lightweight CPU pod on same PVC (generateName nfs-session-*)
#   scripts/sync-to-pod.sh — rsync-like sync to POD=tlt-search-master-0
#
# Usage:
#   bash scripts/submit-tlt-search-job.sh              # kubectl apply (fails if job exists with different spec)
#   bash scripts/submit-tlt-search-job.sh --recreate   # delete job tlt-search then apply (Volcano-safe)
#   bash scripts/submit-tlt-search-job.sh --wait       # same as first + wait for pod Ready
#   bash scripts/submit-tlt-search-job.sh --recreate --wait

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="${ROOT}/yaml/training.yaml"
NAMESPACE="${NAMESPACE:-bonete54}"
JOB_NAME="${JOB_NAME:-tlt-search}"
WAIT="${WAIT:-0}"
RECREATE="${RECREATE:-0}"

for arg in "$@"; do
  case "$arg" in
    --wait) WAIT=1 ;;
    --recreate) RECREATE=1 ;;
    -h|--help)
      sed -n '1,25p' "$0"
      exit 0
      ;;
  esac
done

if [[ ! -f "$MANIFEST" ]]; then
  echo "ERROR: missing ${MANIFEST}" >&2
  exit 1
fi

if [[ "$RECREATE" -eq 1 ]]; then
  echo "[INFO] Deleting existing Volcano Job ${JOB_NAME} (Volcano forbids in-place spec updates)..."
  kubectl delete job "$JOB_NAME" -n "$NAMESPACE" --ignore-not-found
fi

echo "[INFO] Applying Volcano Job from ${MANIFEST}"
if ! kubectl apply -f "$MANIFEST"; then
  echo "" >&2
  echo "If you see validatejob.volcano.sh / job updates may not change fields:" >&2
  echo "  bash scripts/submit-tlt-search-job.sh --recreate" >&2
  echo "or:  kubectl delete job ${JOB_NAME} -n ${NAMESPACE} && kubectl apply -f ${MANIFEST}" >&2
  exit 1
fi

echo ""
echo "[INFO] Job name: ${JOB_NAME} (namespace: ${NAMESPACE})"
echo "       Expected pod name: tlt-search-master-0"
echo ""
echo "  kubectl get pods -n ${NAMESPACE} -l 'app=tlt-search'"
echo "  kubectl exec -it -n ${NAMESPACE} tlt-search-master-0 -- bash"
echo ""

if [[ "$WAIT" -eq 1 ]]; then
  echo "[INFO] Waiting for pod tlt-search-master-0 to be Ready (timeout 30m)..."
  kubectl wait --for=condition=ready "pod/tlt-search-master-0" -n "$NAMESPACE" --timeout=30m
fi
