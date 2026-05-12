#!/usr/bin/env bash
# apply_patch.sh — Apply the turn-level reward feature to the current branch.
#
# Prerequisites:
#   1. Run `make_patch.sh` first on the branch that has the changes.
#   2. Checkout the target branch (e.g. `git checkout main`).
#   3. Run this script from the slime repo root:
#        bash scripts/turn_reward/apply_patch.sh
#
# What it does:
#   • Applies turn_reward.patch  (6 tracked source files)
#   • Copies qwen4b_opd_strong.sh  (new untracked launch script)

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"

cd "$REPO_ROOT"

PATCH_FILE="$SCRIPT_DIR/turn_reward.patch"
NEW_LAUNCH_SH="$SCRIPT_DIR/qwen4b_opd_strong.sh"
DEST_LAUNCH_SH="examples/search-r1/train/researcher/opd/qwen4b_opd_strong.sh"

# ── 1. Apply git patch ─────────────────────────────────────────────────────────
if [ ! -f "$PATCH_FILE" ]; then
    echo "ERROR: $PATCH_FILE not found. Run make_patch.sh first."
    exit 1
fi

if [ ! -s "$PATCH_FILE" ]; then
    echo "ERROR: $PATCH_FILE is empty."
    exit 1
fi

echo "==> Checking patch can be applied (dry-run)..."
if ! git apply --check "$PATCH_FILE" 2>&1; then
    echo ""
    echo "Patch check failed. Trying with --3way fallback..."
    git apply --3way --check "$PATCH_FILE" || {
        echo "ERROR: patch cannot be applied cleanly. Resolve conflicts manually."
        exit 1
    }
    echo "==> Applying patch with --3way merge..."
    git apply --3way "$PATCH_FILE"
else
    echo "==> Applying patch..."
    git apply "$PATCH_FILE"
fi

echo "    Patch applied."

# ── 2. Copy new launch script ──────────────────────────────────────────────────
if [ -f "$NEW_LAUNCH_SH" ]; then
    mkdir -p "$(dirname "$DEST_LAUNCH_SH")"
    cp "$NEW_LAUNCH_SH" "$DEST_LAUNCH_SH"
    chmod +x "$DEST_LAUNCH_SH"
    echo "==> Copied launch script → $DEST_LAUNCH_SH"
else
    echo "WARNING: $NEW_LAUNCH_SH not found — skipping launch script copy."
fi

# ── 3. Summary ─────────────────────────────────────────────────────────────────
echo ""
echo "Turn-level reward feature applied successfully."
echo ""
echo "Modified files:"
git diff --name-only HEAD
echo ""
echo "New files:"
[ -f "$DEST_LAUNCH_SH" ] && echo "  $DEST_LAUNCH_SH" || true
echo ""
echo "To enable turn-level reward in training:"
echo "  SEARCH_R1_USE_TURN_REWARD=true \\"
echo "  SEARCH_R1_TURN_REWARD_ALPHA=0.5 \\"
echo "  bash $DEST_LAUNCH_SH"
