#!/usr/bin/env bash
# make_patch.sh — Generate a self-contained patch bundle for the turn-level reward feature.
#
# Run from the slime repo root AFTER all changes have been made:
#   bash scripts/turn_reward/make_patch.sh
#
# Output:
#   scripts/turn_reward/turn_reward.patch   — git patch for the 6 tracked modified files
#   scripts/turn_reward/qwen4b_opd_strong.sh  — copy of the new (untracked) launch script
#
# To apply on a clean branch:
#   bash scripts/turn_reward/apply_patch.sh

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"

cd "$REPO_ROOT"

TRACKED_FILES=(
    slime/utils/types.py
    slime/utils/arguments.py
    examples/search-r1/search_r1_opd.py
    slime/ray/rollout.py
    slime/backends/megatron_utils/actor.py
    slime/backends/megatron_utils/loss.py
)

NEW_FILE="examples/search-r1/train/researcher/opd/qwen4b_opd_strong.sh"

PATCH_OUT="$SCRIPT_DIR/turn_reward.patch"
NEW_FILE_OUT="$SCRIPT_DIR/qwen4b_opd_strong.sh"

echo "==> Generating patch for tracked files..."
git diff HEAD -- "${TRACKED_FILES[@]}" > "$PATCH_OUT"

if [ ! -s "$PATCH_OUT" ]; then
    echo "WARNING: patch is empty — are the tracked changes uncommitted and present in the working tree?"
else
    echo "    Written: $PATCH_OUT  ($(wc -l < "$PATCH_OUT") lines)"
fi

echo "==> Copying new (untracked) launch script..."
if [ -f "$NEW_FILE" ]; then
    cp "$NEW_FILE" "$NEW_FILE_OUT"
    echo "    Written: $NEW_FILE_OUT"
else
    echo "WARNING: $NEW_FILE not found — skipping."
fi

echo ""
echo "Done. To apply on another branch/checkout:"
echo "    bash scripts/turn_reward/apply_patch.sh"
