#!/usr/bin/env python3
"""Realtime monitor for shard JSONL accuracy during cold-start rollout.

Example:
  python data/synthetic/watch_cold_start_shards_accuracy.py \
    --shards-dir /root/slime/data/synthetic/search_agent_shards_zRy9lJ \
    --input /root/slime/data/synthetic/cold_start_shards/input_slice.jsonl \
    --rollouts-per-sample 4
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class FileState:
    offset: int = 0
    total: int = 0
    correct: int = 0
    unknown_reward: int = 0
    bad_json: int = 0
    duplicates: int = 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Watch shard_*.jsonl accuracy in realtime.")
    p.add_argument(
        "--shards-dir",
        default="/root/slime/data/synthetic/cold_start_shards",
        help="Directory containing shard_*.jsonl outputs",
    )
    p.add_argument(
        "--pattern",
        default="shard_*.jsonl",
        help="Glob pattern under --shards-dir (default: shard_*.jsonl)",
    )
    p.add_argument(
        "--reward-threshold",
        type=float,
        default=1.0,
        help="Treat reward >= threshold as correct (default: 1.0)",
    )
    p.add_argument("--interval", type=float, default=2.0, help="Refresh interval in seconds")
    p.add_argument(
        "--input",
        default="",
        help="Optional input JSONL used to estimate total expected trajectories",
    )
    p.add_argument(
        "--rollouts-per-sample",
        type=int,
        default=0,
        help="Rollouts per sample for progress estimation",
    )
    p.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="If >0, cap sample count for progress estimation",
    )
    p.add_argument(
        "--expected-total",
        type=int,
        default=0,
        help="If >0, explicit expected total trajectories (overrides computed value)",
    )
    p.add_argument(
        "--stop-when-complete",
        action="store_true",
        help="Auto-exit once processed trajectories reach expected total",
    )
    p.add_argument(
        "--no-clear",
        action="store_true",
        help="Do not clear terminal on refresh",
    )
    p.add_argument(
        "--no-dedup",
        action="store_true",
        help="Disable dedup by (sample_idx, rollout_id)",
    )
    return p.parse_args()


def _to_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val.strip())
        except ValueError:
            return None
    return None


def _extract_key(obj: dict[str, Any]) -> tuple[int, int] | None:
    sample_idx = obj.get("sample_idx")
    rollout_id = obj.get("rollout_id", 0)
    if isinstance(sample_idx, bool) or isinstance(rollout_id, bool):
        return None
    if isinstance(sample_idx, int) and isinstance(rollout_id, int):
        return sample_idx, rollout_id
    return None


def _extract_reward(obj: dict[str, Any]) -> float | None:
    # Preferred outcome-reward fields.
    meta = obj.get("metadata")
    if isinstance(meta, dict):
        v = _to_float(meta.get("search_r1_raw_reward"))
        if v is not None:
            return v

    reward = obj.get("reward")
    if isinstance(reward, dict):
        v = _to_float(reward.get("raw_reward"))
        if v is not None:
            return v
        v = _to_float(reward.get("reward"))
        if v is not None:
            return v
    else:
        v = _to_float(reward)
        if v is not None:
            return v

    # Last fallback for versions without reward fields.
    ans = obj.get("answer")
    pred = obj.get("model_answer")
    if isinstance(ans, str) and isinstance(pred, str):
        ans_n = ans.strip().lower()
        pred_n = pred.strip().lower()
        if ans_n and pred_n:
            return 1.0 if ans_n == pred_n else 0.0
    return None


def _accuracy(correct: int, total: int) -> str:
    if total <= 0:
        return "n/a"
    return f"{100.0 * correct / total:6.2f}%"


def _count_nonempty_lines(path: Path) -> int:
    n = 0
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _compute_expected_total(args: argparse.Namespace) -> int:
    if args.expected_total > 0:
        return args.expected_total
    if not args.input or args.rollouts_per_sample <= 0:
        return 0
    input_path = Path(args.input)
    if not input_path.is_file():
        return 0
    samples = _count_nonempty_lines(input_path)
    if args.max_samples > 0:
        samples = min(samples, args.max_samples)
    return samples * args.rollouts_per_sample


_SHARD_RE = re.compile(r"(\d+)")


def _sort_key(p: Path) -> tuple[int, str]:
    m = _SHARD_RE.search(p.stem)
    return (int(m.group(1)), p.name) if m else (10**9, p.name)


def _process_file(
    path: Path,
    state: FileState,
    *,
    reward_threshold: float,
    dedup: bool,
    seen_keys: set[tuple[int, int]],
) -> None:
    if not path.exists():
        return
    size = path.stat().st_size
    if size < state.offset:
        # File replaced/truncated.
        state.offset = 0
    with path.open("r", encoding="utf-8", errors="replace") as f:
        f.seek(state.offset)
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith("\n"):
                # Incomplete trailing line, re-read next round.
                f.seek(pos)
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                state.bad_json += 1
                continue
            if not isinstance(obj, dict):
                state.bad_json += 1
                continue

            if dedup:
                key = _extract_key(obj)
                if key is not None:
                    if key in seen_keys:
                        state.duplicates += 1
                        continue
                    seen_keys.add(key)

            state.total += 1
            reward = _extract_reward(obj)
            if reward is None:
                state.unknown_reward += 1
            elif reward >= reward_threshold:
                state.correct += 1
        state.offset = f.tell()


def _render(
    *,
    shards_dir: Path,
    pattern: str,
    interval: float,
    threshold: float,
    expected_total: int,
    states: dict[Path, FileState],
    shard_paths: list[Path],
    clear_screen: bool,
) -> tuple[int, int]:
    total = sum(s.total for s in states.values())
    correct = sum(s.correct for s in states.values())
    unknown = sum(s.unknown_reward for s in states.values())
    bad_json = sum(s.bad_json for s in states.values())
    dup = sum(s.duplicates for s in states.values())

    if clear_screen:
        sys.stdout.write("\033[2J\033[H")
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Realtime shard accuracy")
    print(
        f"dir={shards_dir} pattern={pattern} interval={interval:.1f}s reward_threshold={threshold}"
    )
    if expected_total > 0:
        pct = 100.0 * total / expected_total
        print(f"progress={total}/{expected_total} ({pct:6.2f}%)")
    else:
        print("progress=unknown (set --input + --rollouts-per-sample or --expected-total)")
    print(
        f"combined: correct={correct}/{total} acc={_accuracy(correct, total)} "
        f"unknown_reward={unknown} bad_json={bad_json} dup={dup}"
    )
    print("-" * 92)
    print(
        f"{'file':<22} {'total':>8} {'correct':>8} {'acc':>9} "
        f"{'unknown':>8} {'bad_json':>9} {'dup':>7}"
    )
    for fp in shard_paths:
        s = states.get(fp, FileState())
        print(
            f"{fp.name:<22} {s.total:>8} {s.correct:>8} {_accuracy(s.correct, s.total):>9} "
            f"{s.unknown_reward:>8} {s.bad_json:>9} {s.duplicates:>7}"
        )
    if not shard_paths:
        print("(no shard files yet)")
    print("\nPress Ctrl+C to stop.")
    sys.stdout.flush()
    return total, correct


def main() -> None:
    args = parse_args()
    shards_dir = Path(args.shards_dir)
    dedup = not args.no_dedup
    expected_total = _compute_expected_total(args)

    states: dict[Path, FileState] = {}
    seen_keys: set[tuple[int, int]] = set()

    try:
        while True:
            if shards_dir.exists():
                shard_paths = sorted(shards_dir.glob(args.pattern), key=_sort_key)
            else:
                shard_paths = []

            for fp in shard_paths:
                if fp not in states:
                    states[fp] = FileState()
                _process_file(
                    fp,
                    states[fp],
                    reward_threshold=args.reward_threshold,
                    dedup=dedup,
                    seen_keys=seen_keys,
                )

            total, _ = _render(
                shards_dir=shards_dir,
                pattern=args.pattern,
                interval=args.interval,
                threshold=args.reward_threshold,
                expected_total=expected_total,
                states=states,
                shard_paths=shard_paths,
                clear_screen=not args.no_clear,
            )

            if args.stop_when_complete and expected_total > 0 and total >= expected_total:
                print("Reached expected total. Exiting.")
                return
            time.sleep(max(args.interval, 0.2))
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
