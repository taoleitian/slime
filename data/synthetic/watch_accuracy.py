#!/usr/bin/env python3
"""
Real-time accuracy monitor for cold-start / search-agent shard files.

Auto-detects the most recently modified shard directory under a base path,
or you can pass an explicit directory.

Accuracy is computed as:
  - If record has numeric reward (metadata/reward fields): correct when reward >= threshold
  - Otherwise: exact string match between model_answer and answer

Also reports:
  - Combined (cross-shard) summary
  - Per-shard summary
  - Turns distribution (count/share/accuracy per turns bucket)

Usage:
    python3 watch_accuracy.py
    python3 watch_accuracy.py /root/slime/data/synthetic/search_agent_shards_zRy9lJ
    python3 watch_accuracy.py --base /other/root
    python3 watch_accuracy.py --interval 5
    python3 watch_accuracy.py --reward-threshold 1.0
    python3 watch_accuracy.py --once
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any


SYNTHETIC_BASE = "/root/slime/data/synthetic"


@dataclass
class ShardStat:
    records: int = 0
    evaluable: int = 0
    correct: int = 0
    skipped: int = 0
    bad_json: int = 0


@dataclass
class TurnStat:
    records: int = 0
    evaluable: int = 0
    correct: int = 0


_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>", re.IGNORECASE)


def find_latest_shard_dir(base: str) -> str | None:
    """Return the newest directory under base that contains shard_*.jsonl files."""
    candidates: list[tuple[float, str]] = []
    try:
        for entry in os.scandir(base):
            if not entry.is_dir():
                continue
            shards = glob.glob(os.path.join(entry.path, "shard_*.jsonl"))
            if shards:
                mtime = max(os.path.getmtime(f) for f in shards)
                candidates.append((mtime, entry.path))
    except OSError:
        pass
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _to_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        return None
    if isinstance(value, str):
        s = value.strip()
        if re.fullmatch(r"-?\d+", s):
            return int(s)
    return None


def extract_reward(obj: dict[str, Any]) -> float | None:
    meta = obj.get("metadata")
    if isinstance(meta, dict):
        for k in ("search_r1_raw_reward", "raw_reward", "reward"):
            v = _to_float(meta.get(k))
            if v is not None:
                return v

    reward = obj.get("reward")
    if isinstance(reward, dict):
        for k in ("raw_reward", "reward"):
            v = _to_float(reward.get(k))
            if v is not None:
                return v
    else:
        v = _to_float(reward)
        if v is not None:
            return v

    return None


def is_correct(obj: dict[str, Any], reward_threshold: float) -> bool | None:
    """Return True/False/None (None = skip, no usable fields)."""
    r = extract_reward(obj)
    if r is not None:
        return r >= reward_threshold

    model_ans = obj.get("model_answer")
    gold_ans = obj.get("answer")
    if model_ans is not None and gold_ans is not None:
        return str(model_ans).strip() == str(gold_ans).strip()

    return None


def extract_turns(obj: dict[str, Any]) -> int | None:
    """Best-effort turns extraction across different record schemas."""
    candidates = [
        obj.get("turns"),
        obj.get("num_tool_turns"),
        obj.get("num_search_turns"),
    ]

    meta = obj.get("metadata")
    if isinstance(meta, dict):
        candidates.extend(
            [
                meta.get("turns"),
                meta.get("num_tool_turns"),
                meta.get("num_search_turns"),
                meta.get("tool_turns"),
                meta.get("search_turns"),
            ]
        )

    for value in candidates:
        turn = _to_int(value)
        if turn is not None and turn >= 0:
            return turn

    traj = obj.get("trajectory")
    if isinstance(traj, list):
        tool_call_count = sum(
            1
            for step in traj
            if isinstance(step, dict) and step.get("type") == "tool_call"
        )
        if tool_call_count > 0:
            return tool_call_count
        if any(isinstance(step, dict) for step in traj):
            return 0

    response = obj.get("response")
    if isinstance(response, str) and response:
        tag_count = len(_TOOL_CALL_TAG_RE.findall(response))
        if tag_count > 0:
            return tag_count

    return None


def scan_shards(shard_dir: str, reward_threshold: float):
    files = sorted(glob.glob(os.path.join(shard_dir, "shard_*.jsonl")))

    summary = ShardStat()
    per_shard: dict[str, ShardStat] = {}

    turn_stats: dict[int, TurnStat] = {}
    unknown_turn_stat = TurnStat()

    for fp in files:
        shard_name = os.path.basename(fp)
        stat = ShardStat()

        try:
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        stat.bad_json += 1
                        continue

                    stat.records += 1

                    turn = extract_turns(obj)
                    if turn is None:
                        unknown_turn_stat.records += 1
                        tstat = None
                    else:
                        tstat = turn_stats.setdefault(turn, TurnStat())
                        tstat.records += 1

                    result = is_correct(obj, reward_threshold=reward_threshold)
                    if result is None:
                        stat.skipped += 1
                        continue

                    stat.evaluable += 1
                    if tstat is None:
                        unknown_turn_stat.evaluable += 1
                    else:
                        tstat.evaluable += 1

                    if result:
                        stat.correct += 1
                        if tstat is None:
                            unknown_turn_stat.correct += 1
                        else:
                            tstat.correct += 1

        except (OSError, IOError):
            # Keep monitor alive if a shard file is being rotated/replaced.
            pass

        per_shard[shard_name] = stat
        summary.records += stat.records
        summary.evaluable += stat.evaluable
        summary.correct += stat.correct
        summary.skipped += stat.skipped
        summary.bad_json += stat.bad_json

    return summary, per_shard, files, turn_stats, unknown_turn_stat


def _acc_text(correct: int, total: int) -> str:
    if total <= 0:
        return "n/a"
    return f"{100.0 * correct / total:6.2f}%"


def _bar(count: int, peak: int, width: int = 24) -> str:
    if peak <= 0 or count <= 0:
        return ""
    n = max(1, int(round(width * count / peak)))
    return "#" * n


def display(
    shard_dir: str,
    summary: ShardStat,
    per_shard: dict[str, ShardStat],
    files: list[str],
    turn_stats: dict[int, TurnStat],
    unknown_turn_stat: TurnStat,
    max_turn_rows: int,
    clear_screen: bool,
):
    now = datetime.now().strftime("%H:%M:%S")
    if clear_screen:
        os.system("clear")

    acc = _acc_text(summary.correct, summary.evaluable)
    width = 112

    print("=" * width)
    print(f"  Shard Accuracy + Turns Monitor  [{now}]")
    print("=" * width)
    print(f"  Dir      : {shard_dir}")
    print(f"  Shards   : {len(files)}")
    print(
        f"  Records  : {summary.records}   Evaluable: {summary.evaluable}   "
        f"Correct: {summary.correct}   Acc: {acc}"
    )
    print(f"  Skipped  : {summary.skipped}   Bad JSON : {summary.bad_json}")

    print("-" * width)
    print(
        f"  {'Shard':<28} {'Records':>8} {'Eval':>8} {'Correct':>8} "
        f"{'Acc':>9} {'Skip':>8} {'BadJSON':>8}"
    )
    print("-" * width)

    for name in sorted(per_shard):
        s = per_shard[name]
        print(
            f"  {name:<28} {s.records:>8} {s.evaluable:>8} {s.correct:>8} "
            f"{_acc_text(s.correct, s.evaluable):>9} {s.skipped:>8} {s.bad_json:>8}"
        )

    print("=" * width)
    print("  Turns Distribution")
    print("-" * width)

    known_items = sorted(turn_stats.items(), key=lambda x: x[0])
    overflow_count = 0
    overflow_stat = TurnStat()
    if max_turn_rows > 0 and len(known_items) > max_turn_rows:
        shown = known_items[:max_turn_rows]
        overflow = known_items[max_turn_rows:]
        for _, s in overflow:
            overflow_count += 1
            overflow_stat.records += s.records
            overflow_stat.evaluable += s.evaluable
            overflow_stat.correct += s.correct
        known_items = shown

    rows: list[tuple[str, TurnStat]] = [(str(t), s) for t, s in known_items]
    if overflow_count > 0:
        rows.append((f"others({overflow_count})", overflow_stat))
    if unknown_turn_stat.records > 0:
        rows.append(("unknown", unknown_turn_stat))

    peak = max((s.records for _, s in rows), default=0)

    print(
        f"  {'Turns':>12} {'Records':>8} {'Share':>8} {'Eval':>8} {'Correct':>8} {'Acc':>9}  {'Histogram'}"
    )
    for label, s in rows:
        share = (100.0 * s.records / summary.records) if summary.records > 0 else 0.0
        print(
            f"  {label:>12} {s.records:>8} {share:>7.2f}% {s.evaluable:>8} {s.correct:>8} "
            f"{_acc_text(s.correct, s.evaluable):>9}  {_bar(s.records, peak)}"
        )

    print("-" * width)
    print(
        f"  {'TOTAL':>12} {summary.records:>8} {100.00:>7.2f}% "
        f"{summary.evaluable:>8} {summary.correct:>8} {acc:>9}"
    )
    print("=" * width)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "shard_dir",
        nargs="?",
        default=None,
        help="Explicit shard directory (default: auto-detect)",
    )
    parser.add_argument(
        "--base",
        default=SYNTHETIC_BASE,
        help=f"Base dir for auto-detection (default: {SYNTHETIC_BASE})",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=10.0,
        help="Refresh interval in seconds (default 10)",
    )
    parser.add_argument(
        "--reward-threshold",
        type=float,
        default=1.0,
        help="Treat reward >= threshold as correct (default 1.0)",
    )
    parser.add_argument(
        "--max-turn-rows",
        type=int,
        default=30,
        help="Max number of explicit turns buckets to show (default 30)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Print once and exit (no loop)",
    )
    parser.add_argument(
        "--no-clear",
        action="store_true",
        help="Do not clear terminal on refresh",
    )
    args = parser.parse_args()

    while True:
        if args.shard_dir:
            shard_dir = args.shard_dir
        else:
            shard_dir = find_latest_shard_dir(args.base)
            if shard_dir is None:
                if not args.no_clear:
                    os.system("clear")
                print(f"No shard directories found under {args.base}")
                print("Waiting...")
                if args.once:
                    break
                try:
                    time.sleep(args.interval)
                except KeyboardInterrupt:
                    print("\nStopped.")
                    break
                continue

        summary, per_shard, files, turn_stats, unknown_turn_stat = scan_shards(
            shard_dir,
            reward_threshold=args.reward_threshold,
        )
        display(
            shard_dir=shard_dir,
            summary=summary,
            per_shard=per_shard,
            files=files,
            turn_stats=turn_stats,
            unknown_turn_stat=unknown_turn_stat,
            max_turn_rows=args.max_turn_rows,
            clear_screen=not args.no_clear,
        )

        if args.once:
            break
        try:
            time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nStopped.")
            break


if __name__ == "__main__":
    main()
