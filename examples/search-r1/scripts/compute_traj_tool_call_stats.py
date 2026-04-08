#!/usr/bin/env python3
"""
Stats for infer_openresearcher_sft_tool_traj.py JSONL output:

- tool_call counts per trajectory (from trajectory[].type == "tool_call")
- final answer: search_agent_helpers.extract_exact_answer (same as infer / reward)
- EM match: qa_em_format.em_check(pred, gold \"answer\") — same as compute_openresearcher_traj_em.py
- Mean tool calls split by EM correct vs wrong
- Per-tool: browser.search, browser.open, browser.find, other (same buckets as search_agent)

Example:
  python examples/search-r1/scripts/compute_traj_tool_call_stats.py \\
    --input data/synthetic/hop/2hop_10k_search_agent_traj.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import defaultdict
from typing import Any

# Aligned with search_agent tool_call_counts keys
_BROWSER_TOOLS = frozenset({"browser.search", "browser.open", "browser.find"})


def _tool_call_name_from_event(ev: dict[str, Any]) -> str:
    """Resolve tool name from infer trajectory event (XML name or JSON content)."""
    n = ev.get("name")
    if isinstance(n, str) and n.strip():
        return n.strip()
    c = ev.get("content")
    if isinstance(c, dict):
        n2 = c.get("name")
        if isinstance(n2, str) and n2.strip():
            return n2.strip()
        if "query" in c:
            return "browser.search"
    if isinstance(c, str) and c.strip():
        try:
            obj = json.loads(c)
        except json.JSONDecodeError:
            return "other"
        if isinstance(obj, dict):
            n3 = obj.get("name")
            if isinstance(n3, str) and n3.strip():
                return n3.strip()
            if "query" in obj:
                return "browser.search"
    return "other"


def count_tools_by_kind(row: dict[str, Any]) -> dict[str, int]:
    """Per trajectory: counts for browser.search / open / find / other / total."""
    out = {k: 0 for k in ("browser.search", "browser.open", "browser.find", "other", "total")}
    traj = row.get("trajectory")
    if not isinstance(traj, list):
        return out
    for ev in traj:
        if not isinstance(ev, dict) or ev.get("type") != "tool_call":
            continue
        name = _tool_call_name_from_event(ev)
        out["total"] += 1
        if name in _BROWSER_TOOLS:
            out[name] += 1
        else:
            out["other"] += 1
    return out


def count_tool_calls(row: dict[str, Any]) -> int:
    return count_tools_by_kind(row)["total"]


def _import_extract_exact_answer():
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, ".."))
    from search_agent_helpers import extract_exact_answer  # noqa: WPS433

    return extract_exact_answer


def _import_em_check():
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, ".."))
    from qa_em_format import em_check  # noqa: WPS433

    return em_check


def prediction_for_em(row: dict[str, Any], extract_fn) -> str:
    """Aligned with compute_openresearcher_traj_em.py."""
    ma = row.get("model_answer")
    if isinstance(ma, str) and ma.strip():
        return ma.strip()
    resp = row.get("response")
    if isinstance(resp, str) and resp:
        return extract_fn(resp).strip()
    return ""


def has_non_empty_model_answer_field(row: dict[str, Any]) -> bool:
    ma = row.get("model_answer")
    return isinstance(ma, str) and bool(ma.strip())


def has_extract_exact_answer(row: dict[str, Any], extract_fn) -> bool:
    """Same criterion as search_agent reward / infer model_answer (after infer fix)."""
    resp = row.get("response")
    if not isinstance(resp, str) or not resp.strip():
        return False
    return bool(extract_fn(resp).strip())


def _merge_tool_counts(dst: defaultdict[str, int], src: dict[str, int]) -> None:
    for k, v in src.items():
        dst[k] += v


def _print_browser_breakdown(title: str, n_group: int, sums: dict[str, int]) -> None:
    order = ("browser.search", "browser.open", "browser.find", "other", "total")
    if n_group <= 0:
        print(f"{title}: n=0")
        return
    print(f"{title}: n={n_group}")
    for key in order:
        total_e = int(sums.get(key, 0))
        mean = total_e / n_group
        print(f"  {key:16s}  mean/trajectory={mean:8.4f}  total_events={total_e}")


def has_answer_event(row: dict[str, Any]) -> bool:
    """At least one trajectory event with type "answer"."""
    traj = row.get("trajectory")
    if not isinstance(traj, list):
        return False
    for ev in traj:
        if isinstance(ev, dict) and ev.get("type") == "answer":
            return True
    return False


def main() -> None:
    p = argparse.ArgumentParser(description="Tool-call counts per trajectory")
    p.add_argument("--input", required=True, help="Path to trajectory jsonl")
    args = p.parse_args()

    extract_exact_answer = _import_extract_exact_answer()
    em_check = _import_em_check()

    path = args.input
    counts: list[int] = []
    n_stored_field = 0
    n_extract = 0
    n_answer_event = 0
    em_sum = 0
    tc_em_correct: list[int] = []
    tc_em_wrong: list[int] = []
    sums_all: defaultdict[str, int] = defaultdict(int)
    sums_em_ok: defaultdict[str, int] = defaultdict(int)
    sums_em_bad: defaultdict[str, int] = defaultdict(int)
    bad = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            bk = count_tools_by_kind(row)
            _merge_tool_counts(sums_all, bk)
            tc = bk["total"]
            counts.append(tc)
            if has_non_empty_model_answer_field(row):
                n_stored_field += 1
            if has_extract_exact_answer(row, extract_exact_answer):
                n_extract += 1
            if has_answer_event(row):
                n_answer_event += 1
            pred = prediction_for_em(row, extract_exact_answer)
            gold = row.get("answer")
            try:
                ok = int(em_check(pred, gold))
            except Exception:
                ok = 0
            em_sum += ok
            if ok:
                tc_em_correct.append(tc)
                _merge_tool_counts(sums_em_ok, bk)
            else:
                tc_em_wrong.append(tc)
                _merge_tool_counts(sums_em_bad, bk)

    n = len(counts)
    if n == 0:
        print("No records found.", file=sys.stderr)
        sys.exit(1)

    s = sum(counts)
    mean = s / n
    print(f"File: {path}")
    print(f"Records (lines): {n}")
    if bad:
        print(f"Skipped (JSON errors): {bad}")
    print("--- Final answer (search_agent_helpers.extract_exact_answer) ---")
    print(
        f"Non-empty model_answer field in JSONL:     {n_stored_field}/{n} = {n_stored_field / n:.4f}"
    )
    print(
        f"extract_exact_answer(response) non-empty:  {n_extract}/{n} = {n_extract / n:.4f}  (canonical)"
    )
    print(
        f"Trajectory type=answer event (see infer):  {n_answer_event}/{n} = {n_answer_event / n:.4f}"
    )
    print("--- EM match (qa_em_format.em_check vs field \"answer\") ---")
    print(
        f"Exact match: {em_sum}/{n} = {em_sum / n:.4f}  (pred = extract_exact_answer / model_answer)"
    )
    print("--- Tool calls (all trajectories) ---")
    print(f"Total tool_call events: {s}")
    print(f"Mean tool calls per trajectory: {mean:.4f}")
    print(f"Min / max: {min(counts)} / {max(counts)}")
    if n >= 2:
        print(f"Median: {statistics.median(counts):.4f}")
        try:
            print(f"Stdev: {statistics.stdev(counts):.4f}")
        except statistics.StatisticsError:
            pass

    print("--- Per-browser (search / open / find / other); mean = sum over trajectories / n ---")
    _print_browser_breakdown("All trajectories", n, dict(sums_all))

    nc = len(tc_em_correct)
    nw = len(tc_em_wrong)
    print("--- Total tool calls by EM (correct vs wrong) ---")
    if nc > 0:
        mc = sum(tc_em_correct) / nc
        print(
            f"EM correct: n={nc}  mean tool calls/trajectory={mc:.4f}  "
            f"median={statistics.median(tc_em_correct):.4f}"
        )
        if nc >= 2:
            try:
                print(f"  stdev={statistics.stdev(tc_em_correct):.4f}")
            except statistics.StatisticsError:
                pass
    else:
        print("EM correct: n=0")
    if nw > 0:
        mw = sum(tc_em_wrong) / nw
        print(
            f"EM wrong:   n={nw}  mean tool calls/trajectory={mw:.4f}  "
            f"median={statistics.median(tc_em_wrong):.4f}"
        )
        if nw >= 2:
            try:
                print(f"  stdev={statistics.stdev(tc_em_wrong):.4f}")
            except statistics.StatisticsError:
                pass
    else:
        print("EM wrong: n=0")

    print("--- Per-browser where EM correct ---")
    _print_browser_breakdown("EM correct", nc, dict(sums_em_ok))
    print("--- Per-browser where EM wrong ---")
    _print_browser_breakdown("EM wrong", nw, dict(sums_em_bad))


if __name__ == "__main__":
    main()
