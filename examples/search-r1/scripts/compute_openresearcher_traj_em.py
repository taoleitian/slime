#!/usr/bin/env python3
"""
Compute exact-match (EM) accuracy on infer_openresearcher_sft_tool_traj.py JSONL output.

Uses the same em_check / normalize_answer as Search-R1 (qa_em_format.py).

Each line should contain at least:
  - model_answer: from infer (search_agent_helpers.extract_exact_answer on full response)
  - response: full text; if model_answer empty, EM is recomputed via extract_exact_answer(response)
  - answer: gold label (str or list of str, from input data)

Examples:
  python examples/search-r1/scripts/compute_openresearcher_traj_em.py \\
    --input data/synthetic/hop/2hop_10k_search_agent_traj.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any


def _import_em_check():
    # This file lives in examples/search-r1/scripts/; qa_em_format is in examples/search-r1/.
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, ".."))
    from qa_em_format import em_check  # noqa: WPS433

    return em_check


def _import_extract_exact_answer():
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, ".."))
    from search_agent_helpers import extract_exact_answer  # noqa: WPS433

    return extract_exact_answer


def _prediction_for_em(row: dict[str, Any], extract_exact_answer) -> str:
    ma = row.get("model_answer")
    if isinstance(ma, str) and ma.strip():
        return ma.strip()
    resp = row.get("response")
    if isinstance(resp, str) and resp:
        return extract_exact_answer(resp).strip()
    return ""


def main() -> None:
    p = argparse.ArgumentParser(description="EM accuracy for search_agent trajectory JSONL")
    p.add_argument("--input", required=True, help="Path to trajectory jsonl")
    p.add_argument(
        "--repo-root",
        default="",
        help="Unused (kept for CLI compatibility); import uses this script's directory.",
    )
    args = p.parse_args()

    em_check = _import_em_check()
    extract_exact_answer = _import_extract_exact_answer()

    path = args.input
    if not os.path.isfile(path):
        raise SystemExit(f"Input not found: {path}")

    n = 0
    em_sum = 0
    # Per sample_idx: any rollout EM (pass@k style) and first-seen line EM (top1 if sorted by rollout_id)
    by_sample: dict[int, dict[str, Any]] = {}

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            gold = row.get("answer")
            pred = _prediction_for_em(row, extract_exact_answer)
            try:
                score = int(em_check(pred, gold))
            except Exception:
                score = 0
            n += 1
            em_sum += score

            sid = row.get("sample_idx")
            rid = row.get("rollout_id", 0)
            if isinstance(sid, int):
                if sid not in by_sample:
                    by_sample[sid] = {"any": 0, "by_rollout": defaultdict(int)}
                if score == 1:
                    by_sample[sid]["any"] = 1
                    by_sample[sid]["by_rollout"][int(rid) if isinstance(rid, int) else 0] = 1

    if n == 0:
        print("No records found.")
        return

    line_acc = em_sum / n
    print(f"Lines (trajectories): {n}")
    print(f"EM (per line, extract_exact_answer / model_answer vs answer): {em_sum}/{n} = {line_acc:.4f}")

    if by_sample:
        samples = len(by_sample)
        pass_any = sum(1 for v in by_sample.values() if v["any"] == 1)
        print(f"Unique sample_idx: {samples}")
        print(f"Pass@any_rollout (≥1 trajectory correct per sample): {pass_any}/{samples} = {pass_any / samples:.4f}")


if __name__ == "__main__":
    main()
