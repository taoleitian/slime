#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any


_BOXED_RE = re.compile(r"\\boxed\s*\{([\s\S]*?)\}\s*$")


def load_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, records: list[dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def unbox_answer(s: Any) -> str:
    s = "" if s is None else str(s)
    s = s.strip()
    m = _BOXED_RE.match(s)
    if m:
        return m.group(1).strip()
    return s


def pick_answer(rec: dict[str, Any]) -> str:
    ga = rec.get("golden_answers")
    if isinstance(ga, list) and ga:
        return unbox_answer(ga[0])
    if isinstance(ga, str):
        return unbox_answer(ga)
    rm = rec.get("reward_model") or {}
    gt = rm.get("ground_truth") if isinstance(rm, dict) else None
    target = (gt or {}).get("target") if isinstance(gt, dict) else None
    if isinstance(target, list) and target:
        return unbox_answer(target[0])
    if isinstance(target, str):
        return unbox_answer(target)
    return ""


def build_hop_chain(question: str, answer: str) -> list[str]:
    q = (question or "").strip()
    a = (answer or "").strip()
    if q and a:
        return [f"Step 1: Use the question to derive the answer → {a}"]
    if a:
        return [f"Step 1: Resolve the answer → {a}"]
    return ["Step 1: Resolve the answer →"]


def to_hop_record(rec: dict[str, Any], *, trapi_model: str) -> dict[str, Any]:
    docid = rec.get("id")
    if docid in (None, ""):
        docid = rec.get("docid") or rec.get("extra_info", {}).get("docid") or ""
    question = str(rec.get("question") or "").strip()
    answer = pick_answer(rec)
    hop_chain = build_hop_chain(question, answer)
    return {
        "docid": str(docid),
        "url": "",
        "question": question,
        "answer": answer,
        "hop_chain": hop_chain,
        "hop_count": 1,
        "trapi_model": trapi_model,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True, help="Input judge_false_train-style jsonl path")
    p.add_argument("--out", required=True, help="Output hop-style jsonl path")
    p.add_argument(
        "--trapi-model",
        default="",
        help='Value for output field "trapi_model" (default: "unknown")',
    )
    args = p.parse_args()

    trapi_model = (args.trapi_model or "").strip() or "unknown"

    rows = load_jsonl(args.inp)
    out_rows = [to_hop_record(r, trapi_model=trapi_model) for r in rows]
    write_jsonl(args.out, out_rows)
    print(f"Wrote {len(out_rows)} lines to {args.out}")


if __name__ == "__main__":
    main()

