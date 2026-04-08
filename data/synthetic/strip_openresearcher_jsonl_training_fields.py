#!/usr/bin/env python3
"""
Remove infer/judge noise from OpenResearcher-style jsonl (e.g. after convert_hop_infer_judge).

By default, extra_info is reduced to a hop whitelist only (same as
split_jsonl_train_test_tail.py --clean / convert_hop_infer_judge --minimal):
index, split, provenance, hop, hop_count, hop_chain, docid, url, trapi_model.

Removes top-level key: metadata.

Use --blacklist-only to only drop judge_*/model/vllm fields but keep other extra_info keys.

Example:
  python strip_openresearcher_jsonl_training_fields.py \\
    --in data/synthetic/hop/3hop_10k_openresearcher_judge_false_only.jsonl \\
    --out data/synthetic/hop/3hop_10k_openresearcher_clean.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any

DROP_EXTRA = frozenset(
    {
        "judge_correct",
        "judge_raw",
        "judge_reason",
        "judge_error",
        "model_response",
        "vllm_raw",
        "vllm_endpoint",
        "backend",
    }
)

EXTRA_INFO_HOP_WHITELIST = frozenset(
    {
        "index",
        "split",
        "provenance",
        "hop",
        "hop_count",
        "hop_chain",
        "docid",
        "url",
        "trapi_model",
    }
)


def clean_record_blacklist(rec: dict[str, Any]) -> dict[str, Any]:
    ex = dict(rec.get("extra_info") or {})
    for k in DROP_EXTRA:
        ex.pop(k, None)
    out = dict(rec)
    out["extra_info"] = ex
    out.pop("metadata", None)
    return out


def clean_record_hop_whitelist(rec: dict[str, Any]) -> dict[str, Any]:
    ex = rec.get("extra_info") or {}
    out_ex = {k: v for k, v in ex.items() if k in EXTRA_INFO_HOP_WHITELIST}
    out = dict(rec)
    out["extra_info"] = out_ex
    out.pop("metadata", None)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--blacklist-only",
        action="store_true",
        help="Only drop judge_*/model/vllm keys from extra_info (legacy behavior). Default: hop whitelist.",
    )
    args = p.parse_args()

    clean = clean_record_blacklist if args.blacklist_only else clean_record_hop_whitelist

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    n = 0
    with open(args.inp, encoding="utf-8") as inf, open(args.out, "w", encoding="utf-8") as outf:
        for line in inf:
            line = line.strip()
            if not line:
                continue
            rec = clean(json.loads(line))
            outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(f"Wrote {n} lines to {args.out}")


if __name__ == "__main__":
    main()
