#!/usr/bin/env python3
"""
Split jsonl into train and test: test = last --test-size lines, train = the rest.

Optional --clean: keep only hop / bookkeeping keys in extra_info (same idea as
convert_hop_infer_judge_to_openresearcher_jsonl.py --minimal): index, split,
provenance, hop, hop_count, hop_chain, docid, url, trapi_model. Drops judge_*,
model_response, vllm_*, backend, and any other extras. Removes top-level metadata.

Example:
  python split_jsonl_train_test_tail.py \\
    --in data/synthetic/hop/foo.jsonl \\
    --out-dir data/synthetic/hop/3hop \\
    --test-size 1000

  python split_jsonl_train_test_tail.py ... --clean

  # Infer jsonl (infer_openresearcher_train): drop rows where pass@k has any EM hit
  python split_jsonl_train_test_tail.py ... --drop-pass-at-n-hit
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any

# extra_info keys kept after --clean (hop metadata + line bookkeeping; matches convert_hop --minimal)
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


def _pass_at_n_has_hit(rec: dict[str, Any]) -> bool:
    """True if pass_at_n_em_check indicates at least one of k samples matched (pass@k success)."""
    v = rec.get("pass_at_n_em_check")
    try:
        return int(v) == 1
    except (TypeError, ValueError):
        return False


def clean_openresearcher_record(rec: dict[str, Any]) -> dict[str, Any]:
    ex = rec.get("extra_info") or {}
    out_ex = {k: v for k, v in ex.items() if k in EXTRA_INFO_HOP_WHITELIST}
    out = dict(rec)
    out["extra_info"] = out_ex
    out.pop("metadata", None)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--test-size", type=int, default=1000)
    p.add_argument(
        "--train-name",
        default="train.jsonl",
        help="Filename under out-dir",
    )
    p.add_argument(
        "--test-name",
        default="test.jsonl",
        help="Filename under out-dir",
    )
    p.add_argument(
        "--clean",
        action="store_true",
        help="extra_info whitelist: only hop/index/split/provenance/docid/url/...; drop judge_*, model, vllm; drop metadata.",
    )
    p.add_argument(
        "--drop-pass-at-n-hit",
        action="store_true",
        help="For infer jsonl: remove rows where pass_at_n_em_check==1 (at least one of k EM-correct); keep only all-fail (pass@k miss).",
    )
    args = p.parse_args()

    rows: list[dict[str, Any]] = []
    with open(args.inp, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    if args.drop_pass_at_n_hit:
        before = len(rows)
        rows = [r for r in rows if not _pass_at_n_has_hit(r)]
        print(
            f"Dropped {before - len(rows)} rows with pass_at_n_em_check==1; "
            f"kept {len(rows)} (pass@k all-fail only)."
        )

    if args.clean:
        rows = [clean_openresearcher_record(r) for r in rows]

    n = len(rows)
    if n < args.test_size:
        raise SystemExit(
            f"ERROR: only {n} lines, need at least --test-size={args.test_size}"
        )

    test_size = args.test_size
    train_rows = rows[:-test_size]
    test_rows = rows[-test_size:]

    os.makedirs(args.out_dir, exist_ok=True)
    train_path = os.path.join(args.out_dir, args.train_name)
    test_path = os.path.join(args.out_dir, args.test_name)

    with open(train_path, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(test_path, "w", encoding="utf-8") as f:
        for r in test_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Total lines (after split): {n}")
    if args.clean:
        print("Applied --clean (extra_info hop whitelist + metadata dropped).")
    print(f"Train: {len(train_rows)} -> {train_path}")
    print(f"Test:  {len(test_rows)} -> {test_path}")


if __name__ == "__main__":
    main()
