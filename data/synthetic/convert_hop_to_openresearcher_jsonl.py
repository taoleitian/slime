#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any


_BOXED_RE = re.compile(r"^\\boxed\s*\{([\s\S]*?)\}\s*$")


def load_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # Some synthetic files may contain occasional non-JSON garbage lines.
                # Skip them to make conversion robust, but keep the signal data.
                continue
    return rows


def write_jsonl(path: str, records: list[dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def hop_chain_to_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, list):
        return "\n".join(str(x) for x in v)
    return str(v)


def maybe_boxed(s: Any, wrap: bool) -> str:
    s = "" if s is None else str(s)
    s = s.strip()
    if not wrap:
        return s
    if s.startswith("\\boxed"):
        return s
    return f"\\boxed{{{s}}}"


def strip_boxed(s: Any) -> str:
    s = "" if s is None else str(s)
    s = s.strip()
    m = _BOXED_RE.match(s)
    if m:
        return m.group(1).strip()
    return s


def build_record(
    orig: dict[str, Any],
    *,
    hop_label: str,
    data_source: str,
    ability: str,
    wrap_boxed: bool,
    keep_boxed_if_present: bool,
) -> dict[str, Any]:
    question = str(orig.get("question") or "").strip()

    ans = orig.get("answer")
    ans_str = "" if ans is None else str(ans).strip()
    if keep_boxed_if_present:
        # if answer already boxed, keep it; else maybe wrap
        ga = maybe_boxed(ans_str, wrap_boxed)
    else:
        # always strip boxed first, then maybe wrap
        ga = maybe_boxed(strip_boxed(ans_str), wrap_boxed)

    extra_info: dict[str, Any] = {
        "index": None,
        "split": "train",
        "provenance": f"synthetic_{hop_label}",
        "hop": hop_label,
        "hop_count": orig.get("hop_count"),
        "hop_chain": hop_chain_to_str(orig.get("hop_chain")),
        "docid": orig.get("docid"),
        "url": orig.get("url"),
    }
    if "trapi_model" in orig and orig.get("trapi_model") is not None:
        extra_info["trapi_model"] = orig["trapi_model"]
    for k in ("difficulty",):
        if k in orig and orig.get(k) is not None:
            extra_info[k] = orig[k]

    extra_info = {k: v for k, v in extra_info.items() if v is not None}

    rec_id = orig.get("docid")
    rec_id = str(rec_id) if rec_id not in (None, "") else ""

    return {
        "id": rec_id,
        "question": question,
        "golden_answers": [ga],
        "data_source": data_source,
        "prompt": [{"role": "user", "content": question}],
        "ability": ability,
        "reward_model": {"ground_truth": {"target": [ga]}, "style": "rule"},
        "extra_info": extra_info,
        "metadata": None,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True, help="Input hop jsonl path")
    p.add_argument("--out", required=True, help="Output OpenResearcher/judge_false style jsonl path")
    p.add_argument(
        "--hop-label",
        default="",
        help='extra_info["hop"] label (default inferred from input filename)',
    )
    p.add_argument("--data-source", default="open_researcher")
    p.add_argument("--ability", default="fact-reasoning")
    p.add_argument(
        "--wrap-boxed",
        action="store_true",
        help=r'Wrap golden_answers/targets with \boxed{...} if not already boxed',
    )
    p.add_argument(
        "--keep-boxed-if-present",
        action="store_true",
        help="If input answer is already boxed, keep it as-is (default: strip then apply --wrap-boxed).",
    )
    args = p.parse_args()

    hop_label = (args.hop_label or "").strip()
    if not hop_label:
        base = os.path.basename(args.inp)
        hop_label = base.replace(".jsonl", "").replace("_10k", "").replace("_1k", "") or "hop"

    rows = load_jsonl(args.inp)
    out_rows = [
        build_record(
            r,
            hop_label=hop_label,
            data_source=args.data_source,
            ability=args.ability,
            wrap_boxed=args.wrap_boxed,
            keep_boxed_if_present=args.keep_boxed_if_present,
        )
        for r in rows
    ]
    write_jsonl(args.out, out_rows)
    print(f"Wrote {len(out_rows)} lines to {args.out}")


if __name__ == "__main__":
    main()

