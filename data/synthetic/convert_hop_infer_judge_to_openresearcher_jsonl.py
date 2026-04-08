#!/usr/bin/env python3
"""
Merge synthetic hop source jsonl (docid, question, answer, hop_chain, hop_count, ...)
with infer+judge jsonl (sample_index, model_response, judge_*, ...).

Output lines match the OpenResearcher / judge_false_train style:
  id, question, golden_answers, data_source, prompt, ability, reward_model, extra_info

extra_info includes hop label, hop_count, hop_chain, docid, url, provenance, judge fields,
and optionally model_response.

Example:
  python convert_hop_infer_judge_to_openresearcher_jsonl.py \\
    --source-hop data/synthetic/hop/3hop_10k.jsonl \\
    --infer-judge data/synthetic/hop/3hop_10k_infer_judge.jsonl \\
    --out data/synthetic/hop/3hop_10k_openresearcher_style.jsonl \\
    --hop-label 3hop

  # Only rows with judge_correct == false:
  ... --only-judge-false --out data/synthetic/hop/3hop_10k_judge_false_only.jsonl

  # Only rows with pass@8 EM failure (pass_at_n_em_check == 0):
  ... --only-pass-at-n-false --out data/synthetic/hop/3hop_10k_pass8_false_only.jsonl

  # Training-friendly (no judge/model/vllm fields in extra_info; no metadata key):
  ... --minimal --out data/synthetic/hop/3hop_10k_openresearcher_minimal.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any


def load_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def maybe_boxed(s: str, wrap: bool) -> str:
    s = str(s).strip()
    if not wrap:
        return s
    if "\\boxed" in s or s.startswith("\\boxed"):
        return s
    return f"\\boxed{{{s}}}"


def build_record(
    orig: dict[str, Any],
    infer: dict[str, Any],
    *,
    hop_label: str,
    data_source: str,
    ability: str,
    wrap_boxed: bool,
    include_model_response: bool,
    include_vllm_raw: bool,
    minimal_extra: bool,
) -> dict[str, Any]:
    question = str(infer.get("question") or orig.get("question") or "").strip()
    # golden_answers: prefer infer (already list); else [answer]
    ga = infer.get("golden_answers")
    if ga is None:
        a = orig.get("answer")
        ga = [a] if a is not None else []
    if not isinstance(ga, list):
        ga = [ga]
    ga_str = [maybe_boxed(str(x), wrap_boxed) for x in ga]

    targets = list(ga_str)

    idx = infer.get("sample_index")
    if idx is None:
        idx = 0

    extra: dict[str, Any] = {
        "index": int(idx) if isinstance(idx, int) or str(idx).isdigit() else idx,
        "split": "train",
        "hop": hop_label,
        "hop_count": orig.get("hop_count"),
        "hop_chain": orig.get("hop_chain"),
        "docid": orig.get("docid"),
        "url": orig.get("url"),
        "provenance": f"synthetic_{hop_label}_infer_judge",
    }
    if not minimal_extra:
        for k in ("judge_correct", "judge_raw", "judge_reason", "judge_error"):
            if k in infer and infer[k] is not None:
                extra[k] = infer[k]

        if include_model_response and "model_response" in infer:
            extra["model_response"] = infer["model_response"]
        if include_vllm_raw and infer.get("vllm_raw") is not None:
            extra["vllm_raw"] = infer["vllm_raw"]
        if "vllm_endpoint" in infer:
            extra["vllm_endpoint"] = infer["vllm_endpoint"]
        if "backend" in infer:
            extra["backend"] = infer["backend"]

    docid = orig.get("docid")
    rec_id = str(docid) if docid not in (None, "") else f"{hop_label}_{idx}"

    rec: dict[str, Any] = {
        "id": rec_id,
        "question": question,
        "golden_answers": ga_str,
        "data_source": data_source,
        "prompt": [{"role": "user", "content": question}],
        "ability": ability,
        "reward_model": {
            "ground_truth": {"target": targets},
            "style": "rule",
        },
        "extra_info": extra,
    }
    if not minimal_extra:
        rec["metadata"] = None
    return rec


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--source-hop",
        required=True,
        help="Original hop jsonl (e.g. 3hop_10k.jsonl with hop_chain, hop_count, answer, ...)",
    )
    p.add_argument(
        "--infer-judge",
        required=True,
        help="infer_openresearcher_train + judge output jsonl",
    )
    p.add_argument("--out", required=True, help="Output jsonl path")
    p.add_argument(
        "--hop-label",
        default="",
        help='Label stored in extra_info["hop"], e.g. "3hop". Default: infer from --source-hop filename',
    )
    p.add_argument("--data-source", default="open_researcher")
    p.add_argument("--ability", default="fact-reasoning")
    p.add_argument(
        "--wrap-boxed",
        action="store_true",
        help=r'Wrap golden_answers / reward targets as \boxed{...} if not already boxed',
    )
    p.add_argument(
        "--no-model-response",
        action="store_true",
        help="Omit model_response from extra_info (default: include it)",
    )
    p.add_argument(
        "--include-vllm-raw",
        action="store_true",
        help="Include vllm_raw in extra_info (large)",
    )
    p.add_argument(
        "--only-judge-false",
        action="store_true",
        help='Only output rows where infer line has "judge_correct": false (skip true / missing / null)',
    )
    p.add_argument(
        "--only-pass-at-n-false",
        action="store_true",
        help='Only output rows where infer line has "pass_at_n_em_check" == 0 (skip 1 / missing / null).',
    )
    p.add_argument(
        "--minimal",
        action="store_true",
        help="Training-friendly extra_info: drop judge_*, model_response, vllm_*; omit top-level metadata",
    )
    args = p.parse_args()

    hop_label = args.hop_label.strip()
    if not hop_label:
        base = os.path.basename(args.source_hop)
        hop_label = base.replace(".jsonl", "").replace("_10k", "").replace("_1k", "") or "hop"

    source_rows = load_jsonl(args.source_hop)
    infer_rows = load_jsonl(args.infer_judge)

    if len(source_rows) != len(infer_rows):
        print(
            f"WARNING: line count mismatch source={len(source_rows)} infer_judge={len(infer_rows)}. "
            "Joining by sample_index / position."
        )

    include_mr = not args.no_model_response

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    n = 0
    skipped = 0
    with open(args.out, "w", encoding="utf-8") as out_f:
        for pos, infer in enumerate(infer_rows):
            if args.only_judge_false and infer.get("judge_correct") is not False:
                skipped += 1
                continue
            if args.only_pass_at_n_false:
                pass_n = infer.get("pass_at_n_em_check")
                try:
                    pass_n_int = int(pass_n)
                except (TypeError, ValueError):
                    pass_n_int = None
                if pass_n_int != 0:
                    skipped += 1
                    continue
            idx = infer.get("sample_index", pos)
            if isinstance(idx, int) and 0 <= idx < len(source_rows):
                orig = source_rows[idx]
            elif pos < len(source_rows):
                orig = source_rows[pos]
            else:
                raise SystemExit(
                    f"ERROR: no source row for infer line pos={pos} sample_index={idx!r}"
                )

            rec = build_record(
                orig,
                infer,
                hop_label=hop_label,
                data_source=args.data_source,
                ability=args.ability,
                wrap_boxed=args.wrap_boxed,
                include_model_response=include_mr,
                include_vllm_raw=args.include_vllm_raw,
                minimal_extra=args.minimal,
            )
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1

    msg = f"Wrote {n} lines to {args.out}"
    if args.only_judge_false:
        msg += f" (skipped {skipped} lines: judge_correct is not false)"
    elif args.only_pass_at_n_false:
        msg += f' (skipped {skipped} lines: pass_at_n_em_check is not 0)'
    print(msg)


if __name__ == "__main__":
    main()
