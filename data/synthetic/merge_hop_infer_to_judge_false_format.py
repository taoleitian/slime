#!/usr/bin/env python3
"""
Merge hop source jsonl + infer_openresearcher_train jsonl into judge_false_train-style lines:

  id, question, golden_answers, data_source, prompt, ability, reward_model,
  extra_info (hop metadata only), metadata

Does not include model_response / responses / judge_* (infer-only fields).

Example:
  python merge_hop_infer_to_judge_false_format.py \\
    --source-hop data/synthetic/hop/2hop_10k.jsonl \\
    --infer data/synthetic/hop/2hop_10k_infer_em_pass8.jsonl \\
    --out data/synthetic/hop/2hop_10k_judge_false_format.jsonl \\
    --hop-label 2hop

  # train/test: test = last 1000 lines; extra_info["split"] set to train|test
  python merge_hop_infer_to_judge_false_format.py ... \\
    --out-dir data/synthetic/hop/2hop_jf_split --test-size 1000

  python ... --only-pass-at-n-false   # keep rows where pass_at_n_em_check == 0

  # Split train / test (test = last --test-size rows, same as split_jsonl_train_test_tail.py)
  python merge_hop_infer_to_judge_false_format.py ... \\
    --out-dir data/synthetic/hop/out --test-size 1000

  # Match open_researcher-style id = str(docid) and omit extra_info[\"index\"]:
  python merge_hop_infer_to_judge_false_format.py ... --id-from-docid --no-extra-index \\
    --provenance synthetic_1hop --hop-label 1hop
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


def hop_chain_to_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, list):
        return "\n".join(str(x) for x in v)
    return str(v)


def build_judge_false_style_record(
    orig: dict[str, Any],
    infer: dict[str, Any],
    *,
    hop_label: str,
    data_source: str,
    ability: str,
    id_prefix: str,
    provenance: str,
    id_from_docid: bool = False,
    include_extra_index: bool = True,
) -> dict[str, Any]:
    question = str(infer.get("question") or orig.get("question") or "").strip()
    ga = infer.get("golden_answers")
    if ga is None:
        a = orig.get("answer")
        ga = [a] if a is not None else []
    if not isinstance(ga, list):
        ga = [ga]
    ga_str = [str(x) for x in ga]
    targets = list(ga_str)

    idx = infer.get("sample_index")
    if idx is None:
        idx = 0
    try:
        idx_int = int(idx)
    except (TypeError, ValueError):
        idx_int = 0

    if id_from_docid:
        docid_for_id = orig.get("docid")
        rec_id = (
            str(docid_for_id)
            if docid_for_id not in (None, "")
            else f"{id_prefix}_{idx_int}"
        )
    else:
        rec_id = f"{id_prefix}_{idx_int}"

    extra_info: dict[str, Any] = {}
    if include_extra_index:
        extra_info["index"] = idx_int
    extra_info.update(
        {
            "split": "train",
            "provenance": provenance,
            "hop": hop_label,
            "hop_count": orig.get("hop_count"),
            "hop_chain": hop_chain_to_str(orig.get("hop_chain")),
            "docid": orig.get("docid"),
            "url": orig.get("url"),
        }
    )
    if "trapi_model" in orig and orig.get("trapi_model") is not None:
        extra_info["trapi_model"] = orig["trapi_model"]

    # Drop None values in extra_info for a cleaner file (optional keys omitted).
    extra_info = {k: v for k, v in extra_info.items() if v is not None}

    return {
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
        "extra_info": extra_info,
        "metadata": None,
    }


def with_extra_split(rec: dict[str, Any], split: str) -> dict[str, Any]:
    out = dict(rec)
    ex = dict(out.get("extra_info") or {})
    ex["split"] = split
    out["extra_info"] = ex
    return out


def write_jsonl(path: str, records: list[dict[str, Any]]) -> None:
    d = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source-hop", required=True, help="Hop jsonl (hop_chain, hop_count, answer, ...)")
    p.add_argument(
        "--infer",
        required=True,
        dest="infer_path",
        help="infer_openresearcher_train.py output jsonl (sample_index, golden_answers, question, ...)",
    )
    p.add_argument(
        "--out",
        default="",
        help="Single merged jsonl (use when --test-size is 0, or optional full dump when splitting)",
    )
    p.add_argument(
        "--hop-label",
        default="",
        help='extra_info["hop"]; default from --source-hop basename',
    )
    p.add_argument("--data-source", default="open_researcher")
    p.add_argument("--ability", default="fact-reasoning")
    p.add_argument(
        "--id-prefix",
        default="judge_false",
        help='id = "{prefix}_{sample_index}"',
    )
    p.add_argument(
        "--provenance",
        default="",
        help='extra_info["provenance"]. Default: synthetic_{hop_label}_infer',
    )
    p.add_argument(
        "--id-from-docid",
        action="store_true",
        help='Set top-level "id" to str(source hop docid) when present; else "{id_prefix}_{sample_index}".',
    )
    p.add_argument(
        "--no-extra-index",
        action="store_true",
        help='Omit extra_info["index"] (closer to some open_researcher exports).',
    )
    p.add_argument(
        "--only-pass-at-n-false",
        action="store_true",
        help='Keep rows where pass_at_n_em_check == 0 only',
    )
    p.add_argument(
        "--test-size",
        type=int,
        default=0,
        help="If > 0, split: train = all but last N rows, test = last N. Requires --out-dir.",
    )
    p.add_argument(
        "--out-dir",
        default="",
        help="Directory for train.jsonl / test.jsonl when --test-size > 0.",
    )
    p.add_argument("--train-name", default="train.jsonl", help="Under --out-dir when splitting")
    p.add_argument("--test-name", default="test.jsonl", help="Under --out-dir when splitting")
    args = p.parse_args()

    if args.test_size > 0 and not (args.out_dir or "").strip():
        raise SystemExit("ERROR: --out-dir is required when --test-size > 0")
    if args.test_size <= 0 and not (args.out or "").strip():
        raise SystemExit("ERROR: --out is required when --test-size is 0")

    hop_label = args.hop_label.strip()
    if not hop_label:
        base = os.path.basename(args.source_hop)
        hop_label = base.replace(".jsonl", "").replace("_10k", "").replace("_1k", "") or "hop"

    provenance = args.provenance.strip() or f"synthetic_{hop_label}_infer"

    source_rows = load_jsonl(args.source_hop)
    infer_rows = load_jsonl(args.infer_path)

    if len(source_rows) != len(infer_rows):
        print(
            f"WARNING: line count mismatch source={len(source_rows)} infer={len(infer_rows)}. "
            "Joining by sample_index / position."
        )

    records: list[dict[str, Any]] = []
    skipped = 0
    for pos, infer in enumerate(infer_rows):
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

        rec = build_judge_false_style_record(
            orig,
            infer,
            hop_label=hop_label,
            data_source=args.data_source,
            ability=args.ability,
            id_prefix=args.id_prefix,
            provenance=provenance,
            id_from_docid=bool(args.id_from_docid),
            include_extra_index=not bool(args.no_extra_index),
        )
        records.append(rec)

    n = len(records)

    if args.test_size > 0:
        if n < args.test_size:
            raise SystemExit(
                f"ERROR: only {n} merged lines, need at least --test-size={args.test_size}"
            )
        test_size = args.test_size
        train_recs = [with_extra_split(r, "train") for r in records[:-test_size]]
        test_recs = [with_extra_split(r, "test") for r in records[-test_size:]]
        out_dir = os.path.abspath(args.out_dir.strip())
        os.makedirs(out_dir, exist_ok=True)
        train_path = os.path.join(out_dir, args.train_name)
        test_path = os.path.join(out_dir, args.test_name)
        write_jsonl(train_path, train_recs)
        write_jsonl(test_path, test_recs)
        msg = (
            f"Split merged {n} lines: train {len(train_recs)} -> {train_path}, "
            f"test {len(test_recs)} -> {test_path}"
        )
        if (args.out or "").strip():
            write_jsonl(args.out.strip(), records)
            msg += f"; also wrote full {n} lines -> {args.out.strip()}"
    else:
        write_jsonl(args.out.strip(), records)
        msg = f"Wrote {n} lines to {args.out.strip()}"

    if args.only_pass_at_n_false:
        msg += f" (skipped {skipped} infer lines: pass_at_n_em_check != 0)"
    print(msg)


if __name__ == "__main__":
    main()
