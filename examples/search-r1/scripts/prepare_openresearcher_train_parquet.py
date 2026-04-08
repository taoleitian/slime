#!/usr/bin/env python3
"""Convert HuggingFace OpenResearcher/OpenResearcher-Dataset to train.parquet.

This produces a parquet compatible with slime Search-R1 training:
  - prompt: list of messages [{"role": "user", "content": "<question>"}]
  - reward_model: {"ground_truth": {"target": ["<answer>", ...]}}

Additionally, it preserves identifiers and raw fields for debugging / bookkeeping:
  - qid: string
  - question: string
  - answer: list<string> (normalized)

Example:
  pip install datasets pyarrow
  python examples/search-r1/scripts/prepare_openresearcher_train_parquet.py \
    --output /data/nq_hotpotqa_train/train.parquet
"""

from __future__ import annotations

import argparse
import os
from typing import Any

try:
    import pyarrow as pa
except ImportError:
    raise SystemExit("Install pyarrow: pip install pyarrow")

try:
    from datasets import load_dataset
except ImportError:
    raise SystemExit("Install datasets: pip install datasets")


def _first_present(d: dict[str, Any], keys: list[str]) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _normalize_answers(x: Any) -> list[str] | None:
    if x is None:
        return None
    if isinstance(x, str):
        s = x.strip()
        return [s] if s else None
    if isinstance(x, (list, tuple)):
        out: list[str] = []
        for a in x:
            if a is None:
                continue
            if isinstance(a, str):
                s = a.strip()
                if s:
                    out.append(s)
            else:
                s = str(a).strip()
                if s:
                    out.append(s)
        return out or None
    # fall back to string cast
    s = str(x).strip()
    return [s] if s else None


def _extract_qid(ex: dict[str, Any]) -> str | None:
    qid = _first_present(ex, ["qid", "question_id", "id", "_id", "uid"])
    if qid is not None:
        return str(qid)
    extra = ex.get("extra_info")
    if isinstance(extra, dict):
        qid = _first_present(extra, ["qid", "question_id", "id", "_id", "uid"])
        if qid is not None:
            return str(qid)
    return None


def _extract_question(ex: dict[str, Any]) -> str | None:
    q = _first_present(ex, ["question", "query", "prompt"])
    if q is not None:
        q = str(q).strip()
        return q if q else None
    extra = ex.get("extra_info")
    if isinstance(extra, dict):
        q = _first_present(extra, ["question", "query", "prompt"])
        if q is not None:
            q = str(q).strip()
            return q if q else None
    return None


def _extract_answers(ex: dict[str, Any]) -> list[str] | None:
    # common layouts: answer, answers, ground_truth, extra_info.ground_truth, extra_info.answer(s)
    a = _first_present(ex, ["answer", "answers", "ground_truth", "gold", "target"])
    ans = _normalize_answers(a)
    if ans is not None:
        return ans
    extra = ex.get("extra_info")
    if isinstance(extra, dict):
        a = _first_present(extra, ["answer", "answers", "ground_truth", "gold", "target"])
        ans = _normalize_answers(a)
        if ans is not None:
            return ans
    return None


def main() -> None:
    p = argparse.ArgumentParser(description="Convert OpenResearcher HF dataset to train.parquet")
    p.add_argument(
        "--dataset",
        default="OpenResearcher/OpenResearcher-Dataset",
        help="HuggingFace dataset name",
    )
    p.add_argument(
        "--split",
        default="train",
        help="Dataset split to use",
    )
    p.add_argument(
        "--output",
        default="openresearcher_train/train.parquet",
        help="Output path (dir will be created); default: openresearcher_train/train.parquet",
    )
    p.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional limit on number of examples to write",
    )
    args = p.parse_args()

    print(f"Loading {args.dataset} split={args.split} ...")
    ds = load_dataset(args.dataset, 'seed_42', split=args.split)

    qids: list[str] = []
    questions: list[str] = []
    answers_list: list[list[str]] = []
    prompts: list[list[dict[str, str]]] = []
    reward_models: list[dict[str, Any]] = []

    skipped = 0
    for i, ex in enumerate(ds):
        if args.max_rows is not None and len(prompts) >= args.max_rows:
            break

        qid = _extract_qid(ex) or f"{args.split}-{i}"
        question = _extract_question(ex)
        answers = _extract_answers(ex)
        if question is None or answers is None:
            skipped += 1
            continue

        qids.append(qid)
        questions.append(question)
        answers_list.append(answers)
        prompts.append([{"role": "user", "content": question}])
        reward_models.append({"ground_truth": {"target": answers}})

    print(f"Collected {len(prompts)} samples (skipped {skipped} missing question/answer).")

    # PyArrow schema: keep the same core fields as ASearcher parquet, plus qid/question/answer.
    prompt_type = pa.list_(
        pa.struct(
            [
                ("role", pa.string()),
                ("content", pa.string()),
            ]
        )
    )
    reward_model_type = pa.struct(
        [
            (
                "ground_truth",
                pa.struct(
                    [
                        ("target", pa.list_(pa.string())),
                    ]
                ),
            ),
        ]
    )

    table = pa.table(
        {
            "qid": pa.array(qids, type=pa.string()),
            "question": pa.array(questions, type=pa.string()),
            "answer": pa.array(answers_list, type=pa.list_(pa.string())),
            "prompt": pa.array(prompts, type=prompt_type),
            "reward_model": pa.array(reward_models, type=reward_model_type),
        }
    )

    out_path = args.output
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    pa.parquet.write_table(table, out_path)
    print(f"Wrote {out_path}")

    # Read-back sanity check (slime expects prompt/reward_model; extra columns are fine)
    pf = pa.parquet.ParquetFile(out_path)
    first_batch = next(pf.iter_batches())
    row = first_batch.to_pylist()[0]
    assert "prompt" in row and "reward_model" in row
    assert isinstance(row["prompt"], list) and len(row["prompt"]) >= 1
    assert row["prompt"][0]["role"] in ("user", "system", "assistant")
    assert "target" in row["reward_model"]["ground_truth"]
    assert "qid" in row
    print("Read-back check OK.")


if __name__ == "__main__":
    main()

