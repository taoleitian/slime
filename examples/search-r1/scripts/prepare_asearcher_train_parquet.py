#!/usr/bin/env python3
"""Convert HuggingFace ASearcher_en_no-math_Qwen3-8B-reject-sample to train.parquet.

Output format matches slime rollout data: --input-key prompt, --label-key reward_model.
Each row has:
  - prompt: list of messages [{"role": "user", "content": "<question>"}]
  - reward_model: {"ground_truth": {"target": ["<answer>"]}}

Run from repo root (or set PYTHONPATH to include examples/search-r1).
  pip install datasets pyarrow
  python examples/search-r1/scripts/prepare_asearcher_train_parquet.py [--output /data/asearcher_en_no_math_train/train.parquet]
"""

from __future__ import annotations

import argparse
import os

try:
    import pyarrow as pa
except ImportError:
    raise SystemExit("Install pyarrow: pip install pyarrow")

try:
    from datasets import load_dataset
except ImportError:
    raise SystemExit("Install datasets: pip install datasets")


def main():
    p = argparse.ArgumentParser(description="Convert ASearcher HF dataset to train.parquet")
    p.add_argument(
        "--dataset",
        default="aidenjhwu/ASearcher_en_no-math_Qwen3-8B-reject-sample",
        help="HuggingFace dataset name",
    )
    p.add_argument(
        "--split",
        default="train",
        help="Dataset split to use",
    )
    p.add_argument(
        "--output",
        default="asearcher_en_no_math_train/train.parquet",
        help="Output path (dir will be created); default: asearcher_en_no_math_train/train.parquet",
    )
    args = p.parse_args()

    print(f"Loading {args.dataset} split={args.split} ...")
    ds = load_dataset(args.dataset, split=args.split)

    # Build rows in the format slime expects (same as nq_hotpotqa_train/train.parquet)
    prompts = []   # list of list of {role, content}
    reward_models = []  # list of {ground_truth: {target: [str]}}

    for ex in ds:
        question = ex["extra_info"]["question"]
        gt = ex["extra_info"]["ground_truth"]
        if gt is None:
            continue
        prompts.append([{"role": "user", "content": question}])
        reward_models.append({"ground_truth": {"target": [gt]}})

    print(f"Collected {len(prompts)} samples (skipped null ground_truth).")

    # PyArrow schema so that to_pylist() returns native dicts/lists
    prompt_type = pa.list_(
        pa.struct([
            ("role", pa.string()),
            ("content", pa.string()),
        ])
    )
    reward_model_type = pa.struct([
        ("ground_truth", pa.struct([
            ("target", pa.list_(pa.string())),
        ])),
    ])

    prompt_arr = pa.array(prompts, type=prompt_type)
    reward_arr = pa.array(reward_models, type=reward_model_type)

    table = pa.table({"prompt": prompt_arr, "reward_model": reward_arr})

    out_path = args.output
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    pa.parquet.write_table(table, out_path)
    print(f"Wrote {out_path}")

    # Sanity check: read back one row
    pf = pa.parquet.ParquetFile(out_path)
    first_batch = next(pf.iter_batches())
    row = first_batch.to_pylist()[0]
    assert "prompt" in row and "reward_model" in row
    assert isinstance(row["prompt"], list) and len(row["prompt"]) == 1
    assert row["prompt"][0]["role"] == "user"
    assert "target" in row["reward_model"]["ground_truth"]
    print("Read-back check OK.")


if __name__ == "__main__":
    main()
