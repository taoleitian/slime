#!/usr/bin/env python3
"""Compute reverse KL statistics for assistant tokens inside <tool_call> vs. other assistant tokens.

This script is a lightweight, statistics-only wrapper around the offline reverse-KL
logic, without any visualization. It:

- Reads a rollout JSONL (prompt, response, response_length).
- Uses sglang HTTP servers to obtain per-token logprobs for student and teacher.
- Computes reverse KL (student || teacher) over the assistant response tokens.
- Splits response tokens into:
  - tokens inside <tool_call>...</tool_call>
  - remaining assistant tokens
- Prints aggregate statistics for these two segments.

User content is not printed; only assistant response tokens are examined via the
per-token reverse-KL values and the <tool_call> markup in the response text.

Example:
  python scripts/compute_toolcall_kl_stats.py \\
    rollout_0600.jsonl \\
    --student-model /path/to/Qwen3-4B \\
    --student-url http://127.0.0.1:30000/generate \\
    --teacher-url http://127.0.0.1:30001/generate
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from compute_rollout_reverse_kl_offline import (
    compute_reverse_kl_per_sample,
    compute_toolcall_segment_kl,
    load_records,
    _run_offline_logprobs_sglang_async,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute reverse KL statistics for assistant <tool_call> tokens "
            "vs remaining assistant tokens using sglang backends."
        )
    )
    parser.add_argument("jsonl", type=Path, help="Path to rollout JSONL (prompt, response, response_length)")
    parser.add_argument(
        "--student-model",
        required=True,
        help="HuggingFace path for the student model tokenizer (vocab shared with teacher).",
    )
    parser.add_argument(
        "--student-url",
        required=True,
        help="sglang HTTP endpoint for the student model (e.g. http://127.0.0.1:30000/generate).",
    )
    parser.add_argument(
        "--teacher-url",
        required=True,
        help="sglang HTTP endpoint for the teacher model (e.g. http://127.0.0.1:30001/generate).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Max number of samples to process from the JSONL (default: all).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=32768,
        help="Max sequence length for tokenizer / sglang input_ids.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="HTTP timeout in seconds for each sglang request.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Maximum number of concurrent sglang requests.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.jsonl.exists():
        print(f"File not found: {args.jsonl}", file=sys.stderr)
        return 1

    records = load_records(args.jsonl)
    if not records:
        print("No records in JSONL.", file=sys.stderr)
        return 1

    if args.max_samples is not None and args.max_samples > 0:
        records = records[: args.max_samples]
        print(f"Processing first {len(records)} samples.", file=sys.stderr)

    print(f"Loading tokenizer from {args.student_model} ...", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)

    print(
        f"Using sglang backends: student={args.student_url}, teacher={args.teacher_url}",
        file=sys.stderr,
    )
    records = asyncio.run(
        _run_offline_logprobs_sglang_async(
            records,
            tokenizer,
            args.student_url,
            args.teacher_url,
            max_length=args.max_length,
            timeout=args.timeout,
            concurrency=args.concurrency,
            only_indices=None,
            progress=True,
        )
    )

    records, mean_rkl_list, sum_rkl_list, all_token_rkl = compute_reverse_kl_per_sample(records)
    tool_token_rkl, non_tool_token_rkl = compute_toolcall_segment_kl(
        records,
        tokenizer,
        max_length=args.max_length,
    )

    print("=== Reverse KL (student || teacher) statistics ===")
    print(f"Total samples: {len(records)}")
    valid_mean = [x for x in mean_rkl_list if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if valid_mean:
        print(
            f"Per-sample mean reverse KL (all assistant tokens): "
            f"mean = {np.mean(valid_mean):.6f}, std = {np.std(valid_mean):.6f}"
        )

    if all_token_rkl:
        arr = np.array(all_token_rkl)
        arr = arr[np.isfinite(arr)]
        if len(arr) > 0:
            print(
                f"Per-token reverse KL (all assistant tokens): "
                f"mean = {np.mean(arr):.6f}, std = {np.std(arr):.6f}, count = {len(arr)}"
            )

    if tool_token_rkl:
        arr_tool = np.array(tool_token_rkl)
        arr_tool = arr_tool[np.isfinite(arr_tool)]
        if len(arr_tool) > 0:
            print(
                f"Per-token reverse KL (assistant <tool_call> tokens): "
                f"mean = {np.mean(arr_tool):.6f}, std = {np.std(arr_tool):.6f}, count = {len(arr_tool)}"
            )
    else:
        print("No assistant tokens inside <tool_call>...</tool_call> were found.")

    if non_tool_token_rkl:
        arr_nt = np.array(non_tool_token_rkl)
        arr_nt = arr_nt[np.isfinite(arr_nt)]
        if len(arr_nt) > 0:
            print(
                f"Per-token reverse KL (assistant non-<tool_call> tokens): "
                f"mean = {np.mean(arr_nt):.6f}, std = {np.std(arr_nt):.6f}, count = {len(arr_nt)}"
            )

    # Per-sample progress-style summary so you can track how many have finished.
    print("\n=== Per-sample summary (assistant tokens) ===")
    for idx, rec in enumerate(records):
        mean_all = rec.get("reverse_kl_mean")
        mean_tool = rec.get("reverse_kl_tool_mean")
        n_tool = rec.get("reverse_kl_tool_n_tokens", 0)
        mean_non_tool = rec.get("reverse_kl_non_tool_mean")
        n_non_tool = rec.get("reverse_kl_non_tool_n_tokens", 0)
        print(
            f"[sample {idx}] "
            f"mean_all={mean_all!r}, "
            f"tool_mean={mean_tool!r} (n={n_tool}), "
            f"non_tool_mean={mean_non_tool!r} (n={n_non_tool})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

