#!/usr/bin/env python3
"""Aggregate cold-start shard files, filter correct trajectories, convert to SFT format.

Input:  shard_*.jsonl from a cold_start_shards_* directory
Output: train.jsonl + train.parquet

SFT record format (compatible with slime sft_rollout + distill_qwen loss mask):
{
  "messages": [
    {"role": "user",      "content": "<SYSTEM_PROMPT_BASE>\n\n<question>"},
    {"role": "assistant", "content": "<full trajectory response>"}
  ],
  "metadata": {
    "sample_idx": ...,
    "rollout_id": ...,
    "answer": ...,
    "num_tool_turns": ...,
    "search_r1_raw_reward": ...,
    "source_shard": ...
  }
}

Usage:
  python convert_shards_to_sft.py \
    --shards-dir /root/slime/data/synthetic/cold_start_shards_8b \
    --output-dir /root/slime/data/synthetic/cold_start_8b_sft
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

# Import system prompt and tools from search_agent_helpers if available,
# otherwise fall back to inline copies.
_SEARCH_R1_DIR = Path(__file__).resolve().parents[2] / "examples" / "search-r1"
if str(_SEARCH_R1_DIR) not in sys.path:
    sys.path.insert(0, str(_SEARCH_R1_DIR))

try:
    from search_agent_helpers import SYSTEM_PROMPT_BASE, SEARCH_TOOLS  # type: ignore
    print(f"Loaded SYSTEM_PROMPT_BASE and SEARCH_TOOLS from search_agent_helpers")
except ImportError:
    print("WARNING: could not import search_agent_helpers; using inline fallback")
    SYSTEM_PROMPT_BASE = (
        "You are a deep research assistant. Your core function is to conduct thorough, "
        "multi-source investigations into any topic. You must handle both broad, open-domain "
        "inquiries and queries within specialized academic fields. For every request, synthesize "
        "information from credible, diverse sources to deliver a comprehensive, accurate, and "
        "objective response. \n\nWhenever you need to solve a problem, first write down your "
        "reasoning and search plan inside <think> and </think> tags, then take action step by "
        "step.\n\nWhen you have gathered sufficient information and are ready to provide the "
        "definitive response, you must enclose the entire final answer within <answer></answer> tags."
    )
    SEARCH_TOOLS = None  # will be omitted from metadata if unavailable


def is_correct(obj: dict) -> bool:
    meta = obj.get("metadata", {})
    raw_r = meta.get("search_r1_raw_reward")
    if raw_r is not None:
        return float(raw_r) >= 1.0
    # fallback: EM comparison
    ma = (obj.get("model_answer") or "").strip().lower()
    gt = (obj.get("answer") or "").strip().lower()
    return bool(ma) and ma == gt


def convert(obj: dict) -> dict:
    meta = obj.get("metadata", {})
    question = (obj.get("question") or "").strip()
    response = (obj.get("response") or "").strip()
    out_meta = {
        "sample_idx":           obj.get("sample_idx"),
        "rollout_id":           obj.get("rollout_id"),
        "answer":               obj.get("answer"),
        "model_answer":         obj.get("model_answer"),
        "num_tool_turns":       meta.get("num_tool_turns"),
        "search_r1_raw_reward": meta.get("search_r1_raw_reward"),
        "response_length":      obj.get("response_length"),
        "source_shard":         obj.get("_source_shard"),
    }
    if SEARCH_TOOLS is not None:
        out_meta["tools"] = SEARCH_TOOLS
    # distill_qwen loss mask uses messages[:1] as prompt and messages[-1]["content"]
    # as response. So we put system + user together as a single user message so that
    # the full context (system prompt + question) is included in the prompt.
    prompt_content = SYSTEM_PROMPT_BASE.strip() + "\n\n" + question
    return {
        "messages": [
            {"role": "user",      "content": prompt_content},
            {"role": "assistant", "content": response},
        ],
        "metadata": out_meta,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shards-dir",  required=True,  help="Directory containing shard_*.jsonl files")
    p.add_argument("--output-dir",  required=True,  help="Output directory for train.jsonl / train.parquet")
    p.add_argument("--min-reward",  type=float, default=1.0, help="Min search_r1_raw_reward to keep (default: 1.0)")
    p.add_argument("--dedup",       action="store_true", default=True,
                   help="Deduplicate by (sample_idx, rollout_id) — keep first seen (default: on)")
    p.add_argument("--no-dedup",    dest="dedup", action="store_false")
    p.add_argument("--no-parquet",  action="store_true", help="Skip parquet output")
    args = p.parse_args()

    shard_files = sorted(glob.glob(os.path.join(args.shards_dir, "shard_*.jsonl")))
    if not shard_files:
        raise SystemExit(f"No shard_*.jsonl found in {args.shards_dir}")
    print(f"Found {len(shard_files)} shard files")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = skipped_json = filtered_wrong = dedup_dropped = 0
    seen: set[tuple] = set()
    records: list[dict] = []

    for fp in shard_files:
        shard_name = os.path.basename(fp)
        with open(fp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    skipped_json += 1
                    continue

                total += 1

                # dedup
                if args.dedup:
                    key = (obj.get("sample_idx"), obj.get("rollout_id"))
                    if key in seen:
                        dedup_dropped += 1
                        continue
                    seen.add(key)

                if not is_correct(obj):
                    filtered_wrong += 1
                    continue

                obj["_source_shard"] = shard_name
                records.append(convert(obj))

    print(f"Total lines:      {total}")
    print(f"JSON errors:      {skipped_json}")
    print(f"Dedup dropped:    {dedup_dropped}")
    print(f"Wrong (filtered): {filtered_wrong}")
    print(f"Correct (kept):   {len(records)}")
    if total - skipped_json - dedup_dropped > 0:
        denom = total - skipped_json - dedup_dropped
        print(f"Accuracy:         {len(records)}/{denom} = {100*len(records)/denom:.1f}%")

    # sort by sample_idx, rollout_id for reproducibility
    records.sort(key=lambda r: (
        r["metadata"].get("sample_idx") or 0,
        r["metadata"].get("rollout_id") or 0,
    ))

    jsonl_path = out_dir / "train.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Saved JSONL:  {jsonl_path}")

    if not args.no_parquet:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            # messages: list of structs
            msg_type = pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))
            msg_arr = pa.array([r["messages"] for r in records], type=msg_type)

            # metadata: store as JSON string (most portable)
            meta_arr = pa.array([json.dumps(r["metadata"], ensure_ascii=False) for r in records])

            table = pa.table({"messages": msg_arr, "metadata": meta_arr})
            parquet_path = out_dir / "train.parquet"
            pq.write_table(table, parquet_path)
            print(f"Saved parquet: {parquet_path}")
        except ImportError:
            print("pyarrow not installed, skipping parquet output")


if __name__ == "__main__":
    main()
