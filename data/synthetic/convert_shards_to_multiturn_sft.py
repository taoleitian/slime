#!/usr/bin/env python3
"""Convert cold-start shard files to proper multi-turn SFT format.

Unlike convert_shards_to_sft.py (which stuffs the entire trajectory into a
single assistant message), this script reconstructs the real multi-turn dialog
that matches the rollout format:

  [system]    system prompt + tools
  [user]      question
  [assistant] <think>...</think>\n<tool_call>...</tool_call>
  [tool]      tool response
  [assistant] <think>...</think>\n<tool_call>...</tool_call>
  [tool]      tool response
  ...
  [assistant] <think>...</think>\n<answer>...</answer>

This makes SFT training format consistent with GRPO rollout inference format,
so the model learns when and how to finalize with <answer>.

Usage:
  python convert_shards_to_multiturn_sft.py \
    --shards-dir /root/slime/data/synthetic/cold_start_shards_8b \
    --output-dir /root/slime/data/synthetic/cold_start_8b_sft_multiturn
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

_SEARCH_R1_DIR = Path(__file__).resolve().parents[2] / "examples" / "search-r1"
if str(_SEARCH_R1_DIR) not in sys.path:
    sys.path.insert(0, str(_SEARCH_R1_DIR))

try:
    from search_agent_helpers import SYSTEM_PROMPT_BASE, SEARCH_TOOLS  # type: ignore
    print("Loaded SYSTEM_PROMPT_BASE and SEARCH_TOOLS from search_agent_helpers")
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
    SEARCH_TOOLS = None


# Splits response on tool-response boundaries produced by the sglang chat template.
# Each tool block looks like:
#   <|im_start|>tool\n<tool_response>\n{content}\n</tool_response>\n<|im_end|>\n<|im_start|>assistant\n
_TOOL_RESPONSE_RE = re.compile(
    r"<\|im_start\|>tool\n<tool_response>\n(.*?)\n</tool_response>\n<\|im_end\|>\n<\|im_start\|>assistant\n",
    re.DOTALL,
)


def parse_response_to_turns(response: str) -> list[dict]:
    """Split a flat trajectory string into alternating assistant/tool messages."""
    parts = _TOOL_RESPONSE_RE.split(response)
    messages = []
    for i, part in enumerate(parts):
        role = "assistant" if i % 2 == 0 else "tool"
        content = part.strip()
        if content:
            messages.append({"role": role, "content": content})
    return messages


def build_system_prompt(tools: list | None) -> str:
    if not tools:
        return SYSTEM_PROMPT_BASE.strip()
    tools_str = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
    return (
        SYSTEM_PROMPT_BASE.strip()
        + f"\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        f"You are provided with function signatures within <tools></tools> XML tags:\n"
        f"<tools>\n{tools_str}\n</tools>\n\n"
        f"For each function call, return a json object with function name and arguments within "
        f"<tool_call></tool_call> XML tags:\n"
        f"<tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>"
    )


def is_correct(obj: dict) -> bool:
    meta = obj.get("metadata", {})
    raw_r = meta.get("search_r1_raw_reward")
    if raw_r is not None:
        return float(raw_r) >= 1.0
    ma = (obj.get("model_answer") or "").strip().lower()
    gt = (obj.get("answer") or "").strip().lower()
    return bool(ma) and ma == gt


def convert(obj: dict, system_prompt: str) -> dict | None:
    meta = obj.get("metadata", {})
    question = (obj.get("question") or "").strip()
    response = (obj.get("response") or "").strip()

    turns = parse_response_to_turns(response)
    if not turns:
        return None

    # Verify last turn is assistant with <answer>
    last = turns[-1]
    if last["role"] != "assistant" or "<answer>" not in last["content"]:
        return None

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": question},
        *turns,
    ]

    return {
        "messages": messages,
        "metadata": {
            "sample_idx":           obj.get("sample_idx"),
            "rollout_id":           obj.get("rollout_id"),
            "answer":               obj.get("answer"),
            "model_answer":         obj.get("model_answer"),
            "num_tool_turns":       meta.get("num_tool_turns"),
            "search_r1_raw_reward": meta.get("search_r1_raw_reward"),
            "response_length":      obj.get("response_length"),
            "source_shard":         obj.get("_source_shard"),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shards-dir",  required=True)
    p.add_argument("--output-dir",  required=True)
    p.add_argument("--min-reward",  type=float, default=1.0)
    p.add_argument("--no-dedup",    dest="dedup", action="store_false", default=True)
    p.add_argument("--no-parquet",  action="store_true")
    args = p.parse_args()

    shard_files = sorted(glob.glob(os.path.join(args.shards_dir, "shard_*.jsonl")))
    if not shard_files:
        raise SystemExit(f"No shard_*.jsonl found in {args.shards_dir}")
    print(f"Found {len(shard_files)} shard files")

    system_prompt = build_system_prompt(SEARCH_TOOLS)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = skipped_json = filtered_wrong = dedup_dropped = parse_failed = 0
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
                rec = convert(obj, system_prompt)
                if rec is None:
                    parse_failed += 1
                    continue
                records.append(rec)

    records.sort(key=lambda r: (
        r["metadata"].get("sample_idx") or 0,
        r["metadata"].get("rollout_id") or 0,
    ))

    jsonl_path = out_dir / "train.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    denom = total - skipped_json - dedup_dropped
    print(f"Total lines:      {total}")
    print(f"JSON errors:      {skipped_json}")
    print(f"Dedup dropped:    {dedup_dropped}")
    print(f"Wrong (filtered): {filtered_wrong}")
    print(f"Parse failed:     {parse_failed}")
    print(f"Correct (kept):   {len(records)}")
    if denom > 0:
        print(f"Accuracy:         {len(records)}/{denom} = {100*len(records)/denom:.1f}%")
    print(f"Saved JSONL:  {jsonl_path}")

    if not args.no_parquet:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            msg_fields = [
                pa.field("role",    pa.string()),
                pa.field("content", pa.string()),
            ]
            msg_type = pa.list_(pa.struct(msg_fields))
            msg_arr  = pa.array([r["messages"] for r in records], type=msg_type)
            meta_arr = pa.array([json.dumps(r["metadata"], ensure_ascii=False) for r in records])

            table = pa.table({"messages": msg_arr, "metadata": meta_arr})
            parquet_path = out_dir / "train.parquet"
            pq.write_table(table, parquet_path)
            print(f"Saved parquet: {parquet_path}")
        except ImportError:
            print("pyarrow not installed, skipping parquet output")


if __name__ == "__main__":
    main()
