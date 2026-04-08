#!/usr/bin/env python3
"""Convert HotpotQA JSONL to Slime eval JSONL format.

Expected input row (OpenResearcher HotpotQA style):
  {
    "_id": "...",
    "question": "...",
    "answer": "...",
    "type": "...",
    "level": "..."
  }

Output row (compatible with --input-key prompt / --label-key reward_model):
  {
    "prompt": [{"role": "user", "content": "<question>"}],
    "reward_model": {"ground_truth": {"target": ["<answer>"]}},
    "metadata": {"source_id": "...", "type": "...", "level": "..."}
  }
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def convert_row(row: dict) -> dict | None:
    question = row.get("question")
    answer = row.get("answer")
    if not question or answer is None:
        return None

    return {
        "prompt": [{"role": "user", "content": str(question)}],
        "reward_model": {"ground_truth": {"target": [str(answer)]}},
        "metadata": {
            "source_id": row.get("_id"),
            "type": row.get("type"),
            "level": row.get("level"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert HotpotQA test JSONL into Slime eval JSONL format.")
    parser.add_argument("--input", required=True, help="Input HotpotQA JSONL path")
    parser.add_argument("--output", required=True, help="Output Slime-format JSONL path")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    converted = 0
    skipped = 0

    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            out_row = convert_row(row)
            if out_row is None:
                skipped += 1
                continue
            fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            converted += 1

    print(f"Converted: {converted}")
    print(f"Skipped:   {skipped}")
    print(f"Output:    {output_path}")


if __name__ == "__main__":
    main()
