#!/usr/bin/env python3
"""Run teacher model with full Search-R1 « generate with search » and write JSONL.

Uses the same multi-turn flow as generate_with_search_qwen3.py: system prompt + tools,
generate → parse <tool_call> → search (RETRIEVAL_URL) → inject <tool_response> → generate
until <answer>...</answer> or max_turns. Reads from the same parquet as
qwen4b_aworld_opd_orm_alpha.sh (DATA_DIR / PROMPT_DATA), round-robins across 8 teacher
SGLang URLs, max_new_tokens 8192 per step.

Requires:
  - 8 teacher SGLang servers (e.g. start_teacher_sglang_8_servers.sh)
  - RETRIEVAL_URL for search (e.g. http://localhost:8000/)

Usage:
  bash examples/search-r1/scripts/start_teacher_sglang_8_servers.sh
  export RETRIEVAL_URL="http://localhost:8000/"
  cd examples/search-r1 && python scripts/teacher_generate_with_search_to_jsonl.py --output teacher_search.jsonl

  # From repo root with path set
  DATA_DIR=/data/users/leitian PROMPT_DATA=... \\
  python examples/search-r1/scripts/teacher_generate_with_search_to_jsonl.py --output teacher_search.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

try:
    import pyarrow.parquet as pq
except ImportError:
    raise SystemExit("Install pyarrow: pip install pyarrow")

# Repo root and examples/search-r1 for imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SEARCH_R1_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
ROOT_DIR = os.path.abspath(os.path.join(SEARCH_R1_DIR, ".."))
for p in [ROOT_DIR, SEARCH_R1_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

# Import after path setup (generate_with_search_qwen3 lives in examples/search-r1)
from generate_with_search_qwen3 import generate, SEARCH_R1_CONFIGS
from slime.utils.types import Sample


def _parse_env_paths():
    data_dir = os.environ.get("DATA_DIR", "/data/users/leitian")
    prompt_data = os.environ.get("PROMPT_DATA")
    if not prompt_data:
        prompt_data = os.path.join(data_dir, "asearcher_en_no_math_train", "train.parquet")
    return data_dir, prompt_data


def load_prompts_from_parquet(path: str, prompt_key: str = "prompt", max_rows: int | None = None):
    """Yield dict rows from parquet; each row has prompt_key (list of messages).
    Passes through 'hint' when present so teacher eval can include it in the prompt.
    """
    pf = pq.ParquetFile(path)
    n = 0
    for batch in pf.iter_batches():
        for row in batch.to_pylist():
            if max_rows is not None and n >= max_rows:
                return
            prompt = row.get(prompt_key)
            if prompt is None:
                continue
            n += 1
            out = {"prompt": prompt, "reward_model": row.get("reward_model"), "row_index": n - 1}
            if row.get("hint") is not None:
                out["hint"] = row["hint"]
            yield out


def _sample_to_jsonl_record(sample: Sample, row_index: int) -> dict:
    """Serialize Sample after generate-with-search to a JSONL-serializable dict."""
    return {
        "prompt": sample.prompt if isinstance(sample.prompt, list) else [{"role": "user", "content": sample.prompt}],
        "response": sample.response,
        "response_length": sample.response_length,
        "metadata": sample.metadata,
        "reward_model": sample.label if isinstance(sample.label, dict) else None,
        "row_index": row_index,
        "status": sample.status.value if hasattr(sample.status, "value") else str(sample.status),
    }


def _make_args(teacher_model_path: str, max_new_tokens: int, use_hint: bool = False) -> argparse.Namespace:
    """Minimal args for GenerateState and generate_with_search_qwen3.generate()."""
    from argparse import Namespace

    return Namespace(
        hf_checkpoint=teacher_model_path,
        partial_rollout=False,
        sglang_router_ip="127.0.0.1",
        sglang_router_port=13149,
        rollout_max_response_len=max_new_tokens,
        sglang_server_concurrency=1,
        rollout_num_gpus=1,
        rollout_num_gpus_per_engine=1,
        rollout_temperature=0.0,
        rollout_top_p=1.0,
        rollout_top_k=-1,
        rollout_stop=[],
        rollout_stop_token_ids=None,
        rollout_skip_special_tokens=False,
        sglang_enable_deterministic_inference=False,
        n_samples_per_prompt=1,
        rollout_seed=42,
        sglang_dp_size=1,
        search_r1_use_hint=use_hint,
    )


async def run_one(
    args: argparse.Namespace,
    row: dict,
    teacher_url: str,
    sampling_params: dict,
) -> tuple[Sample, int]:
    """Run generate-with-search for one row on the given teacher URL."""
    metadata = {}
    if row.get("hint") is not None:
        metadata["hint"] = row["hint"]
    sample = Sample(
        prompt=row["prompt"],
        label=row.get("reward_model"),
        metadata=metadata,
    )
    sample = await generate(args, sample, sampling_params, generate_url=teacher_url)
    return sample, row.get("row_index", 0)


def main():
    data_dir, default_prompt_data = _parse_env_paths()

    parser = argparse.ArgumentParser(
        description="Teacher generate-with-search (Search-R1) and write JSONL."
    )
    parser.add_argument(
        "--prompt-data",
        default=default_prompt_data,
        help=f"Input parquet (default: PROMPT_DATA or {default_prompt_data})",
    )
    parser.add_argument(
        "--output",
        default="teacher_search.jsonl",
        help="Output JSONL path (default: teacher_search.jsonl)",
    )
    parser.add_argument(
        "--teacher-urls",
        default=os.environ.get(
            "TEACHER_INFER_URLS",
            "http://127.0.0.1:13149/generate,http://127.0.0.1:13150/generate,"
            "http://127.0.0.1:13151/generate,http://127.0.0.1:13152/generate,"
            "http://127.0.0.1:13153/generate,http://127.0.0.1:13154/generate,"
            "http://127.0.0.1:13155/generate,http://127.0.0.1:13156/generate",
        ),
        help="Comma-separated teacher SGLang /generate URLs",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get(
            "TEACHER_MODEL_PATH",
            os.path.join(os.environ.get("MODEL_DIR", "/data/users/leitian/models"), "Qwen3-32B-AWorld"),
        ),
        help="Teacher model path (tokenizer + GenerateState)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=8192,
        help="Max new tokens per generation step (default: 8192)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit number of samples (default: all)",
    )
    parser.add_argument(
        "--search-r1-use-hint",
        action="store_true",
        default=False,
        help="If set, append dataset 'hint' to the prompt for teacher generate (same as --search-r1-use-hint in rollout).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of samples to run in parallel (default: 1; increase with care for search load)",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.prompt_data):
        print(f"Error: prompt data not found: {args.prompt_data}", file=sys.stderr)
        sys.exit(1)

    teacher_urls = [u.strip() for u in args.teacher_urls.split(",") if u.strip()]
    if not teacher_urls:
        print("Error: at least one --teacher-urls required", file=sys.stderr)
        sys.exit(1)

    if not os.environ.get("RETRIEVAL_URL"):
        print("Warning: RETRIEVAL_URL not set; search steps will fail unless backend uses a default.", file=sys.stderr)

    rows = list(load_prompts_from_parquet(args.prompt_data, max_rows=args.max_samples))
    total = len(rows)
    print(f"Loaded {total} prompts from {args.prompt_data}", file=sys.stderr)
    if total == 0:
        print("No rows to run.", file=sys.stderr)
        return

    run_args = _make_args(args.model, args.max_new_tokens, use_hint=getattr(args, "search_r1_use_hint", False))
    sampling_params = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)

    async def run_all():
        sem = asyncio.Semaphore(args.concurrency)
        done = []

        async def one(idx: int):
            row = rows[idx]
            url = teacher_urls[idx % len(teacher_urls)]
            async with sem:
                sample, row_index = await run_one(run_args, row, url, sampling_params)
                return _sample_to_jsonl_record(sample, row_index)

        tasks = [one(i) for i in range(total)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for i, r in enumerate(results):
            if isinstance(r, Exception):
                raise r
            done.append(r)
        return done

    records = asyncio.run(run_all())

    with open(args.output, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} records to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
