#!/usr/bin/env python3
"""Run teacher model single-shot inference via SGLang and write results to JSONL.

Reads prompt data from the same parquet as qwen4b_aworld_opd_orm_alpha.sh
(DATA_DIR / PROMPT_DATA), sends each prompt to one of the teacher SGLang
servers (round-robin), and writes one JSON object per line to --output.

This script does NOT run the Search-R1 « generate with search » loop (no
tool_call → search → tool_response). For full multi-turn search trajectory,
use teacher_generate_with_search_to_jsonl.py instead.

Max generation length is 8192 by default (overridable with --max-new-tokens).

Usage:
  # Start 8 teacher servers first (see start_teacher_sglang_8_servers.sh)
  bash examples/search-r1/scripts/start_teacher_sglang_8_servers.sh

  # Infer and write JSONL (default: PROMPT_DATA from env or $DATA_DIR/asearcher_en_no_math_train/train.parquet)
  python examples/search-r1/scripts/teacher_infer_to_jsonl.py --output teacher_infer.jsonl

  # Custom paths
  DATA_DIR=/data/users/leitian PROMPT_DATA=/data/users/leitian/asearcher_en_no_math_train/train.parquet \\
  python examples/search-r1/scripts/teacher_infer_to_jsonl.py --output teacher_infer.jsonl --max-new-tokens 8192
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

try:
    import aiohttp
except ImportError:
    raise SystemExit("Install aiohttp: pip install aiohttp")

try:
    import pyarrow.parquet as pq
except ImportError:
    raise SystemExit("Install pyarrow: pip install pyarrow")

# Repo root for slime and transformers
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from transformers import AutoTokenizer


def _parse_env_paths():
    data_dir = os.environ.get("DATA_DIR", "/data/users/leitian")
    prompt_data = os.environ.get("PROMPT_DATA")
    if not prompt_data:
        prompt_data = os.path.join(data_dir, "asearcher_en_no_math_train", "train.parquet")
    return data_dir, prompt_data


def load_prompts_from_parquet(path: str, prompt_key: str = "prompt", max_rows: int | None = None):
    """Yield dict rows from parquet; each row must have prompt_key (list of messages)."""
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
            yield {"prompt": prompt, "reward_model": row.get("reward_model"), "row_index": n - 1}


def build_prompt_text(messages: list[dict], tokenizer) -> str:
    """Build single prompt string with chat template (add_generation_prompt=True)."""
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        add_special_tokens=True,
    )


async def generate_one(
    session: aiohttp.ClientSession,
    url: str,
    prompt_text: str,
    max_new_tokens: int,
    temperature: float,
    timeout_sec: float = 300,
) -> dict:
    """Call SGLang /generate with text prompt; return full response dict."""
    payload = {
        "text": prompt_text,
        "sampling_params": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "skip_special_tokens": False,
        },
        "return_logprob": True,
    }
    async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout_sec)) as resp:
        resp.raise_for_status()
        return await resp.json()


async def run_batch(
    rows: list[dict],
    tokenizer,
    teacher_urls: list[str],
    max_new_tokens: int,
    temperature: float,
    semaphore: asyncio.Semaphore,
    timeout_sec: float,
) -> list[dict]:
    """Run inference for a batch of rows; round-robin across teacher_urls."""
    async with aiohttp.ClientSession() as session:
        tasks = []
        for i, row in enumerate(rows):
            url = teacher_urls[i % len(teacher_urls)]
            prompt_text = build_prompt_text(row["prompt"], tokenizer)

            async def do_one(r, u, pt):
                async with semaphore:
                    out = await generate_one(session, u, pt, max_new_tokens, temperature, timeout_sec)
                    return r, pt, out

            tasks.append(do_one(row, url, prompt_text))

        results = await asyncio.gather(*tasks, return_exceptions=True)
        out_list = []
        for r in results:
            if isinstance(r, Exception):
                raise r
            row, prompt_text, resp = r
            response_text = resp.get("text", "")
            meta = resp.get("meta_info", {})
            output_logprobs = meta.get("output_token_logprobs")
            response_length = len(output_logprobs) if output_logprobs is not None else None
            if response_length is None and response_text:
                # Approximate by tokenizing if server didn't return logprobs
                response_length = len(tokenizer.encode(response_text, add_special_tokens=False))

            out_list.append({
                "prompt": row["prompt"],
                "prompt_text": prompt_text,
                "response": response_text,
                "response_length": response_length,
                "reward_model": row.get("reward_model"),
                "row_index": row.get("row_index"),
            })
        return out_list


def main():
    data_dir, default_prompt_data = _parse_env_paths()

    parser = argparse.ArgumentParser(
        description="Teacher inference via SGLang and write JSONL (same DATA_DIR/PROMPT_DATA as qwen4b_aworld_opd_orm_alpha.sh)."
    )
    parser.add_argument(
        "--prompt-data",
        default=default_prompt_data,
        help=f"Input parquet path (default: PROMPT_DATA or {default_prompt_data})",
    )
    parser.add_argument(
        "--output",
        default="teacher_infer.jsonl",
        help="Output JSONL path (default: teacher_infer.jsonl)",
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
        help="Comma-separated teacher SGLang /generate URLs (default: 8 ports 13149..13156)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("TEACHER_MODEL_PATH", os.path.join(os.environ.get("MODEL_DIR", "/data/users/leitian/models"), "Qwen3-32B-AWorld")),
        help="Teacher model path (for tokenizer only; inference is on SGLang servers)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=8192,
        help="Max new tokens per generation (default: 8192)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0 for greedy)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit number of samples to infer (default: all)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Concurrent requests per batch (default: 32)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300,
        help="Request timeout in seconds (default: 300)",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.prompt_data):
        print(f"Error: prompt data not found: {args.prompt_data}", file=sys.stderr)
        sys.exit(1)

    teacher_urls = [u.strip() for u in args.teacher_urls.split(",") if u.strip()]
    if not teacher_urls:
        print("Error: at least one --teacher-urls required", file=sys.stderr)
        sys.exit(1)
    print(f"Teacher URLs: {len(teacher_urls)} endpoints", file=sys.stderr)
    print(f"Loading tokenizer from {args.model} ...", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    rows = list(load_prompts_from_parquet(args.prompt_data, max_rows=args.max_samples))
    total = len(rows)
    print(f"Loaded {total} prompts from {args.prompt_data}", file=sys.stderr)
    if total == 0:
        print("No rows to infer.", file=sys.stderr)
        return

    semaphore = asyncio.Semaphore(args.batch_size)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)

    with open(args.output, "w", encoding="utf-8") as f:
        for start in range(0, total, args.batch_size):
            batch = rows[start : start + args.batch_size]
            batch_results = asyncio.run(
                run_batch(
                    batch,
                    tokenizer,
                    teacher_urls,
                    args.max_new_tokens,
                    args.temperature,
                    semaphore,
                    args.timeout,
                )
            )
            for rec in batch_results:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"Wrote {min(start + args.batch_size, total)}/{total} to {args.output}", file=sys.stderr)

    print(f"Done. Output: {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
