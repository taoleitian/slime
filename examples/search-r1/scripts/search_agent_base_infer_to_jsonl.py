#!/usr/bin/env python3
"""Run Qwen3-4B (base) with Search-R1 flow from search_agent.generate and write JSONL.

Uses the same multi-turn loop as training (tools + RETRIEVAL_URL), round-robins
requests across multiple SGLang /generate endpoints (one per GPU).

Prerequisites:
  - Per-GPU SGLang servers, e.g. bash examples/search-r1/scripts/start_sglang_per_gpu.sh
  - export TEACHER_INFER_URLS="http://127.0.0.1:13149/generate,..." (printed by the script above)
  - export RETRIEVAL_URL="http://localhost:8000/" (or your retrieval server)

Aligned with train/researcher/qwen4b_grpo.sh defaults (MODEL_DIR, PROMPT_DATA, rollout lengths).

Usage:
  MODEL_PATH=/data/users/leitian/models/Qwen3-4B \\
  TEACHER_INFER_URLS="http://127.0.0.1:13149/generate,http://127.0.0.1:13150/generate" \\
  RETRIEVAL_URL="http://localhost:8000/" \\
  python examples/search-r1/scripts/search_agent_base_infer_to_jsonl.py \\
    --prompt-data /path/to/train.parquet --output base_search.jsonl

  # JSONL input (e.g. openresearcher_train/judge_false_train.jsonl with \"prompt\" field)
  python examples/search-r1/scripts/search_agent_base_infer_to_jsonl.py \\
    --prompt-data data.jsonl --output out.jsonl

  By default appends to the last user message: \"The gold answer for your reference is: …\"
  (from reward_model.ground_truth.target). Use --no-gold-in-prompt to disable.

  Each JSONL line includes: original_prompt / prompt (dataset messages), rendered_initial_prompt
  (first-turn chat-template string), response (full multi-turn rollout text). Use --save-token-rollout
  to also write tokens and loss_mask.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import sys
from argparse import Namespace
from typing import Any

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None  # type: ignore

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SEARCH_R1_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
ROOT_DIR = os.path.abspath(os.path.join(SEARCH_R1_DIR, "..", ".."))
for p in [ROOT_DIR, SEARCH_R1_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from search_agent import generate
from slime.utils.http_utils import init_http_client
from slime.utils.types import Sample


def _parse_env_paths():
    data_dir = os.environ.get("DATA_DIR", "/data/users/leitian")
    prompt_data = os.environ.get("PROMPT_DATA")
    if not prompt_data:
        prompt_data = os.path.join(data_dir, "asearcher_en_no_math_train", "train.parquet")
    return data_dir, prompt_data


def load_prompts_from_parquet(path: str, prompt_key: str = "prompt", max_rows: int | None = None):
    if pq is None:
        raise SystemExit("Install pyarrow to read parquet: pip install pyarrow")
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


def load_prompts_from_jsonl(path: str, prompt_key: str = "prompt", max_rows: int | None = None):
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if max_rows is not None and n >= max_rows:
                return
            row = json.loads(line)
            prompt = row.get(prompt_key)
            if prompt is None:
                continue
            out = {"prompt": prompt, "reward_model": row.get("reward_model"), "row_index": n}
            if row.get("hint") is not None:
                out["hint"] = row["hint"]
            n += 1
            yield out


def load_prompts(path: str, prompt_key: str = "prompt", max_rows: int | None = None):
    lower = path.lower()
    if lower.endswith(".jsonl"):
        yield from load_prompts_from_jsonl(path, prompt_key=prompt_key, max_rows=max_rows)
    elif lower.endswith(".parquet"):
        yield from load_prompts_from_parquet(path, prompt_key=prompt_key, max_rows=max_rows)
    else:
        raise SystemExit(f"Unsupported prompt-data format (use .parquet or .jsonl): {path}")


def _safe_label(row: dict) -> dict | None:
    rm = row.get("reward_model")
    if isinstance(rm, dict) and isinstance(rm.get("ground_truth"), dict):
        return rm
    return {"ground_truth": {"target": ""}}


def _ground_truth_target_to_reference_text(ground_truth: Any) -> str | None:
    if not isinstance(ground_truth, dict):
        return None
    t = ground_truth.get("target")
    if t is None:
        return None
    if isinstance(t, (list, tuple)):
        parts = [str(x).strip() for x in t if x is not None and str(x).strip()]
        return ", ".join(parts) if parts else None
    s = str(t).strip()
    return s if s else None


def _reward_model_gold_text(reward_model: Any) -> str | None:
    if not isinstance(reward_model, dict):
        return None
    gt = reward_model.get("ground_truth")
    return _ground_truth_target_to_reference_text(gt if isinstance(gt, dict) else {})


def _inject_gold_reference_into_prompt(prompt: Any, gold_text: str) -> Any:
    """Append 'The gold answer for your reference is: …' to the last user turn (or string prompt)."""
    line = f"\n\nThe gold answer for your reference is: {gold_text}\n"
    if isinstance(prompt, list):
        messages = copy.deepcopy(prompt)
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                c = messages[i].get("content", "")
                if not isinstance(c, str):
                    c = str(c)
                messages[i]["content"] = c.rstrip() + line
                return messages
        messages.append({"role": "user", "content": line.strip() + "\n"})
        return messages
    if isinstance(prompt, str):
        return prompt.rstrip() + line
    return prompt


def _metadata_json(meta: dict) -> dict:
    """Omit keys duplicated at top level in each JSONL record."""
    out = dict(meta)
    out.pop("original_prompt", None)
    out.pop("rendered_prompt", None)
    return out


def _sample_to_jsonl_record(
    sample: Sample,
    row_index: int,
    *,
    save_token_rollout: bool = False,
) -> dict:
    """Serialize Sample after search_agent.generate.

    After generate(), sample.prompt is the *initial rendered string* (not dataset messages).
    The multi-turn trace (thinking, tool_call, tool_response, final answer) lives in sample.response.
    """
    meta = sample.metadata if isinstance(sample.metadata, dict) else {}
    original = meta.get("original_prompt")
    if original is None:
        original = sample.prompt if isinstance(sample.prompt, list) else None

    rec: dict[str, Any] = {
        # Dataset-side input (list of messages or str), after optional gold injection — NOT the chat-template string.
        "prompt": original,
        "original_prompt": original,
        # First-turn full rendered prompt string (system + tools + user + generation start).
        "rendered_initial_prompt": meta.get("rendered_prompt"),
        # Full model rollout text: all assistant steps + env (tool) text, same as training rollout transcript.
        "response": sample.response,
        "response_length": sample.response_length,
        "metadata": _metadata_json(meta),
        "reward_model": sample.label if isinstance(sample.label, dict) else None,
        "row_index": row_index,
        "status": sample.status.value if hasattr(sample.status, "value") else str(sample.status),
    }
    if save_token_rollout and getattr(sample, "tokens", None) is not None:
        rec["tokens"] = sample.tokens
    if save_token_rollout and getattr(sample, "loss_mask", None) is not None:
        rec["loss_mask"] = sample.loss_mask
    return rec


def _make_args(
    model_path: str,
    *,
    max_new_tokens: int,
    rollout_max_context_len: int,
    search_r1_max_turns: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> Namespace:
    return Namespace(
        hf_checkpoint=model_path,
        partial_rollout=False,
        ci_test=False,
        sglang_router_ip="127.0.0.1",
        sglang_router_port=13149,
        rollout_max_response_len=max_new_tokens,
        rollout_max_context_len=rollout_max_context_len,
        sglang_server_concurrency=1,
        rollout_num_gpus=1,
        rollout_num_gpus_per_engine=1,
        rollout_temperature=temperature,
        rollout_top_p=top_p,
        rollout_top_k=top_k,
        rollout_stop=[],
        rollout_stop_token_ids=None,
        rollout_skip_special_tokens=False,
        sglang_enable_deterministic_inference=False,
        n_samples_per_prompt=1,
        rollout_seed=42,
        sglang_dp_size=1,
        search_r1_max_turns=search_r1_max_turns,
        search_r1_use_hint=False,
        use_distributed_post=False,
    )


async def run_one(
    args: Namespace,
    row: dict,
    infer_url: str,
    sampling_params: dict,
    *,
    include_gold_in_prompt: bool = True,
) -> tuple[Sample, int]:
    metadata = {}
    if row.get("hint") is not None:
        metadata["hint"] = row["hint"]
    prompt = row["prompt"]
    if include_gold_in_prompt:
        gold = _reward_model_gold_text(row.get("reward_model"))
        if gold:
            prompt = _inject_gold_reference_into_prompt(prompt, gold)
    sample = Sample(
        prompt=prompt,
        label=_safe_label(row),
        metadata=metadata,
    )
    sample = await generate(args, sample, sampling_params, generate_url=infer_url)
    return sample, row.get("row_index", 0)


def main():
    _, default_prompt_data = _parse_env_paths()

    parser = argparse.ArgumentParser(
        description="search_agent.generate via multi-GPU SGLang → JSONL (base model collection)."
    )
    parser.add_argument(
        "--prompt-data",
        default=default_prompt_data,
        help="Input .parquet or .jsonl with a prompt field (default: PROMPT_DATA env or ASearcher train.parquet)",
    )
    parser.add_argument("--prompt-key", default="prompt", help="Column/key for prompt (default: prompt)")
    parser.add_argument(
        "--output",
        default="base_model_search_agent.jsonl",
        help="Output JSONL path",
    )
    parser.add_argument(
        "--infer-urls",
        default=os.environ.get(
            "TEACHER_INFER_URLS",
            "http://127.0.0.1:13149/generate,http://127.0.0.1:13150/generate,"
            "http://127.0.0.1:13151/generate,http://127.0.0.1:13152/generate,"
            "http://127.0.0.1:13153/generate,http://127.0.0.1:13154/generate,"
            "http://127.0.0.1:13155/generate,http://127.0.0.1:13156/generate",
        ),
        help="Comma-separated SGLang /generate URLs (env TEACHER_INFER_URLS)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get(
            "MODEL_PATH",
            os.path.join(os.environ.get("MODEL_DIR", "/data/users/leitian/models"), "Qwen3-4B"),
        ),
        help="HF model path for tokenizer (same as base checkpoint; default: MODEL_DIR/Qwen3-4B)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="Per-step max new tokens (default: 2048, like qwen4b_grpo rollout)")
    parser.add_argument(
        "--rollout-max-context-len",
        type=int,
        default=24000,
        help="Max context tokens (default: 24000, like qwen4b_grpo)",
    )
    parser.add_argument("--search-r1-max-turns", type=int, default=10, help="Max tool turns (default: 10)")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (default: 1.0, match GRPO rollout)")
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--max-samples", type=int, default=None, help="Limit number of prompts")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Parallel samples (default: 8; keep ≤ number of SGLang workers to avoid overload)",
    )
    parser.add_argument(
        "--no-gold-in-prompt",
        action="store_true",
        help="Do not append the reference answer from reward_model.ground_truth to the user prompt.",
    )
    parser.add_argument(
        "--save-token-rollout",
        action="store_true",
        help="Also save tokens and loss_mask lists (large; same as training rollout tensors).",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.prompt_data):
        print(f"Error: prompt data not found: {args.prompt_data}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isdir(args.model):
        print(f"Error: model path not found: {args.model}", file=sys.stderr)
        sys.exit(1)

    infer_urls = [u.strip() for u in args.infer_urls.split(",") if u.strip()]
    if not infer_urls:
        print("Error: at least one --infer-urls required", file=sys.stderr)
        sys.exit(1)

    if not os.environ.get("RETRIEVAL_URL"):
        print(
            "Warning: RETRIEVAL_URL is not set; browser.search may use search_agent default (127.0.0.1:8000).",
            file=sys.stderr,
        )

    rows = list(load_prompts(args.prompt_data, prompt_key=args.prompt_key, max_rows=args.max_samples))
    total = len(rows)
    print(f"Loaded {total} prompts from {args.prompt_data}", file=sys.stderr)
    print(f"SGLang endpoints: {len(infer_urls)}", file=sys.stderr)
    if total == 0:
        print("No rows to run.", file=sys.stderr)
        return

    run_args = _make_args(
        args.model,
        max_new_tokens=args.max_new_tokens,
        rollout_max_context_len=args.rollout_max_context_len,
        search_r1_max_turns=args.search_r1_max_turns,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )
    # search_agent.post() uses slime global httpx client; must init like rollout (infer_openresearcher_sft_tool_traj.py).
    run_args.sglang_server_concurrency = max(1, int(args.concurrency))
    init_http_client(run_args)

    sampling_params = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)

    async def run_chunk(chunk: list[tuple[int, dict]]) -> list[dict]:
        sem = asyncio.Semaphore(args.concurrency)

        async def one(global_idx: int, row: dict) -> dict:
            url = infer_urls[global_idx % len(infer_urls)]
            async with sem:
                sample, row_index = await run_one(
                    run_args,
                    row,
                    url,
                    sampling_params,
                    include_gold_in_prompt=not args.no_gold_in_prompt,
                )
                return _sample_to_jsonl_record(
                    sample,
                    row_index,
                    save_token_rollout=args.save_token_rollout,
                )

        return await asyncio.gather(*[one(i, r) for i, r in chunk])

    # Chunk to bound memory (avoid one task per row for huge datasets).
    chunk_size = max(1, args.concurrency * 4)
    out_path = args.output
    written = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for start in range(0, total, chunk_size):
            chunk_rows = [(i, rows[i]) for i in range(start, min(start + chunk_size, total))]
            records = asyncio.run(run_chunk(chunk_rows))
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += len(records)
            f.flush()
            print(f"Wrote {written}/{total} → {out_path}", file=sys.stderr)

    print(f"Done. Output: {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
