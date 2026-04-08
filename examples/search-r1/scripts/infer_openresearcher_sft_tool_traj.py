#!/usr/bin/env python3
"""Generate tool-calling trajectories from OpenResearcher SFT JSONL.

Default behavior:
- Read first 1000 samples from openresearcher_sft/train.jsonl
- Use question text as user prompt
- Run search_agent.generate (browser.search/open/find tool setting)
- max_turns=40
- Round-robin requests across multiple SGLang /generate URLs
- Write JSONL records for distillation
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import re
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

# Add repo paths for imports
SCRIPT_DIR = Path(__file__).resolve().parent
SEARCH_R1_DIR = SCRIPT_DIR.parent
ROOT_DIR = SEARCH_R1_DIR.parent.parent
for p in (str(ROOT_DIR), str(SEARCH_R1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from search_agent_helpers import extract_exact_answer  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Infer tool-calling trajectories from OpenResearcher SFT data.",
    )
    parser.add_argument(
        "--input",
        default=str(ROOT_DIR / "openresearcher_sft" / "train.jsonl"),
        help="Input JSONL path (default: openresearcher_sft/train.jsonl)",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT_DIR / "openresearcher_sft" / "tool_trajectory_top1000.jsonl"),
        help="Output JSONL path",
    )
    parser.add_argument(
        "--response-output",
        default="",
        help=(
            "Optional plain-text output path. "
            "If set, writes one model response (full multi-turn trajectory text) per line."
        ),
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("TEACHER_MODEL_PATH", ""),
        help="HF model path for tokenizer/chat template (required)",
    )
    parser.add_argument(
        "--teacher-urls",
        default=os.environ.get("TEACHER_INFER_URLS", ""),
        help=(
            "Comma-separated SGLang /generate URLs. "
            "If empty, will use http://127.0.0.1:{base_port..base_port+num_servers-1}/generate"
        ),
    )
    parser.add_argument("--base-port", type=int, default=13149, help="Default base port")
    parser.add_argument("--num-servers", type=int, default=8, help="Default number of servers")
    parser.add_argument("--max-samples", type=int, default=1000, help="How many samples to process")
    parser.add_argument("--start-index", type=int, default=0, help="Start index in input JSONL")
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of data shards (default: 1, i.e. no sharding)",
    )
    parser.add_argument(
        "--shard-id",
        type=int,
        default=0,
        help="Current shard id in [0, num_shards-1] (default: 0)",
    )
    parser.add_argument("--max-turns", type=int, default=40, help="max_turns for tool interaction")
    parser.add_argument(
        "--max-total-input-tokens",
        type=int,
        default=32000,
        help="Max total context tokens (prompt + trajectory) sent to model each step",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=4096,
        help="Max new tokens per step for each model generation call",
    )
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=1.0, help="Sampling top_p")
    parser.add_argument("--top-k", type=int, default=20, help="Sampling top_k")
    parser.add_argument("--concurrency", type=int, default=8, help="Task concurrency")
    parser.add_argument(
        "--rollouts-per-sample",
        type=int,
        default=16,
        help="Number of rollouts per sample (default: 16)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from output JSONL by skipping existing sample_idx",
    )
    parser.add_argument(
        "--include-ref-url",
        action="store_true",
        default=False,
        help="Prepend the 'url' field from input data to the user prompt as a reference hint.",
    )
    parser.add_argument(
        "--generate-module",
        default=os.environ.get("SEARCH_R1_GENERATE_MODULE", "search_agent"),
        help=(
            "Python module name that provides generate/reward functions "
            "(default: search_agent). Use search_agent_api for GPT API backend."
        ),
    )
    return parser.parse_args()


def build_default_teacher_urls(base_port: int, num_servers: int) -> list[str]:
    return [f"http://127.0.0.1:{base_port + i}/generate" for i in range(num_servers)]


def parse_teacher_urls(raw: str, base_port: int, num_servers: int) -> list[str]:
    urls = [u.strip() for u in raw.split(",") if u.strip()]
    if urls:
        return urls
    return build_default_teacher_urls(base_port, num_servers)


def make_rollout_args(
    model_path: str, max_turns: int, max_new_tokens: int, max_total_input_tokens: int
) -> argparse.Namespace:
    return Namespace(
        hf_checkpoint=model_path,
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
        use_distributed_post=False,
        num_gpus_per_node=1,
        rollout_max_context_len=max_total_input_tokens,
        search_r1_max_turns=max_turns,
    )


def _requires_model_path(generate_module: str) -> bool:
    # API-first search_agent_api does not need local HF tokenizer state.
    return generate_module != "search_agent_api"


def extract_question(record: dict[str, Any]) -> str | None:
    q = record.get("question")
    if isinstance(q, str) and q.strip():
        return q.strip()

    messages = record.get("messages")
    if isinstance(messages, list):
        for msg in reversed(messages):
            if not isinstance(msg, dict):
                continue
            if msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    return None


def extract_trajectory_events(response: str) -> list[dict[str, Any]]:
    # Keep a compact structured trajectory for distillation/debug.
    # Prefer XML function-call structure; keep JSON parser as compatibility fallback.
    pattern = re.compile(
        r"<tool_call>\s*(.*?)\s*</tool_call>|<tool_response>\s*(.*?)\s*</tool_response>|<answer>(.*?)</answer>",
        re.DOTALL,
    )
    events: list[dict[str, Any]] = []
    for matched in pattern.finditer(response):
        tool_call_raw, tool_resp_text, answer_text = matched.groups()
        if tool_call_raw is not None:
            raw = tool_call_raw.strip()
            # XML function style
            fn_match = re.search(r"<function=([^>\n]+)>\s*(.*?)\s*</function>", raw, re.DOTALL)
            if fn_match:
                name = fn_match.group(1).strip()
                body = fn_match.group(2)
                args: dict[str, str] = {}
                for p in re.finditer(
                    r"<parameter=([^>\n]+)>\s*(.*?)\s*</parameter>", body, re.DOTALL
                ):
                    args[p.group(1).strip()] = p.group(2).strip()
                events.append({"type": "tool_call", "name": name, "arguments": args})
                continue

            # JSON fallback
            call_payload: dict[str, Any] | str
            try:
                call_payload = json.loads(raw)
            except json.JSONDecodeError:
                call_payload = raw
            events.append({"type": "tool_call", "content": call_payload})
        elif tool_resp_text is not None:
            text = tool_resp_text.strip()
            events.append({"type": "tool_response", "content": text})
        elif answer_text is not None:
            events.append({"type": "answer", "content": answer_text.strip()})
    # search_agent 主格式是 "Exact Answer:" / \\boxed{}，不一定有 <answer> 标签
    if not any(isinstance(e, dict) and e.get("type") == "answer" for e in events):
        ext = extract_exact_answer(response)
        if ext:
            events.append({"type": "answer", "content": ext})
    return events


def load_rows(path: str, start_index: int, max_samples: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # utf-8-sig strips a leading BOM so the first line parses as JSON
    with open(path, "r", encoding="utf-8-sig") as f:
        for idx, line in enumerate(f):
            if idx < start_index:
                continue
            if len(rows) >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                print(
                    f"[load_rows] skip non-JSON line {idx} (first 80 chars): {line[:80]!r}",
                    file=sys.stderr,
                )
                continue
            if not isinstance(obj, dict):
                print(f"[load_rows] skip non-object JSON at line {idx}: {type(obj).__name__}", file=sys.stderr)
                continue
            q = extract_question(obj)
            if not q:
                continue
            rows.append(
                {
                    "sample_idx": idx,
                    "question": q,
                    "answer": obj.get("answer"),
                    "url": obj.get("url"),
                    "raw": obj,
                }
            )
    return rows


def load_done_keys(output_path: str) -> set[tuple[int, int]]:
    done: set[tuple[int, int]] = set()
    if not os.path.isfile(output_path):
        return done
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            sample_idx = obj.get("sample_idx")
            rollout_id = obj.get("rollout_id", 0)
            if isinstance(sample_idx, int) and isinstance(rollout_id, int):
                done.add((sample_idx, rollout_id))
    return done


async def run_one(
    generate_fn,
    sample_cls,
    row: dict[str, Any],
    rollout_id: int,
    rollout_args: argparse.Namespace,
    sampling_params: dict[str, Any],
    generate_url: str,
    include_ref_url: bool = False,
) -> dict[str, Any]:
    question_content = row["question"]
    if include_ref_url and row.get("url"):
        question_content = f'The reference URL is "{row["url"]}"\n\n{question_content}'
    sample = sample_cls(
        prompt=[{"role": "user", "content": question_content}],
        label={"ground_truth": {"target": row.get("answer") or ""}},
        metadata={"sample_idx": row["sample_idx"]},
    )

    out = await generate_fn(rollout_args, sample, sampling_params, generate_url=generate_url)
    response = out.response if isinstance(out.response, str) else ""

    return {
        "sample_idx": row["sample_idx"],
        "rollout_id": rollout_id,
        "question": row["question"],
        "answer": row.get("answer"),
        "model_answer": extract_exact_answer(response),
        "status": out.status.value if hasattr(out.status, "value") else str(out.status),
        "response": response,
        "response_length": out.response_length,
        "metadata": out.metadata if isinstance(out.metadata, dict) else {},
        "trajectory": extract_trajectory_events(response),
        "generate_url": generate_url,
    }


async def run_all(
    generate_fn,
    sample_cls,
    rows: list[dict[str, Any]],
    rollouts_per_sample: int,
    rollout_args: argparse.Namespace,
    sampling_params: dict[str, Any],
    teacher_urls: list[str],
    concurrency: int,
    output_path: str,
    response_output_path: str,
    include_ref_url: bool = False,
):
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    n_rollouts = max(1, int(rollouts_per_sample))
    total = len(rows) * n_rollouts
    pbar = tqdm(total=total, desc="rollout", unit="traj", dynamic_ncols=True)

    async def worker(i: int, row: dict[str, Any], rollout_id: int):
        url = teacher_urls[i % len(teacher_urls)]
        async with sem:
            rec = await run_one(
                generate_fn, sample_cls, row, rollout_id, rollout_args, sampling_params, url,
                include_ref_url=include_ref_url,
            )
        async with lock:
            with open(output_path, "a", encoding="utf-8") as wf:
                wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if response_output_path:
                with open(response_output_path, "a", encoding="utf-8") as rf:
                    # Keep one full trajectory response per line for quick inspection.
                    rf.write((rec.get("response") or "").replace("\n", "\\n") + "\n")
            pbar.update(1)

    tasks = []
    for i, row in enumerate(rows):
        for rollout_id in range(n_rollouts):
            task_idx = i * n_rollouts + rollout_id
            tasks.append(worker(task_idx, row, rollout_id))
    try:
        await asyncio.gather(*tasks)
    finally:
        pbar.close()


def main() -> None:
    args = parse_args()

    try:
        from slime.utils.types import Sample as sample_cls  # noqa: E402
        from slime.utils.http_utils import init_http_client  # noqa: E402
        generate_mod = importlib.import_module(args.generate_module)
        generate_fn = getattr(generate_mod, "generate")
    except Exception as e:
        raise SystemExit(
            "Failed to import runtime deps for inference. "
            "Please install required packages (e.g. torch, aiohttp) in your current env.\n"
            f"Original error: {e}"
        ) from e

    if _requires_model_path(args.generate_module) and not args.model:
        raise SystemExit("--model is required (or set TEACHER_MODEL_PATH)")
    if not os.path.isfile(args.input):
        raise SystemExit(f"Input not found: {args.input}")
    if args.num_shards < 1:
        raise SystemExit("--num-shards must be >= 1")
    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise SystemExit("--shard-id must satisfy 0 <= shard_id < num_shards")

    teacher_urls = parse_teacher_urls(args.teacher_urls, args.base_port, args.num_servers)

    rows = load_rows(args.input, args.start_index, args.max_samples)
    if args.num_shards > 1:
        rows = [r for r in rows if (r["sample_idx"] % args.num_shards) == args.shard_id]

    if args.resume:
        done_keys = load_done_keys(args.output)
        kept_rows: list[dict[str, Any]] = []
        for r in rows:
            sid = r["sample_idx"]
            has_pending = False
            for rid in range(max(1, int(args.rollouts_per_sample))):
                if (sid, rid) not in done_keys:
                    has_pending = True
                    break
            if has_pending:
                kept_rows.append(r)
        rows = kept_rows
        print(
            f"[resume] existing_rollouts={len(done_keys)} remain_samples={len(rows)}",
            file=sys.stderr,
            flush=True,
        )

    if not rows:
        print("No rows to process.", file=sys.stderr)
        return

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    if args.response_output:
        os.makedirs(os.path.dirname(os.path.abspath(args.response_output)) or ".", exist_ok=True)

    rollout_args = make_rollout_args(
        args.model, args.max_turns, args.max_new_tokens, args.max_total_input_tokens
    )
    init_http_client(rollout_args)
    sampling_params = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
    }

    print(
        (
            f"[start] rows={len(rows)} input={args.input} output={args.output} "
            f"max_turns={args.max_turns} concurrency={args.concurrency} "
            f"rollouts_per_sample={args.rollouts_per_sample} "
            f"max_total_input_tokens={args.max_total_input_tokens} "
            f"shard={args.shard_id}/{args.num_shards} urls={len(teacher_urls)}"
        ),
        file=sys.stderr,
        flush=True,
    )

    asyncio.run(
        run_all(
            generate_fn=generate_fn,
            sample_cls=sample_cls,
            rows=rows,
            rollouts_per_sample=args.rollouts_per_sample,
            rollout_args=rollout_args,
            sampling_params=sampling_params,
            teacher_urls=teacher_urls,
            concurrency=args.concurrency,
            output_path=args.output,
            response_output_path=args.response_output,
            include_ref_url=args.include_ref_url,
        )
    )

    print(f"[done] wrote trajectories to {args.output}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
