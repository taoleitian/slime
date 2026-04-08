#!/usr/bin/env python3
"""
Evaluate on openresearcher_train/train.jsonl: single-turn chat (no tools), then LLM-as-judge (TRAPI).

Infer results are written to --out in dataset order as each sample finishes (line-buffered flush).
If judging is enabled, a temp file is streamed the same way, then atomically replaces --out.

Multi-GPU: comma-separated --vllm-base-url (vLLM) or --sglang-urls (SGLang /generate) round-robin by
global sample_index — equivalent load to “one process per GPU”, without manual merge.
Alternatively use --offset/--limit per shard, single URL each, then scripts/merge_eval_jsonl_by_sample_index.py.

Inference backends:
  - vllm (default): OpenAI-compatible POST /v1/chat/completions (same server as deploy_vllm_service.py).
  - sglang: POST /generate; use --sglang-urls for multi-replica (comma-separated full URLs).

Judge: TRAPI responses.create (same as generate_hotpot_hints_trapi.py). Use --skip-judge if no TRAPI.

Example (vLLM already running; defaults target data/judge_false_train.jsonl):
  python eval_openresearcher_train_infer_judge.py --model-path /data/models/Qwen3-4B \\
    --vllm-base-url http://127.0.0.1:8003/v1 --limit 50
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import httpx
from tqdm import tqdm
from transformers import AutoTokenizer

from openai import AzureOpenAI
from azure.identity import (
    ChainedTokenCredential,
    AzureCliCredential,
    ManagedIdentityCredential,
    get_bearer_token_provider,
)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_SINGLE_TURN = (
    "You are a helpful assistant. Answer the user's question in one response using "
    "your own knowledge and reasoning only. Do not use tools, browsing, or external "
    "search. Give a clear final answer."
)


def _messages_from_record(
    item: dict,
    question_field: str | None = None,
) -> list[dict[str, str]]:
    """
    Build chat messages: system + user.

    If question_field is set (e.g. rewritten_question), use item[question_field] only.
    Otherwise: OpenResearcher-style `prompt` messages, else `question`.
    """
    if question_field:
        user_text = str(item.get(question_field, "")).strip()
    else:
        raw = item.get("prompt") or []
        user_parts: list[str] = []
        for m in raw:
            if isinstance(m, dict) and m.get("role") == "user":
                user_parts.append(str(m.get("content", "")))
        if not user_parts:
            user_parts.append(str(item.get("question", "")))
        user_text = "\n\n".join(user_parts).strip()
    return [
        {"role": "system", "content": SYSTEM_SINGLE_TURN},
        {"role": "user", "content": user_text},
    ]


def _golden_answers_from_record(item: dict, gold_field: str | None) -> list[str]:
    """Reference answers for judge: golden_answers list, or a single field (e.g. short_answer)."""
    if gold_field:
        v = item.get(gold_field)
        if v is None:
            return []
        if isinstance(v, list):
            return [str(x) for x in v]
        return [str(v)]
    gold = item.get("golden_answers") or []
    if isinstance(gold, str):
        gold = [gold]
    return list(gold)


def build_trapi_client() -> tuple[AzureOpenAI, str]:
    """Same TRAPI setup as generate_hotpot_hints_trapi.py."""
    scope = os.environ.get("TRAPI_SCOPE", "api://trapi/.default")
    apipath = os.environ.get("TRAPI_APIPATH", "gcr/shared")
    api_version = os.environ.get("TRAPI_API_VERSION", "2025-04-01-preview")
    endpoint = os.environ.get(
        "TRAPI_ENDPOINT", f"https://trapi.research.microsoft.com/{apipath}"
    )
    deployment_name = os.environ.get("TRAPI_MODEL", "gpt-5.4_2026-03-05")

    credential = get_bearer_token_provider(
        ChainedTokenCredential(
            AzureCliCredential(),
            ManagedIdentityCredential(),
        ),
        scope,
    )

    client = AzureOpenAI(
        azure_endpoint=endpoint,
        azure_ad_token_provider=credential,
        api_version=api_version,
    )
    return client, deployment_name


def _responses_output_text(resp: Any) -> str:
    text = getattr(resp, "output_text", None)
    if text is not None:
        return str(text).strip()
    try:
        first_out = resp.output[0]
        first_msg = first_out["message"]
        first_content = first_msg["content"][0]
        return str(first_content["text"]).strip()
    except Exception:
        return ""


def _strip_json_fence(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def judge_answer_trapi(
    client: AzureOpenAI,
    deployment_name: str,
    question: str,
    golden_answers: list[str],
    model_response: str,
) -> tuple[bool | None, str, str]:
    """LLM-as-judge: returns (correct, raw_judge_text, reason)."""
    user_text = (
        "You evaluate whether the assistant's answer is correct for the question, "
        "given the reference answer(s).\n\n"
        f"Question:\n{question}\n\n"
        f"Reference answer(s) (list):\n{json.dumps(golden_answers, ensure_ascii=False)}\n\n"
        f"Assistant response:\n{model_response}\n\n"
        "Rules:\n"
        "- CORRECT if the assistant's substantive final answer matches any reference, "
        "allowing minor wording, punctuation, or LaTeX \\boxed{} formatting.\n"
        "- INCORRECT if wrong, evasive, empty, or only partially matching.\n\n"
        'Output ONLY one JSON object on a single line, no markdown: '
        '{"correct": true or false, "reason": "short explanation"}'
    )

    resp = client.responses.create(
        model=deployment_name,
        input=[
            {
                "role": "user",
                "content": [{"type": "input_text", "text": user_text}],
            }
        ],
    )
    raw = _responses_output_text(resp)
    cleaned = _strip_json_fence(raw)
    try:
        obj = json.loads(cleaned) if cleaned else {}
    except json.JSONDecodeError:
        m = re.search(r"\{[^{}]*\"correct\"[^{}]*\}", raw, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                return None, raw, ""
        else:
            return None, raw, ""

    ok = obj.get("correct")
    if isinstance(ok, bool):
        reason = str(obj.get("reason", ""))
        return ok, raw, reason
    return None, raw, str(obj.get("reason", ""))


def parse_vllm_base_urls(s: str) -> list[str]:
    """Comma-separated OpenAI base URLs, e.g. http://127.0.0.1:8003/v1,http://127.0.0.1:8004/v1"""
    parts = [p.strip().rstrip("/") for p in s.split(",") if p.strip()]
    if not parts:
        raise ValueError("--vllm-base-url is empty")
    return parts


def parse_sglang_urls(s: str) -> list[str]:
    """Comma-separated SGLang generate URLs, e.g. http://127.0.0.1:8003/generate,http://127.0.0.1:8004/generate"""
    parts = [p.strip().rstrip("/") for p in s.split(",") if p.strip()]
    if not parts:
        raise ValueError("--sglang-urls is empty")
    return parts


def fetch_vllm_model_id(base_url: str, api_key: str = "EMPTY") -> str:
    """Use first model id from GET /v1/models."""
    url = f"{base_url.rstrip('/')}/models"
    r = httpx.get(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=httpx.Timeout(60.0),
    )
    r.raise_for_status()
    data = r.json()
    models = data.get("data") or []
    if not models:
        raise RuntimeError(f"No models at {url}: {data}")
    return str(models[0]["id"])


def vllm_chat_complete(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    api_key: str = "EMPTY",
    max_retries: int = 8,
) -> tuple[str, dict[str, Any] | None]:
    """Non-streaming chat/completions against vLLM OpenAI server."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    headers = {"Authorization": f"Bearer {api_key}"}
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            r = httpx.post(url, json=payload, headers=headers, timeout=httpx.Timeout(600.0))
            r.raise_for_status()
            data = r.json()
            text = ""
            choices = data.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                text = (msg.get("content") or "") or ""
            return text, data
        except Exception as e:
            last_err = e
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"vLLM chat/completions failed after {max_retries} tries: {last_err}")


def sglang_generate(
    url: str,
    prompt_text: str,
    max_new_tokens: int,
    temperature: float,
    max_retries: int = 8,
) -> tuple[str, dict[str, Any] | None]:
    """POST to SGLang /generate (legacy)."""
    payload = {
        "text": prompt_text,
        "sampling_params": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
        },
    }
    client = httpx.Client(timeout=httpx.Timeout(600.0))
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            r = client.post(url, json=payload)
            r.raise_for_status()
            out = r.json()
            text = out.get("text", "")
            return text, out.get("meta_info")
        except Exception as e:
            last_err = e
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"SGLang /generate failed after {max_retries} tries: {last_err}")


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


class OrderedJsonlWriter:
    """
    Concurrent producers write records with an index; file lines follow index order 0..N-1.
    Each completed line is flushed immediately once contiguous from the next expected index.
    """

    def __init__(self, path: str):
        self.path = path
        self._f = open(path, "w", encoding="utf-8")
        self._next = 0
        self._pending: dict[int, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def write(self, index: int, record: dict[str, Any]) -> None:
        with self._lock:
            self._pending[index] = record
            while self._next in self._pending:
                rec = self._pending.pop(self._next)
                self._f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self._f.flush()
                self._next += 1

    def close(self) -> None:
        with self._lock:
            if self._pending:
                missing = sorted(self._pending.keys())
                raise RuntimeError(
                    f"OrderedJsonlWriter closed with pending indices (incomplete): {missing[:20]}..."
                )
        self._f.close()

    def __enter__(self) -> OrderedJsonlWriter:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def main() -> None:
    _repo = os.path.dirname(os.path.abspath(__file__))
    _default_data = os.path.join(_repo, "data", "judge_false_train.jsonl")

    p = argparse.ArgumentParser()
    p.add_argument(
        "--data",
        default=_default_data,
        help="Input jsonl (default: data/judge_false_train.jsonl)",
    )
    p.add_argument(
        "--model-path",
        required=True,
        help="HF model path for tokenizer (e.g. Qwen3-4B); should match vLLM --model when using vllm backend",
    )
    p.add_argument(
        "--backend",
        choices=("vllm", "sglang"),
        default="vllm",
        help="Inference backend (default: vllm OpenAI /v1/chat/completions)",
    )
    p.add_argument(
        "--vllm-base-url",
        default="http://127.0.0.1:8003/v1",
        help="OpenAI-compatible base URL(s); comma-separated for multi-GPU data-parallel "
        "(one vLLM replica per URL, round-robin by sample index)",
    )
    p.add_argument(
        "--vllm-model",
        default="",
        help="Model id for chat/completions; if empty, use GET /v1/models first id",
    )
    p.add_argument("--vllm-api-key", default="EMPTY")
    p.add_argument(
        "--sglang-urls",
        default="",
        help="Comma-separated SGLang /generate URLs for multi-GPU data-parallel "
        "(round-robin by sample index). If empty, use --sglang-host and --sglang-port.",
    )
    p.add_argument("--sglang-host", default="127.0.0.1")
    p.add_argument("--sglang-port", type=int, default=8003)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--infer-workers", type=int, default=8)
    p.add_argument("--judge-workers", type=int, default=16)
    p.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip first N rows of input jsonl (for manual sharding before merge)",
    )
    p.add_argument("--limit", type=int, default=0, help="If >0, only first N examples after offset")
    p.add_argument("--skip-judge", action="store_true")
    p.add_argument(
        "--out",
        default=os.path.join(_repo, "results", "judge_false_rerun", "infer_judge.jsonl"),
        help="Output jsonl",
    )
    p.add_argument(
        "--question-field",
        default="rewritten_question",
        help="User message field. Use rewritten_question for judge_false_train / em_rewrite; "
        "empty = prompt/question (slime train without aliases).",
    )
    p.add_argument(
        "--gold-field",
        default="short_answer",
        help="Reference field. Use short_answer when present; empty = golden_answers.",
    )
    args = p.parse_args()

    _out_dir = os.path.dirname(os.path.abspath(args.out))
    if _out_dir:
        os.makedirs(_out_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    data = load_jsonl(args.data)
    if args.offset and args.offset > 0:
        data = data[args.offset :]
    if args.limit and args.limit > 0:
        data = data[: args.limit]
    if args.offset or (args.limit and args.limit > 0):
        print(f"Data slice: offset={args.offset}, len={len(data)} (merge shards by sample_index)")

    question_field = (args.question_field or "").strip() or None
    gold_field = (args.gold_field or "").strip() or None
    if question_field or gold_field:
        print(
            f"Field mapping: question={question_field or '(prompt/question)'}, "
            f"gold={gold_field or 'golden_answers'}"
        )

    vllm_model_id: str | None = None
    vllm_urls: list[str] = []
    if args.backend == "vllm":
        vllm_urls = parse_vllm_base_urls(args.vllm_base_url)
        vllm_model_id = (args.vllm_model or "").strip() or None
        if vllm_model_id is None:
            ids = [fetch_vllm_model_id(u, args.vllm_api_key) for u in vllm_urls]
            vllm_model_id = ids[0]
            if len(set(ids)) > 1:
                print(f"WARNING: different /v1/models ids across replicas: {ids}")
            print(f"vLLM model id: {vllm_model_id} ({len(vllm_urls)} endpoint(s))")
        else:
            print(f"vLLM model id (explicit): {vllm_model_id} ({len(vllm_urls)} endpoint(s))")

    sglang_urls: list[str] = []
    if args.backend == "sglang":
        urls_s = (args.sglang_urls or "").strip()
        if urls_s:
            sglang_urls = parse_sglang_urls(urls_s)
        else:
            sglang_urls = [f"http://{args.sglang_host}:{args.sglang_port}/generate"]
        print(f"SGLang /generate: {len(sglang_urls)} endpoint(s)")

    def infer_one(idx: int, item: dict) -> dict:
        messages = _messages_from_record(item, question_field)
        if args.backend == "vllm":
            assert vllm_model_id is not None
            global_i = args.offset + idx
            base_url = vllm_urls[global_i % len(vllm_urls)]
            try:
                resp_text, raw_api = vllm_chat_complete(
                    base_url,
                    vllm_model_id,
                    messages,
                    max_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    api_key=args.vllm_api_key,
                )
            except Exception as e:
                resp_text = f"[VLLM_ERROR: {e}]"
                raw_api = None
            endpoint_used = base_url
        else:
            global_i = args.offset + idx
            gen_url = sglang_urls[global_i % len(sglang_urls)]
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            try:
                resp_text, meta = sglang_generate(
                    gen_url,
                    prompt_text,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                )
            except Exception as e:
                resp_text = f"[SGLANG_ERROR: {e}]"
                meta = None
            raw_api = meta
            meta_key = "sglang_meta"

        gold = _golden_answers_from_record(item, gold_field)
        user_q = messages[-1]["content"] if messages else ""
        rec: dict[str, Any] = {
            "sample_index": args.offset + idx,
            "id": item.get("id", item.get("qid")),
            "question": user_q,
            "golden_answers": gold,
            "model_response": resp_text,
            "backend": args.backend,
        }
        if args.backend == "vllm":
            rec["vllm_raw"] = raw_api
            if len(vllm_urls) > 1:
                rec["vllm_endpoint"] = endpoint_used
        else:
            rec[meta_key] = raw_api
            if len(sglang_urls) > 1:
                rec["sglang_endpoint"] = gen_url
        return rec

    desc = "vLLM infer" if args.backend == "vllm" else "SGLang infer"
    with OrderedJsonlWriter(args.out) as infer_writer:
        with ThreadPoolExecutor(max_workers=args.infer_workers) as ex:
            futs = {ex.submit(infer_one, i, item): i for i, item in enumerate(data)}
            for fut in tqdm(as_completed(futs), total=len(futs), desc=desc):
                i = futs[fut]
                infer_writer.write(i, fut.result())

    print(f"Infer streaming wrote (ordered) {len(data)} lines to {args.out}")

    merged = load_jsonl(args.out)
    if len(merged) != len(data):
        raise RuntimeError(
            f"Line count mismatch after infer: file has {len(merged)}, expected {len(data)}"
        )

    if not args.skip_judge:
        client, dep = build_trapi_client()

        def judge_one(idx: int, rec: dict) -> tuple[int, dict]:
            q = str(rec.get("question", ""))
            gold = rec.get("golden_answers") or []
            if isinstance(gold, str):
                gold = [gold]
            ans = str(rec.get("model_response", ""))
            try:
                ok, raw_j, reason = judge_answer_trapi(client, dep, q, gold, ans)
            except Exception as e:
                rec["judge_correct"] = None
                rec["judge_error"] = str(e)
                rec["judge_raw"] = ""
                return idx, rec
            rec["judge_correct"] = ok
            rec["judge_raw"] = raw_j
            rec["judge_reason"] = reason
            return idx, rec

        tmp_out = f"{args.out}.tmp"
        with OrderedJsonlWriter(tmp_out) as judge_writer:
            with ThreadPoolExecutor(max_workers=args.judge_workers) as ex:
                futs = {
                    ex.submit(judge_one, i, rec): i for i, rec in enumerate(merged)
                }
                for fut in tqdm(as_completed(futs), total=len(futs), desc="LLM judge (TRAPI)"):
                    idx, rec = fut.result()
                    judge_writer.write(idx, rec)

        os.replace(tmp_out, args.out)

        judged = [r["judge_correct"] for r in merged if r.get("judge_correct") is not None]
        acc = sum(1 for x in judged if x) / len(judged) if judged else 0.0
        print(f"\nJudge accuracy (n={len(judged)}): {acc:.4f}")
    else:
        print("Skipped judge (--skip-judge).")

    print(f"Done. Final file: {args.out} ({len(data)} records)")


if __name__ == "__main__":
    main()
