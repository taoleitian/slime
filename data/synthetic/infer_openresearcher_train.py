#!/usr/bin/env python3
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

SYSTEM_SINGLE_TURN = (
    "You are a helpful assistant. Answer the user's question in one response using "
    "your own knowledge and reasoning only. Do not use tools, browsing, or external "
    "search.\n\n"
    "Your response must follow exactly this format:\n"
    "Explanation: <brief reasoning>\n"
    "Exact Answer: <succinct final answer only>\n"
    "Confidence: <0%-100%>\n"
)

try:
    from qa_em_format import em_check
except ImportError:
    import importlib.util
    import sys

    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _QA_PATH = os.path.join(_THIS_DIR, "..", "..", "examples", "search-r1", "qa_em_format.py")
    _QA_PATH = os.path.normpath(_QA_PATH)
    _QA_SPEC = importlib.util.spec_from_file_location("qa_em_format", _QA_PATH)
    if _QA_SPEC is None or _QA_SPEC.loader is None:
        raise ImportError(f"Cannot load qa_em_format.py from {_QA_PATH}")
    _QA_MOD = importlib.util.module_from_spec(_QA_SPEC)
    sys.modules["qa_em_format"] = _QA_MOD
    _QA_SPEC.loader.exec_module(_QA_MOD)
    em_check = _QA_MOD.em_check


def extract_exact_answer(response: str) -> str:
    m = re.search(r"Exact Answer\s*:\s*\\boxed\{([^}]+)\}", response, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"Exact Answer\s*:\s*(.+?)(?:\n|$)", response, re.IGNORECASE)
    if m:
        val = m.group(1).strip()
        inner = re.match(r"\\boxed\{([^}]+)\}", val)
        if inner:
            return inner.group(1).strip()
        return val
    m = re.search(r"\\boxed\{([^}]+)\}", response)
    if m:
        return m.group(1).strip()
    return ""


def _messages_from_record(item: dict, question_field: str | None = None) -> list[dict[str, str]]:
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


def parse_vllm_base_urls(s: str) -> list[str]:
    parts = [p.strip().rstrip("/") for p in s.split(",") if p.strip()]
    if not parts:
        raise ValueError("--vllm-base-url is empty")
    return parts


def fetch_vllm_model_id(base_url: str, api_key: str = "EMPTY") -> str:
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
    n: int = 1,
    api_key: str = "EMPTY",
    max_retries: int = 8,
) -> tuple[list[str], dict[str, Any] | None]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "n": n,
        "stream": False,
    }
    headers = {"Authorization": f"Bearer {api_key}"}
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            r = httpx.post(url, json=payload, headers=headers, timeout=httpx.Timeout(600.0))
            r.raise_for_status()
            data = r.json()
            texts: list[str] = []
            choices = data.get("choices") or []
            for c in choices:
                msg = c.get("message") or {}
                texts.append((msg.get("content") or "") or "")
            if not texts:
                texts = [""]
            return texts, data
        except Exception as e:
            last_err = e
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"vLLM chat/completions failed after {max_retries} tries: {last_err}")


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
    def __init__(self, path: str):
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
                raise RuntimeError(f"OrderedJsonlWriter closed with pending indices: {missing[:20]}...")
        self._f.close()

    def __enter__(self) -> OrderedJsonlWriter:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def main() -> None:
    _repo = os.path.dirname(os.path.abspath(__file__))
    _default_data = os.path.join(_repo, "data", "judge_false_train.jsonl")

    p = argparse.ArgumentParser()
    p.add_argument("--data", default=_default_data)
    p.add_argument("--model-path", required=True)
    p.add_argument("--vllm-base-url", default="http://127.0.0.1:8003/v1")
    p.add_argument("--vllm-model", default="")
    p.add_argument("--vllm-api-key", default="EMPTY")
    p.add_argument("--backend-name", default="vllm", help="Backend tag written to output records.")
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--n-samples", type=int, default=1, help="Number of responses per sample for pass@n.")
    p.add_argument("--infer-workers", type=int, default=8)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--base-sample-index",
        type=int,
        default=0,
        help="Global index of the first row after offset/limit (use when DATA is a tail slice).",
    )
    p.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Split rows by (base_sample_index + row_index_in_window) %% num_shards == shard_id.",
    )
    p.add_argument("--shard-id", type=int, default=0, help="Shard id in [0, num_shards).")
    p.add_argument(
        "--out",
        default=os.path.join(_repo, "results", "judge_false_rerun", "infer_only.jsonl"),
    )
    p.add_argument("--question-field", default="rewritten_question")
    p.add_argument("--gold-field", default="short_answer")
    p.add_argument(
        "--include-vllm-raw",
        action="store_true",
        help="Include full vLLM chat/completions JSON per row (large). Default: omit vllm_raw.",
    )
    args = p.parse_args()
    if args.n_samples <= 0:
        raise ValueError("--n-samples must be >= 1")
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError("--shard-id must satisfy 0 <= shard_id < num_shards")

    _out_dir = os.path.dirname(os.path.abspath(args.out))
    if _out_dir:
        os.makedirs(_out_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    _ = tokenizer  # keep behavior aligned with existing script (ensures tokenizer availability)

    data = load_jsonl(args.data)
    if args.offset and args.offset > 0:
        data = data[args.offset :]
    if args.limit and args.limit > 0:
        data = data[: args.limit]

    orig_indices: list[int] = []
    if args.num_shards > 1:
        for i, _ in enumerate(data):
            g = args.offset + args.base_sample_index + i
            if g % args.num_shards == args.shard_id:
                orig_indices.append(i)
        data = [data[i] for i in orig_indices]
    else:
        orig_indices = list(range(len(data)))

    question_field = (args.question_field or "").strip() or None
    gold_field = (args.gold_field or "").strip() or None
    if question_field or gold_field:
        print(
            f"Field mapping: question={question_field or '(prompt/question)'}, "
            f"gold={gold_field or 'golden_answers'}"
        )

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

    def infer_one(idx: int, item: dict) -> dict:
        messages = _messages_from_record(item, question_field)
        orig_i = orig_indices[idx]
        global_i = args.offset + args.base_sample_index + orig_i
        base_url = vllm_urls[global_i % len(vllm_urls)]
        try:
            resp_texts, raw_api = vllm_chat_complete(
                base_url,
                vllm_model_id,
                messages,
                max_tokens=args.max_new_tokens,
                temperature=args.temperature,
                n=args.n_samples,
                api_key=args.vllm_api_key,
            )
        except Exception as e:
            resp_texts = [f"[VLLM_ERROR: {e}]"]
            raw_api = None

        gold = _golden_answers_from_record(item, gold_field)
        user_q = messages[-1]["content"] if messages else ""
        candidates: list[dict[str, Any]] = []
        pass_at_n = 0
        for resp_text in resp_texts:
            extracted = extract_exact_answer(resp_text)
            em = int(em_check(extracted, gold)) if extracted and gold else 0
            candidates.append(
                {
                    "model_response": resp_text,
                    "extracted_exact_answer": extracted,
                    "em_check": em,
                }
            )
            if em == 1:
                pass_at_n = 1

        first = candidates[0] if candidates else {
            "model_response": "",
            "extracted_exact_answer": "",
            "em_check": 0,
        }
        rec: dict[str, Any] = {
            "sample_index": global_i,
            "id": item.get("id", item.get("qid")),
            "question": user_q,
            "golden_answers": gold,
            "model_response": first["model_response"],
            "extracted_exact_answer": first["extracted_exact_answer"],
            "em_check": first["em_check"],
            "responses": candidates,
            "n_samples": len(candidates),
            "pass_at_n_em_check": pass_at_n,
            "backend": args.backend_name,
        }
        if args.include_vllm_raw:
            rec["vllm_raw"] = raw_api
        if len(vllm_urls) > 1:
            rec["vllm_endpoint"] = base_url
        return rec

    with OrderedJsonlWriter(args.out) as infer_writer:
        with ThreadPoolExecutor(max_workers=args.infer_workers) as ex:
            futs = {ex.submit(infer_one, i, item): i for i, item in enumerate(data)}
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{args.backend_name} infer"):
                i = futs[fut]
                infer_writer.write(i, fut.result())

    print(f"Infer streaming wrote (ordered) {len(data)} lines to {args.out}")


if __name__ == "__main__":
    main()
