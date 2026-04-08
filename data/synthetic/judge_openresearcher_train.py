#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from openai import AzureOpenAI
from azure.identity import (
    ChainedTokenCredential,
    AzureCliCredential,
    ManagedIdentityCredential,
    get_bearer_token_provider,
)
from tqdm import tqdm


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


def build_trapi_client(deployment_name: str) -> tuple[AzureOpenAI, str]:
    scope = os.environ.get("TRAPI_SCOPE", "api://trapi/.default")
    apipath = os.environ.get("TRAPI_APIPATH", "gcr/shared")
    api_version = os.environ.get("TRAPI_API_VERSION", "2025-04-01-preview")
    endpoint = os.environ.get(
        "TRAPI_ENDPOINT", f"https://trapi.research.microsoft.com/{apipath}"
    )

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


def resolve_judge_model(cli_model: str | None) -> str:
    """TRAPI deployment name: --judge-model > TRAPI_MODEL > JUDGE_MODEL > default."""
    if cli_model and cli_model.strip():
        return cli_model.strip()
    return (
        os.environ.get("TRAPI_MODEL")
        or os.environ.get("JUDGE_MODEL")
        or "gpt-5.4_2026-03-05"
    )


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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True, help="Infer-only jsonl path")
    p.add_argument("--out", required=True, help="Final judged jsonl path")
    p.add_argument("--judge-workers", type=int, default=16)
    p.add_argument(
        "--judge-model",
        default=None,
        help="TRAPI deployment / model id for responses.create (e.g. gpt-4o_2024-11-20). "
        "Overrides TRAPI_MODEL and JUDGE_MODEL env if set.",
    )
    args = p.parse_args()

    dep = resolve_judge_model(args.judge_model)
    print(f"TRAPI judge model (deployment): {dep}")
    rows = load_jsonl(args.inp)
    client, dep = build_trapi_client(dep)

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
    with OrderedJsonlWriter(tmp_out) as writer:
        with ThreadPoolExecutor(max_workers=args.judge_workers) as ex:
            futs = {ex.submit(judge_one, i, rec): i for i, rec in enumerate(rows)}
            for fut in tqdm(as_completed(futs), total=len(futs), desc="LLM judge (TRAPI)"):
                idx, rec = fut.result()
                writer.write(idx, rec)

    os.replace(tmp_out, args.out)
    judged = [r.get("judge_correct") for r in rows if r.get("judge_correct") is not None]
    acc = sum(1 for x in judged if x) / len(judged) if judged else 0.0
    print(f"Done. wrote {len(rows)} lines to {args.out}")
    print(f"Judge accuracy (n={len(judged)}): {acc:.4f}")


if __name__ == "__main__":
    main()

