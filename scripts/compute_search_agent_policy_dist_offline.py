#!/usr/bin/env python3
"""Offline script: compare policy distributions for Search-R1 rollouts.

This script mirrors the style of `scripts/compute_gt_reverse_kl_offline.py`, but targets
Search-R1 multi-turn trajectories (prompt + tool calls + tool responses + final answer).

It reads rollout JSONL records, obtains per-token input log-probs from student/teacher
SGLang servers, and computes reverse KL on response tokens:

  reverse_kl_t = log p_student(x_t) - log p_teacher(x_t)

Teacher prompt construction supports the same "hint/docs/reference" ideas used in
`examples/search-r1/search_r1_opd.py`:
  - optional reference GT injection
  - optional hint injection
  - optional source_docs injection

You can compare:
  - different student/teacher policies (different URLs), or
  - the same policy under different prompts (same URL, teacher-url omitted).

Typical usage:

  python scripts/compute_search_agent_policy_dist_offline.py \
    rollout.jsonl \
    --student-model /path/to/Qwen3-4B \
    --student-url http://127.0.0.1:13149/generate \
    --teacher-with-hint \
    --teacher-with-source-docs \
    --viz-html \
    -o ./policy_dist_figs
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


ROOT_DIR = Path(__file__).resolve().parents[1]
SEARCH_R1_DIR = ROOT_DIR / "examples" / "search-r1"
for _p in (ROOT_DIR, SEARCH_R1_DIR):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)


ASSISTANT_MARKER = "<|im_start|>assistant\n"


def _serialize_prompt(prompt: str | list[dict[str, Any]]) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        parts: list[str] = []
        for msg in prompt:
            if not isinstance(msg, dict):
                parts.append(str(msg))
                continue
            role = str(msg.get("role", "user"))
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "\n".join(str(item) for item in content)
            else:
                content = str(content)
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        return "".join(parts)
    return str(prompt)


def _get_metadata(rec: dict) -> dict[str, Any]:
    meta = rec.get("metadata")
    return meta if isinstance(meta, dict) else {}


def _normalize_text_key(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if "text" in item:
                    chunks.append(str(item.get("text", "")))
                else:
                    chunks.append(str(item))
            else:
                chunks.append(str(item))
        return "\n".join(chunks)
    return str(content)


def _extract_last_user_text_from_prompt(prompt: Any) -> str:
    if isinstance(prompt, list):
        for msg in reversed(prompt):
            if isinstance(msg, dict) and str(msg.get("role", "")) == "user":
                return _content_to_text(msg.get("content", "")).strip()
        return ""
    if isinstance(prompt, str):
        matches = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", prompt, re.DOTALL)
        if matches:
            return str(matches[-1]).strip()
        return prompt.strip()
    return str(prompt).strip()


def _extract_lookup_hint(row: dict) -> str:
    for cand in (
        row.get("hint"),
        row.get("hop_chain"),
        (row.get("extra_info") or {}).get("hop_chain") if isinstance(row.get("extra_info"), dict) else None,
        (row.get("metadata") or {}).get("hint") if isinstance(row.get("metadata"), dict) else None,
    ):
        if isinstance(cand, str) and cand.strip():
            return cand.strip()
        if isinstance(cand, list):
            steps = [str(x).strip() for x in cand if str(x).strip()]
            if steps:
                return (
                    "Multi-hop reference chain (hints only; verify facts with the browsing tools):\n\n"
                    + "\n\n".join(steps)
                )
    return ""


def _extract_lookup_source_docs(row: dict, docs_field: str) -> list[Any]:
    val = row.get(docs_field)
    if isinstance(val, list):
        return val
    meta = row.get("metadata")
    if isinstance(meta, dict):
        val = meta.get(docs_field)
        if isinstance(val, list):
            return val
    extra = row.get("extra_info")
    if isinstance(extra, dict):
        val = extra.get(docs_field)
        if isinstance(val, list):
            return val
    return []


def _extract_lookup_row_index(row: dict) -> int | None:
    for cand in (
        row.get("row_index"),
        (row.get("extra_info") or {}).get("index") if isinstance(row.get("extra_info"), dict) else None,
    ):
        if cand is None:
            continue
        try:
            return int(cand)
        except Exception:
            continue
    rid = row.get("id")
    if isinstance(rid, str):
        m = re.match(r"^[a-zA-Z_]+(\d+)$", rid.strip())
        if m:
            try:
                return int(m.group(1))
            except Exception:
                return None
    return None


def _extract_lookup_id(row: dict) -> str:
    rid = row.get("id")
    return str(rid).strip() if rid is not None else ""


def _extract_lookup_question(row: dict) -> str:
    q = row.get("question")
    if isinstance(q, str) and q.strip():
        return q.strip()
    if "prompt" in row:
        return _extract_last_user_text_from_prompt(row.get("prompt"))
    return ""


def _extract_record_row_index(rec: dict) -> int | None:
    for cand in (
        rec.get("row_index"),
        (_get_metadata(rec).get("row_index") if isinstance(_get_metadata(rec), dict) else None),
    ):
        if cand is None:
            continue
        try:
            return int(cand)
        except Exception:
            continue
    return None


def _extract_record_id(rec: dict) -> str:
    for cand in (rec.get("id"), _get_metadata(rec).get("id") if isinstance(_get_metadata(rec), dict) else None):
        if cand is not None:
            s = str(cand).strip()
            if s:
                return s
    return ""


def _extract_record_question(rec: dict) -> str:
    for key in ("prompt", "original_prompt", "rendered_initial_prompt"):
        if key in rec:
            text = _extract_last_user_text_from_prompt(rec.get(key))
            if text:
                return text
    return ""


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def enrich_records_from_lookup(
    records: list[dict],
    lookup_path: Path,
    *,
    source_docs_field: str,
    overwrite: bool,
) -> None:
    if not lookup_path.exists():
        print(f"[lookup] skip: file not found {lookup_path}", file=sys.stderr)
        return

    lookup_rows = _load_jsonl(lookup_path)
    if not lookup_rows:
        print(f"[lookup] skip: empty file {lookup_path}", file=sys.stderr)
        return

    by_index: dict[int, dict] = {}
    by_id: dict[str, dict] = {}
    by_question: dict[str, dict] = {}
    for row in lookup_rows:
        idx = _extract_lookup_row_index(row)
        if idx is not None and idx not in by_index:
            by_index[idx] = row
        rid = _extract_lookup_id(row)
        if rid and rid not in by_id:
            by_id[rid] = row
        q = _extract_lookup_question(row)
        qk = _normalize_text_key(q) if q else ""
        if qk and qk not in by_question:
            by_question[qk] = row

    matched = 0
    filled_hint = 0
    filled_docs = 0

    for rec in records:
        row = None
        idx = _extract_record_row_index(rec)
        if idx is not None:
            row = by_index.get(idx)
        if row is None:
            rid = _extract_record_id(rec)
            if rid:
                row = by_id.get(rid)
        if row is None:
            q = _extract_record_question(rec)
            if q:
                row = by_question.get(_normalize_text_key(q))
        if row is None:
            continue

        matched += 1
        meta = _get_metadata(rec)
        if not isinstance(meta, dict):
            meta = {}

        hint = _extract_lookup_hint(row)
        if hint:
            has_hint = bool(_extract_hint_text(rec, hint_max_steps=0))
            if overwrite or not has_hint:
                rec["hint"] = hint
                meta["hint"] = hint
                filled_hint += 1

        docs = _extract_lookup_source_docs(row, source_docs_field)
        if docs:
            rec_docs = rec.get(source_docs_field)
            meta_docs = meta.get(source_docs_field)
            has_docs = isinstance(rec_docs, list) and len(rec_docs) > 0
            has_docs = has_docs or (isinstance(meta_docs, list) and len(meta_docs) > 0)
            if overwrite or not has_docs:
                rec[source_docs_field] = docs
                meta[source_docs_field] = docs
                filled_docs += 1

        rec["metadata"] = meta

    print(
        f"[lookup] loaded={len(lookup_rows)} matched={matched}/{len(records)} "
        f"filled_hint={filled_hint} filled_{source_docs_field}={filled_docs}",
        file=sys.stderr,
    )


def _get_search_agent_components():
    try:
        from search_agent.rendering import build_system_prompt
        from search_agent.tools import SEARCH_TOOLS, SYSTEM_PROMPT_BASE
    except Exception:
        return None, None, None
    return SEARCH_TOOLS, SYSTEM_PROMPT_BASE, build_system_prompt


def _ensure_generation_prompt(prompt_text: str) -> str:
    if prompt_text.endswith(ASSISTANT_MARKER):
        return prompt_text
    return f"{prompt_text.rstrip()}\n{ASSISTANT_MARKER}"


def _render_prompt_with_search_agent_template(prompt: Any, tokenizer: Any) -> str | None:
    search_tools, system_prompt_base, build_system_prompt = _get_search_agent_components()
    if search_tools is None or system_prompt_base is None or build_system_prompt is None:
        return None

    if isinstance(prompt, str):
        messages_raw = [{"role": "user", "content": prompt}]
    elif isinstance(prompt, list):
        messages_raw = copy.deepcopy(prompt)
    else:
        messages_raw = [{"role": "user", "content": str(prompt)}]

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt(system_prompt_base)}
    ]
    for msg in messages_raw:
        if isinstance(msg, dict) and str(msg.get("role", "")) == "system":
            continue
        if isinstance(msg, dict):
            messages.append(msg)
        else:
            messages.append({"role": "user", "content": str(msg)})

    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tools=search_tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
            truncate_history_thinking=False,
        )
    except Exception:
        return None
    return str(rendered)


def _get_base_prompt_text(rec: dict, tokenizer: Any) -> str:
    direct = rec.get("rendered_initial_prompt")
    if isinstance(direct, str) and direct:
        return _ensure_generation_prompt(direct)

    direct = rec.get("rendered_prompt")
    if isinstance(direct, str) and direct:
        return _ensure_generation_prompt(direct)

    meta = _get_metadata(rec)
    rendered_from_meta = meta.get("rendered_prompt")
    if isinstance(rendered_from_meta, str) and rendered_from_meta:
        return _ensure_generation_prompt(rendered_from_meta)

    prompt = rec.get("prompt", rec.get("original_prompt", ""))
    rendered = _render_prompt_with_search_agent_template(prompt, tokenizer)
    if isinstance(rendered, str) and rendered:
        return _ensure_generation_prompt(rendered)

    return _ensure_generation_prompt(_serialize_prompt(prompt))


def _get_response_text(rec: dict) -> str:
    resp = rec.get("response", "")
    return resp if isinstance(resp, str) else str(resp)


def _extract_gt_text_from_value(val: Any) -> str:
    if isinstance(val, dict):
        if "ground_truth" in val:
            val = val["ground_truth"]
        if isinstance(val, dict) and "target" in val:
            val = val["target"]
    if hasattr(val, "tolist"):
        try:
            val = val.tolist()
        except Exception:
            pass
    if isinstance(val, (list, tuple, set)):
        return "\n".join(str(x) for x in val)
    return str(val)


def _extract_reference_gt_text(rec: dict, gt_field: str) -> str:
    if gt_field in rec:
        return _extract_gt_text_from_value(rec.get(gt_field, ""))

    reward_model = rec.get("reward_model")
    if isinstance(reward_model, dict) and gt_field in reward_model:
        return _extract_gt_text_from_value(reward_model.get(gt_field, ""))

    if gt_field == "ground_truth" and isinstance(reward_model, dict):
        return _extract_gt_text_from_value(reward_model.get("ground_truth", ""))

    return ""


def _extract_hint_text(rec: dict, hint_max_steps: int) -> str:
    meta = _get_metadata(rec)
    candidates = [
        meta.get("hint"),
        rec.get("hint"),
        meta.get("hop_chain"),
        rec.get("hop_chain"),
    ]
    hint_val = next((x for x in candidates if x is not None), None)
    if hint_val is None:
        return ""

    if isinstance(hint_val, str):
        s = hint_val.strip()
        return s if s else ""

    if isinstance(hint_val, list):
        steps = [str(x).strip() for x in hint_val if str(x).strip()]
        if hint_max_steps > 0:
            steps = steps[:hint_max_steps]
        if not steps:
            return ""
        return (
            "Multi-hop reference chain (hints only; verify facts with the browsing tools):\n\n"
            + "\n\n".join(steps)
        )

    return str(hint_val).strip()


def _extract_source_docs(rec: dict, docs_field: str) -> list[Any]:
    if docs_field in rec and isinstance(rec.get(docs_field), list):
        return rec.get(docs_field, [])
    meta = _get_metadata(rec)
    if docs_field in meta and isinstance(meta.get(docs_field), list):
        return meta.get(docs_field, [])
    return []


def _format_source_docs_block(source_docs: list[Any]) -> str:
    if not source_docs:
        return ""
    lines: list[str] = ["The following documents may be helpful to you:"]
    for i, doc in enumerate(source_docs, start=1):
        if not isinstance(doc, dict):
            continue
        title = str(doc.get("title", "")).strip()
        url = str(doc.get("url", "")).strip()
        if title and url:
            lines.append(f"[{i}] {title} ({url})")
        elif title:
            lines.append(f"[{i}] {title}")
        elif url:
            lines.append(f"[{i}] {url}")
    if len(lines) == 1:
        return ""
    return "\n".join(lines)


def _inject_hint_into_prompt_str(prompt_str: str, hint: str) -> str:
    if not hint:
        return prompt_str
    idx = prompt_str.rfind(ASSISTANT_MARKER)
    if idx == -1:
        return f"{prompt_str.rstrip()}\n\nHint: {hint}\n{ASSISTANT_MARKER}"
    return f"{prompt_str[:idx].rstrip()}\n\nHint: {hint}\n\n{prompt_str[idx:]}"


def _inject_reference_into_prompt_str(prompt_str: str, gt_text: str) -> str:
    if not gt_text:
        return prompt_str
    ref_text = (
        "Here is a reference solution: "
        f"<answer>{gt_text}</answer> After understanding the reference solution, please try to solve this problem\n"
        "using your own approach below:"
    )
    idx = prompt_str.rfind(ASSISTANT_MARKER)
    if idx == -1:
        return f"{prompt_str.rstrip()}\n\n{ref_text}\n{ASSISTANT_MARKER}"
    return f"{prompt_str[:idx].rstrip()}\n\n{ref_text}\n\n{prompt_str[idx:]}"


def _inject_source_docs_into_prompt_str(prompt_str: str, source_docs_block: str) -> str:
    if not source_docs_block:
        return prompt_str
    idx = prompt_str.rfind(ASSISTANT_MARKER)
    if idx == -1:
        return f"{prompt_str.rstrip()}\n\n{source_docs_block}\n{ASSISTANT_MARKER}"
    return f"{prompt_str[:idx].rstrip()}\n\n{source_docs_block}\n\n{prompt_str[idx:]}"


def _compose_full_text(prompt_text: str, response_text: str) -> str:
    if response_text.startswith(ASSISTANT_MARKER) and prompt_text.endswith(ASSISTANT_MARKER):
        return prompt_text + response_text[len(ASSISTANT_MARKER) :]
    return prompt_text + response_text


def build_student_prompt_text(rec: dict, tokenizer: Any) -> str:
    return _get_base_prompt_text(rec, tokenizer)


def build_teacher_prompt_text(
    rec: dict,
    tokenizer: Any,
    *,
    inject_reference_gt: bool,
    reference_gt_field: str,
    inject_hint: bool,
    hint_max_steps: int,
    inject_source_docs: bool,
    source_docs_field: str,
) -> str:
    prompt_text = _get_base_prompt_text(rec, tokenizer)

    gt_text = _extract_reference_gt_text(rec, reference_gt_field) if inject_reference_gt else ""
    hint_text = _extract_hint_text(rec, hint_max_steps) if inject_hint else ""
    source_docs_block = (
        _format_source_docs_block(_extract_source_docs(rec, source_docs_field))
        if inject_source_docs
        else ""
    )

    if inject_reference_gt:
        # Reference -> hint -> docs (matches search_r1_opd ref-gt branch behavior).
        if gt_text:
            prompt_text = _inject_reference_into_prompt_str(prompt_text, gt_text)
        if hint_text:
            prompt_text = _inject_hint_into_prompt_str(prompt_text, hint_text)
        if source_docs_block:
            prompt_text = _inject_source_docs_into_prompt_str(prompt_text, source_docs_block)
    else:
        # Non-ref branch with hint+docs prefers docs before hint.
        if source_docs_block and hint_text:
            prompt_text = _inject_source_docs_into_prompt_str(prompt_text, source_docs_block)
            prompt_text = _inject_hint_into_prompt_str(prompt_text, hint_text)
        else:
            if hint_text:
                prompt_text = _inject_hint_into_prompt_str(prompt_text, hint_text)
            if source_docs_block:
                prompt_text = _inject_source_docs_into_prompt_str(prompt_text, source_docs_block)

    return prompt_text


def build_student_full_text(rec: dict, tokenizer: Any) -> str:
    return _compose_full_text(build_student_prompt_text(rec, tokenizer), _get_response_text(rec))


def build_teacher_full_text(
    rec: dict,
    tokenizer: Any,
    *,
    inject_reference_gt: bool,
    reference_gt_field: str,
    inject_hint: bool,
    hint_max_steps: int,
    inject_source_docs: bool,
    source_docs_field: str,
) -> str:
    teacher_prompt = build_teacher_prompt_text(
        rec,
        tokenizer,
        inject_reference_gt=inject_reference_gt,
        reference_gt_field=reference_gt_field,
        inject_hint=inject_hint,
        hint_max_steps=hint_max_steps,
        inject_source_docs=inject_source_docs,
        source_docs_field=source_docs_field,
    )
    return _compose_full_text(teacher_prompt, _get_response_text(rec))


async def _sglang_fetch_input_logprobs(
    session: Any,
    url: str,
    input_ids: list[int],
    text: str,
    timeout: float,
    logprob_start_len: int = 0,
) -> list[float]:
    import aiohttp

    async def _post_and_parse(payload: dict[str, Any], mode: str) -> list[float]:
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            resp.raise_for_status()
            out = await resp.json()

        meta = out.get("meta_info", {})
        items = meta.get("input_token_logprobs", [])
        if not isinstance(items, list) or len(items) == 0:
            keys = sorted(meta.keys()) if isinstance(meta, dict) else []
            raise RuntimeError(
                f"input_token_logprobs missing/empty ({mode}); "
                f"meta_info keys={keys}, url={url}"
            )
        logps: list[float] = []
        for item in items:
            if not isinstance(item, (list, tuple)) or len(item) < 1:
                continue
            lp = item[0]
            logps.append(0.0 if lp is None else float(lp))
        if len(logps) == 0:
            raise RuntimeError(f"parsed empty logprobs ({mode}); url={url}")
        return logps

    payload_common = {
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": 0,
            "skip_special_tokens": False,
        },
        "return_logprob": True,
        "logprob_start_len": int(max(0, logprob_start_len)),
    }

    # Primary path: input_ids (aligns with existing OPD/offline scripts).
    try:
        return await _post_and_parse(
            {
                **payload_common,
                "input_ids": input_ids,
            },
            mode="input_ids",
        )
    except Exception as e_ids:
        # Fallback path: text (for sglang variants that only expose input logprobs on text path).
        try:
            return await _post_and_parse(
                {
                    **payload_common,
                    "text": text,
                },
                mode="text",
            )
        except Exception as e_text:
            raise RuntimeError(
                "both input_ids/text logprob requests failed: "
                f"input_ids_err={e_ids}; text_err={e_text}"
            ) from e_text


async def run_sglang_logprobs(
    records: list[dict],
    tokenizer: Any,
    *,
    student_url: str,
    teacher_url: str,
    inject_reference_gt: bool,
    reference_gt_field: str,
    inject_hint: bool,
    hint_max_steps: int,
    inject_source_docs: bool,
    source_docs_field: str,
    max_length: int,
    timeout: float,
    concurrency: int,
    progress: bool,
    only_indices: set[int] | None = None,
) -> list[dict]:
    import aiohttp

    sem = asyncio.Semaphore(max(1, concurrency))
    total = len(records)
    same_endpoint = student_url.rstrip("/") == teacher_url.rstrip("/")

    if progress and same_endpoint:
        print(
            "[info] student_url == teacher_url, using sequential per-sample logprob requests to reduce peak memory.",
            file=sys.stderr,
        )

    async with aiohttp.ClientSession() as session:
        async def process_one(idx: int, rec: dict) -> None:
            if only_indices is not None and idx not in only_indices:
                rec["rollout_log_probs"] = []
                rec["teacher_log_probs"] = []
                rec["_analysis_skip_reason"] = "not_in_only_indices"
                return

            response_length = int(rec.get("response_length", 0) or 0)
            if response_length <= 0:
                response_ids = tokenizer(
                    _get_response_text(rec),
                    add_special_tokens=False,
                    return_tensors=None,
                ).get("input_ids", [])
                response_length = int(len(response_ids))
                rec["response_length"] = response_length

            if response_length <= 0:
                rec["rollout_log_probs"] = []
                rec["teacher_log_probs"] = []
                rec["_analysis_skip_reason"] = "empty_response"
                if progress:
                    print(f"[{idx + 1}/{total}] skip: empty response", file=sys.stderr)
                return

            student_full = build_student_full_text(rec, tokenizer)
            teacher_full = build_teacher_full_text(
                rec,
                tokenizer,
                inject_reference_gt=inject_reference_gt,
                reference_gt_field=reference_gt_field,
                inject_hint=inject_hint,
                hint_max_steps=hint_max_steps,
                inject_source_docs=inject_source_docs,
                source_docs_field=source_docs_field,
            )

            try:
                tok_kwargs: dict[str, Any] = {
                    "add_special_tokens": False,
                    "return_tensors": None,
                }
                # max_length <= 0 means do not truncate: tokenize full trajectory text.
                if max_length > 0:
                    tok_kwargs["truncation"] = True
                    tok_kwargs["max_length"] = max_length
                ids_student = tokenizer(student_full, **tok_kwargs)["input_ids"]
                ids_teacher = tokenizer(teacher_full, **tok_kwargs)["input_ids"]
            except Exception as e:
                print(f"[{idx + 1}/{total}] tokenization error: {e}", file=sys.stderr)
                rec["rollout_log_probs"] = []
                rec["teacher_log_probs"] = []
                rec["_analysis_skip_reason"] = f"tokenization_error: {e}"
                return

            if len(ids_student) <= response_length or len(ids_teacher) <= response_length:
                rec["rollout_log_probs"] = []
                rec["teacher_log_probs"] = []
                rec["_analysis_skip_reason"] = (
                    f"seq_too_short: student_len={len(ids_student)}, "
                    f"teacher_len={len(ids_teacher)}, response_length={response_length}"
                )
                if progress:
                    print(
                        f"[{idx + 1}/{total}] skip: seq too short for response_length={response_length}",
                        file=sys.stderr,
                    )
                return

            async with sem:
                try:
                    # Only request logprobs near the response tail to reduce memory pressure.
                    # Keep a small margin so different backend conventions still return enough tokens.
                    tail_margin = 32
                    student_logprob_start = max(0, len(ids_student) - response_length - tail_margin)
                    teacher_logprob_start = max(0, len(ids_teacher) - response_length - tail_margin)
                    if same_endpoint:
                        # For same-endpoint student/teacher comparison, serialize requests to avoid
                        # doubling prefill KV/logit memory and triggering OOM on long prompts.
                        student_lps = await _sglang_fetch_input_logprobs(
                            session,
                            student_url,
                            ids_student,
                            student_full,
                            timeout,
                            logprob_start_len=student_logprob_start,
                        )
                        teacher_lps = await _sglang_fetch_input_logprobs(
                            session,
                            teacher_url,
                            ids_teacher,
                            teacher_full,
                            timeout,
                            logprob_start_len=teacher_logprob_start,
                        )
                    else:
                        student_lps, teacher_lps = await asyncio.gather(
                            _sglang_fetch_input_logprobs(
                                session,
                                student_url,
                                ids_student,
                                student_full,
                                timeout,
                                logprob_start_len=student_logprob_start,
                            ),
                            _sglang_fetch_input_logprobs(
                                session,
                                teacher_url,
                                ids_teacher,
                                teacher_full,
                                timeout,
                                logprob_start_len=teacher_logprob_start,
                            ),
                        )
                except Exception as e:
                    print(f"[{idx + 1}/{total}] sglang error: {e}", file=sys.stderr)
                    rec["rollout_log_probs"] = []
                    rec["teacher_log_probs"] = []
                    rec["_analysis_skip_reason"] = f"sglang_error: {e}"
                    return

            if len(student_lps) < response_length or len(teacher_lps) < response_length:
                rec["rollout_log_probs"] = []
                rec["teacher_log_probs"] = []
                rec["_analysis_skip_reason"] = (
                    f"logprob_too_short: student_lp={len(student_lps)}, "
                    f"teacher_lp={len(teacher_lps)}, response_length={response_length}"
                )
                if progress:
                    print(f"[{idx + 1}/{total}] skip: logprob seq too short", file=sys.stderr)
                return

            rec["rollout_log_probs"] = student_lps[-response_length:]
            rec["teacher_log_probs"] = teacher_lps[-response_length:]
            rec["_analysis_skip_reason"] = ""
            if progress:
                print(f"[{idx + 1}/{total}] done (response_length={response_length})", file=sys.stderr)

        await asyncio.gather(*(process_one(i, rec) for i, rec in enumerate(records)))
    return records


def compute_reverse_kl_stats(
    records: list[dict],
    *,
    loss_mask_only: bool,
) -> tuple[list[dict], list[float], list[float], list[float]]:
    mean_rkl_list: list[float] = []
    sum_rkl_list: list[float] = []
    all_token_rkl: list[float] = []

    for rec in records:
        student_lp = rec.get("rollout_log_probs") or []
        teacher_lp = rec.get("teacher_log_probs") or []
        if not student_lp or not teacher_lp:
            rec["reverse_kl_mean"] = None
            rec["reverse_kl_sum"] = None
            rec["reverse_kl_n_tokens"] = 0
            rec["reverse_kl_n_model_tokens"] = 0
            continue

        student_arr = np.asarray(student_lp, dtype=np.float64)
        teacher_arr = np.asarray(teacher_lp, dtype=np.float64)
        n = min(len(student_arr), len(teacher_arr))
        if n <= 0:
            rec["reverse_kl_mean"] = None
            rec["reverse_kl_sum"] = None
            rec["reverse_kl_n_tokens"] = 0
            rec["reverse_kl_n_model_tokens"] = 0
            continue

        student_arr = student_arr[:n]
        teacher_arr = teacher_arr[:n]
        rec["reverse_kl_n_tokens"] = int(n)

        if loss_mask_only:
            mask = rec.get("loss_mask")
            if isinstance(mask, list):
                mask_arr = np.asarray(mask[:n], dtype=bool)
                if mask_arr.size > 0 and mask_arr.any():
                    student_arr = student_arr[mask_arr]
                    teacher_arr = teacher_arr[mask_arr]
                    rec["reverse_kl_n_model_tokens"] = int(mask_arr.sum())
                else:
                    rec["reverse_kl_mean"] = None
                    rec["reverse_kl_sum"] = None
                    rec["reverse_kl_n_model_tokens"] = 0
                    continue
            else:
                rec["reverse_kl_n_model_tokens"] = int(n)
        else:
            rec["reverse_kl_n_model_tokens"] = int(n)

        token_rkl = student_arr - teacher_arr
        rec["reverse_kl_mean"] = float(np.mean(token_rkl))
        rec["reverse_kl_sum"] = float(np.sum(token_rkl))
        rec["student_logp_mean"] = float(np.mean(student_arr))
        rec["teacher_logp_mean"] = float(np.mean(teacher_arr))

        mean_rkl_list.append(rec["reverse_kl_mean"])
        sum_rkl_list.append(rec["reverse_kl_sum"])
        all_token_rkl.extend(token_rkl.tolist())

    return records, mean_rkl_list, sum_rkl_list, all_token_rkl


def load_records(path: Path) -> list[dict]:
    records: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def save_records(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            out = {k: v for k, v in rec.items() if k != "tokens"}
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(f"Saved records with logprobs to: {path}", file=sys.stderr)


def print_summary(records: list[dict], mean_rkl: list[float], sum_rkl: list[float], all_token_rkl: list[float]) -> None:
    valid_mean = [x for x in mean_rkl if x is not None and np.isfinite(x)]
    valid_sum = [x for x in sum_rkl if x is not None and np.isfinite(x)]

    print("=== Search-Agent Policy Distribution Summary (student || teacher) ===")
    print(f"Total samples: {len(records)}")
    print(f"Samples with valid logprobs: {len(valid_mean)}")

    if valid_mean:
        arr = np.array(valid_mean)
        print(
            f"Per-sample mean reverse KL: mean={arr.mean():.6f}, std={arr.std():.6f}, "
            f"min={arr.min():.6f}, max={arr.max():.6f}"
        )
    if valid_sum:
        arr = np.array(valid_sum)
        print(f"Per-sample sum reverse KL: mean={arr.mean():.6f}, std={arr.std():.6f}")

    student_means = [r.get("student_logp_mean") for r in records if r.get("student_logp_mean") is not None]
    teacher_means = [r.get("teacher_logp_mean") for r in records if r.get("teacher_logp_mean") is not None]
    if student_means:
        arr = np.array(student_means)
        print(f"Student mean log-prob/token: mean={arr.mean():.6f}, std={arr.std():.6f}")
    if teacher_means:
        arr = np.array(teacher_means)
        print(f"Teacher mean log-prob/token: mean={arr.mean():.6f}, std={arr.std():.6f}")

    if all_token_rkl:
        arr = np.asarray(all_token_rkl, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size > 0:
            print(
                "Per-token reverse KL (student - teacher): "
                f"mean={arr.mean():.6f}, std={arr.std():.6f}, pct(student>teacher)={100.0 * (arr > 0).mean():.2f}%"
            )


def band_to_color(band: int) -> str:
    """Map signed rank band to color.

    band in {-5..-1, 0, +1..+5}
      - negative band: green (more negative -> darker green)
      - positive band: red   (more positive -> darker red)
      - zero: neutral white
    """
    greens = ["#e5f5e0", "#c7e9c0", "#a1d99b", "#74c476", "#31a354"]  # light -> dark
    reds = ["#fee0d2", "#fcae91", "#fb6a4a", "#de2d26", "#a50f15"]    # light -> dark
    if band < 0:
        idx = min(5, max(1, -int(band))) - 1
        return greens[idx]
    if band > 0:
        idx = min(5, max(1, int(band))) - 1
        return reds[idx]
    return "#ffffff"


def build_signed_rank_bands(values: list[float]) -> np.ndarray:
    """Build signed rank bands from raw per-token (student - teacher) log-prob diff.

    Negative values are ranked among negatives only, mapped to -1..-5.
    Positive values are ranked among positives only, mapped to +1..+5.
    Zero/non-finite values are mapped to 0.
    """
    arr = np.asarray(values, dtype=np.float64)
    bands = np.zeros(len(arr), dtype=np.int64)
    if arr.size == 0:
        return bands

    finite = np.isfinite(arr)

    neg_idx = np.where(finite & (arr < 0))[0]
    if neg_idx.size > 0:
        neg_vals = arr[neg_idx]
        if neg_idx.size == 1:
            neg_levels = np.array([5], dtype=np.int64)
        else:
            order = np.argsort(neg_vals, kind="stable")  # most negative first
            ranks = np.empty_like(order)
            ranks[order] = np.arange(neg_idx.size)
            neg_levels = 5 - (ranks * 4) // (neg_idx.size - 1)  # 5..1
        bands[neg_idx] = -neg_levels

    pos_idx = np.where(finite & (arr > 0))[0]
    if pos_idx.size > 0:
        pos_vals = arr[pos_idx]
        if pos_idx.size == 1:
            pos_levels = np.array([5], dtype=np.int64)
        else:
            order = np.argsort(pos_vals, kind="stable")  # smallest positive first
            ranks = np.empty_like(order)
            ranks[order] = np.arange(pos_idx.size)
            pos_levels = 1 + (ranks * 4) // (pos_idx.size - 1)  # 1..5
        bands[pos_idx] = pos_levels

    return bands


def _escape_html(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _get_response_tokens_and_probs(
    rec: dict,
    tokenizer: Any,
) -> list[tuple[str, float, float, float]]:
    response_length = int(rec.get("response_length", 0))
    student_lp = rec.get("rollout_log_probs") or []
    teacher_lp = rec.get("teacher_log_probs") or []
    n = min(response_length, len(student_lp), len(teacher_lp))
    if n <= 0:
        return []

    response_text = _get_response_text(rec)
    response_ids = tokenizer(
        response_text,
        add_special_tokens=False,
        return_tensors=None,
    ).get("input_ids", [])
    if len(response_ids) >= n:
        response_ids = response_ids[-n:]
    else:
        # Best-effort fallback; keep display length aligned with log-prob vectors.
        response_ids = response_ids + ([response_ids[-1]] * (n - len(response_ids)) if response_ids else [0] * n)

    token_strs = tokenizer.convert_ids_to_tokens(response_ids)
    display_strs: list[str] = []
    for tok in token_strs:
        if tok is None:
            display_strs.append("?")
        elif hasattr(tokenizer, "convert_tokens_to_string"):
            display_strs.append(tokenizer.convert_tokens_to_string([tok]) or tok)
        else:
            display_strs.append(str(tok))

    s = np.asarray(student_lp[:n], dtype=np.float64)
    t = np.asarray(teacher_lp[:n], dtype=np.float64)
    diff = (s - t).tolist()
    s_prob = [float(np.exp(min(0.0, x))) for x in s]
    t_prob = [float(np.exp(min(0.0, x))) for x in t]
    return list(zip(display_strs, diff, s_prob, t_prob, strict=False))


def write_sample_html(
    rec: dict,
    tokenizer: Any,
    out_path: Path,
    *,
    inject_reference_gt: bool,
    reference_gt_field: str,
    inject_hint: bool,
    hint_max_steps: int,
    inject_source_docs: bool,
    source_docs_field: str,
    max_tokens: int,
) -> None:
    data = _get_response_tokens_and_probs(rec, tokenizer)
    if not data:
        print(f"[html] skip {out_path}: no token data", file=sys.stderr)
        return
    total_tokens = len(data)
    # max_tokens <= 0 means "show all response tokens".
    if max_tokens > 0:
        data = data[:max_tokens]
    token_strs, token_diff, student_probs, teacher_probs = zip(*data, strict=False)

    bands = build_signed_rank_bands([float(x) for x in token_diff])

    student_prompt = build_student_prompt_text(rec, tokenizer)
    teacher_prompt = build_teacher_prompt_text(
        rec,
        tokenizer,
        inject_reference_gt=inject_reference_gt,
        reference_gt_field=reference_gt_field,
        inject_hint=inject_hint,
        hint_max_steps=hint_max_steps,
        inject_source_docs=inject_source_docs,
        source_docs_field=source_docs_field,
    )

    spans: list[str] = []
    for tok, d, sp, tp, b in zip(
        token_strs,
        token_diff,
        student_probs,
        teacher_probs,
        bands.tolist(),
        strict=False,
    ):
        color = band_to_color(int(b))
        safe_tok = _escape_html(tok)
        spans.append(
            f'<span class="token" style="background:{color};" '
            f'title="student-teacher={float(d):.4f}, signed-band={int(b):+d}/5, '
            f'studentP={float(sp):.4f}, teacherP={float(tp):.4f}">{safe_tok}</span>'
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Search-Agent Policy Diff (sample)</title>
  <style>
    body {{
      font-family: "Segoe UI", system-ui, sans-serif;
      max-width: 52em;
      margin: 1.8rem auto 3rem auto;
      padding: 0 1rem;
      color: #1a1a1a;
      line-height: 1.55;
    }}
    h1 {{ font-size: 1.4rem; margin-bottom: 0.4rem; }}
    h2 {{ font-size: 1.05rem; margin-top: 1.2rem; margin-bottom: 0.45rem; }}
    pre {{
      white-space: pre-wrap;
      background: #f7f7f7;
      border: 1px solid #e0e0e0;
      border-radius: 7px;
      padding: 0.7rem 0.85rem;
      font-size: 0.88rem;
    }}
    .token {{
      display: inline;
      border-radius: 3px;
      padding: 0.08em 0.14em;
      margin: 0 0.03em;
    }}
  </style>
</head>
<body>
  <h1>Search-Agent Policy Diff (same response tokens)</h1>
  <p>Color by signed-rank <code>log p_student - log p_teacher</code>: negative→green, positive→red.</p>
b  <h2>Student Prompt</h2>
  <pre>{_escape_html(student_prompt)}</pre>
  <h2>Teacher Prompt</h2>
  <pre>{_escape_html(teacher_prompt)}</pre>
  <h2>Response Tokens (highlighted)</h2>
  <p>Shown tokens: {len(token_strs)} / total aligned response tokens: {total_tokens}</p>
  <pre>{''.join(spans)}</pre>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"[html] saved {out_path}", file=sys.stderr)


def plot_figures(
    records: list[dict],
    mean_rkl: list[float],
    sum_rkl: list[float],
    all_token_rkl: list[float],
    out_dir: Path,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots.", file=sys.stderr)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    valid_mean = [x for x in mean_rkl if x is not None and np.isfinite(x)]
    valid_sum = [x for x in sum_rkl if x is not None and np.isfinite(x)]

    fig, ax = plt.subplots(figsize=(7, 4))
    if valid_mean:
        ax.hist(valid_mean, bins=min(60, max(10, len(valid_mean) // 5)), edgecolor="black", alpha=0.7)
        ax.axvline(np.mean(valid_mean), color="red", linestyle="--", label=f"mean={np.mean(valid_mean):.4f}")
        ax.legend()
    ax.set_xlabel("Reverse KL (mean over tokens per sample)")
    ax.set_ylabel("Count")
    ax.set_title("Per-sample mean reverse KL (student || teacher)")
    fig.tight_layout()
    fig.savefig(out_dir / "policy_dist_rkl_mean_per_sample_hist.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    if valid_sum:
        ax.hist(valid_sum, bins=min(60, max(10, len(valid_sum) // 5)), edgecolor="black", alpha=0.7)
        ax.axvline(np.mean(valid_sum), color="red", linestyle="--", label=f"mean={np.mean(valid_sum):.4f}")
        ax.legend()
    ax.set_xlabel("Reverse KL (sum over tokens per sample)")
    ax.set_ylabel("Count")
    ax.set_title("Per-sample sum reverse KL (student || teacher)")
    fig.tight_layout()
    fig.savefig(out_dir / "policy_dist_rkl_sum_per_sample_hist.png", dpi=150)
    plt.close(fig)

    if all_token_rkl:
        arr = np.asarray(all_token_rkl, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size > 0:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.hist(arr, bins=min(100, max(10, arr.size // 20)), edgecolor="black", alpha=0.7)
            ax.axvline(np.mean(arr), color="red", linestyle="--", label=f"mean={np.mean(arr):.4f}")
            ax.set_xlabel("Per-token reverse KL (student - teacher)")
            ax.set_ylabel("Count")
            ax.set_title("Per-token reverse KL distribution")
            ax.legend()
            fig.tight_layout()
            fig.savefig(out_dir / "policy_dist_rkl_per_token_hist.png", dpi=150)
            plt.close(fig)

    student_means = [r.get("student_logp_mean") for r in records if r.get("student_logp_mean") is not None]
    teacher_means = [r.get("teacher_logp_mean") for r in records if r.get("teacher_logp_mean") is not None]
    if student_means and teacher_means and len(student_means) == len(teacher_means):
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(teacher_means, student_means, alpha=0.5, s=10)
        mn = min(min(student_means), min(teacher_means))
        mx = max(max(student_means), max(teacher_means))
        ax.plot([mn, mx], [mn, mx], "r--", linewidth=0.8, label="y=x")
        ax.set_xlabel("Teacher mean log-prob per sample")
        ax.set_ylabel("Student mean log-prob per sample")
        ax.set_title("Student vs teacher mean log-prob")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "policy_dist_student_vs_teacher_logp.png", dpi=150)
        plt.close(fig)

    print(f"Saved figures to: {out_dir}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offline Search-R1 policy-distribution analysis using student/teacher sglang logprobs."
    )
    parser.add_argument("jsonl", type=Path, help="Path to rollout JSONL.")
    parser.add_argument(
        "--student-model",
        "--tokenizer",
        dest="student_model",
        required=True,
        help="Tokenizer path (usually student model path).",
    )
    parser.add_argument("--student-url", required=True, help="Student sglang /generate URL.")
    parser.add_argument(
        "--teacher-url",
        default=None,
        help="Teacher sglang /generate URL. If omitted, reuse --student-url (same policy, different prompt).",
    )

    parser.add_argument("--max-samples", type=int, default=None, help="Max samples to process.")
    parser.add_argument(
        "--max-length",
        type=int,
        default=0,
        help="Tokenizer max length. <=0 means no truncation (use full trajectory text).",
    )
    parser.add_argument("--concurrency", type=int, default=8, help="Parallel HTTP requests.")
    parser.add_argument("--timeout", type=float, default=180.0, help="HTTP timeout (seconds).")

    teacher_group = parser.add_argument_group("Teacher Prompt Injection")
    teacher_group.add_argument(
        "--teacher-with-reference-gt",
        "--teacher-with-gold",
        dest="teacher_with_reference_gt",
        action="store_true",
        help="Inject reference ground truth into teacher prompt.",
    )
    teacher_group.add_argument(
        "--teacher-reference-gt-field",
        default="ground_truth",
        help="Ground-truth field name (default: ground_truth).",
    )
    teacher_group.add_argument(
        "--teacher-with-hint",
        action="store_true",
        help="Inject hint into teacher prompt (from metadata.hint / hint / hop_chain).",
    )
    teacher_group.add_argument(
        "--hint-max-steps",
        type=int,
        default=2,
        help="Max steps when hint is a list (default: 2).",
    )
    teacher_group.add_argument(
        "--teacher-with-source-docs",
        action="store_true",
        help="Inject source docs into teacher prompt (from source_docs field).",
    )
    teacher_group.add_argument(
        "--source-docs-field",
        default="source_docs",
        help="Source docs field name (default: source_docs).",
    )

    lookup_group = parser.add_argument_group("Lookup Enrichment")
    lookup_group.add_argument(
        "--lookup-jsonl",
        type=Path,
        default=None,
        help="Optional dataset JSONL used to fill missing hint/source_docs by matching sample index/id/question.",
    )
    lookup_group.add_argument(
        "--lookup-overwrite",
        action="store_true",
        help="Overwrite existing hint/source_docs with lookup values (default: fill missing only).",
    )

    parser.add_argument(
        "--loss-mask-only",
        action="store_true",
        help="Compute KL on loss_mask==1 tokens only.",
    )
    parser.add_argument("--no-progress", action="store_true", help="Disable per-sample progress logs.")
    parser.add_argument("--save-logprobs", type=Path, default=None, help="Save enriched JSONL with logprobs.")
    parser.add_argument("-o", "--out-dir", type=Path, default=None, help="Output directory for figures.")
    parser.add_argument("--no-plot", action="store_true", help="Skip plotting.")
    parser.add_argument("--viz-html", action="store_true", help="Write per-sample HTML token highlight.")
    parser.add_argument(
        "--viz-samples",
        nargs="+",
        type=int,
        default=None,
        metavar="N",
        help="Sample indices for HTML output. Default: first sample only.",
    )
    parser.add_argument(
        "--viz-max-tokens",
        type=int,
        default=0,
        help="Max response tokens shown in each HTML file. <=0 means show all aligned response tokens.",
    )
    parser.add_argument(
        "--only-viz-samples",
        action="store_true",
        help="Compute logprobs / KL stats only for --viz-samples indices.",
    )

    args = parser.parse_args()

    if np is None:
        print("numpy is required. Please install: pip install numpy", file=sys.stderr)
        return 1

    if not args.jsonl.exists():
        print(f"File not found: {args.jsonl}", file=sys.stderr)
        return 1

    records = load_records(args.jsonl)
    if not records:
        print("No records found in JSONL.", file=sys.stderr)
        return 1

    if args.max_samples is not None and args.max_samples > 0:
        records = records[: args.max_samples]

    if args.lookup_jsonl is not None:
        enrich_records_from_lookup(
            records,
            args.lookup_jsonl,
            source_docs_field=args.source_docs_field,
            overwrite=bool(args.lookup_overwrite),
        )

    print(f"Loaded {len(records)} samples.", file=sys.stderr)
    print(f"Loading tokenizer from {args.student_model} ...", file=sys.stderr)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)

    teacher_url = args.teacher_url or args.student_url
    print(f"Student URL: {args.student_url}", file=sys.stderr)
    print(f"Teacher URL: {teacher_url}", file=sys.stderr)
    print(
        "Teacher injection: "
        f"ref_gt={args.teacher_with_reference_gt}, "
        f"hint={args.teacher_with_hint}, "
        f"source_docs={args.teacher_with_source_docs}",
        file=sys.stderr,
    )
    if (
        teacher_url.rstrip("/") == args.student_url.rstrip("/")
        and not args.teacher_with_reference_gt
        and not args.teacher_with_hint
        and not args.teacher_with_source_docs
    ):
        print(
            "[warn] teacher_url == student_url and no teacher prompt injection is enabled; "
            "student/teacher prompts are likely identical, so reverse KL may be near zero.",
            file=sys.stderr,
        )

    only_indices: set[int] | None = None
    if args.only_viz_samples:
        if args.viz_samples:
            only_indices = {i for i in args.viz_samples if 0 <= i < len(records)}
            if not only_indices:
                print("[warn] --only-viz-samples set but no valid --viz-samples in range.", file=sys.stderr)
        else:
            print("[warn] --only-viz-samples set but --viz-samples is empty; processing all samples.", file=sys.stderr)

    records = asyncio.run(
        run_sglang_logprobs(
            records,
            tokenizer,
            student_url=args.student_url,
            teacher_url=teacher_url,
            inject_reference_gt=args.teacher_with_reference_gt,
            reference_gt_field=args.teacher_reference_gt_field,
            inject_hint=args.teacher_with_hint,
            hint_max_steps=args.hint_max_steps,
            inject_source_docs=args.teacher_with_source_docs,
            source_docs_field=args.source_docs_field,
            max_length=args.max_length,
            timeout=args.timeout,
            concurrency=args.concurrency,
            progress=not args.no_progress,
            only_indices=only_indices,
        )
    )

    stats_records = records
    if only_indices is not None:
        stats_records = [records[i] for i in sorted(only_indices)]

    stats_records, mean_rkl, sum_rkl, all_token_rkl = compute_reverse_kl_stats(
        stats_records, loss_mask_only=args.loss_mask_only
    )
    print_summary(stats_records, mean_rkl, sum_rkl, all_token_rkl)

    if args.out_dir and not args.no_plot:
        plot_figures(stats_records, mean_rkl, sum_rkl, all_token_rkl, args.out_dir)

    if args.save_logprobs:
        save_records(records, args.save_logprobs)

    if args.viz_html:
        viz_dir = args.out_dir if args.out_dir is not None else Path("policy_dist_html")
        valid_indices = [
            i
            for i, r in enumerate(records)
            if len(r.get("rollout_log_probs") or []) > 0 and len(r.get("teacher_log_probs") or []) > 0
        ]
        if args.viz_samples:
            sample_indices = [i for i in args.viz_samples if i in valid_indices]
        else:
            sample_indices = valid_indices[:1]

        if not sample_indices:
            reason_counts: dict[str, int] = {}
            for r in records:
                reason = str(r.get("_analysis_skip_reason") or "no_logprobs")
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
            sorted_reasons = sorted(reason_counts.items(), key=lambda x: x[1], reverse=True)
            print(
                "[html] no valid samples for visualization. top reasons: "
                + ", ".join(f"{k}={v}" for k, v in sorted_reasons[:5]),
                file=sys.stderr,
            )
        for idx in sample_indices:
            write_sample_html(
                records[idx],
                tokenizer,
                viz_dir / f"policy_dist_sample_{idx}.html",
                inject_reference_gt=args.teacher_with_reference_gt,
                reference_gt_field=args.teacher_reference_gt_field,
                inject_hint=args.teacher_with_hint,
                hint_max_steps=args.hint_max_steps,
                inject_source_docs=args.teacher_with_source_docs,
                source_docs_field=args.source_docs_field,
                max_tokens=args.viz_max_tokens,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
