#!/usr/bin/env python3
"""Offline script: compare policy distributions under two different prompts (same model).

Uses a single sglang server.  For each rollout sample the model scores:
  - "base" prompt  : rendered_initial_prompt + response  (no hint/gold)
  - "hinted" prompt: teacher prompt with hint or gold injected + same response

Per-token log-prob difference  Δ = log p_hinted(x_t) - log p_base(x_t)  is computed
and rendered as an interactive HTML report.  Positive Δ means the hinted context
assigns higher probability to the token (hint helps); negative means it hurts.

Typical usage:
  # Compare base vs gold-injected prompt:
  python examples/search-r1/scripts/compute_search_agent_policy_dist_offline.py \\
    rollout.jsonl \\
    --model-url http://127.0.0.1:13149/generate \\
    --tokenizer /path/to/Qwen3-4B \\
    --teacher-with-gold \\
    -o policy_dist.html

  # Compare base vs hop-chain-hint-injected prompt:
  python ... rollout.jsonl ... --teacher-with-hint --hint-max-steps 2 -o out.html

  # Only on model-generated tokens (requires loss_mask field in JSONL):
  python ... rollout.jsonl ... --teacher-with-gold --loss-mask-only -o out.html
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np

# ---------------------------------------------------------------------------
# Prompt rendering (search_agent)
# ---------------------------------------------------------------------------

def _get_search_tools():
    try:
        from search_agent.tools import SEARCH_TOOLS, SYSTEM_PROMPT_BASE
        return SEARCH_TOOLS, SYSTEM_PROMPT_BASE
    except ImportError:
        return None, None


def _build_system_prompt(base: str) -> str:
    import datetime
    return f"{base}"


def _render_teacher_prompt(
    prompt: Any,
    tokenizer: Any,
    *,
    inject_gold: bool,
    inject_hint: bool,
    gold_text: str,
    hint_steps: list[str],
    hint_max_steps: int,
) -> str | None:
    """Re-render prompt with optional injection using search_agent tools schema."""
    search_tools, system_prompt_base = _get_search_tools()
    if search_tools is None:
        return None

    import copy

    if isinstance(prompt, str):
        msgs_raw = [{"role": "user", "content": prompt}]
    elif isinstance(prompt, list):
        msgs_raw = copy.deepcopy(prompt)
    else:
        msgs_raw = [{"role": "user", "content": str(prompt)}]

    messages: list[dict] = [{"role": "system", "content": _build_system_prompt(system_prompt_base)}]
    for m in msgs_raw:
        if isinstance(m, dict) and m.get("role") == "system":
            continue
        messages.append(m if isinstance(m, dict) else {"role": "user", "content": str(m)})

    if inject_gold and gold_text:
        ref = (
            f"\n\nHere is a reference solution: <answer>{gold_text}</answer> "
            "After understanding the reference solution, please try to solve this problem using your own approach below:"
        )
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                c = messages[i].get("content", "")
                messages[i]["content"] = (c.rstrip() if isinstance(c, str) else str(c)) + ref
                break

    if inject_hint and hint_steps:
        steps = [s.strip() for s in hint_steps if isinstance(s, str) and s.strip()][:hint_max_steps]
        if steps:
            block = (
                "\n\nMulti-hop reference chain (hints only; verify facts with the browsing tools):\n\n"
                + "\n\n".join(steps) + "\n"
            )
            for i in range(len(messages) - 1, -1, -1):
                if messages[i].get("role") == "user":
                    c = messages[i].get("content", "")
                    messages[i]["content"] = (c.rstrip() if isinstance(c, str) else str(c)) + block
                    break

    try:
        return tokenizer.apply_chat_template(
            messages,
            tools=search_tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
            truncate_history_thinking=False,
        )
    except Exception as e:
        print(f"[warn] apply_chat_template failed: {e}", file=sys.stderr)
        return None


# ---------------------------------------------------------------------------
# Full-text builders
# ---------------------------------------------------------------------------

def _extract_gold_text(rec: dict) -> str:
    def _from_gt_container(obj: Any) -> str:
        if not isinstance(obj, dict):
            return ""
        gt = obj.get("ground_truth", {})
        t = gt.get("target", "") if isinstance(gt, dict) else str(gt)
        if isinstance(t, (list, tuple)):
            return ", ".join(str(x).strip() for x in t if str(x).strip())
        return str(t).strip()

    for container_key in ("reward_model", "label"):
        val = _from_gt_container(rec.get(container_key))
        if val:
            return val

    # Fallbacks for datasets not using reward_model.ground_truth.target.
    for cand in (
        rec.get("answer"),
        rec.get("ground_truth"),
        rec.get("gold_answer"),
        rec.get("golden_answer"),
        rec.get("golden_answers"),
        (rec.get("metadata") or {}).get("ground_truth") if isinstance(rec.get("metadata"), dict) else None,
        (rec.get("metadata") or {}).get("answer") if isinstance(rec.get("metadata"), dict) else None,
    ):
        if cand is None:
            continue
        if isinstance(cand, (list, tuple)):
            joined = ", ".join(str(x).strip() for x in cand if str(x).strip())
            if joined:
                return joined
            continue
        s = str(cand).strip()
        if s:
            return s
    return ""


def _get_prompt_text_for_base(rec: dict) -> str:
    rendered = rec.get("rendered_initial_prompt")
    if isinstance(rendered, str) and rendered:
        return rendered
    for key in ("prompt", "original_prompt"):
        val = rec.get(key)
        if isinstance(val, str) and val:
            return val
    return ""


def build_base_full_text(rec: dict) -> str:
    rendered = _get_prompt_text_for_base(rec)
    response = rec.get("response") or ""
    return rendered + response


def build_hinted_full_text(
    rec: dict,
    tokenizer: Any,
    *,
    inject_gold: bool,
    inject_hint: bool,
    hint_max_steps: int,
) -> str:
    if not inject_gold and not inject_hint:
        return build_base_full_text(rec)

    gold_text = _extract_gold_text(rec) if inject_gold else ""

    hint = rec.get("hint")
    if isinstance(hint, str):
        hint_steps = [hint] if hint.strip() else []
    elif isinstance(hint, list):
        hint_steps = [s for s in hint if isinstance(s, str) and s.strip()]
    else:
        hint_steps = []

    prompt = rec.get("prompt") or rec.get("original_prompt")
    rendered = _render_teacher_prompt(
        prompt, tokenizer,
        inject_gold=inject_gold,
        inject_hint=inject_hint,
        gold_text=gold_text,
        hint_steps=hint_steps,
        hint_max_steps=hint_max_steps,
    )
    if rendered is None:
        return build_base_full_text(rec)
    return rendered + (rec.get("response") or "")


# ---------------------------------------------------------------------------
# Turn-level TPS helpers
# ---------------------------------------------------------------------------

_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_EXACT_ANSWER_RE = re.compile(r"Exact Answer\s*:\s*(.+?)(?:\n|$)", re.IGNORECASE)
_TOOL_RESPONSE_DELTA_RE = re.compile(
    r"<\|im_start\|>tool\n<tool_response>\n.*?\n</tool_response>\n<\|im_end\|>\n<\|im_start\|>assistant\n",
    re.DOTALL,
)
_TOOL_CALL_BODY_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)


def _extract_pred_answer_text(rec: dict) -> str:
    response = rec.get("response")
    if not isinstance(response, str):
        response = str(response or "")
    response_unescaped = html.unescape(response)

    for text in (response, response_unescaped):
        m_list = _ANSWER_RE.findall(text)
        if m_list:
            # Use the last non-empty closed <answer> block.
            for m in reversed(m_list):
                s = str(m).strip()
                if s:
                    return s

    # Fallback: unclosed <answer> ... (to end / next chat marker).
    for text in (response, response_unescaped):
        lo = text.lower()
        pos = lo.rfind("<answer>")
        if pos >= 0:
            tail = text[pos + len("<answer>") :]
            cut = re.split(r"(?:<\|im_end\|>|<\|im_start\|>|</answer>)", tail, maxsplit=1)[0]
            s = cut.strip()
            if s:
                return s

    m_exact = _EXACT_ANSWER_RE.search(response_unescaped)
    if m_exact:
        val = str(m_exact.group(1)).strip()
        m_in = _ANSWER_RE.search(val)
        if m_in:
            return str(m_in.group(1)).strip()
        return val

    meta = rec.get("metadata")
    if isinstance(meta, dict):
        for key in ("pred_answer", "final_answer", "answer", "model_answer"):
            v = meta.get(key)
            if isinstance(v, str) and v.strip():
                return v.strip()

    if "<|im_start|>assistant\n" in response:
        tail = response.split("<|im_start|>assistant\n")[-1]
        tail = re.sub(r"<tool_call>.*?</tool_call>", " ", tail, flags=re.DOTALL)
        tail = re.sub(r"<tool_response>.*?</tool_response>", " ", tail, flags=re.DOTALL)
        tail = re.sub(r"\s+", " ", tail).strip()
        if tail:
            return tail

    return ""


def _wrap_answer_for_scoring(answer_text: str) -> str:
    s = str(answer_text or "").strip()
    if not s:
        return ""
    if re.match(r"^\s*<answer>.*</answer>\s*$", s, flags=re.DOTALL | re.IGNORECASE):
        return s
    return f"<answer>{s}</answer>"


def _strip_generated_answer_from_prefix(prefix_text: str, rendered_prompt: str) -> str:
    """Remove generated answer segment from prefix before appending scoring answer.

    This avoids duplicate answer tags like:
      ...<answer>model_answer</answer><answer>candidate</answer>
    on late-turn prefixes that already include a produced final answer.
    """
    p = prefix_text if isinstance(prefix_text, str) else str(prefix_text or "")
    r = rendered_prompt if isinstance(rendered_prompt, str) else str(rendered_prompt or "")
    if not p:
        return p

    if r and p.startswith(r):
        tail = p[len(r) :]
        idx = tail.lower().rfind("<answer>")
        if idx >= 0:
            return r + tail[:idx]
        return p

    # Fallback when rendered prompt prefix is unavailable.
    idx = p.lower().rfind("<answer>")
    if idx >= 0:
        as_idx = p.lower().rfind("<|im_start|>assistant")
        if as_idx >= 0 and idx > as_idx:
            return p[:idx]
    return p


def _split_turn_chunks(response: str) -> list[str]:
    if not isinstance(response, str) or not response:
        return []

    chunks: list[str] = []
    cursor = 0
    for m in _TOOL_RESPONSE_DELTA_RE.finditer(response):
        end = m.end()
        if end > cursor:
            part = response[cursor:end]
            if part:
                chunks.append(part)
        cursor = end

    if cursor < len(response):
        tail = response[cursor:]
        if tail:
            chunks.append(tail)

    if not chunks:
        chunks.append(response)

    return chunks


def _build_turn_prefixes(rec: dict) -> list[str]:
    prompt = rec.get("rendered_initial_prompt")
    if not isinstance(prompt, str) or not prompt:
        p_alt = rec.get("prompt")
        if isinstance(p_alt, str) and p_alt:
            prompt = p_alt
        else:
            p_alt = rec.get("original_prompt")
            if isinstance(p_alt, str) and p_alt:
                prompt = p_alt
    if not isinstance(prompt, str):
        prompt = str(prompt or "")

    response = rec.get("response")
    if not isinstance(response, str):
        response = str(response or "")

    turns = _split_turn_chunks(response)
    prefixes = [prompt]
    cur = prompt
    for t in turns:
        cur += t
        prefixes.append(cur)
    return prefixes


def _tool_call_body_spans_by_turn(response: str) -> list[list[tuple[int, int]]]:
    """Return char spans of <tool_call>...</tool_call> body for each turn chunk."""
    if not isinstance(response, str) or not response:
        return []
    spans_by_turn: list[list[tuple[int, int]]] = []
    chunks = _split_turn_chunks(response)
    cursor = 0
    for chunk in chunks:
        turn_spans: list[tuple[int, int]] = []
        for m in _TOOL_CALL_BODY_RE.finditer(chunk):
            s = cursor + m.start(1)
            e = cursor + m.end(1)
            if e > s:
                turn_spans.append((s, e))
        spans_by_turn.append(turn_spans)
        cursor += len(chunk)
    # Drop trailing non-tool "answer-only" chunk if present.
    if spans_by_turn and len(spans_by_turn[-1]) == 0:
        spans_by_turn = spans_by_turn[:-1]
    return spans_by_turn


def _char_spans_to_token_indices(
    tokenizer: Any,
    text: str,
    spans: list[tuple[int, int]],
    *,
    max_tokens: int,
) -> list[int]:
    if not spans or max_tokens <= 0:
        return []

    # Prefer exact offset mapping when available.
    try:
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.get("offset_mapping")
        if isinstance(offsets, list) and offsets:
            idxs: list[int] = []
            for i, off in enumerate(offsets):
                if i >= max_tokens:
                    break
                if not isinstance(off, (list, tuple)) or len(off) < 2:
                    continue
                a, b = int(off[0]), int(off[1])
                if b <= a:
                    continue
                for s, e in spans:
                    if b > s and a < e:
                        idxs.append(i)
                        break
            return idxs
    except Exception:
        pass

    # Fallback: map by token counts of prefixes.
    idx_set: set[int] = set()
    for s, e in spans:
        try:
            s_tok = len(tokenizer(text[:s], add_special_tokens=False)["input_ids"])
            e_tok = len(tokenizer(text[:e], add_special_tokens=False)["input_ids"])
        except Exception:
            continue
        s_tok = max(0, min(s_tok, max_tokens))
        e_tok = max(0, min(e_tok, max_tokens))
        for i in range(s_tok, e_tok):
            idx_set.add(i)
    return sorted(idx_set)


def compute_tool_call_turn_reverse_kl(records: list[dict], tokenizer: Any) -> list[dict]:
    """Per-turn avg reverse-kl proxy on tool_call body tokens: mean(log p_base - log p_hinted)."""
    for rec in records:
        base_lp = np.asarray(rec.get("base_log_probs") or [], dtype=np.float64)
        hinted_lp = np.asarray(rec.get("hinted_log_probs") or [], dtype=np.float64)
        n = min(len(base_lp), len(hinted_lp))

        rec["tool_call_turn_reverse_kl"] = []
        rec["tool_call_turn_token_counts"] = []
        rec["tool_call_turn_reverse_kl_mean"] = None

        if n <= 0:
            continue

        response = rec.get("response")
        if not isinstance(response, str):
            response = str(response or "")
        if not response:
            continue

        spans_by_turn = _tool_call_body_spans_by_turn(response)
        if not spans_by_turn:
            continue

        token_rkl = base_lp[:n] - hinted_lp[:n]
        turn_vals: list[float | None] = []
        turn_counts: list[int] = []
        for turn_spans in spans_by_turn:
            idxs = _char_spans_to_token_indices(tokenizer, response, turn_spans, max_tokens=n)
            if not idxs:
                turn_vals.append(None)
                turn_counts.append(0)
                continue
            arr = token_rkl[np.asarray(idxs, dtype=np.int64)]
            turn_vals.append(float(np.mean(arr)))
            turn_counts.append(int(len(idxs)))

        rec["tool_call_turn_reverse_kl"] = turn_vals
        rec["tool_call_turn_token_counts"] = turn_counts
        valid = [x for x in turn_vals if x is not None]
        if valid:
            rec["tool_call_turn_reverse_kl_mean"] = float(np.mean(np.asarray(valid, dtype=np.float64)))

    return records


def _tail_truncate_token_ids(ids: list[int], max_length: int) -> list[int]:
    if max_length > 0 and len(ids) > max_length:
        return ids[-max_length:]
    return ids


def _align_logprobs_to_input_ids(logprobs: list[float], input_len: int) -> list[float]:
    """Best-effort alignment between returned input-token logprobs and input_ids length.

    Different backend versions may return:
      - exactly len(input_ids)
      - len(input_ids)+1 with a BOS-like slot
      - a longer list (extra prefix slots)
      - a shorter tail-only list
    """
    if input_len <= 0:
        return []
    if not logprobs:
        return []
    n = len(logprobs)
    if n == input_len:
        return logprobs
    if n == input_len + 1:
        return logprobs[1:]
    if n > input_len + 1:
        # Prefer dropping the first slot if present, then keep the aligned tail.
        tail = logprobs[1:] if (n - 1) >= input_len else logprobs
        return tail[-input_len:]
    # n < input_len: likely tail-only return; keep as-is and let caller use answer tail.
    return logprobs


# ---------------------------------------------------------------------------
# sglang logprob fetch
# ---------------------------------------------------------------------------

async def _fetch_logprobs(
    session: aiohttp.ClientSession,
    url: str,
    input_ids: list[int],
    timeout: float,
) -> list[float]:
    payload = {
        "input_ids": input_ids,
        "sampling_params": {"temperature": 0, "max_new_tokens": 0, "skip_special_tokens": False},
        "return_logprob": True,
        "logprob_start_len": 0,
    }
    async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
        resp.raise_for_status()
        out = await resp.json()
    items = out.get("meta_info", {}).get("input_token_logprobs", [])
    result: list[float] = []
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) < 1:
            continue
        lp = item[0]
        result.append(0.0 if lp is None else float(lp))
    return result


async def run_logprobs(
    records: list[dict],
    tokenizer: Any,
    model_url: str,
    *,
    inject_gold: bool,
    inject_hint: bool,
    hint_max_steps: int,
    max_length: int,
    timeout: float,
    concurrency: int,
    progress: bool,
) -> list[dict]:
    """Compute base and hinted log-probs for every record using the same model."""
    sem = asyncio.Semaphore(max(1, concurrency))
    total = len(records)

    async with aiohttp.ClientSession() as session:

        async def process(idx: int, rec: dict) -> None:
            response_length = int(rec.get("response_length", 0))
            if response_length <= 0:
                rec["base_log_probs"] = []
                rec["hinted_log_probs"] = []
                return

            base_text   = build_base_full_text(rec)
            hinted_text = build_hinted_full_text(
                rec, tokenizer,
                inject_gold=inject_gold,
                inject_hint=inject_hint,
                hint_max_steps=hint_max_steps,
            )

            try:
                ids_base   = tokenizer(base_text,   add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
                ids_hinted = tokenizer(hinted_text, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
            except Exception as e:
                print(f"[{idx}] tokenize error: {e}", file=sys.stderr)
                rec["base_log_probs"] = []
                rec["hinted_log_probs"] = []
                return

            if len(ids_base) < response_length or len(ids_hinted) < response_length:
                rec["base_log_probs"] = []
                rec["hinted_log_probs"] = []
                if progress:
                    print(
                        f"[{idx+1}/{total}] skip: seq shorter than response_length={response_length} "
                        f"(base_len={len(ids_base)} hinted_len={len(ids_hinted)} max_length={max_length})",
                        file=sys.stderr,
                    )
                return

            async with sem:
                try:
                    base_lps, hinted_lps = await asyncio.gather(
                        _fetch_logprobs(session, model_url, ids_base,   timeout),
                        _fetch_logprobs(session, model_url, ids_hinted, timeout),
                    )
                except Exception as e:
                    print(f"[{idx}] sglang error: {e}", file=sys.stderr)
                    rec["base_log_probs"] = []
                    rec["hinted_log_probs"] = []
                    return

            base_lps = _align_logprobs_to_input_ids(base_lps, len(ids_base))
            hinted_lps = _align_logprobs_to_input_ids(hinted_lps, len(ids_hinted))

            if len(base_lps) < response_length or len(hinted_lps) < response_length:
                rec["base_log_probs"] = []
                rec["hinted_log_probs"] = []
                if progress:
                    print(f"[{idx+1}/{total}] skip: logprob seq too short", file=sys.stderr)
                return

            rec["base_log_probs"]   = base_lps[-response_length:]
            rec["hinted_log_probs"] = hinted_lps[-response_length:]

            # Store token strings for HTML rendering
            response_ids = ids_base[-response_length:]
            try:
                tok_strs = tokenizer.convert_ids_to_tokens(response_ids)
                rec["_response_tokens"] = [
                    tokenizer.convert_tokens_to_string([t]) if t else "?" for t in tok_strs
                ]
            except Exception:
                rec["_response_tokens"] = [f"<{i}>" for i in response_ids]

            if progress:
                print(f"[{idx+1}/{total}] done (response_length={response_length})", file=sys.stderr)

        await asyncio.gather(*[process(i, r) for i, r in enumerate(records)])

    return records


# ---------------------------------------------------------------------------
# Turn Preference Shift (TPS)
# ---------------------------------------------------------------------------

def extract_final_answer(response: str) -> str:
    """Extract final predicted answer text with a few robust fallbacks."""
    rec = {"response": response, "metadata": {}}
    return _extract_pred_answer_text(rec)


def identify_turn_prefixes(rendered_initial_prompt: str, response: str) -> list[str]:
    """Return [S_0, S_1, ..., S_n], where S_k is history after turn k."""
    rec = {"rendered_initial_prompt": rendered_initial_prompt, "response": response}
    return _build_turn_prefixes(rec)


async def _score_answer_given_prefix(
    session: aiohttp.ClientSession,
    url: str,
    prefix_ids: list[int],
    answer_ids: list[int],
    timeout: float,
) -> float | None:
    """Length-normalised log-prob: (1/|answer|) * Σ_t log q(answer_t | prefix, answer_{<t})."""
    if not answer_ids:
        return None
    full_ids = prefix_ids + answer_ids
    lps_raw = await _fetch_logprobs(session, url, full_ids, timeout)
    lps = _align_logprobs_to_input_ids(lps_raw, len(full_ids))

    if len(lps) >= len(full_ids):
        answer_lps = lps[len(prefix_ids): len(prefix_ids) + len(answer_ids)]
    else:
        # Tail-only fallback: as long as answer tail exists, still compute score.
        if len(lps) < len(answer_ids):
            return None
        answer_lps = lps[-len(answer_ids):]

    if len(answer_lps) != len(answer_ids):
        return None
    return float(np.mean(np.asarray(answer_lps, dtype=np.float64)))


async def run_tps(
    records: list[dict],
    tokenizer: Any,
    model_url: str,
    *,
    answer_wrap: bool,
    max_length: int,
    timeout: float,
    concurrency: int,
    progress: bool,
) -> list[dict]:
    """Compute Turn Preference Shift (TPS) scores for every record."""
    sem = asyncio.Semaphore(max(1, concurrency))
    total = len(records)

    async with aiohttp.ClientSession() as session:

        async def process(idx: int, rec: dict) -> None:
            rendered = rec.get("rendered_initial_prompt") or ""
            response = rec.get("response") or ""

            gold_text = _extract_gold_text(rec)
            pred_text = _extract_pred_answer_text(rec)
            gold_score_text = _wrap_answer_for_scoring(gold_text) if answer_wrap else str(gold_text or "").strip()
            pred_score_text = _wrap_answer_for_scoring(pred_text) if answer_wrap else str(pred_text or "").strip()

            rec["tps_gold_text"] = gold_text
            rec["tps_pred_text"] = pred_text
            rec["tps_answer_wrap_used"] = bool(answer_wrap)
            rec["tps_gold_score_text"] = gold_score_text
            rec["tps_pred_score_text"] = pred_score_text

            if not gold_score_text or not pred_score_text:
                rec["tps_gt_logprobs"] = []
                rec["tps_pred_logprobs"] = []
                rec["tps_gt_probs"] = []
                rec["tps_pred_probs"] = []
                rec["tps_margins"] = []
                rec["tps_scores"] = []
                if progress:
                    print(
                        f"[{idx+1}/{total}] skip: missing answer "
                        f"(gold={bool(gold_score_text)} pred={bool(pred_score_text)})",
                        file=sys.stderr,
                    )
                return

            prefixes = identify_turn_prefixes(rendered, response)
            turn_chunks = _split_turn_chunks(response)
            # Drop trailing answer-only chunk so TPS focuses on tool-calling turns.
            if (
                turn_chunks
                and len(prefixes) == len(turn_chunks) + 1
                and _TOOL_CALL_BODY_RE.search(turn_chunks[-1]) is None
            ):
                prefixes = prefixes[:-1]
            if len(prefixes) < 2:
                rec["tps_gt_logprobs"] = []
                rec["tps_pred_logprobs"] = []
                rec["tps_gt_probs"] = []
                rec["tps_pred_probs"] = []
                rec["tps_margins"] = []
                rec["tps_scores"] = []
                rec["tps_n_prefixes"] = len(prefixes)
                if progress:
                    print(f"[{idx+1}/{total}] skip: no tool turns for TPS", file=sys.stderr)
                return

            try:
                gold_ids = tokenizer(gold_score_text, add_special_tokens=False)["input_ids"]
                pred_ids = tokenizer(pred_score_text, add_special_tokens=False)["input_ids"]
            except Exception as e:
                print(f"[{idx}] tokenize error: {e}", file=sys.stderr)
                rec["tps_gt_logprobs"] = []
                rec["tps_pred_logprobs"] = []
                rec["tps_gt_probs"] = []
                rec["tps_pred_probs"] = []
                rec["tps_margins"] = []
                rec["tps_scores"] = []
                return

            if not gold_ids or not pred_ids:
                rec["tps_gt_logprobs"] = []
                rec["tps_pred_logprobs"] = []
                rec["tps_gt_probs"] = []
                rec["tps_pred_probs"] = []
                rec["tps_margins"] = []
                rec["tps_scores"] = []
                return

            max_answer_tokens = max(1, max_length - 1)
            if len(gold_ids) > max_answer_tokens:
                gold_ids = gold_ids[-max_answer_tokens:]
            if len(pred_ids) > max_answer_tokens:
                pred_ids = pred_ids[-max_answer_tokens:]

            answer_reserve = max(len(gold_ids), len(pred_ids)) + 16
            prefix_max = max(1, max_length - answer_reserve)

            async def score_prefix(prefix_text: str) -> tuple[float | None, float | None, float | None]:
                try:
                    prefix_for_scoring = _strip_generated_answer_from_prefix(prefix_text, rendered)
                    prefix_ids = tokenizer(prefix_for_scoring, add_special_tokens=False)["input_ids"]
                    prefix_ids = _tail_truncate_token_ids(prefix_ids, prefix_max)
                    async with sem:
                        g_score, p_score = await asyncio.gather(
                            _score_answer_given_prefix(session, model_url, prefix_ids, gold_ids, timeout),
                            _score_answer_given_prefix(session, model_url, prefix_ids, pred_ids, timeout),
                        )
                    if g_score is None or p_score is None:
                        return None, None, None
                    return float(g_score), float(p_score), float(g_score - p_score)
                except Exception as e:
                    print(f"[{idx}] prefix scoring error: {e}", file=sys.stderr)
                    return None, None, None

            raw_scores = await asyncio.gather(*[score_prefix(p) for p in prefixes])
            gt_logps: list[float | None] = [x[0] for x in raw_scores]
            pred_logps: list[float | None] = [x[1] for x in raw_scores]
            margins: list[float | None] = [x[2] for x in raw_scores]

            # TPS: Δ_k = M_k − M_{k−1}  for k = 1 … n
            tps_scores: list[float | None] = [
                (margins[k] - margins[k - 1])  # type: ignore[operator]
                if (margins[k] is not None and margins[k - 1] is not None)
                else None
                for k in range(1, len(margins))
            ]
            gt_probs: list[float | None] = [
                (float(math.exp(x)) if x is not None and math.isfinite(x) and x > -745 else (0.0 if x is not None else None))
                for x in gt_logps
            ]
            pred_probs: list[float | None] = [
                (float(math.exp(x)) if x is not None and math.isfinite(x) and x > -745 else (0.0 if x is not None else None))
                for x in pred_logps
            ]

            rec["tps_gt_logprobs"] = gt_logps
            rec["tps_pred_logprobs"] = pred_logps
            rec["tps_gt_probs"] = gt_probs
            rec["tps_pred_probs"] = pred_probs
            rec["tps_margins"] = margins
            rec["tps_scores"] = tps_scores
            rec["tps_n_prefixes"] = len(prefixes)

            if progress:
                n_valid = sum(1 for s in tps_scores if s is not None)
                msg = (
                    f"[{idx+1}/{total}] done: {len(prefixes)} prefixes, "
                    f"{n_valid}/{len(tps_scores)} valid TPS scores"
                )
                if n_valid == 0:
                    msg += (
                        f" (gold_tok={len(gold_ids)} pred_tok={len(pred_ids)} "
                        f"resp_chars={len(response)})"
                    )
                print(msg, file=sys.stderr)

        await asyncio.gather(*[process(i, r) for i, r in enumerate(records)])

    return records


def print_tps_summary(records: list[dict]) -> None:
    all_tps = [s for r in records for s in (r.get("tps_scores") or []) if s is not None]
    if not all_tps:
        print("No valid TPS scores.", file=sys.stderr)
        return
    arr = np.array(all_tps)
    all_rkl = [x for r in records for x in (r.get("tool_call_turn_reverse_kl") or []) if x is not None]
    print("=== Turn Preference Shift (TPS) summary ===")
    print(f"Samples with ≥1 TPS score: {sum(1 for r in records if any(s is not None for s in (r.get('tps_scores') or [])))}/{len(records)}")
    print(f"Total TPS values:          {len(arr)}")
    print(f"TPS mean ± std:            {arr.mean():.5f} ± {arr.std():.5f}")
    print(f"TPS min / max:             {arr.min():.5f} / {arr.max():.5f}")
    print(f"% turns with positive TPS: {(arr > 0).mean()*100:.1f}%")
    if all_rkl:
        r = np.array(all_rkl, dtype=np.float64)
        print(f"Tool-call avg RKL mean±std:{r.mean():.5f} ± {r.std():.5f}")


# ---------------------------------------------------------------------------
# TPS HTML report
# ---------------------------------------------------------------------------

def _tps_color(score: float) -> str:
    """Green for positive TPS, red for negative."""
    if score >= 0:
        return "#4caf50"
    return "#e53935"


def _fmt_prob(p: float | None) -> str:
    if p is None or not math.isfinite(p):
        return "N/A"
    if p <= 0:
        return "0"
    if p < 1e-4:
        return f"{p:.3e}"
    return f"{p:.6f}"


def _render_tps_sample_html(idx: int, rec: dict, vmax: float) -> str:
    tps_scores: list[float | None] = rec.get("tps_scores") or []
    margins: list[float | None] = rec.get("tps_margins") or []
    gt_probs: list[float | None] = rec.get("tps_gt_probs") or []
    pred_probs: list[float | None] = rec.get("tps_pred_probs") or []
    turn_tool_rkl: list[float | None] = rec.get("tool_call_turn_reverse_kl") or []
    turn_tool_rkl_counts: list[int] = rec.get("tool_call_turn_token_counts") or []
    gold_text = rec.get("tps_gold_text", "")
    pred_text = rec.get("tps_pred_text", "")

    prompt = rec.get("prompt") or rec.get("original_prompt") or ""
    question = ""
    if isinstance(prompt, list):
        for m in reversed(prompt):
            if isinstance(m, dict) and m.get("role") == "user":
                question = str(m.get("content", ""))[:300]
                break
    elif isinstance(prompt, str):
        question = prompt[:300]

    status = rec.get("status", "")
    has_answer = (rec.get("metadata") or {}).get("has_answer", "?")

    valid_tps = [s for s in tps_scores if s is not None]
    avg_tps = float(np.mean(valid_tps)) if valid_tps else None
    valid_rkl = [x for x in turn_tool_rkl if x is not None]
    avg_rkl = float(np.mean(valid_rkl)) if valid_rkl else None
    m0 = margins[0] if margins else None
    mn = margins[-1] if len(margins) > 1 else None

    if tps_scores:
        avg_str = f"{avg_tps:+.4f}" if avg_tps is not None else "N/A"
        avg_rkl_str = f"{avg_rkl:+.4f}" if avg_rkl is not None else "N/A"
        m0_str = f"{m0:.4f}" if m0 is not None else "N/A"
        mn_str = f"{mn:.4f}" if mn is not None else "N/A"
        badge_cls = "pos" if (avg_tps or 0) > 0 else "neg"
        header = f"""<div class="sample-header">
      <span class="sample-id">Sample #{idx}</span>
      <span class="badge {badge_cls}">avg TPS={avg_str}</span>
      <span class="badge {'neg' if (avg_rkl or 0) > 0 else 'pos'}">avg tool-RKL={avg_rkl_str}</span>
      <span class="badge neu">turns={len(tps_scores)}</span>
      <span class="badge {'pos' if (m0 or 0) > 0 else 'neg'}">M₀={m0_str}</span>
      <span class="badge {'pos' if (mn or 0) > 0 else 'neg'}">Mₙ={mn_str}</span>
      <span class="badge neu">has_answer={has_answer} status={html.escape(str(status))}</span>
    </div>"""
    else:
        header = f"""<div class="sample-header">
      <span class="sample-id">Sample #{idx}</span>
      <span class="badge neg">no TPS scores</span>
      <span class="badge neu">has_answer={has_answer} status={html.escape(str(status))}</span>
    </div>"""

    if question:
        header += f'\n    <div class="question"><b>Q:</b> {html.escape(question)}</div>'
    if gold_text:
        header += f'\n    <div class="question"><b>Gold:</b> {html.escape(gold_text[:300])}</div>'
    if pred_text:
        match_cls = "pos" if pred_text.strip() == gold_text.strip() else "neg"
        header += f'\n    <div class="question {match_cls}"><b>Pred:</b> {html.escape(pred_text[:300])}</div>'

    # Bar chart
    bar_rows = ""
    for k, score in enumerate(tps_scores):
        turn_label = f"T{k+1}"
        if score is None:
            bar_rows += f'<div class="tps-bar-row" title="Turn {k+1}: N/A"><span class="tps-lbl">{turn_label}</span><span class="tps-val">N/A</span></div>\n'
        else:
            pct = min(abs(score) / vmax, 1.0) * 50  # max 50% of container width
            color = _tps_color(score)
            direction = "right" if score >= 0 else "left"
            bar_rows += (
                f'<div class="tps-bar-row {direction}" title="Turn {k+1}: Δ={score:+.5f}">'
                f'<span class="tps-lbl">{turn_label}</span>'
                f'<span class="tps-bar-fill" style="width:{pct:.2f}%;background:{color}"></span>'
                f'<span class="tps-val">{score:+.4f}</span>'
                f'</div>\n'
            )
    bars_html = f'<div class="tps-bars">{bar_rows}</div>' if bar_rows else ""

    # Margin table
    margin_html = ""
    if margins:
        rows_html = ""
        for k, m in enumerate(margins):
            g_prob = gt_probs[k] if k < len(gt_probs) else None
            p_prob = pred_probs[k] if k < len(pred_probs) else None
            g_prob_str = _fmt_prob(g_prob)
            p_prob_str = _fmt_prob(p_prob)
            if g_prob is None or p_prob is None:
                prob_cls = "neu"
            elif g_prob > p_prob:
                prob_cls = "pos"
            elif g_prob < p_prob:
                prob_cls = "neg"
            else:
                prob_cls = "neu"
            m_str = f"{m:.5f}" if m is not None else "N/A"
            m_cls = "pos" if (m or 0) > 0 else "neg"
            if k == 0:
                d_str, d_cls = "—", "neu"
            else:
                d = tps_scores[k - 1] if k - 1 < len(tps_scores) else None
                d_str = f"{d:+.5f}" if d is not None else "N/A"
                d_cls = "pos" if (d or 0) > 0 else "neg"
            if k == 0:
                rkl = None
                rkl_n = 0
            else:
                rkl = turn_tool_rkl[k - 1] if (k - 1) < len(turn_tool_rkl) else None
                rkl_n = int(turn_tool_rkl_counts[k - 1]) if (k - 1) < len(turn_tool_rkl_counts) else 0
            rkl_str = f"{rkl:+.5f}" if rkl is not None else "N/A"
            if rkl_n > 0 and rkl is not None:
                rkl_str += f" (n={rkl_n})"
            rkl_cls = "neg" if (rkl or 0) > 0 else "pos"
            rows_html += (
                f'<tr><td>S<sub>{k}</sub></td>'
                f'<td class="{prob_cls}">{g_prob_str}</td>'
                f'<td class="{prob_cls}">{p_prob_str}</td>'
                f'<td class="{rkl_cls}">{rkl_str}</td>'
                f'<td class="{m_cls}">{m_str}</td>'
                f'<td class="{d_cls}">{d_str}</td></tr>\n'
            )
        margin_html = (
            '<table class="margin-table">'
            '<tr><th>Prefix</th><th>P(gt|S<sub>k</sub>)</th><th>P(pred|S<sub>k</sub>)</th>'
            '<th>Tool-call Avg RKL<sub>k</sub> (base-hinted)</th><th>Margin M<sub>k</sub></th><th>TPS Δ<sub>k</sub></th></tr>'
            + rows_html + "</table>"
        )

    return f'<div class="sample">{header}{bars_html}{margin_html}</div>'


def write_tps_html_report(
    records: list[dict],
    out_path: Path,
    *,
    title: str = "Turn Preference Shift (TPS) Report",
    vmax: float | None = None,
) -> None:
    all_tps = [s for r in records for s in (r.get("tps_scores") or []) if s is not None]
    if vmax is None:
        arr = np.abs(np.array(all_tps)) if all_tps else np.array([1.0])
        vmax = float(np.percentile(arr, 95)) if len(arr) > 0 else 1.0
        vmax = max(vmax, 0.01)

    global_stats = ""
    if all_tps:
        arr = np.array(all_tps)
        n_samples = sum(1 for r in records if any(s is not None for s in (r.get("tps_scores") or [])))
        all_tool_rkl = [x for r in records for x in (r.get("tool_call_turn_reverse_kl") or []) if x is not None]
        tool_rkl_row = ""
        if all_tool_rkl:
            r = np.array(all_tool_rkl, dtype=np.float64)
            tool_rkl_row = (
                f"<tr><th>Tool-call Avg RKL mean ± std</th><td>{r.mean():.5f} ± {r.std():.5f}</td></tr>"
            )
        global_stats = f"""
        <table class="stats-table">
          <tr><th>Samples with TPS</th><td>{n_samples} / {len(records)}</td></tr>
          <tr><th>Total TPS values</th><td>{len(arr)}</td></tr>
          <tr><th>TPS mean ± std</th><td>{arr.mean():.5f} ± {arr.std():.5f}</td></tr>
          <tr><th>TPS min / max</th><td>{arr.min():.5f} / {arr.max():.5f}</td></tr>
          <tr><th>% turns with positive TPS</th><td>{(arr > 0).mean()*100:.1f}%</td></tr>
          {tool_rkl_row}
          <tr><th>Color scale ±vmax</th><td>±{vmax:.4f}</td></tr>
        </table>
        <div class="legend">
          <span style="color:#4caf50">&#9646;</span> Positive TPS: turn shifts toward ground truth &nbsp;&nbsp;
          <span style="color:#e53935">&#9646;</span> Negative TPS: turn shifts toward model's own prediction
          <br>
          <span>Probabilities are geometric mean token probabilities: P = exp(length-normalized log-prob).</span>
          <br>
          <span>Tool-call Avg RKL<sub>k</sub> is token-average (log p_base - log p_hinted) on tokens inside each turn's &lt;tool_call&gt;...&lt;/tool_call&gt; body.</span>
          <br>
          <span>TPS scoring text uses strict answer wrapping by default: &lt;answer&gt;...&lt;/answer&gt;.</span>
        </div>
        """

    samples_html = "\n".join(
        _render_tps_sample_html(i, r, vmax) for i, r in enumerate(records)
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: monospace; font-size: 13px; margin: 20px; background: #f9f9f9; }}
  h1 {{ font-size: 16px; margin-bottom: 6px; }}
  .stats-table {{ border-collapse: collapse; margin-bottom: 10px; }}
  .stats-table th, .stats-table td {{ border: 1px solid #ccc; padding: 3px 10px; text-align: left; }}
  .stats-table th {{ background: #eee; }}
  .legend {{ margin: 8px 0 16px 0; font-size: 12px; }}
  .sample {{ border: 1px solid #ddd; border-radius: 4px; margin: 10px 0;
             padding: 8px 12px; background: #fff; }}
  .sample-header {{ margin-bottom: 4px; }}
  .sample-id {{ font-weight: bold; margin-right: 8px; }}
  .badge {{ display: inline-block; padding: 1px 6px; border-radius: 3px;
            font-size: 11px; margin-right: 4px; }}
  .badge.pos {{ background: #c8f7c5; }}
  .badge.neg {{ background: #f7c5c5; }}
  .badge.neu {{ background: #e8e8e8; }}
  .question {{ color: #555; margin: 3px 0; font-size: 12px; }}
  .question.pos {{ color: #2e7d32; }}
  .question.neg {{ color: #c62828; }}
  /* TPS bar chart */
  .tps-bars {{ margin: 10px 0 6px 0; }}
  .tps-bar-row {{ display: flex; align-items: center; margin: 2px 0; font-size: 11px; height: 18px; }}
  .tps-lbl {{ width: 28px; text-align: right; margin-right: 8px; color: #444; flex-shrink: 0; }}
  .tps-bar-fill {{ display: inline-block; height: 14px; border-radius: 2px; min-width: 2px; }}
  .tps-val {{ margin-left: 8px; font-family: monospace; white-space: nowrap; }}
  /* Margin table */
  .margin-table {{ border-collapse: collapse; font-size: 11px; margin: 8px 0; }}
  .margin-table th, .margin-table td {{ border: 1px solid #ddd; padding: 2px 10px; }}
  .margin-table th {{ background: #f5f5f5; }}
  .pos {{ color: #2e7d32; }}
  .neg {{ color: #c62828; }}
  .neu {{ color: #555; }}
  #search {{ margin: 10px 0; padding: 4px 8px; width: 300px; font-size: 13px; }}
  .hidden {{ display: none; }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
{global_stats}
<input id="search" type="text" placeholder="Filter samples by keyword…" oninput="filterSamples(this.value)">
<div id="samples-container">
{samples_html}
</div>
<script>
function filterSamples(q) {{
  q = q.toLowerCase();
  document.querySelectorAll('#samples-container .sample').forEach(el => {{
    el.classList.toggle('hidden', q !== '' && !el.textContent.toLowerCase().includes(q));
  }});
}}
</script>
</body>
</html>"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"TPS HTML report saved to {out_path}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def compute_stats(records: list[dict], loss_mask_only: bool) -> list[dict]:
    for rec in records:
        base_lp   = np.asarray(rec.get("base_log_probs")   or [], dtype=np.float64)
        hinted_lp = np.asarray(rec.get("hinted_log_probs") or [], dtype=np.float64)
        n = min(len(base_lp), len(hinted_lp))
        if n == 0:
            rec["delta_mean"] = None
            rec["delta_sum"]  = None
            rec["n_tokens"]   = 0
            continue

        base_lp   = base_lp[:n]
        hinted_lp = hinted_lp[:n]

        if loss_mask_only:
            lm = rec.get("loss_mask")
            if lm is not None:
                mask = np.asarray(lm[:n], dtype=bool)
                if mask.sum() > 0:
                    base_lp   = base_lp[mask]
                    hinted_lp = hinted_lp[mask]
                    n = int(mask.sum())
                else:
                    n = 0

        if n == 0:
            rec["delta_mean"] = None
            rec["delta_sum"]  = None
            rec["n_tokens"]   = 0
            continue

        delta = hinted_lp - base_lp   # positive → hint helps
        rec["delta_mean"]         = float(np.mean(delta))
        rec["delta_sum"]          = float(np.sum(delta))
        rec["n_tokens"]           = n
        rec["base_logp_mean"]     = float(np.mean(base_lp))
        rec["hinted_logp_mean"]   = float(np.mean(hinted_lp))
        rec["pct_hint_helps"]     = float((delta > 0).mean()) * 100
        rec["_delta_per_token"]   = delta.tolist()

    return records


def print_summary(records: list[dict]) -> None:
    deltas = [r["delta_mean"] for r in records if r.get("delta_mean") is not None]
    if not deltas:
        print("No valid samples.", file=sys.stderr)
        return
    d = np.array(deltas)
    print("=== Policy Distribution: hinted prompt vs base prompt (same model) ===")
    print(f"Samples analysed:          {len(deltas)} / {len(records)}")
    print(f"Δ log-prob mean per token: mean={d.mean():.5f}  std={d.std():.5f}  "
          f"min={d.min():.5f}  max={d.max():.5f}")
    pcts = [r["pct_hint_helps"] for r in records if r.get("pct_hint_helps") is not None]
    if pcts:
        print(f"% tokens where hint helps: {np.mean(pcts):.1f}%  (per-sample avg)")
    base_m   = [r["base_logp_mean"]   for r in records if r.get("base_logp_mean")   is not None]
    hinted_m = [r["hinted_logp_mean"] for r in records if r.get("hinted_logp_mean") is not None]
    if base_m:
        print(f"Base   mean log-prob/tok:  {np.mean(base_m):.5f}")
        print(f"Hinted mean log-prob/tok:  {np.mean(hinted_m):.5f}")


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------

def _delta_to_color(delta: float, vmax: float) -> str:
    """Map Δ ∈ [-vmax, +vmax] to a CSS rgba color.
    Positive (hint helps) → green; negative → red; near zero → white.
    """
    if not math.isfinite(delta):
        return "rgba(200,200,200,0.4)"
    clamped = max(-vmax, min(vmax, delta))
    t = clamped / vmax  # [-1, 1]
    if t >= 0:
        # white → green
        r = int(255 * (1 - t))
        g = 255
        b = int(255 * (1 - t))
    else:
        # white → red
        r = 255
        g = int(255 * (1 + t))
        b = int(255 * (1 + t))
    return f"rgb({r},{g},{b})"


def _render_sample_html(
    idx: int,
    rec: dict,
    max_tokens: int,
    vmax: float,
) -> str:
    delta_mean = rec.get("delta_mean")
    n_tokens   = rec.get("n_tokens", 0)
    pct_helps  = rec.get("pct_hint_helps")
    base_lp    = rec.get("base_logp_mean")
    hint_lp    = rec.get("hinted_logp_mean")

    # Sample header
    rm  = rec.get("reward_model") or {}
    gt  = rm.get("ground_truth", {}) if isinstance(rm, dict) else {}
    ans = gt.get("target", "") if isinstance(gt, dict) else ""
    if isinstance(ans, list): ans = ", ".join(str(x) for x in ans)
    question = ""
    prompt = rec.get("prompt") or rec.get("original_prompt") or ""
    if isinstance(prompt, list):
        for m in reversed(prompt):
            if isinstance(m, dict) and m.get("role") == "user":
                question = str(m.get("content", ""))[:300]
                break
    elif isinstance(prompt, str):
        question = prompt[:300]

    status = rec.get("status", "")
    has_answer = (rec.get("metadata") or {}).get("has_answer", "?")

    header = f"""
    <div class="sample-header">
      <span class="sample-id">Sample #{idx}</span>
      <span class="badge {'pos' if (delta_mean or 0) > 0 else 'neg'}">
        Δ={delta_mean:.4f}</span>
      <span class="badge neu">n={n_tokens}</span>
      <span class="badge neu">hint_helps={pct_helps:.1f}%</span>
      <span class="badge neu">base={base_lp:.4f} hinted={hint_lp:.4f}</span>
      <span class="badge neu">has_answer={has_answer} status={html.escape(str(status))}</span>
    </div>
    """ if delta_mean is not None else f"""
    <div class="sample-header">
      <span class="sample-id">Sample #{idx}</span>
      <span class="badge neg">no logprobs</span>
    </div>
    """

    if question:
        header += f'<div class="question"><b>Q:</b> {html.escape(question)}</div>'
    if ans:
        header += f'<div class="question"><b>Gold:</b> {html.escape(str(ans))}</div>'

    tokens     = rec.get("_response_tokens") or []
    deltas_tok = rec.get("_delta_per_token") or []
    base_lps   = rec.get("base_log_probs")   or []
    hint_lps   = rec.get("hinted_log_probs") or []

    token_html = ""
    if tokens and deltas_tok:
        n = min(len(tokens), len(deltas_tok), len(base_lps), len(hint_lps), max_tokens)
        spans = []
        for i in range(n):
            tok  = tokens[i]
            d    = deltas_tok[i]
            blp  = base_lps[i]
            hlp  = hint_lps[i]
            color = _delta_to_color(d, vmax)
            tok_display = html.escape(tok.replace("\n", "↵").replace("\r", ""))
            tooltip = f"Δ={d:+.4f} base={blp:.4f} hinted={hlp:.4f}"
            spans.append(
                f'<span class="tok" style="background:{color}" title="{tooltip}">'
                f'{tok_display}</span>'
            )
        token_html = '<div class="tokens">' + "".join(spans) + "</div>"
        if len(tokens) > max_tokens:
            token_html += f'<div class="truncnote">… (showing first {max_tokens} of {len(tokens)} tokens)</div>'
    elif delta_mean is None:
        token_html = '<div class="tokens empty">— no logprobs —</div>'
    else:
        token_html = '<div class="tokens empty">— token strings not available —</div>'

    return f'<div class="sample">{header}{token_html}</div>'


def write_html_report(
    records: list[dict],
    out_path: Path,
    *,
    title: str = "Policy Distribution: hinted vs base prompt",
    max_tokens_per_sample: int = 300,
    vmax: float | None = None,
) -> None:
    """Write full HTML report."""
    # Determine color scale
    all_deltas = []
    for r in records:
        all_deltas.extend(r.get("_delta_per_token") or [])
    all_deltas_arr = np.array([x for x in all_deltas if math.isfinite(x)])
    if vmax is None:
        vmax = float(np.percentile(np.abs(all_deltas_arr), 95)) if len(all_deltas_arr) > 0 else 2.0
        vmax = max(vmax, 0.1)

    # Global stats
    deltas = [r["delta_mean"] for r in records if r.get("delta_mean") is not None]
    global_stats = ""
    if deltas:
        d = np.array(deltas)
        pcts = np.array([r["pct_hint_helps"] for r in records if r.get("pct_hint_helps") is not None])
        global_stats = f"""
        <table class="stats-table">
          <tr><th>Samples analysed</th><td>{len(deltas)} / {len(records)}</td></tr>
          <tr><th>Δ log-prob/token (mean ± std)</th><td>{d.mean():.5f} ± {d.std():.5f}</td></tr>
          <tr><th>Δ log-prob/token (min / max)</th><td>{d.min():.5f} / {d.max():.5f}</td></tr>
          <tr><th>% tokens where hint helps (avg)</th><td>{pcts.mean():.1f}%</td></tr>
          <tr><th>Color scale ±vmax</th><td>±{vmax:.4f} nats</td></tr>
        </table>
        <div class="legend">
          <span class="tok" style="background:rgb(255,255,255)">near 0</span>
          <span class="tok" style="background:rgb(255,128,128)">hint hurts</span>
          <span class="tok" style="background:rgb(255,0,0)">hint hurts (max)</span>
          &nbsp;&nbsp;
          <span class="tok" style="background:rgb(128,255,128)">hint helps</span>
          <span class="tok" style="background:rgb(0,255,0)">hint helps (max)</span>
          &nbsp; Δ = log p_hinted − log p_base &nbsp;(hover tokens for details)
        </div>
        """

    samples_html = "\n".join(
        _render_sample_html(i, r, max_tokens_per_sample, vmax)
        for i, r in enumerate(records)
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: monospace; font-size: 13px; margin: 20px; background: #f9f9f9; }}
  h1 {{ font-size: 16px; margin-bottom: 6px; }}
  .stats-table {{ border-collapse: collapse; margin-bottom: 10px; }}
  .stats-table th, .stats-table td {{ border: 1px solid #ccc; padding: 3px 10px; text-align: left; }}
  .stats-table th {{ background: #eee; }}
  .legend {{ margin: 8px 0 16px 0; }}
  .sample {{ border: 1px solid #ddd; border-radius: 4px; margin: 10px 0;
             padding: 8px 12px; background: #fff; }}
  .sample-header {{ margin-bottom: 4px; }}
  .sample-id {{ font-weight: bold; margin-right: 8px; }}
  .badge {{ display: inline-block; padding: 1px 6px; border-radius: 3px;
            font-size: 11px; margin-right: 4px; }}
  .badge.pos {{ background: #c8f7c5; }}
  .badge.neg {{ background: #f7c5c5; }}
  .badge.neu {{ background: #e8e8e8; }}
  .question {{ color: #555; margin: 3px 0; font-size: 12px; }}
  .tokens {{ line-height: 1.9; word-break: break-all; margin-top: 6px; }}
  .tok {{ display: inline-block; padding: 1px 3px; margin: 1px;
          border-radius: 2px; white-space: pre; cursor: default;
          border: 1px solid rgba(0,0,0,0.08); font-size: 12px; }}
  .tokens.empty {{ color: #aaa; font-style: italic; }}
  .truncnote {{ color: #999; font-size: 11px; margin-top: 4px; }}
  #search {{ margin: 10px 0; padding: 4px 8px; width: 300px; font-size: 13px; }}
  .hidden {{ display: none; }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
{global_stats}
<input id="search" type="text" placeholder="Filter samples by keyword…" oninput="filterSamples(this.value)">
<div id="samples-container">
{samples_html}
</div>
<script>
function filterSamples(q) {{
  q = q.toLowerCase();
  document.querySelectorAll('#samples-container .sample').forEach(el => {{
    el.classList.toggle('hidden', q !== '' && !el.textContent.toLowerCase().includes(q));
  }});
}}
</script>
</body>
</html>"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"HTML report saved to {out_path}", file=sys.stderr)


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_records(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def save_records(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Saved enriched records to {path}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare policy distributions under base vs hinted prompt using a single sglang model."
    )
    parser.add_argument("jsonl", type=Path,
                        help="Rollout JSONL (fields: rendered_initial_prompt, response, response_length)")
    parser.add_argument("--model-url", required=True,
                        help="sglang /generate URL (single model, e.g. http://127.0.0.1:13149/generate)")
    parser.add_argument("--tokenizer", required=True,
                        help="HuggingFace tokenizer path")
    parser.add_argument("-o", "--out", type=Path, default=Path("policy_dist.html"),
                        help="Output HTML report path (default: policy_dist.html)")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--max-tokens-per-sample", type=int, default=400,
                        help="Max tokens to display per sample in HTML (default: 400)")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180.0)

    g = parser.add_argument_group("Hinted prompt options (at least one required for meaningful comparison)")
    g.add_argument("--teacher-with-gold", action="store_true",
                   help="Inject gold answer from reward_model.ground_truth.target into hinted prompt")
    g.add_argument("--teacher-with-hint", action="store_true",
                   help="Inject hop-chain from 'hint' field into hinted prompt")
    g.add_argument("--hint-max-steps", type=int, default=2)

    parser.add_argument("--loss-mask-only", action="store_true",
                        help="Compute stats only on model-generated tokens (requires 'loss_mask' in JSONL)")
    parser.add_argument("--vmax", type=float, default=None,
                        help="Color scale ±vmax nats (default: 95th percentile of |Δ|)")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument(
        "--save-jsonl",
        type=Path,
        default=None,
        help="Optional path to save enriched records JSONL (stats, and TPS fields in TPS mode).",
    )

    parser.add_argument(
        "--tps",
        "--evaluate-turns-score",
        dest="tps",
        action="store_true",
        help=(
            "Compute Turn Preference Shift (TPS) scores instead of base-vs-hinted comparison. "
            "For each turn prefix S_k, scores the ground-truth answer and the model's final "
            "predicted answer, then computes Δ_k = M_k − M_{k-1} where "
            "M_k = (1/|y*|)·log q(y*|S_k) − (1/|ŷ|)·log q(ŷ|S_k). "
            "Positive Δ_k means the turn improved the model's preference toward the ground truth."
        ),
    )
    parser.add_argument(
        "--no-tps-answer-wrap",
        action="store_true",
        help=(
            "Disable strict <answer>...</answer> wrapping for TPS scoring text. "
            "Default is strict wrapping enabled."
        ),
    )
    args = parser.parse_args()

    if not args.jsonl.exists():
        print(f"File not found: {args.jsonl}", file=sys.stderr)
        return 1

    if not args.teacher_with_gold and not args.teacher_with_hint:
        print(
            "Warning: neither --teacher-with-gold nor --teacher-with-hint specified. "
            "Base and hinted prompts will be identical.",
            file=sys.stderr,
        )

    records = load_records(args.jsonl)
    if not records:
        print("No records found.", file=sys.stderr)
        return 1
    if args.max_samples:
        records = records[: args.max_samples]
    print(f"Loaded {len(records)} samples.", file=sys.stderr)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    if args.tps:
        # ── TPS mode ─────────────────────────────────────────────────────────
        # Also compute per-turn tool-call reverse-kl on <tool_call> body tokens:
        # mean(log p_base - log p_hinted) over tokens in each tool-calling turn.
        records = asyncio.run(run_logprobs(
            records, tokenizer, args.model_url,
            inject_gold=args.teacher_with_gold,
            inject_hint=args.teacher_with_hint,
            hint_max_steps=args.hint_max_steps,
            max_length=args.max_length,
            timeout=args.timeout,
            concurrency=args.concurrency,
            progress=not args.no_progress,
        ))
        records = compute_tool_call_turn_reverse_kl(records, tokenizer)

        records = asyncio.run(run_tps(
            records, tokenizer, args.model_url,
            answer_wrap=not args.no_tps_answer_wrap,
            max_length=args.max_length,
            timeout=args.timeout,
            concurrency=args.concurrency,
            progress=not args.no_progress,
        ))
        print_tps_summary(records)
        if args.save_jsonl is not None:
            save_records(args.save_jsonl, records)
        title = f"TPS — {args.jsonl.name}"
        write_tps_html_report(records, args.out, title=title, vmax=args.vmax)
    else:
        # ── Base-vs-hinted mode (original behaviour) ──────────────────────────
        records = asyncio.run(run_logprobs(
            records, tokenizer, args.model_url,
            inject_gold=args.teacher_with_gold,
            inject_hint=args.teacher_with_hint,
            hint_max_steps=args.hint_max_steps,
            max_length=args.max_length,
            timeout=args.timeout,
            concurrency=args.concurrency,
            progress=not args.no_progress,
        ))
        records = compute_stats(records, loss_mask_only=args.loss_mask_only)
        print_summary(records)
        if args.save_jsonl is not None:
            save_records(args.save_jsonl, records)
        mode = ("gold" if args.teacher_with_gold else "") + ("hint" if args.teacher_with_hint else "") or "none"
        title = f"Policy dist: hinted({mode}) vs base — {args.jsonl.name}"
        write_html_report(
            records, args.out,
            title=title,
            max_tokens_per_sample=args.max_tokens_per_sample,
            vmax=args.vmax,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
