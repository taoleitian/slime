"""Search-R1 + On-Policy Distillation (OPD) reward module.

Combines:
  - OPD: teacher log-probability KL penalty via a sglang server (--rm-url)
  - Search-R1: task reward via Exact Match (EM) scoring

The reward_func calls the teacher server to obtain token-level log-probs,
and post_process_rewards both stores them in sample.teacher_log_probs
(consumed by the OPD KL loss) and returns the EM score as the scalar task reward.

Prompt-level switches (same argument group as --opd-teacher-use-reference-ground-truth):
  - --opd-teacher-use-reference-ground-truth: inject reference GT into teacher logprob input (this module).
  - --search-r1-use-hint: when set, generate_with_search_qwen3 appends sample.metadata["hint"] to the rollout/teacher prompt.
"""

import asyncio
import math
import os
import random
import re
from typing import Any

import aiohttp
import numpy as np
import torch
from functools import lru_cache
from transformers import AutoTokenizer
from urllib.parse import urlparse, urlunparse

from qa_em_format import em_check

from slime.utils.types import Sample

from search_agent.parsing import extract_exact_answer, has_valid_format


def _serialize_prompt(prompt: str | list[dict[str, Any]]) -> str:
    """Serialize prompt to text for reward scoring."""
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


def _is_zero_advantage_sample(sample: Sample) -> bool:
    if hasattr(sample, "metadata") and isinstance(sample.metadata, dict):
        if "zero_advantage" in sample.metadata:
            return bool(sample.metadata["zero_advantage"])
        finish_reason = sample.metadata.get("finish_reason")
        exceeded_limit = sample.metadata.get("exceeded_search_step_limit", False)
        return finish_reason == "turns" or exceeded_limit
    return False


def _compute_search_agent_style_reward_components(args, sample: Sample) -> dict[str, Any]:
    """Compute reward components using the same logic as search_agent.reward_func."""
    n_tool_turns = int(sample.metadata.get("num_tool_turns", 0)) if isinstance(sample.metadata, dict) else 0
    zero_adv = _is_zero_advantage_sample(sample)
    if zero_adv and getattr(args, "search_r1_zero_advantage_return_zero", True):
        return {
            "outcome_reward": 0.0,
            "format_reward": 0.0,
            "success_tool_bonus": 0.0,
            "total_reward": 0.0,
            "n_tool_turns": n_tool_turns,
            "success_mask": False,
            "success_tool_turns_counted": 0,
        }

    ground_truth = sample.label["ground_truth"]
    response = sample.response if isinstance(sample.response, str) else str(sample.response)
    fmt_valid = has_valid_format(response)
    extracted = extract_exact_answer(response)
    used_tool_call = n_tool_turns >= 1

    tool_calls_all_correct = True
    if hasattr(sample, "metadata") and isinstance(sample.metadata, dict):
        tool_calls_all_correct = (
            int(sample.metadata.get("abnormal_parallel_tool_call_steps", 0)) == 0
            and int(sample.metadata.get("repeated_query_count", 0)) == 0
            and int(sample.metadata.get("tool_call_count_other", 0)) == 0
            and not bool(sample.metadata.get("had_search_404_error", False))
        )

    if not used_tool_call:
        outcome_reward = 0.0
        format_reward_unweighted = 0.0
    elif not fmt_valid or not extracted:
        outcome_reward = 0.0
        format_reward_unweighted = 0.0
    else:
        format_reward_unweighted = 1.0 if (tool_calls_all_correct and used_tool_call) else 0.0
        outcome_reward = 1.0 if em_check(extracted, ground_truth["target"]) else 0.0

    format_score = float(getattr(args, "search_r1_format_score", 0.2))
    bonus_per_turn = float(getattr(args, "search_r1_success_tool_bonus_per_turn", 0.0))
    bonus_cap = int(getattr(args, "search_r1_success_tool_bonus_cap", 3) or 0)
    effective_tool_turns = max(0, n_tool_turns)
    if bonus_cap > 0:
        effective_tool_turns = min(effective_tool_turns, bonus_cap)
    success_tool_bonus = bonus_per_turn * float(effective_tool_turns) if outcome_reward == 1.0 else 0.0
    weighted_format_reward = float(format_reward_unweighted) * format_score
    total_reward = float(outcome_reward) + weighted_format_reward + float(success_tool_bonus)

    return {
        "outcome_reward": float(outcome_reward),
        "format_reward": float(weighted_format_reward),
        "success_tool_bonus": float(success_tool_bonus),
        "total_reward": float(total_reward),
        "n_tool_turns": n_tool_turns,
        "success_mask": bool(float(outcome_reward) == 1.0),
        "success_tool_turns_counted": int(effective_tool_turns if outcome_reward == 1.0 else 0),
    }


def _write_search_agent_style_reward_metadata(sample: Sample, reward_components: dict[str, Any]) -> None:
    """Write reward diagnostics/labels following search_agent.reward_func metadata."""
    if not isinstance(sample.metadata, dict):
        sample.metadata = {}

    outcome_reward = float(reward_components["outcome_reward"])
    total_reward = float(reward_components["total_reward"])
    format_reward = float(reward_components["format_reward"])
    success_tool_bonus = float(reward_components["success_tool_bonus"])
    n_tool_turns = int(reward_components["n_tool_turns"])
    success_mask = bool(reward_components["success_mask"])
    success_tool_turns_counted = int(reward_components["success_tool_turns_counted"])

    sample.metadata["search_r1_raw_reward"] = outcome_reward
    sample.metadata["search_r1_total_reward"] = total_reward
    sample.metadata["search_r1_format_reward"] = format_reward
    sample.metadata["search_r1_success_tool_bonus"] = success_tool_bonus
    sample.metadata["search_r1_success_tool_turns_counted"] = success_tool_turns_counted
    # Keep old key for backward-compatible logging pipelines.
    sample.metadata["search_r1_combined_reward_pre_norm"] = total_reward

    sample.metadata["success_mask"] = success_mask
    if success_mask:
        sample.metadata["tool_calls/positive_tool_calling"] = n_tool_turns
        sample.metadata["tool_calls/negative_tool_calling"] = 0
        sample.metadata["tool_calls/positive_sample_count"] = 1
        sample.metadata["tool_calls/negative_sample_count"] = 0
    else:
        sample.metadata["tool_calls/positive_tool_calling"] = 0
        sample.metadata["tool_calls/negative_tool_calling"] = n_tool_turns
        sample.metadata["tool_calls/positive_sample_count"] = 0
        sample.metadata["tool_calls/negative_sample_count"] = 1


def _extract_reference_gt_text(sample: Sample, gt_field: str) -> str:
    """Extract reference answer text from sample.label by configured field name."""
    label = sample.label
    if not isinstance(label, dict):
        return ""
    if gt_field not in label:
        return ""

    val: Any = label.get(gt_field, "")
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


def _build_teacher_text_with_hint(sample: Sample, rendered_prompt_override: str | None = None) -> str | None:
    prompt_with_hint = _build_teacher_prompt_with_hint(sample, rendered_prompt_override=rendered_prompt_override)
    if prompt_with_hint is None:
        return None
    response = sample.response if isinstance(sample.response, str) else str(sample.response)
    return _append_response_to_prompt(prompt_with_hint, response)


def _build_teacher_prompt_with_hint(sample: Sample, rendered_prompt_override: str | None = None) -> str | None:
    """Build full teacher text (prompt + hint + response) when --search-r1-use-hint is set.

    Injects dataset hint before the last <|im_start|>assistant so the teacher sees it.
    Returns None if no hint in metadata. Used for OPD log-probs; we take the last
    response_length log-probs so response tokens stay aligned with student.

    rendered_prompt_override: if provided, use this as the base prompt instead of
    sample.metadata["rendered_prompt"]. Used to pre-inject source_docs before hint.
    """
    if not isinstance(getattr(sample, "metadata", None), dict):
        return None
    hint = sample.metadata.get("hint")
    if not hint or not isinstance(hint, str) or not hint.strip():
        return None
    rendered_prompt = rendered_prompt_override if rendered_prompt_override is not None else sample.metadata.get("rendered_prompt")
    if not isinstance(rendered_prompt, str) or not rendered_prompt:
        return None
    assistant_marker = "<|im_start|>assistant\n"
    idx = rendered_prompt.rfind(assistant_marker)
    if idx == -1:
        prompt_with_hint = f"{rendered_prompt.rstrip()}\n\nHint: {hint.strip()}\n{assistant_marker}"
    else:
        prompt_with_hint = f"{rendered_prompt[:idx].rstrip()}\n\nHint: {hint.strip()}\n\n{rendered_prompt[idx:]}"
    return prompt_with_hint


def _inject_hint_into_prompt_str(prompt_str: str, hint: str) -> str:
    """Insert hint before the last <|im_start|>assistant\\n in prompt_str."""
    if not hint or not isinstance(hint, str) or not hint.strip():
        return prompt_str
    assistant_marker = "<|im_start|>assistant\n"
    idx = prompt_str.rfind(assistant_marker)
    if idx == -1:
        return f"{prompt_str.rstrip()}\n\nHint: {hint.strip()}\n{assistant_marker}"
    return f"{prompt_str[:idx].rstrip()}\n\nHint: {hint.strip()}\n\n{prompt_str[idx:]}"


def _format_source_docs_block(source_docs: list) -> str:
    """Format source_docs list into a reference block for the teacher prompt.

    Each entry is expected to have at least a 'title' field; 'url' is optional.
    """
    if not source_docs or not isinstance(source_docs, list):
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


def _inject_source_docs_into_teacher_text(teacher_text: str, source_docs_block: str) -> str:
    """Insert source_docs block before the last <|im_start|>assistant\\n in teacher_text.

    This keeps the block in the prompt portion so teacher log-probs over the
    response tokens remain aligned with the student's response.
    """
    if not source_docs_block:
        return teacher_text
    assistant_marker = "<|im_start|>assistant\n"
    idx = teacher_text.rfind(assistant_marker)
    if idx == -1:
        return f"{teacher_text.rstrip()}\n\n{source_docs_block}\n"
    return f"{teacher_text[:idx].rstrip()}\n\n{source_docs_block}\n\n{teacher_text[idx:]}"


def _build_teacher_text_with_reference(args, sample: Sample) -> str:
    prompt_str = _build_teacher_prompt_with_reference(args, sample)
    response = sample.response if isinstance(sample.response, str) else str(sample.response)
    return _append_response_to_prompt(prompt_str, response)


def _build_teacher_prompt_with_reference(args, sample: Sample) -> str:
    """Build teacher text with optional reference solution injected into last user turn.

    When sample.metadata has 'hint', the hint is also injected before the last assistant
    marker so the teacher sees both ref GT and hint (they coexist).
    """
    prompt = sample.prompt
    rendered_prompt = None
    if isinstance(getattr(sample, "metadata", None), dict):
        rp = sample.metadata.get("rendered_prompt")
        if isinstance(rp, str) and rp:
            rendered_prompt = rp

    def _inject_ref_into_rendered_prompt(rendered: str, ref_text: str) -> str:
        """Insert reference text before the last assistant generation marker."""
        assistant_marker = "<|im_start|>assistant\n"
        idx = rendered.rfind(assistant_marker)
        if idx == -1:
            return f"{rendered}\n{ref_text}"
        return f"{rendered[:idx]}{ref_text}\n{rendered[idx:]}"

    prompt_str: str
    if not getattr(args, "opd_teacher_use_reference_ground_truth", False):
        # Prefer the exact rendered prompt from rollout for maximum alignment.
        prompt_str = rendered_prompt if rendered_prompt is not None else _serialize_prompt(prompt)
    else:
        gt_field = getattr(args, "opd_teacher_reference_gt_field", "ground_truth")
        gt_text = _extract_reference_gt_text(sample, gt_field)
        ref_text = (
            "Here is a reference solution: "
            f"<answer>{gt_text}</answer> After understanding the reference solution, please try to solve this problem\n"
            "using your own approach below:"
        )
        if rendered_prompt is not None:
            prompt_str = _inject_ref_into_rendered_prompt(rendered_prompt, ref_text)
        elif isinstance(prompt, list) and prompt:
            prompt_mod = []
            for i, msg in enumerate(prompt):
                if not isinstance(msg, dict):
                    prompt_mod.append(msg)
                    continue
                is_last_user = i == len(prompt) - 1 and str(msg.get("role", "user")) == "user"
                if is_last_user:
                    content = msg.get("content", "")
                    if isinstance(content, list):
                        content_str = "\n".join(str(x) for x in content)
                    else:
                        content_str = str(content)
                    prompt_mod.append({**msg, "content": f"{content_str} {ref_text}"})
                else:
                    prompt_mod.append(msg)
            prompt_str = _serialize_prompt(prompt_mod)
        else:
            prompt_str = f"{_serialize_prompt(prompt)} {ref_text}"

        # When sample has hint in metadata, inject it so teacher can see both ref GT and hint (coexist).
        # We do this whenever we have ref_gt; no need for --search-r1-use-hint in this branch.
        hint_val = (getattr(sample, "metadata", None) or {}).get("hint")
        if isinstance(hint_val, str) and hint_val.strip():
            prompt_str = _inject_hint_into_prompt_str(prompt_str, hint_val)

    return prompt_str


def _append_response_to_prompt(prompt_str: str, response: str) -> str:
    """Append response to prompt while preserving assistant marker semantics."""
    assistant_marker = "<|im_start|>assistant\n"
    if isinstance(prompt_str, str) and prompt_str.endswith(assistant_marker):
        return f"{prompt_str}{response}"
    if response.startswith("<|im_start|>assistant"):
        return f"{prompt_str}\n{response}"
    return f"{prompt_str}\n{assistant_marker}{response}"


@lru_cache(maxsize=4)
def _get_cached_tokenizer(tokenizer_path: str):
    return AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)


def _resolve_teacher_tokenizer_path(args) -> str:
    # Optional override for setups where teacher tokenizer differs from student hf checkpoint.
    override = os.getenv("OPD_TEACHER_TOKENIZER", "").strip()
    if override:
        return override
    hf_checkpoint = getattr(args, "hf_checkpoint", None)
    if isinstance(hf_checkpoint, str) and hf_checkpoint:
        return hf_checkpoint
    raise ValueError(
        "Cannot resolve teacher tokenizer path. Set OPD_TEACHER_TOKENIZER or provide args.hf_checkpoint."
    )


def _encode_teacher_prompt_ids(args, prompt_text: str) -> list[int]:
    tokenizer = _get_cached_tokenizer(_resolve_teacher_tokenizer_path(args))
    return tokenizer(prompt_text, add_special_tokens=False)["input_ids"]


def _find_last_assistant_marker_pos(prompt_tokens: list[int], tokenizer) -> int | None:
    """Return the index of the first token of the LAST <|im_start|>assistant\\n in prompt_tokens.

    Returns None if the marker sequence is not found.
    """
    marker_ids: list[int] = tokenizer("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    if not marker_ids:
        return None
    n = len(marker_ids)
    for i in range(len(prompt_tokens) - n, -1, -1):
        if list(prompt_tokens[i : i + n]) == marker_ids:
            return i
    return None


def _build_teacher_input_ids_hint_token_level(
    args,
    sample: "Sample",
    hint: str | None,
    source_docs_block: str,
) -> list[int]:
    """Build teacher input_ids by token-level injection of hint and/or source_docs.

    Inserts extra context BEFORE the last <|im_start|>assistant\\n in the student
    prompt tokens, then appends the original response tokens verbatim.  Because the
    response span is taken directly from sample.tokens (never re-tokenised), this
    guarantees::

        teacher_input_ids[-response_len:] == sample.tokens[-response_len:]

    which is exactly student_resp_ids in post_process_rewards — eliminating the
    BPE boundary mismatch that the text-level re-tokenisation path can produce.

    Injection order: source_docs first, then hint (matching the text-level order).
    """
    tokenizer = _get_cached_tokenizer(_resolve_teacher_tokenizer_path(args))
    response_len = int(getattr(sample, "response_length", 0))
    all_tokens: list[int] = [int(t) for t in sample.tokens]
    prompt_len = len(all_tokens) - response_len
    prompt_tokens = all_tokens[:prompt_len]

    # Build the text to insert before <|im_start|>assistant\n.
    insert_parts: list[str] = []
    if source_docs_block:
        insert_parts.append(f"\n\n{source_docs_block}")
    if hint and hint.strip():
        insert_parts.append(f"\n\nHint: {hint.strip()}")
    insert_parts.append("\n\n")

    if not (source_docs_block or (hint and hint.strip())):
        return all_tokens

    insert_ids: list[int] = tokenizer("".join(insert_parts), add_special_tokens=False)["input_ids"]

    assistant_pos = _find_last_assistant_marker_pos(prompt_tokens, tokenizer)
    if assistant_pos is None:
        # Marker not found — insert between prompt and response as a best-effort fallback.
        return prompt_tokens + insert_ids + all_tokens[prompt_len:]

    # all_tokens[assistant_pos:] = assistant_marker_tokens + response_tokens, so
    # the last response_len elements of the result are still sample.tokens[-response_len:].
    return all_tokens[:assistant_pos] + insert_ids + all_tokens[assistant_pos:]


def _extract_teacher_logp(reward: dict) -> list[float]:
    """Extract log-probs from teacher response."""
    items = reward.get("meta_info", {}).get("input_token_logprobs", [])
    logps: list[float] = []
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        lp = item[0]
        logps.append(0.0 if lp is None else float(lp))
    return logps


def _extract_teacher_token_ids(reward: dict) -> list[int]:
    """Extract per-position token ids from teacher response."""
    items = reward.get("meta_info", {}).get("input_token_logprobs", [])
    token_ids: list[int] = []
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        tok = item[1]
        try:
            token_ids.append(int(tok))
        except Exception:
            token_ids.append(-1)
    return token_ids


def _extract_teacher_topk(
    reward: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-position top-k token IDs and log-probs from teacher response.

    sglang returns `input_top_logprobs` as a list[T] of list[k] of [logprob, token_id]
    pairs. Returns two numpy arrays of shape [T, k]:
        - topk_ids[t, :]     : token IDs at position t
        - topk_logprobs[t, :]: log-probs at position t
    Returns empty (0, 0) arrays when `input_top_logprobs` is absent.

    Uses np.array() for vectorized C-level extraction instead of Python loops,
    which is ~100x faster for typical T=4096, k=20 inputs.
    """
    top_lp_per_pos = reward.get("meta_info", {}).get("input_top_logprobs", [])
    if not top_lp_per_pos:
        return np.empty((0, 0), dtype=np.int32), np.empty((0, 0), dtype=np.float32)
    try:
        # Fast path: regular [T, k, 2] layout — one C-level copy.
        arr = np.array(top_lp_per_pos, dtype=np.float64)  # [T, k, 2]
        lps = arr[:, :, 0].astype(np.float32)
        ids = arr[:, :, 1].astype(np.int32)
        return ids, lps
    except (ValueError, TypeError):
        # Fallback for irregular k / malformed entries:
        # 1) sanitize each row into (ids_row, lps_row)
        # 2) pad to a dense [T, k_max] rectangle so downstream tensor conversion is stable.
        rows_ids: list[list[int]] = []
        rows_lps: list[list[float]] = []
        k_max = 0
        for candidates in top_lp_per_pos:
            ids_row: list[int] = []
            lps_row: list[float] = []
            if isinstance(candidates, (list, tuple)):
                for entry in candidates:
                    if not (isinstance(entry, (list, tuple)) and len(entry) >= 2):
                        continue
                    lp, tok = entry[0], entry[1]
                    try:
                        tok_i = int(tok) if tok is not None else 0
                    except Exception:
                        tok_i = 0
                    try:
                        lp_f = float(lp) if lp is not None else -1e9
                    except Exception:
                        lp_f = -1e9
                    ids_row.append(tok_i)
                    lps_row.append(lp_f)

            # Keep at least one candidate to avoid empty-row undefined normalization downstream.
            if not ids_row:
                ids_row = [0]
                lps_row = [0.0]

            rows_ids.append(ids_row)
            rows_lps.append(lps_row)
            if len(ids_row) > k_max:
                k_max = len(ids_row)

        if k_max <= 0:
            return np.empty((0, 0), dtype=np.int32), np.empty((0, 0), dtype=np.float32)

        T = len(rows_ids)
        topk_ids = np.zeros((T, k_max), dtype=np.int32)
        topk_logprobs = np.full((T, k_max), -1e9, dtype=np.float32)
        for i, (ids_row, lps_row) in enumerate(zip(rows_ids, rows_lps, strict=False)):
            n = min(len(ids_row), k_max)
            topk_ids[i, :n] = np.asarray(ids_row[:n], dtype=np.int32)
            topk_logprobs[i, :n] = np.asarray(lps_row[:n], dtype=np.float32)
        return topk_ids, topk_logprobs


def _masked_mean_abs_diff(
    x: torch.Tensor,
    y: torch.Tensor,
    mask: list[int] | list[float] | None = None,
) -> float | None:
    n = min(x.numel(), y.numel())
    if n <= 0:
        return None
    x = x[-n:]
    y = y[-n:]
    if mask is None:
        return float((x - y).abs().mean().item())
    m = torch.tensor(mask[-n:], dtype=torch.bool)
    if m.numel() != n or not m.any():
        return None
    return float((x[m] - y[m]).abs().mean().item())


def _masked_mean_abs_diff_with_shift(
    teacher: torch.Tensor,
    rollout: torch.Tensor,
    mask: list[int] | list[float] | None,
    shift: int,
) -> float | None:
    """Compare teacher vs rollout with teacher index shift in {-1,0,+1}.

    shift = +1 compares teacher[1:] with rollout[:-1]
    shift =  0 compares teacher[:]  with rollout[:]
    shift = -1 compares teacher[:-1] with rollout[1:]
    """
    if shift not in (-1, 0, 1):
        raise ValueError(f"Unsupported shift: {shift}")
    t = teacher
    r = rollout
    m = mask
    if shift == 1:
        t = t[1:]
        r = r[:-1]
        m = m[:-1] if m is not None else None
    elif shift == -1:
        t = t[:-1]
        r = r[1:]
        m = m[1:] if m is not None else None
    return _masked_mean_abs_diff(t, r, m)


def _token_match_ratio_with_shift(
    teacher_ids: list[int],
    student_ids: list[int],
    mask: list[int] | list[float] | None,
    shift: int,
) -> float | None:
    """Token-id match ratio under shift in {-1,0,+1}."""
    if shift not in (-1, 0, 1):
        raise ValueError(f"Unsupported shift: {shift}")
    t = teacher_ids
    s = student_ids
    m = mask
    if shift == 1:
        t = t[1:]
        s = s[:-1]
        m = m[:-1] if m is not None else None
    elif shift == -1:
        t = t[:-1]
        s = s[1:]
        m = m[1:] if m is not None else None

    n = min(len(t), len(s))
    if n <= 0:
        return None
    t = t[-n:]
    s = s[-n:]
    if m is None:
        matches = sum(1 for a, b in zip(t, s, strict=False) if a == b)
        return matches / n
    mask_bool = [bool(v) for v in m[-n:]]
    denom = sum(mask_bool)
    if denom <= 0:
        return None
    matches = sum(1 for a, b, keep in zip(t, s, mask_bool, strict=False) if keep and a == b)
    return matches / denom


def _get_student_prompt_str(sample: Sample) -> str:
    """Get the student prompt as a single string (for debug)."""
    if isinstance(getattr(sample, "metadata", None), dict):
        rp = sample.metadata.get("rendered_prompt")
        if isinstance(rp, str) and rp:
            return rp
    return _serialize_prompt(sample.prompt)


def _maybe_debug_prompts(args, sample: Sample, teacher_payload: dict) -> None:
    """When OPD_DEBUG_PROMPTS=1, print teacher vs student prompt for the first few samples."""
    enabled = str(os.getenv("OPD_DEBUG_PROMPTS", "0")).strip().lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return
    try:
        max_samples = int(os.getenv("OPD_DEBUG_PROMPTS_MAX_SAMPLES", "3"))
    except ValueError:
        max_samples = 3
    max_samples = max(max_samples, 1)
    if not hasattr(_maybe_debug_prompts, "_printed"):
        _maybe_debug_prompts._printed = 0
    if _maybe_debug_prompts._printed >= max_samples:
        return
    idx = _maybe_debug_prompts._printed
    _maybe_debug_prompts._printed += 1

    max_chars = 1200
    student_prompt = _get_student_prompt_str(sample)
    response = sample.response if isinstance(sample.response, str) else str(sample.response)
    resp_len = getattr(sample, "response_length", len(response) if isinstance(response, str) else 0)

    print(f"\n[OPD_DEBUG_PROMPTS] ========== sample {idx} ==========")
    print(f"[OPD_DEBUG_PROMPTS] --- student prompt (len={len(student_prompt)}, show first {max_chars} chars) ---")
    print(student_prompt[:max_chars] + ("..." if len(student_prompt) > max_chars else ""))
    print(f"[OPD_DEBUG_PROMPTS] --- student response (len={resp_len}, first 400 chars) ---")
    print((response[:400] + "..." if len(response) > 400 else response))
    print("[OPD_DEBUG_PROMPTS] --- teacher input ---")
    # Whether teacher payload actually has reference GT / hint (for debug clarity).
    ref_gt_flag = getattr(args, "opd_teacher_use_reference_ground_truth", False)
    meta = getattr(sample, "metadata", None) or {}
    hint_in_meta = isinstance(meta.get("hint"), str) and bool(meta.get("hint", "").strip())
    teacher_has_reference = ref_gt_flag  # ref_gt branch injects ref GT
    teacher_has_hint = hint_in_meta and (ref_gt_flag or getattr(args, "search_r1_use_hint", False))  # hint injected in ref_gt branch or hint-only branch
    print(f"[OPD_DEBUG_PROMPTS] teacher_has_reference_gt={teacher_has_reference}, teacher_has_hint={teacher_has_hint}")
    if "text" in teacher_payload:
        teacher_text = teacher_payload["text"]
        path = "text"
        if teacher_has_reference and teacher_has_hint:
            path = "text (reference GT + hint)"
        elif teacher_has_reference:
            path = "text (reference GT)"
        elif teacher_has_hint:
            path = "text (hint)"
        print(f"[OPD_DEBUG_PROMPTS] path: {path}, len={len(teacher_text)}")
        print(teacher_text[:max_chars] + ("..." if len(teacher_text) > max_chars else ""))
    else:
        token_len = len(teacher_payload.get("input_ids", []))
        print(f"[OPD_DEBUG_PROMPTS] path: input_ids (same sequence as student), len={token_len}")
        has_rendered = bool(meta.get("rendered_prompt") if isinstance(meta.get("rendered_prompt"), str) else False)
        print(
            f"[OPD_DEBUG_PROMPTS] reason: opd_teacher_use_reference_ground_truth={ref_gt_flag}, "
            f"search_r1_use_hint={getattr(args, 'search_r1_use_hint', False)}; "
            f"sample.metadata has hint={hint_in_meta}, rendered_prompt={has_rendered}"
        )
    print("[OPD_DEBUG_PROMPTS] ======================================\n")


def _first_teacher_logprob_is_none(reward: Any) -> bool | None:
    if not isinstance(reward, dict):
        return None
    items = reward.get("meta_info", {}).get("input_token_logprobs", [])
    if not isinstance(items, list) or len(items) == 0:
        return None
    first = items[0]
    if not isinstance(first, (list, tuple)) or len(first) < 1:
        return None
    return first[0] is None


def _maybe_debug_teacher_alignment(
    samples: list[Sample],
    raw_rewards: list[Any],
    teacher_log_probs_full: list[list[float]],
) -> None:
    enabled = str(os.getenv("OPD_DEBUG_ALIGN", "0")).strip().lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return
    try:
        max_samples = int(os.getenv("OPD_DEBUG_ALIGN_MAX_SAMPLES", "8"))
    except ValueError:
        max_samples = 8
    max_samples = max(max_samples, 1)

    print(f"[OPD_DEBUG_ALIGN] enabled. showing up to {max_samples} samples")
    for i, (sample, reward, t_full_list) in enumerate(zip(samples, raw_rewards, teacher_log_probs_full, strict=False)):
        if i >= max_samples:
            break
        t_full = torch.tensor(t_full_list, dtype=torch.float32)
        teacher_ids_full = _extract_teacher_token_ids(reward) if isinstance(reward, dict) else []
        resp_len = int(getattr(sample, "response_length", 0))
        t_skip_tail = t_full[1:][-resp_len:] if resp_len > 0 else t_full[:0]
        t_noskip_tail = t_full[-resp_len:] if resp_len > 0 else t_full[:0]
        teacher_ids_skip_tail = teacher_ids_full[1:][-resp_len:] if resp_len > 0 else []
        teacher_ids_noskip_tail = teacher_ids_full[-resp_len:] if resp_len > 0 else []

        rollout_lp = getattr(sample, "rollout_log_probs", None)
        rollout_t = None
        if isinstance(rollout_lp, list) and len(rollout_lp) > 0:
            rollout_t = torch.tensor(rollout_lp, dtype=torch.float32)
            if resp_len > 0:
                rollout_t = rollout_t[-resp_len:]
        loss_mask = getattr(sample, "loss_mask", None)
        if not isinstance(loss_mask, list):
            loss_mask = None
        student_ids: list[int] | None = None
        tokens = getattr(sample, "tokens", None)
        if isinstance(tokens, list) and resp_len > 0 and len(tokens) >= resp_len:
            student_ids = [int(t) for t in tokens[-resp_len:]]

        first_none = _first_teacher_logprob_is_none(reward)
        msg = (
            f"[OPD_DEBUG_ALIGN] sample={i} "
            f"first_teacher_lp_none={first_none} "
            f"teacher_full_len={t_full.numel()} "
            f"teacher_ids_full_len={len(teacher_ids_full)} "
            f"resp_len={resp_len} "
            f"teacher_skip_tail_len={t_skip_tail.numel()} "
            f"teacher_noskip_tail_len={t_noskip_tail.numel()} "
            f"rollout_len={(len(rollout_lp) if isinstance(rollout_lp, list) else -1)} "
            f"student_ids_len={(len(student_ids) if student_ids is not None else -1)} "
            f"loss_mask_ones={(sum(loss_mask) if loss_mask is not None else -1)}"
        )
        if rollout_t is not None:
            diffs_skip = {
                s: _masked_mean_abs_diff_with_shift(t_skip_tail, rollout_t, loss_mask, s)
                for s in (-1, 0, 1)
            }
            diffs_noskip = {
                s: _masked_mean_abs_diff_with_shift(t_noskip_tail, rollout_t, loss_mask, s)
                for s in (-1, 0, 1)
            }

            valid_skip = {k: v for k, v in diffs_skip.items() if v is not None}
            valid_noskip = {k: v for k, v in diffs_noskip.items() if v is not None}

            best_skip = min(valid_skip, key=valid_skip.get) if valid_skip else None
            best_noskip = min(valid_noskip, key=valid_noskip.get) if valid_noskip else None

            msg += (
                " | shift_abs_diff(skip)[-1:"
                f"{diffs_skip[-1]},0:{diffs_skip[0]},+1:{diffs_skip[1]}]"
                " shift_abs_diff(noskip)[-1:"
                f"{diffs_noskip[-1]},0:{diffs_noskip[0]},+1:{diffs_noskip[1]}]"
            )
            if best_skip is not None:
                msg += f" best_skip_shift={best_skip}"
            if best_noskip is not None:
                msg += f" best_noskip_shift={best_noskip}"
        if student_ids is not None:
            id_match_skip_all = {
                s: _token_match_ratio_with_shift(teacher_ids_skip_tail, student_ids, None, s)
                for s in (-1, 0, 1)
            }
            id_match_noskip_all = {
                s: _token_match_ratio_with_shift(teacher_ids_noskip_tail, student_ids, None, s)
                for s in (-1, 0, 1)
            }
            id_match_skip_masked = {
                s: _token_match_ratio_with_shift(teacher_ids_skip_tail, student_ids, loss_mask, s)
                for s in (-1, 0, 1)
            }
            id_match_noskip_masked = {
                s: _token_match_ratio_with_shift(teacher_ids_noskip_tail, student_ids, loss_mask, s)
                for s in (-1, 0, 1)
            }
            valid_skip = {k: v for k, v in id_match_skip_all.items() if v is not None}
            valid_noskip = {k: v for k, v in id_match_noskip_all.items() if v is not None}
            best_skip = max(valid_skip, key=valid_skip.get) if valid_skip else None
            best_noskip = max(valid_noskip, key=valid_noskip.get) if valid_noskip else None
            msg += (
                " | id_match_all(skip)[-1:"
                f"{id_match_skip_all[-1]},0:{id_match_skip_all[0]},+1:{id_match_skip_all[1]}]"
                " id_match_all(noskip)[-1:"
                f"{id_match_noskip_all[-1]},0:{id_match_noskip_all[0]},+1:{id_match_noskip_all[1]}]"
                " id_match_masked(skip)[-1:"
                f"{id_match_skip_masked[-1]},0:{id_match_skip_masked[0]},+1:{id_match_skip_masked[1]}]"
                " id_match_masked(noskip)[-1:"
                f"{id_match_noskip_masked[-1]},0:{id_match_noskip_masked[0]},+1:{id_match_noskip_masked[1]}]"
            )
            if best_skip is not None:
                msg += f" best_id_shift_skip={best_skip}"
            if best_noskip is not None:
                msg += f" best_id_shift_noskip={best_noskip}"
        print(msg)


# ---------------------------------------------------------------------------
# Turn-level reward helpers
# ---------------------------------------------------------------------------

# Matches the full tool-response → next-assistant-turn boundary in the response text.
# Each match end defines where one turn ends and the next begins.
_TR_DELTA_RE = re.compile(
    r"<\|im_start\|>tool\n<tool_response>\n.*?\n</tool_response>\n<\|im_end\|>\n<\|im_start\|>assistant\n",
    re.DOTALL,
)
def _split_turn_chunks_opd(response: str) -> list[str]:
    """Split response text into per-turn chunks at tool-response → assistant boundaries.

    Each chunk includes everything from the previous boundary (or start) up to and
    including the `<|im_start|>assistant\\n` opener of the next turn.  The final
    chunk is the tail after the last boundary (the model's final answer turn).
    """
    if not isinstance(response, str) or not response:
        return [response] if response else []
    chunks: list[str] = []
    cursor = 0
    for m in _TR_DELTA_RE.finditer(response):
        end = m.end()
        if end > cursor:
            chunks.append(response[cursor:end])
        cursor = end
    if cursor < len(response):
        chunks.append(response[cursor:])
    return chunks if chunks else [response]


def _strip_answer_tail(prefix: str, rendered_prompt: str) -> str:
    """Remove a trailing `<answer>...` block from *prefix* to avoid duplicate answer tags.

    Only strips content that appears after the rendered_prompt portion, and only if
    the opening `<answer>` tag comes after the last `<|im_start|>assistant` marker
    (i.e. it was model-generated, not part of the original prompt).
    """
    if not prefix:
        return prefix
    rp = rendered_prompt if isinstance(rendered_prompt, str) else ""
    # Work on the response portion only.
    tail = prefix[len(rp):] if rp and prefix.startswith(rp) else prefix
    idx = tail.lower().rfind("<answer>")
    if idx < 0:
        return prefix
    # Only strip if the <answer> tag is in the response (after last assistant marker).
    as_idx = tail.lower().rfind("<|im_start|>assistant")
    if as_idx >= 0 and idx > as_idx:
        return (rp if rp and prefix.startswith(rp) else "") + tail[:idx]
    return prefix


async def _score_prefix_with_gold(
    session: "aiohttp.ClientSession",
    teacher_urls: list[str],
    prefix_ids: list[int],
    gold_ids: list[int],
    temperature: float,
) -> float:
    """Compute V(S_k) = mean log P(gold_answer | prefix) via one teacher forward pass.

    Concatenates prefix_ids + gold_ids, runs the teacher model with return_logprob=True,
    and extracts the log-probs for the gold_ids positions (the last len(gold_ids) entries
    from input_token_logprobs).  Returns 0.0 on error to avoid crashing training.
    """
    input_ids = prefix_ids + gold_ids
    payload = {
        "input_ids": input_ids,
        "sampling_params": {
            "temperature": temperature,
            "max_new_tokens": 0,
            "skip_special_tokens": False,
        },
        "return_logprob": True,
        "top_logprobs_num": 0,
        "logprob_start_len": 0,
    }
    try:
        if not teacher_urls:
            return 0.0
        start_idx = random.randrange(len(teacher_urls))
        max_attempts = max(1, min(5, len(teacher_urls) * 2))
        for attempt in range(max_attempts):
            url = teacher_urls[(start_idx + attempt) % len(teacher_urls)]
            try:
                async with session.post(url, json=payload) as resp:
                    resp.raise_for_status()
                    result = await resp.json()
                logps = _extract_teacher_logp(result)  # reuses existing helper
                # logps[i] = log P(input_ids[i] | input_ids[:i]).  Gold positions start at len(prefix_ids).
                n_gold = len(gold_ids)
                gold_logps = logps[-n_gold:] if n_gold > 0 and len(logps) >= n_gold else []
                return float(np.mean(gold_logps)) if gold_logps else 0.0
            except (aiohttp.ServerDisconnectedError, aiohttp.ClientConnectionError):
                if attempt == max_attempts - 1:
                    raise
                await asyncio.sleep(2 ** min(attempt, 4))
    except Exception as exc:
        # Graceful fallback: missing V(S_k) degrades turn reward to 0 for that turn.
        print(f"[TurnReward] _score_prefix_with_gold failed: {exc}")
        return 0.0


async def _batch_score_prefixes(
    teacher_urls: list[str],
    requests: list[tuple[list[int], list[int]]],
    temperature: float,
    semaphore_limit: int = 64,
) -> list[float]:
    """Concurrently score all (prefix_ids, gold_ids) pairs against teacher endpoint(s).

    Args:
        teacher_urls: Candidate teacher scorer URLs from --rm-url.
        requests: List of (prefix_ids, gold_ids) pairs.
        temperature: Rollout temperature used for log-prob computation.
        semaphore_limit: Max concurrent HTTP requests to teacher endpoints.

    Returns:
        List of V(S_k) floats, one per request, in order.
    """
    sem = asyncio.Semaphore(semaphore_limit)

    async def _bounded_score(session, p_ids, g_ids):
        async with sem:
            return await _score_prefix_with_gold(session, teacher_urls, p_ids, g_ids, temperature)

    async with aiohttp.ClientSession() as session:
        tasks = [_bounded_score(session, p_ids, g_ids) for p_ids, g_ids in requests]
        return list(await asyncio.gather(*tasks))


def _resolve_teacher_urls(args) -> list[str]:
    """Resolve teacher endpoint pool from --rm-url with optional +1 port fallback."""
    base_rm_url = getattr(args, "rm_url", None)
    teacher_urls: list[str] = []
    if isinstance(base_rm_url, str):
        if "," in base_rm_url:
            teacher_urls = [u.strip() for u in base_rm_url.split(",") if u.strip()]
        else:
            teacher_urls.append(base_rm_url)
            try:
                parsed = urlparse(base_rm_url)
                if parsed.scheme in {"http", "https"} and parsed.hostname and parsed.port is not None:
                    port_plus_one = parsed.port + 1
                    parsed_plus_one = parsed._replace(netloc=f"{parsed.hostname}:{port_plus_one}")
                    url_plus_one = urlunparse(parsed_plus_one)
                    if url_plus_one not in teacher_urls:
                        teacher_urls.append(url_plus_one)
            except Exception:
                pass
    return teacher_urls


def _compute_and_store_turn_advantages(
    args,
    samples: list[Sample],
    outcome_rewards: list[float],
    grpo_advantages: list[float] | None = None,
) -> None:
    """Compute turn-level per-token advantages and store them in sample.turn_advantages.

    For each multi-turn rollout:
      1. Split response into turn chunks.
      2. Build prefix S_0 .. S_n (S_0 = rendered_prompt, S_k = S_0 + chunks[:k]).
      3. Score V(S_k) = mean log P(gold_answer | S_k) via batched teacher forward passes.
      4. delta_V_k = V(S_{k+1}) - V(S_k) for tool-calling turns only.
         The final answer-only tail delta is excluded from training loss.
      5. Optional turn-level normalization directly on raw delta_V
         (per-sample: none/mean/zscore, or group-level: group_mean).
      6. Broadcast per-turn reward to tokens in that turn →
         sample.turn_advantages (list[float], length = response_length).

    Single-turn rollouts are skipped; they receive None turn_advantages and
    fall back to the scalar GRPO advantage in compute_advantages_and_returns.
    """
    turn_reward_alpha = abs(float(getattr(args, "search_r1_turn_reward_alpha", 1.0)))
    turn_adv_norm_mode = str(getattr(args, "search_r1_turn_adv_normalization", "none")).lower()
    turn_adv_use_remaining_space = bool(getattr(args, "search_r1_turn_adv_remaining_space", False))
    turn_adv_remaining_space_epsilon = max(1e-6, float(getattr(args, "search_r1_turn_adv_remaining_space_epsilon", 0.1)))
    turn_adv_clip = max(0.0, float(getattr(args, "search_r1_turn_adv_clip", 0.0)))
    turn_adv_last_delta_r_final = bool(getattr(args, "search_r1_turn_adv_last_delta_r_final", False))
    turn_adv_post_group_norm = bool(getattr(args, "search_r1_turn_adv_post_group_norm", False))
    gt_field = str(getattr(args, "search_r1_turn_reward_gt_field", "ground_truth"))
    temperature = float(getattr(args, "rollout_temperature", 1.0))
    max_context = int(getattr(args, "rollout_max_context_len", 131072))

    tokenizer = _get_cached_tokenizer(_resolve_teacher_tokenizer_path(args))
    teacher_urls = _resolve_teacher_urls(args)
    if not teacher_urls:
        raise ValueError(
            "Turn reward requires teacher endpoint(s): please set --rm-url for teacher scoring."
        )

    # ------------------------------------------------------------------
    # Phase 1: collect prefix-scoring requests for all multi-turn samples.
    # ------------------------------------------------------------------
    # per_sample_meta[i]:
    #   None  → single-turn, skip
    #   dict with keys: "request_slice" (slice into all_requests),
    #                   "n_prefixes"    (= n_turns + 1),
    #                   "chunk_tok_ranges" list[(start, end)] in response-token space
    per_sample_meta: list[dict | None] = []
    all_requests: list[tuple[list[int], list[int]]] = []  # (prefix_ids, gold_ids)

    for sample in samples:
        if not isinstance(sample.metadata, dict):
            sample.metadata = {}
        # Logged in training as sample-wise mean(V(S_k)).
        sample.metadata["search_r1_turn_value_mean"] = 0.0
        sample.metadata["search_r1_turn_value_s0"] = 0.0
        sample.metadata["search_r1_turn_value_sn"] = 0.0
        sample.metadata["search_r1_v_gain_sn_s0"] = 0.0
        sample.metadata["search_r1_delta_v_abs_mean"] = 0.0
        sample.metadata["search_r1_delta_v_abs_p90"] = 0.0
        sample.metadata["search_r1_delta_v_first"] = 0.0
        sample.metadata["search_r1_delta_v_last"] = 0.0
        sample.metadata["search_r1_positive_turn_count"] = 0
        sample.metadata["search_r1_negative_turn_count"] = 0
        sample.metadata["search_r1_zero_turn_count"] = 0
        sample.metadata["search_r1_turn_count_for_value"] = 0
        sample.metadata["search_r1_turn_value_mean_valid"] = 0
        # Turn-weight diagnostics (w_{g,t}) for W&B `adv_weight/*` dashboards.
        sample.metadata["search_r1_turn_weight_valid"] = 0
        sample.metadata["search_r1_turn_base_adv"] = 0.0
        sample.metadata["search_r1_turn_weight_mean"] = 0.0
        sample.metadata["search_r1_turn_weight_first"] = 0.0
        sample.metadata["search_r1_turn_weight_last"] = 0.0

        response = sample.response if isinstance(sample.response, str) else str(sample.response)
        chunks = _split_turn_chunks_opd(response)

        if len(chunks) <= 1:
            per_sample_meta.append(None)
            continue

        # Gold answer text → token IDs.
        gt_text = _extract_reference_gt_text(sample, gt_field)
        if not gt_text:
            per_sample_meta.append(None)
            continue
        gold_text = f"<answer>{gt_text}</answer>"
        gold_ids: list[int] = tokenizer(gold_text, add_special_tokens=False)["input_ids"]
        n_gold = len(gold_ids)
        if n_gold == 0:
            per_sample_meta.append(None)
            continue

        meta = sample.metadata if isinstance(sample.metadata, dict) else {}
        rendered_prompt: str = meta.get("rendered_prompt") or _serialize_prompt(sample.prompt)

        # Compute per-chunk token-space ranges for broadcasting advantages.
        chunk_tok_ranges: list[tuple[int, int]] = []
        cumulative = 0
        for chunk in chunks:
            chunk_toks = tokenizer(chunk, add_special_tokens=False)["input_ids"]
            chunk_tok_ranges.append((cumulative, cumulative + len(chunk_toks)))
            cumulative += len(chunk_toks)

        # If reward_func already scored V(S_k) and cached them, reuse the values
        # to avoid a redundant round of teacher calls.
        cached_values: list[float] | None = meta.get("search_r1_turn_values")
        if cached_values is not None and len(cached_values) == len(chunks) + 1:
            per_sample_meta.append({
                "request_slice": None,          # sentinel: use cached_values
                "cached_values": cached_values,
                "n_prefixes": len(cached_values),
                "chunk_tok_ranges": chunk_tok_ranges,
                "gold_ids": gold_ids,
            })
            continue

        # No cache — build prefix-scoring requests as before.
        prefixes: list[str] = [rendered_prompt]
        cur = rendered_prompt
        for chunk in chunks:
            cur = cur + chunk
            prefixes.append(cur)

        req_start = len(all_requests)
        max_prefix_toks = max(0, max_context - n_gold - 16)  # 16-token safety margin
        for prefix_text in prefixes:
            prefix_clean = _strip_answer_tail(prefix_text, rendered_prompt)
            p_ids: list[int] = tokenizer(prefix_clean, add_special_tokens=False)["input_ids"]
            if len(p_ids) > max_prefix_toks:
                p_ids = p_ids[-max_prefix_toks:]  # truncate from left
            all_requests.append((p_ids, gold_ids))
        req_end = len(all_requests)

        per_sample_meta.append({
            "request_slice": slice(req_start, req_end),
            "cached_values": None,
            "n_prefixes": len(prefixes),       # = len(chunks) + 1
            "chunk_tok_ranges": chunk_tok_ranges,
            "gold_ids": gold_ids,
        })

    has_multi_turn = any(m is not None for m in per_sample_meta)
    if not has_multi_turn:
        # No multi-turn samples → nothing to do.
        return

    # ------------------------------------------------------------------
    # Phase 2: batch-score all prefix+gold sequences against the student.
    # Only needed for samples without cached values from reward_func.
    # ------------------------------------------------------------------
    from slime.utils.async_utils import run as _async_run
    all_values: list[float] = (
        _async_run(_batch_score_prefixes(teacher_urls, all_requests, temperature))
        if all_requests
        else []
    )

    # ------------------------------------------------------------------
    # Phase 3: per-turn advantage assignment (sign follows delta_V).
    # ------------------------------------------------------------------
    # Store per-sample turn-level values first so optional group-level
    # normalization can be applied before token broadcast.
    per_sample_turn_adv_by_turn: list[list[float] | None] = [None] * len(samples)
    for sidx, meta in enumerate(per_sample_meta):
        if meta is None:
            continue  # single-turn, skip

        # Use cached values from reward_func if available; otherwise read from batch results.
        if meta.get("cached_values") is not None:
            values = meta["cached_values"]
        else:
            values = all_values[meta["request_slice"]]
        # values[k] = V(S_k), k = 0 .. n_turns
        chunk_ranges = meta["chunk_tok_ranges"]
        n_turns = len(chunk_ranges)

        sample = samples[sidx]
        resp_len = sample.response_length
        if resp_len <= 0:
            continue

        if values:
            sample.metadata["search_r1_turn_value_mean"] = float(np.mean(values))
            sample.metadata["search_r1_turn_value_s0"] = float(values[0])
            # S_n: value at the state after the last tool-calling turn
            # (before the final answer-only tail chunk).
            sample.metadata["search_r1_turn_value_sn"] = float(values[n_turns - 1])
            sample.metadata["search_r1_v_gain_sn_s0"] = float(values[n_turns - 1] - values[0])

            # First and last tool-calling turn delta_v.
            # delta_v_first = V(S_1) - V(S_0): information gain of the first search turn.
            # delta_v_last  = V(S_n) - V(S_{n-1}): marginal gain of the last search turn.
            # Comparing these in W&B reveals whether later turns suffer from diminishing returns.
            sample.metadata["search_r1_delta_v_first"] = float(values[1] - values[0]) if n_turns >= 1 else 0.0
            sample.metadata["search_r1_delta_v_last"] = (
                float(values[n_turns - 1] - values[n_turns - 2]) if n_turns >= 2 else
                float(values[1] - values[0]) if n_turns == 1 else 0.0
            )

            # Amplitude stats over tool-calling steps only: delta V from S_0 to S_n.
            # Excludes the final answer-only tail delta (S_n -> S_{n+1}).
            raw_turn_deltas = [float(values[k + 1] - values[k]) for k in range(max(0, n_turns - 1))]
            abs_deltas = [abs(v) for v in raw_turn_deltas]
            if abs_deltas:
                sample.metadata["search_r1_delta_v_abs_mean"] = float(np.mean(abs_deltas))
                sample.metadata["search_r1_delta_v_abs_p90"] = float(np.percentile(np.asarray(abs_deltas), 90))
            sample.metadata["search_r1_turn_count_for_value"] = int(len(raw_turn_deltas))

            sample.metadata["search_r1_turn_value_mean_valid"] = 1

        if sample.turn_advantages is None:
            sample.turn_advantages = [0.0] * resp_len

        # Use only tool-calling turn deltas for loss.
        # `chunks` includes a final answer-only tail chunk, so we exclude its
        # boundary delta V(S_{n+1}) - V(S_n) by iterating to n_turns - 1.
        n_tool_turns = max(0, n_turns - 1)
        raw_delta_v_by_turn: list[float] = []
        for turn_k in range(n_tool_turns):
            v_prev = values[turn_k]
            v_next = values[turn_k + 1]
            is_last_tool_turn = (turn_k == n_tool_turns - 1)
            if is_last_tool_turn and turn_adv_last_delta_r_final:
                # Last tool-calling turn: use R_final - V(s_T) as the delta,
                # where V(s_T) = v_next (value after the last tool call) and
                # R_final is the binary outcome reward {0, 1}.
                # This captures the TD error at the trajectory boundary:
                # how far the model's final-state prediction was from the actual outcome.
                r_final = float(outcome_rewards[sidx] if sidx < len(outcome_rewards) else 0.0)
                delta_v = r_final - v_next
            else:
                delta_v = v_next - v_prev
            if turn_adv_use_remaining_space:
                # Normalize by remaining headroom to the log-prob ceiling (0):
                #   delta_v_adj = delta_v / (-V(s_t) + epsilon)
                # -V(s_t) is the distance from the current state to the ceiling.
                # This measures "fraction of remaining space consumed by this turn",
                # preventing systematic underweighting of later turns whose absolute
                # delta_v is small only because V is already high.
                remaining = -v_prev + turn_adv_remaining_space_epsilon
                delta_v = delta_v / remaining
            raw_delta_v_by_turn.append(float(delta_v))
        # Clip extreme values (e.g. when V is near 0 and drops sharply after remaining-space).
        if turn_adv_clip > 0.0 and raw_delta_v_by_turn:
            raw_delta_v_by_turn = [
                max(-turn_adv_clip, min(turn_adv_clip, v)) for v in raw_delta_v_by_turn
            ]
        # Keep raw/clipped delta_v. We normalize first and then project or scale.
        per_sample_turn_adv_by_turn[sidx] = raw_delta_v_by_turn

        # Store adjusted first/last turn delta for W&B diagnostics.
        # When turn_adv_norm_mode == "remaining_space" these are the remaining-space
        # adjusted values; otherwise they equal the raw delta_v values.
        if raw_delta_v_by_turn:
            sample.metadata["search_r1_delta_v_first_adj"] = raw_delta_v_by_turn[0]
            sample.metadata["search_r1_delta_v_last_adj"] = raw_delta_v_by_turn[-1]

    # Optional per-sample normalization on raw delta_v.
    if turn_adv_norm_mode in {"mean", "zscore"}:
        for sidx, vec in enumerate(per_sample_turn_adv_by_turn):
            if not vec:
                continue
            turn_adv_arr = np.asarray(vec, dtype=np.float32)
            turn_adv_arr = turn_adv_arr - float(turn_adv_arr.mean())
            if turn_adv_norm_mode == "zscore":
                turn_std = float(turn_adv_arr.std())
                if turn_std > 1e-6:
                    turn_adv_arr = turn_adv_arr / (turn_std + 1e-6)
                else:
                    turn_adv_arr = np.zeros_like(turn_adv_arr)
            per_sample_turn_adv_by_turn[sidx] = [float(x) for x in turn_adv_arr]

    # Optional group-level normalization (GRPO-style centering) across responses
    # sharing one prompt. This keeps continuous centered values; sign projection
    # (if enabled) is applied in the next stage.
    if turn_adv_norm_mode == "group_mean":
        group_to_indices: dict[int, list[int]] = {}
        for sidx, turn_adv_by_turn in enumerate(per_sample_turn_adv_by_turn):
            if not turn_adv_by_turn:
                continue
            group_idx = getattr(samples[sidx], "group_index", None)
            if group_idx is None:
                continue
            group_to_indices.setdefault(int(group_idx), []).append(sidx)

        for _, idxs in group_to_indices.items():
            if not idxs:
                continue
            max_turns = max(len(per_sample_turn_adv_by_turn[i]) for i in idxs if per_sample_turn_adv_by_turn[i])
            if max_turns <= 0:
                continue
            # Compute group mean of raw delta_v at each turn index.
            turn_sums = [0.0] * max_turns
            turn_counts = [0] * max_turns
            for i in idxs:
                vec = per_sample_turn_adv_by_turn[i]
                if not vec:
                    continue
                for turn_k, v in enumerate(vec):
                    turn_sums[turn_k] += float(v)
                    turn_counts[turn_k] += 1
            turn_means = [
                (turn_sums[k] / turn_counts[k]) if turn_counts[k] > 0 else 0.0
                for k in range(max_turns)
            ]
            # Subtract group mean from raw delta_v.
            for i in idxs:
                vec = per_sample_turn_adv_by_turn[i]
                if not vec:
                    continue
                centered: list[float] = []
                for turn_k, raw_dv in enumerate(vec):
                    centered_dv = raw_dv - turn_means[turn_k]
                    centered.append(float(centered_dv))
                per_sample_turn_adv_by_turn[i] = centered

    # Continuous turn advantages only: scale delta_V by alpha so that
    # turn_reward_alpha controls the magnitude of the turn signal.
    if turn_reward_alpha != 1.0:
        for sidx, vec in enumerate(per_sample_turn_adv_by_turn):
            if not vec:
                continue
            per_sample_turn_adv_by_turn[sidx] = [float(v) * turn_reward_alpha for v in vec]

    # Record per-turn sign counts before post_group_norm.
    for sidx, vec in enumerate(per_sample_turn_adv_by_turn):
        if not vec:
            continue
        sample = samples[sidx]
        if not isinstance(sample.metadata, dict):
            sample.metadata = {}
        pos_cnt = int(sum(1 for v in vec if float(v) > 0.0))
        neg_cnt = int(sum(1 for v in vec if float(v) < 0.0))
        zero_cnt = int(len(vec) - pos_cnt - neg_cnt)
        sample.metadata["search_r1_positive_turn_count"] = pos_cnt
        sample.metadata["search_r1_negative_turn_count"] = neg_cnt
        sample.metadata["search_r1_zero_turn_count"] = zero_cnt
        sample.metadata["search_r1_turn_count_for_value"] = int(len(vec))
        sample.metadata["search_r1_first_action_adv"] = float(vec[0])
        sample.metadata["search_r1_last_action_adv"] = float(vec[-1])

    # Post group norm: subtract group mean over all turn advantages from all
    # rollouts of the same prompt, applied after turn-level scaling.
    if turn_adv_post_group_norm:
        group_to_indices: dict[int, list[int]] = {}
        for sidx, vec in enumerate(per_sample_turn_adv_by_turn):
            if not vec:
                continue
            group_idx = getattr(samples[sidx], "group_index", None)
            if group_idx is None:
                continue
            group_to_indices.setdefault(int(group_idx), []).append(sidx)

        for _, idxs in group_to_indices.items():
            if not idxs:
                continue
            all_vals = [float(v) for i in idxs for v in (per_sample_turn_adv_by_turn[i] or [])]
            if not all_vals:
                continue
            group_mean = sum(all_vals) / len(all_vals)
            variance = sum((v - group_mean) ** 2 for v in all_vals) / len(all_vals)
            group_std = math.sqrt(variance)
            for i in idxs:
                vec = per_sample_turn_adv_by_turn[i]
                if not vec:
                    continue
                per_sample_turn_adv_by_turn[i] = [
                    (float(v) - group_mean) / (group_std + 1e-6) for v in vec
                ]

    # Broadcast per-turn advantages to response tokens.
    # Only broadcast tool-calling turns (chunks 0..N-1); skip the final answer-only
    # tail chunk so its tokens receive zero turn advantage.
    for sidx, meta in enumerate(per_sample_meta):
        if meta is None:
            continue
        turn_adv_by_turn = per_sample_turn_adv_by_turn[sidx]
        if not turn_adv_by_turn:
            continue
        sample = samples[sidx]
        resp_len = sample.response_length
        if resp_len <= 0:
            continue
        chunk_ranges = meta["chunk_tok_ranges"]
        # `chunk_ranges` includes the final answer-only tail chunk; exclude it.
        n_turns = min(max(0, len(chunk_ranges) - 1), len(turn_adv_by_turn))
        for turn_k in range(n_turns):
            tok_start, tok_end = chunk_ranges[turn_k]
            tok_end_clamped = min(tok_end, resp_len)
            for pos in range(tok_start, tok_end_clamped):
                sample.turn_advantages[pos] = float(turn_adv_by_turn[turn_k])



async def _score_and_store_turn_values(args, sample) -> None:
    """Score V(S_k) for each prefix of a multi-turn sample and cache results in metadata.

    Called from reward_func so prefix scores can be cached early and reused by
    _compute_and_store_turn_advantages without extra teacher calls.

    Stores:
      metadata["search_r1_turn_values"]  — list[float] of length n_turns+1
      metadata["search_r1_delta_v_first"] — V(S_1) - V(S_0)
      metadata["search_r1_delta_v_last"]  — V(S_n) - V(S_{n-1})
      (plus the existing v_mean / v_s0 / v_sn / v_gain / abs_delta stats)

    _compute_and_store_turn_advantages will read the cached values and skip re-scoring.
    """
    if not getattr(args, "search_r1_use_turn_reward", False):
        return
    turn_reward_alpha = abs(float(getattr(args, "search_r1_turn_reward_alpha", 0.0)))
    if turn_reward_alpha <= 0.0:
        return

    gt_field = str(getattr(args, "search_r1_turn_reward_gt_field", "ground_truth"))
    temperature = float(getattr(args, "rollout_temperature", 1.0))
    max_context = int(getattr(args, "rollout_max_context_len", 131072))

    response = sample.response if isinstance(sample.response, str) else str(sample.response)
    chunks = _split_turn_chunks_opd(response)
    if len(chunks) <= 1:
        return  # single-turn: no prefix scoring needed

    gt_text = _extract_reference_gt_text(sample, gt_field)
    if not gt_text:
        return

    teacher_urls = _resolve_teacher_urls(args)
    if not teacher_urls:
        return

    tokenizer = _get_cached_tokenizer(_resolve_teacher_tokenizer_path(args))
    gold_text = f"<answer>{gt_text}</answer>"
    gold_ids: list[int] = tokenizer(gold_text, add_special_tokens=False)["input_ids"]
    if not gold_ids:
        return

    if not isinstance(sample.metadata, dict):
        sample.metadata = {}
    rendered_prompt: str = sample.metadata.get("rendered_prompt") or _serialize_prompt(sample.prompt)

    n_turns = len(chunks)
    n_gold = len(gold_ids)
    max_prefix_toks = max(0, max_context - n_gold - 16)

    # Build all prefixes S_0 .. S_n.
    requests: list[tuple[list[int], list[int]]] = []
    cur = rendered_prompt
    prefixes = [rendered_prompt]
    for chunk in chunks:
        cur = cur + chunk
        prefixes.append(cur)
    for prefix_text in prefixes:
        prefix_clean = _strip_answer_tail(prefix_text, rendered_prompt)
        p_ids: list[int] = tokenizer(prefix_clean, add_special_tokens=False)["input_ids"]
        if len(p_ids) > max_prefix_toks:
            p_ids = p_ids[-max_prefix_toks:]
        requests.append((p_ids, gold_ids))

    try:
        values: list[float] = await _batch_score_prefixes(teacher_urls, requests, temperature)
    except Exception as exc:
        print(f"[TurnValue] prefix scoring failed in reward_func: {exc}")
        return

    # Cache raw values so _compute_and_store_turn_advantages can skip re-scoring.
    sample.metadata["search_r1_turn_values"] = values

    # Write boundary delta_v metrics (available to log_rollout).
    sample.metadata["search_r1_turn_value_mean"] = float(sum(values) / len(values))
    sample.metadata["search_r1_turn_value_s0"] = float(values[0])
    sample.metadata["search_r1_turn_value_sn"] = float(values[n_turns - 1])
    sample.metadata["search_r1_v_gain_sn_s0"] = float(values[n_turns - 1] - values[0])
    sample.metadata["search_r1_delta_v_first"] = float(values[1] - values[0])
    sample.metadata["search_r1_delta_v_last"] = (
        float(values[n_turns - 1] - values[n_turns - 2]) if n_turns >= 2 else
        float(values[1] - values[0])
    )
    raw_turn_deltas = [float(values[k + 1] - values[k]) for k in range(max(0, n_turns - 1))]
    abs_deltas = [abs(v) for v in raw_turn_deltas]
    if abs_deltas:
        import numpy as _np
        sample.metadata["search_r1_delta_v_abs_mean"] = float(_np.mean(abs_deltas))
        sample.metadata["search_r1_delta_v_abs_p90"] = float(_np.percentile(_np.asarray(abs_deltas), 90))
    sample.metadata["search_r1_turn_count_for_value"] = int(len(raw_turn_deltas))
    sample.metadata["search_r1_turn_value_mean_valid"] = 1


async def reward_func(args, sample, **kwargs):
    """Call the teacher sglang server to obtain token-level log-probs.

    Mirrors examples.on_policy_distillation.on_policy_distillation.reward_func
    so that post_process_rewards can extract teacher_log_probs for the OPD KL loss.

    Teacher prompt branches are preserved (ref_gt / hint / source_docs), but requests
    are sent with `input_ids` so the response span always reuses the exact student
    response token IDs. This avoids text re-tokenization drift on long responses.
    """
    use_ref_gt = getattr(args, "opd_teacher_use_reference_ground_truth", False)
    inject_source_docs = getattr(args, "search_r1_inject_source_docs", False)
    # Keep teacher logprob temperature consistent with rollout-side logprob computation.
    # Otherwise, even identical models can show systematic logprob gaps.
    teacher_logprob_temperature = float(getattr(args, "rollout_temperature", 1.0))
    # Request teacher top-k distributions when forward KL is selected.
    top_logprobs_num = (
        int(getattr(args, "opd_forward_kl_top_k", 10))
        if getattr(args, "opd_kl_type", "reverse") == "forward"
        else 0
    )

    # Build source docs block once (empty string if disabled or unavailable).
    source_docs_block = ""
    if inject_source_docs:
        meta = getattr(sample, "metadata", None) or {}
        source_docs_block = _format_source_docs_block(meta.get("source_docs"))

    response_len = int(getattr(sample, "response_length", 0))
    if not isinstance(getattr(sample, "tokens", None), list):
        raise ValueError(f"sample.tokens must be list[int], got {type(getattr(sample, 'tokens', None))}.")
    if response_len < 0 or response_len > len(sample.tokens):
        raise ValueError(
            f"Invalid response_length={response_len} for tokens_len={len(sample.tokens)} in reward_func."
        )
    response_ids = [int(t) for t in sample.tokens[-response_len:]] if response_len > 0 else []

    teacher_prompt: str | None = None
    teacher_input_ids: list[int] | None = None  # set by the token-level path

    if use_ref_gt:
        # Reference-GT path stays text-based (no mismatch reported here).
        teacher_prompt = _build_teacher_prompt_with_reference(args, sample)
        if source_docs_block:
            teacher_prompt = _inject_source_docs_into_teacher_text(teacher_prompt, source_docs_block)
    else:
        # Token-level injection for hint and/or source_docs.
        # Builds teacher_input_ids by inserting hint/docs BEFORE the last
        # <|im_start|>assistant\n in the student prompt tokens, then appending
        # sample.tokens[-response_len:] verbatim.  This guarantees exact alignment
        # with student_resp_ids without any BPE boundary re-tokenisation.
        hint: str | None = None
        if getattr(args, "search_r1_use_hint", False):
            meta = getattr(sample, "metadata", None) or {}
            hint_val = meta.get("hint") if isinstance(meta, dict) else None
            if hint_val and isinstance(hint_val, str) and hint_val.strip():
                hint = hint_val

        if hint or source_docs_block:
            teacher_input_ids = _build_teacher_input_ids_hint_token_level(
                args, sample, hint=hint, source_docs_block=source_docs_block
            )

    if teacher_input_ids is not None:
        # Token-level path: already built; response alignment is guaranteed.
        pass
    elif teacher_prompt is None:
        teacher_input_ids = [int(t) for t in sample.tokens]
    else:
        teacher_prompt_ids = _encode_teacher_prompt_ids(args, teacher_prompt)
        teacher_input_ids = teacher_prompt_ids + response_ids

    payload = {
        "input_ids": teacher_input_ids,
        "sampling_params": {
            "temperature": teacher_logprob_temperature,
            "max_new_tokens": 0,
            "skip_special_tokens": False,
        },
        "return_logprob": True,
        "top_logprobs_num": top_logprobs_num,
        "logprob_start_len": 0,
    }

    # Build a pool of teacher endpoints for simple load-balancing / failover.
    # Supports:
    #   1) Comma-separated list: "--rm-url http://a:13149/generate,http://b:13149/generate"
    #   2) Single URL: "--rm-url http://host:13149/generate" (we will also try PORT+1).
    teacher_urls = _resolve_teacher_urls(args)

    if not teacher_urls:
        raise ValueError("reward_func requires args.rm_url to be a non-empty string.")

    _maybe_debug_prompts(args, sample, payload)

    # Retry up to 5 times with randomized starting endpoint to avoid hotspotting.
    start_idx = random.randrange(len(teacher_urls))
    for attempt in range(5):
        url = teacher_urls[(start_idx + attempt) % len(teacher_urls)]
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload) as resp:
                    resp.raise_for_status()
                    reward = await resp.json()
                    # Make eval/rollout reward_key extraction robust:
                    # attach search_agent-style reward fields.
                    if isinstance(reward, dict):
                        reward_components = _compute_search_agent_style_reward_components(args, sample)
                        reward["raw_reward"] = float(reward_components["outcome_reward"])
                        reward["format_reward"] = float(reward_components["format_reward"])
                        reward["success_tool_bonus"] = float(reward_components["success_tool_bonus"])
                        reward["reward"] = float(reward_components["total_reward"])
                    # Cache V(S_k) prefix values early so post_process_rewards can
                    # reuse them and avoid another teacher scoring round.
                    try:
                        await _score_and_store_turn_values(args, sample)
                    except Exception as _tv_exc:
                        print(f"[TurnValue] _score_and_store_turn_values failed: {_tv_exc}")
                    return reward
        except (aiohttp.ServerDisconnectedError, aiohttp.ClientConnectionError):
            if attempt == 4:
                raise
            await asyncio.sleep(2 ** attempt)


def post_process_rewards(args, samples: list[Sample], **kwargs):
    """Extract teacher log-probs (for OPD KL) and compute training rewards.

    Steps:
    1. Extract per-token log-probs from the teacher server response.
    2. Trim to the response portion and store in sample.teacher_log_probs.
    3. Compute reward components with the same logic as search_agent.reward_func.
    4. Apply the same reward normalization logic as rollout._post_process_rewards.

    Returns:
        (raw_rewards, rewards_for_training) tuple expected by the slime reward interface.
    """
    # Read the raw reward dicts (full sglang response) for teacher logprob extraction.
    # Do NOT use get_reward_value() here — that returns a scalar and loses the logprob payload.
    raw_reward_payloads = [sample.reward for sample in samples]
    response_lengths = [sample.response_length for sample in samples]

    teacher_log_probs_full: list[list[float]] = []
    for reward in raw_reward_payloads:
        logps = _extract_teacher_logp(reward) if isinstance(reward, dict) else []
        teacher_log_probs_full.append(logps)

    _maybe_debug_teacher_alignment(samples, raw_reward_payloads, teacher_log_probs_full)

    teacher_log_probs: list[torch.Tensor] = []
    teacher_start_indices: list[int] = []
    for i, (sample, reward, t_lp_full, resp_len) in enumerate(
        zip(samples, raw_reward_payloads, teacher_log_probs_full, response_lengths, strict=False)
    ):
        if resp_len == 0:
            teacher_log_probs.append(torch.empty((0,), dtype=torch.float32))
            teacher_start_indices.append(0)
            continue

        if not isinstance(getattr(sample, "tokens", None), list) or len(sample.tokens) < resp_len:
            raise ValueError(
                f"Sample {i} has invalid token alignment inputs: tokens_len="
                f"{len(sample.tokens) if isinstance(getattr(sample, 'tokens', None), list) else -1}, "
                f"response_length={resp_len}."
            )

        teacher_ids_full = _extract_teacher_token_ids(reward) if isinstance(reward, dict) else []
        if len(teacher_ids_full) != len(t_lp_full):
            raise ValueError(
                f"Teacher token/logprob length mismatch at sample {i}: "
                f"teacher_ids_len={len(teacher_ids_full)}, teacher_logprob_len={len(t_lp_full)}."
            )

        student_resp_ids = [int(t) for t in sample.tokens[-resp_len:]]
        first_none = _first_teacher_logprob_is_none(reward)
        candidate_start_indices = [1, 0] if first_none is not False else [0, 1]

        aligned: tuple[int, torch.Tensor] | None = None
        for start_idx in candidate_start_indices:
            lp_seq = t_lp_full[start_idx:]
            id_seq = teacher_ids_full[start_idx:]
            if len(lp_seq) < resp_len or len(id_seq) < resp_len:
                continue
            id_tail = id_seq[-resp_len:]
            if id_tail != student_resp_ids:
                continue
            aligned = (start_idx, torch.tensor(lp_seq[-resp_len:], dtype=torch.float32))
            break

        if aligned is None:
            n = min(len(teacher_ids_full), resp_len)
            teacher_tail = teacher_ids_full[-n:] if n > 0 else []
            student_tail = student_resp_ids[-n:] if n > 0 else []
            matched = sum(int(a == b) for a, b in zip(teacher_tail, student_tail, strict=False))
            raise ValueError(
                f"Teacher/student token mismatch at sample {i}: "
                f"resp_len={resp_len}, teacher_len={len(teacher_ids_full)}, "
                f"first_teacher_lp_none={first_none}, tail_match={matched}/{n}. "
                "Refusing to train to avoid OPD token misalignment."
            )

        start_idx, t_lp = aligned
        if t_lp.numel() != resp_len:
            raise ValueError(
                f"teacher_log_probs length mismatch at sample {i}: got={t_lp.numel()}, expected={resp_len}."
            )
        teacher_start_indices.append(start_idx)
        teacher_log_probs.append(t_lp)

    for sample, t_lp in zip(samples, teacher_log_probs, strict=False):
        sample.teacher_log_probs = t_lp

    # Extract teacher top-k distributions for forward KL (only when requested).
    if getattr(args, "opd_kl_type", "reverse") == "forward":
        for i, (sample, reward, resp_len, start_idx) in enumerate(
            zip(samples, raw_reward_payloads, response_lengths, teacher_start_indices, strict=False)
        ):
            if not isinstance(reward, dict):
                continue
            topk_ids_full, topk_lp_full = _extract_teacher_topk(reward)
            topk_ids_full = topk_ids_full[start_idx:]
            topk_lp_full = topk_lp_full[start_idx:]
            if resp_len > 0:
                if topk_ids_full.shape[0] < resp_len or topk_lp_full.shape[0] < resp_len:
                    raise ValueError(
                        f"Teacher top-k length mismatch at sample {i}: "
                        f"topk_ids_len={topk_ids_full.shape[0]}, "
                        f"topk_logprobs_len={topk_lp_full.shape[0]}, expected={resp_len}."
                    )
                topk_ids = topk_ids_full[-resp_len:]
                topk_lp = topk_lp_full[-resp_len:]
                if topk_ids.shape[0] != resp_len or topk_lp.shape[0] != resp_len:
                    raise ValueError(
                        f"Teacher top-k response alignment mismatch at sample {i}: "
                        f"topk_ids_len={topk_ids.shape[0]}, topk_logprobs_len={topk_lp.shape[0]}, "
                        f"expected={resp_len}."
                    )
            else:
                topk_ids = np.empty((0, 0), dtype=np.int32)
                topk_lp = np.empty((0, 0), dtype=np.float32)
            sample.teacher_topk_ids = np.ascontiguousarray(topk_ids)
            sample.teacher_topk_logprobs = np.ascontiguousarray(topk_lp)

    # Compute reward components using exactly the same logic as search_agent.reward_func.
    reward_components_list: list[dict[str, Any]] = []
    for sample in samples:
        reward_components = _compute_search_agent_style_reward_components(args, sample)
        reward_components_list.append(reward_components)
        _write_search_agent_style_reward_metadata(sample, reward_components)

    outcome_rewards = [float(x["outcome_reward"]) for x in reward_components_list]
    raw_rewards = [float(x["total_reward"]) for x in reward_components_list]

    # Compute GRPO advantages first so they can be passed to turn-level credit assignment.
    # This must happen before _compute_and_store_turn_advantages.
    if args.advantage_estimator in ["grpo", "gspo", "reinforce_plus_plus_baseline"] and args.rewards_normalization:
        rewards_t = torch.tensor(raw_rewards, dtype=torch.float)
        if rewards_t.shape[-1] == args.n_samples_per_prompt * args.rollout_batch_size:
            rewards_t = rewards_t.reshape(-1, args.n_samples_per_prompt)
        else:
            # When sample counts are not equal in each group.
            rewards_t = rewards_t.view(-1, rewards_t.shape[-1])
        mean = rewards_t.mean(dim=-1, keepdim=True)
        rewards_t = rewards_t - mean
        std = rewards_t.std(dim=-1, keepdim=True)
        zero_std_mask = std <= 1e-12

        if args.advantage_estimator in ["grpo", "gspo"] and args.grpo_std_normalization:
            rewards_t = rewards_t / (std + 1e-6)
        rewards_t = torch.where(zero_std_mask, torch.zeros_like(rewards_t), rewards_t)

        grpo_advantages = rewards_t.flatten().tolist()
        rewards_for_training = grpo_advantages
    else:
        grpo_advantages = raw_rewards[:]
        rewards_for_training = raw_rewards

    # Turn-level reward (optional): when enabled with positive alpha, this can override
    # GRPO scalar advantages for multi-turn samples in loss.py.
    # grpo_advantages are passed so turn-level assignment can use rollout-level A_g when needed.
    turn_reward_alpha = abs(float(getattr(args, "search_r1_turn_reward_alpha", 0.0)))
    if getattr(args, "search_r1_use_turn_reward", False) and turn_reward_alpha > 0.0:
        try:
            _compute_and_store_turn_advantages(
                args, samples, outcome_rewards, grpo_advantages=grpo_advantages
            )
        except Exception as _tr_exc:
            print(f"[TurnReward] _compute_and_store_turn_advantages failed, skipping: {_tr_exc}")

    return raw_rewards, rewards_for_training
