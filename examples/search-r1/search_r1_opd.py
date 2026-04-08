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
import os
import re
from typing import Any

import aiohttp
import torch
from urllib.parse import urlparse, urlunparse

from qa_em_format import compute_score_em, em_check

from slime.utils.types import Sample

from generate_with_search_qwen3 import SEARCH_R1_CONFIGS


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


def _build_solution_str(sample: Sample) -> str:
    """Build a text solution string compatible with Search-R1 scorer."""
    prompt_str = _serialize_prompt(sample.prompt)
    response = sample.response if isinstance(sample.response, str) else str(sample.response)

    if response.startswith("<|im_start|>assistant"):
        return prompt_str + response
    return f"{prompt_str}<|im_start|>assistant\n{response}"


def _is_zero_advantage_sample(sample: Sample) -> bool:
    if hasattr(sample, "metadata") and isinstance(sample.metadata, dict):
        if "zero_advantage" in sample.metadata:
            return bool(sample.metadata["zero_advantage"])
        finish_reason = sample.metadata.get("finish_reason")
        exceeded_limit = sample.metadata.get("exceeded_search_step_limit", False)
        return finish_reason == "turns" or exceeded_limit
    return False


def _compute_logged_outcome_reward(args, sample: Sample, solution_str: str, ground_truth: dict[str, Any]) -> float:
    """Compute the unweighted EM-style outcome reward used for logging/eval."""
    em_full_score = compute_score_em(
        solution_str=solution_str,
        ground_truth=ground_truth,
    )
    if em_full_score >= 1.0:
        outcome_reward = 1.0
    else:
        answer_matches = list(re.finditer(r"<answer>(.*?)</answer>", solution_str, re.DOTALL))
        if answer_matches:
            answer = answer_matches[-1].group(1).strip()
            outcome_reward = 1.0 if em_check(answer, ground_truth["target"]) else 0.0
        else:
            outcome_reward = 0.0

    zero_adv = _is_zero_advantage_sample(sample)
    if zero_adv and getattr(args, "search_r1_zero_advantage_return_zero", True):
        return 0.0
    return float(outcome_reward)


def _count_tool_turns(sample: Sample) -> int:
    """Count tool turns using metadata first, then response-level fallbacks."""
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}

    if "num_tool_turns" in metadata:
        return int(metadata["num_tool_turns"])

    tool_call_count_from_fields = (
        int(metadata.get("tool_call_count_browser.search", 0))
        + int(metadata.get("tool_call_count_browser.open", 0))
        + int(metadata.get("tool_call_count_browser.find", 0))
        + int(metadata.get("tool_call_count_other", 0))
    )
    if tool_call_count_from_fields > 0:
        return tool_call_count_from_fields

    if "num_search_turns" in metadata:
        return int(metadata["num_search_turns"])

    response = sample.response if isinstance(sample.response, str) else str(sample.response)
    tool_call_blocks = len(re.findall(r"<tool_call>.*?</tool_call>", response, re.DOTALL))
    if tool_call_blocks > 0:
        return tool_call_blocks

    return response.count("<search>")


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
    response = sample.response if isinstance(sample.response, str) else str(sample.response)
    if response.startswith("<|im_start|>assistant"):
        return f"{prompt_with_hint}{response}"
    return f"{prompt_with_hint}\n{assistant_marker}{response}"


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

    response = sample.response if isinstance(sample.response, str) else str(sample.response)
    assistant_marker = "<|im_start|>assistant\n"

    # If the rendered prompt already ends with generation marker, append response directly.
    if isinstance(prompt_str, str) and prompt_str.endswith(assistant_marker):
        if response.startswith("<|im_start|>assistant"):
            return f"{prompt_str}{response}"
        return f"{prompt_str}{response}"

    # Otherwise, preserve legacy behavior with explicit assistant turn prefix.
    if response.startswith("<|im_start|>assistant"):
        return f"{prompt_str}\n{response}"
    return f"{prompt_str}\n{assistant_marker}{response}"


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


async def reward_func(args, sample, **kwargs):
    """Call the teacher sglang server to obtain token-level log-probs.

    Mirrors examples.on_policy_distillation.on_policy_distillation.reward_func
    so that post_process_rewards can extract teacher_log_probs for the OPD KL loss.

    Teacher input branches (first match wins):
      - use_ref_gt (--opd-teacher-use-reference-ground-truth): teacher sees ref GT; if
        sample.metadata has 'hint', hint is also injected so teacher sees both ref GT and hint (coexist).
      - else + search_r1_use_hint + hint in sample.metadata: teacher sees (prompt + hint + response).
      - else: teacher sees same token sequence as student (input_ids).

    When --search-r1-inject-source-docs is set, source doc titles from
    sample.metadata["source_docs"] are additionally injected into the teacher prompt
    (before the last assistant marker) in all text-based branches. For the input_ids
    fallback branch the prompt is converted to text first so injection is possible;
    response log-prob alignment is preserved because we always take the last
    response_length log-probs from the teacher.
    """
    use_ref_gt = getattr(args, "opd_teacher_use_reference_ground_truth", False)
    inject_source_docs = getattr(args, "search_r1_inject_source_docs", False)
    # Keep teacher logprob temperature consistent with rollout-side logprob computation.
    # Otherwise, even identical models can show systematic logprob gaps.
    teacher_logprob_temperature = float(getattr(args, "rollout_temperature", 1.0))

    # Build source docs block once (empty string if disabled or unavailable).
    source_docs_block = ""
    if inject_source_docs:
        meta = getattr(sample, "metadata", None) or {}
        source_docs_block = _format_source_docs_block(meta.get("source_docs"))

    if use_ref_gt:
        teacher_text = _build_teacher_text_with_reference(args, sample)
        if source_docs_block:
            teacher_text = _inject_source_docs_into_teacher_text(teacher_text, source_docs_block)
        payload = {
            "text": teacher_text,
            "sampling_params": {
                "temperature": teacher_logprob_temperature,
                "max_new_tokens": 0,
                "skip_special_tokens": False,
            },
            "return_logprob": True,
            "top_logprobs_num": 0,
            "logprob_start_len": 0,
        }
    else:
        # When --search-r1-use-hint is set, send (prompt_with_hint | response) as text so
        # the teacher sees the hint; post_process_rewards takes the last response_length
        # log-probs so response tokens stay aligned with student for OPD loss.
        if getattr(args, "search_r1_use_hint", False):
            # Inject source_docs into the base rendered_prompt first, so the final order is:
            # prompt → source_docs → hint → assistant
            if source_docs_block:
                meta = getattr(sample, "metadata", None) or {}
                base_rendered = meta.get("rendered_prompt")
                if isinstance(base_rendered, str) and base_rendered:
                    rendered_with_docs = _inject_source_docs_into_teacher_text(
                        base_rendered, source_docs_block
                    )
                else:
                    rendered_with_docs = None
                teacher_text_with_hint = _build_teacher_text_with_hint(sample, rendered_prompt_override=rendered_with_docs)
            else:
                teacher_text_with_hint = _build_teacher_text_with_hint(sample)
        else:
            teacher_text_with_hint = None
        if teacher_text_with_hint is not None:
            payload = {
                "text": teacher_text_with_hint,
                "sampling_params": {
                    "temperature": teacher_logprob_temperature,
                    "max_new_tokens": 0,
                    "skip_special_tokens": False,
                },
                "return_logprob": True,
                "top_logprobs_num": 0,
                "logprob_start_len": 0,
            }
        elif source_docs_block:
            # Fallback branch normally uses input_ids; convert to text so we can inject
            # source docs. Response alignment is preserved: we take the last response_length
            # log-probs from the teacher regardless of prompt length.
            meta = getattr(sample, "metadata", None) or {}
            rendered_prompt = meta.get("rendered_prompt")
            if isinstance(rendered_prompt, str) and rendered_prompt:
                base_prompt_str = rendered_prompt
            else:
                base_prompt_str = _serialize_prompt(sample.prompt)
            response = sample.response if isinstance(sample.response, str) else str(sample.response)
            assistant_marker = "<|im_start|>assistant\n"
            if not response.startswith(assistant_marker):
                response = f"{assistant_marker}{response}"
            teacher_text = _inject_source_docs_into_teacher_text(
                f"{base_prompt_str}{response}", source_docs_block
            )
            payload = {
                "text": teacher_text,
                "sampling_params": {
                    "temperature": teacher_logprob_temperature,
                    "max_new_tokens": 0,
                    "skip_special_tokens": False,
                },
                "return_logprob": True,
                "top_logprobs_num": 0,
                "logprob_start_len": 0,
            }
        else:
            payload = {
                "input_ids": sample.tokens,
                "sampling_params": {
                    "temperature": teacher_logprob_temperature,
                    "max_new_tokens": 0,
                    "skip_special_tokens": False,
                },
                "return_logprob": True,
                "top_logprobs_num": 0,
                "logprob_start_len": 0,
            }

    # Build a pool of teacher endpoints for simple load-balancing / failover.
    # Supports:
    #   1) Comma-separated list: "--rm-url http://a:13149/generate,http://b:13149/generate"
    #   2) Single URL: "--rm-url http://host:13149/generate" (we will also try PORT+1).
    base_rm_url = getattr(args, "rm_url", None)
    teacher_urls: list[str] = []
    if isinstance(base_rm_url, str):
        # Case 1: user provided multiple endpoints as a comma-separated list.
        if "," in base_rm_url:
            teacher_urls = [u.strip() for u in base_rm_url.split(",") if u.strip()]
        else:
            teacher_urls.append(base_rm_url)
            # Case 2: single URL → also try PORT+1 by convention.
            try:
                parsed = urlparse(base_rm_url)
                if parsed.scheme in {"http", "https"} and parsed.hostname and parsed.port is not None:
                    port_plus_one = parsed.port + 1
                    parsed_plus_one = parsed._replace(netloc=f"{parsed.hostname}:{port_plus_one}")
                    url_plus_one = urlunparse(parsed_plus_one)
                    # Avoid duplicates in case rm_url was already pointing to the +1 port.
                    if url_plus_one not in teacher_urls:
                        teacher_urls.append(url_plus_one)
            except Exception:
                # Fallback: just use the original rm_url.
                pass

    if not teacher_urls:
        raise ValueError("reward_func requires args.rm_url to be a non-empty string.")

    _maybe_debug_prompts(args, sample, payload)

    # Retry up to 5 times, alternating endpoints (round-robin + failover).
    for attempt in range(5):
        url = teacher_urls[attempt % len(teacher_urls)]
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload) as resp:
                    resp.raise_for_status()
                    reward = await resp.json()
                    # Make eval/rollout reward_key extraction robust:
                    # attach unweighted Search-R1 outcome as `raw_reward`.
                    if isinstance(reward, dict):
                        solution_str = _build_solution_str(sample)
                        ground_truth = sample.label["ground_truth"]
                        outcome = _compute_logged_outcome_reward(args, sample, solution_str, ground_truth)
                        reward["raw_reward"] = outcome
                        # Also expose as "reward" so --reward-key reward works for rollout-time
                        # metrics (e.g. _compute_zero_std_metrics). post_process_rewards will
                        # compute the actual training reward and overwrite sample.reward later.
                        reward["reward"] = outcome
                    return reward
        except (aiohttp.ServerDisconnectedError, aiohttp.ClientConnectionError):
            if attempt == 4:
                raise
            await asyncio.sleep(2 ** attempt)


def post_process_rewards(args, samples: list[Sample], **kwargs):
    """Extract teacher log-probs (for OPD KL) and compute Search-R1 task reward.

    Steps:
    1. Extract per-token log-probs from the teacher server response.
    2. Trim to the response portion and store in sample.teacher_log_probs.
    3. Compute EM score for each sample as the scalar task reward.

    Returns:
        (rewards, rewards) tuple expected by the slime reward interface.
    """
    # Read the raw reward dicts (full sglang response) for teacher logprob extraction.
    # Do NOT use get_reward_value() here — that returns a scalar and loses the logprob payload.
    raw_rewards = [sample.reward for sample in samples]
    response_lengths = [sample.response_length for sample in samples]

    teacher_log_probs_full: list[list[float]] = []
    for reward in raw_rewards:
        logps = _extract_teacher_logp(reward) if isinstance(reward, dict) else []
        teacher_log_probs_full.append(logps)

    _maybe_debug_teacher_alignment(samples, raw_rewards, teacher_log_probs_full)

    # Extract and trim teacher log-probs (skip the first BOS token logprob at index 0)
    teacher_log_probs = [
        torch.tensor(t_lp[1:], dtype=torch.float32) for t_lp in teacher_log_probs_full
    ]
    teacher_log_probs = [
        t_lp[-resp_len:]
        for t_lp, resp_len in zip(teacher_log_probs, response_lengths, strict=False)
    ]

    for sample, t_lp in zip(samples, teacher_log_probs, strict=False):
        sample.teacher_log_probs = t_lp

    # Decompose reward into outcome (0/1 EM) and format components.
    # Training-time scaling for outcome reward is controlled via
    # `--search-r1-outcome-reward-coef`.
    outcome_coef = getattr(args, "search_r1_outcome_reward_coef", 1.0)
    # Format reward score is controlled via `--search-r1-format-score` and is
    # applied independently of `search_r1_outcome_reward_coef` so that format
    # shaping still works even when outcome reward is disabled (e.g. OPD only).
    format_score = getattr(args, "search_r1_format_score", SEARCH_R1_CONFIGS["format_score"])
    # Whether zero-advantage samples should receive zero reward (both outcome
    # and format) or be rewarded normally.
    zero_advantage_return_zero = getattr(args, "search_r1_zero_advantage_return_zero", True)

    outcome_rewards: list[float] = []
    combined_rewards: list[float] = []

    for sample in samples:
        solution_str = _build_solution_str(sample)
        ground_truth = sample.label["ground_truth"]
        logged_outcome = _compute_logged_outcome_reward(args, sample, solution_str, ground_truth)
        base_outcome = float(logged_outcome)
        outcome_rewards.append(logged_outcome)

        if not isinstance(sample.metadata, dict):
            sample.metadata = {}
        n_tool_turns = _count_tool_turns(sample)
        is_positive = base_outcome == 1.0
        sample.metadata["search_r1_raw_reward"] = float(base_outcome)
        sample.metadata["success_mask"] = is_positive
        sample.metadata["tool_calls/positive_tool_calling"] = n_tool_turns if is_positive else 0
        sample.metadata["tool_calls/negative_tool_calling"] = 0 if is_positive else n_tool_turns
        sample.metadata["tool_calls/positive_sample_count"] = 1 if is_positive else 0
        sample.metadata["tool_calls/negative_sample_count"] = 0 if is_positive else 1

        # Format reward: if the trajectory is not in the zero-advantage group,
        # any response that contains a closed <answer>...</answer> pair receives
        # `search_r1_format_score` as additional reward, regardless of answer
        # correctness. This makes format shaping work even when
        # `search_r1_outcome_reward_coef` is 0.0.
        has_formatted_answer = bool(
            re.search(r"<answer>(.*?)</answer>", solution_str, re.DOTALL)
        )
        zero_adv = _is_zero_advantage_sample(sample)
        # Format reward is explicitly linked to zero-advantage grouping:
        # only non-zero-advantage samples can get format reward.
        format_reward = format_score if ((not zero_adv) and has_formatted_answer) else 0.0
        sample.metadata["search_r1_format_reward"] = float(format_reward)

        # Combined reward used for training: outcome component scaled by
        # outcome_coef plus format component. Format reward is independent of
        # outcome_coef and remains active when outcome_coef is 0.0.
        if zero_adv and zero_advantage_return_zero:
            combined = 0.0
        else:
            combined = outcome_coef * base_outcome + format_reward

        sample.metadata["search_r1_combined_reward_pre_norm"] = float(combined)
        combined_rewards.append(combined)

    # Optional batch-level normalization of combined_reward (z-score: mean 0, std 1).
    # Controlled by --search-r1-normalize-combined-reward. Helps stabilize training
    # when outcome_coef and format_score scale vary.
    if getattr(args, "search_r1_normalize_combined_reward", True) and len(combined_rewards) > 0:
        arr = torch.tensor(combined_rewards, dtype=torch.float64)
        mean = arr.mean().item()
        std = arr.std().item()
        eps = 1e-8
        if std > eps:
            combined_rewards = [(x - mean) / (std + eps) for x in combined_rewards]
        # else: all same value, leave as-is to avoid div by zero

    # Return (raw_rewards, rewards_for_training):
    #   - raw_rewards: pure EM outcome (0/1) for logging
    #   - rewards_for_training: outcome reward scaled by
    #     `search_r1_outcome_reward_coef` (no additional format shaping).
    return outcome_rewards, combined_rewards
