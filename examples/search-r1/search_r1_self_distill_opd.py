"""Search-R1 self-distillation reward module with privileged teacher prompt.

Compared with `search_r1_opd.py`, this module allows teacher to use a different
conditioning prompt (privileged context, e.g. reference solution) while keeping
student action alignment by:
1) building teacher prompt text from sample prompt + reference solution,
2) tokenizing teacher prompt with teacher tokenizer,
3) appending student's response token ids,
4) querying teacher logprobs on this mixed sequence and slicing the response span.
"""

import asyncio
import json
import os
from typing import Any

import aiohttp
import torch
from transformers import AutoTokenizer

from qa_em_format import compute_score_em, em_check

from slime.utils.types import Sample


_TEACHER_TOKENIZER = None


def _extract_first_text(value: Any) -> str | None:
    if isinstance(value, str):
        v = value.strip()
        return v if v else None

    if isinstance(value, (list, tuple)):
        for item in value:
            out = _extract_first_text(item)
            if out:
                return out
        return None

    if isinstance(value, dict):
        for key in ["text", "value", "content", "solution", "rationale", "analysis", "cot", "answer"]:
            if key in value:
                out = _extract_first_text(value[key])
                if out:
                    return out
    return None


def _get_by_dotted_path(data: dict[str, Any], path: str) -> Any:
    cur: Any = data
    for seg in path.split("."):
        if not isinstance(cur, dict) or seg not in cur:
            return None
        cur = cur[seg]
    return cur


def _get_reference_paths() -> list[str]:
    raw = os.environ.get("SELF_DISTILL_REFERENCE_PATHS", "").strip()
    if raw:
        return [p.strip() for p in raw.split(",") if p.strip()]

    # Default candidate paths: direct keys + common nested ground_truth payloads.
    return [
        "reference_solution",
        "solution",
        "gold_solution",
        "teacher_solution",
        "rationale",
        "cot",
        "ground_truth.reference_solution",
        "ground_truth.solution",
        "ground_truth.gold_solution",
        "ground_truth.teacher_solution",
        "ground_truth.rationale",
        "ground_truth.cot",
        "ground_truth.explanation",
        "ground_truth.analysis",
    ]


def _maybe_parse_label_json(label: Any) -> Any:
    if isinstance(label, str):
        try:
            return json.loads(label)
        except json.JSONDecodeError:
            return label
    return label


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


def _build_solution_str(sample: Sample) -> str:
    prompt_str = _serialize_prompt(sample.prompt)
    response = sample.response if isinstance(sample.response, str) else str(sample.response)
    if response.startswith("<|im_start|>assistant"):
        return prompt_str + response
    return f"{prompt_str}<|im_start|>assistant\n{response}"


def _extract_reference_solution(sample: Sample) -> str | None:
    label = _maybe_parse_label_json(sample.label)
    if not isinstance(label, dict):
        return None

    # 1) User-configurable nested paths via SELF_DISTILL_REFERENCE_PATHS.
    for path in _get_reference_paths():
        val = _get_by_dotted_path(label, path)
        out = _extract_first_text(val)
        if out:
            return out

    # 2) Last-resort heuristic: scan dict keys containing "solution"/"rationale"/"analysis"/"cot".
    for k, v in label.items():
        if isinstance(k, str) and any(t in k.lower() for t in ["solution", "rationale", "analysis", "cot"]):
            out = _extract_first_text(v)
            if out:
                return out
    gt = label.get("ground_truth")
    if isinstance(gt, dict):
        for k, v in gt.items():
            if isinstance(k, str) and any(t in k.lower() for t in ["solution", "rationale", "analysis", "cot"]):
                out = _extract_first_text(v)
                if out:
                    return out
    return None


def _inject_teacher_context(student_prompt: str, reference_solution: str) -> str:
    hint = (
        "\nHere is a reference solution:\n"
        f"{reference_solution}\n"
        "After understanding the reference solution, please try to solve this problem "
        "using your own approach below:\n"
    )

    # Keep assistant generation anchor stable for chat-template prompts.
    marker = "<|im_start|>assistant"
    idx = student_prompt.rfind(marker)
    if idx != -1:
        return student_prompt[:idx] + hint + student_prompt[idx:]

    # Fallback for plain QA prompts.
    ans_marker = "Answer:"
    idx = student_prompt.rfind(ans_marker)
    if idx != -1:
        return student_prompt[:idx] + hint + student_prompt[idx:]

    return student_prompt + hint + "\nAnswer:\n"


def _get_teacher_tokenizer():
    global _TEACHER_TOKENIZER
    if _TEACHER_TOKENIZER is not None:
        return _TEACHER_TOKENIZER

    tok_path = os.environ.get("SELF_DISTILL_TEACHER_TOKENIZER")
    if not tok_path:
        raise ValueError(
            "SELF_DISTILL_TEACHER_TOKENIZER is not set. "
            "Set it to the teacher tokenizer/model path for privileged self-distill OPD."
        )
    _TEACHER_TOKENIZER = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
    return _TEACHER_TOKENIZER


def _build_teacher_input_ids(sample: Sample) -> list[int]:
    if sample.response_length <= 0:
        return sample.tokens

    response_ids = sample.tokens[-sample.response_length :]
    student_prompt_text = _serialize_prompt(sample.prompt)
    reference = _extract_reference_solution(sample)

    if not reference:
        # No privileged field available; fallback to vanilla OPD behavior.
        # Optional strict mode: require reference field and fail fast.
        if os.environ.get("SELF_DISTILL_REQUIRE_REFERENCE", "0") == "1":
            raise ValueError(
                "Privileged self-distill requires reference solution, but none was found in sample.label. "
                "Set SELF_DISTILL_REFERENCE_PATHS to your field path(s), e.g. "
                "'ground_truth.solution,reference_solution'."
            )
        return sample.tokens

    teacher_prompt_text = _inject_teacher_context(student_prompt_text, reference)
    tok = _get_teacher_tokenizer()
    teacher_prompt_ids = tok(teacher_prompt_text, add_special_tokens=False)["input_ids"]
    return teacher_prompt_ids + response_ids


def _extract_teacher_logp(reward: dict) -> list[float]:
    items = reward.get("meta_info", {}).get("input_token_logprobs", [])
    logps: list[float] = []
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        lp = item[0]
        logps.append(0.0 if lp is None else float(lp))
    return logps


async def reward_func(args, sample, **kwargs):
    teacher_input_ids = _build_teacher_input_ids(sample)
    payload = {
        "input_ids": teacher_input_ids,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": 0,
            "skip_special_tokens": False,
        },
        "return_logprob": True,
        "top_logprobs_num": 0,
        "logprob_start_len": 0,
    }
    for attempt in range(5):
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(args.rm_url, json=payload) as resp:
                    resp.raise_for_status()
                    return await resp.json()
        except (aiohttp.ServerDisconnectedError, aiohttp.ClientConnectionError):
            if attempt == 4:
                raise
            await asyncio.sleep(2**attempt)


def post_process_rewards(args, samples: list[Sample], **kwargs):
    raw_rewards = [sample.get_reward_value(args) for sample in samples]
    response_lengths = [sample.response_length for sample in samples]

    teacher_log_probs_full: list[list[float]] = []
    for reward in raw_rewards:
        teacher_log_probs_full.append(_extract_teacher_logp(reward))

    # Skip BOS (index 0), then take the response tail so OPD aligns with student actions.
    teacher_log_probs = [torch.tensor(t_lp[1:], dtype=torch.float32) for t_lp in teacher_log_probs_full]
    teacher_log_probs = [t_lp[-resp_len:] for t_lp, resp_len in zip(teacher_log_probs, response_lengths, strict=False)]

    for sample, t_lp in zip(samples, teacher_log_probs, strict=False):
        sample.teacher_log_probs = t_lp

    outcome_coef = getattr(args, "search_r1_outcome_reward_coef", 1.0)
    outcome_rewards: list[float] = []
    combined_rewards: list[float] = []

    for sample in samples:
        solution_str = _build_solution_str(sample)
        ground_truth = sample.label["ground_truth"]
        em_full_score = compute_score_em(solution_str=solution_str, ground_truth=ground_truth)

        if em_full_score >= 1.0:
            outcome_reward = 1.0
        else:
            import re

            answer_matches = list(re.finditer(r"<answer>(.*?)</answer>", solution_str, re.DOTALL))
            if answer_matches:
                answer = answer_matches[-1].group(1).strip()
                outcome_reward = 1.0 if em_check(answer, ground_truth["target"]) else 0.0
            else:
                outcome_reward = 0.0

        zero_adv = False
        if hasattr(sample, "metadata") and isinstance(sample.metadata, dict):
            if "zero_advantage" in sample.metadata:
                zero_adv = bool(sample.metadata["zero_advantage"])
            else:
                finish_reason = sample.metadata.get("finish_reason")
                exceeded_limit = sample.metadata.get("exceeded_search_step_limit", False)
                zero_adv = finish_reason == "turns" or exceeded_limit

        base_outcome = 0.0 if zero_adv else float(outcome_reward)
        outcome_rewards.append(base_outcome)
        combined_rewards.append(-0.2 if zero_adv else outcome_coef * base_outcome)

    return outcome_rewards, combined_rewards
