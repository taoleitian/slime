"""Turn-level reward: V(S_k) scoring and turn-based mask/reweight signals.

V(S_k) = mean log P(gold_answer | prefix_k) scored via teacher sglang endpoint(s).
Teacher URL(s) come from --rm-url (same flag used when turn reward is active).

Public API
----------
score_and_store_turn_values(args, sample)        -- async, called from reward_func
compute_and_store_turn_advantages(args, samples, outcome_rewards, grpo_advantages)
"""

import asyncio
import math
import os
import random
import re
from functools import lru_cache
from urllib.parse import urlparse, urlunparse

import aiohttp
import numpy as np
from transformers import AutoTokenizer

from slime.utils.types import Sample

# ---------------------------------------------------------------------------
# Regex: matches the tool-response → next-assistant-turn boundary.
# Each match.end() marks where one turn ends and the next begins.
# ---------------------------------------------------------------------------
_TR_DELTA_RE = re.compile(
    r"<\|im_start\|>tool\n<tool_response>\n.*?\n</tool_response>\n<\|im_end\|>\n<\|im_start\|>assistant\n",
    re.DOTALL,
)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def _serialize_prompt(prompt) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        parts = []
        for msg in prompt:
            if not isinstance(msg, dict):
                parts.append(str(msg))
                continue
            role = str(msg.get("role", "user"))
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "\n".join(str(x) for x in content)
            else:
                content = str(content)
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        return "".join(parts)
    return str(prompt)


def _extract_reference_gt_text(sample: Sample, gt_field: str) -> str:
    label = sample.label
    if not isinstance(label, dict):
        return ""
    if gt_field not in label:
        return ""
    val = label.get(gt_field, "")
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


@lru_cache(maxsize=4)
def _get_cached_tokenizer(tokenizer_path: str):
    return AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)


def _resolve_teacher_tokenizer_path(args) -> str:
    override = os.getenv("OPD_TEACHER_TOKENIZER", "").strip()
    if override:
        return override
    hf_checkpoint = getattr(args, "hf_checkpoint", None)
    if isinstance(hf_checkpoint, str) and hf_checkpoint:
        return hf_checkpoint
    raise ValueError(
        "Cannot resolve teacher tokenizer path. "
        "Set OPD_TEACHER_TOKENIZER env var or provide args.hf_checkpoint."
    )


def _resolve_teacher_urls(args) -> list[str]:
    """Build a pool of teacher endpoint URLs from --rm-url.

    Supports comma-separated list or single URL (auto-adds port+1 as backup).
    """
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


# ---------------------------------------------------------------------------
# Turn chunking
# ---------------------------------------------------------------------------

def _split_turn_chunks(response: str) -> list[str]:
    """Split response into per-turn chunks at tool-response → assistant boundaries.

    Each chunk includes everything up to and including the
    <|im_start|>assistant\\n opener of the next turn.  The final chunk is the
    tail after the last boundary (the model's final answer turn).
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
    """Remove trailing <answer>...</answer> from the model-generated part of prefix."""
    if not prefix:
        return prefix
    rp = rendered_prompt if isinstance(rendered_prompt, str) else ""
    tail = prefix[len(rp):] if rp and prefix.startswith(rp) else prefix
    idx = tail.lower().rfind("<answer>")
    if idx < 0:
        return prefix
    as_idx = tail.lower().rfind("<|im_start|>assistant")
    if as_idx >= 0 and idx > as_idx:
        return (rp if rp and prefix.startswith(rp) else "") + tail[:idx]
    return prefix


# ---------------------------------------------------------------------------
# Teacher scoring: log P(gold | prefix)
# ---------------------------------------------------------------------------

def _extract_logp_from_response(response: dict) -> list[float]:
    """Extract per-token input log-probs from a sglang generate response."""
    items = response.get("meta_info", {}).get("input_token_logprobs", [])
    logps: list[float] = []
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        lp = item[0]
        logps.append(float("nan") if lp is None else float(lp))
    return logps


def _is_valid_teacher_value(value) -> bool:
    """True for a real mean log-prob value from the teacher.

    A value of exactly 0.0 is used by older error paths as a sentinel.  Real
    mean token log-probs should be strictly negative, so treating 0.0 as
    invalid prevents failure sentinels from becoming huge log-ratio rewards.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v < 0.0


def _sanitize_teacher_values(values, expected_len: int | None = None) -> list[float] | None:
    if not isinstance(values, (list, tuple)):
        return None
    if expected_len is not None and len(values) != expected_len:
        return None
    out: list[float] = []
    for value in values:
        if not _is_valid_teacher_value(value):
            return None
        out.append(float(value))
    return out


def _count_invalid_teacher_values(values, expected_len: int | None = None) -> int:
    if not isinstance(values, (list, tuple)):
        return int(expected_len or 1)
    invalid = 0
    if expected_len is not None and len(values) != expected_len:
        invalid += abs(int(expected_len) - len(values))
    invalid += sum(1 for value in values if not _is_valid_teacher_value(value))
    return int(invalid)


def _format_invalid_teacher_values(values, expected_len: int | None = None, max_items: int = 8) -> str:
    if not isinstance(values, (list, tuple)):
        return f"type={type(values).__name__}, expected_len={expected_len}"
    bad_items: list[str] = []
    for idx, value in enumerate(values):
        if _is_valid_teacher_value(value):
            continue
        try:
            rendered = f"{float(value):.6g}"
        except (TypeError, ValueError):
            rendered = repr(value)
        bad_items.append(f"{idx}:{rendered}")
        if len(bad_items) >= max_items:
            break
    suffix = ""
    invalid_count = _count_invalid_teacher_values(values, expected_len=expected_len)
    if invalid_count > len(bad_items):
        suffix = f", ... +{invalid_count - len(bad_items)} more"
    length_note = ""
    if expected_len is not None and len(values) != expected_len:
        length_note = f", len={len(values)}, expected_len={expected_len}"
    return f"invalid_positions=[{', '.join(bad_items)}]{suffix}{length_note}"


def _log_invalid_teacher_values(context: str, sample: Sample | None, values, expected_len: int | None = None) -> None:
    sample_bits = []
    if sample is not None:
        if getattr(sample, "index", None) is not None:
            sample_bits.append(f"sample_idx={sample.index}")
        if getattr(sample, "group_index", None) is not None:
            sample_bits.append(f"group_idx={sample.group_index}")
    sample_part = (" " + " ".join(sample_bits)) if sample_bits else ""
    invalid_count = _count_invalid_teacher_values(values, expected_len=expected_len)
    detail = _format_invalid_teacher_values(values, expected_len=expected_len)
    print(
        f"[TurnValue] invalid teacher values in {context}:{sample_part} "
        f"invalid={invalid_count}/{expected_len if expected_len is not None else '?'} {detail}"
    )


async def _score_prefix_with_gold(
    session: "aiohttp.ClientSession",
    teacher_urls: list[str],
    prefix_ids: list[int],
    gold_ids: list[int],
    temperature: float,
) -> float:
    """Compute V(S_k) = mean log P(gold_answer | prefix) via one teacher forward pass.

    Concatenates prefix_ids + gold_ids, runs the teacher with return_logprob=True,
    and extracts the log-probs for the gold_ids positions.
    Returns NaN on error so callers can skip/retry the turn-advantage path
    instead of treating an error sentinel as a real value.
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
            return float("nan")
        start_idx = random.randrange(len(teacher_urls))
        max_attempts = max(1, min(5, len(teacher_urls) * 2))
        for attempt in range(max_attempts):
            url = teacher_urls[(start_idx + attempt) % len(teacher_urls)]
            try:
                async with session.post(url, json=payload) as resp:
                    resp.raise_for_status()
                    result = await resp.json()
                logps = _extract_logp_from_response(result)
                n_gold = len(gold_ids)
                gold_logps = logps[-n_gold:] if n_gold > 0 and len(logps) >= n_gold else []
                return float(np.mean(gold_logps)) if gold_logps else float("nan")
            except (aiohttp.ServerDisconnectedError, aiohttp.ClientConnectionError):
                if attempt == max_attempts - 1:
                    raise
                await asyncio.sleep(2 ** min(attempt, 4))
    except Exception as exc:
        print(f"[TurnReward] _score_prefix_with_gold failed: {type(exc).__name__}: {exc}")
        return float("nan")


async def _batch_score_prefixes(
    teacher_urls: list[str],
    requests: list[tuple[list[int], list[int]]],
    temperature: float,
    semaphore_limit: int = 64,
) -> list[float]:
    """Concurrently score all (prefix_ids, gold_ids) pairs against teacher endpoint(s)."""
    sem = asyncio.Semaphore(semaphore_limit)

    async def _bounded(session, p_ids, g_ids):
        async with sem:
            return await _score_prefix_with_gold(session, teacher_urls, p_ids, g_ids, temperature)

    async with aiohttp.ClientSession() as session:
        tasks = [_bounded(session, p_ids, g_ids) for p_ids, g_ids in requests]
        return list(await asyncio.gather(*tasks))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def score_and_store_turn_values(args, sample) -> None:
    """Score V(S_k) for each prefix of a multi-turn sample and cache in metadata.

    Called from reward_func so values are cached early and reused by
    compute_and_store_turn_advantages without extra teacher calls.

    Stores:
        metadata["search_r1_turn_values"]   — list[float] of length n_turns+1
        metadata["search_r1_turn_value_*"]  — diagnostic scalars for W&B logging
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
    chunks = _split_turn_chunks(response)
    if len(chunks) <= 1:
        return  # single-turn: no prefix scoring needed

    gt_text = _extract_reference_gt_text(sample, gt_field)
    if not gt_text:
        return

    teacher_urls = _resolve_teacher_urls(args)
    if not teacher_urls:
        return

    tokenizer = _get_cached_tokenizer(_resolve_teacher_tokenizer_path(args))
    answer_prefix = "<answer>"
    gold_text = f"{gt_text}</answer>"
    gold_ids: list[int] = tokenizer(gold_text, add_special_tokens=False)["input_ids"]
    if not gold_ids:
        return

    if not isinstance(sample.metadata, dict):
        sample.metadata = {}
    sample.metadata["search_r1_turn_value_attempted"] = 1
    rendered_prompt: str = sample.metadata.get("rendered_prompt") or _serialize_prompt(sample.prompt)

    n_turns = len(chunks)
    n_gold = len(gold_ids)
    max_prefix_toks = max(0, max_context - n_gold - 16)

    # Build all prefixes S_0 .. S_n
    requests: list[tuple[list[int], list[int]]] = []
    cur = rendered_prompt
    prefixes = [rendered_prompt]
    for chunk in chunks:
        cur = cur + chunk
        prefixes.append(cur)
    for prefix_text in prefixes:
        prefix_clean = _strip_answer_tail(prefix_text, rendered_prompt)
        p_ids: list[int] = tokenizer(prefix_clean + answer_prefix, add_special_tokens=False)["input_ids"]
        if len(p_ids) > max_prefix_toks:
            p_ids = p_ids[-max_prefix_toks:]
        requests.append((p_ids, gold_ids))

    try:
        raw_values: list[float] = await _batch_score_prefixes(teacher_urls, requests, temperature)
    except Exception as exc:
        print(f"[TurnValue] prefix scoring failed in reward_func: {exc}")
        sample.metadata["search_r1_turn_value_invalid"] = 1
        sample.metadata["search_r1_turn_value_invalid_count"] = int(len(requests))
        return

    values = _sanitize_teacher_values(raw_values, expected_len=len(requests))
    if values is None:
        invalid_count = _count_invalid_teacher_values(raw_values, expected_len=len(requests))
        sample.metadata["search_r1_turn_value_invalid"] = 1
        sample.metadata["search_r1_turn_value_invalid_count"] = int(invalid_count)
        _log_invalid_teacher_values("reward_func", sample, raw_values, expected_len=len(requests))
        return

    # Cache raw values for compute_and_store_turn_advantages
    sample.metadata["search_r1_turn_values"] = values
    sample.metadata["search_r1_turn_value_invalid"] = 0
    sample.metadata["search_r1_turn_value_invalid_count"] = 0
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
        sample.metadata["search_r1_delta_v_abs_mean"] = float(np.mean(abs_deltas))
        sample.metadata["search_r1_delta_v_abs_p90"] = float(np.percentile(np.asarray(abs_deltas), 90))
    sample.metadata["search_r1_turn_count_for_value"] = int(len(raw_turn_deltas))
    sample.metadata["search_r1_turn_value_mean_valid"] = 1


def compute_and_store_turn_advantages(
    args,
    samples: list[Sample],
    outcome_rewards: list[float],
    grpo_advantages: list[float] | None = None,
) -> None:
    """Compute turn-level signals and store token-level mask/weights/advantages.

    For each multi-turn rollout:
      1. Split response into turn chunks.
      2. Read cached V(S_k) from metadata["search_r1_turn_values"] if available,
         otherwise batch-score via teacher (fallback, no reward_func caching).
      3. delta_V_k = V(S_{k+1}) - V(S_k) for tool-calling turns only.
      4. Optional remaining-space normalization, clipping, per-sample normalization.
      5. Apply top-ratio turn selection per rollout.
      6. Broadcast one mode-specific token-level signal:
         - sample.turn_adv_mask (mode='mask')
         - sample.turn_adv_weights (mode='value_reweight')
         - sample.turn_advantages (mode='turn_advantages')
    """
    turn_reward_alpha = abs(float(getattr(args, "search_r1_turn_reward_alpha", 1.0)))
    turn_adv_norm_mode = str(getattr(args, "search_r1_turn_adv_normalization", "none")).lower()
    turn_adv_use_remaining_space = bool(getattr(args, "search_r1_turn_adv_remaining_space", False))
    turn_adv_remaining_space_epsilon = max(1e-6, float(getattr(args, "search_r1_turn_adv_remaining_space_epsilon", 0.1)))
    turn_adv_remaining_space_mode = str(
        getattr(args, "search_r1_turn_adv_remaining_space_mode", "linear")
    ).lower()
    if turn_adv_remaining_space_mode not in {"linear", "log_ratio"}:
        turn_adv_remaining_space_mode = "linear"
    turn_adv_remaining_space_late_turn_boost = float(
        getattr(args, "search_r1_turn_adv_remaining_space_late_turn_boost", 0.0)
    )
    if not math.isfinite(turn_adv_remaining_space_late_turn_boost):
        turn_adv_remaining_space_late_turn_boost = 0.0
    # Keep multiplicative factor non-negative: factor = 1 + boost * progress.
    turn_adv_remaining_space_late_turn_boost = max(-0.99, turn_adv_remaining_space_late_turn_boost)
    turn_adv_clip = max(0.0, float(getattr(args, "search_r1_turn_adv_clip", 0.0)))
    turn_adv_last_delta_r_final = bool(getattr(args, "search_r1_turn_adv_last_delta_r_final", False))
    turn_adv_k = max(1, int(getattr(args, "search_r1_turn_adv_k", 1)))
    turn_adv_beta = float(getattr(args, "search_r1_turn_adv_beta", 1.0))
    if not math.isfinite(turn_adv_beta):
        turn_adv_beta = 1.0
    turn_adv_beta = max(0.0, min(1.0, turn_adv_beta))
    turn_adv_k_normalize = bool(getattr(args, "search_r1_turn_adv_k_normalize", False))
    turn_adv_k_terminal_outcome = bool(getattr(args, "search_r1_turn_adv_k_terminal_outcome", False))
    turn_adv_k_terminal_scale = float(getattr(args, "search_r1_turn_adv_k_terminal_scale", 1.0))
    if not math.isfinite(turn_adv_k_terminal_scale):
        turn_adv_k_terminal_scale = 1.0
    turn_adv_post_group_norm = bool(getattr(args, "search_r1_turn_adv_post_group_norm", False))
    turn_adv_clip_neg_for_positive = bool(getattr(args, "search_r1_turn_adv_clip_neg_for_positive", False))
    turn_adv_value_scale = bool(getattr(args, "search_r1_turn_adv_value_scale", False))
    turn_adv_value_scale_alpha = float(getattr(args, "search_r1_turn_adv_value_scale_alpha", 1.0))
    _vs_alpha_pos_raw = getattr(args, "search_r1_turn_adv_value_scale_alpha_pos", None)
    _vs_alpha_neg_raw = getattr(args, "search_r1_turn_adv_value_scale_alpha_neg", None)
    turn_adv_value_scale_alpha_pos = (
        float(_vs_alpha_pos_raw) if _vs_alpha_pos_raw is not None else turn_adv_value_scale_alpha
    )
    turn_adv_value_scale_alpha_neg = (
        float(_vs_alpha_neg_raw) if _vs_alpha_neg_raw is not None else turn_adv_value_scale_alpha
    )
    turn_adv_value_scale_top_ratio = float(
        getattr(args, "search_r1_turn_adv_value_scale_top_ratio", 1.0)
    )
    if not math.isfinite(turn_adv_value_scale_top_ratio):
        turn_adv_value_scale_top_ratio = 1.0
    turn_adv_value_scale_top_ratio = max(0.0, min(1.0, turn_adv_value_scale_top_ratio))
    turn_adv_top_ratio = float(getattr(args, "search_r1_turn_adv_top_ratio", 1.0))
    if not math.isfinite(turn_adv_top_ratio):
        turn_adv_top_ratio = 1.0
    turn_adv_top_ratio = max(0.0, min(1.0, turn_adv_top_ratio))
    turn_adv_mode = str(getattr(args, "search_r1_turn_adv_mode", "mask")).lower()
    if turn_adv_mode not in {"mask", "value_reweight", "turn_advantages"}:
        turn_adv_mode = "mask"
    turn_adv_mask_unselected_tokens = (turn_adv_mode == "mask" and turn_adv_top_ratio < 1.0)
    turn_adv_use_value_reweight = (turn_adv_mode == "value_reweight")
    turn_adv_use_turn_advantages = (turn_adv_mode == "turn_advantages")
    turn_adv_answer_tail_mode = str(
        getattr(args, "search_r1_turn_adv_answer_tail_mode", "none")
    ).lower()
    if turn_adv_answer_tail_mode not in {"none", "group_norm", "group_mean", "raw"}:
        turn_adv_answer_tail_mode = "none"
    turn_adv_answer_tail_scale = float(getattr(args, "search_r1_turn_adv_answer_tail_scale", 1.0))
    if not math.isfinite(turn_adv_answer_tail_scale):
        turn_adv_answer_tail_scale = 1.0
    apply_answer_tail_group_norm = (
        turn_adv_use_turn_advantages and turn_adv_answer_tail_mode == "group_norm"
    )
    apply_answer_tail_group_mean = (
        turn_adv_use_turn_advantages and turn_adv_answer_tail_mode == "group_mean"
    )
    apply_answer_tail_raw = (
        turn_adv_use_turn_advantages and turn_adv_answer_tail_mode == "raw"
    )
    if turn_adv_use_value_reweight:
        # In value_reweight mode we only reweight outcome/GRPO advantages in loss.py.
        # Disable legacy turn-advantage transforms locally to avoid mixed semantics.
        turn_adv_value_scale = False
        turn_adv_post_group_norm = False
    gt_field = str(getattr(args, "search_r1_turn_reward_gt_field", "ground_truth"))
    temperature = float(getattr(args, "rollout_temperature", 1.0))
    max_context = int(getattr(args, "rollout_max_context_len", 131072))

    tokenizer = _get_cached_tokenizer(_resolve_teacher_tokenizer_path(args))
    teacher_urls = _resolve_teacher_urls(args)
    if not teacher_urls:
        raise ValueError(
            "Turn reward requires teacher endpoint(s): please set --rm-url."
        )

    # ------------------------------------------------------------------
    # Phase 1: collect prefix-scoring requests for multi-turn samples.
    # ------------------------------------------------------------------
    # per_sample_meta[i]: None → single-turn (skip); dict → multi-turn with metadata.
    per_sample_meta: list[dict | None] = []
    all_requests: list[tuple[list[int], list[int]]] = []

    for sample in samples:
        if not isinstance(sample.metadata, dict):
            sample.metadata = {}
        sample.turn_adv_mask = None
        sample.turn_adv_weights = None
        sample.turn_advantages = None
        # Initialize diagnostic fields so W&B always has a value.
        for _k in (
            "search_r1_turn_value_mean", "search_r1_turn_value_s0", "search_r1_turn_value_sn",
            "search_r1_v_gain_sn_s0", "search_r1_delta_v_abs_mean", "search_r1_delta_v_abs_p90",
            "search_r1_delta_v_first", "search_r1_delta_v_last",
            "search_r1_positive_turn_count", "search_r1_negative_turn_count",
            "search_r1_zero_turn_count", "search_r1_turn_count_for_value",
            "search_r1_top_p_delta_v_mean", "search_r1_top_p_delta_v_selected_count",
            # Turn-weight diagnostics (w_{g,t}) for W&B `adv_weight/*`.
            "search_r1_turn_base_adv", "search_r1_turn_weight_mean",
            "search_r1_turn_weight_first", "search_r1_turn_weight_last",
            "search_r1_value_scale_keep_ratio", "search_r1_value_scale_keep_count",
            "search_r1_value_scale_drop_count",
            "search_r1_turn_keep_ratio", "search_r1_turn_keep_count",
            "search_r1_turn_drop_count", "search_r1_turn_masked_token_count",
            "search_r1_answer_tail_value", "search_r1_answer_tail_adv",
            "search_r1_turn_value_attempted", "search_r1_turn_value_invalid",
            "search_r1_turn_value_invalid_count",
        ):
            sample.metadata.setdefault(_k, 0.0)
        sample.metadata.setdefault("search_r1_turn_value_mean_valid", 0)
        sample.metadata.setdefault("search_r1_turn_weight_valid", 0)
        sample.metadata.setdefault("search_r1_top_p_delta_v_mean_valid", 0)
        sample.metadata.setdefault("search_r1_answer_tail_value_valid", 0)
        sample.metadata.setdefault("search_r1_answer_tail_adv_valid", 0)

        response = sample.response if isinstance(sample.response, str) else str(sample.response)
        chunks = _split_turn_chunks(response)

        if len(chunks) <= 1:
            per_sample_meta.append(None)
            continue

        gt_text = _extract_reference_gt_text(sample, gt_field)
        if not gt_text:
            per_sample_meta.append(None)
            continue
        answer_prefix = "<answer>"
        gold_text = f"{gt_text}</answer>"
        gold_ids: list[int] = tokenizer(gold_text, add_special_tokens=False)["input_ids"]
        if not gold_ids:
            per_sample_meta.append(None)
            continue

        sample.metadata["search_r1_turn_value_attempted"] = 1
        rendered_prompt: str = sample.metadata.get("rendered_prompt") or _serialize_prompt(sample.prompt)

        # Per-chunk token ranges for broadcasting advantages to tokens.
        chunk_tok_ranges: list[tuple[int, int]] = []
        cumulative = 0
        for chunk in chunks:
            chunk_toks = tokenizer(chunk, add_special_tokens=False)["input_ids"]
            chunk_tok_ranges.append((cumulative, cumulative + len(chunk_toks)))
            cumulative += len(chunk_toks)

        # Use cached V(S_k) from reward_func if available.
        cached_values_raw: list[float] | None = sample.metadata.get("search_r1_turn_values")
        cached_values = _sanitize_teacher_values(cached_values_raw, expected_len=len(chunks) + 1)
        if cached_values is not None:
            per_sample_meta.append({
                "request_slice": None,
                "cached_values": cached_values,
                "n_prefixes": len(cached_values),
                "chunk_tok_ranges": chunk_tok_ranges,
                "gold_ids": gold_ids,
            })
            continue
        if cached_values_raw is not None:
            sample.metadata["search_r1_turn_value_invalid"] = 1
            sample.metadata["search_r1_turn_value_invalid_count"] = int(
                _count_invalid_teacher_values(cached_values_raw, expected_len=len(chunks) + 1)
            )
            _log_invalid_teacher_values(
                "cached_values",
                sample,
                cached_values_raw,
                expected_len=len(chunks) + 1,
            )

        # No cache — build prefix-scoring requests.
        prefixes: list[str] = [rendered_prompt]
        cur = rendered_prompt
        for chunk in chunks:
            cur = cur + chunk
            prefixes.append(cur)

        req_start = len(all_requests)
        max_prefix_toks = max(0, max_context - len(gold_ids) - 16)
        for prefix_text in prefixes:
            prefix_clean = _strip_answer_tail(prefix_text, rendered_prompt)
            p_ids: list[int] = tokenizer(prefix_clean + answer_prefix, add_special_tokens=False)["input_ids"]
            if len(p_ids) > max_prefix_toks:
                p_ids = p_ids[-max_prefix_toks:]
            all_requests.append((p_ids, gold_ids))
        req_end = len(all_requests)

        per_sample_meta.append({
            "request_slice": slice(req_start, req_end),
            "cached_values": None,
            "n_prefixes": len(prefixes),
            "chunk_tok_ranges": chunk_tok_ranges,
            "gold_ids": gold_ids,
        })

    if not any(m is not None for m in per_sample_meta):
        return  # no multi-turn samples

    # ------------------------------------------------------------------
    # Phase 2: batch-score prefixes that were not cached.
    # ------------------------------------------------------------------
    from slime.utils.async_utils import run as _async_run
    all_values: list[float] = (
        _async_run(_batch_score_prefixes(teacher_urls, all_requests, temperature))
        if all_requests
        else []
    )

    # ------------------------------------------------------------------
    # Phase 3: compute raw delta_V per turn.
    # ------------------------------------------------------------------
    per_sample_turn_adv_by_turn: list[list[float] | None] = [None] * len(samples)
    per_sample_turn_value_by_turn: list[list[float] | None] = [None] * len(samples)
    per_sample_answer_tail_value: list[float | None] = [None] * len(samples)
    for sidx, meta in enumerate(per_sample_meta):
        if meta is None:
            continue

        raw_values = meta["cached_values"] if meta.get("cached_values") is not None else all_values[meta["request_slice"]]
        values = _sanitize_teacher_values(raw_values, expected_len=int(meta.get("n_prefixes", 0) or 0))
        chunk_ranges = meta["chunk_tok_ranges"]
        n_turns = len(chunk_ranges)
        sample = samples[sidx]
        if values is None:
            invalid_count = _count_invalid_teacher_values(
                raw_values,
                expected_len=int(meta.get("n_prefixes", 0) or 0),
            )
            sample.metadata["search_r1_turn_value_invalid"] = 1
            sample.metadata["search_r1_turn_value_invalid_count"] = int(invalid_count)
            sample.metadata["search_r1_turn_value_mean_valid"] = 0
            _log_invalid_teacher_values(
                "post_process",
                sample,
                raw_values,
                expected_len=int(meta.get("n_prefixes", 0) or 0),
            )
            continue
        sample.metadata["search_r1_turn_values"] = values
        sample.metadata["search_r1_turn_value_invalid"] = 0
        sample.metadata["search_r1_turn_value_invalid_count"] = 0
        resp_len = sample.response_length
        if resp_len <= 0:
            continue

        if values:
            sample.metadata["search_r1_turn_value_mean"] = float(np.mean(values))
            sample.metadata["search_r1_turn_value_s0"] = float(values[0])
            sample.metadata["search_r1_turn_value_sn"] = float(values[n_turns - 1])
            sample.metadata["search_r1_v_gain_sn_s0"] = float(values[n_turns - 1] - values[0])
            sample.metadata["search_r1_delta_v_first"] = float(values[1] - values[0]) if n_turns >= 1 else 0.0
            sample.metadata["search_r1_delta_v_last"] = (
                float(values[n_turns - 1] - values[n_turns - 2]) if n_turns >= 2 else
                float(values[1] - values[0]) if n_turns == 1 else 0.0
            )
            raw_turn_deltas = [float(values[k + 1] - values[k]) for k in range(max(0, n_turns - 1))]
            abs_deltas = [abs(v) for v in raw_turn_deltas]
            if abs_deltas:
                sample.metadata["search_r1_delta_v_abs_mean"] = float(np.mean(abs_deltas))
                sample.metadata["search_r1_delta_v_abs_p90"] = float(np.percentile(np.asarray(abs_deltas), 90))
            sample.metadata["search_r1_turn_count_for_value"] = int(len(raw_turn_deltas))
            sample.metadata["search_r1_turn_value_mean_valid"] = 1
            # V(s_{n+1}): value after the final answer-only tail turn.
            if len(values) > n_turns:
                answer_tail_value = float(values[n_turns])
                per_sample_answer_tail_value[sidx] = answer_tail_value
                sample.metadata["search_r1_answer_tail_value"] = answer_tail_value
                sample.metadata["search_r1_answer_tail_value_valid"] = 1

        # turn_adv_mode determines how this turn signal is consumed:
        # - mask/value_reweight: keep outcome/GRPO advantages as training signal.
        # - turn_advantages: broadcast per-turn values to token-level advantages.

        # Tool-calling turns only: exclude the final answer-only tail chunk.
        n_tool_turns = max(0, n_turns - 1)
        raw_v_by_turn: list[float] = [float(values[turn_k + 1]) for turn_k in range(n_tool_turns)]
        per_sample_turn_value_by_turn[sidx] = raw_v_by_turn

        if turn_adv_value_scale:
            # Value-scale mode: store V(s_{k+1}) for each tool turn k.
            # Phase 5 will use these directly as softmax logits (no delta_V needed).
            per_sample_turn_adv_by_turn[sidx] = raw_v_by_turn
            if raw_v_by_turn:
                sample.metadata["search_r1_delta_v_first_adj"] = raw_v_by_turn[0]
                sample.metadata["search_r1_delta_v_last_adj"] = raw_v_by_turn[-1]
            continue

        # Step 1: one-step deltas with remaining-space normalization applied per step.
        one_step_deltas: list[float] = []
        for turn_k in range(n_tool_turns):
            v_prev = values[turn_k]
            v_next = values[turn_k + 1]
            is_last_tool_turn = (turn_k == n_tool_turns - 1)
            if is_last_tool_turn and turn_adv_last_delta_r_final:
                r_final = float(outcome_rewards[sidx] if sidx < len(outcome_rewards) else 0.0)
                delta_v = r_final - v_next
            else:
                delta_v = v_next - v_prev
            if turn_adv_use_remaining_space:
                remaining_prev = max(1e-12, -v_prev + turn_adv_remaining_space_epsilon)
                if turn_adv_remaining_space_mode == "log_ratio":
                    remaining_next = max(1e-12, -v_next + turn_adv_remaining_space_epsilon)
                    delta_v = math.log(remaining_prev) - math.log(remaining_next)
                else:
                    delta_v = delta_v / remaining_prev
                if n_tool_turns > 1 and turn_adv_remaining_space_late_turn_boost != 0.0:
                    progress = float(turn_k) / float(n_tool_turns - 1)
                    late_factor = 1.0 + turn_adv_remaining_space_late_turn_boost * progress
                    if late_factor < 0.0:
                        late_factor = 0.0
                    delta_v = delta_v * late_factor
            one_step_deltas.append(float(delta_v))

        # Step 2: k-step discounted aggregation.
        # A_t = sum_{i=0}^{min(k-1, n-1-t)} beta^i * delta_V(t+i)
        #      [+ sum_{i>=n-t}^{k-1} beta^i * (terminal_scale * A_g)  if k_terminal_outcome]
        # k=1 (default) is identical to the original single-step delta_V.
        _grpo_adv_for_terminal = grpo_advantages if grpo_advantages is not None else outcome_rewards
        terminal_fill: float | None = None
        if turn_adv_k_terminal_outcome and turn_adv_k > 1:
            A_g = float(_grpo_adv_for_terminal[sidx]) if sidx < len(_grpo_adv_for_terminal) else 0.0
            terminal_fill = turn_adv_k_terminal_scale * A_g

        if turn_adv_k <= 1:
            raw_delta_v_by_turn: list[float] = list(one_step_deltas)
        else:
            if turn_adv_k_normalize:
                if turn_adv_beta >= 1.0 - 1e-9:
                    k_norm = float(turn_adv_k)
                else:
                    k_norm = (1.0 - turn_adv_beta ** turn_adv_k) / (1.0 - turn_adv_beta)
                k_norm = max(k_norm, 1e-12)
            else:
                k_norm = 1.0
            raw_delta_v_by_turn = []
            for turn_t in range(n_tool_turns):
                agg = 0.0
                for i in range(turn_adv_k):
                    step_idx = turn_t + i
                    if step_idx < n_tool_turns:
                        agg += (turn_adv_beta ** i) * one_step_deltas[step_idx]
                    elif terminal_fill is not None:
                        agg += (turn_adv_beta ** i) * terminal_fill
                raw_delta_v_by_turn.append(agg / k_norm)

        if turn_adv_clip > 0.0 and raw_delta_v_by_turn:
            raw_delta_v_by_turn = [
                max(-turn_adv_clip, min(turn_adv_clip, v)) for v in raw_delta_v_by_turn
            ]

        per_sample_turn_adv_by_turn[sidx] = raw_delta_v_by_turn

        if raw_delta_v_by_turn:
            sample.metadata["search_r1_delta_v_first_adj"] = raw_delta_v_by_turn[0]
            sample.metadata["search_r1_delta_v_last_adj"] = raw_delta_v_by_turn[-1]

    # ------------------------------------------------------------------
    # Phase 4: optional per-sample normalization (skipped for value_scale).
    # ------------------------------------------------------------------
    if turn_adv_value_scale:
        pass  # value_scale uses raw V(s_{t+1}); normalization is meaningless here
    elif turn_adv_norm_mode in {"mean", "zscore"}:
        for sidx, vec in enumerate(per_sample_turn_adv_by_turn):
            if not vec:
                continue
            arr = np.asarray(vec, dtype=np.float32)
            arr = arr - float(arr.mean())
            if turn_adv_norm_mode == "zscore":
                std = float(arr.std())
                arr = arr / (std + 1e-6) if std > 1e-6 else np.zeros_like(arr)
            per_sample_turn_adv_by_turn[sidx] = [float(x) for x in arr]

    if not turn_adv_value_scale and turn_adv_norm_mode == "group_mean":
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
            max_turns = max(len(per_sample_turn_adv_by_turn[i]) for i in idxs if per_sample_turn_adv_by_turn[i])
            if max_turns <= 0:
                continue
            turn_sums = [0.0] * max_turns
            turn_counts = [0] * max_turns
            for i in idxs:
                vec = per_sample_turn_adv_by_turn[i]
                if not vec:
                    continue
                for k, v in enumerate(vec):
                    turn_sums[k] += float(v)
                    turn_counts[k] += 1
            turn_means = [
                (turn_sums[k] / turn_counts[k]) if turn_counts[k] > 0 else 0.0
                for k in range(max_turns)
            ]
            for i in idxs:
                vec = per_sample_turn_adv_by_turn[i]
                if not vec:
                    continue
                per_sample_turn_adv_by_turn[i] = [
                    float(raw_dv - turn_means[k]) for k, raw_dv in enumerate(vec)
                ]

    # ------------------------------------------------------------------
    # Phase 4.5: per-rollout top-ratio turn selection on normalized turn scores.
    # Applies to non-value-scale path (delta_V / remaining-space based pipelines).
    # ------------------------------------------------------------------
    def _record_top_p_delta_v_stats(sample: Sample, vec: list[float], keep_mask: list[bool] | None) -> None:
        selected_vals = [
            float(vec[i])
            for i in range(len(vec))
            if keep_mask is None or (i < len(keep_mask) and bool(keep_mask[i]))
        ]
        if not isinstance(sample.metadata, dict):
            sample.metadata = {}
        if selected_vals:
            sample.metadata["search_r1_top_p_delta_v_mean"] = float(sum(selected_vals) / len(selected_vals))
            sample.metadata["search_r1_top_p_delta_v_selected_count"] = int(len(selected_vals))
            sample.metadata["search_r1_top_p_delta_v_mean_valid"] = 1
        else:
            sample.metadata["search_r1_top_p_delta_v_mean"] = 0.0
            sample.metadata["search_r1_top_p_delta_v_selected_count"] = 0
            sample.metadata["search_r1_top_p_delta_v_mean_valid"] = 0

    per_sample_turn_keep_mask: list[list[bool] | None] = [None] * len(samples)
    if not turn_adv_value_scale and turn_adv_top_ratio < 1.0:
        _select_adv = grpo_advantages if grpo_advantages is not None else outcome_rewards
        for sidx, vec in enumerate(per_sample_turn_adv_by_turn):
            if not vec:
                continue
            n = len(vec)
            raw_keep = int(math.ceil(n * max(0.0, turn_adv_top_ratio)))
            keep_count = min(n, max(2, raw_keep))
            A_g = float(_select_adv[sidx]) if sidx < len(_select_adv) else 0.0
            ranked_turns = sorted(
                range(n),
                key=lambda i: float(vec[i]),
                reverse=(A_g >= 0.0),
            )
            keep_turns = set(ranked_turns[:keep_count])
            keep_mask = [(idx in keep_turns) for idx in range(n)]
            per_sample_turn_keep_mask[sidx] = keep_mask

            sample = samples[sidx]
            if not isinstance(sample.metadata, dict):
                sample.metadata = {}
            sample.metadata["search_r1_turn_keep_ratio"] = float(turn_adv_top_ratio)
            sample.metadata["search_r1_turn_keep_count"] = int(keep_count)
            sample.metadata["search_r1_turn_drop_count"] = int(max(0, n - keep_count))
            if turn_adv_use_value_reweight:
                _record_top_p_delta_v_stats(sample, vec, keep_mask)
    else:
        for sidx, vec in enumerate(per_sample_turn_adv_by_turn):
            if not vec:
                continue
            n = len(vec)
            sample = samples[sidx]
            if not isinstance(sample.metadata, dict):
                sample.metadata = {}
            sample.metadata["search_r1_turn_keep_ratio"] = 1.0
            sample.metadata["search_r1_turn_keep_count"] = int(n)
            sample.metadata["search_r1_turn_drop_count"] = 0
            if turn_adv_use_value_reweight:
                _record_top_p_delta_v_stats(sample, vec, None)

    # ------------------------------------------------------------------
    # Phase 4.6: optional value-based reweight factors (for outcome-based adv).
    # ------------------------------------------------------------------
    per_sample_turn_reweight_by_turn: list[list[float] | None] = [None] * len(samples)
    if turn_adv_use_value_reweight:
        _select_adv = grpo_advantages if grpo_advantages is not None else outcome_rewards
        for sidx, value_vec in enumerate(per_sample_turn_value_by_turn):
            if not value_vec:
                continue
            n = len(value_vec)
            A_g = float(_select_adv[sidx]) if sidx < len(_select_adv) else 0.0
            if A_g > 0.0:
                alpha = turn_adv_value_scale_alpha_pos
            elif A_g < 0.0:
                alpha = turn_adv_value_scale_alpha_neg
            else:
                alpha = 0.0
            raw_logits = [alpha * A_g * float(v) for v in value_vec]
            max_logit = max(raw_logits) if raw_logits else 0.0
            shifted = [l - max_logit for l in raw_logits]
            exp_vals = [math.exp(max(-50.0, s)) for s in shifted]
            mean_exp = sum(exp_vals) / n if n > 0 else 1.0
            if mean_exp < 1e-12:
                mean_exp = 1e-12
            weights = [e / mean_exp for e in exp_vals]  # mean ~= 1 across all tool turns

            keep_mask = per_sample_turn_keep_mask[sidx]
            if keep_mask is not None:
                kept_sum = sum(weights[k] for k in range(n) if k < len(keep_mask) and keep_mask[k])
                if kept_sum > 1e-12:
                    scale = float(n) / float(kept_sum)
                    weights = [
                        (weights[k] * scale) if (k < len(keep_mask) and keep_mask[k]) else 0.0
                        for k in range(n)
                    ]
                else:
                    kept_cnt = sum(1 for k in range(n) if k < len(keep_mask) and keep_mask[k])
                    if kept_cnt > 0:
                        fill = float(n) / float(kept_cnt)
                        weights = [
                            fill if (k < len(keep_mask) and keep_mask[k]) else 0.0
                            for k in range(n)
                        ]
                    else:
                        weights = [1.0] * n
            per_sample_turn_reweight_by_turn[sidx] = weights

    # ------------------------------------------------------------------
    # Phase 5: value-scale or continuous turn-advantage scaling.
    # ------------------------------------------------------------------
    if turn_adv_value_scale:
        # Weight outcome advantage by V(s_{k+1}) directly (no delta_V).
        # A_{g,k} = A_g * w_k, w_k = exp(α·A_g·V(s_{k+1})) / mean_k(exp(...))
        _grpo_adv = grpo_advantages if grpo_advantages is not None else outcome_rewards
        for sidx, vec in enumerate(per_sample_turn_adv_by_turn):
            if not vec:
                continue
            A_g = float(_grpo_adv[sidx]) if sidx < len(_grpo_adv) else 0.0
            n = len(vec)
            if A_g > 0.0:
                alpha = turn_adv_value_scale_alpha_pos
            elif A_g < 0.0:
                alpha = turn_adv_value_scale_alpha_neg
            else:
                alpha = 0.0
            raw_logits = [alpha * A_g * float(v) for v in vec]
            max_logit = max(raw_logits)
            shifted = [l - max_logit for l in raw_logits]
            exp_vals = [math.exp(max(-50.0, s)) for s in shifted]
            mean_exp = sum(exp_vals) / n if n > 0 else 1.0
            if mean_exp < 1e-12:
                mean_exp = 1e-12
            weights = [e / mean_exp for e in exp_vals]
            adv_by_turn = [A_g * w for w in weights]
            keep_count = n
            if turn_adv_value_scale_top_ratio < 1.0:
                raw_keep = int(math.ceil(n * max(0.0, turn_adv_value_scale_top_ratio)))
                keep_count = min(n, max(2, raw_keep))

                if keep_count <= 0:
                    adv_by_turn = [0.0] * n
                elif keep_count < n and A_g != 0.0:
                    ranked_turns = sorted(
                        range(n),
                        key=lambda i: float(vec[i]),
                        reverse=(A_g > 0.0),
                    )
                    keep_turns = set(ranked_turns[:keep_count])
                    adv_by_turn = [
                        adv_val if idx in keep_turns else 0.0
                        for idx, adv_val in enumerate(adv_by_turn)
                    ]
            per_sample_turn_adv_by_turn[sidx] = adv_by_turn

            sample = samples[sidx]
            if not isinstance(sample.metadata, dict):
                sample.metadata = {}
            sample.metadata["search_r1_turn_weight_valid"] = 1
            sample.metadata["search_r1_turn_base_adv"] = float(A_g)
            sample.metadata["search_r1_turn_weight_mean"] = float(sum(weights) / n) if n > 0 else 0.0
            sample.metadata["search_r1_turn_weight_first"] = float(weights[0]) if n > 0 else 0.0
            sample.metadata["search_r1_turn_weight_last"] = float(weights[-1]) if n > 0 else 0.0
            sample.metadata["search_r1_value_scale_keep_ratio"] = float(turn_adv_value_scale_top_ratio)
            sample.metadata["search_r1_value_scale_keep_count"] = int(keep_count)
            sample.metadata["search_r1_value_scale_drop_count"] = int(max(0, n - keep_count))
    else:
        # Continuous turn advantages only: scale delta_V by alpha so that
        # turn_reward_alpha controls the magnitude of the turn signal relative to
        # the outcome_reward added later in loss.py.
        if turn_reward_alpha != 1.0:
            for sidx, vec in enumerate(per_sample_turn_adv_by_turn):
                if not vec:
                    continue
                per_sample_turn_adv_by_turn[sidx] = [float(v) * turn_reward_alpha for v in vec]

    # ------------------------------------------------------------------
    # Phase 5.5: apply top-ratio mask (non-value-scale only).
    # Non-kept turns get zero advantage.
    # ------------------------------------------------------------------
    if not turn_adv_value_scale:
        for sidx, keep_mask in enumerate(per_sample_turn_keep_mask):
            if keep_mask is None:
                continue
            vec = per_sample_turn_adv_by_turn[sidx]
            if not vec:
                continue
            n = min(len(vec), len(keep_mask))
            if n <= 0:
                continue
            per_sample_turn_adv_by_turn[sidx] = [
                float(vec[k]) if (k < n and bool(keep_mask[k])) else 0.0
                for k in range(len(vec))
            ]

    # ------------------------------------------------------------------
    # Phase 6: record sign counts before post_group_norm.
    # ------------------------------------------------------------------
    for sidx, vec in enumerate(per_sample_turn_adv_by_turn):
        if not vec:
            continue
        sample = samples[sidx]
        if not isinstance(sample.metadata, dict):
            sample.metadata = {}
        # Mirror the loss-side clip_neg_for_positive: for success samples
        # (outcome == 1.0), negative turn advantages are clamped to 0 in loss.py.
        # Reflect that clamp here so sign-count metadata matches the post-clip state.
        is_success = (
            turn_adv_clip_neg_for_positive
            and sidx < len(outcome_rewards)
            and float(outcome_rewards[sidx]) == 1.0
        )
        if is_success:
            vec_for_stats = [max(0.0, float(v)) for v in vec]
        else:
            vec_for_stats = [float(v) for v in vec]
        pos_cnt = sum(1 for v in vec_for_stats if v > 0.0)
        neg_cnt = sum(1 for v in vec_for_stats if v < 0.0)
        zero_cnt = len(vec_for_stats) - pos_cnt - neg_cnt
        sample.metadata["search_r1_positive_turn_count"] = int(pos_cnt)
        sample.metadata["search_r1_negative_turn_count"] = int(neg_cnt)
        sample.metadata["search_r1_zero_turn_count"] = int(zero_cnt)
        sample.metadata["search_r1_turn_count_for_value"] = int(len(vec_for_stats))
        sample.metadata["search_r1_first_action_adv"] = float(vec_for_stats[0])
        sample.metadata["search_r1_last_action_adv"] = float(vec_for_stats[-1])

    # Post-projection group centering: compute one group mean in token space,
    # then subtract it from all turn advantages of that group.
    # group_mean = mean over tool-turn tokens across all rollouts of same prompt.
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

            weighted_sum = 0.0
            token_count = 0
            for i in idxs:
                vec = per_sample_turn_adv_by_turn[i]
                meta_i = per_sample_meta[i] if i < len(per_sample_meta) else None
                if not vec or meta_i is None:
                    continue
                chunk_ranges = meta_i.get("chunk_tok_ranges") if isinstance(meta_i, dict) else None
                if not chunk_ranges:
                    continue
                resp_len = int(getattr(samples[i], "response_length", 0) or 0)
                n_tool_turns = min(len(vec), max(0, len(chunk_ranges) - 1))
                for turn_k in range(n_tool_turns):
                    tok_start, tok_end = chunk_ranges[turn_k]
                    tok_end_clamped = min(tok_end, resp_len)
                    n_tok = max(0, tok_end_clamped - tok_start)
                    if n_tok <= 0:
                        continue
                    weighted_sum += float(vec[turn_k]) * float(n_tok)
                    token_count += int(n_tok)

            if token_count > 0:
                group_mean = weighted_sum / float(token_count)
            else:
                # Fallback when token spans are unavailable: unweighted mean over turn values.
                all_vals = [float(v) for i in idxs for v in (per_sample_turn_adv_by_turn[i] or [])]
                if not all_vals:
                    continue
                group_mean = sum(all_vals) / len(all_vals)

            for i in idxs:
                vec = per_sample_turn_adv_by_turn[i]
                if not vec:
                    continue
                per_sample_turn_adv_by_turn[i] = [
                    float(v) - group_mean for v in vec
                ]

    # Optional final-answer-tail assignment in turn_advantages mode:
    # - group_norm: z-score V(s_{n+1}) within prompt group, then broadcast.
    # - group_mean: center V(s_{n+1}) within prompt group (no std divide), then broadcast.
    # - raw: use raw V(s_{n+1}) directly, then broadcast.
    per_sample_answer_tail_adv: list[float | None] = [None] * len(samples)
    if apply_answer_tail_group_norm or apply_answer_tail_group_mean:
        group_to_indices: dict[int, list[int]] = {}
        for sidx, answer_tail_value in enumerate(per_sample_answer_tail_value):
            if answer_tail_value is None:
                continue
            group_idx = getattr(samples[sidx], "group_index", None)
            # Fallback for missing group index: singleton group => normalized value 0.
            group_key = int(group_idx) if group_idx is not None else -(sidx + 1)
            group_to_indices.setdefault(group_key, []).append(sidx)

        for _, idxs in group_to_indices.items():
            if not idxs:
                continue
            vals = [
                float(per_sample_answer_tail_value[i])
                for i in idxs
                if per_sample_answer_tail_value[i] is not None
            ]
            if not vals:
                continue
            mean_val = float(sum(vals) / len(vals))
            variance = float(sum((v - mean_val) ** 2 for v in vals) / len(vals))
            std_val = math.sqrt(max(0.0, variance))
            for i in idxs:
                v = per_sample_answer_tail_value[i]
                if v is None:
                    continue
                centered_v = float(v) - mean_val
                if apply_answer_tail_group_norm:
                    normalized_v = centered_v / (std_val + 1e-6) if std_val > 1e-6 else 0.0
                else:
                    normalized_v = centered_v
                answer_tail_adv = float(turn_adv_answer_tail_scale) * float(normalized_v)
                per_sample_answer_tail_adv[i] = answer_tail_adv
                sample_i = samples[i]
                if not isinstance(sample_i.metadata, dict):
                    sample_i.metadata = {}
                sample_i.metadata["search_r1_answer_tail_adv"] = answer_tail_adv
                sample_i.metadata["search_r1_answer_tail_adv_valid"] = 1
    elif apply_answer_tail_raw:
        for sidx, answer_tail_value in enumerate(per_sample_answer_tail_value):
            if answer_tail_value is None:
                continue
            if not math.isfinite(float(answer_tail_value)):
                continue
            answer_tail_adv = float(turn_adv_answer_tail_scale) * float(answer_tail_value)
            per_sample_answer_tail_adv[sidx] = answer_tail_adv
            sample_i = samples[sidx]
            if not isinstance(sample_i.metadata, dict):
                sample_i.metadata = {}
            sample_i.metadata["search_r1_answer_tail_adv"] = answer_tail_adv
            sample_i.metadata["search_r1_answer_tail_adv_valid"] = 1

    for sidx, meta in enumerate(per_sample_meta):
        if meta is None:
            continue
        turn_adv_by_turn = per_sample_turn_adv_by_turn[sidx]
        turn_weight_by_turn = per_sample_turn_reweight_by_turn[sidx]
        keep_mask = per_sample_turn_keep_mask[sidx]
        answer_tail_adv = per_sample_answer_tail_adv[sidx] if sidx < len(per_sample_answer_tail_adv) else None
        has_token_mask = bool(turn_adv_mask_unselected_tokens and keep_mask is not None)
        has_token_weight = bool(turn_adv_use_value_reweight and turn_weight_by_turn)
        has_token_turn_adv = bool(turn_adv_use_turn_advantages and turn_adv_by_turn)
        has_answer_tail_adv = bool(
            has_token_turn_adv
            and answer_tail_adv is not None
            and math.isfinite(float(answer_tail_adv))
        )
        if not has_token_mask and not has_token_weight and not has_token_turn_adv and not has_answer_tail_adv:
            continue

        sample = samples[sidx]
        resp_len = sample.response_length
        if resp_len <= 0:
            continue
        chunk_ranges = meta["chunk_tok_ranges"]
        masked_token_count = 0

        if has_token_mask:
            sample.turn_adv_mask = [1] * resp_len
        if turn_adv_use_value_reweight:
            # Default to 1.0 so unassigned spans (e.g. final answer turn) keep base outcome/GRPO advantage.
            sample.turn_adv_weights = [1.0] * resp_len
        if has_token_turn_adv:
            # Initialize to zero; answer-tail values may be filled below when enabled.
            sample.turn_advantages = [0.0] * resp_len

        # Exclude the final answer-only tail chunk for turn-wise selection/reweight.
        n_tool_turns = max(0, len(chunk_ranges) - 1)
        for turn_k in range(n_tool_turns):
            tok_start, tok_end = chunk_ranges[turn_k]
            tok_end_clamped = min(tok_end, resp_len)
            if tok_start >= tok_end_clamped:
                continue
            is_kept_turn = True
            if keep_mask is not None and turn_k < len(keep_mask):
                is_kept_turn = bool(keep_mask[turn_k])

            for tok_pos in range(tok_start, tok_end_clamped):
                if (
                    turn_adv_use_value_reweight
                    and isinstance(sample.turn_adv_weights, list)
                    and turn_weight_by_turn
                    and turn_k < len(turn_weight_by_turn)
                    and 0 <= tok_pos < len(sample.turn_adv_weights)
                ):
                    sample.turn_adv_weights[tok_pos] = float(turn_weight_by_turn[turn_k])
                if (
                    has_token_turn_adv
                    and isinstance(sample.turn_advantages, list)
                    and turn_adv_by_turn
                    and turn_k < len(turn_adv_by_turn)
                    and 0 <= tok_pos < len(sample.turn_advantages)
                ):
                    sample.turn_advantages[tok_pos] = float(turn_adv_by_turn[turn_k])
                if (
                    has_token_mask
                    and (not is_kept_turn)
                    and isinstance(sample.turn_adv_mask, list)
                    and 0 <= tok_pos < len(sample.turn_adv_mask)
                ):
                    if sample.turn_adv_mask[tok_pos] != 0:
                        masked_token_count += 1
                    sample.turn_adv_mask[tok_pos] = 0

        # Optional final answer-turn assignment from group-normalized V(s_{n+1}).
        if (
            has_answer_tail_adv
            and isinstance(sample.turn_advantages, list)
            and len(chunk_ranges) > 0
        ):
            tail_start, tail_end = chunk_ranges[-1]
            tail_end_clamped = min(tail_end, resp_len)
            if tail_start < tail_end_clamped:
                for tok_pos in range(tail_start, tail_end_clamped):
                    if 0 <= tok_pos < len(sample.turn_advantages):
                        sample.turn_advantages[tok_pos] = float(answer_tail_adv)

        # Ensure final answer turn is always kept under value_reweight.
        if turn_adv_use_value_reweight and isinstance(sample.turn_adv_weights, list) and len(chunk_ranges) > 0:
            tail_start, tail_end = chunk_ranges[-1]
            tail_end_clamped = min(tail_end, resp_len)
            if tail_start < tail_end_clamped:
                for tok_pos in range(tail_start, tail_end_clamped):
                    if 0 <= tok_pos < len(sample.turn_adv_weights):
                        sample.turn_adv_weights[tok_pos] = 1.0

        if not isinstance(sample.metadata, dict):
            sample.metadata = {}
        sample.metadata["search_r1_turn_masked_token_count"] = int(masked_token_count)
