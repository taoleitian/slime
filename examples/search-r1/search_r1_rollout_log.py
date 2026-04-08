"""Custom rollout logging for Search-R1: turn count metrics + format stats + JSONL export."""

import json
import logging
import re
from pathlib import Path

from slime.utils import logging_utils
from slime.utils.metric_utils import compute_rollout_step, compute_statistics, dict_add_prefix
from slime.utils.types import Sample

logger = logging.getLogger(__name__)

# Same pattern as in generate_with_search_qwen3.reward_func for consistency
_ANSWER_TAG_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_TOOL_CALL_PATTERN = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)


def _count_tool_turns(sample: Sample) -> int:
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

    tool_call_blocks = len(_TOOL_CALL_PATTERN.findall(sample.response or ""))
    if tool_call_blocks > 0:
        return tool_call_blocks

    return sample.response.count("<search>")


def _has_valid_format(sample: Sample) -> bool:
    """True if response contains at least one <answer>...</answer> (format reward would be non-zero when EM is wrong)."""
    return bool(_ANSWER_TAG_PATTERN.search(sample.response))


def log_rollout(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    """Log turn-count metrics, format-invalid ratio (aligned with zero-advantage samples), and save rollout data as JSONL.

    Returns False so the default rollout metrics are still logged.
    """
    turn_counts = [_count_tool_turns(s) for s in samples]
    # format_invalid_ratio = ratio of zero-advantage samples (same definition as in training)
    zero_advantage_flags = [
        bool(s.metadata["zero_advantage"]) if "zero_advantage" in s.metadata else not _has_valid_format(s)
        for s in samples
    ]
    format_valid = [_has_valid_format(s) for s in samples]

    # Basic search-turn and format statistics
    log_dict = {}
    stats = compute_statistics(turn_counts)
    log_dict |= dict_add_prefix(stats, "tool_calls/all_tools/")

    # Per-sample average lengths per turn (total and effective).
    avg_len_per_turn: list[float] = []
    avg_effective_len_per_turn: list[float] = []
    for s, turns in zip(samples, turn_counts, strict=False):
        metadata = s.metadata if isinstance(s.metadata, dict) else {}
        denom = max(1, int(metadata.get("num_generation_turns", int(turns) + 1)))
        total_len = int(getattr(s, "response_length", 0) or 0)
        # effective_response_length excludes non-trainable tokens when available; fallback to total_len.
        eff_len = int(getattr(s, "effective_response_length", total_len) or total_len)
        avg_len_per_turn.append(total_len / denom)
        avg_effective_len_per_turn.append(eff_len / denom)

    if avg_len_per_turn:
        stats_avg = compute_statistics(avg_len_per_turn)
        log_dict |= dict_add_prefix(stats_avg, "rollout/avg_len_per_turn/")
    if avg_effective_len_per_turn:
        stats_eff = compute_statistics(avg_effective_len_per_turn)
        log_dict |= dict_add_prefix(stats_eff, "rollout/avg_effective_len_per_turn/")

    n = len(samples)
    format_invalid_count = sum(zero_advantage_flags)
    log_dict["rollout/format_invalid_ratio"] = format_invalid_count / n if n else 0.0

    # Format OK but answer wrong: has <answer>...</answer> but EM incorrect (set in generate_with_search_qwen3)
    format_ok_answer_wrong_flags = [
        bool(s.metadata.get("format_ok_answer_wrong", False)) for s in samples
    ]
    format_ok_answer_wrong_count = sum(format_ok_answer_wrong_flags)
    log_dict["rollout/format_ok_answer_wrong_ratio"] = format_ok_answer_wrong_count / n if n else 0.0
    # Among format-valid samples, ratio that are wrong (complement of EM among formatted)
    format_valid_count = sum(format_valid)
    log_dict["rollout/format_ok_answer_wrong_given_format_valid"] = (
        format_ok_answer_wrong_count / format_valid_count if format_valid_count else 0.0
    )

    # Abnormal trajectory statistics from generate_with_search_qwen3:
    #  - abnormal_parallel_tool_call_steps: count of steps with many parallel tool calls
    #  - repeated_query_count: number of repeated queries within a trajectory
    #  - has_unclosed_think_tag: whether the trajectory has an unclosed <think> tag
    abnormal_parallel_tool_call_steps = [
        int(s.metadata.get("abnormal_parallel_tool_call_steps", 0)) for s in samples
    ]
    repeated_query_counts = [
        int(s.metadata.get("repeated_query_count", 0)) for s in samples
    ]
    unclosed_think_flags = [
        bool(s.metadata.get("has_unclosed_think_tag", False)) for s in samples
    ]

    if abnormal_parallel_tool_call_steps:
        stats_abnormal = compute_statistics(abnormal_parallel_tool_call_steps)
        log_dict |= dict_add_prefix(stats_abnormal, "tool_error/abnormal_parallel_tool_call_steps/")

    if repeated_query_counts:
        stats_repeated = compute_statistics(repeated_query_counts)
        log_dict |= dict_add_prefix(stats_repeated, "tool_error/repeated_query_count/")

    # Per-tool call statistics (browser.search / browser.open / browser.find)
    tool_search_counts = [
        int(s.metadata.get("tool_call_count_browser.search", 0)) for s in samples
    ]
    tool_open_counts = [
        int(s.metadata.get("tool_call_count_browser.open", 0)) for s in samples
    ]
    tool_find_counts = [
        int(s.metadata.get("tool_call_count_browser.find", 0)) for s in samples
    ]
    def _log_tool_stats(counts, prefix: str):
        stats = compute_statistics(counts)
        for key in ("mean", "max", "min"):
            if key in stats:
                log_dict[f"{prefix}{key}"] = stats[key]

    _log_tool_stats(tool_search_counts, "tool_calls/browser.search/")
    _log_tool_stats(tool_open_counts, "tool_calls/browser.open/")
    _log_tool_stats(tool_find_counts, "tool_calls/browser.find/")

    unclosed_think_count = sum(unclosed_think_flags)
    log_dict["rollout/unclosed_think_ratio"] = unclosed_think_count / n if n else 0.0

    no_tool_calls_flags = [
        bool(s.metadata.get("no_tool_calls", False)) for s in samples
    ]
    url_not_found_flags = [
        bool(s.metadata.get("had_url_not_found_error", False)) for s in samples
    ]
    navigation_error_flags = [
        bool(s.metadata.get("had_navigation_error", False)) for s in samples
    ]
    log_dict["tool_error/no_tool_calls_ratio"] = sum(no_tool_calls_flags) / n if n else 0.0
    log_dict["tool_error/url_not_found_ratio"] = sum(url_not_found_flags) / n if n else 0.0
    log_dict["tool_error/navigation_error_ratio"] = sum(navigation_error_flags) / n if n else 0.0
    log_dict["tool_error/any_tool_error_ratio"] = (
        sum(a or b or c for a, b, c in zip(no_tool_calls_flags, url_not_found_flags, navigation_error_flags)) / n if n else 0.0
    )

    # Format reward: format_score when sample has valid <answer> tag AND is not zero-advantage.
    format_score = float(getattr(args, "search_r1_format_score", 0.1))
    format_rewards = [
        format_score if (fv and not za) else 0.0
        for fv, za in zip(format_valid, zero_advantage_flags, strict=False)
    ]
    if format_rewards:
        log_dict["rollout/format_reward"] = sum(format_rewards) / len(format_rewards)

    # Outcome reward (EM score): read raw_reward from sample.reward dict set by reward_func.
    # Works for both OPD (search_r1_opd.reward_func) and non-OPD (search_agent.reward_func) paths.
    outcome_rewards = []
    for s in samples:
        r = s.reward
        if isinstance(r, dict):
            outcome_rewards.append(float(r.get("raw_reward", r.get("reward", 0.0))))
        elif isinstance(r, (int, float)):
            outcome_rewards.append(float(r))
    if outcome_rewards:
        log_dict["reward/outcome_reward"] = sum(outcome_rewards) / len(outcome_rewards)

    step = compute_rollout_step(args, rollout_id)
    log_dict["rollout/step"] = step
    logging_utils.log(args, log_dict, step_key="rollout/step")
    logger.info(f"search-r1 metrics {rollout_id}: {log_dict}")

    jsonl_dir = getattr(args, "rollout_jsonl_dir", None)
    if jsonl_dir:
        _save_jsonl(
            rollout_id, args, samples, turn_counts, format_valid, zero_advantage_flags,
            format_ok_answer_wrong_flags, jsonl_dir
        )

    return False


def _save_jsonl(
    rollout_id, args, samples, turn_counts, format_valid, zero_advantage_flags,
    format_ok_answer_wrong_flags, out_dir_str: str
):
    """Save rollout in JSONL: one file per rollout step + append to a single combined JSONL."""
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build records for this step
    records = []
    for sample, turns, has_fmt, zero_adv, fmt_ok_ans_wrong in zip(
        samples, turn_counts, format_valid, zero_advantage_flags, format_ok_answer_wrong_flags
    ):
        record = {
            "rollout_id": rollout_id,
            "prompt": sample.prompt,
            "response": sample.response,
            "label": sample.label,
            "reward": _serialize_reward(sample.reward),
            "status": sample.status.value,
            "response_length": sample.response_length,
            "effective_response_length": sample.effective_response_length,
            "num_tool_turns_for_metrics": turns,
            "format_valid": has_fmt,
            "zero_advantage": zero_adv,
            "format_ok_answer_wrong": fmt_ok_ans_wrong,
            "abnormal_parallel_tool_call_steps": int(sample.metadata.get("abnormal_parallel_tool_call_steps", 0)),
            "repeated_query_count": int(sample.metadata.get("repeated_query_count", 0)),
            "has_unclosed_think_tag": bool(sample.metadata.get("has_unclosed_think_tag", False)),
        }
        records.append(record)

    # 1) This step's own file (every step preserved)
    step_path = out_dir / f"rollout_{rollout_id:04d}.jsonl"
    with open(step_path, "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info(f"Saved {len(samples)} samples to {step_path}")

    # 2) Append to single JSONL so every step is in one file (每一步都保留)
    combined_path = out_dir / "rollout.jsonl"
    with open(combined_path, "a") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info(f"Appended {len(records)} records to {combined_path}")


def log_eval_rollout(rollout_id, args, data, extra_metrics):
    """Save eval rollouts to JSONL for cold-start data filtering.

    Registered via --custom-eval-rollout-log-function-path.
    Signature: log_eval_rollout_data(rollout_id, args, data, extra_metrics) -> bool

    data: dict[dataset_name, {"rewards": list, "samples": list[Sample], ...}]
    Saves to {rollout_jsonl_dir}/eval/ in a format compatible with
    compute_openresearcher_traj_em.py (fields: sample_idx, rollout_id, answer, response, reward, metadata).
    Returns False so default metric logging still runs.
    """
    jsonl_dir = getattr(args, "rollout_jsonl_dir", None)
    if not jsonl_dir:
        return False

    out_dir = Path(jsonl_dir) / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for dataset_name, dataset_data in data.items():
        samples = dataset_data.get("samples") or []
        rewards = dataset_data.get("rewards", [])
        for idx, sample in enumerate(samples):
            meta = sample.metadata if isinstance(sample.metadata, dict) else {}
            reward_val = rewards[idx] if idx < len(rewards) else sample.reward
            reward_val = _serialize_reward(reward_val)
            # Extract scalar reward for easy filtering (reward >= 1.0)
            if isinstance(reward_val, dict):
                scalar_reward = reward_val.get("raw_reward", reward_val.get("reward", None))
            else:
                scalar_reward = reward_val
            record = {
                "sample_idx": sample.index,
                "rollout_id": sample.group_index,
                "dataset": dataset_name,
                "answer": sample.label,
                "model_answer": meta.get("model_answer", ""),
                "status": sample.status.value if hasattr(sample.status, "value") else str(sample.status),
                "response": sample.response,
                "response_length": sample.response_length,
                "reward": scalar_reward,
                "metadata": {k: v for k, v in meta.items() if k != "rendered_prompt"},
            }
            records.append(record)

    step_path = out_dir / f"eval_{rollout_id:04d}.jsonl"
    combined_path = out_dir / "eval_rollout.jsonl"

    with open(step_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    with open(combined_path, "a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info(f"Saved {len(records)} eval rollout records to {step_path}")
    return False


def _serialize_reward(reward):
    """Serialize reward for JSONL; omit input_token_logprobs from meta_info to save space."""
    if reward is None:
        return None
    if isinstance(reward, (int, float)):
        return reward
    if isinstance(reward, dict):
        out = {}
        for k, v in reward.items():
            if k == "meta_info" and isinstance(v, dict):
                # Drop input_token_logprobs when writing to rollout log
                out[k] = {k2: _serialize_reward(v2) for k2, v2 in v.items() if k2 != "input_token_logprobs"}
            else:
                out[k] = _serialize_reward(v)
        return out
    return str(reward)
