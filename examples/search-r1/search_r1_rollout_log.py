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


def _extract_outcome_reward(sample: Sample) -> float:
    """Extract Search-R1 outcome reward (EM-like success signal) from sample.reward."""
    metadata = sample.metadata if isinstance(getattr(sample, "metadata", None), dict) else {}
    if "search_r1_raw_reward" in metadata and isinstance(metadata["search_r1_raw_reward"], (int, float)):
        return float(metadata["search_r1_raw_reward"])

    reward = getattr(sample, "reward", None)
    if isinstance(reward, dict):
        for key in ("raw_reward", "outcome_reward", "reward", "value", "score"):
            val = reward.get(key, None)
            if isinstance(val, (int, float)):
                return float(val)
        return 0.0
    if isinstance(reward, (int, float)):
        return float(reward)
    return 0.0


def _log_value_group_metrics(args, samples, log_dict: dict) -> None:
    """Log turn-value diagnostics split by sample outcome under `value/*` metrics.

    Turn count stats are read directly from metadata produced by turn-advantage
    computation (no re-computation in logger).
    """
    def _new_group_stats() -> dict:
        return {
            "sample_count": 0,
            "positive_turn_count_total": 0,
            "negative_turn_count_total": 0,
            "zero_turn_count_total": 0,
            "delta_sn_s0_sum": 0.0,
            "v_n_sum": 0.0,
            "delta_v_first_sum": 0.0,
            "delta_v_last_sum": 0.0,
            "delta_v_first_adj_sum": 0.0,
            "delta_v_last_adj_sum": 0.0,
            "delta_v_first_count": 0,
            "delta_v_last_count": 0,
            "delta_v_first_adj_count": 0,
            "delta_v_last_adj_count": 0,
            "top_p_delta_v_sum": 0.0,
            "top_p_delta_v_count": 0,
            "top_p_delta_v_turn_weighted_sum": 0.0,
            "top_p_delta_v_turn_total": 0,
            "top_p_selected_turn_sum": 0,
            "top_p_selected_sample_count": 0,
            "first_action_pos_count": 0,
            "first_action_total": 0,
            "last_action_pos_count": 0,
            "last_action_total": 0,
            "answer_tail_adv_sum": 0.0,
            "answer_tail_adv_abs_sum": 0.0,
            "answer_tail_adv_count": 0,
            "answer_tail_value_sum": 0.0,
            "answer_tail_value_count": 0,
        }

    groups = {
        "all": _new_group_stats(),
        "positive": _new_group_stats(),
        "negative": _new_group_stats(),
    }

    for sample in samples:
        metadata = sample.metadata if isinstance(getattr(sample, "metadata", None), dict) else {}
        if int(metadata.get("search_r1_turn_value_mean_valid", 0)) <= 0:
            continue

        outcome_reward = _extract_outcome_reward(sample)
        group_names = ["all", "positive" if outcome_reward >= 1.0 else "negative"]

        pos_turn_count = metadata.get("search_r1_positive_turn_count")
        neg_turn_count = metadata.get("search_r1_negative_turn_count")
        zero_turn_count = metadata.get("search_r1_zero_turn_count")
        total_turn_count = metadata.get("search_r1_turn_count_for_value")

        pos_turn_count = int(pos_turn_count) if isinstance(pos_turn_count, int) else 0
        neg_turn_count = int(neg_turn_count) if isinstance(neg_turn_count, int) else 0
        if isinstance(zero_turn_count, int):
            zero_turn_count = int(zero_turn_count)
        elif isinstance(total_turn_count, int) and total_turn_count >= (pos_turn_count + neg_turn_count):
            zero_turn_count = int(total_turn_count) - pos_turn_count - neg_turn_count
        else:
            zero_turn_count = 0

        for group_name in group_names:
            group = groups[group_name]
            group["sample_count"] += 1

            group["positive_turn_count_total"] += int(pos_turn_count)
            group["negative_turn_count_total"] += int(neg_turn_count)
            group["zero_turn_count_total"] += int(zero_turn_count)
            group["delta_sn_s0_sum"] += float(metadata.get("search_r1_v_gain_sn_s0", 0.0))
            group["v_n_sum"] += float(metadata.get("search_r1_turn_value_sn", 0.0))

            # Raw delta_v (first / last tool-calling turn).
            if "search_r1_delta_v_first" in metadata:
                group["delta_v_first_sum"] += float(metadata["search_r1_delta_v_first"])
                group["delta_v_first_count"] += 1
            if "search_r1_delta_v_last" in metadata:
                group["delta_v_last_sum"] += float(metadata["search_r1_delta_v_last"])
                group["delta_v_last_count"] += 1

            # Adjusted delta_v (remaining-space normalised, or raw when mode != remaining_space).
            if "search_r1_delta_v_first_adj" in metadata:
                group["delta_v_first_adj_sum"] += float(metadata["search_r1_delta_v_first_adj"])
                group["delta_v_first_adj_count"] += 1
            if "search_r1_delta_v_last_adj" in metadata:
                group["delta_v_last_adj_sum"] += float(metadata["search_r1_delta_v_last_adj"])
                group["delta_v_last_adj_count"] += 1

            # Mean delta_v over top-p selected turns (top_ratio after per-rollout selection).
            if int(metadata.get("search_r1_top_p_delta_v_mean_valid", 0)) > 0:
                top_p_delta_v_mean = metadata.get("search_r1_top_p_delta_v_mean")
                top_p_delta_v_selected_count = metadata.get("search_r1_top_p_delta_v_selected_count")
                if isinstance(top_p_delta_v_mean, (int, float)):
                    group["top_p_delta_v_sum"] += float(top_p_delta_v_mean)
                    group["top_p_delta_v_count"] += 1
                    if isinstance(top_p_delta_v_selected_count, (int, float)) and float(top_p_delta_v_selected_count) > 0:
                        selected_count = int(top_p_delta_v_selected_count)
                        group["top_p_delta_v_turn_weighted_sum"] += float(top_p_delta_v_mean) * selected_count
                        group["top_p_delta_v_turn_total"] += selected_count
                        group["top_p_selected_turn_sum"] += selected_count
                        group["top_p_selected_sample_count"] += 1

            # Positive ratio of first / last action (post-projection final advantage).
            if "search_r1_first_action_adv" in metadata:
                group["first_action_total"] += 1
                if float(metadata["search_r1_first_action_adv"]) > 0.0:
                    group["first_action_pos_count"] += 1
            if "search_r1_last_action_adv" in metadata:
                group["last_action_total"] += 1
                if float(metadata["search_r1_last_action_adv"]) > 0.0:
                    group["last_action_pos_count"] += 1

            # Final answer-tail turn advantage (if enabled and valid).
            if int(metadata.get("search_r1_answer_tail_adv_valid", 0)) > 0 and "search_r1_answer_tail_adv" in metadata:
                answer_tail_adv = float(metadata["search_r1_answer_tail_adv"])
                group["answer_tail_adv_sum"] += answer_tail_adv
                group["answer_tail_adv_abs_sum"] += abs(answer_tail_adv)
                group["answer_tail_adv_count"] += 1

            # Final answer-tail teacher value V(s_{n+1}) (if available and valid).
            if int(metadata.get("search_r1_answer_tail_value_valid", 0)) > 0 and "search_r1_answer_tail_value" in metadata:
                group["answer_tail_value_sum"] += float(metadata["search_r1_answer_tail_value"])
                group["answer_tail_value_count"] += 1

    for group_name, group in groups.items():
        sample_count = int(group["sample_count"])
        if sample_count <= 0:
            continue
        prefix = f"value/{group_name}/"
        log_dict[f"{prefix}positive_turn_count_mean"] = float(group["positive_turn_count_total"]) / sample_count
        log_dict[f"{prefix}negative_turn_count_mean"] = float(group["negative_turn_count_total"]) / sample_count
        log_dict[f"{prefix}zero_turn_count_mean"] = float(group["zero_turn_count_total"]) / sample_count
        log_dict[f"{prefix}delta_sn_s0_mean"] = float(group["delta_sn_s0_sum"]) / sample_count
        log_dict[f"{prefix}v_n_mean"] = float(group["v_n_sum"]) / sample_count
        if group["delta_v_first_count"] > 0:
            log_dict[f"{prefix}delta_v_first_raw"] = group["delta_v_first_sum"] / group["delta_v_first_count"]
        if group["delta_v_last_count"] > 0:
            log_dict[f"{prefix}delta_v_last_raw"] = group["delta_v_last_sum"] / group["delta_v_last_count"]
        if group["delta_v_first_adj_count"] > 0:
            log_dict[f"{prefix}delta_v_first_adj"] = group["delta_v_first_adj_sum"] / group["delta_v_first_adj_count"]
        if group["delta_v_last_adj_count"] > 0:
            log_dict[f"{prefix}delta_v_last_adj"] = group["delta_v_last_adj_sum"] / group["delta_v_last_adj_count"]
        if group["top_p_delta_v_count"] > 0:
            log_dict[f"{prefix}delta_v_top_p_mean"] = group["top_p_delta_v_sum"] / group["top_p_delta_v_count"]
        if group["top_p_delta_v_turn_total"] > 0:
            log_dict[f"{prefix}delta_v_top_p_turn_weighted_mean"] = (
                group["top_p_delta_v_turn_weighted_sum"] / group["top_p_delta_v_turn_total"]
            )
        if group["top_p_selected_sample_count"] > 0:
            log_dict[f"{prefix}top_p_valid_turn_mean"] = (
                float(group["top_p_selected_turn_sum"]) / float(group["top_p_selected_sample_count"])
            )
        if group["first_action_total"] > 0:
            log_dict[f"{prefix}first_action_pos_ratio"] = group["first_action_pos_count"] / group["first_action_total"]
        if group["last_action_total"] > 0:
            log_dict[f"{prefix}last_action_pos_ratio"] = group["last_action_pos_count"] / group["last_action_total"]
        answer_tail_adv_count = int(group["answer_tail_adv_count"])
        if answer_tail_adv_count > 0:
            log_dict[f"{prefix}answer_tail_adv_mean"] = (
                float(group["answer_tail_adv_sum"]) / float(answer_tail_adv_count)
            )
            log_dict[f"{prefix}answer_tail_adv_abs_mean"] = (
                float(group["answer_tail_adv_abs_sum"]) / float(answer_tail_adv_count)
            )
        answer_tail_value_count = int(group["answer_tail_value_count"])
        if answer_tail_value_count > 0:
            v_answer = float(group["answer_tail_value_sum"]) / float(answer_tail_value_count)
            log_dict[f"{prefix}v_answer"] = v_answer


def _log_adv_weight_group_metrics(samples, log_dict: dict) -> None:
    """Log turn-weight diagnostics under `adv_weight/*`.

    Groups:
      - all: all samples with valid turn weights
      - positive: samples with base advantage A_g > 0
      - negative: samples with base advantage A_g < 0
    """
    groups = {
        "all": {
            "sample_count": 0,
            "turn_mean_sum": 0.0,
            "first_turn_mean_sum": 0.0,
            "last_turn_mean_sum": 0.0,
        },
        "positive": {
            "sample_count": 0,
            "turn_mean_sum": 0.0,
            "first_turn_mean_sum": 0.0,
            "last_turn_mean_sum": 0.0,
        },
        "negative": {
            "sample_count": 0,
            "turn_mean_sum": 0.0,
            "first_turn_mean_sum": 0.0,
            "last_turn_mean_sum": 0.0,
        },
    }

    for sample in samples:
        metadata = sample.metadata if isinstance(getattr(sample, "metadata", None), dict) else {}
        if int(metadata.get("search_r1_turn_weight_valid", 0)) <= 0:
            continue

        turn_mean = metadata.get("search_r1_turn_weight_mean")
        first_turn = metadata.get("search_r1_turn_weight_first")
        last_turn = metadata.get("search_r1_turn_weight_last")
        if not all(isinstance(v, (int, float)) for v in (turn_mean, first_turn, last_turn)):
            continue

        group_names = ["all"]
        base_adv = metadata.get("search_r1_turn_base_adv")
        if isinstance(base_adv, (int, float)):
            if float(base_adv) > 0.0:
                group_names.append("positive")
            elif float(base_adv) < 0.0:
                group_names.append("negative")

        for group_name in group_names:
            g = groups[group_name]
            g["sample_count"] += 1
            g["turn_mean_sum"] += float(turn_mean)
            g["first_turn_mean_sum"] += float(first_turn)
            g["last_turn_mean_sum"] += float(last_turn)

    for group_name, group in groups.items():
        sample_count = int(group["sample_count"])
        if sample_count <= 0:
            continue
        prefix = f"adv_weight/{group_name}/"
        log_dict[f"{prefix}sample_count"] = float(sample_count)
        turn_mean = float(group["turn_mean_sum"]) / sample_count
        first_turn_mean = float(group["first_turn_mean_sum"]) / sample_count
        last_turn_mean = float(group["last_turn_mean_sum"]) / sample_count
        log_dict[f"{prefix}turn_mean"] = turn_mean
        log_dict[f"{prefix}first_turn_mean"] = first_turn_mean
        log_dict[f"{prefix}last_turn_mean"] = last_turn_mean
        if abs(last_turn_mean) > 1e-12:
            log_dict[f"{prefix}first_over_last"] = first_turn_mean / last_turn_mean


def log_rollout(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    """Log turn-count metrics, format-invalid ratio (aligned with error-case samples), and save rollout data as JSONL.

    Returns False so the default rollout metrics are still logged.
    """
    turn_counts = [_count_tool_turns(s) for s in samples]
    # format_invalid_ratio = ratio of error-case samples (same definition as in training).
    # Prefer metadata to avoid regex scan. error_case is canonical; zero_advantage is alias.
    if all(
        isinstance(getattr(s, "metadata", None), dict)
        and ("error_case" in s.metadata or "zero_advantage" in s.metadata)
        for s in samples
    ):
        zero_advantage_flags = [
            bool(s.metadata.get("error_case", s.metadata.get("zero_advantage", False)))
            for s in samples
        ]
        format_valid = [not z for z in zero_advantage_flags]
    else:
        zero_advantage_flags = [
            bool(s.metadata.get("error_case", s.metadata.get("zero_advantage", False)))
            if (
                isinstance(getattr(s, "metadata", None), dict)
                and ("error_case" in s.metadata or "zero_advantage" in s.metadata)
            )
            else not _has_valid_format(s)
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
    log_dict["rollout/error_case_ratio"] = format_invalid_count / n if n else 0.0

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
    outcome_rewards = [_extract_outcome_reward(s) for s in samples]
    if outcome_rewards:
        log_dict["reward/outcome_reward"] = sum(outcome_rewards) / len(outcome_rewards)
    _log_value_group_metrics(args, samples, log_dict)
    value_attempted = [
        s.metadata for s in samples
        if isinstance(getattr(s, "metadata", None), dict)
        and int(s.metadata.get("search_r1_turn_value_attempted", 0)) > 0
    ]
    if value_attempted:
        valid_count = sum(int(md.get("search_r1_turn_value_mean_valid", 0)) > 0 for md in value_attempted)
        denom = float(len(value_attempted))
        log_dict["value/turn_value_valid_sample_ratio"] = float(valid_count) / denom
    turn_adv_mode = str(getattr(args,"search_r1_turn_adv_mode", "mask")).lower()
    use_weighting_metrics = (
        turn_adv_mode == "value_reweight"
        or bool(getattr(args, "search_r1_turn_adv_value_scale", False))
    )
    if use_weighting_metrics:
        _log_adv_weight_group_metrics(samples, log_dict)

    # Turn value gain diagnostics: first vs. last tool-calling turn.
    # delta_v_first = V(S_1) - V(S_0): information gain of the first search turn.
    # delta_v_last  = V(S_n) - V(S_{n-1}): marginal gain of the last search turn.
    # A widening gap indicates diminishing returns in later turns, which can cause
    # the model to learn to stop early when group_mean normalization is used.
    delta_v_first_vals = [
        float(s.metadata["search_r1_delta_v_first"])
        for s in samples
        if isinstance(getattr(s, "metadata", None), dict) and "search_r1_delta_v_first" in s.metadata
    ]
    delta_v_last_vals = [
        float(s.metadata["search_r1_delta_v_last"])
        for s in samples
        if isinstance(getattr(s, "metadata", None), dict) and "search_r1_delta_v_last" in s.metadata
    ]
    if delta_v_first_vals:
        log_dict["advantage/delta_v_first_raw"] = sum(delta_v_first_vals) / len(delta_v_first_vals)
    if delta_v_last_vals:
        log_dict["advantage/delta_v_last_raw"] = sum(delta_v_last_vals) / len(delta_v_last_vals)

    # Adjusted delta_v (remaining-space normalised, or raw when mode != remaining_space).
    delta_v_first_adj_vals = [
        float(s.metadata["search_r1_delta_v_first_adj"])
        for s in samples
        if isinstance(getattr(s, "metadata", None), dict) and "search_r1_delta_v_first_adj" in s.metadata
    ]
    delta_v_last_adj_vals = [
        float(s.metadata["search_r1_delta_v_last_adj"])
        for s in samples
        if isinstance(getattr(s, "metadata", None), dict) and "search_r1_delta_v_last_adj" in s.metadata
    ]
    if delta_v_first_adj_vals:
        log_dict["advantage/delta_v_first_adj"] = sum(delta_v_first_adj_vals) / len(delta_v_first_adj_vals)
    if delta_v_last_adj_vals:
        log_dict["advantage/delta_v_last_adj"] = sum(delta_v_last_adj_vals) / len(delta_v_last_adj_vals)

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
        metadata = sample.metadata if isinstance(getattr(sample, "metadata", None), dict) else {}
        turn_values = metadata.get("search_r1_turn_values")
        if isinstance(turn_values, list):
            serialized_turn_values = [float(v) for v in turn_values]
        else:
            serialized_turn_values = []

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
            "error_case": zero_adv,
            "format_ok_answer_wrong": fmt_ok_ans_wrong,
            "abnormal_parallel_tool_call_steps": int(metadata.get("abnormal_parallel_tool_call_steps", 0)),
            "repeated_query_count": int(metadata.get("repeated_query_count", 0)),
            "has_unclosed_think_tag": bool(metadata.get("has_unclosed_think_tag", False)),
            # Full per-prefix value list: V(S_0), V(S_1), ..., V(S_n).
            "search_r1_turn_values": serialized_turn_values,
        }
        records.append(record)

    # 1) This step's own file (every step preserved)
    step_path = out_dir / f"rollout_{rollout_id:04d}.jsonl"
    with open(step_path, "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info(f"Saved {len(samples)} samples to {step_path}")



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
