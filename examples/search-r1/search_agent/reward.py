"""Reward function for the search agent."""

import random

from qa_em_format import em_check
from slime.utils.types import Sample

from .parsing import extract_exact_answer, has_valid_format


async def reward_func(args, sample, **kwargs):
    """Reward function supporting Exact Answer / \\boxed{} format.

    Format reward:  1.0 when response contains a valid Exact Answer block.
    Outcome reward: 1.0 when extracted answer matches ground truth via EM.
    Tool bonus:     when outcome==1, add a small per-tool-turn bonus (with cap).
    Total reward:   outcome_reward + format_score * format_reward + success_tool_bonus
    """
    if not isinstance(sample, Sample):
        raise TypeError("Sample must be an instance of Sample class.")

    zero_adv = False
    if hasattr(sample, "metadata") and isinstance(sample.metadata, dict):
        if "zero_advantage" in sample.metadata:
            zero_adv = bool(sample.metadata["zero_advantage"])
        else:
            finish_reason = sample.metadata.get("finish_reason")
            exceeded_limit = sample.metadata.get("exceeded_search_step_limit", False)
            zero_adv = finish_reason == "turns" or exceeded_limit

    if zero_adv and getattr(args, "search_r1_zero_advantage_return_zero", True):
        if not isinstance(sample.metadata, dict):
            sample.metadata = {}
        n_tool_turns = int(sample.metadata.get("num_tool_turns", 0))
        sample.metadata["search_r1_raw_reward"] = 0.0
        sample.metadata["search_r1_total_reward"] = 0.0
        sample.metadata["search_r1_format_reward"] = 0.0
        sample.metadata["search_r1_success_tool_bonus"] = 0.0
        sample.metadata["success_mask"] = False
        sample.metadata["tool_calls/positive_tool_calling"] = 0
        sample.metadata["tool_calls/negative_tool_calling"] = n_tool_turns
        sample.metadata["tool_calls/positive_sample_count"] = 0
        sample.metadata["tool_calls/negative_sample_count"] = 1
        return {"reward": 0.0, "raw_reward": 0.0, "format_reward": 0.0, "success_tool_bonus": 0.0}

    ground_truth = sample.label["ground_truth"]
    response = sample.response

    do_print = random.randint(1, 64) == 1
    if do_print:
        print("--------------------------------")
        print(f"Golden answers: {ground_truth['target']}")
        print(f"Response: {response}")

    fmt_valid = has_valid_format(response)
    extracted = extract_exact_answer(response)
    n_tool_turns = int(sample.metadata.get("num_tool_turns", 0)) if isinstance(sample.metadata, dict) else 0
    used_tool_call = n_tool_turns >= 1
    tool_calls_all_correct = True
    if hasattr(sample, "metadata") and isinstance(sample.metadata, dict):
        tool_calls_all_correct = (
            int(sample.metadata.get("abnormal_parallel_tool_call_steps", 0)) == 0
            and int(sample.metadata.get("repeated_query_count", 0)) == 0
            and int(sample.metadata.get("tool_call_count_other", 0)) == 0
            and not bool(sample.metadata.get("had_search_404_error", False))
        )

    if do_print:
        print(f"Format valid: {fmt_valid}")
        print(f"Extracted answer: {extracted!r}")
        print(f"Tool calls used: {n_tool_turns}")
        print(f"Tool calls all correct: {tool_calls_all_correct}")

    if not used_tool_call:
        outcome_reward = 0.0
        format_reward = 0.0
        if do_print:
            print("Score: 0.0 (no tool calling)")
    elif not fmt_valid or not extracted:
        outcome_reward = 0.0
        format_reward = 0.0
        if do_print:
            print("Score: 0.0 (no valid Exact Answer block)")
    else:
        format_reward = 1.0 if (tool_calls_all_correct and used_tool_call) else 0.0
        if em_check(extracted, ground_truth["target"]):
            outcome_reward = 1.0
            if do_print:
                print("Outcome reward: 1.0 (correct EM)")
        else:
            outcome_reward = 0.0
            if do_print:
                print("Outcome reward: 0.0 (wrong EM)")

    format_score = getattr(args, "search_r1_format_score", 0.2)
    bonus_per_turn = getattr(args, "search_r1_success_tool_bonus_per_turn", 0.0)
    bonus_cap = int(getattr(args, "search_r1_success_tool_bonus_cap", 3) or 0)
    effective_tool_turns = max(0, n_tool_turns)
    if bonus_cap > 0:
        effective_tool_turns = min(effective_tool_turns, bonus_cap)
    success_tool_bonus = float(bonus_per_turn) * float(effective_tool_turns) if outcome_reward == 1.0 else 0.0

    total_reward = outcome_reward + format_score * format_reward + success_tool_bonus
    weighted_format_reward = float(format_reward) * format_score

    if not isinstance(sample.metadata, dict):
        sample.metadata = {}
    sample.metadata["search_r1_raw_reward"] = float(outcome_reward)
    sample.metadata["search_r1_total_reward"] = float(total_reward)
    sample.metadata["search_r1_format_reward"] = weighted_format_reward
    sample.metadata["search_r1_success_tool_bonus"] = float(success_tool_bonus)
    sample.metadata["search_r1_success_tool_turns_counted"] = int(effective_tool_turns if outcome_reward == 1.0 else 0)

    if do_print and outcome_reward == 1.0:
        print(f"Success tool bonus: {success_tool_bonus:.4f} (turns={effective_tool_turns}, cap={bonus_cap})")

    sample.metadata["success_mask"] = float(outcome_reward) == 1.0
    if outcome_reward == 1.0:
        sample.metadata["tool_calls/positive_tool_calling"] = n_tool_turns
        sample.metadata["tool_calls/negative_tool_calling"] = 0
        sample.metadata["tool_calls/positive_sample_count"] = 1
        sample.metadata["tool_calls/negative_sample_count"] = 0
    else:
        sample.metadata["tool_calls/positive_tool_calling"] = 0
        sample.metadata["tool_calls/negative_tool_calling"] = n_tool_turns
        sample.metadata["tool_calls/positive_sample_count"] = 0
        sample.metadata["tool_calls/negative_sample_count"] = 1

    return {
        "reward": total_reward,
        "raw_reward": float(outcome_reward),
        "format_reward": weighted_format_reward,
        "success_tool_bonus": float(success_tool_bonus),
    }
