"""Reward function for the search agent."""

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

    if not isinstance(sample.metadata, dict):
        sample.metadata = {}
    metadata = sample.metadata

    ground_truth = sample.label["ground_truth"]
    response = sample.response
    n_tool_turns = int(metadata.get("num_tool_turns", 0))
    fmt_valid = has_valid_format(response)
    extracted = extract_exact_answer(response)
    used_tool_call = n_tool_turns >= 1

    # zero_advantage is redefined as error_case:
    # predefined hard/invalid scenarios that should be treated as zero-adv.
    error_case_reasons: list[str] = []
    if bool(metadata.get("error_case", False)):
        error_case_reasons.append("metadata.error_case")
    if bool(metadata.get("zero_advantage", False)):
        error_case_reasons.append("metadata.zero_advantage")
    if metadata.get("finish_reason") == "turns":
        error_case_reasons.append("finish_reason.turns")
    if bool(metadata.get("exceeded_search_step_limit", False)):
        error_case_reasons.append("exceeded_search_step_limit")
    if not used_tool_call:
        error_case_reasons.append("no_tool_calls")
    if (not fmt_valid) or (not extracted):
        error_case_reasons.append("invalid_or_missing_answer_block")
    if int(metadata.get("abnormal_parallel_tool_call_steps", 0)) > 0:
        error_case_reasons.append("abnormal_parallel_tool_calls")
    if int(metadata.get("repeated_query_count", 0)) > 0:
        error_case_reasons.append("repeated_query")
    if bool(metadata.get("had_search_404_error", False)) or bool(metadata.get("had_url_not_found_error", False)):
        error_case_reasons.append("url_not_found")
    if bool(metadata.get("had_navigation_error", False)):
        error_case_reasons.append("navigation_error")

    error_case = len(error_case_reasons) > 0
    metadata["error_case"] = error_case
    metadata["error_case_reasons"] = sorted(set(error_case_reasons))
    # Backward-compatible alias for downstream consumers.
    metadata["zero_advantage"] = error_case

    force_zero_format = error_case and getattr(args, "search_r1_zero_advantage_return_zero", True)

    # Keep rollout logs readable: full responses can be thousands of tokens.
    do_print = False
    if do_print:
        print("--------------------------------")
        print(f"Golden answers: {ground_truth['target']}")
        print(f"Response: {response}")

    tool_calls_all_correct = (
        int(metadata.get("abnormal_parallel_tool_call_steps", 0)) == 0
        and int(metadata.get("repeated_query_count", 0)) == 0
        and int(metadata.get("tool_call_count_other", 0)) == 0
        and not bool(metadata.get("had_search_404_error", False))
        and not bool(metadata.get("had_url_not_found_error", False))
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

    if force_zero_format:
        outcome_reward = 0.0
        format_reward = 0.0

    format_score = getattr(args, "search_r1_format_score", 0.2)
    bonus_per_turn = getattr(args, "search_r1_success_tool_bonus_per_turn", 0.0)
    bonus_cap = int(getattr(args, "search_r1_success_tool_bonus_cap", 3) or 0)
    effective_tool_turns = max(0, n_tool_turns)
    if bonus_cap > 0:
        effective_tool_turns = min(effective_tool_turns, bonus_cap)
    success_tool_bonus = float(bonus_per_turn) * float(effective_tool_turns) if outcome_reward == 1.0 else 0.0

    total_reward = outcome_reward + format_score * format_reward + success_tool_bonus
    weighted_format_reward = float(format_reward) * format_score

    metadata["search_r1_raw_reward"] = float(outcome_reward)
    metadata["search_r1_total_reward"] = float(total_reward)
    metadata["search_r1_format_reward"] = weighted_format_reward
    metadata["search_r1_success_tool_bonus"] = float(success_tool_bonus)
    metadata["search_r1_success_tool_turns_counted"] = int(effective_tool_turns if outcome_reward == 1.0 else 0)

    if do_print and outcome_reward == 1.0:
        print(f"Success tool bonus: {success_tool_bonus:.4f} (turns={effective_tool_turns}, cap={bonus_cap})")

    metadata["success_mask"] = float(outcome_reward) == 1.0
    if outcome_reward == 1.0:
        metadata["tool_calls/positive_tool_calling"] = n_tool_turns
        metadata["tool_calls/negative_tool_calling"] = 0
        metadata["tool_calls/positive_sample_count"] = 1
        metadata["tool_calls/negative_sample_count"] = 0
    else:
        metadata["tool_calls/positive_tool_calling"] = 0
        metadata["tool_calls/negative_tool_calling"] = n_tool_turns
        metadata["tool_calls/positive_sample_count"] = 0
        metadata["tool_calls/negative_sample_count"] = 1

    # Score V(S_k) = mean log P(gold | prefix_k) for each prefix and cache in metadata.
    # Used by post_process_rewards → compute_and_store_turn_advantages when turn reward is enabled.
    is_eval_rollout = bool(metadata.get("is_eval_rollout", False))
    if getattr(args, "search_r1_use_turn_reward", False) and not is_eval_rollout:
        try:
            from .turn_reward import score_and_store_turn_values
            await score_and_store_turn_values(args, sample)
        except Exception as _tr_exc:
            print(f"[TurnReward] score_and_store_turn_values failed: {_tr_exc}")

    return {
        "reward": total_reward,
        "raw_reward": float(outcome_reward),
        "format_reward": weighted_format_reward,
        "success_tool_bonus": float(success_tool_bonus),
    }
