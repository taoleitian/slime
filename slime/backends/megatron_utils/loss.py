from argparse import Namespace
from collections.abc import Callable, Iterator
from typing import Any

import torch
import torch.distributed as dist
from megatron.core import mpu
from torch.utils.checkpoint import checkpoint

from slime.utils.distributed_utils import distributed_masked_whiten
from slime.utils.misc import load_function
from slime.utils.ppo_utils import (
    calculate_log_probs_and_entropy,
    compute_approx_kl,
    compute_gspo_kl,
    compute_opsm_mask,
    compute_policy_loss,
    get_advantages_and_returns_batch,
    get_grpo_returns,
    get_reinforce_plus_plus_baseline_advantages,
    get_reinforce_plus_plus_returns,
)
from slime.utils.types import RolloutBatch

from .cp_utils import all_gather_with_cp, get_logits_and_tokens_offset_with_cp, get_sum_of_sample_mean


def _is_primary_debug_rank() -> bool:
    """Only print verbose OPD debug logs once in distributed runs."""
    try:
        return (
            mpu.get_tensor_model_parallel_rank() == 0
            and mpu.get_data_parallel_rank(with_context_parallel=True) == 0
            and mpu.is_pipeline_last_stage()
        )
    except Exception:
        return True


def _select_top_p_group_reverse_kl(group_vals: torch.Tensor, *, args: Namespace) -> torch.Tensor:
    """Select top-p reverse-KL tokens within one group (tool/non-tool/answer)."""
    if group_vals.numel() == 0:
        return group_vals

    top_p = float(getattr(args, "opd_split_alpha_top_p", 1.0))
    if top_p >= 1.0:
        return group_vals

    n = group_vals.numel()
    k = max(int(top_p * n), 1)
    k = min(k, n)
    topk_vals, _ = torch.topk(group_vals, k, largest=True)
    return topk_vals




def _aggregate_non_tool_reverse_kl(
    non_tool_vals: torch.Tensor,
) -> torch.Tensor:
    """Aggregate reverse KL over non-tool-calling tokens using masked mean."""
    if non_tool_vals.numel() == 0:
        return torch.zeros((), device=non_tool_vals.device, dtype=non_tool_vals.dtype)
    return non_tool_vals.mean()


def _compute_opd_loss_assistant_only(
    args: Namespace,
    batch: RolloutBatch,
    student_log_probs: list[torch.Tensor],
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor] | None:
    teacher_log_probs = batch.get("teacher_log_probs")
    if teacher_log_probs is None:
        return None

    loss_masks = batch.get("loss_masks")
    if loss_masks is None:
        return None

    opd_mode = str(getattr(args, "opd_mode", "naive"))
    tool_call_masks = batch.get("opd_tool_call_masks")
    answer_masks = batch.get("opd_answer_masks") if getattr(args, "opd_use_answer_kl", False) else None
    alpha = float(getattr(args, "opd_tool_kl_alpha", 0.5))
    answer_alpha = float(getattr(args, "opd_answer_kl_alpha", 0.0))

    reverse_kl_for_penalty_list = []
    assistant_token_count = student_log_probs[0].new_zeros(())
    for i, student_log_prob in enumerate(student_log_probs):
        teacher_log_prob = teacher_log_probs[i].to(device=student_log_prob.device, dtype=student_log_prob.dtype)
        reverse_kl = student_log_prob - teacher_log_prob
        base_mask = loss_masks[i].to(device=reverse_kl.device).float()
        assistant_mask = base_mask > 0
        assistant_token_count = assistant_token_count + assistant_mask.float().sum()

        if opd_mode == "split_alpha":
            if tool_call_masks is not None:
                raw_tool_mask = tool_call_masks[i].to(device=reverse_kl.device).bool()
                if raw_tool_mask.shape != assistant_mask.shape:
                    min_len = min(raw_tool_mask.numel(), assistant_mask.numel())
                    tool_mask = torch.zeros_like(assistant_mask)
                    if min_len > 0:
                        tool_mask[:min_len] = raw_tool_mask[:min_len]
                else:
                    tool_mask = raw_tool_mask
            else:
                tool_mask = torch.zeros_like(assistant_mask)

            tool_mask = tool_mask & assistant_mask
            use_answer_kl = getattr(args, "opd_use_answer_kl", False) and answer_masks is not None
            if use_answer_kl:
                raw_answer_mask = answer_masks[i].to(device=reverse_kl.device).bool()
                if raw_answer_mask.shape != assistant_mask.shape:
                    min_len = min(raw_answer_mask.numel(), assistant_mask.numel())
                    aligned_answer_mask = torch.zeros_like(assistant_mask)
                    if min_len > 0:
                        aligned_answer_mask[:min_len] = raw_answer_mask[:min_len]
                else:
                    aligned_answer_mask = raw_answer_mask
                answer_mask = aligned_answer_mask & assistant_mask & (~tool_mask)
                non_tool_mask = assistant_mask & (~tool_mask) & (~answer_mask)
            else:
                answer_mask = torch.zeros_like(assistant_mask)
                non_tool_mask = assistant_mask & (~tool_mask)
            tool_vals = _select_top_p_group_reverse_kl(reverse_kl[tool_mask], args=args)
            answer_vals = reverse_kl[answer_mask]
            non_tool_vals = _select_top_p_group_reverse_kl(reverse_kl[non_tool_mask], args=args)
            has_tool = tool_vals.numel() > 0
            has_answer = use_answer_kl and answer_vals.numel() > 0
            has_non_tool = non_tool_vals.numel() > 0

            weighted_terms = []
            weight_sum = 0.0
            if has_tool and alpha > 0.0:
                weighted_terms.append(alpha * tool_vals.mean())
                weight_sum += alpha
            if has_answer and answer_alpha > 0.0:
                weighted_terms.append(answer_alpha * answer_vals.mean())
                weight_sum += answer_alpha
            residual_alpha = max(0.0, 1.0 - alpha - answer_alpha)
            if has_non_tool and residual_alpha > 0.0:
                non_tool_agg = _aggregate_non_tool_reverse_kl(non_tool_vals)
                weighted_terms.append(residual_alpha * non_tool_agg)
                weight_sum += residual_alpha

            if weighted_terms and weight_sum > 0.0:
                split_alpha_sample_loss = sum(weighted_terms) / weight_sum
            elif has_non_tool:
                split_alpha_sample_loss = _aggregate_non_tool_reverse_kl(non_tool_vals)
            elif has_answer:
                split_alpha_sample_loss = answer_vals.mean()
            elif has_tool:
                split_alpha_sample_loss = tool_vals.mean()
            else:
                split_alpha_sample_loss = torch.zeros((), device=reverse_kl.device, dtype=reverse_kl.dtype)

            reverse_kl_for_penalty = split_alpha_sample_loss * base_mask
        else:
            reverse_kl_for_penalty = reverse_kl

        reverse_kl_for_penalty_list.append(reverse_kl_for_penalty)

    opd_reverse_kl = torch.cat(reverse_kl_for_penalty_list, dim=0)
    opd_loss_assistant_only = float(args.opd_kl_coef) * sum_of_sample_mean(opd_reverse_kl)
    return opd_loss_assistant_only, assistant_token_count.detach()


def _extract_success_mask_from_rollout_data(rollout_data: RolloutBatch, num_samples: int) -> list[bool]:
    """Return per-local-sample success mask from outcome/raw reward signals."""
    if num_samples == 0:
        return []

    # Prefer explicit mask from rollout (e.g. Search-R1 `reward_func` where outcome==1 marks success_mask True).
    sm = rollout_data.get("success_mask")
    if isinstance(sm, list) and len(sm) > 0:
        if len(sm) == num_samples:
            return [bool(x) for x in sm]
        partition = rollout_data.get("partition")
        if isinstance(partition, list) and len(partition) == num_samples:
            return [bool(sm[j]) for j in partition if j < len(sm)]

    reward_candidates = (
        rollout_data.get("outcome_reward"),
        rollout_data.get("outcome_rewards"),
        rollout_data.get("raw_reward"),
    )
    reward_list = next((x for x in reward_candidates if isinstance(x, list) and len(x) > 0), None)
    if reward_list is None:
        return [False] * num_samples

    # raw_reward may be global (unsplit) while local tensors are DP-partitioned.
    if len(reward_list) != num_samples:
        partition = rollout_data.get("partition")
        if isinstance(partition, list) and len(partition) == num_samples:
            reward_list = [reward_list[idx] for idx in partition]
        else:
            return [False] * num_samples

    def _to_scalar(v):
        if isinstance(v, torch.Tensor):
            if v.numel() == 0:
                return None
            return float(v.flatten()[0].item())
        if isinstance(v, dict):
            for k in ("outcome_reward", "raw_reward", "reward", "value", "score"):
                if k in v and isinstance(v[k], (int, float)):
                    return float(v[k])
            return None
        if isinstance(v, (int, float)):
            return float(v)
        return None

    return [(_to_scalar(v) == 1.0) for v in reward_list]


def get_responses(
    logits: torch.Tensor,
    *,
    args: Namespace,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    max_seq_lens: list[int] | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield response-aligned `(logits_chunk, tokens_chunk)` pairs per sample.

    After squeezing batch dimension and applying temperature scaling, this
    function extracts the logits and tokens corresponding to response segments
    for each sample. When context parallelism is disabled, it slices directly
    from the concatenated sequence. With context parallelism enabled, it
    handles split sequences across ranks.

    Args:
        logits: Model outputs with shape `[1, T, V]` (policy) or `[1, T, 1]`
            (value). Must be float32.
        args: Configuration containing `rollout_temperature` for scaling.
        unconcat_tokens: List of token tensors (prompt+response) per sample.
        total_lengths: Total sequence lengths (prompt+response) per sample.
        response_lengths: Response segment lengths per sample.

    Yields:
        Tuple of `(logits_chunk, tokens_chunk)` where `logits_chunk` is shape
        `[R, V]` (policy) or `[R, 1]` (value) and `tokens_chunk` is shape `[R]`
        (1D int64), both aligned to response tokens for one sample.
    """
    qkv_format = args.qkv_format

    assert logits.dtype == torch.float32, f"{logits.dtype}"
    assert len(logits.shape) == 3, f"{logits.shape}"

    if qkv_format == "thd":
        assert logits.size(0) == 1, f"{logits.shape}"
        logits = logits.squeeze(0)
    else:
        assert max_seq_lens is not None
        logits = logits.view(-1, logits.size(-1))

    if args.rollout_temperature != 1.0:
        logits = logits.div(args.rollout_temperature)

    cp_size = mpu.get_context_parallel_world_size()
    end = 0
    for i, (tokens, total_length, response_length) in enumerate(
        zip(unconcat_tokens, total_lengths, response_lengths, strict=False)
    ):
        max_seq_len = max_seq_lens[i] if max_seq_lens is not None else None

        if cp_size == 1:
            if qkv_format == "bshd":
                end = max_seq_len * i + total_length
                start = end - response_length
            else:
                end += total_length
                start = end - response_length
            logits_chunk = logits[start - 1 : end - 1]
            tokens_chunk = tokens[-response_length:]
        else:
            # TODO: this is super ugly... do better abstraction.
            chunk_size, chunks_offset, logits_offset, tokens_offset = get_logits_and_tokens_offset_with_cp(
                total_length, response_length, qkv_format, max_seq_len
            )

            logits_0, logits_1 = logits[end : end + chunk_size], logits[end + chunk_size : end + 2 * chunk_size]
            end += 2 * chunk_size

            logits_0 = logits_0[logits_offset[0][0] - chunks_offset[0][0] : logits_offset[0][1] - chunks_offset[0][0]]
            tokens_0 = tokens[tokens_offset[0][0] : tokens_offset[0][1]]

            logits_1 = logits_1[logits_offset[1][0] - chunks_offset[1][0] : logits_offset[1][1] - chunks_offset[1][0]]
            tokens_1 = tokens[tokens_offset[1][0] : tokens_offset[1][1]]

            assert logits_0.size(0) == tokens_0.size(0), f"{logits_0.size(0)} vs {tokens_0.size(0)}"
            assert logits_1.size(0) == tokens_1.size(0), f"{logits_1.size(0)} vs {tokens_1.size(0)}"

            logits_chunk = torch.cat([logits_0, logits_1], dim=0)
            tokens_chunk = torch.cat([tokens_0, tokens_1], dim=0)

        yield logits_chunk, tokens_chunk


def get_log_probs_and_entropy(
    logits: torch.Tensor,
    *,
    args: Namespace,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    with_entropy: bool = False,
    non_loss_data: bool = True,
    max_seq_lens: list[int] | None = None,
) -> dict[str, list[torch.Tensor]]:
    """Compute per-token log-probabilities (and optionally entropy) on responses.

    For each sample, extracts response-aligned logits and tokens, then computes
    log-probabilities via softmax across the tensor-parallel group. Log-probs
    are squeezed from `[R, 1]` to `[R]`. Entropy values are always appended
    (even when `with_entropy=False`), but only included in the result dict
    when requested.

    Args:
        logits: Policy logits with shape `[1, T, V]`.
        args: Configuration (temperature applied in `get_responses`).
        unconcat_tokens: List of token tensors per sample.
        total_lengths: Total sequence lengths per sample.
        response_lengths: Response segment lengths per sample.
        with_entropy: If True, include "entropy" key in result.
        non_loss_data: Unused; kept for API compatibility.

    Returns:
        Dict with key "log_probs" mapping to a list of `[R]` tensors per
        sample. If `with_entropy` is True, also includes "entropy" key with
        a list of `[R]` tensors.
    """
    assert non_loss_data
    log_probs_list = []
    entropy_list = []
    for logits_chunk, tokens_chunk in get_responses(
        logits,
        args=args,
        unconcat_tokens=unconcat_tokens,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        max_seq_lens=max_seq_lens,
    ):
        log_prob, entropy = calculate_log_probs_and_entropy(
            logits_chunk,
            tokens_chunk,
            mpu.get_tensor_model_parallel_group(),
            with_entropy=with_entropy,
            chunk_size=args.log_probs_chunk_size,
        )

        log_probs_list.append(log_prob.squeeze(-1))
        if with_entropy:
            entropy_list.append(entropy)

    res = {
        "log_probs": log_probs_list,
    }
    if with_entropy:
        res["entropy"] = entropy_list
    return torch.empty((0,), device=logits.device), res



def get_values(
    logits: torch.Tensor,
    *,
    args: Namespace,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    with_entropy: bool = False,
    non_loss_data: bool = True,
    max_seq_lens: list[int] | None = None,
) -> dict[str, list[torch.Tensor]]:
    """Extract per-token value predictions over response tokens.

    For each sample, extracts response-aligned chunks from the value head
    output and squeezes the final dimension from `[R, 1]` to `[R]`.

    Args:
        logits: Value head output with shape `[1, T, 1]`.
        args: Configuration (passed to `get_responses` which uses
            `rollout_temperature` even though values don't need temperature).
        unconcat_tokens: List of token tensors per sample.
        total_lengths: Total sequence lengths per sample.
        response_lengths: Response segment lengths per sample.
        with_entropy: Unused; kept for signature compatibility.
        non_loss_data: Unused; kept for signature compatibility.

    Returns:
        Dict with key "values" mapping to a list of `[R]` value tensors
        per sample.
    """
    value_list = []
    for logits_chunk, _ in get_responses(
        logits,
        args=args,
        unconcat_tokens=unconcat_tokens,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        max_seq_lens=max_seq_lens,
    ):
        assert logits_chunk.size(-1) == 1, f"{logits_chunk.shape}"
        value_list.append(logits_chunk.squeeze(-1))

    return torch.empty((0,), device=logits.device), {
        "values": value_list,
    }


def apply_opd_kl_to_advantages(
    args: Namespace,
    rollout_data: RolloutBatch,
    advantages: list[torch.Tensor],
    student_log_probs: list[torch.Tensor] | None,
) -> None:
    """Apply on-policy distillation KL penalty to advantages.

    Computes reverse KL (student_logp - teacher_logp) and adds weighted penalty
    to advantages in-place. This is orthogonal to the base advantage estimator.

    Args:
        args: Configuration containing `use_opd` and `opd_kl_coef`.
        rollout_data: Dict containing "teacher_log_probs".
        advantages: List of advantage tensors to modify in-place.
        student_log_probs: List of student log-probability tensors.

    References:
        https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/distillation/train_on_policy.py
    """

    if student_log_probs is None:
        return

    teacher_log_probs = rollout_data.get("teacher_log_probs")
    if teacher_log_probs is None:
        raise ValueError(f"OPD with opd_type='{args.opd_type}' requires teacher_log_probs, but it is missing.")

    device = student_log_probs[0].device
    teacher_log_probs = [t.to(device=device) for t in teacher_log_probs]


    # Keep naive OPD for clean W&B comparison, and compute split-alpha OPD in parallel.
    opd_mode = str(getattr(args, "opd_mode", "naive"))
    loss_masks = rollout_data.get("loss_masks")
    tool_call_masks = rollout_data.get("opd_tool_call_masks")
    answer_masks = (
        rollout_data.get("opd_answer_masks") if getattr(args, "opd_use_answer_kl", False) else None
    )
    alpha = float(getattr(args, "opd_tool_kl_alpha", 0.5))
    answer_alpha = float(getattr(args, "opd_answer_kl_alpha", 0.0))
    split_alpha_top_p = float(getattr(args, "opd_split_alpha_top_p", 1.0))
    reverse_kls = []
    naive_sample_losses: list[float] = []
    split_alpha_sample_losses: list[float] = []
    main_adv_mag_sum = 0.0
    opd_kl_adv_mag_sum = 0.0
    mask_count = 0
    tool_kl_sum = 0.0
    tool_kl_count = 0
    non_tool_kl_sum = 0.0
    non_tool_kl_count = 0
    # Track both raw and top-aggregated non-tool KL for logging
    non_tool_top_agg_sum = 0.0
    non_tool_top_agg_count = 0
    answer_kl_sum = 0.0
    answer_kl_count = 0
    assistant_token_count = 0
    reverse_kl_mix_weight = 1.0
    self_imitation_on_success = bool(getattr(args, "self_imitation_adv_on_success", False))
    success_self_imitation_adv_value = float(getattr(args, "success_self_imitation_adv_value", 0.0))
    opd_zero_positive_advantage = bool(getattr(args, "opd_zero_positive_advantage", False))
    opd_outcome_selective_kl = bool(getattr(args, "opd_outcome_selective_kl", False))

    success_mask = _extract_success_mask_from_rollout_data(rollout_data, len(advantages))
    zeroed_success_samples = 0
    self_imitated_success_samples = 0
    positive_reverse_kl_sum = 0.0
    positive_reverse_kl_count = 0
    negative_reverse_kl_sum = 0.0
    negative_reverse_kl_count = 0
    positive_teacher_logp_sum = 0.0
    positive_teacher_logp_count = 0
    negative_teacher_logp_sum = 0.0
    negative_teacher_logp_count = 0
    positive_rollout_logp_sum = 0.0
    positive_rollout_logp_count = 0
    negative_rollout_logp_sum = 0.0
    negative_rollout_logp_count = 0
    for i, adv in enumerate(advantages):
        reverse_kl = student_log_probs[i] - teacher_log_probs[i]
        naive_reverse_kl_for_penalty = reverse_kl

        if loss_masks is not None:
            base_mask = loss_masks[i].to(device=device).float()
        else:
            base_mask = torch.ones_like(reverse_kl, dtype=torch.float32, device=device)

        # For logging, align naive OPD mean with assistant/loss-mask token scope.
        naive_sample_loss = (reverse_kl * base_mask).sum() / base_mask.sum().clamp(min=1.0)
        naive_sample_loss_value = float(naive_sample_loss.item())
        teacher_sample_logp_mean = (
            (teacher_log_probs[i].to(device=device, dtype=reverse_kl.dtype) * base_mask).sum()
            / base_mask.sum().clamp(min=1.0)
        )
        teacher_sample_logp_value = float(teacher_sample_logp_mean.item())
        student_sample_logp_mean = (
            (student_log_probs[i].to(device=device, dtype=reverse_kl.dtype) * base_mask).sum()
            / base_mask.sum().clamp(min=1.0)
        )
        student_sample_logp_value = float(student_sample_logp_mean.item())
        if success_mask[i]:
            positive_reverse_kl_sum += naive_sample_loss_value
            positive_reverse_kl_count += 1
            positive_teacher_logp_sum += teacher_sample_logp_value
            positive_teacher_logp_count += 1
            positive_rollout_logp_sum += student_sample_logp_value
            positive_rollout_logp_count += 1
        else:
            negative_reverse_kl_sum += naive_sample_loss_value
            negative_reverse_kl_count += 1
            negative_teacher_logp_sum += teacher_sample_logp_value
            negative_teacher_logp_count += 1
            negative_rollout_logp_sum += student_sample_logp_value
            negative_rollout_logp_count += 1

        # OPD should only use assistant-generated tokens (exclude user/system prompt tokens).
        assistant_mask = base_mask > 0
        if tool_call_masks is not None:
            raw_tool_mask = tool_call_masks[i].to(device=device).bool()
            if raw_tool_mask.shape != assistant_mask.shape:
                min_len = min(raw_tool_mask.numel(), assistant_mask.numel())
                tool_mask = torch.zeros_like(assistant_mask)
                if min_len > 0:
                    tool_mask[:min_len] = raw_tool_mask[:min_len]
            else:
                tool_mask = raw_tool_mask
        else:
            tool_mask = torch.zeros_like(assistant_mask)

        tool_mask = tool_mask & assistant_mask
        use_answer_kl = getattr(args, "opd_use_answer_kl", False) and answer_masks is not None
        if use_answer_kl:
            raw_answer_mask = answer_masks[i].to(device=device).bool()
            if raw_answer_mask.shape != assistant_mask.shape:
                min_len = min(raw_answer_mask.numel(), assistant_mask.numel())
                aligned_answer_mask = torch.zeros_like(assistant_mask)
                if min_len > 0:
                    aligned_answer_mask[:min_len] = raw_answer_mask[:min_len]
            else:
                aligned_answer_mask = raw_answer_mask
            answer_mask = aligned_answer_mask & assistant_mask & (~tool_mask)
            non_tool_mask = assistant_mask & (~tool_mask) & (~answer_mask)
        else:
            aligned_answer_mask = torch.zeros_like(assistant_mask)
            answer_mask = aligned_answer_mask
            non_tool_mask = assistant_mask & (~tool_mask)

        raw_tool_vals = reverse_kl[tool_mask]
        raw_answer_vals = reverse_kl[answer_mask]
        raw_non_tool_vals = reverse_kl[non_tool_mask]

        tool_vals = _select_top_p_group_reverse_kl(raw_tool_vals, args=args)
        answer_vals = raw_answer_vals
        non_tool_vals = _select_top_p_group_reverse_kl(raw_non_tool_vals, args=args)
        has_tool = tool_vals.numel() > 0
        has_answer = use_answer_kl and answer_vals.numel() > 0
        has_non_tool = non_tool_vals.numel() > 0

        # Split-alpha OPD uses assistant tokens only and separates tool/answer/non-tool means.
        weighted_terms = []
        weight_sum = 0.0
        if has_tool and alpha > 0.0:
            weighted_terms.append(alpha * tool_vals.mean())
            weight_sum += alpha
        if has_answer and answer_alpha > 0.0:
            weighted_terms.append(answer_alpha * answer_vals.mean())
            weight_sum += answer_alpha
        residual_alpha = max(0.0, 1.0 - alpha - answer_alpha)
        if has_non_tool and residual_alpha > 0.0:
            non_tool_agg = _aggregate_non_tool_reverse_kl(non_tool_vals)
            weighted_terms.append(residual_alpha * non_tool_agg)
            weight_sum += residual_alpha

        if weighted_terms and weight_sum > 0.0:
            split_alpha_sample_loss = sum(weighted_terms) / weight_sum
        elif has_non_tool:
            split_alpha_sample_loss = _aggregate_non_tool_reverse_kl(non_tool_vals)
        elif has_answer:
            split_alpha_sample_loss = answer_vals.mean()
        elif has_tool:
            split_alpha_sample_loss = tool_vals.mean()
        else:
            split_alpha_sample_loss = torch.zeros((), device=device, dtype=reverse_kl.dtype)

        # Apply one sample-level OPD penalty back onto assistant tokens only.
        split_alpha_reverse_kl_for_penalty = split_alpha_sample_loss * base_mask
        reverse_kl_for_penalty = (
            naive_reverse_kl_for_penalty if opd_mode == "naive" else split_alpha_reverse_kl_for_penalty
        )

        # Outcome-aware token-level KL filter:
        #   Positive samples (success): only keep tokens where KL < 0
        #     (student is below teacher → distill upward on those tokens)
        #   Negative samples: only keep tokens where KL > 0
        #     (student is overconfident vs teacher → penalize on those tokens)
        # Sign mask is always computed from raw per-token reverse_kl, regardless of opd_mode.
        if opd_outcome_selective_kl:
            if success_mask[i]:
                token_sign_mask = (reverse_kl < 0).float()
            else:
                token_sign_mask = (reverse_kl > 0).float()
            reverse_kl_for_penalty = reverse_kl_for_penalty * token_sign_mask

        effective_adv = adv
        if success_mask[i] and self_imitation_on_success:
            # Successful-but-teacher-divergent trajectories should not be penalized by OPD.
            # Unified mode: value=0 zeros OPD on success; value>0 adds self-imitation-style bonus.
            reverse_kl_for_penalty = -success_self_imitation_adv_value * base_mask
            if success_self_imitation_adv_value == 0.0:
                naive_sample_loss = torch.zeros((), device=device, dtype=reverse_kl.dtype)
                split_alpha_sample_loss = torch.zeros((), device=device, dtype=reverse_kl.dtype)
                zeroed_success_samples += 1
            else:
                self_imitated_success_samples += 1
        elif success_mask[i] and opd_zero_positive_advantage:
            # Zero OPD KL penalty for positive samples, keep GRPO advantage unchanged.
            # Positive samples are trained only by outcome reward, not OPD teacher distillation.
            reverse_kl_for_penalty = torch.zeros_like(reverse_kl_for_penalty)
            naive_sample_loss = torch.zeros((), device=device, dtype=reverse_kl.dtype)
            split_alpha_sample_loss = torch.zeros((), device=device, dtype=reverse_kl.dtype)
            zeroed_success_samples += 1

        opd_coef = float(args.opd_kl_coef) * reverse_kl_mix_weight
        advantages[i] = effective_adv - opd_coef * reverse_kl_for_penalty
        reverse_kls.append(reverse_kl_for_penalty)
        naive_sample_losses.append(float(naive_sample_loss.item()))
        split_alpha_sample_losses.append(float(split_alpha_sample_loss.item()))

        n = base_mask.sum().clamp(min=1.0)
        main_adv_mag_sum += (effective_adv.abs() * base_mask).sum().item()
        opd_kl_adv_mag_sum += (reverse_kl_for_penalty.abs() * base_mask).sum().item()
        mask_count += n.item()
        assistant_token_count += int(assistant_mask.sum().item())
        if raw_tool_vals.numel() > 0:
            tool_kl_sum += raw_tool_vals.sum().item()
            tool_kl_count += raw_tool_vals.numel()
        if raw_non_tool_vals.numel() > 0:
            # Raw mean over all non-tool tokens (before top-p filtering).
            non_tool_kl_sum += raw_non_tool_vals.sum().item()
            non_tool_kl_count += raw_non_tool_vals.numel()
            # Sequence-level aggregated non-tool KL (e.g., top-k/top-n), matching OPD loss behavior.
            non_tool_top_agg = _aggregate_non_tool_reverse_kl(non_tool_vals)
            non_tool_top_agg_sum += float(non_tool_top_agg.item())
            non_tool_top_agg_count += 1
        if raw_answer_vals.numel() > 0:
            answer_kl_sum += raw_answer_vals.sum().item()
            answer_kl_count += raw_answer_vals.numel()

    # Store reverse KL for logging
    rollout_data["opd_reverse_kl"] = reverse_kls
    rollout_data["opd/naive_loss"] = naive_sample_losses
    rollout_data["opd/split_alpha_loss"] = split_alpha_sample_losses
    rollout_data["opd/mode"] = [0.0 if opd_mode == "naive" else 1.0]
    rollout_data["opd/alpha"] = [alpha]
    rollout_data["opd/answer_alpha"] = [answer_alpha]
    rollout_data["opd/split_alpha_top_p"] = [split_alpha_top_p]
    rollout_data["opd/reverse_kl_mix_weight"] = [reverse_kl_mix_weight]
    rollout_data["opd/zeroed_success_ratio"] = [float(zeroed_success_samples) / max(len(advantages), 1)]
    rollout_data["opd/self_imitated_success_samples"] = [float(self_imitated_success_samples)]
    rollout_data["opd/positive_reverse_kl_mean"] = (
        [positive_reverse_kl_sum / positive_reverse_kl_count] if positive_reverse_kl_count > 0 else [0.0]
    )
    rollout_data["opd/negative_reverse_kl_mean"] = (
        [negative_reverse_kl_sum / negative_reverse_kl_count] if negative_reverse_kl_count > 0 else [0.0]
    )
    rollout_data["opd/negative_sample_ratio"] = [float(negative_reverse_kl_count) / max(len(advantages), 1)]

    # Logp stats under logps/ for wandb group (teacher = reference, rollout = policy at rollout).
    rollout_data["logps/positive_teacher_logp_mean"] = (
        [positive_teacher_logp_sum / positive_teacher_logp_count] if positive_teacher_logp_count > 0 else [0.0]
    )
    rollout_data["logps/negative_teacher_logp_mean"] = (
        [negative_teacher_logp_sum / negative_teacher_logp_count] if negative_teacher_logp_count > 0 else [0.0]
    )
    rollout_data["logps/positive_rollout_logp_mean"] = (
        [positive_rollout_logp_sum / positive_rollout_logp_count] if positive_rollout_logp_count > 0 else [0.0]
    )
    rollout_data["logps/negative_rollout_logp_mean"] = (
        [negative_rollout_logp_sum / negative_rollout_logp_count] if negative_rollout_logp_count > 0 else [0.0]
    )

    # Ratio of main adv magnitude to opd_kl adv magnitude (reward/ for wandb)
    if mask_count > 0:
        main_mag = main_adv_mag_sum / mask_count
        opd_mag = opd_kl_adv_mag_sum / mask_count
        ratio = main_mag / (opd_mag + 1e-12)
        rollout_data["opd_adv_main_to_kl_ratio"] = [ratio]
    else:
        rollout_data["opd_adv_main_to_kl_ratio"] = [0.0]

    rollout_data["opd/tool_kl_mean"] = [tool_kl_sum / tool_kl_count] if tool_kl_count > 0 else [0.0]
    rollout_data["opd/non_tool_kl_mean"] = [non_tool_kl_sum / non_tool_kl_count] if non_tool_kl_count > 0 else [0.0]
    rollout_data["opd/non_tool_top_agg_kl_mean"] = (
        [non_tool_top_agg_sum / non_tool_top_agg_count] if non_tool_top_agg_count > 0 else [0.0]
    )
    rollout_data["opd/answer_kl_mean"] = [answer_kl_sum / answer_kl_count] if answer_kl_count > 0 else [0.0]

    # Log ratios instead of raw counts for tool/answer/non-tool assistant tokens.
    if assistant_token_count > 0:
        tool_ratio = float(tool_kl_count) / float(assistant_token_count)
        answer_ratio = float(answer_kl_count) / float(assistant_token_count)
        non_tool_ratio = float(non_tool_kl_count) / float(assistant_token_count)
    else:
        tool_ratio = 0.0
        answer_ratio = 0.0
        non_tool_ratio = 0.0

    rollout_data["opd/tool_token_count"] = [tool_ratio]
    rollout_data["opd/answer_token_count"] = [answer_ratio]
    rollout_data["opd/non_tool_token_count"] = [non_tool_ratio]
    rollout_data["opd/assistant_token_count"] = [float(assistant_token_count)]


def compute_advantages_and_returns(args: Namespace, rollout_data: RolloutBatch) -> None:
    """Compute advantages and returns in-place based on `args.advantage_estimator`.

    This function extracts rewards, log-probs, values, and masks from
    `rollout_data`, computes KL divergences, then applies the chosen advantage
    estimator. Supported methods: "grpo", "gspo", "ppo", "reinforce_plus_plus",
    and "reinforce_plus_plus_baseline". When `args.normalize_advantages` is
    True, advantages are whitened across the data-parallel group using masked
    statistics.

    Early returns if both `log_probs` and `values` are None (intermediate
    pipeline stages).

    Args:
        args: Configuration specifying estimator type, KL coefficient,
            normalization settings, and other hyperparameters.
        rollout_data: Dict containing input lists ("log_probs", "ref_log_probs",
            "rewards", "values", "response_lengths", "loss_masks",
            "total_lengths"). Modified in-place to add "advantages" and
            "returns" keys, each mapping to lists of tensors per sample.
    """
    log_probs: list[torch.Tensor] = rollout_data.get("rollout_log_probs" if args.use_rollout_logprobs else "log_probs")
    ref_log_probs: list[torch.Tensor] = rollout_data.get("ref_log_probs")
    rewards: list[float] = rollout_data.get("rewards")
    values: None | list[torch.Tensor] = rollout_data.get("values")
    response_lengths: list[int] = rollout_data.get("response_lengths")
    loss_masks: list[torch.Tensor] = rollout_data.get("loss_masks")
    total_lengths: list[int] = rollout_data.get("total_lengths")
    max_seq_lens: list[int] | None = rollout_data.get("max_seq_lens", None)

    # return when not the last pp stage.
    if not mpu.is_pipeline_last_stage():
        return

    if args.kl_coef == 0 or not log_probs:
        # when kl_coef is 0, we won't compute ref_log_prob
        xs = log_probs if log_probs is not None else values
        kl = [torch.zeros_like(x, dtype=torch.float32, device=x.device) for x in xs]
    else:
        kl = [
            compute_approx_kl(
                log_probs[i],
                ref_log_probs[i],
                kl_loss_type=args.kl_loss_type,
            )
            for i in range(len(log_probs))
        ]

    if args.advantage_estimator in ["grpo", "gspo"]:
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        returns = get_grpo_returns(rewards, kl)
        # TODO: is the copy necessary?
        advantages = [r for r in returns]

    elif args.advantage_estimator == "ppo":
        old_rewards = rewards
        rewards = []
        kl_coef = -args.kl_coef
        cp_rank = mpu.get_context_parallel_rank()
        for reward, k in zip(old_rewards, kl, strict=False):
            k *= kl_coef
            if cp_rank == 0:
                k[-1] += reward
            rewards.append(k)
        advantages, returns = get_advantages_and_returns_batch(
            total_lengths, response_lengths, values, rewards, args.gamma, args.lambd
        )

    elif args.advantage_estimator == "reinforce_plus_plus":
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        returns = get_reinforce_plus_plus_returns(
            rewards=rewards,
            kl=kl,
            loss_masks=loss_masks,
            response_lengths=response_lengths,
            total_lengths=total_lengths,
            kl_coef=args.kl_coef,
            gamma=args.gamma,
        )
        advantages = [r for r in returns]

    elif args.advantage_estimator == "reinforce_plus_plus_baseline":
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        advantages = get_reinforce_plus_plus_baseline_advantages(
            rewards=rewards,
            kl=kl,
            loss_masks=loss_masks,
            kl_coef=args.kl_coef,
        )
        returns = advantages

    else:
        raise NotImplementedError(f"advantage_estimator {args.advantage_estimator} is not supported. ")

    # Apply on-policy distillation KL penalty to advantages (orthogonal to advantage estimator)
    if args.use_opd:
        apply_opd_kl_to_advantages(
            args=args,
            rollout_data=rollout_data,
            advantages=advantages,
            student_log_probs=log_probs,
        )

    # TODO: OpenRLHF always does advantages normalization but veRL doesn't seem to do it.
    if args.normalize_advantages:
        all_advs = torch.cat(advantages)
        cp_size = mpu.get_context_parallel_world_size()
        if cp_size == 1:
            all_masks = torch.cat(loss_masks)
        else:
            mask_chunks = []
            for i in range(len(advantages)):
                total_len = total_lengths[i]
                response_len = response_lengths[i]
                prompt_len = total_len - response_len
                max_seq_len = max_seq_lens[i] if max_seq_lens is not None else None

                _, _, _, token_offsets = get_logits_and_tokens_offset_with_cp(
                    total_len, response_len, args.qkv_format, max_seq_len
                )

                # Convert global offsets to response-space offsets
                s0, e0 = token_offsets[0]
                s1, e1 = token_offsets[1]
                res_s0, res_e0 = max(0, s0 - prompt_len), max(0, e0 - prompt_len)
                res_s1, res_e1 = max(0, s1 - prompt_len), max(0, e1 - prompt_len)

                local_mask_parts = []
                full_mask = loss_masks[i]
                if res_e0 > res_s0:
                    local_mask_parts.append(full_mask[res_s0:res_e0])
                if res_e1 > res_s1:
                    local_mask_parts.append(full_mask[res_s1:res_e1])

                # Concatenate the parts to form the final mask chunk for this rank and this sequence
                local_mask_chunk = (
                    torch.cat(local_mask_parts)
                    if local_mask_parts
                    else torch.tensor([], device=all_advs.device, dtype=full_mask.dtype)
                )
                mask_chunks.append(local_mask_chunk)

            all_masks = torch.cat(mask_chunks)

        if all_masks.numel() > 0:
            assert (
                all_advs.size() == all_masks.size()
            ), f"Shape mismatch before whitening: advantages {all_advs.size()}, masks {all_masks.size()}"
            dp_group = mpu.get_data_parallel_group()

            whitened_advs_flat = distributed_masked_whiten(
                all_advs,
                all_masks,
                process_group=dp_group,
                shift_mean=True,
            )
            chunk_lengths = [chunk.size(0) for chunk in advantages]
            advantages = list(torch.split(whitened_advs_flat, chunk_lengths))

    # OPD diagnostics: report KL part of advantage only (not full advantage), so e.g. success when self_sft shows 0.
    success_mask = _extract_success_mask_from_rollout_data(rollout_data, len(advantages))
    pos_adv_sum = 0.0
    pos_adv_count = 0
    pos_abs_adv_sum = 0.0
    neg_adv_sum = 0.0
    neg_adv_count = 0
    neg_abs_adv_sum = 0.0
    if args.use_opd and "opd_reverse_kl" in rollout_data:
        opd_reverse_kl_list = rollout_data["opd_reverse_kl"]
        opd_coef = float(args.opd_kl_coef) * float(getattr(args, "reverse_kl_mix_weight", 1.0))
        for i in range(len(advantages)):
            rkl = opd_reverse_kl_list[i]
            if loss_masks is not None:
                mask = loss_masks[i].to(device=rkl.device).float()
                kl_adv = -opd_coef * rkl.to(dtype=mask.dtype)
                adv_mean = (kl_adv * mask).sum() / mask.sum().clamp(min=1.0)
                abs_adv_mean = (kl_adv.abs() * mask).sum() / mask.sum().clamp(min=1.0)
            else:
                adv_mean = (-opd_coef * rkl).mean() if rkl.numel() > 0 else rkl.new_zeros(())
                abs_adv_mean = (opd_coef * rkl.abs()).mean() if rkl.numel() > 0 else rkl.new_zeros(())
            v = float(adv_mean.item())
            abs_v = float(abs_adv_mean.item())
            if success_mask[i]:
                pos_adv_sum += v
                pos_abs_adv_sum += abs_v
                pos_adv_count += 1
            else:
                neg_adv_sum += v
                neg_abs_adv_sum += abs_v
                neg_adv_count += 1
    else:
        for i, adv in enumerate(advantages):
            if loss_masks is not None:
                mask = loss_masks[i].to(device=adv.device).float()
                adv_mean = (adv * mask).sum() / mask.sum().clamp(min=1.0)
                abs_adv_mean = (adv.abs() * mask).sum() / mask.sum().clamp(min=1.0)
            else:
                adv_mean = adv.mean() if adv.numel() > 0 else adv.new_zeros(())
                abs_adv_mean = adv.abs().mean() if adv.numel() > 0 else adv.new_zeros(())
            v = float(adv_mean.item())
            abs_v = float(abs_adv_mean.item())
            if success_mask[i]:
                pos_adv_sum += v
                pos_abs_adv_sum += abs_v
                pos_adv_count += 1
            else:
                neg_adv_sum += v
                neg_abs_adv_sum += abs_v
                neg_adv_count += 1
    rollout_data["opd/positive_adv_mean_post_norm"] = [pos_adv_sum / pos_adv_count] if pos_adv_count > 0 else [0.0]
    rollout_data["opd/negative_adv_mean_post_norm"] = [neg_adv_sum / neg_adv_count] if neg_adv_count > 0 else [0.0]
    rollout_data["opd/positive_abs_adv_mean_post_norm"] = (
        [pos_abs_adv_sum / pos_adv_count] if pos_adv_count > 0 else [0.0]
    )
    rollout_data["opd/negative_abs_adv_mean_post_norm"] = (
        [neg_abs_adv_sum / neg_adv_count] if neg_adv_count > 0 else [0.0]
    )

    rollout_data["advantages"] = advantages
    rollout_data["returns"] = returns


def vanilla_tis_function(
    args,
    *,
    pg_loss: torch.Tensor,
    train_log_probs: list[torch.Tensor],
    rollout_log_probs: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    **kwargs: Any,
) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, torch.Tensor]]:
    rollout_log_probs = torch.cat(rollout_log_probs, dim=0)
    old_log_probs = torch.cat(train_log_probs, dim=0)
    tis = torch.exp(old_log_probs - rollout_log_probs)
    tis_abs = (torch.exp(old_log_probs - rollout_log_probs) - 1).abs()
    tis_weights = torch.clamp(tis, min=args.tis_clip_low, max=args.tis_clip)
    tis_clipfrac = (tis_weights != tis).float()
    metrics = {
        "tis": tis.clone().detach(),
        "tis_clipfrac": tis_clipfrac.clone().detach(),
        "tis_abs": tis_abs.clone().detach(),
    }
    pg_loss = pg_loss * tis_weights
    return pg_loss, loss_masks, metrics


def icepop_function(
    args,
    *,
    pg_loss: torch.Tensor,
    train_log_probs: list[torch.Tensor],
    rollout_log_probs: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    **kwargs: Any,
) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, torch.Tensor]]:
    rollout_log_probs = torch.cat(rollout_log_probs, dim=0)
    old_log_probs = torch.cat(train_log_probs, dim=0)
    ice_ratio = torch.exp(old_log_probs - rollout_log_probs)
    ice_abs = (torch.exp(old_log_probs - rollout_log_probs) - 1).abs()
    ice_weight = torch.where(
        (ice_ratio >= args.tis_clip_low) & (ice_ratio <= args.tis_clip), ice_ratio, torch.zeros_like(ice_ratio)
    )
    ice_clipfrac = (ice_weight != ice_ratio).float()
    metrics = {
        "tis": ice_ratio.clone().detach(),
        "tis_clipfrac": ice_clipfrac.clone().detach(),
        "tis_abs": ice_abs.clone().detach(),
    }
    pg_loss = pg_loss * ice_weight
    return pg_loss, loss_masks, metrics


def policy_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
    model: torch.nn.Module | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute policy loss (PPO/GSPO) and metrics.

    Computes current log-probabilities and entropy from model logits, then
    calculates PPO-style clipped policy gradient loss. For GSPO, gathers
    full sequences via context-parallel all-gather before computing per-sample
    KL. Optionally applies TIS (Truncated Importance Sampling) correction and
    adds KL loss term if configured.

    Args:
        args: Configuration controlling advantage estimator, clipping thresholds,
            entropy/KL coefficients, and TIS settings.
        batch: Mini-batch containing "advantages", "log_probs" (old policy),
            "unconcat_tokens", "response_lengths", "total_lengths", "loss_masks",
            and optionally "ref_log_probs" and "rollout_log_probs".
        logits: Policy logits with shape `[1, T, V]`.
        sum_of_sample_mean: Reduction function that averages per-sample values.

    Returns:
        Tuple of `(loss, metrics)` where `loss` is a scalar tensor and `metrics`
        is a dict containing detached scalars: "loss", "pg_loss",
        "entropy_loss", "pg_clipfrac", "ppo_kl". Additional keys "kl_loss",
        "tis", "ois", "tis_clipfrac" are included when the respective features
        are enabled.
    """


    advantages = torch.cat(batch["advantages"], dim=0)
    old_log_probs = batch["rollout_log_probs"] if args.use_rollout_logprobs else batch["log_probs"]

    response_lengths = batch["response_lengths"]
    total_lengths = batch["total_lengths"]
    max_seq_lens = batch.get("max_seq_lens", None)

    compute_entropy = args.entropy_coef != 0.0

    _, log_probs_and_entropy = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=compute_entropy,
        max_seq_lens=max_seq_lens,
    )

    log_probs = log_probs_and_entropy["log_probs"]

    # Pre-gather log probs if needed by OPSM or GSPO to avoid duplicate gathering
    need_full_log_probs = args.use_opsm or args.advantage_estimator == "gspo"

    full_log_probs = None
    full_old_log_probs = None
    if need_full_log_probs:
        full_log_probs = [
            all_gather_with_cp(log_prob, total_length, response_length)
            for log_prob, total_length, response_length in zip(
                log_probs, total_lengths, response_lengths, strict=False
            )
        ]
        full_old_log_probs = [
            all_gather_with_cp(old_log_prob, total_length, response_length)
            for old_log_prob, total_length, response_length in zip(
                old_log_probs, total_lengths, response_lengths, strict=False
            )
        ]

    # Compute OPSM mask if enabled
    if args.use_opsm:
        opsm_mask, opsm_clipfrac = compute_opsm_mask(
            args=args,
            full_log_probs=full_log_probs,
            full_old_log_probs=full_old_log_probs,
            advantages=batch["advantages"],
            loss_masks=batch["loss_masks"],
        )

    # Compute KL divergence (GSPO uses sequence-level KL, others use per-token KL)
    if args.advantage_estimator == "gspo":
        ppo_kl = compute_gspo_kl(
            full_log_probs=full_log_probs,
            full_old_log_probs=full_old_log_probs,
            local_log_probs=log_probs,
            loss_masks=batch["loss_masks"],
        )
        old_log_probs = torch.cat(old_log_probs, dim=0)
        log_probs = torch.cat(log_probs, dim=0)
    else:
        old_log_probs = torch.cat(old_log_probs, dim=0)
        log_probs = torch.cat(log_probs, dim=0)
        ppo_kl = old_log_probs - log_probs

    pg_loss, pg_clipfrac = compute_policy_loss(ppo_kl, advantages, args.eps_clip, args.eps_clip_high)

    # model.py divides every logged scalar by num_samples_or_tokens once more.
    # Keep "already-mean" diagnostics (gamma/mass/min/max/counts) numerically stable
    # by pre-scaling them here so the extra division restores their true values.
    if args.calculate_per_token_loss:
        log_metric_scale = sum([torch.clamp_min(m.float().sum(), 1.0) for m in batch["loss_masks"]]).to(
            device=advantages.device, dtype=advantages.dtype
        )
    else:
        log_metric_scale = torch.tensor(
            float(len(batch["response_lengths"])),
            device=advantages.device,
            dtype=advantages.dtype,
        )

    def _rescale_for_logging(metric: torch.Tensor) -> torch.Tensor:
        return metric * log_metric_scale

    # Upweight tool-calling tokens in the PG loss by a configurable multiplier.
    # opd_tool_call_masks are CP-sliced response-length tensors (same shape as log_probs[i]),
    # so concatenating them gives a flat indicator aligned with the flat pg_loss tensor.
    toolcall_pg_loss_weight = getattr(args, "toolcall_pg_loss_weight", 1.0)
    if toolcall_pg_loss_weight != 1.0:
        tool_call_masks_list = batch.get("opd_tool_call_masks")
        if tool_call_masks_list is not None:
            tool_call_indicator = torch.cat(
                [m.to(device=pg_loss.device).float() for m in tool_call_masks_list], dim=0
            )
            pg_loss = pg_loss * (1.0 + (toolcall_pg_loss_weight - 1.0) * tool_call_indicator)

    if args.use_opsm:
        pg_loss = pg_loss * opsm_mask

    # Apply off-policy correction using importance sampling if enabled
    if args.get_mismatch_metrics or args.use_tis:
        # NOTE:
        # `tis_func` may apply rejection-sampling style masking (RS) and return `modified_response_masks`.
        # We rebuild `sum_of_sample_mean` with those masks to correct denominators for loss/backprop.
        #
        # However, mismatch/TIS/RS metrics (e.g., "truncate_fraction") are often defined over the
        # *pre-RS* valid tokens. If we aggregate metrics with `modified_response_masks`, the rejected
        # tokens are excluded from the denominator and the metric can be artificially driven to 0.
        # Keep a copy of the original reducer (based on `batch["loss_masks"]`) for metric aggregation.
        sum_of_sample_mean_for_mismatch_metrics = sum_of_sample_mean

        assert "rollout_log_probs" in batch, "rollout_log_probs must be provided for TIS"

        ois = (-ppo_kl).exp()
        tis_kwargs = {
            "args": args,
            "pg_loss": pg_loss,
            "train_log_probs": batch["log_probs"],
            "rollout_log_probs": batch["rollout_log_probs"],
            "loss_masks": batch["loss_masks"],
            "total_lengths": total_lengths,
            "response_lengths": response_lengths,
        }

        if args.custom_tis_function_path is not None:
            tis_func = load_function(args.custom_tis_function_path)
        else:
            tis_func = vanilla_tis_function
        pg_loss, modified_response_masks, tis_metrics = tis_func(**tis_kwargs)

        # [decouple IS and rejection] Rebuild sum_of_sample_mean with modified_response_masks for denominator correction
        # modified_response_masks will be sliced with cp in get_sum_of_sample_mean
        sum_of_sample_mean = get_sum_of_sample_mean(
            total_lengths,
            response_lengths,
            modified_response_masks,
            args.calculate_per_token_loss,
            args.qkv_format,
            max_seq_lens,
        )

    # Determine pg_loss reducer: use custom if specified, otherwise default
    if getattr(args, "custom_pg_loss_reducer_function_path", None) is not None:
        custom_pg_loss_reducer_func = load_function(args.custom_pg_loss_reducer_function_path)
        # Determine which loss_masks to use for pg_loss reducer
        pg_loss_masks = modified_response_masks if (args.get_mismatch_metrics or args.use_tis) else batch["loss_masks"]
        pg_loss_reducer = custom_pg_loss_reducer_func(
            total_lengths, response_lengths, pg_loss_masks, args.calculate_per_token_loss
        )
    else:
        pg_loss_reducer = sum_of_sample_mean

    pg_loss_per_token = pg_loss
    pg_loss = pg_loss_reducer(pg_loss)
    pg_clipfrac = sum_of_sample_mean(pg_clipfrac)
    ppo_kl = sum_of_sample_mean(ppo_kl)

    # entropy loss
    if compute_entropy:
        entropy = log_probs_and_entropy["entropy"]
        entropy = torch.cat(entropy, dim=0)
        entropy_loss = sum_of_sample_mean(entropy)
    else:
        entropy_loss = torch.zeros((), device=logits.device, dtype=logits.dtype)

    loss = pg_loss - args.entropy_coef * entropy_loss

    if args.use_kl_loss:
        ref_log_probs = batch["ref_log_probs"]
        ref_log_probs = torch.cat(ref_log_probs, dim=0)
        importance_ratio = None
        if args.use_unbiased_kl:
            importance_ratio = torch.exp(log_probs - old_log_probs)
        kl = compute_approx_kl(
            log_probs,
            ref_log_probs,
            kl_loss_type=args.kl_loss_type,
            importance_ratio=importance_ratio,
        )
        kl_loss = sum_of_sample_mean(kl)

        loss = loss + args.kl_loss_coef * kl_loss

    # make sure the gradient could backprop correctly.
    if log_probs.numel() == 0:
        loss += 0 * logits.sum()

    train_rollout_logprob_abs_diff = None
    if "rollout_log_probs" in batch and batch["rollout_log_probs"]:
        rollout_log_probs = torch.cat(batch["rollout_log_probs"], dim=0)
        train_rollout_logprob_abs_diff = sum_of_sample_mean((old_log_probs - rollout_log_probs).abs())

    # Log per-token PG loss separately for tool-call vs non-tool-call tokens when weighting is active.
    toolcall_pg_loss_per_token_mean = None
    nontoolcall_pg_loss_per_token_mean = None
    if toolcall_pg_loss_weight != 1.0:
        tool_call_masks_list = batch.get("opd_tool_call_masks")
        if tool_call_masks_list is not None:
            tc_indicator = torch.cat(
                [m.to(device=pg_loss_per_token.device).float() for m in tool_call_masks_list], dim=0
            )
            tc_mask = tc_indicator > 0
            ntc_mask = ~tc_mask
            if tc_mask.any():
                toolcall_pg_loss_per_token_mean = pg_loss_per_token[tc_mask].mean().clone().detach()
            if ntc_mask.any():
                nontoolcall_pg_loss_per_token_mean = pg_loss_per_token[ntc_mask].mean().clone().detach()

    reported_loss = {
        "loss": loss.clone().detach(),
        "pg_loss": pg_loss.clone().detach(),
        "entropy_loss": entropy_loss.clone().detach(),
        "pg_clipfrac": pg_clipfrac.clone().detach(),
        "ppo_kl": ppo_kl.clone().detach(),
    }

    if train_rollout_logprob_abs_diff is not None:
        reported_loss["train_rollout_logprob_abs_diff"] = train_rollout_logprob_abs_diff.clone().detach()

    if toolcall_pg_loss_per_token_mean is not None:
        reported_loss["toolcall_pg_loss"] = toolcall_pg_loss_per_token_mean
    if nontoolcall_pg_loss_per_token_mean is not None:
        reported_loss["nontoolcall_pg_loss"] = nontoolcall_pg_loss_per_token_mean

    if args.use_kl_loss:
        reported_loss["kl_loss"] = kl_loss.clone().detach()

    if args.get_mismatch_metrics or args.use_tis:
        # Aggregate mismatch/TIS/RS related metrics with the *pre-RS* masks.
        # See comment above where `sum_of_sample_mean_for_mismatch_metrics` is defined.
        reported_loss["ois"] = sum_of_sample_mean_for_mismatch_metrics(ois).clone().detach()
        # Assume all metrics are already cloned and detached
        for metric_key, metric_value in tis_metrics.items():
            key_name = f"{metric_key}"
            reported_loss[key_name] = sum_of_sample_mean_for_mismatch_metrics(metric_value)

    if args.use_opsm:
        reported_loss["opsm_clipfrac"] = opsm_clipfrac

    # Add OPD metrics if available
    if "opd_reverse_kl" in batch:
        opd_reverse_kl = torch.cat(batch["opd_reverse_kl"], dim=0)
        reported_loss["opd_reverse_kl"] = sum_of_sample_mean(opd_reverse_kl).clone().detach()

    # Keep OPD/GRPO scalar diagnostics.
    opd_diag = _compute_opd_loss_assistant_only(
        args=args,
        batch=batch,
        student_log_probs=log_probs_and_entropy["log_probs"],
        sum_of_sample_mean=sum_of_sample_mean,
    )
    if opd_diag is not None:
        opd_loss_assistant_only, assistant_token_count = opd_diag
        grpo_loss_assistant_only = sum_of_sample_mean(pg_loss_per_token)
        reported_loss.update(
            {
                "assistant_token_count": _rescale_for_logging(assistant_token_count),
                "opd_loss_assistant_only": opd_loss_assistant_only.clone().detach(),
                "grpo_loss_assistant_only": grpo_loss_assistant_only.clone().detach(),
            }
        )

    return loss, reported_loss


def value_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
    model: torch.nn.Module | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute clipped value loss and metrics.

    Extracts current value predictions from `logits`, compares them against
    stored old values with clipping, and computes the maximum of clipped and
    unclipped squared errors (PPO-style value clipping).

    Args:
        args: Configuration containing `value_clip` threshold.
        batch: Mini-batch with "values" (old predictions), "returns",
            "unconcat_tokens", "total_lengths", and "response_lengths".
        logits: Value head output with shape `[1, T, 1]`.
        sum_of_sample_mean: Reduction function that averages per-sample values.

    Returns:
        Tuple of `(loss, metrics)` where `loss` is a scalar tensor and
        `metrics` contains detached scalars "value_loss" and "value_clipfrac".
    """
    old_values = torch.cat(batch["values"], dim=0)

    _, values = get_values(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        max_seq_lens=batch.get("max_seq_lens", None),
    )
    values = torch.cat([value.flatten() for value in values["values"]], dim=0)

    returns = torch.cat(batch["returns"], dim=0)

    values_clipfrac = torch.abs(values - old_values) > args.value_clip
    values_clipped = old_values + (values - old_values).clamp(-args.value_clip, args.value_clip)
    surr1 = (values_clipped - returns) ** 2
    surr2 = (values - returns) ** 2
    loss = torch.max(surr1, surr2)

    loss = sum_of_sample_mean(loss)
    values_clipfrac = sum_of_sample_mean(values_clipfrac.float())

    # make sure the gradient could backprop correctly.
    if values.numel() == 0:
        loss += 0 * values.sum()

    reported_loss = {
        "value_loss": loss.clone().detach(),
        "value_clipfrac": values_clipfrac.clone().detach(),
    }

    return loss, reported_loss


def sft_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
    model: torch.nn.Module | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute supervised fine-tuning loss over response tokens.

    Computes log-probabilities of the ground-truth tokens in the response
    segments and returns the negative log-likelihood as the loss.

    Args:
        args: Configuration (passed through to helpers).
        batch: Mini-batch with "unconcat_tokens", "response_lengths", and
            "total_lengths".
        logits: Policy logits with shape `[1, T, V]`.
        sum_of_sample_mean: Reduction function that averages per-sample values.

    Returns:
        Tuple of `(loss, metrics)` where `metrics` contains a single detached
        scalar "loss".
    """
    response_lengths = batch["response_lengths"]
    total_lengths = batch["total_lengths"]

    _, log_probs_and_entropy = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=False,
        max_seq_lens=batch.get("max_seq_lens", None),
    )

    log_probs = log_probs_and_entropy["log_probs"]
    log_probs = torch.cat(log_probs, dim=0)
    loss = -sum_of_sample_mean(log_probs)

    # make sure the gradient could backprop correctly.
    if log_probs.numel() == 0:
        loss += 0 * logits.sum()

    return (
        loss,
        {
            "loss": loss.clone().detach(),
        },
    )


def loss_function(
    args: Namespace,
    batch: RolloutBatch,
    num_microbatches: int,
    logits: torch.Tensor,
    model: torch.nn.Module | None = None,
) -> tuple[torch.Tensor, int | torch.Tensor, dict[str, list[str] | torch.Tensor]]:
    """Dispatch to the configured loss and rescale for Megatron integration.

    Selects one of "policy_loss", "value_loss", "sft_loss", or a custom loss
    function based on `args.loss_type`, computes the loss and metrics, then
    rescales the loss by micro-batch and parallelism factors to integrate with
    Megatron's gradient accumulation.

    Args:
        args: Configuration specifying `loss_type`, `calculate_per_token_loss`,
            `global_batch_size`, and optionally `custom_loss_function_path`.
        batch: Mini-batch with "loss_masks", "response_lengths", and other
            keys required by the selected loss function.
        num_microbatches: Number of gradient accumulation steps.
        logits: Model outputs (policy or value head).

    Returns:
        Tuple of `(scaled_loss, normalizer, logging_dict)` where:
        - `scaled_loss` is the loss tensor (scalar) rescaled for Megatron.
        - `normalizer` is `num_tokens` (scalar tensor) if
          `args.calculate_per_token_loss` is True, else `1` (int).
        - `logging_dict` has keys "keys" (list of str metric names) and
          "values" (1D tensor: [count, metric1, metric2, ...]).
    """
    num_tokens = sum([torch.clamp_min(loss_mask.sum(), 1) for loss_mask in batch["loss_masks"]])
    num_samples = len(batch["response_lengths"])
    sum_of_sample_mean = get_sum_of_sample_mean(
        batch["total_lengths"],
        batch["response_lengths"],
        batch["loss_masks"],
        args.calculate_per_token_loss,
        args.qkv_format,
        batch.get("max_seq_lens", None),
    )

    match args.loss_type:
        case "policy_loss":
            func = policy_loss_function
        case "value_loss":
            func = value_loss_function
        case "sft_loss":
            func = sft_loss_function
        case "custom_loss":
            func = load_function(args.custom_loss_function_path)
        case _:
            raise ValueError(f"Unknown loss type: {args.loss_type}")

    if func is policy_loss_function:
        if args.recompute_loss_function:
            loss, log = checkpoint(func, args, batch, logits, sum_of_sample_mean, model)
        else:
            loss, log = func(args, batch, logits, sum_of_sample_mean, model)
    else:
        if args.recompute_loss_function:
            loss, log = checkpoint(func, args, batch, logits, sum_of_sample_mean)
        else:
            loss, log = func(args, batch, logits, sum_of_sample_mean)

    # Here we need to divide by cp_size because to cancel the multiply in Megatron.
    global_batch_size = batch.get("dynamic_global_batch_size", args.global_batch_size)
    if not args.calculate_per_token_loss:
        loss = (
            loss * num_microbatches / global_batch_size * mpu.get_data_parallel_world_size(with_context_parallel=True)
        )
    else:
        loss = loss * mpu.get_context_parallel_world_size()

    return (
        loss,
        (num_tokens if args.calculate_per_token_loss else torch.tensor(1, device=logits.device)),
        {
            "keys": list(log.keys()),
            "values": torch.tensor(
                [
                    num_samples if not args.calculate_per_token_loss else num_tokens,
                ]
                + list(log.values()),
                device=logits.device,
            ),
        },
    )
