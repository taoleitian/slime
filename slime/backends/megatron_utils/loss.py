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
    compute_topk_forward_kl,
    get_advantages_and_returns_batch,
    get_grpo_returns,
    get_reinforce_plus_plus_baseline_advantages,
    get_reinforce_plus_plus_returns,
)
from slime.utils.types import RolloutBatch

from .cp_utils import all_gather_with_cp, get_logits_and_tokens_offset_with_cp, get_sum_of_sample_mean
from .router_shift import compute_router_shift_metrics, extract_old_router_shift_tensors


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


def _top_p_active_mask(
    group_mask: torch.Tensor,
    reverse_kl: torch.Tensor,
    top_p: float,
) -> torch.Tensor:
    """Return bool mask of top-p tokens by |reverse_kl| within a group."""
    if not group_mask.any() or top_p >= 1.0:
        return group_mask.clone()
    indices = group_mask.nonzero(as_tuple=True)[0]
    n = len(indices)
    k = max(int(top_p * n), 1)
    _, topk_local = torch.topk(reverse_kl[indices].abs(), k, largest=True)
    result = torch.zeros_like(group_mask)
    result[indices[topk_local]] = True
    return result


def _entropy_top_p_mask(
    group_mask: torch.Tensor,
    entropy: torch.Tensor,
    top_p: float,
) -> torch.Tensor:
    """Return bool mask keeping only top-p tokens by student entropy within a group."""
    if not group_mask.any() or top_p >= 1.0:
        return group_mask.clone()
    indices = group_mask.nonzero(as_tuple=True)[0]
    n = len(indices)
    k = max(int(top_p * n), 1)
    _, topk_local = torch.topk(entropy[indices], k, largest=True)
    result = torch.zeros_like(group_mask)
    result[indices[topk_local]] = True
    return result


def _compute_split_alpha_per_token_weight(
    reverse_kl: torch.Tensor,
    tool_mask: torch.Tensor,
    non_tool_mask: torch.Tensor,
    answer_mask: torch.Tensor,
    alpha: float,
    answer_alpha: float,
    top_p: float,
) -> torch.Tensor:
    """Compute per-token split-alpha scales for token-level OPD.

    Split-alpha keeps the same token-level optimization style as naive OPD:
    each selected token gets its own reverse-KL term. Group coefficients only
    scale selected tokens (no 1/n-group averaging), so the optimization target
    remains token-level and directly comparable to naive mode.
    """
    residual_alpha = max(0.0, 1.0 - alpha - answer_alpha)
    per_token_weight = torch.zeros_like(reverse_kl)
    weight_sum = 0.0

    if tool_mask.any() and alpha > 0.0:
        active = _top_p_active_mask(tool_mask, reverse_kl, top_p)
        if active.any():
            per_token_weight[active] = alpha
            weight_sum += alpha

    if answer_mask.any() and answer_alpha > 0.0:
        if answer_mask.any():
            per_token_weight[answer_mask] = answer_alpha
            weight_sum += answer_alpha

    if non_tool_mask.any() and residual_alpha > 0.0:
        active = _top_p_active_mask(non_tool_mask, reverse_kl, top_p)
        if active.any():
            per_token_weight[active] = residual_alpha
            weight_sum += residual_alpha

    if weight_sum > 0.0:
        # Renormalize across active groups so missing groups do not weaken OPD.
        per_token_weight = per_token_weight / weight_sum
    else:
        # Fallback: naive-style token-level objective on all assistant tokens.
        per_token_weight[tool_mask | non_tool_mask | answer_mask] = 1.0

    return per_token_weight


def _compute_opd_loss_assistant_only(
    args: Namespace,
    batch: RolloutBatch,
    student_log_probs: list[torch.Tensor],
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor] | None:
    # Diagnostic is only meaningful for reverse KL (forward KL is tracked separately).
    if getattr(args, "opd_kl_type", "reverse") == "forward":
        return None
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
    reverse_clip_c = float(getattr(args, "opd_reverse_kl_clip", 0.0))

    reverse_kl_for_penalty_list = []
    assistant_token_count = student_log_probs[0].new_zeros(())
    for i, student_log_prob in enumerate(student_log_probs):
        teacher_log_prob = teacher_log_probs[i].to(device=student_log_prob.device, dtype=student_log_prob.dtype)
        reverse_kl = student_log_prob - teacher_log_prob
        if reverse_clip_c > 0.0:
            reverse_kl = torch.clamp(reverse_kl, min=-reverse_clip_c, max=reverse_clip_c)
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
            top_p = float(getattr(args, "opd_split_alpha_top_p", 1.0))
            per_token_weight = _compute_split_alpha_per_token_weight(
                reverse_kl=reverse_kl,
                tool_mask=tool_mask,
                non_tool_mask=non_tool_mask,
                answer_mask=answer_mask if use_answer_kl else torch.zeros_like(assistant_mask),
                alpha=alpha,
                answer_alpha=answer_alpha if use_answer_kl else 0.0,
                top_p=top_p,
            )
            reverse_kl_for_penalty = reverse_kl * per_token_weight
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


def _extract_outcome_rewards_from_rollout_data(rollout_data: RolloutBatch, num_samples: int) -> list[float]:
    """Return per-local-sample outcome rewards (prefer Search-R1 raw outcome)."""
    if num_samples == 0:
        return []

    # Prefer Search-R1 explicit outcome signal written in search_r1_opd metadata.
    reward_candidates = (
        rollout_data.get("search_r1_raw_reward"),
        rollout_data.get("outcome_reward"),
        rollout_data.get("outcome_rewards"),
    )
    reward_list = next((x for x in reward_candidates if isinstance(x, list) and len(x) > 0), None)

    # Fallback to binary success mask when explicit outcome rewards are unavailable.
    if reward_list is None:
        success_mask = _extract_success_mask_from_rollout_data(rollout_data, num_samples)
        return [1.0 if s else 0.0 for s in success_mask]

    # Some fields are global (unsplit) while local tensors are DP-partitioned.
    if len(reward_list) != num_samples:
        partition = rollout_data.get("partition")
        if isinstance(partition, list) and len(partition) == num_samples:
            reward_list = [reward_list[idx] if idx < len(reward_list) else 0.0 for idx in partition]
        else:
            success_mask = _extract_success_mask_from_rollout_data(rollout_data, num_samples)
            return [1.0 if s else 0.0 for s in success_mask]

    def _to_scalar(v):
        if isinstance(v, torch.Tensor):
            if v.numel() == 0:
                return None
            return float(v.flatten()[0].item())
        if isinstance(v, dict):
            for k in ("outcome_reward", "raw_reward", "reward", "value", "score"):
                vv = v.get(k, None)
                if isinstance(vv, (int, float)):
                    return float(vv)
            return None
        if isinstance(v, (int, float)):
            return float(v)
        return None

    outcome_rewards: list[float] = []
    for v in reward_list:
        s = _to_scalar(v)
        outcome_rewards.append(float(s) if s is not None else 0.0)
    return outcome_rewards


def _log_advantage_sign_metrics(
    rollout_data: RolloutBatch,
    advantages: list[torch.Tensor],
    loss_masks: list[torch.Tensor] | None,
    metric_prefix: str = "token",
) -> None:
    """Log advantage token sign ratios for W&B `advantage/*` group."""
    pos_count = 0
    neg_count = 0
    zero_count = 0

    for i, adv in enumerate(advantages):
        if not isinstance(adv, torch.Tensor) or adv.numel() == 0:
            continue
        adv_vals = adv.detach().float()
        if loss_masks is not None and i < len(loss_masks):
            mask_i = loss_masks[i]
            if isinstance(mask_i, torch.Tensor) and mask_i.numel() == adv_vals.numel():
                valid = mask_i.to(device=adv_vals.device) > 0
                if not bool(valid.any()):
                    continue
                adv_vals = adv_vals[valid]
        if adv_vals.numel() == 0:
            continue

        pos_mask = adv_vals > 0
        neg_mask = adv_vals < 0
        zero_mask = ~(pos_mask | neg_mask)

        pos_count_i = int(pos_mask.sum().item())
        neg_count_i = int(neg_mask.sum().item())
        zero_count_i = int(zero_mask.sum().item())

        pos_count += pos_count_i
        neg_count += neg_count_i
        zero_count += zero_count_i

    total_count = pos_count + neg_count + zero_count
    if total_count > 0:
        pos_ratio = float(pos_count) / float(total_count)
        neg_ratio = float(neg_count) / float(total_count)
        zero_ratio = float(zero_count) / float(total_count)
    else:
        pos_ratio = 0.0
        neg_ratio = 0.0
        zero_ratio = 0.0

    rollout_data[f"advantage/{metric_prefix}_positive_ratio"] = [pos_ratio]
    rollout_data[f"advantage/{metric_prefix}_negative_ratio"] = [neg_ratio]
    rollout_data[f"advantage/{metric_prefix}_zero_ratio"] = [zero_ratio]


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
    router_shift_capture=None,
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
    if router_shift_capture is not None:
        res.update(
            extract_old_router_shift_tensors(
                router_shift_capture,
                args=args,
                total_lengths=total_lengths,
                response_lengths=response_lengths,
                max_seq_lens=max_seq_lens,
            )
        )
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
    student_entropy: list[torch.Tensor] | None = None,
) -> None:
    """Apply on-policy distillation KL penalty to advantages.

    Computes reverse KL (student_logp - teacher_logp) and adds weighted penalty
    to advantages in-place. This is orthogonal to the base advantage estimator.

    Args:
        args: Configuration containing `use_opd` and `opd_kl_coef`.
        rollout_data: Dict containing "teacher_log_probs".
        advantages: List of advantage tensors to modify in-place.
        student_log_probs: List of student log-probability tensors.
        student_entropy: Optional list of per-token student entropy tensors.
            When provided together with --opd-entropy-top-p < 1.0, only the
            top-p highest-entropy tokens (per assistant group) contribute to
            the OPD KL penalty.

    References:
        https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/distillation/train_on_policy.py
    """

    if student_log_probs is None:
        return

    # Forward KL is computed as a training loss in policy_loss_function, not via advantage modification.
    if getattr(args, "opd_kl_type", "reverse") == "forward":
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
    opd_advantage_group_normalization = bool(getattr(args, "opd_advantage_group_normalization", False))
    alpha = float(getattr(args, "opd_tool_kl_alpha", 0.5))
    answer_alpha = float(getattr(args, "opd_answer_kl_alpha", 0.0))
    split_alpha_top_p = float(getattr(args, "opd_split_alpha_top_p", 1.0))
    entropy_top_p = float(getattr(args, "opd_entropy_top_p", 1.0))
    reverse_clip_c = float(getattr(args, "opd_reverse_kl_clip", 0.0))
    reverse_kl_mix_weight = 1.0
    opd_coef = float(args.opd_kl_coef) * reverse_kl_mix_weight
    reverse_kls: list[torch.Tensor] = []
    effective_advs: list[torch.Tensor] = []
    base_masks_for_opd: list[torch.Tensor] = []
    sample_opd_adv_means: list[float] = []
    naive_sample_losses: list[float] = []
    split_alpha_sample_losses: list[float] = []
    main_adv_mag_sum = 0.0
    opd_kl_adv_mag_sum = 0.0
    opd_adv_group_shift_abs_mean = 0.0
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
    self_imitation_on_success = bool(getattr(args, "self_imitation_adv_on_success", False))
    success_self_imitation_adv_value = float(getattr(args, "success_self_imitation_adv_value", 0.0))
    opd_zero_positive_advantage = bool(getattr(args, "opd_zero_positive_advantage", False))
    opd_outcome_selective_kl = bool(getattr(args, "opd_outcome_selective_kl", False))

    success_mask = _extract_success_mask_from_rollout_data(rollout_data, len(advantages))
    zeroed_success_samples = 0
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
    reverse_kl_clip_hi_count = 0
    reverse_kl_clip_lo_count = 0
    reverse_kl_clip_total_count = 0
    for i, adv in enumerate(advantages):
        reverse_kl_unclipped = student_log_probs[i] - teacher_log_probs[i]
        if reverse_clip_c > 0.0:
            reverse_kl = torch.clamp(reverse_kl_unclipped, min=-reverse_clip_c, max=reverse_clip_c)
        else:
            reverse_kl = reverse_kl_unclipped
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
        if reverse_clip_c > 0.0:
            reverse_kl_clip_hi_count += int(((reverse_kl_unclipped > reverse_clip_c) & assistant_mask).sum().item())
            reverse_kl_clip_lo_count += int(((reverse_kl_unclipped < -reverse_clip_c) & assistant_mask).sum().item())
            reverse_kl_clip_total_count += int(assistant_mask.sum().item())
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

        # Split-alpha: token-level scaling with group-aware top-p selection.
        # Keep the same token-level loss style as naive OPD (masked token mean),
        # and only scale selected tokens by group coefficients.
        per_token_weight = _compute_split_alpha_per_token_weight(
            reverse_kl=reverse_kl,
            tool_mask=tool_mask,
            non_tool_mask=non_tool_mask,
            answer_mask=answer_mask,
            alpha=alpha,
            answer_alpha=answer_alpha if use_answer_kl else 0.0,
            top_p=split_alpha_top_p,
        )

        # Entropy top-p filter: zero out OPD for tokens with low student entropy.
        # Applied globally on all assistant tokens after split_alpha weighting.
        if entropy_top_p < 1.0 and student_entropy is not None:
            sample_entropy = student_entropy[i].to(device=device, dtype=per_token_weight.dtype)
            entropy_mask = _entropy_top_p_mask(assistant_mask, sample_entropy, entropy_top_p)
            per_token_weight = per_token_weight * entropy_mask.float()

        split_alpha_reverse_kl_for_penalty = reverse_kl * per_token_weight
        # For logging: align with naive_sample_loss token-mean definition.
        split_alpha_sample_loss = (
            split_alpha_reverse_kl_for_penalty * base_mask.to(dtype=split_alpha_reverse_kl_for_penalty.dtype)
        ).sum() / base_mask.sum().clamp(min=1.0)
        reverse_kl_for_penalty = (
            naive_reverse_kl_for_penalty if opd_mode == "naive" else split_alpha_reverse_kl_for_penalty
        )

        # Log effective (post-clip, if enabled) group KL means for diagnostics.
        raw_tool_vals = reverse_kl[tool_mask]
        raw_answer_vals = reverse_kl[answer_mask]
        raw_non_tool_vals = reverse_kl[non_tool_mask]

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
        elif success_mask[i] and opd_zero_positive_advantage:
            # Zero OPD KL penalty for positive samples, keep GRPO advantage unchanged.
            # Positive samples are trained only by outcome reward, not OPD teacher distillation.
            reverse_kl_for_penalty = torch.zeros_like(reverse_kl_for_penalty)
            naive_sample_loss = torch.zeros((), device=device, dtype=reverse_kl.dtype)
            split_alpha_sample_loss = torch.zeros((), device=device, dtype=reverse_kl.dtype)
            zeroed_success_samples += 1

        reverse_kls.append(reverse_kl_for_penalty)
        effective_advs.append(effective_adv)
        base_masks_for_opd.append(base_mask)

        # Track per-sample masked mean of OPD advantage term for optional group normalization.
        # opd_adv = -opd_coef * reverse_kl_for_penalty
        opd_adv_for_sample = (-opd_coef * reverse_kl_for_penalty).to(dtype=base_mask.dtype)
        sample_opd_adv_mean = (opd_adv_for_sample * base_mask).sum() / base_mask.sum().clamp(min=1.0)
        sample_opd_adv_means.append(float(sample_opd_adv_mean.item()))

        naive_sample_losses.append(float(naive_sample_loss.item()))
        split_alpha_sample_losses.append(float(split_alpha_sample_loss.item()))

        n = base_mask.sum().clamp(min=1.0)
        main_adv_mag_sum += (effective_adv.abs() * base_mask).sum().item()
        mask_count += n.item()
        assistant_token_count += int(assistant_mask.sum().item())
        if raw_tool_vals.numel() > 0:
            tool_kl_sum += raw_tool_vals.sum().item()
            tool_kl_count += raw_tool_vals.numel()
        if raw_non_tool_vals.numel() > 0:
            non_tool_kl_sum += raw_non_tool_vals.sum().item()
            non_tool_kl_count += raw_non_tool_vals.numel()
            non_tool_top_agg_sum += float(raw_non_tool_vals.mean().item())
            non_tool_top_agg_count += 1
        if raw_answer_vals.numel() > 0:
            answer_kl_sum += raw_answer_vals.sum().item()
            answer_kl_count += raw_answer_vals.numel()

    if (
        opd_advantage_group_normalization
        and len(reverse_kls) > 0
        and abs(opd_coef) > 0.0
        and int(getattr(args, "n_samples_per_prompt", 1)) > 1
    ):
        sample_indices = rollout_data.get("sample_indices")
        if not isinstance(sample_indices, list) or len(sample_indices) != len(reverse_kls):
            sample_indices = list(range(len(reverse_kls)))

        group_size = int(getattr(args, "n_samples_per_prompt", 1))
        local_group_adv_pairs = [
            (int(sample_indices[idx]) // group_size, sample_opd_adv_means[idx])
            for idx in range(len(sample_opd_adv_means))
        ]
        all_group_adv_pairs = [local_group_adv_pairs]
        if dist.is_available() and dist.is_initialized():
            dp_group = mpu.get_data_parallel_group()
            world_size = dist.get_world_size(group=dp_group)
            if world_size > 1:
                all_group_adv_pairs = [None for _ in range(world_size)]
                dist.all_gather_object(all_group_adv_pairs, local_group_adv_pairs, group=dp_group)

        group_adv_sum: dict[int, float] = {}
        group_adv_count: dict[int, int] = {}
        for rank_pairs in all_group_adv_pairs:
            if rank_pairs is None:
                continue
            for group_id, adv_mean in rank_pairs:
                group_adv_sum[group_id] = group_adv_sum.get(group_id, 0.0) + float(adv_mean)
                group_adv_count[group_id] = group_adv_count.get(group_id, 0) + 1

        group_adv_mean = {gid: group_adv_sum[gid] / max(group_adv_count[gid], 1) for gid in group_adv_sum}
        total_abs_shift = 0.0
        for idx in range(len(reverse_kls)):
            group_id = int(sample_indices[idx]) // group_size
            adv_shift = -float(group_adv_mean.get(group_id, 0.0))
            total_abs_shift += abs(adv_shift)
            if adv_shift != 0.0:
                base_mask = base_masks_for_opd[idx].to(dtype=reverse_kls[idx].dtype)
                reverse_kls[idx] = reverse_kls[idx] - (adv_shift / opd_coef) * base_mask
        opd_adv_group_shift_abs_mean = total_abs_shift / max(len(reverse_kls), 1)

    for i in range(len(advantages)):
        advantages[i] = effective_advs[i] - opd_coef * reverse_kls[i]
        base_mask = base_masks_for_opd[i].to(dtype=reverse_kls[i].dtype)
        opd_kl_adv_mag_sum += (reverse_kls[i].abs() * base_mask).sum().item()

    # Store reverse KL for logging
    rollout_data["opd_reverse_kl"] = reverse_kls
    rollout_data["opd/naive_loss"] = naive_sample_losses
    rollout_data["opd/split_alpha_loss"] = split_alpha_sample_losses
    rollout_data["advantage/opd_group_shift_abs_mean"] = [opd_adv_group_shift_abs_mean]
    rollout_data["opd/mode"] = [0.0 if opd_mode == "naive" else 1.0]
    rollout_data["opd/alpha"] = [alpha]
    rollout_data["opd/answer_alpha"] = [answer_alpha]
    rollout_data["opd/split_alpha_top_p"] = [split_alpha_top_p]
    rollout_data["opd/entropy_top_p"] = [entropy_top_p]
    rollout_data["opd/reverse_kl_mix_weight"] = [reverse_kl_mix_weight]
    rollout_data["opd/reverse_kl_clip_c"] = [reverse_clip_c]
    if reverse_clip_c > 0.0 and reverse_kl_clip_total_count > 0:
        rollout_data["opd/reverse_kl_clip_hi_ratio"] = [reverse_kl_clip_hi_count / reverse_kl_clip_total_count]
        rollout_data["opd/reverse_kl_clip_lo_ratio"] = [reverse_kl_clip_lo_count / reverse_kl_clip_total_count]
        rollout_data["opd/reverse_kl_clip_ratio"] = [
            (reverse_kl_clip_hi_count + reverse_kl_clip_lo_count) / reverse_kl_clip_total_count
        ]
    else:
        rollout_data["opd/reverse_kl_clip_hi_ratio"] = [0.0]
        rollout_data["opd/reverse_kl_clip_lo_ratio"] = [0.0]
        rollout_data["opd/reverse_kl_clip_ratio"] = [0.0]
    rollout_data["opd/zeroed_success_ratio"] = [float(zeroed_success_samples) / max(len(advantages), 1)]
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

    # Ratio of main advantage magnitude to unscaled OPD-KL advantage magnitude.
    # Logged under advantage/ for explicit grouping in W&B.
    if mask_count > 0:
        main_mag = main_adv_mag_sum / mask_count
        opd_mag = opd_kl_adv_mag_sum / mask_count
        ratio = main_mag / (opd_mag + 1e-12)
        rollout_data["advantage/opd_main_to_kl_ratio"] = [ratio]
    else:
        rollout_data["advantage/opd_main_to_kl_ratio"] = [0.0]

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

    turn_adv_mode = str(getattr(args, "search_r1_turn_adv_mode", "mask")).lower()
    if turn_adv_mode not in {"mask", "value_reweight", "turn_advantages"}:
        turn_adv_mode = "mask"

    turn_adv_masks_raw: list[torch.Tensor] | None = rollout_data.get("turn_adv_masks")
    turn_adv_weights_raw: list[torch.Tensor] | None = rollout_data.get("turn_adv_weights")
    turn_advantages_raw: list[torch.Tensor] | None = rollout_data.get("turn_advantages")
    has_turn_advantages = (
        turn_adv_mode == "turn_advantages"
        and
        turn_advantages_raw is not None
        and any(isinstance(ta, torch.Tensor) and ta.numel() > 0 for ta in turn_advantages_raw)
    )

    # Turn-level reward path: per-token advantages pre-computed in post_process_rewards.
    # actor.py converts turn_advantages lists → torch.Tensor (empty for single-turn samples).
    # We use turn-level advantages for any sample that has a non-empty tensor, and fall
    # back to the GRPO scalar for samples with empty tensors (single-turn).
    # For multi-turn samples, optionally add scalar-reward-driven advantage:
    #   final_adv = turn_adv + outcome_coef * reward_scalar
    # where outcome_coef is controlled by --search-r1-outcome-reward-coef.
    if has_turn_advantages:
        assert turn_advantages_raw is not None
        device = kl[0].device
        # outcome_coef controls how much scalar training reward is added on top of
        # per-token turn advantages (delta_V). In GRPO runs this scalar is the
        # group-normalized reward in rollout_data["rewards"].
        # This serves two purposes:
        #   1. Answer-tail tokens have turn_adv=0.0 (set in turn_reward.py); without this
        #      addition they would receive zero gradient. With it they get reward_scalar.
        #   2. Tool-turn tokens receive delta_V + reward_scalar, so the scalar outcome
        #      biases the credit-assignment signal.
        # NOTE: this path now uses normalized training rewards when available.
        outcome_coef = float(getattr(args, "search_r1_outcome_reward_coef", 1.0))
        reward_scalars: list[float] = []
        if outcome_coef != 0.0:
            num_samples = len(turn_advantages_raw)
            partition = rollout_data.get("partition")

            def _to_scalar(v):
                if isinstance(v, torch.Tensor):
                    if v.numel() == 0:
                        return None
                    return float(v.flatten()[0].item())
                if isinstance(v, dict):
                    for k in ("reward", "raw_reward", "outcome_reward", "value", "score"):
                        vv = v.get(k, None)
                        if isinstance(vv, (int, float)):
                            return float(vv)
                    return None
                if isinstance(v, (int, float)):
                    return float(v)
                return None

            reward_list = rewards if isinstance(rewards, list) and len(rewards) > 0 else None
            if reward_list is not None:
                # Some fields can still be global (unsplit) under DP partitioning.
                if len(reward_list) != num_samples and isinstance(partition, list) and len(partition) == num_samples:
                    reward_list = [reward_list[idx] if idx < len(reward_list) else 0.0 for idx in partition]

                for i in range(num_samples):
                    s = _to_scalar(reward_list[i]) if i < len(reward_list) else None
                    reward_scalars.append(float(s) if s is not None else 0.0)
            else:
                reward_scalars = [0.0] * num_samples

        clip_neg_for_positive = bool(getattr(args, "search_r1_turn_adv_clip_neg_for_positive", False))
        success_mask = (
            _extract_success_mask_from_rollout_data(rollout_data, len(turn_advantages_raw))
            if clip_neg_for_positive
            else []
        )
        advantages = []
        # Track turn-token sign ratios after clip_neg_for_positive (if enabled),
        # but before adding scalar outcome reward / OPD terms.
        turn_adv_for_metrics: list[torch.Tensor] = []
        turn_abs_sum = 0.0
        outcome_abs_sum = 0.0
        scale_token_count = 0
        for i, ta in enumerate(turn_advantages_raw):
            if isinstance(ta, torch.Tensor) and ta.numel() > 0:
                adv_t = ta.to(device=device, dtype=torch.float32)
                adv_t_for_metrics = adv_t
                if outcome_coef != 0.0:
                    # tool turns: delta_V + outcome_coef * reward_scalar
                    # answer tail: 0.0 + outcome_coef * reward_scalar = reward_scalar
                    reward_scalar = reward_scalars[i] if i < len(reward_scalars) else 0.0
                    # For positive-outcome samples, zero out negative turn advantages before
                    # adding scalar reward, so successful trajectories are never penalized
                    # at the turn level (--search-r1-turn-adv-clip-neg-for-positive).
                    if clip_neg_for_positive and i < len(success_mask) and bool(success_mask[i]):
                        adv_t = adv_t.clamp(min=0.0)
                    adv_t_for_metrics = adv_t
                    outcome_val = float(outcome_coef) * float(reward_scalar)
                    turn_abs_sum += float(adv_t.abs().sum().item())
                    outcome_abs_sum += abs(outcome_val) * adv_t.numel()
                    scale_token_count += adv_t.numel()
                    adv_t = adv_t + outcome_val
                turn_adv_for_metrics.append(adv_t_for_metrics)
            else:
                # Single-turn fallback: GRPO scalar reward broadcast to all response tokens.
                resp_len = response_lengths[i] if response_lengths else 0
                scalar_reward = float(rewards[i]) if rewards else 0.0
                adv_t = torch.full((resp_len,), scalar_reward, dtype=torch.float32, device=device)
                turn_adv_for_metrics.append(torch.empty(0, dtype=torch.float32, device=device))
            advantages.append(adv_t)
        # returns = advantages for GRPO-style estimators (no value function).
        returns = advantages

        if scale_token_count > 0:
            turn_abs_mean = turn_abs_sum / scale_token_count
            outcome_abs_mean = outcome_abs_sum / scale_token_count
            rollout_data["advantage/turn_adv_abs_mean"] = [turn_abs_mean]
            rollout_data["advantage/outcome_abs_mean"] = [outcome_abs_mean]
            rollout_data["advantage/turn_outcome_ratio"] = [turn_abs_mean / (outcome_abs_mean + 1e-8)]

        # Apply OPD KL penalty on top of turn-level advantages (in-place), if enabled.
        if args.use_opd:
            student_entropy = (
                rollout_data.get("entropy")
                if float(getattr(args, "opd_entropy_top_p", 1.0)) < 1.0
                else None
            )
            apply_opd_kl_to_advantages(
                args=args,
                rollout_data=rollout_data,
                advantages=advantages,
                student_log_probs=log_probs,
                student_entropy=student_entropy,
            )

        # In turn_advantages mode, report sign ratios from turn-level token
        # advantages after clip_neg_for_positive (if enabled), before scalar
        # outcome reward / OPD terms.
        _log_advantage_sign_metrics(
            rollout_data,
            turn_adv_for_metrics,
            loss_masks,
            metric_prefix="turn_token",
        )
        rollout_data["advantages"] = advantages
        rollout_data["returns"] = returns
        return  # skip standard advantage computation below

    # Optional turn-level token masking: multiply loss_masks by per-token mask
    # derived from turn top-ratio selection. Applied in advantage stage.
    if turn_adv_mode == "mask" and loss_masks is not None and turn_adv_masks_raw is not None:
        for i, turn_mask in enumerate(turn_adv_masks_raw):
            if i >= len(loss_masks):
                break
            if not isinstance(turn_mask, torch.Tensor) or turn_mask.numel() == 0:
                continue
            base_mask = loss_masks[i]
            turn_mask_f = turn_mask.to(device=base_mask.device, dtype=torch.float32)
            if turn_mask_f.numel() != base_mask.numel():
                min_len = min(turn_mask_f.numel(), base_mask.numel())
                aligned = torch.zeros_like(base_mask, dtype=torch.float32)
                if min_len > 0:
                    aligned[:min_len] = (turn_mask_f[:min_len] > 0).float()
                turn_mask_f = aligned
            else:
                turn_mask_f = (turn_mask_f > 0).float()
            loss_masks[i] = (base_mask.to(dtype=torch.float32) * turn_mask_f).to(dtype=base_mask.dtype)

    def _apply_turn_adv_weights_in_place(advantages_list: list[torch.Tensor]) -> None:
        if turn_adv_mode != "value_reweight" or turn_adv_weights_raw is None:
            return
        for i, adv in enumerate(advantages_list):
            if i >= len(turn_adv_weights_raw):
                break
            w = turn_adv_weights_raw[i]
            if not isinstance(w, torch.Tensor) or w.numel() == 0:
                continue
            weight = w.to(device=adv.device, dtype=torch.float32)
            if weight.numel() != adv.numel():
                min_len = min(weight.numel(), adv.numel())
                aligned = torch.ones_like(adv, dtype=torch.float32)
                if min_len > 0:
                    aligned[:min_len] = weight[:min_len]
                weight = aligned
            advantages_list[i] = adv.to(dtype=torch.float32) * weight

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

    _apply_turn_adv_weights_in_place(advantages)

    # Apply on-policy distillation KL penalty to advantages (orthogonal to advantage estimator)
    if args.use_opd:
        student_entropy = rollout_data.get("entropy") if float(getattr(args, "opd_entropy_top_p", 1.0)) < 1.0 else None
        apply_opd_kl_to_advantages(
            args=args,
            rollout_data=rollout_data,
            advantages=advantages,
            student_log_probs=log_probs,
            student_entropy=student_entropy,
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

    _log_advantage_sign_metrics(rollout_data, advantages, loss_masks)

    # Advantage diagnostics:
    #   1) total advantage (post-opd, post-normalization) grouped by success/negative samples
    #   2) OPD-only KL part of advantage (for isolating distillation effect)
    success_mask = _extract_success_mask_from_rollout_data(rollout_data, len(advantages))
    total_pos_adv_sum = 0.0
    total_pos_adv_count = 0
    total_pos_abs_adv_sum = 0.0
    total_neg_adv_sum = 0.0
    total_neg_adv_count = 0
    total_neg_abs_adv_sum = 0.0
    opd_pos_adv_sum = 0.0
    opd_pos_adv_count = 0
    opd_pos_abs_adv_sum = 0.0
    opd_neg_adv_sum = 0.0
    opd_neg_adv_count = 0
    opd_neg_abs_adv_sum = 0.0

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
            total_pos_adv_sum += v
            total_pos_abs_adv_sum += abs_v
            total_pos_adv_count += 1
        else:
            total_neg_adv_sum += v
            total_neg_abs_adv_sum += abs_v
            total_neg_adv_count += 1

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
                opd_pos_adv_sum += v
                opd_pos_abs_adv_sum += abs_v
                opd_pos_adv_count += 1
            else:
                opd_neg_adv_sum += v
                opd_neg_abs_adv_sum += abs_v
                opd_neg_adv_count += 1

    rollout_data["advantage/all_positive"] = (
        [total_pos_adv_sum / total_pos_adv_count] if total_pos_adv_count > 0 else [0.0]
    )
    rollout_data["advantage/all_negative"] = (
        [total_neg_adv_sum / total_neg_adv_count] if total_neg_adv_count > 0 else [0.0]
    )
    rollout_data["advantage/all_positive_abs"] = (
        [total_pos_abs_adv_sum / total_pos_adv_count] if total_pos_adv_count > 0 else [0.0]
    )
    rollout_data["advantage/all_negative_abs"] = (
        [total_neg_abs_adv_sum / total_neg_adv_count] if total_neg_adv_count > 0 else [0.0]
    )

    rollout_data["advantage/opd_positive"] = (
        [opd_pos_adv_sum / opd_pos_adv_count] if opd_pos_adv_count > 0 else [0.0]
    )
    rollout_data["advantage/opd_negative"] = (
        [opd_neg_adv_sum / opd_neg_adv_count] if opd_neg_adv_count > 0 else [0.0]
    )
    rollout_data["advantage/opd_positive_abs"] = (
        [opd_pos_abs_adv_sum / opd_pos_adv_count] if opd_pos_adv_count > 0 else [0.0]
    )
    rollout_data["advantage/opd_negative_abs"] = (
        [opd_neg_abs_adv_sum / opd_neg_adv_count] if opd_neg_adv_count > 0 else [0.0]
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


def _compute_opd_forward_kl_loss(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute top-k forward KL loss: KL(teacher_topk || student_topk).

    Both distributions are renormalised over the teacher's top-k support so no
    full-vocabulary softmax is required.  Requires 'teacher_topk_ids' and
    'teacher_topk_logprobs' in the batch (populated by the sglang reward server
    when --opd-forward-kl-top-k > 0).

    Returns:
        (forward_kl_loss, forward_kl_clip_ratio)
            - forward_kl_loss: scalar tensor (already multiplied by opd_kl_coef)
              or None when required fields are absent.
            - forward_kl_clip_ratio: scalar tensor in [0, 1] measuring the
              fraction of top-k terms where (log_p_teacher - log_p_student)
              exceeded the clipping threshold c, or None when unavailable.
    """
    teacher_topk_ids = batch.get("teacher_topk_ids")
    teacher_topk_logprobs = batch.get("teacher_topk_logprobs")
    if teacher_topk_ids is None or teacher_topk_logprobs is None:
        return None, None

    loss_masks = batch.get("loss_masks")
    total_lengths = batch["total_lengths"]
    response_lengths = batch["response_lengths"]
    max_seq_lens = batch.get("max_seq_lens")

    tp_group = mpu.get_tensor_model_parallel_group()
    clip_c = float(getattr(args, "opd_forward_kl_log_ratio_clip", 3.0))

    fkl_per_token: list[torch.Tensor] = []
    clipped_terms = logits.new_zeros(())
    total_terms = logits.new_zeros(())
    for i, (logits_chunk, _) in enumerate(
        get_responses(
            logits,
            args=args,
            unconcat_tokens=batch["unconcat_tokens"],
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            max_seq_lens=max_seq_lens,
        )
    ):
        # logits_chunk: [T, V/TP]
        topk_ids = teacher_topk_ids[i]       # [T, k]
        topk_lp = teacher_topk_logprobs[i]   # [T, k]

        if topk_ids.numel() == 0:
            continue

        kl_pos, clipped_mask = compute_topk_forward_kl(
            logits_chunk,
            topk_ids,
            topk_lp,
            tp_group,
            log_ratio_clip_max=clip_c,
        )  # [T]

        if loss_masks is not None:
            mask = loss_masks[i].to(device=kl_pos.device, dtype=kl_pos.dtype)
            kl_pos = kl_pos * mask
            valid_token_mask = mask > 0
        else:
            valid_token_mask = torch.ones_like(kl_pos, dtype=torch.bool)

        if clipped_mask.numel() > 0:
            k_eff = clipped_mask.size(1)
            clipped_terms = clipped_terms + clipped_mask[valid_token_mask].sum()
            total_terms = total_terms + valid_token_mask.float().sum() * float(k_eff)

        fkl_per_token.append(kl_pos)

    if not fkl_per_token:
        return None, None

    fkl = torch.cat(fkl_per_token, dim=0)
    clip_ratio = clipped_terms / torch.clamp_min(total_terms, 1.0)
    return float(args.opd_kl_coef) * sum_of_sample_mean(fkl), clip_ratio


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

    compute_entropy = True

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

    # Forward KL loss (computed from logits; only when --opd-kl-type=forward)
    forward_kl_loss = None
    forward_kl_clip_ratio = None
    if args.use_opd and getattr(args, "opd_kl_type", "reverse") == "forward":
        forward_kl_loss, forward_kl_clip_ratio = _compute_opd_forward_kl_loss(
            args, batch, logits, sum_of_sample_mean
        )
        if forward_kl_loss is not None:
            loss = loss + forward_kl_loss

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

    if getattr(args, "enable_router_shift_metrics", False):
        required_router_keys = [
            "old_router_topk_indices",
            "old_router_topk_logprobs",
            "current_router_logprobs",
        ]
        missing_router_keys = [key for key in required_router_keys if batch.get(key) is None]
        if missing_router_keys:
            raise RuntimeError(
                "Router shift metrics are enabled but required tensors are missing: "
                + ", ".join(missing_router_keys)
            )
        router_shift_metrics = compute_router_shift_metrics(
            old_router_topk_indices=batch["old_router_topk_indices"],
            old_router_topk_logprobs=batch["old_router_topk_logprobs"],
            current_router_logprobs=batch["current_router_logprobs"],
            loss_mask=(
                modified_response_masks
                if (args.get_mismatch_metrics or args.use_tis)
                else batch["loss_masks"]
            ),
            gamma_min=float(getattr(args, "router_shift_gamma_min", 0.8)),
            distributed=True,
        )
        for key, value in router_shift_metrics.items():
            reported_loss[key] = _rescale_for_logging(value.clone().detach())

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

    # Forward KL diagnostic (reuse value computed above for loss)
    if forward_kl_loss is not None:
        reported_loss["opd_forward_kl_loss"] = forward_kl_loss.clone().detach()
        # Also log under opd/ group for easier W&B grouping.
        reported_loss["opd/forward_kl_loss"] = forward_kl_loss.clone().detach()
    if forward_kl_clip_ratio is not None:
        # Keep ratio numerically stable after model.py's extra division by count.
        reported_loss["opd/forward_kl_clip_ratio"] = _rescale_for_logging(
            forward_kl_clip_ratio.clone().detach()
        )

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
