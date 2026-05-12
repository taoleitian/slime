from argparse import Namespace

import torch

from slime.backends.megatron_utils.loss import apply_opd_kl_to_advantages


def _build_args(**kwargs):
    base = dict(
        use_opd=True,
        opd_type="sglang",
        opd_mode="naive",
        opd_kl_coef=1.0,
        opd_tool_kl_alpha=0.5,
        opd_answer_kl_alpha=0.0,
        opd_use_answer_kl=False,
        opd_split_alpha_top_p=1.0,
    )
    base.update(kwargs)
    return Namespace(**base)


def test_opd_gamma_none_matches_reverse_kl_only():
    args = _build_args(opd_kl_coef=2.0)
    advantages = [torch.tensor([1.0, 1.0, 1.0])]
    student_log_probs = [torch.tensor([0.2, 0.1, -0.1])]
    rollout_data = {
        "teacher_log_probs": [torch.tensor([0.0, 0.0, 0.0])],
        "loss_masks": [torch.tensor([1.0, 1.0, 1.0])],
    }
    apply_opd_kl_to_advantages(args, rollout_data, advantages, student_log_probs)
    expected = torch.tensor([1.0, 1.0, 1.0]) - 2.0 * torch.tensor([0.2, 0.1, -0.1])
    assert torch.allclose(advantages[0], expected)


def test_opd_reverse_kl_penalty_inplace():
    args = _build_args(opd_kl_coef=2.0)
    advantages = [torch.tensor([1.0, 1.0, 1.0])]
    student_log_probs = [torch.tensor([0.2, 0.1, -0.1])]
    rollout_data = {
        "teacher_log_probs": [torch.tensor([0.0, 0.0, 0.0])],
        "loss_masks": [torch.tensor([1.0, 1.0, 1.0])],
    }
    apply_opd_kl_to_advantages(args, rollout_data, advantages, student_log_probs)
    expected = torch.tensor([1.0, 1.0, 1.0]) - 2.0 * torch.tensor([0.2, 0.1, -0.1])
    assert torch.allclose(advantages[0], expected)


def test_opd_split_alpha_top_p_is_applied_per_tool_and_non_tool_group():
    args = _build_args(
        opd_mode="split_alpha",
        opd_kl_coef=1.0,
        opd_tool_kl_alpha=0.5,
        opd_split_alpha_top_p=0.5,
    )
    advantages = [torch.zeros(4)]
    student_log_probs = [torch.tensor([1.0, 0.2, 0.8, 0.1])]
    rollout_data = {
        "teacher_log_probs": [torch.zeros(4)],
        "loss_masks": [torch.ones(4)],
        "opd_tool_call_masks": [torch.tensor([1, 1, 0, 0])],
    }

    apply_opd_kl_to_advantages(args, rollout_data, advantages, student_log_probs)

    # tool top-50% => [1.0], non-tool top-50% => [0.8]
    # split-alpha token scaling keeps naive token-level form:
    # reverse_kl_for_penalty = [0.5, 0.0, 0.4, 0.0]
    # advantage = 0 - reverse_kl_for_penalty
    expected = torch.tensor([-0.5, 0.0, -0.4, 0.0])
    assert torch.allclose(advantages[0], expected)


def test_opd_split_alpha_top_p_selects_by_absolute_reverse_kl():
    args = _build_args(
        opd_mode="split_alpha",
        opd_kl_coef=1.0,
        opd_tool_kl_alpha=0.5,
        opd_split_alpha_top_p=0.5,
    )
    advantages = [torch.zeros(4)]
    student_log_probs = [torch.tensor([0.2, -1.5, 0.1, -0.8])]
    rollout_data = {
        "teacher_log_probs": [torch.zeros(4)],
        "loss_masks": [torch.ones(4)],
        "opd_tool_call_masks": [torch.tensor([1, 1, 0, 0])],
    }

    apply_opd_kl_to_advantages(args, rollout_data, advantages, student_log_probs)

    # tool abs-top-50% => [-1.5], non-tool abs-top-50% => [-0.8]
    # reverse_kl_for_penalty = [0.0, -0.75, 0.0, -0.4]
    # advantage = 0 - reverse_kl_for_penalty
    expected = torch.tensor([0.0, 0.75, 0.0, 0.4])
    assert torch.allclose(advantages[0], expected)
