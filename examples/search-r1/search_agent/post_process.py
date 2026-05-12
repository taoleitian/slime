"""Post-process rewards: GRPO normalization + optional turn-level mask/reweight.

Replaces search_r1_opd.post_process_rewards for runs that do NOT use OPD KL loss.
Handles:
  - GRPO / GSPO / reinforce_plus_plus_baseline group normalization
  - error_case canonicalization (backward-compatible alias: zero_advantage)
  - turn-level credit assignment via compute_and_store_turn_advantages
"""

import torch

from slime.utils.types import Sample


def post_process_rewards(args, samples: list[Sample], **kwargs):
    """Compute training rewards from already-scored samples.

    Steps:
      1. Read raw rewards from sample.reward (set by search_agent.reward_func).
      2. Apply GRPO group normalization if configured.
      3. Canonicalize error_case/zero_advantage metadata (no post-normalization zeroing).
      4. Optionally compute turn-level mask/reweight signals via turn_reward module.

    Returns:
        (raw_rewards, rewards_for_training) as expected by the slime framework.
    """
    # ------------------------------------------------------------------
    # Step 1: extract raw rewards and outcome rewards from sample.reward
    # ------------------------------------------------------------------
    reward_key = getattr(args, "reward_key", "reward")
    raw_rewards: list[float] = []
    for s in samples:
        if isinstance(s.reward, dict):
            raw_rewards.append(float(s.reward.get(reward_key, 0.0)))
        else:
            raw_rewards.append(float(s.reward) if s.reward is not None else 0.0)

    # outcome_reward (EM score before format bonus) for turn advantage computation.
    outcome_rewards: list[float] = [
        float(s.metadata.get("search_r1_raw_reward", rr))
        if isinstance(getattr(s, "metadata", None), dict)
        else rr
        for s, rr in zip(samples, raw_rewards, strict=False)
    ]

    # ------------------------------------------------------------------
    # Step 2: GRPO group normalization
    # ------------------------------------------------------------------
    if args.advantage_estimator in ["grpo", "gspo", "reinforce_plus_plus_baseline"] and args.rewards_normalization:
        rewards_t = torch.tensor(raw_rewards, dtype=torch.float)
        if rewards_t.shape[-1] == args.n_samples_per_prompt * args.rollout_batch_size:
            rewards_t = rewards_t.reshape(-1, args.n_samples_per_prompt)
        else:
            rewards_t = rewards_t.view(-1, rewards_t.shape[-1])
        mean = rewards_t.mean(dim=-1, keepdim=True)
        rewards_t = rewards_t - mean
        std = rewards_t.std(dim=-1, keepdim=True)
        zero_std_mask = std <= 1e-12
        # Keep Search-R1 GRPO on group-mean centering only; std whitening can
        # amplify sparse 0/1 reward groups and make the policy update too sharp.
        # if args.advantage_estimator in ["grpo", "gspo"] and args.grpo_std_normalization:
        #     rewards_t = rewards_t / (std + 1e-6)
        rewards_t = torch.where(zero_std_mask, torch.zeros_like(rewards_t), rewards_t)
        grpo_advantages = rewards_t.flatten().tolist()
    else:
        grpo_advantages = list(raw_rewards)

    # ------------------------------------------------------------------
    # Step 3: canonicalize error_case metadata only.
    # Reward zeroing for error_case happens in reward_func (before normalization).
    # Do NOT force advantages to zero after normalization; let error_case samples
    # participate in GRPO group centering/whitening naturally.
    # ------------------------------------------------------------------
    for s in samples:
        meta = getattr(s, "metadata", None)
        if not isinstance(meta, dict):
            continue
        error_case = bool(meta.get("error_case", meta.get("zero_advantage", False)))
        meta["error_case"] = error_case
        meta["zero_advantage"] = error_case

    rewards_for_training = grpo_advantages

    # ------------------------------------------------------------------
    # Step 4: optional turn-level credit assignment
    # ------------------------------------------------------------------
    turn_reward_alpha = abs(float(getattr(args, "search_r1_turn_reward_alpha", 0.0)))
    if getattr(args, "search_r1_use_turn_reward", False) and turn_reward_alpha > 0.0:
        try:
            from .turn_reward import compute_and_store_turn_advantages
            compute_and_store_turn_advantages(
                args, samples, outcome_rewards, grpo_advantages=grpo_advantages
            )
        except Exception as exc:
            print(f"[TurnReward] compute_and_store_turn_advantages failed, skipping: {exc}")

    return raw_rewards, rewards_for_training
