import aiohttp
import torch

from slime.utils.types import Sample


def _serialize_prompt(prompt):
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
                content = "\n".join(str(item) for item in content)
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


def _build_teacher_text_with_reference(args, sample: Sample) -> str:
    prompt = sample.prompt
    prompt_str = _serialize_prompt(prompt)
    if getattr(args, "opd_teacher_use_reference_ground_truth", False):
        gt_field = getattr(args, "opd_teacher_reference_gt_field", "ground_truth")
        gt_text = _extract_reference_gt_text(sample, gt_field)
        ref_text = (
            "Here is a reference solution: "
            f"<answer>{gt_text}</answer> After understanding the reference solution, please try to solve this problem\n"
            "using your own approach below:"
        )
        if isinstance(prompt, list) and prompt:
            prompt_mod = []
            for i, msg in enumerate(prompt):
                if not isinstance(msg, dict):
                    prompt_mod.append(msg)
                    continue
                is_last_user = i == len(prompt) - 1 and str(msg.get("role", "user")) == "user"
                if is_last_user:
                    content = msg.get("content", "")
                    if isinstance(content, list):
                        content_str = "\n".join(str(x) for x in content)
                    else:
                        content_str = str(content)
                    prompt_mod.append({**msg, "content": f"{content_str} {ref_text}"})
                else:
                    prompt_mod.append(msg)
            prompt_str = _serialize_prompt(prompt_mod)
        else:
            prompt_str = f"{prompt_str} {ref_text}"

    response = sample.response if isinstance(sample.response, str) else str(sample.response)
    if response.startswith("<|im_start|>assistant"):
        return f"{prompt_str}\n{response}"
    return f"{prompt_str}\n<|im_start|>assistant\n{response}"


async def reward_func(args, sample, **kwargs):
    if getattr(args, "opd_teacher_use_reference_ground_truth", False):
        payload = {
            "text": _build_teacher_text_with_reference(args, sample),
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 0,
                "skip_special_tokens": False,
            },
            "return_logprob": True,
            "top_logprobs_num": 0,
            "logprob_start_len": 0,
        }
    else:
        payload = {
            "input_ids": sample.tokens,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 0,
                "skip_special_tokens": False,
            },
            "return_logprob": True,
            "top_logprobs_num": 0,
            "logprob_start_len": 0,
        }
    session_kwargs = {}
    async with aiohttp.ClientSession(**session_kwargs) as session:
        async with session.post(args.rm_url, json=payload) as resp:
            resp.raise_for_status()
            return await resp.json()


def post_process_rewards(args, samples: list[Sample], **kwargs):
    """Process rewards from teacher model and extract teacher log probabilities.

    This function:
    1. Extracts teacher log-probs from the reward response (which contains sglang's logprob output)
    2. Trims them to match the response length
    3. Stores them in sample.teacher_log_probs for OPD KL penalty computation
    4. Returns scalar rewards (0.0 for pure distillation) compatible with GRPO/PPO

    Note: The reward_func calls the teacher server which returns token-level log-probs.
    For pure on-policy distillation without task rewards, we return 0.0 for each sample.
    The actual learning signal comes from the OPD KL penalty applied in compute_advantages_and_returns.
    """
    raw_rewards = [sample.get_reward_value(args) for sample in samples]
    response_lengths = [sample.response_length for sample in samples]

    # Extract teacher log-probs from the sglang response
    teacher_log_probs = [
        torch.tensor([item[0] for item in reward["meta_info"]["input_token_logprobs"][1:]], dtype=torch.float32)
        for reward in raw_rewards
    ]
    teacher_log_probs = [
        t_log_prob[-response_length:]
        for t_log_prob, response_length in zip(teacher_log_probs, response_lengths, strict=False)
    ]

    for sample, t_log_probs in zip(samples, teacher_log_probs, strict=False):
        sample.teacher_log_probs = t_log_probs

    # Return scalar rewards for GRPO/PPO advantage estimator
    # For pure on-policy distillation, we use 0.0 as the task reward.
    # The learning signal comes entirely from the OPD KL penalty.
    # If you have task rewards, you can add them here.
    scalar_rewards = [0.0] * len(samples)

    return scalar_rewards, scalar_rewards
