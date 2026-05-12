import aiohttp
import numpy as np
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


def _extract_teacher_topk(
    reward: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-position top-k token IDs and log-probs from a sglang response dict.

    sglang returns ``input_top_logprobs`` as a list[T] of list[k] of [logprob, token_id]
    pairs. Returns two numpy arrays of shape [T, k]:
        - topk_ids[t, :]     : token IDs at position t
        - topk_logprobs[t, :]: log-probs at position t
    Returns empty (0, 0) arrays when ``input_top_logprobs`` is absent.

    Uses np.array() for vectorized C-level extraction instead of Python loops,
    which is ~100x faster for typical T=4096, k=20 inputs.
    """
    top_lp_per_pos = reward.get("meta_info", {}).get("input_top_logprobs", [])
    if not top_lp_per_pos:
        return np.empty((0, 0), dtype=np.int32), np.empty((0, 0), dtype=np.float32)
    try:
        # Fast path: regular [T, k, 2] layout — one C-level copy.
        arr = np.array(top_lp_per_pos, dtype=np.float64)  # [T, k, 2]
        lps = arr[:, :, 0].astype(np.float32)
        ids = arr[:, :, 1].astype(np.int32)
        return ids, lps
    except (ValueError, TypeError):
        # Fallback for irregular k / malformed entries:
        # sanitize rows then pad to dense [T, k_max] arrays.
        rows_ids: list[list[int]] = []
        rows_lps: list[list[float]] = []
        k_max = 0
        for candidates in top_lp_per_pos:
            ids_row: list[int] = []
            lps_row: list[float] = []
            if isinstance(candidates, (list, tuple)):
                for entry in candidates:
                    if not (isinstance(entry, (list, tuple)) and len(entry) >= 2):
                        continue
                    lp, tok = entry[0], entry[1]
                    try:
                        tok_i = int(tok) if tok is not None else 0
                    except Exception:
                        tok_i = 0
                    try:
                        lp_f = float(lp) if lp is not None else -1e9
                    except Exception:
                        lp_f = -1e9
                    ids_row.append(tok_i)
                    lps_row.append(lp_f)

            if not ids_row:
                ids_row = [0]
                lps_row = [0.0]

            rows_ids.append(ids_row)
            rows_lps.append(lps_row)
            if len(ids_row) > k_max:
                k_max = len(ids_row)

        if k_max <= 0:
            return np.empty((0, 0), dtype=np.int32), np.empty((0, 0), dtype=np.float32)

        T = len(rows_ids)
        topk_ids = np.zeros((T, k_max), dtype=np.int32)
        topk_logprobs = np.full((T, k_max), -1e9, dtype=np.float32)
        for i, (ids_row, lps_row) in enumerate(zip(rows_ids, rows_lps, strict=False)):
            n = min(len(ids_row), k_max)
            topk_ids[i, :n] = np.asarray(ids_row[:n], dtype=np.int32)
            topk_logprobs[i, :n] = np.asarray(lps_row[:n], dtype=np.float32)
        return topk_ids, topk_logprobs


async def reward_func(args, sample, **kwargs):
    # Request teacher top-k distributions when forward KL is selected.
    top_logprobs_num = (
        int(getattr(args, "opd_forward_kl_top_k", 10))
        if getattr(args, "opd_kl_type", "reverse") == "forward"
        else 0
    )
    if getattr(args, "opd_teacher_use_reference_ground_truth", False):
        payload = {
            "text": _build_teacher_text_with_reference(args, sample),
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 0,
                "skip_special_tokens": False,
            },
            "return_logprob": True,
            "top_logprobs_num": top_logprobs_num,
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
            "top_logprobs_num": top_logprobs_num,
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
    4. When --opd-kl-type=forward, also extracts top-k distributions into
       sample.teacher_topk_ids and sample.teacher_topk_logprobs.
    5. Returns scalar rewards (0.0 for pure distillation) compatible with GRPO/PPO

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

    # Extract teacher top-k distributions for forward KL (only when requested).
    if getattr(args, "opd_kl_type", "reverse") == "forward":
        for sample, reward, resp_len in zip(samples, raw_rewards, response_lengths, strict=False):
            topk_ids_full, topk_lp_full = _extract_teacher_topk(reward)
            # Skip BOS (index 0) and trim to response length.
            topk_ids_full = topk_ids_full[1:]
            topk_lp_full = topk_lp_full[1:]
            sample.teacher_topk_ids = (
                np.ascontiguousarray(topk_ids_full[-resp_len:]) if resp_len > 0 else np.empty((0, 0), dtype=np.int32)
            )
            sample.teacher_topk_logprobs = (
                np.ascontiguousarray(topk_lp_full[-resp_len:]) if resp_len > 0 else np.empty((0, 0), dtype=np.float32)
            )

    # Return scalar rewards for GRPO/PPO advantage estimator
    # For pure on-policy distillation, we use 0.0 as the task reward.
    # The learning signal comes entirely from the OPD KL penalty.
    # If you have task rewards, you can add them here.
    scalar_rewards = [0.0] * len(samples)

    return scalar_rewards, scalar_rewards
