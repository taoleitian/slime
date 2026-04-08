#!/usr/bin/env python3
"""Offline script: compute reverse KL between student and teacher logprobs from a rollout JSONL.

Reads a rollout JSONL (prompt, response, response_length), loads student and teacher
HuggingFace models locally, runs forward pass to get token-level logprobs for the
response part, then computes reverse KL (student || teacher) and visualizes.

No sglang/rollout server needed. Uses the same tokenizer for both models (from
--student-model) so token IDs align; teacher must support that vocab (e.g. same
model family).

Dependencies: torch, transformers, numpy; matplotlib (optional, for figures).

Usage:
  python examples/search-r1/scripts/compute_rollout_reverse_kl_offline.py \\
    rollout.jsonl \\
    --student-model /path/to/Qwen3-4B \\
    --teacher-model /path/to/Qwen3-32B \\
    -o ./reverse_kl_figs

  # Optional: limit samples and device
  python ... rollout.jsonl --student-model ... --teacher-model ... --max-samples 100 --device cuda:0

  # Multi-GPU: student on 1 GPU (cuda:1), teacher on 2 GPUs (cuda:2, cuda:3)
  python ... rollout.jsonl --student-model ... --teacher-model ... \\
    --student-device cuda:1 --teacher-devices cuda:2 cuda:3

  # Trajectory viz: teacher tokens + student per-token probability (red=low, white=high)
  python ... rollout.jsonl --student-model ... --teacher-model ... -o ./out \\
    --viz-sample 0 --viz-samples 2 5 10

  # Also write HTML token highlight (yellow/gold gradient, hover = student P / teacher P)
  python ... rollout.jsonl ... -o ./out --viz-sample 0 --viz-html
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _serialize_prompt(prompt: str | list[dict[str, Any]]) -> str:
    """Serialize prompt to text (same logic as search_r1_opd)."""
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        parts: list[str] = []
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


def build_full_text(record: dict) -> str:
    """Build full sequence text (prompt + assistant response) for tokenization."""
    prompt_str = _serialize_prompt(record["prompt"])
    response = record.get("response", "")
    if isinstance(response, list):
        response = str(response)
    if response.startswith("<|im_start|>assistant"):
        return prompt_str + response
    return f"{prompt_str}<|im_start|>assistant\n{response}"


def get_response_logprobs(
    model: torch.nn.Module,
    tokenizer: Any,
    full_input_ids: torch.Tensor,
    response_length: int,
    input_device: torch.device,
) -> list[float]:
    """Return per-token log P(token_t | context) for the response tokens (last response_length positions)."""
    if full_input_ids.dim() == 1:
        full_input_ids = full_input_ids.unsqueeze(0)
    full_input_ids = full_input_ids.to(input_device)
    L = full_input_ids.size(1)
    if response_length <= 0 or response_length >= L:
        return []
    resp_start = L - response_length
    # logits at position i predict token at i+1; we need logits[resp_start-1 : L-1] for response tokens
    with torch.no_grad():
        out = model(input_ids=full_input_ids)
    logits = out.logits  # (1, L, V)
    # slice: (1, response_length, V)
    logits_slice = logits[:, resp_start - 1 : L - 1, :]
    token_ids = full_input_ids[:, resp_start:L]  # (1, response_length)
    log_probs = torch.log_softmax(logits_slice.float(), dim=-1)
    # gather: (1, response_length)
    tok_logp = log_probs.gather(dim=-1, index=token_ids.unsqueeze(-1)).squeeze(-1)[0]
    return tok_logp.cpu().tolist()


def load_records(path: Path) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def run_offline_logprobs(
    records: list[dict],
    student_model: torch.nn.Module,
    teacher_model: torch.nn.Module,
    tokenizer: Any,
    student_device: torch.device,
    teacher_device: torch.device,
    max_length: int = 8192,
    only_indices: set[int] | None = None,
) -> list[dict]:
    """Fill rollout_log_probs and teacher_log_probs for each record.

    If only_indices is provided, only those sample indices will be forwarded
    through the models; other samples will receive empty logprob lists.
    """
    student_model.eval()
    teacher_model.eval()
    for i, rec in enumerate(records):
        if only_indices is not None and i not in only_indices:
            rec["rollout_log_probs"] = []
            rec["teacher_log_probs"] = []
            continue

        full_text = build_full_text(rec)
        response_length = int(rec.get("response_length", 0))
        if response_length <= 0:
            rec["rollout_log_probs"] = []
            rec["teacher_log_probs"] = []
            continue
        enc = tokenizer(
            full_text,
            add_special_tokens=True,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        input_ids = enc.input_ids[0]
        if input_ids.size(0) < response_length:
            rec["rollout_log_probs"] = []
            rec["teacher_log_probs"] = []
            continue
        try:
            student_lp = get_response_logprobs(
                student_model, tokenizer, input_ids, response_length, student_device
            )
            teacher_lp = get_response_logprobs(
                teacher_model, tokenizer, input_ids, response_length, teacher_device
            )
        except Exception as e:
            print(f"Sample {i} error: {e}", file=sys.stderr)
            student_lp = []
            teacher_lp = []
        rec["rollout_log_probs"] = student_lp
        rec["teacher_log_probs"] = teacher_lp
    return records


async def _sglang_fetch_input_logprobs(
    session: aiohttp.ClientSession,
    url: str,
    input_ids: list[int],
    timeout: float,
) -> list[float]:
    """Call an sglang server to get per-token log-probs over the input_ids.

    Expects sglang /generate-style JSON with meta_info.input_token_logprobs.
    """
    payload = {
        "input_ids": input_ids,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": 0,
            "skip_special_tokens": False,
        },
        "return_logprob": True,
        "logprob_start_len": 0,
    }
    async with session.post(url, json=payload, timeout=timeout) as resp:
        resp.raise_for_status()
        out = await resp.json()
    items = out.get("meta_info", {}).get("input_token_logprobs", [])
    logps: list[float] = []
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) < 1:
            continue
        lp = item[0]
        logps.append(0.0 if lp is None else float(lp))
    return logps


async def _run_offline_logprobs_sglang_async(
    records: list[dict],
    tokenizer: Any,
    student_url: str,
    teacher_url: str,
    max_length: int,
    timeout: float = 60.0,
    concurrency: int = 4,
    only_indices: set[int] | None = None,
    progress: bool = False,
) -> list[dict]:
    """Fill rollout_log_probs / teacher_log_probs using sglang HTTP servers.

    If only_indices is provided, only those sample indices will be sent to the
    HTTP backends; the rest will have empty logprob lists.
    """
    sem = asyncio.Semaphore(max(1, concurrency))
    total = len(records)

    async with aiohttp.ClientSession() as session:
        async def process_one(idx: int, rec: dict) -> None:
            if only_indices is not None and idx not in only_indices:
                rec["rollout_log_probs"] = []
                rec["teacher_log_probs"] = []
                if progress:
                    print(
                        f"[sglang] skipped sample {idx + 1}/{total} (not in only_indices)",
                        file=sys.stderr,
                    )
                return

            full_text = build_full_text(rec)
            response_length = int(rec.get("response_length", 0))
            if response_length <= 0:
                rec["rollout_log_probs"] = []
                rec["teacher_log_probs"] = []
                if progress:
                    print(
                        f"[sglang] finished sample {idx + 1}/{total} (empty response)",
                        file=sys.stderr,
                    )
                return

            enc = tokenizer(
                full_text,
                add_special_tokens=True,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            )
            input_ids = enc.input_ids[0].tolist()
            if len(input_ids) <= response_length:
                rec["rollout_log_probs"] = []
                rec["teacher_log_probs"] = []
                if progress:
                    print(
                        f"[sglang] finished sample {idx + 1}/{total} (input shorter than response_length)",
                        file=sys.stderr,
                    )
                return

            async with sem:
                try:
                    student_full, teacher_full = await asyncio.gather(
                        _sglang_fetch_input_logprobs(session, student_url, input_ids, timeout),
                        _sglang_fetch_input_logprobs(session, teacher_url, input_ids, timeout),
                    )
                except Exception as e:  # pragma: no cover - best-effort logging
                    print(f"Sample {idx} sglang error: {e}", file=sys.stderr)
                    rec["rollout_log_probs"] = []
                    rec["teacher_log_probs"] = []
                    if progress:
                        print(
                            f"[sglang] finished sample {idx + 1}/{total} (sglang error)",
                            file=sys.stderr,
                        )
                    return

            # Drop the first BOS logprob (index 0); match on_policy_distillation semantics.
            if len(student_full) > 1:
                student_full = student_full[1:]
            if len(teacher_full) > 1:
                teacher_full = teacher_full[1:]

            if len(student_full) < response_length or len(teacher_full) < response_length:
                rec["rollout_log_probs"] = []
                rec["teacher_log_probs"] = []
                if progress:
                    print(
                        f"[sglang] finished sample {idx + 1}/{total} (logprob sequence too short)",
                        file=sys.stderr,
                    )
                return

            rec["rollout_log_probs"] = student_full[-response_length:]
            rec["teacher_log_probs"] = teacher_full[-response_length:]
            if progress:
                print(
                    f"[sglang] finished sample {idx + 1}/{total}",
                    file=sys.stderr,
                )

        tasks = [process_one(i, rec) for i, rec in enumerate(records)]
        await asyncio.gather(*tasks)
    return records


def compute_reverse_kl_per_sample(records: list[dict]) -> tuple[list[dict], list[float], list[float], list[float]]:
    """Compute per-sample and per-token reverse KL."""
    mean_rkl_list = []
    sum_rkl_list = []
    all_token_rkl = []
    for rec in records:
        student_lp = rec.get("rollout_log_probs")
        teacher_lp = rec.get("teacher_log_probs")
        if not student_lp or not teacher_lp:
            rec["reverse_kl_mean"] = None
            rec["reverse_kl_sum"] = None
            rec["reverse_kl_n_tokens"] = 0
            continue
        student_lp = np.asarray(student_lp, dtype=np.float64)
        teacher_lp = np.asarray(teacher_lp, dtype=np.float64)
        n = min(len(student_lp), len(teacher_lp))
        if n == 0:
            rec["reverse_kl_mean"] = np.nan
            rec["reverse_kl_sum"] = np.nan
            rec["reverse_kl_n_tokens"] = 0
            mean_rkl_list.append(np.nan)
            sum_rkl_list.append(np.nan)
            continue
        student_lp = student_lp[:n]
        teacher_lp = teacher_lp[:n]
        reverse_kl_tokens = student_lp - teacher_lp
        mean_rkl = float(np.mean(reverse_kl_tokens))
        sum_rkl = float(np.sum(reverse_kl_tokens))
        rec["reverse_kl_mean"] = mean_rkl
        rec["reverse_kl_sum"] = sum_rkl
        rec["reverse_kl_n_tokens"] = n
        mean_rkl_list.append(mean_rkl)
        sum_rkl_list.append(sum_rkl)
        all_token_rkl.extend(reverse_kl_tokens.tolist())
    return records, mean_rkl_list, sum_rkl_list, all_token_rkl


def compute_toolcall_segment_kl(
    records: list[dict],
    tokenizer: Any,
    max_length: int = 8192,
) -> tuple[list[float], list[float]]:
    """Compute per-token reverse KL for assistant tokens inside <tool_call>...</tool_call>
    vs. the remaining assistant tokens (response part only).

    This only uses assistant response tokens (same as reverse KL computation) and never
    inspects or prints user-side content, so user information is effectively masked.
    """
    tool_token_rkl: list[float] = []
    non_tool_token_rkl: list[float] = []

    for rec in records:
        student_lp = rec.get("rollout_log_probs") or []
        teacher_lp = rec.get("teacher_log_probs") or []
        response_length = int(rec.get("response_length", 0))
        if not student_lp or not teacher_lp or response_length <= 0:
            rec["reverse_kl_tool_mean"] = None
            rec["reverse_kl_tool_n_tokens"] = 0
            rec["reverse_kl_non_tool_mean"] = None
            rec["reverse_kl_non_tool_n_tokens"] = 0
            continue

        n = min(len(student_lp), len(teacher_lp), response_length)
        if n <= 0:
            rec["reverse_kl_tool_mean"] = None
            rec["reverse_kl_tool_n_tokens"] = 0
            rec["reverse_kl_non_tool_mean"] = None
            rec["reverse_kl_non_tool_n_tokens"] = 0
            continue

        # Build full text and tokenize with offsets so we can map tokens back to
        # character spans and intersect with <tool_call> regions in the response.
        full_text = build_full_text(rec)
        try:
            enc = tokenizer(
                full_text,
                add_special_tokens=True,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                return_offsets_mapping=True,
            )
        except TypeError:
            # Tokenizer does not support offset mapping; skip segmentation.
            rec["reverse_kl_tool_mean"] = None
            rec["reverse_kl_tool_n_tokens"] = 0
            rec["reverse_kl_non_tool_mean"] = None
            rec["reverse_kl_non_tool_n_tokens"] = 0
            continue

        if "offset_mapping" not in enc:
            rec["reverse_kl_tool_mean"] = None
            rec["reverse_kl_tool_n_tokens"] = 0
            rec["reverse_kl_non_tool_mean"] = None
            rec["reverse_kl_non_tool_n_tokens"] = 0
            continue

        input_ids = enc.input_ids[0].tolist()
        offsets = enc["offset_mapping"][0].tolist()
        L = len(input_ids)
        if L < response_length or L != len(offsets):
            rec["reverse_kl_tool_mean"] = None
            rec["reverse_kl_tool_n_tokens"] = 0
            rec["reverse_kl_non_tool_mean"] = None
            rec["reverse_kl_non_tool_n_tokens"] = 0
            continue

        resp_start = L - response_length
        if resp_start < 0 or resp_start + n > len(offsets):
            rec["reverse_kl_tool_mean"] = None
            rec["reverse_kl_tool_n_tokens"] = 0
            rec["reverse_kl_non_tool_mean"] = None
            rec["reverse_kl_non_tool_n_tokens"] = 0
            continue

        response_offsets = offsets[resp_start : resp_start + n]

        # Compute absolute character spans for <tool_call>...</tool_call> regions
        # inside the assistant response text only.
        response_text = rec.get("response", "")
        if not isinstance(response_text, str):
            response_text = str(response_text)
        if not response_text:
            rec["reverse_kl_tool_mean"] = None
            rec["reverse_kl_tool_n_tokens"] = 0
            rec["reverse_kl_non_tool_mean"] = None
            rec["reverse_kl_non_tool_n_tokens"] = 0
            continue

        # The response is appended at the end of full_text in build_full_text().
        response_start_char = len(full_text) - len(response_text)
        tool_regions: list[tuple[int, int]] = []
        search_pos = 0
        open_tag = "<tool_call>"
        close_tag = "</tool_call>"
        while True:
            start_local = response_text.find(open_tag, search_pos)
            if start_local == -1:
                break
            end_local = response_text.find(close_tag, start_local)
            if end_local == -1:
                break
            start_abs = response_start_char + start_local
            end_abs = response_start_char + end_local + len(close_tag)
            tool_regions.append((start_abs, end_abs))
            search_pos = end_local + len(close_tag)

        # If there is no <tool_call> region, treat all tokens as "non-tool".
        if not tool_regions:
            student_lp_arr = np.asarray(student_lp[:n], dtype=np.float64)
            teacher_lp_arr = np.asarray(teacher_lp[:n], dtype=np.float64)
            reverse_kl_tokens = student_lp_arr - teacher_lp_arr
            rec["reverse_kl_tool_mean"] = None
            rec["reverse_kl_tool_n_tokens"] = 0
            rec["reverse_kl_non_tool_mean"] = float(np.mean(reverse_kl_tokens)) if reverse_kl_tokens.size else None
            rec["reverse_kl_non_tool_n_tokens"] = int(reverse_kl_tokens.size)
            non_tool_token_rkl.extend(reverse_kl_tokens.tolist())
            continue

        # Build a boolean mask for response tokens that fall inside any <tool_call> span.
        tool_mask: list[bool] = []
        for (start_char, end_char) in response_offsets:
            if start_char is None or end_char is None:
                tool_mask.append(False)
                continue
            in_tool = any(not (end_char <= a or start_char >= b) for (a, b) in tool_regions)
            tool_mask.append(bool(in_tool))

        student_lp_arr = np.asarray(student_lp[:n], dtype=np.float64)
        teacher_lp_arr = np.asarray(teacher_lp[:n], dtype=np.float64)
        reverse_kl_tokens = student_lp_arr - teacher_lp_arr
        tool_mask_arr = np.asarray(tool_mask, dtype=bool)
        tool_vals = reverse_kl_tokens[tool_mask_arr]
        non_tool_vals = reverse_kl_tokens[~tool_mask_arr]

        rec["reverse_kl_tool_mean"] = float(np.mean(tool_vals)) if tool_vals.size else None
        rec["reverse_kl_tool_n_tokens"] = int(tool_vals.size)
        rec["reverse_kl_non_tool_mean"] = float(np.mean(non_tool_vals)) if non_tool_vals.size else None
        rec["reverse_kl_non_tool_n_tokens"] = int(non_tool_vals.size)

        tool_token_rkl.extend(tool_vals.tolist())
        non_tool_token_rkl.extend(non_tool_vals.tolist())

    return tool_token_rkl, non_tool_token_rkl


def plot_figures(
    records: list[dict],
    mean_rkl: list[float],
    sum_rkl: list[float],
    all_token_rkl: list[float],
    out_dir: Path,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figures. pip install matplotlib", file=sys.stderr)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    valid_mean = [x for x in mean_rkl if x is not None and not (isinstance(x, float) and np.isnan(x))]
    valid_sum = [x for x in sum_rkl if x is not None and not (isinstance(x, float) and np.isnan(x))]

    fig, ax = plt.subplots(figsize=(6, 4))
    if valid_mean:
        ax.hist(valid_mean, bins=min(50, max(len(valid_mean) // 5, 10)), edgecolor="black", alpha=0.7)
        ax.axvline(np.mean(valid_mean), color="red", linestyle="--", label=f"mean = {np.mean(valid_mean):.4f}")
    ax.set_xlabel("Reverse KL (mean over tokens per sample)")
    ax.set_ylabel("Count")
    ax.set_title("Per-sample mean reverse KL (student || teacher)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "reverse_kl_mean_per_sample_hist.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    if valid_sum:
        ax.hist(valid_sum, bins=min(50, max(len(valid_sum) // 5, 10)), edgecolor="black", alpha=0.7)
        ax.axvline(np.mean(valid_sum), color="red", linestyle="--", label=f"mean = {np.mean(valid_sum):.4f}")
    ax.set_xlabel("Reverse KL (sum over tokens per sample)")
    ax.set_ylabel("Count")
    ax.set_title("Per-sample sum reverse KL (student || teacher)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "reverse_kl_sum_per_sample_hist.png", dpi=150)
    plt.close(fig)

    if all_token_rkl:
        fig, ax = plt.subplots(figsize=(6, 4))
        arr = np.array(all_token_rkl)
        arr = arr[np.isfinite(arr)]
        if len(arr) > 0:
            ax.hist(arr, bins=min(80, max(len(arr) // 20, 10)), edgecolor="black", alpha=0.7)
            ax.axvline(np.mean(arr), color="red", linestyle="--", label=f"mean = {np.mean(arr):.4f}")
        ax.set_xlabel("Reverse KL (per token)")
        ax.set_ylabel("Count")
        ax.set_title("Per-token reverse KL (student || teacher)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "reverse_kl_per_token_hist.png", dpi=150)
        plt.close(fig)

    means = []
    lengths = []
    for r in records:
        m = r.get("reverse_kl_mean")
        n = r.get("reverse_kl_n_tokens", 0)
        if m is not None and not (isinstance(m, float) and np.isnan(m)) and n > 0:
            means.append(m)
            lengths.append(n)
    if means and lengths:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(lengths, means, alpha=0.5, s=10)
        ax.set_xlabel("Response length (tokens)")
        ax.set_ylabel("Mean reverse KL per sample")
        ax.set_title("Mean reverse KL vs response length")
        fig.tight_layout()
        fig.savefig(out_dir / "reverse_kl_mean_vs_length.png", dpi=150)
        plt.close(fig)

    print(f"Figures saved under {out_dir}")


def score_to_color(score: float) -> str:
    """Map score in [0, 1] (10 discrete bands) to a green→red palette.

    Bands 1–5  (lowest KL)  → green tones  (light → dark)
    Bands 6–10 (highest KL) → red tones    (light → dark)
    """
    # 5 greens (low KL) and 5 reds (high KL)
    greens = ["#e5f5e0", "#c7e9c0", "#a1d99b", "#74c476", "#31a354"]
    reds = ["#fee0d2", "#fcae91", "#fb6a4a", "#de2d26", "#a50f15"]

    # Convert continuous 0–1 score back to band index 0–9 (equal-frequency binning already done upstream).
    band0 = int(round(score * 9.0))
    if band0 < 0:
        band0 = 0
    elif band0 > 9:
        band0 = 9

    if band0 <= 4:
        return greens[band0]
    return reds[band0 - 5]


def get_response_tokens_and_probs(
    record: dict,
    tokenizer: Any,
    max_length: int = 8192,
) -> list[tuple[str, float, float, float]]:
    """Return list of (token_str, token_reverse_kl, student_prob, teacher_prob) for the response part.

    token_reverse_kl is approximated as (student_logprob - teacher_logprob) on the
    realized token; student_prob / teacher_prob are exp of the respective logprobs.
    """
    full_text = build_full_text(record)
    response_length = int(record.get("response_length", 0))
    student_lp = record.get("rollout_log_probs") or []
    teacher_lp = record.get("teacher_log_probs") or []
    n = min(len(student_lp), len(teacher_lp), response_length)
    if n == 0:
        return []
    enc = tokenizer(
        full_text,
        add_special_tokens=True,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    input_ids = enc.input_ids[0].tolist()
    L = len(input_ids)
    resp_start = L - response_length
    if resp_start < 0:
        return []
    response_ids = input_ids[resp_start : resp_start + n]
    token_strs = tokenizer.convert_ids_to_tokens(response_ids)
    # Replace special tokens for display (e.g. ▁ with space)
    display_strs = []
    for s in token_strs:
        if s is None:
            display_strs.append("?")
        elif hasattr(tokenizer, "convert_tokens_to_string"):
            display_strs.append(tokenizer.convert_tokens_to_string([s]) or s)
        else:
            display_strs.append(s.replace("▁", " ").replace("</s>", "␂").replace("<s>", ""))
    student_lp_arr = np.asarray(student_lp[:n], dtype=np.float64)
    teacher_lp_arr = np.asarray(teacher_lp[:n], dtype=np.float64)
    token_reverse_kl = (student_lp_arr - teacher_lp_arr).tolist()
    student_probs = [float(np.exp(min(0.0, lp))) for lp in student_lp_arr]
    teacher_probs = [float(np.exp(min(0.0, lp))) for lp in teacher_lp_arr]
    return list(zip(display_strs, token_reverse_kl, student_probs, teacher_probs, strict=False))


def write_trajectory_html(
    record: dict,
    tokenizer: Any,
    out_path: Path,
    max_tokens: int = 120,
    max_length: int = 8192,
) -> None:
    """Write token trajectory as HTML with color-highlighted tokens (score ≈ per-token reverse KL).

    Higher KL (greater student/teacher disagreement) → stronger yellow/gold.
    The coloring is applied directly on the assistant response inside the conversation block.
    """
    data = get_response_tokens_and_probs(record, tokenizer, max_length=max_length)
    if not data:
        print(f"No token data for HTML viz, skip {out_path}", file=sys.stderr)
        return
    data = data[:max_tokens]
    tokens_str, token_reverse_kl, student_probs, teacher_probs = zip(*data, strict=False)
    tokens = list(tokens_str)

    # Equal-frequency 10-bin scheme based on KL rank within this sample.
    kl_values = np.asarray([max(0.0, float(v)) for v in token_reverse_kl], dtype=np.float64)
    if kl_values.size > 0:
        order = np.argsort(kl_values, kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(kl_values))

        # 10 equal-frequency bins: 0..9
        bin0 = (ranks * 10) // len(kl_values)
        bin0 = np.clip(bin0, 0, 9)

        bins = bin0 + 1               # 1..10
        scores = bin0.astype(np.float64) / 9.0  # 0..1
    else:
        kl_values = np.zeros(len(tokens), dtype=np.float64)
        bins = np.ones(len(tokens), dtype=np.int64)
        scores = np.zeros(len(tokens), dtype=np.float64)

    # Build raw conversation text (prompt + response) for display.
    try:
        prompt_text = _serialize_prompt(record.get("prompt", ""))
    except Exception:
        prompt_text = str(record.get("prompt", ""))
    response_text = record.get("response", "")
    if not isinstance(response_text, str):
        response_text = str(response_text)

    def _escape_html(s: str) -> str:
        return (
            s.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )

    prompt_html = _escape_html(prompt_text)

    # Build colored spans for the assistant response based on KL scores.
    spans = []
    for token, score, tp, sp, kv, band in zip(
        tokens, scores.tolist(), teacher_probs, student_probs, kl_values.tolist(), bins.tolist(), strict=False
    ):
        color = score_to_color(float(score))
        safe_token = (
            token.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )
        spans.append(
            f'<span class="token" style="background-color: {color};" '
            f'title="reverse KL={kv:.4f}, band={int(band)}/10, student P: {sp:.3f}, teacher P: {tp:.3f}">{safe_token}</span>'
        )

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Token highlight (per-token reverse KL)</title>
    <style>
        body {{
            font-family: "Segoe UI", system-ui, sans-serif;
            font-size: 18px;
            line-height: 1.6;
            max-width: 42em;
            margin: 2rem auto 4rem auto;
            padding: 0 1rem;
            color: #1a1a1a;
        }}
        h1 {{
            font-size: 1.6rem;
            margin-bottom: 0.5rem;
        }}
        h2 {{
            font-size: 1.2rem;
            margin-top: 1.5rem;
            margin-bottom: 0.5rem;
        }}
        pre.conversation {{
            white-space: pre-wrap;
            background-color: #f6f6f6;
            border-radius: 6px;
            padding: 0.75rem 0.9rem;
            font-size: 0.9em;
            border: 1px solid #e0e0e0;
        }}
        .token {{
            display: inline;
            padding: 0.1em 0.15em;
            margin: 0 0.05em;
            border-radius: 3px;
            transition: filter 0.15s ease;
        }}
        .token:hover {{
            filter: brightness(0.95);
        }}
    </style>
</head>
<body>
    <h1>Token highlight (per-token reverse KL)</h1>
    <h2>Conversation (prompt + response, response colored by reverse KL)</h2>
    <pre class="conversation">{prompt_html}<|im_start|>assistant
{''.join(spans)}</pre>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_content, encoding="utf-8")
    print(f"Saved trajectory HTML to {out_path}", file=sys.stderr)


def plot_trajectory_viz(
    record: dict,
    tokenizer: Any,
    out_path: Path,
    max_tokens: int = 120,
    max_length: int = 8192,
) -> None:
    """Draw teacher trajectory with per-token reverse KL heatmap.

    Each token in a box; background color encodes normalized reverse KL
    (white = low disagreement, dark red = high disagreement).
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
    except ImportError:
        print("matplotlib not installed; skipping trajectory viz.", file=sys.stderr)
        return

    data = get_response_tokens_and_probs(record, tokenizer, max_length=max_length)
    if not data:
        print(f"No token data for trajectory viz, skip {out_path}", file=sys.stderr)
        return
    data = data[:max_tokens]
    tokens_str, token_reverse_kl, _, _ = zip(*data, strict=False)

    # Equal-frequency 10-bin scheme based on KL rank within this sample.
    kl_values = np.asarray([max(0.0, float(v)) for v in token_reverse_kl], dtype=np.float64)
    if kl_values.size > 0:
        order = np.argsort(kl_values, kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(kl_values))

        bin0 = (ranks * 10) // len(kl_values)
        bin0 = np.clip(bin0, 0, 9)
    else:
        bin0 = np.zeros(len(tokens_str), dtype=np.int64)

    # Same 5-green + 5-red discrete palette as HTML.
    greens = ["#e5f5e0", "#c7e9c0", "#a1d99b", "#74c476", "#31a354"]
    reds = ["#fee0d2", "#fcae91", "#fb6a4a", "#de2d26", "#a50f15"]
    palette = greens + reds

    fig, ax = plt.subplots(figsize=(14, 2.2))
    ax.set_axis_off()
    ax.set_title("Teacher trajectory  →  per-token reverse KL [white=low, red=high]", fontsize=10)

    x, y = 0.02, 0.6
    step_x = 0.038
    step_y = 0.45
    x_max = 0.98
    tokens_per_line = max(1, int((x_max - 0.02) / step_x))
    fontsize = 7

    for i, (tok, band0) in enumerate(zip(tokens_str, bin0.tolist(), strict=False)):
        band0 = int(np.clip(band0, 0, 9))
        color = palette[band0]
        tok_clean = tok.replace("\n", "↵")[:12]
        ax.text(x, y, tok_clean, fontsize=fontsize, ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.12", facecolor=color, edgecolor="gray", linewidth=0.4))
        x += step_x
        if (i + 1) % tokens_per_line == 0:
            x = 0.02
            y -= step_y
        if y < 0.15:
            break

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved trajectory viz to {out_path}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offline: compute reverse KL from rollout JSONL using local student/teacher models."
    )
    parser.add_argument("jsonl", type=Path, help="Path to rollout JSONL (prompt, response, response_length)")
    parser.add_argument("--student-model", required=True, help="HuggingFace path for student model (tokenizer taken from here)")
    parser.add_argument("--teacher-model", required=True, help="Teacher model path. Used as HF checkpoint when backend=hf; ignored for backend=sglang.")
    parser.add_argument(
        "--backend",
        choices=["hf", "sglang"],
        default="hf",
        help="Which backend to use for computing log-probs: 'hf' (load local HuggingFace models) "
        "or 'sglang' (call HTTP servers that serve the models).",
    )
    parser.add_argument(
        "--student-url",
        default=None,
        help="sglang HTTP endpoint for the student model (e.g. http://127.0.0.1:30000/generate). "
        "Required when --backend=sglang.",
    )
    parser.add_argument(
        "--teacher-url",
        default=None,
        help="sglang HTTP endpoint for the teacher model. Required when --backend=sglang.",
    )
    parser.add_argument("-o", "--out-dir", type=Path, default=None, help="Output directory for figures")
    parser.add_argument("--max-samples", type=int, default=None, help="Max number of samples to process (default: all)")
    parser.add_argument("--device", default=None, help="Single device for both models (overridden by --student-device/--teacher-devices)")
    parser.add_argument(
        "--student-device",
        default=None,
        help="Device for student model (e.g. cuda:1). With --teacher-devices, use one GPU for student.",
    )
    parser.add_argument(
        "--teacher-devices",
        nargs="+",
        default=None,
        help="Devices for teacher model (e.g. cuda:2 cuda:3). Teacher is loaded with device_map=auto on these GPUs only.",
    )
    parser.add_argument("--max-length", type=int, default=8192, help="Max sequence length for tokenizer / sglang input_ids")
    parser.add_argument("--no-plot", action="store_true", help="Skip generating figures")
    parser.add_argument(
        "--viz-sample",
        type=int,
        default=None,
        metavar="N",
        help="Draw teacher-trajectory + student per-token prob viz for sample index N (saved to out-dir).",
    )
    parser.add_argument(
        "--viz-samples",
        nargs="+",
        type=int,
        default=None,
        metavar="N",
        help="Draw trajectory viz for multiple sample indices (e.g. --viz-samples 0 5 10).",
    )
    parser.add_argument("--viz-max-tokens", type=int, default=120, help="Max tokens to show per trajectory viz")
    parser.add_argument(
        "--viz-html",
        action="store_true",
        help="Also write HTML token-highlight files (yellow/gold gradient, hover for student/teacher P).",
    )
    parser.add_argument(
        "--only-viz-samples",
        action="store_true",
        help="Only compute logprobs / reverse KL for samples specified by --viz-sample / --viz-samples.",
    )
    args = parser.parse_args()

    if not args.jsonl.exists():
        print(f"File not found: {args.jsonl}", file=sys.stderr)
        return 1

    records = load_records(args.jsonl)
    if not records:
        print("No records in JSONL.", file=sys.stderr)
        return 1

    if args.max_samples is not None and args.max_samples > 0:
        records = records[: args.max_samples]
        print(f"Processing first {len(records)} samples.", file=sys.stderr)

    viz_indices: list[int] = []
    if args.viz_sample is not None:
        viz_indices.append(args.viz_sample)
    if args.viz_samples:
        viz_indices.extend(args.viz_samples)
    only_indices: set[int] | None = None
    if args.only_viz_samples and viz_indices:
        only_indices = {i for i in viz_indices if 0 <= i < len(records)}
        if not only_indices:
            print(
                "--only-viz-samples was set but none of the requested viz indices are within range; "
                "no samples will be processed.",
                file=sys.stderr,
            )

    print(f"Loading tokenizer from {args.student_model} ...", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)

    if args.backend == "sglang":
        if not args.student_url or not args.teacher_url:
            print("--student-url and --teacher-url are required when --backend=sglang", file=sys.stderr)
            return 1
        print(
            f"Using sglang backends: student={args.student_url}, teacher={args.teacher_url}",
            file=sys.stderr,
        )
        records = asyncio.run(
            _run_offline_logprobs_sglang_async(
                records,
                tokenizer,
                args.student_url,
                args.teacher_url,
                max_length=args.max_length,
                only_indices=only_indices,
            )
        )
    else:
        use_cuda = torch.cuda.is_available()
        default_dtype = torch.bfloat16 if use_cuda else torch.float32

        # Resolve student and teacher devices
        if args.student_device is not None or args.teacher_devices is not None:
            if args.teacher_devices:
                teacher_devices = [torch.device(d) for d in args.teacher_devices]
                teacher_gpu_indices = [d.index for d in teacher_devices if d.type == "cuda" and d.index >= 0]
                teacher_input_device = teacher_devices[0]
            else:
                teacher_gpu_indices = []
                teacher_input_device = torch.device(args.student_device or "cuda:0")
            if args.student_device is not None:
                student_device = torch.device(args.student_device)
            elif teacher_gpu_indices:
                n_gpus = torch.cuda.device_count()
                student_idx = next((i for i in range(n_gpus) if i not in teacher_gpu_indices), 0)
                student_device = torch.device(f"cuda:{student_idx}")
            else:
                student_device = torch.device("cuda:0")
        else:
            single = torch.device(args.device or ("cuda" if use_cuda else "cpu"))
            student_device = teacher_input_device = single
            teacher_gpu_indices = []

        # Load teacher first when using multiple GPUs so it takes its devices, then student gets the remaining one
        if args.teacher_devices:
            print(
                f"Loading teacher model from {args.teacher_model} (device_map on GPUs {teacher_gpu_indices}) ...",
                file=sys.stderr,
            )
            n_gpus = torch.cuda.device_count()
            max_memory = {i: "0MiB" for i in range(n_gpus)}
            for i in teacher_gpu_indices:
                max_memory[i] = "40GiB"  # leave headroom on ~44GB cards; 32B bf16 needs ~32GB per GPU on 2 GPUs
            teacher_model = AutoModelForCausalLM.from_pretrained(
                args.teacher_model,
                trust_remote_code=True,
                torch_dtype=default_dtype,
                device_map="auto",
                max_memory=max_memory,
            )
            teacher_input_device = next(teacher_model.parameters()).device
            teacher_model.eval()
            print(f"Teacher on devices {teacher_gpu_indices}, input on {teacher_input_device}", file=sys.stderr)
        else:
            teacher_gpu_indices = []

        print(f"Loading student model from {args.student_model} on {student_device} ...", file=sys.stderr)
        student_model = AutoModelForCausalLM.from_pretrained(
            args.student_model,
            trust_remote_code=True,
            torch_dtype=default_dtype,
        )
        student_model = student_model.to(student_device)
        student_model.eval()

        if not teacher_gpu_indices:
            print(f"Loading teacher model from {args.teacher_model} on {teacher_input_device} ...", file=sys.stderr)
            teacher_model = AutoModelForCausalLM.from_pretrained(
                args.teacher_model,
                trust_remote_code=True,
                torch_dtype=default_dtype,
            ).to(teacher_input_device)
            teacher_model.eval()

        records = run_offline_logprobs(
            records,
            student_model,
            teacher_model,
            tokenizer,
            student_device,
            teacher_input_device,
            max_length=args.max_length,
            only_indices=only_indices,
        )
    records, mean_rkl_list, sum_rkl_list, all_token_rkl = compute_reverse_kl_per_sample(records)

    # Extra breakdown: KL for assistant tokens inside <tool_call> vs remaining assistant tokens.
    tool_token_rkl, non_tool_token_rkl = compute_toolcall_segment_kl(
        records,
        tokenizer,
        max_length=args.max_length,
    )

    valid_mean = [x for x in mean_rkl_list if x is not None and not (isinstance(x, float) and np.isnan(x))]
    valid_sum = [x for x in sum_rkl_list if x is not None and not (isinstance(x, float) and np.isnan(x))]

    print("=== Reverse KL (student || teacher) summary ===")
    print(f"Total samples: {len(records)}")
    print(f"Samples with both logprobs: {len(valid_mean)}")
    if valid_mean:
        print(f"Per-sample mean reverse KL: mean = {np.mean(valid_mean):.6f}, std = {np.std(valid_mean):.6f}")
        print(f"Per-sample mean reverse KL: min = {np.min(valid_mean):.6f}, max = {np.max(valid_mean):.6f}")
    if valid_sum:
        print(f"Per-sample sum reverse KL: mean = {np.mean(valid_sum):.6f}, std = {np.std(valid_sum):.6f}")
    if all_token_rkl:
        arr = np.array(all_token_rkl)
        arr = arr[np.isfinite(arr)]
        if len(arr) > 0:
            print(f"Per-token reverse KL (all tokens): mean = {np.mean(arr):.6f}, std = {np.std(arr):.6f}")

    if tool_token_rkl:
        arr_tool = np.array(tool_token_rkl)
        arr_tool = arr_tool[np.isfinite(arr_tool)]
        if len(arr_tool) > 0:
            print(
                f"Per-token reverse KL (assistant <tool_call> tokens): "
                f"mean = {np.mean(arr_tool):.6f}, std = {np.std(arr_tool):.6f}, count = {len(arr_tool)}"
            )
    if non_tool_token_rkl:
        arr_nt = np.array(non_tool_token_rkl)
        arr_nt = arr_nt[np.isfinite(arr_nt)]
        if len(arr_nt) > 0:
            print(
                f"Per-token reverse KL (assistant non-<tool_call> tokens): "
                f"mean = {np.mean(arr_nt):.6f}, std = {np.std(arr_nt):.6f}, count = {len(arr_nt)}"
            )

    if args.out_dir and not args.no_plot:
        plot_figures(records, mean_rkl_list, sum_rkl_list, all_token_rkl, args.out_dir)

    if viz_indices:
        viz_dir = args.out_dir or Path("reverse_kl_viz")
        viz_dir.mkdir(parents=True, exist_ok=True)
        for idx in viz_indices:
            if 0 <= idx < len(records):
                out_path = viz_dir / f"trajectory_sample_{idx}.png"
                plot_trajectory_viz(
                    records[idx],
                    tokenizer,
                    out_path,
                    max_tokens=args.viz_max_tokens,
                    max_length=args.max_length,
                )
                if args.viz_html:
                    html_path = viz_dir / f"trajectory_sample_{idx}.html"
                    write_trajectory_html(
                        records[idx],
                        tokenizer,
                        html_path,
                        max_tokens=args.viz_max_tokens,
                        max_length=args.max_length,
                    )
            else:
                print(f"Viz skip: sample index {idx} out of range [0, {len(records)})", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
