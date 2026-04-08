#!/usr/bin/env python3
"""Offline script: compute reverse KL between student and teacher logprobs
on the **ground-truth answer tokens**, given rollout JSONL.

Compared to `compute_rollout_reverse_kl_offline.py`, this script does **not**
use the model's generated `response` field. Instead, it:

- reads a ground-truth answer field from each JSON record (configurable);
- constructs the conversation as: prompt + `<|im_start|>assistant\n` + ground-truth answer;
- computes token-level logprobs of the ground-truth answer tokens under
  both student and teacher;
- then computes reverse KL (student || teacher) over those tokens.

Dependencies: torch, transformers, numpy; matplotlib (optional, for figures).

Typical usage:

  python scripts/compute_gt_reverse_kl_offline.py \\
    rollout.jsonl \\
    --student-model /path/to/Qwen3-4B \\
    --teacher-model /path/to/Qwen3-32B \\
    --gt-field ground_truth_answer \\
    -o ./reverse_kl_gt_figs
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


def _get_gt_text(record: dict, gt_field: str) -> str:
    """Extract ground-truth answer text from record.

    Used to expose a reference solution to the *teacher* via the prompt.
    """
    if gt_field not in record:
        return ""
    val: Any = record.get(gt_field, "")

    # Handle nested structures commonly used for labels, e.g.:
    # "label": {"ground_truth": {"target": ["1905"]}}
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


def build_student_full_text(record: dict) -> str:
    """Build full sequence text (prompt + assistant response) for the *student*."""
    prompt_str = _serialize_prompt(record["prompt"])
    response = record.get("response", "")
    if isinstance(response, list):
        response = str(response)
    if isinstance(response, str) and response.startswith("<|im_start|>assistant"):
        return prompt_str + response
    return f"{prompt_str}<|im_start|>assistant\n{response}"


def build_teacher_full_text_with_ref(record: dict, gt_field: str) -> str:
    """Build full sequence for the *teacher*:

    prompt + inline reference solution text + assistant response.

    The reference text is appended directly after the user's question in the
    *last user message* content (inside the <|im_start|>user ... <|im_end|>
    block), as requested:

      <|im_start|>user
      question ... Here is a reference solution: <answer>{GT}</answer> ...
      using your own approach below:
      <|im_end|>
      <|im_start|>assistant
      {student_response}
    """
    gt = _get_gt_text(record, gt_field)
    ref_text = (
        "Here is a reference solution: "
        f"<answer>{gt}</answer> After understanding the reference solution, please try to solve this problem\n"
        "using your own approach below:"
    )

    prompt = record["prompt"]
    # If prompt is structured messages, inject ref_text into the last user message content.
    if isinstance(prompt, list) and prompt:
        prompt_mod = []
        for i, msg in enumerate(prompt):
            if not isinstance(msg, dict):
                prompt_mod.append(msg)
                continue
            if i == len(prompt) - 1 and str(msg.get("role", "user")) == "user":
                content = msg.get("content", "")
                if isinstance(content, list):
                    content_str = "\n".join(str(x) for x in content)
                else:
                    content_str = str(content)
                content_str = f"{content_str} {ref_text}"
                prompt_mod.append({**msg, "content": content_str})
            else:
                prompt_mod.append(msg)
        prompt_str = _serialize_prompt(prompt_mod)
    else:
        # Fallback: append ref_text to serialized prompt.
        base_prompt = _serialize_prompt(prompt)
        prompt_str = f"{base_prompt} {ref_text}"

    prefix = f"{prompt_str}\n"

    response = record.get("response", "")
    if isinstance(response, list):
        response = str(response)
    if isinstance(response, str) and response.startswith("<|im_start|>assistant"):
        return prefix + response
    return f"{prefix}<|im_start|>assistant\n{response}"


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
    gt_field: str,
    max_length: int,
    timeout: float = 60.0,
    concurrency: int = 4,
    only_indices: set[int] | None = None,
    progress: bool = False,
) -> list[dict]:
    """Fill rollout_log_probs / teacher_log_probs using sglang HTTP servers.

    Student sees the *original* prompt; teacher sees the same prompt but with
    an extra reference-solution block injected before the assistant response.
    Reverse KL is computed on the student response tokens.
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
                        f"[sglang-gt] skipped sample {idx + 1}/{total} (not in only_indices)",
                        file=sys.stderr,
                    )
                return
            response_length = int(rec.get("response_length", 0))
            if response_length <= 0:
                rec["rollout_log_probs"] = []
                rec["teacher_log_probs"] = []
                if progress:
                    print(
                        f"[sglang-gt] finished sample {idx + 1}/{total} (empty response)",
                        file=sys.stderr,
                    )
                return

            student_full = build_student_full_text(rec)
            teacher_full = build_teacher_full_text_with_ref(rec, gt_field)
            try:
                enc_student = tokenizer(
                    student_full,
                    add_special_tokens=True,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                )
                enc_teacher = tokenizer(
                    teacher_full,
                    add_special_tokens=True,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                )
            except Exception as e:
                print(f"Sample {idx} tokenization error (sglang backend): {e}", file=sys.stderr)
                rec["rollout_log_probs"] = []
                rec["teacher_log_probs"] = []
                return

            input_ids_student = enc_student.input_ids[0].tolist()
            input_ids_teacher = enc_teacher.input_ids[0].tolist()

            if len(input_ids_student) <= response_length or len(input_ids_teacher) <= response_length:
                rec["rollout_log_probs"] = []
                rec["teacher_log_probs"] = []
                if progress:
                    print(
                        f"[sglang-gt] finished sample {idx + 1}/{total} (input shorter than response_length)",
                        file=sys.stderr,
                    )
                return

            async with sem:
                try:
                    student_full, teacher_full = await asyncio.gather(
                        _sglang_fetch_input_logprobs(session, student_url, input_ids_student, timeout),
                        _sglang_fetch_input_logprobs(session, teacher_url, input_ids_teacher, timeout),
                    )
                except Exception as e:  # pragma: no cover
                    print(f"Sample {idx} sglang error: {e}", file=sys.stderr)
                    rec["rollout_log_probs"] = []
                    rec["teacher_log_probs"] = []
                    rec["gt_response_length"] = 0
                    if progress:
                        print(
                            f"[sglang-gt] finished sample {idx + 1}/{total} (sglang error)",
                            file=sys.stderr,
                        )
                    return

            # Drop first BOS logprob if present, to match on_policy_distillation semantics.
            if len(student_full) > 1:
                student_full = student_full[1:]
            if len(teacher_full) > 1:
                teacher_full = teacher_full[1:]

            if len(student_full) < response_length or len(teacher_full) < response_length:
                rec["rollout_log_probs"] = []
                rec["teacher_log_probs"] = []
                if progress:
                    print(
                        f"[sglang-gt] finished sample {idx + 1}/{total} (logprob sequence too short)",
                        file=sys.stderr,
                    )
                return

            rec["rollout_log_probs"] = student_full[-response_length:]
            rec["teacher_log_probs"] = teacher_full[-response_length:]
            if progress:
                print(
                    f"[sglang-gt] finished sample {idx + 1}/{total}",
                    file=sys.stderr,
                )

        tasks = [process_one(i, rec) for i, rec in enumerate(records)]
        await asyncio.gather(*tasks)
    return records


def get_response_logprobs(
    model: torch.nn.Module,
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


def run_offline_logprobs_with_gt(
    records: list[dict],
    student_model: torch.nn.Module,
    teacher_model: torch.nn.Module,
    tokenizer: Any,
    student_device: torch.device,
    teacher_device: torch.device,
    gt_field: str,
    max_length: int = 8192,
    only_indices: set[int] | None = None,
) -> list[dict]:
    """Fill rollout_log_probs and teacher_log_probs for each record.

    Student sees the original prompt; teacher sees an extra reference-solution
    block (built from `gt_field`) injected before the assistant response.
    Reverse KL is computed on the student response tokens.
    """
    student_model.eval()
    teacher_model.eval()

    for i, rec in enumerate(records):
        if only_indices is not None and i not in only_indices:
            rec["rollout_log_probs"] = []
            rec["teacher_log_probs"] = []
            continue
        response_length = int(rec.get("response_length", 0))
        if response_length <= 0:
            rec["rollout_log_probs"] = []
            rec["teacher_log_probs"] = []
            continue

        student_full = build_student_full_text(rec)
        teacher_full = build_teacher_full_text_with_ref(rec, gt_field)
        try:
            enc_student = tokenizer(
                student_full,
                add_special_tokens=True,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            )
            enc_teacher = tokenizer(
                teacher_full,
                add_special_tokens=True,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            )
        except Exception as e:
            print(f"Sample {i} tokenization error: {e}", file=sys.stderr)
            rec["rollout_log_probs"] = []
            rec["teacher_log_probs"] = []
            continue

        input_ids_student = enc_student.input_ids[0]
        input_ids_teacher = enc_teacher.input_ids[0]

        if input_ids_student.size(0) <= response_length or input_ids_teacher.size(0) <= response_length:
            rec["rollout_log_probs"] = []
            rec["teacher_log_probs"] = []
            continue

        try:
            student_lp = get_response_logprobs(
                student_model,
                input_ids_student,
                response_length,
                student_device,
            )
            teacher_lp = get_response_logprobs(
                teacher_model,
                input_ids_teacher,
                response_length,
                teacher_device,
            )
        except Exception as e:
            print(f"Sample {i} forward error: {e}", file=sys.stderr)
            student_lp = []
            teacher_lp = []

        rec["rollout_log_probs"] = student_lp
        rec["teacher_log_probs"] = teacher_lp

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
    ax.set_xlabel("Reverse KL (mean over GT tokens per sample)")
    ax.set_ylabel("Count")
    ax.set_title("Per-sample mean reverse KL on ground-truth answer (student || teacher)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "reverse_kl_gt_mean_per_sample_hist.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    if valid_sum:
        ax.hist(valid_sum, bins=min(50, max(len(valid_sum) // 5, 10)), edgecolor="black", alpha=0.7)
        ax.axvline(np.mean(valid_sum), color="red", linestyle="--", label=f"mean = {np.mean(valid_sum):.4f}")
    ax.set_xlabel("Reverse KL (sum over GT tokens per sample)")
    ax.set_ylabel("Count")
    ax.set_title("Per-sample sum reverse KL on ground-truth answer (student || teacher)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "reverse_kl_gt_sum_per_sample_hist.png", dpi=150)
    plt.close(fig)

    if all_token_rkl:
        fig, ax = plt.subplots(figsize=(6, 4))
        arr = np.array(all_token_rkl)
        arr = arr[np.isfinite(arr)]
        if len(arr) > 0:
            ax.hist(arr, bins=min(80, max(len(arr) // 20, 10)), edgecolor="black", alpha=0.7)
            ax.axvline(np.mean(arr), color="red", linestyle="--", label=f"mean = {np.mean(arr):.4f}")
        ax.set_xlabel("Reverse KL (per GT token)")
        ax.set_ylabel("Count")
        ax.set_title("Per-token reverse KL on ground-truth answer (student || teacher)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "reverse_kl_gt_per_token_hist.png", dpi=150)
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
        ax.set_xlabel("Ground-truth answer length (tokens)")
        ax.set_ylabel("Mean reverse KL per sample")
        ax.set_title("Mean reverse KL vs GT answer length")
        fig.tight_layout()
        fig.savefig(out_dir / "reverse_kl_gt_mean_vs_length.png", dpi=150)
        plt.close(fig)

    print(f"Figures saved under {out_dir}")


def score_to_color(score: float) -> str:
    """Map score in [0, 1] (10 discrete bands) to a green→red palette (copy of rollout script)."""
    greens = ["#e5f5e0", "#c7e9c0", "#a1d99b", "#74c476", "#31a354"]
    reds = ["#fee0d2", "#fcae91", "#fb6a4a", "#de2d26", "#a50f15"]
    band0 = int(round(score * 9.0))
    if band0 < 0:
        band0 = 0
    elif band0 > 9:
        band0 = 9
    if band0 <= 4:
        return greens[band0]
    return reds[band0 - 5]


def get_gt_tokens_and_probs(
    record: dict,
    tokenizer: Any,
    max_length: int = 8192,
) -> list[tuple[str, float, float, float]]:
    """Return list of (token_str, token_reverse_kl, student_prob, teacher_prob) for the response part.

    Uses the teacher's view of the conversation (prompt + reference solution + assistant response),
    but colors only the assistant response tokens.
    """
    full_text = build_teacher_full_text_with_ref(record, gt_field=record.get("_gt_field_for_viz", "ground_truth"))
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
    """Write GT token trajectory as HTML with color-highlighted tokens (per-token reverse KL)."""
    data = get_gt_tokens_and_probs(record, tokenizer, max_length=max_length)
    if not data:
        print(f"No token data for HTML viz, skip {out_path}", file=sys.stderr)
        return
    data = data[:max_tokens]
    tokens_str, token_reverse_kl, student_probs, teacher_probs = zip(*data, strict=False)
    tokens = list(tokens_str)

    kl_values = np.asarray([max(0.0, float(v)) for v in token_reverse_kl], dtype=np.float64)
    if kl_values.size > 0:
        order = np.argsort(kl_values, kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(kl_values))
        bin0 = (ranks * 10) // len(kl_values)
        bin0 = np.clip(bin0, 0, 9)
        bins = bin0 + 1
        scores = bin0.astype(np.float64) / 9.0
    else:
        kl_values = np.zeros(len(tokens), dtype=np.float64)
        bins = np.ones(len(tokens), dtype=np.int64)
        scores = np.zeros(len(tokens), dtype=np.float64)

    # Rebuild the teacher-side prompt for display: original prompt + reference solution block.
    prompt_for_viz = record.get("prompt", "")
    gt = _get_gt_text(record, record.get("_gt_field_for_viz", "ground_truth"))
    ref_text = (
        "Here is a reference solution: "
        f"<answer>{gt}</answer> After understanding the reference solution, please try to solve this problem\n"
        "using your own approach below:"
    )
    if isinstance(prompt_for_viz, list) and prompt_for_viz:
        prompt_mod = []
        for i, msg in enumerate(prompt_for_viz):
            if not isinstance(msg, dict):
                prompt_mod.append(msg)
                continue
            if i == len(prompt_for_viz) - 1 and str(msg.get("role", "user")) == "user":
                content = msg.get("content", "")
                if isinstance(content, list):
                    content_str = "\n".join(str(x) for x in content)
                else:
                    content_str = str(content)
                content_str = f"{content_str} {ref_text}"
                prompt_mod.append({**msg, "content": content_str})
            else:
                prompt_mod.append(msg)
        try:
            prompt_text = _serialize_prompt(prompt_mod)
        except Exception:
            prompt_text = str(prompt_mod)
    else:
        try:
            base_prompt = _serialize_prompt(prompt_for_viz)
        except Exception:
            base_prompt = str(prompt_for_viz)
        prompt_text = f"{base_prompt} {ref_text}\n"

    def _escape_html(s: str) -> str:
        return (
            s.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )

    prompt_html = _escape_html(prompt_text)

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
    <title>Token highlight (per-token reverse KL on GT)</title>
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
    <h1>Token highlight (per-token reverse KL on ground-truth answer)</h1>
    <h2>Conversation (prompt + reference solution + assistant response, response colored by reverse KL)</h2>
    <pre class="conversation">{prompt_html}<|im_start|>assistant
{''.join(spans)}</pre>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_content, encoding="utf-8")
    print(f"Saved GT trajectory HTML to {out_path}", file=sys.stderr)


def plot_trajectory_viz(
    record: dict,
    tokenizer: Any,
    out_path: Path,
    max_tokens: int = 120,
    max_length: int = 8192,
) -> None:
    """Draw GT trajectory with per-token reverse KL heatmap (similar to rollout script)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping trajectory viz.", file=sys.stderr)
        return

    data = get_gt_tokens_and_probs(record, tokenizer, max_length=max_length)
    if not data:
        print(f"No token data for trajectory viz, skip {out_path}", file=sys.stderr)
        return
    data = data[:max_tokens]
    tokens_str, token_reverse_kl, _, _ = zip(*data, strict=False)

    kl_values = np.asarray([max(0.0, float(v)) for v in token_reverse_kl], dtype=np.float64)
    if kl_values.size > 0:
        order = np.argsort(kl_values, kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(kl_values))
        bin0 = (ranks * 10) // len(kl_values)
        bin0 = np.clip(bin0, 0, 9)
    else:
        bin0 = np.zeros(len(tokens_str), dtype=np.int64)

    greens = ["#e5f5e0", "#c7e9c0", "#a1d99b", "#74c476", "#31a354"]
    reds = ["#fee0d2", "#fcae91", "#fb6a4a", "#de2d26", "#a50f15"]
    palette = greens + reds

    fig, ax = plt.subplots(figsize=(14, 2.2))
    ax.set_axis_off()
    ax.set_title("GT trajectory  →  per-token reverse KL [white=low, red=high]", fontsize=10)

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
        ax.text(
            x,
            y,
            tok_clean,
            fontsize=fontsize,
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.12", facecolor=color, edgecolor="gray", linewidth=0.4),
        )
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
    print(f"Saved GT trajectory viz to {out_path}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offline: compute reverse KL on ground-truth answer tokens from rollout JSONL using local student/teacher models.",
    )
    parser.add_argument("jsonl", type=Path, help="Path to rollout JSONL (must contain prompt + ground-truth answer field)")
    parser.add_argument(
        "--student-model",
        required=True,
        help="HuggingFace path for student model (tokenizer taken from here)",
    )
    parser.add_argument(
        "--teacher-model",
        required=True,
        help="HuggingFace path for teacher model (same tokenizer as student family)",
    )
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
    parser.add_argument(
        "--gt-field",
        default="ground_truth",
        help="JSON field name for ground-truth answer (default: ground_truth)",
    )
    parser.add_argument("-o", "--out-dir", type=Path, default=None, help="Output directory for figures")
    parser.add_argument("--max-samples", type=int, default=None, help="Max number of samples to process (default: all)")
    parser.add_argument(
        "--device",
        default=None,
        help="Single device for both models (overridden by --student-device/--teacher-devices)",
    )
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
    parser.add_argument("--max-length", type=int, default=8192, help="Max sequence length for tokenizer")
    parser.add_argument("--no-plot", action="store_true", help="Skip generating figures")
    parser.add_argument(
        "--viz-sample",
        type=int,
        default=None,
        metavar="N",
        help="Draw GT-trajectory + per-token reverse KL viz for sample index N (saved to out-dir).",
    )
    parser.add_argument(
        "--viz-samples",
        nargs="+",
        type=int,
        default=None,
        metavar="N",
        help="Draw GT-trajectory viz for multiple sample indices (e.g. --viz-samples 0 5 10).",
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
                args.gt_field,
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
                teacher_gpu_indices = [
                    d.index for d in teacher_devices if d.type == "cuda" and d.index is not None and d.index >= 0
                ]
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
        if teacher_gpu_indices:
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

        records = run_offline_logprobs_with_gt(
            records,
            student_model,
            teacher_model,
            tokenizer,
            student_device,
            teacher_input_device,
            gt_field=args.gt_field,
            max_length=args.max_length,
            only_indices=only_indices,
        )
    records, mean_rkl_list, sum_rkl_list, all_token_rkl = compute_reverse_kl_per_sample(records)

    valid_mean = [x for x in mean_rkl_list if x is not None and not (isinstance(x, float) and np.isnan(x))]
    valid_sum = [x for x in sum_rkl_list if x is not None and not (isinstance(x, float) and np.isnan(x))]

    print("=== Reverse KL on ground-truth answer (student || teacher) summary ===")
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
            print(f"Per-token reverse KL (all GT tokens): mean = {np.mean(arr):.6f}, std = {np.std(arr):.6f}")

    if args.out_dir and not args.no_plot:
        plot_figures(records, mean_rkl_list, sum_rkl_list, all_token_rkl, args.out_dir)

    if viz_indices:
        # Mark GT field on records so viz helpers can re-extract text consistently.
        for r in records:
            r["_gt_field_for_viz"] = args.gt_field

        viz_dir = args.out_dir or Path("reverse_kl_gt_viz")
        viz_dir.mkdir(parents=True, exist_ok=True)
        for idx in viz_indices:
            if 0 <= idx < len(records):
                out_path = viz_dir / f"gt_trajectory_sample_{idx}.png"
                plot_trajectory_viz(
                    records[idx],
                    tokenizer,
                    out_path,
                    max_tokens=args.viz_max_tokens,
                    max_length=args.max_length,
                )
                if args.viz_html:
                    html_path = viz_dir / f"gt_trajectory_sample_{idx}.html"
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

