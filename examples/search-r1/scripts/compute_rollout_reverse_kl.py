#!/usr/bin/env python3
"""Compute reverse KL between student and teacher logprobs from a rollout JSONL and visualize.

Reverse KL (student || teacher) = E_student[log student - log teacher].
Per-token: reverse_kl_t = student_logp_t - teacher_logp_t (same as in slime OPD loss).

Requires the JSONL to contain "rollout_log_probs" (student) and "teacher_log_probs" (teacher).
These are saved by search_r1_rollout_log when running Search-R1 + OPD with rollout_jsonl_dir set.

Dependencies: numpy; matplotlib (optional, for figures).

Usage:
  python examples/search-r1/scripts/compute_rollout_reverse_kl.py rollout_0070.jsonl -o reverse_kl_report
  python examples/search-r1/scripts/compute_rollout_reverse_kl.py path/to/rollout.jsonl --out-dir ./figs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_records(path: Path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def compute_reverse_kl_per_sample(records: list[dict]) -> tuple[list[dict], list[float], list[float], list[float]]:
    """Compute per-sample and per-token reverse KL. Returns (records_with_metrics, mean_rkl_per_sample, sum_rkl_per_sample, all_token_rkl)."""
    mean_rkl_list = []
    sum_rkl_list = []
    all_token_rkl = []
    for rec in records:
        student_lp = rec.get("rollout_log_probs")
        teacher_lp = rec.get("teacher_log_probs")
        if student_lp is None or teacher_lp is None:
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

    # 1) Histogram of per-sample mean reverse KL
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

    # 2) Histogram of per-sample sum reverse KL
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

    # 3) Per-token reverse KL distribution (all tokens pooled)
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

    # 4) Mean reverse KL vs response length (n_tokens) per sample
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compute reverse KL (student || teacher) from rollout JSONL and optionally plot."
    )
    parser.add_argument("jsonl", type=Path, help="Path to rollout JSONL (with rollout_log_probs and teacher_log_probs)")
    parser.add_argument("-o", "--out-dir", type=Path, default=None, help="Output directory for figures and summary")
    parser.add_argument("--no-plot", action="store_true", help="Only print summary, do not generate figures")
    args = parser.parse_args()

    if not args.jsonl.exists():
        print(f"File not found: {args.jsonl}", file=sys.stderr)
        return 1

    records = load_records(args.jsonl)
    if not records:
        print("No records in JSONL.", file=sys.stderr)
        return 1

    has_student = sum(1 for r in records if r.get("rollout_log_probs") is not None)
    has_teacher = sum(1 for r in records if r.get("teacher_log_probs") is not None)
    if has_student == 0 or has_teacher == 0:
        print(
            "JSONL must contain rollout_log_probs (student) and teacher_log_probs (teacher). "
            f"Found {has_student} with rollout_log_probs, {has_teacher} with teacher_log_probs.",
            file=sys.stderr,
        )
        return 1

    records, mean_rkl_list, sum_rkl_list, all_token_rkl = compute_reverse_kl_per_sample(records)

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

    if args.out_dir and not args.no_plot:
        plot_figures(records, mean_rkl_list, sum_rkl_list, all_token_rkl, args.out_dir)

    return 0


if __name__ == "__main__":
    sys.exit(main())
