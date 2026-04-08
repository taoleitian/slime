#!/usr/bin/env python3
"""Offline script: compare policy distributions under two different prompts (same model).

Uses a single sglang server.  For each rollout sample the model scores:
  - "base" prompt  : rendered_initial_prompt + response  (no hint/gold)
  - "hinted" prompt: teacher prompt with hint or gold injected + same response

Per-token log-prob difference  Δ = log p_hinted(x_t) - log p_base(x_t)  is computed
and rendered as an interactive HTML report.  Positive Δ means the hinted context
assigns higher probability to the token (hint helps); negative means it hurts.

Typical usage:
  # Compare base vs gold-injected prompt:
  python examples/search-r1/scripts/compute_search_agent_policy_dist_offline.py \\
    rollout.jsonl \\
    --model-url http://127.0.0.1:13149/generate \\
    --tokenizer /path/to/Qwen3-4B \\
    --teacher-with-gold \\
    -o policy_dist.html

  # Compare base vs hop-chain-hint-injected prompt:
  python ... rollout.jsonl ... --teacher-with-hint --hint-max-steps 2 -o out.html

  # Only on model-generated tokens (requires loss_mask field in JSONL):
  python ... rollout.jsonl ... --teacher-with-gold --loss-mask-only -o out.html
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import math
import sys
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np

# ---------------------------------------------------------------------------
# Prompt rendering (search_agent)
# ---------------------------------------------------------------------------

def _get_search_tools():
    try:
        from search_agent.tools import SEARCH_TOOLS, SYSTEM_PROMPT_BASE
        return SEARCH_TOOLS, SYSTEM_PROMPT_BASE
    except ImportError:
        return None, None


def _build_system_prompt(base: str) -> str:
    import datetime
    return f"{base}"


def _render_teacher_prompt(
    prompt: Any,
    tokenizer: Any,
    *,
    inject_gold: bool,
    inject_hint: bool,
    gold_text: str,
    hint_steps: list[str],
    hint_max_steps: int,
) -> str | None:
    """Re-render prompt with optional injection using search_agent tools schema."""
    search_tools, system_prompt_base = _get_search_tools()
    if search_tools is None:
        return None

    import copy

    if isinstance(prompt, str):
        msgs_raw = [{"role": "user", "content": prompt}]
    elif isinstance(prompt, list):
        msgs_raw = copy.deepcopy(prompt)
    else:
        msgs_raw = [{"role": "user", "content": str(prompt)}]

    messages: list[dict] = [{"role": "system", "content": _build_system_prompt(system_prompt_base)}]
    for m in msgs_raw:
        if isinstance(m, dict) and m.get("role") == "system":
            continue
        messages.append(m if isinstance(m, dict) else {"role": "user", "content": str(m)})

    if inject_gold and gold_text:
        ref = (
            f"\n\nHere is a reference solution: <answer>{gold_text}</answer> "
            "After understanding the reference solution, please try to solve this problem using your own approach below:"
        )
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                c = messages[i].get("content", "")
                messages[i]["content"] = (c.rstrip() if isinstance(c, str) else str(c)) + ref
                break

    if inject_hint and hint_steps:
        steps = [s.strip() for s in hint_steps if isinstance(s, str) and s.strip()][:hint_max_steps]
        if steps:
            block = (
                "\n\nMulti-hop reference chain (hints only; verify facts with the browsing tools):\n\n"
                + "\n\n".join(steps) + "\n"
            )
            for i in range(len(messages) - 1, -1, -1):
                if messages[i].get("role") == "user":
                    c = messages[i].get("content", "")
                    messages[i]["content"] = (c.rstrip() if isinstance(c, str) else str(c)) + block
                    break

    try:
        return tokenizer.apply_chat_template(
            messages,
            tools=search_tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
            truncate_history_thinking=False,
        )
    except Exception as e:
        print(f"[warn] apply_chat_template failed: {e}", file=sys.stderr)
        return None


# ---------------------------------------------------------------------------
# Full-text builders
# ---------------------------------------------------------------------------

def _extract_gold_text(rec: dict) -> str:
    rm = rec.get("reward_model")
    if not isinstance(rm, dict):
        return ""
    gt = rm.get("ground_truth", {})
    t = gt.get("target", "") if isinstance(gt, dict) else str(gt)
    if isinstance(t, (list, tuple)):
        return ", ".join(str(x).strip() for x in t if str(x).strip())
    return str(t).strip()


def build_base_full_text(rec: dict) -> str:
    rendered = rec.get("rendered_initial_prompt") or ""
    response = rec.get("response") or ""
    return rendered + response


def build_hinted_full_text(
    rec: dict,
    tokenizer: Any,
    *,
    inject_gold: bool,
    inject_hint: bool,
    hint_max_steps: int,
) -> str:
    if not inject_gold and not inject_hint:
        return build_base_full_text(rec)

    gold_text = _extract_gold_text(rec) if inject_gold else ""

    hint = rec.get("hint")
    if isinstance(hint, str):
        hint_steps = [hint] if hint.strip() else []
    elif isinstance(hint, list):
        hint_steps = [s for s in hint if isinstance(s, str) and s.strip()]
    else:
        hint_steps = []

    prompt = rec.get("prompt") or rec.get("original_prompt")
    rendered = _render_teacher_prompt(
        prompt, tokenizer,
        inject_gold=inject_gold,
        inject_hint=inject_hint,
        gold_text=gold_text,
        hint_steps=hint_steps,
        hint_max_steps=hint_max_steps,
    )
    if rendered is None:
        return build_base_full_text(rec)
    return rendered + (rec.get("response") or "")


# ---------------------------------------------------------------------------
# sglang logprob fetch
# ---------------------------------------------------------------------------

async def _fetch_logprobs(
    session: aiohttp.ClientSession,
    url: str,
    input_ids: list[int],
    timeout: float,
) -> list[float]:
    payload = {
        "input_ids": input_ids,
        "sampling_params": {"temperature": 0, "max_new_tokens": 0, "skip_special_tokens": False},
        "return_logprob": True,
        "logprob_start_len": 0,
    }
    async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
        resp.raise_for_status()
        out = await resp.json()
    items = out.get("meta_info", {}).get("input_token_logprobs", [])
    result: list[float] = []
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) < 1:
            continue
        lp = item[0]
        result.append(0.0 if lp is None else float(lp))
    return result


async def run_logprobs(
    records: list[dict],
    tokenizer: Any,
    model_url: str,
    *,
    inject_gold: bool,
    inject_hint: bool,
    hint_max_steps: int,
    max_length: int,
    timeout: float,
    concurrency: int,
    progress: bool,
) -> list[dict]:
    """Compute base and hinted log-probs for every record using the same model."""
    sem = asyncio.Semaphore(max(1, concurrency))
    total = len(records)

    async with aiohttp.ClientSession() as session:

        async def process(idx: int, rec: dict) -> None:
            response_length = int(rec.get("response_length", 0))
            if response_length <= 0:
                rec["base_log_probs"] = []
                rec["hinted_log_probs"] = []
                return

            base_text   = build_base_full_text(rec)
            hinted_text = build_hinted_full_text(
                rec, tokenizer,
                inject_gold=inject_gold,
                inject_hint=inject_hint,
                hint_max_steps=hint_max_steps,
            )

            try:
                ids_base   = tokenizer(base_text,   add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
                ids_hinted = tokenizer(hinted_text, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
            except Exception as e:
                print(f"[{idx}] tokenize error: {e}", file=sys.stderr)
                rec["base_log_probs"] = []
                rec["hinted_log_probs"] = []
                return

            if len(ids_base) <= response_length or len(ids_hinted) <= response_length:
                rec["base_log_probs"] = []
                rec["hinted_log_probs"] = []
                if progress:
                    print(f"[{idx+1}/{total}] skip: seq shorter than response_length={response_length}", file=sys.stderr)
                return

            async with sem:
                try:
                    base_lps, hinted_lps = await asyncio.gather(
                        _fetch_logprobs(session, model_url, ids_base,   timeout),
                        _fetch_logprobs(session, model_url, ids_hinted, timeout),
                    )
                except Exception as e:
                    print(f"[{idx}] sglang error: {e}", file=sys.stderr)
                    rec["base_log_probs"] = []
                    rec["hinted_log_probs"] = []
                    return

            # Drop BOS position (always 0.0 / None from sglang)
            if len(base_lps)   > 1: base_lps   = base_lps[1:]
            if len(hinted_lps) > 1: hinted_lps = hinted_lps[1:]

            if len(base_lps) < response_length or len(hinted_lps) < response_length:
                rec["base_log_probs"] = []
                rec["hinted_log_probs"] = []
                if progress:
                    print(f"[{idx+1}/{total}] skip: logprob seq too short", file=sys.stderr)
                return

            rec["base_log_probs"]   = base_lps[-response_length:]
            rec["hinted_log_probs"] = hinted_lps[-response_length:]

            # Store token strings for HTML rendering
            response_ids = ids_base[-response_length:]
            try:
                tok_strs = tokenizer.convert_ids_to_tokens(response_ids)
                rec["_response_tokens"] = [
                    tokenizer.convert_tokens_to_string([t]) if t else "?" for t in tok_strs
                ]
            except Exception:
                rec["_response_tokens"] = [f"<{i}>" for i in response_ids]

            if progress:
                print(f"[{idx+1}/{total}] done (response_length={response_length})", file=sys.stderr)

        await asyncio.gather(*[process(i, r) for i, r in enumerate(records)])

    return records


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def compute_stats(records: list[dict], loss_mask_only: bool) -> list[dict]:
    for rec in records:
        base_lp   = np.asarray(rec.get("base_log_probs")   or [], dtype=np.float64)
        hinted_lp = np.asarray(rec.get("hinted_log_probs") or [], dtype=np.float64)
        n = min(len(base_lp), len(hinted_lp))
        if n == 0:
            rec["delta_mean"] = None
            rec["delta_sum"]  = None
            rec["n_tokens"]   = 0
            continue

        base_lp   = base_lp[:n]
        hinted_lp = hinted_lp[:n]

        if loss_mask_only:
            lm = rec.get("loss_mask")
            if lm is not None:
                mask = np.asarray(lm[:n], dtype=bool)
                if mask.sum() > 0:
                    base_lp   = base_lp[mask]
                    hinted_lp = hinted_lp[mask]
                    n = int(mask.sum())
                else:
                    n = 0

        if n == 0:
            rec["delta_mean"] = None
            rec["delta_sum"]  = None
            rec["n_tokens"]   = 0
            continue

        delta = hinted_lp - base_lp   # positive → hint helps
        rec["delta_mean"]         = float(np.mean(delta))
        rec["delta_sum"]          = float(np.sum(delta))
        rec["n_tokens"]           = n
        rec["base_logp_mean"]     = float(np.mean(base_lp))
        rec["hinted_logp_mean"]   = float(np.mean(hinted_lp))
        rec["pct_hint_helps"]     = float((delta > 0).mean()) * 100
        rec["_delta_per_token"]   = delta.tolist()

    return records


def print_summary(records: list[dict]) -> None:
    deltas = [r["delta_mean"] for r in records if r.get("delta_mean") is not None]
    if not deltas:
        print("No valid samples.", file=sys.stderr)
        return
    d = np.array(deltas)
    print("=== Policy Distribution: hinted prompt vs base prompt (same model) ===")
    print(f"Samples analysed:          {len(deltas)} / {len(records)}")
    print(f"Δ log-prob mean per token: mean={d.mean():.5f}  std={d.std():.5f}  "
          f"min={d.min():.5f}  max={d.max():.5f}")
    pcts = [r["pct_hint_helps"] for r in records if r.get("pct_hint_helps") is not None]
    if pcts:
        print(f"% tokens where hint helps: {np.mean(pcts):.1f}%  (per-sample avg)")
    base_m   = [r["base_logp_mean"]   for r in records if r.get("base_logp_mean")   is not None]
    hinted_m = [r["hinted_logp_mean"] for r in records if r.get("hinted_logp_mean") is not None]
    if base_m:
        print(f"Base   mean log-prob/tok:  {np.mean(base_m):.5f}")
        print(f"Hinted mean log-prob/tok:  {np.mean(hinted_m):.5f}")


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------

def _delta_to_color(delta: float, vmax: float) -> str:
    """Map Δ ∈ [-vmax, +vmax] to a CSS rgba color.
    Positive (hint helps) → green; negative → red; near zero → white.
    """
    if not math.isfinite(delta):
        return "rgba(200,200,200,0.4)"
    clamped = max(-vmax, min(vmax, delta))
    t = clamped / vmax  # [-1, 1]
    if t >= 0:
        # white → green
        r = int(255 * (1 - t))
        g = 255
        b = int(255 * (1 - t))
    else:
        # white → red
        r = 255
        g = int(255 * (1 + t))
        b = int(255 * (1 + t))
    return f"rgb({r},{g},{b})"


def _render_sample_html(
    idx: int,
    rec: dict,
    max_tokens: int,
    vmax: float,
) -> str:
    delta_mean = rec.get("delta_mean")
    n_tokens   = rec.get("n_tokens", 0)
    pct_helps  = rec.get("pct_hint_helps")
    base_lp    = rec.get("base_logp_mean")
    hint_lp    = rec.get("hinted_logp_mean")

    # Sample header
    rm  = rec.get("reward_model") or {}
    gt  = rm.get("ground_truth", {}) if isinstance(rm, dict) else {}
    ans = gt.get("target", "") if isinstance(gt, dict) else ""
    if isinstance(ans, list): ans = ", ".join(str(x) for x in ans)
    question = ""
    prompt = rec.get("prompt") or rec.get("original_prompt") or ""
    if isinstance(prompt, list):
        for m in reversed(prompt):
            if isinstance(m, dict) and m.get("role") == "user":
                question = str(m.get("content", ""))[:300]
                break
    elif isinstance(prompt, str):
        question = prompt[:300]

    status = rec.get("status", "")
    has_answer = (rec.get("metadata") or {}).get("has_answer", "?")

    header = f"""
    <div class="sample-header">
      <span class="sample-id">Sample #{idx}</span>
      <span class="badge {'pos' if (delta_mean or 0) > 0 else 'neg'}">
        Δ={delta_mean:.4f}</span>
      <span class="badge neu">n={n_tokens}</span>
      <span class="badge neu">hint_helps={pct_helps:.1f}%</span>
      <span class="badge neu">base={base_lp:.4f} hinted={hint_lp:.4f}</span>
      <span class="badge neu">has_answer={has_answer} status={html.escape(str(status))}</span>
    </div>
    """ if delta_mean is not None else f"""
    <div class="sample-header">
      <span class="sample-id">Sample #{idx}</span>
      <span class="badge neg">no logprobs</span>
    </div>
    """

    if question:
        header += f'<div class="question"><b>Q:</b> {html.escape(question)}</div>'
    if ans:
        header += f'<div class="question"><b>Gold:</b> {html.escape(str(ans))}</div>'

    tokens     = rec.get("_response_tokens") or []
    deltas_tok = rec.get("_delta_per_token") or []
    base_lps   = rec.get("base_log_probs")   or []
    hint_lps   = rec.get("hinted_log_probs") or []

    token_html = ""
    if tokens and deltas_tok:
        n = min(len(tokens), len(deltas_tok), len(base_lps), len(hint_lps), max_tokens)
        spans = []
        for i in range(n):
            tok  = tokens[i]
            d    = deltas_tok[i]
            blp  = base_lps[i]
            hlp  = hint_lps[i]
            color = _delta_to_color(d, vmax)
            tok_display = html.escape(tok.replace("\n", "↵").replace("\r", ""))
            tooltip = f"Δ={d:+.4f} base={blp:.4f} hinted={hlp:.4f}"
            spans.append(
                f'<span class="tok" style="background:{color}" title="{tooltip}">'
                f'{tok_display}</span>'
            )
        token_html = '<div class="tokens">' + "".join(spans) + "</div>"
        if len(tokens) > max_tokens:
            token_html += f'<div class="truncnote">… (showing first {max_tokens} of {len(tokens)} tokens)</div>'
    elif delta_mean is None:
        token_html = '<div class="tokens empty">— no logprobs —</div>'
    else:
        token_html = '<div class="tokens empty">— token strings not available —</div>'

    return f'<div class="sample">{header}{token_html}</div>'


def write_html_report(
    records: list[dict],
    out_path: Path,
    *,
    title: str = "Policy Distribution: hinted vs base prompt",
    max_tokens_per_sample: int = 300,
    vmax: float | None = None,
) -> None:
    """Write full HTML report."""
    # Determine color scale
    all_deltas = []
    for r in records:
        all_deltas.extend(r.get("_delta_per_token") or [])
    all_deltas_arr = np.array([x for x in all_deltas if math.isfinite(x)])
    if vmax is None:
        vmax = float(np.percentile(np.abs(all_deltas_arr), 95)) if len(all_deltas_arr) > 0 else 2.0
        vmax = max(vmax, 0.1)

    # Global stats
    deltas = [r["delta_mean"] for r in records if r.get("delta_mean") is not None]
    global_stats = ""
    if deltas:
        d = np.array(deltas)
        pcts = np.array([r["pct_hint_helps"] for r in records if r.get("pct_hint_helps") is not None])
        global_stats = f"""
        <table class="stats-table">
          <tr><th>Samples analysed</th><td>{len(deltas)} / {len(records)}</td></tr>
          <tr><th>Δ log-prob/token (mean ± std)</th><td>{d.mean():.5f} ± {d.std():.5f}</td></tr>
          <tr><th>Δ log-prob/token (min / max)</th><td>{d.min():.5f} / {d.max():.5f}</td></tr>
          <tr><th>% tokens where hint helps (avg)</th><td>{pcts.mean():.1f}%</td></tr>
          <tr><th>Color scale ±vmax</th><td>±{vmax:.4f} nats</td></tr>
        </table>
        <div class="legend">
          <span class="tok" style="background:rgb(255,255,255)">near 0</span>
          <span class="tok" style="background:rgb(255,128,128)">hint hurts</span>
          <span class="tok" style="background:rgb(255,0,0)">hint hurts (max)</span>
          &nbsp;&nbsp;
          <span class="tok" style="background:rgb(128,255,128)">hint helps</span>
          <span class="tok" style="background:rgb(0,255,0)">hint helps (max)</span>
          &nbsp; Δ = log p_hinted − log p_base &nbsp;(hover tokens for details)
        </div>
        """

    samples_html = "\n".join(
        _render_sample_html(i, r, max_tokens_per_sample, vmax)
        for i, r in enumerate(records)
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: monospace; font-size: 13px; margin: 20px; background: #f9f9f9; }}
  h1 {{ font-size: 16px; margin-bottom: 6px; }}
  .stats-table {{ border-collapse: collapse; margin-bottom: 10px; }}
  .stats-table th, .stats-table td {{ border: 1px solid #ccc; padding: 3px 10px; text-align: left; }}
  .stats-table th {{ background: #eee; }}
  .legend {{ margin: 8px 0 16px 0; }}
  .sample {{ border: 1px solid #ddd; border-radius: 4px; margin: 10px 0;
             padding: 8px 12px; background: #fff; }}
  .sample-header {{ margin-bottom: 4px; }}
  .sample-id {{ font-weight: bold; margin-right: 8px; }}
  .badge {{ display: inline-block; padding: 1px 6px; border-radius: 3px;
            font-size: 11px; margin-right: 4px; }}
  .badge.pos {{ background: #c8f7c5; }}
  .badge.neg {{ background: #f7c5c5; }}
  .badge.neu {{ background: #e8e8e8; }}
  .question {{ color: #555; margin: 3px 0; font-size: 12px; }}
  .tokens {{ line-height: 1.9; word-break: break-all; margin-top: 6px; }}
  .tok {{ display: inline-block; padding: 1px 3px; margin: 1px;
          border-radius: 2px; white-space: pre; cursor: default;
          border: 1px solid rgba(0,0,0,0.08); font-size: 12px; }}
  .tokens.empty {{ color: #aaa; font-style: italic; }}
  .truncnote {{ color: #999; font-size: 11px; margin-top: 4px; }}
  #search {{ margin: 10px 0; padding: 4px 8px; width: 300px; font-size: 13px; }}
  .hidden {{ display: none; }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
{global_stats}
<input id="search" type="text" placeholder="Filter samples by keyword…" oninput="filterSamples(this.value)">
<div id="samples-container">
{samples_html}
</div>
<script>
function filterSamples(q) {{
  q = q.toLowerCase();
  document.querySelectorAll('#samples-container .sample').forEach(el => {{
    el.classList.toggle('hidden', q !== '' && !el.textContent.toLowerCase().includes(q));
  }});
}}
</script>
</body>
</html>"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"HTML report saved to {out_path}", file=sys.stderr)


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_records(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare policy distributions under base vs hinted prompt using a single sglang model."
    )
    parser.add_argument("jsonl", type=Path,
                        help="Rollout JSONL (fields: rendered_initial_prompt, response, response_length)")
    parser.add_argument("--model-url", required=True,
                        help="sglang /generate URL (single model, e.g. http://127.0.0.1:13149/generate)")
    parser.add_argument("--tokenizer", required=True,
                        help="HuggingFace tokenizer path")
    parser.add_argument("-o", "--out", type=Path, default=Path("policy_dist.html"),
                        help="Output HTML report path (default: policy_dist.html)")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--max-tokens-per-sample", type=int, default=400,
                        help="Max tokens to display per sample in HTML (default: 400)")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180.0)

    g = parser.add_argument_group("Hinted prompt options (at least one required for meaningful comparison)")
    g.add_argument("--teacher-with-gold", action="store_true",
                   help="Inject gold answer from reward_model.ground_truth.target into hinted prompt")
    g.add_argument("--teacher-with-hint", action="store_true",
                   help="Inject hop-chain from 'hint' field into hinted prompt")
    g.add_argument("--hint-max-steps", type=int, default=2)

    parser.add_argument("--loss-mask-only", action="store_true",
                        help="Compute stats only on model-generated tokens (requires 'loss_mask' in JSONL)")
    parser.add_argument("--vmax", type=float, default=None,
                        help="Color scale ±vmax nats (default: 95th percentile of |Δ|)")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    if not args.jsonl.exists():
        print(f"File not found: {args.jsonl}", file=sys.stderr)
        return 1

    if not args.teacher_with_gold and not args.teacher_with_hint:
        print("Warning: neither --teacher-with-gold nor --teacher-with-hint specified. "
              "Both prompts will be identical.", file=sys.stderr)

    records = load_records(args.jsonl)
    if not records:
        print("No records found.", file=sys.stderr)
        return 1
    if args.max_samples:
        records = records[: args.max_samples]
    print(f"Loaded {len(records)} samples.", file=sys.stderr)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    records = asyncio.run(run_logprobs(
        records, tokenizer, args.model_url,
        inject_gold=args.teacher_with_gold,
        inject_hint=args.teacher_with_hint,
        hint_max_steps=args.hint_max_steps,
        max_length=args.max_length,
        timeout=args.timeout,
        concurrency=args.concurrency,
        progress=not args.no_progress,
    ))

    records = compute_stats(records, loss_mask_only=args.loss_mask_only)
    print_summary(records)

    mode = ("gold" if args.teacher_with_gold else "") + ("hint" if args.teacher_with_hint else "") or "none"
    title = f"Policy dist: hinted({mode}) vs base — {args.jsonl.name}"
    write_html_report(
        records, args.out,
        title=title,
        max_tokens_per_sample=args.max_tokens_per_sample,
        vmax=args.vmax,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
