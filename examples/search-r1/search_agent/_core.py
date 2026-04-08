"""Core multi-turn generate loop for the search agent."""

import asyncio
import dataclasses
import os
import re
from typing import Any

from qa_em_format import em_check
from slime.rollout.sglang_rollout import GenerateState
from slime.utils.http_utils import post
from slime.utils.types import Sample

from .browser_backend import create_browser_session
from .parsing import (
    extract_exact_answer,
    has_valid_format,
    parse_all_tool_calls,
    parse_prompt_to_messages,
    parse_tool_call,
    sanitize_response_for_tool_parsing,
    truncate_at_first_closed_answer,
)
from .rendering import (
    append_hop_chain_to_last_user_message,
    build_system_prompt,
    render_and_tokenize,
    render_tool_response_delta,
    select_hop_chain_steps,
)
from .tools import SEARCH_TOOLS, SYSTEM_PROMPT_BASE

SEMAPHORE = asyncio.Semaphore(256)


# ---------------------------------------------------------------------------
# LLM generation helper
# ---------------------------------------------------------------------------

async def _run_llm_step(
    *,
    url: str,
    prompt_text: str,
    sampling_params: dict[str, Any],
    use_logprob: bool,
) -> dict[str, Any]:
    """Single forward pass. prompt_text is the COMPLETE rendered string."""
    payload: dict[str, Any] = {
        "text": prompt_text,
        "sampling_params": sampling_params,
    }
    if use_logprob:
        payload["return_logprob"] = True
    return await post(url, payload)


# ---------------------------------------------------------------------------
# Trajectory statistics
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class _TrajStats:
    num_search_turns: int = 0
    num_tool_turns: int = 0
    num_generation_turns: int = 0
    forced_truncate: bool = False
    abnormal_parallel_tool_call_steps: int = 0
    repeated_query_count: int = 0
    seen_queries: set = dataclasses.field(default_factory=set)
    had_url_not_found_error: bool = False
    had_navigation_error: bool = False
    tool_call_counts: dict = dataclasses.field(
        default_factory=lambda: {"browser.search": 0, "browser.open": 0, "browser.find": 0, "other": 0}
    )


def _update_turn_stats(stats: _TrajStats, cur_response_clean: str, tool_name: str | None) -> None:
    tool_calls_in_step = re.findall(r"<tool_call>.*?</tool_call>", cur_response_clean, re.DOTALL)
    if len(tool_calls_in_step) >= 5:
        stats.abnormal_parallel_tool_call_steps += 1

    for _name, _args in parse_all_tool_calls(cur_response_clean):
        n = (_name or "").lower()
        if n in ("browser.search", "search"):
            stats.tool_call_counts["browser.search"] += 1
        elif n in ("browser.open", "open"):
            stats.tool_call_counts["browser.open"] += 1
        elif n in ("browser.find", "find"):
            stats.tool_call_counts["browser.find"] += 1
        else:
            stats.tool_call_counts["other"] += 1
        _q = (_args.get("query", "") if isinstance(_args, dict) else "")
        if isinstance(_q, list):
            _q = _q[0] if _q else ""
        q = str(_q).strip()
        if q:
            if q in stats.seen_queries:
                stats.repeated_query_count += 1
            else:
                stats.seen_queries.add(q)

    if tool_name is not None:
        normalized_name = (tool_name or "").lower()
        if normalized_name in ("browser.search", "search"):
            stats.num_search_turns += 1
        stats.num_tool_turns += 1


def _write_trajectory_metadata(
    sample: Sample,
    stats: _TrajStats,
    *,
    has_answer: bool,
    output: dict | None,
    max_turns: int,
    full_response_text: str,
) -> None:
    exceeded_limit = stats.num_tool_turns >= max_turns
    sample.metadata["num_search_turns"] = stats.num_search_turns
    sample.metadata["num_tool_turns"] = stats.num_tool_turns
    sample.metadata["num_generation_turns"] = stats.num_generation_turns
    sample.metadata["exceeded_search_step_limit"] = exceeded_limit
    sample.metadata["has_answer"] = has_answer

    no_tool_calls = stats.num_tool_turns == 0
    zero_advantage = (
        (not has_answer)
        or (stats.abnormal_parallel_tool_call_steps > 0)
        or (stats.repeated_query_count > 0)
        or stats.had_url_not_found_error
        or stats.had_navigation_error
    )
    sample.metadata["zero_advantage"] = zero_advantage
    sample.metadata["no_tool_calls"] = no_tool_calls
    sample.metadata["had_url_not_found_error"] = stats.had_url_not_found_error
    sample.metadata["had_navigation_error"] = stats.had_navigation_error
    sample.metadata["abnormal_parallel_tool_call_steps"] = stats.abnormal_parallel_tool_call_steps
    sample.metadata["repeated_query_count"] = stats.repeated_query_count
    sample.metadata["tool_call_count_browser.search"] = stats.tool_call_counts["browser.search"]
    sample.metadata["tool_call_count_browser.open"] = stats.tool_call_counts["browser.open"]
    sample.metadata["tool_call_count_browser.find"] = stats.tool_call_counts["browser.find"]
    sample.metadata["tool_call_count_other"] = stats.tool_call_counts["other"]

    if has_answer:
        extracted = extract_exact_answer(full_response_text)
        sample.metadata["format_ok_answer_wrong"] = bool(extracted) and not em_check(
            extracted, sample.label["ground_truth"]["target"]
        )
    else:
        sample.metadata["format_ok_answer_wrong"] = False

    finish_type = output["meta_info"]["finish_reason"]["type"] if output is not None else "length"
    sample.metadata["finish_reason"] = finish_type


# ---------------------------------------------------------------------------
# Main generate function
# ---------------------------------------------------------------------------

async def generate(
    args,
    sample: Sample,
    sampling_params,
    *,
    generate_url: str | None = None,
    evaluation: bool = False,
) -> Sample:
    """Generate a multi-turn search trajectory using apply_chat_template.

    Loss mask:
        1  for tokens the model generated (assistant content + tool calls)
        0  for tool responses injected by the environment
    """
    assert not args.partial_rollout, "Partial rollout is not supported."

    state = GenerateState(args)
    tokenizer = state.tokenizer
    url = (
        generate_url
        if generate_url is not None
        else f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    )

    original_prompt = sample.prompt

    messages: list[dict] = [{"role": "system", "content": build_system_prompt(SYSTEM_PROMPT_BASE)}]
    messages.extend(parse_prompt_to_messages(sample.prompt))

    _hop_n, _hop_variant_idx, _hop_variants = select_hop_chain_steps(args, sample)
    if _hop_n > 0 and isinstance(sample.metadata, dict):
        append_hop_chain_to_last_user_message(
            messages, sample.metadata.get("hop_chain"), max_steps=_hop_n
        )

    prompt_text, prompt_token_ids = render_and_tokenize(
        messages, tokenizer, SEARCH_TOOLS, add_generation_prompt=True
    )

    max_turns = getattr(args, "search_r1_max_turns", 10) or 10
    use_logprob = True

    response_token_ids: list[int] = []
    loss_mask: list[int] = []
    rollout_log_probs: list[float] | None = [] if use_logprob else None
    response_text: str = ""

    stats = _TrajStats()
    output: dict | None = None

    train_search_url = getattr(args, "search_r1_search_url", os.environ.get("RETRIEVAL_URL", "http://127.0.0.1:8000/"))
    eval_search_url = (
        getattr(args, "search_r1_eval_search_url", None)
        or os.environ.get("RETRIEVAL_URL_EVAL")
        or train_search_url
    )
    search_url = eval_search_url if evaluation else train_search_url

    browser_session = create_browser_session(
        search_url=search_url,
        topk=getattr(args, "search_r1_topk", 10),
    )
    sample.metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    sample.metadata["retrieval_url"] = search_url
    sample.metadata["is_eval_rollout"] = bool(evaluation)
    sample.metadata["search_r1_hop_chain_steps_used"] = int(_hop_n)
    sample.metadata["search_r1_hop_variant_index"] = int(_hop_variant_idx)
    if _hop_variants:
        sample.metadata["search_r1_hop_step_variants"] = list(_hop_variants)
        sample.metadata["search_r1_prompt_variant"] = f"hop_steps={_hop_n}"
        sample.metadata["search_r1_prompt_group"] = "hop_step_variants"
    else:
        sample.metadata["search_r1_prompt_variant"] = "default"
        sample.metadata["search_r1_prompt_group"] = "default"

    for _turn_idx in range(max_turns):
        max_context_len = getattr(args, "rollout_max_context_len", None) or int(
            os.getenv("MODEL_MAX_CONTEXT_LEN", "32768")
        )
        context_margin = int(os.getenv("MODEL_CONTEXT_MARGIN", "64"))
        context_len = len(prompt_token_ids) + len(response_token_ids)
        available_new_tokens = max(0, max_context_len - context_len - context_margin)
        if available_new_tokens <= 0:
            stats.forced_truncate = True
            break

        current_sp = sampling_params.copy()
        current_sp["max_new_tokens"] = min(
            current_sp.get("max_new_tokens", available_new_tokens),
            available_new_tokens,
        )

        output = await _run_llm_step(
            url=url,
            # Keep rollout context append-only (prompt + exact emitted deltas)
            # so training-side replay sees the same token history.
            prompt_text=prompt_text + response_text,
            sampling_params=current_sp,
            use_logprob=use_logprob,
        )

        if output["meta_info"]["finish_reason"]["type"] == "abort":
            # If previous turns already produced tokens (context overflow mid-trajectory),
            # treat as forced truncation so the partial trajectory is preserved with
            # zero_advantage=True (no <answer> tag → reward=0 in post_process_rewards).
            # If no tokens yet (abort on very first turn), leave as ABORTED so downstream
            # can discard the empty sample.
            if response_token_ids:
                stats.forced_truncate = True
            break

        raw_cur = output["text"]

        if getattr(args, "search_r1_truncate_at_first_answer", False):
            cur_response, stop_after_answer = truncate_at_first_closed_answer(raw_cur)
        else:
            cur_response = raw_cur
            stop_after_answer = False

        cur_response_clean = sanitize_response_for_tool_parsing(cur_response)

        if use_logprob:
            all_logprobs = output["meta_info"]["output_token_logprobs"]
            if stop_after_answer:
                trunc_ids = tokenizer(cur_response, add_special_tokens=False)["input_ids"]
                all_logprobs = all_logprobs[: len(trunc_ids)]
            cur_token_ids = [item[1] for item in all_logprobs]
            cur_log_probs = [item[0] for item in all_logprobs]
        else:
            cur_token_ids = tokenizer(cur_response, add_special_tokens=False)["input_ids"]

        response_token_ids += cur_token_ids
        loss_mask += [1] * len(cur_token_ids)
        if use_logprob:
            rollout_log_probs += cur_log_probs
        stats.num_generation_turns += 1

        response_text += cur_response

        if stop_after_answer:
            break

        if output["meta_info"]["finish_reason"]["type"] == "length":
            break

        tool_name, tool_args, _ = parse_tool_call(cur_response_clean)

        if tool_name is None:
            _update_turn_stats(stats, cur_response_clean, tool_name=None)
            break

        _update_turn_stats(stats, cur_response_clean, tool_name=tool_name)

        execute_args = tool_args if isinstance(tool_args, dict) else {}
        async with SEMAPHORE:
            obs_content = await browser_session.execute_tool_call((tool_name or "").lower(), execute_args)
        stats.had_url_not_found_error = stats.had_url_not_found_error or bool(browser_session.had_url_not_found_error)
        stats.had_navigation_error = stats.had_navigation_error or bool(browser_session.had_navigation_error)

        obs_delta = render_tool_response_delta(obs_content)
        obs_token_ids = tokenizer(obs_delta, add_special_tokens=False)["input_ids"]

        response_text += obs_delta
        response_token_ids += obs_token_ids
        loss_mask += [0] * len(obs_token_ids)
        if use_logprob:
            rollout_log_probs += [0.0] * len(obs_token_ids)

    if use_logprob and rollout_log_probs is not None:
        assert len(rollout_log_probs) == len(response_token_ids), (
            f"Token/logprob length mismatch: {len(response_token_ids)} tokens vs "
            f"{len(rollout_log_probs)} logprobs"
        )
    assert len(loss_mask) == len(response_token_ids), (
        f"Token/loss_mask length mismatch: {len(response_token_ids)} tokens vs "
        f"{len(loss_mask)} mask entries"
    )

    # Optional debug guard: ensure concatenated text tokenization exactly matches
    # the token ids we store for training replay.
    if os.getenv("SEARCH_R1_STRICT_TOKEN_ALIGNMENT", "0") == "1":
        rebuilt_ids = tokenizer(prompt_text + response_text, add_special_tokens=False)["input_ids"]
        expected_ids = prompt_token_ids + response_token_ids
        if rebuilt_ids != expected_ids:
            mismatch_at = 0
            max_len = min(len(rebuilt_ids), len(expected_ids))
            while mismatch_at < max_len and rebuilt_ids[mismatch_at] == expected_ids[mismatch_at]:
                mismatch_at += 1
            raise RuntimeError(
                "Token alignment mismatch in search_agent.generate: "
                f"rebuilt={len(rebuilt_ids)}, expected={len(expected_ids)}, first_diff={mismatch_at}"
            )

    full_response_text = response_text
    sample.tokens = prompt_token_ids + response_token_ids
    sample.response_length = len(response_token_ids)
    sample.response = full_response_text
    sample.loss_mask = loss_mask
    sample.prompt = prompt_text
    sample.metadata["rendered_prompt"] = prompt_text
    sample.metadata["original_prompt"] = original_prompt

    # Build teacher OPD hint from the full hop_chain in data (all steps, independent of _hop_n).
    # reward_func (search_r1_opd.py) reads sample.metadata["hint"] when --search-r1-use-hint is
    # set. The hint is inserted before <|im_start|>assistant\n so response tokens stay aligned.
    _hop_chain_data = sample.metadata.get("hop_chain")
    if _hop_chain_data:
        if isinstance(_hop_chain_data, list):
            _hc_steps = [s.strip() for s in _hop_chain_data if isinstance(s, str) and s.strip()]
        elif isinstance(_hop_chain_data, str):
            _hc_steps = [_hop_chain_data.strip()] if _hop_chain_data.strip() else []
        else:
            _hc_steps = []
        if _hc_steps:
            sample.metadata["hint"] = (
                "Multi-hop reference chain (hints only; verify facts with the browsing tools):\n\n"
                + "\n\n".join(_hc_steps)
            )

    _write_trajectory_metadata(
        sample,
        stats,
        has_answer=has_valid_format(full_response_text),
        output=output,
        max_turns=max_turns,
        full_response_text=full_response_text,
    )

    if use_logprob:
        # Keep zero-length responses represented as [] instead of None so
        # downstream response-aligned processing remains shape-safe.
        sample.rollout_log_probs = rollout_log_probs if rollout_log_probs is not None else []

    finish_type = sample.metadata["finish_reason"]
    if stats.forced_truncate:
        sample.status = Sample.Status.TRUNCATED
    else:
        match finish_type:
            case "length":
                sample.status = Sample.Status.TRUNCATED
            case "abort":
                sample.status = Sample.Status.ABORTED
            case "stop":
                sample.status = Sample.Status.COMPLETED

    return sample
