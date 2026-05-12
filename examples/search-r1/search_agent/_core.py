"""Core multi-turn generate loop for the search agent."""

import asyncio
import dataclasses
import os
import re
from typing import Any

import numpy as np
import pybase64


def _sanitize_surrogates(text: str) -> str:
    """Replace lone surrogates that PyO3/Rust tokenizers cannot encode as UTF-8."""
    return text.encode('utf-8', errors='surrogatepass').decode('utf-8', errors='replace')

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
    prompt_text: str | None = None,
    input_ids: list[int] | None = None,
    sampling_params: dict[str, Any],
    use_logprob: bool,
    return_routed_experts: bool = False,
) -> dict[str, Any]:
    """Single forward pass using either text or input_ids."""
    if (prompt_text is None) == (input_ids is None):
        raise ValueError("Exactly one of prompt_text or input_ids must be provided.")

    payload: dict[str, Any] = {"sampling_params": sampling_params}
    if input_ids is not None:
        payload["input_ids"] = input_ids
    else:
        payload["text"] = prompt_text
    if use_logprob:
        payload["return_logprob"] = True
    if return_routed_experts:
        payload["return_routed_experts"] = True
    return await post(url, payload)


def _decode_routed_experts(
    routed_experts_payload: Any,
    *,
    num_layers: int,
    moe_router_topk: int,
) -> np.ndarray | None:
    """Decode routed experts payload from SGLang into int32 array [T, L, K].

    Supports both:
    - base64-encoded flattened int32 string (documented SGLang format), and
    - JSON list payloads (flattened or already nested).
    """
    if routed_experts_payload is None:
        return None

    step_size = num_layers * moe_router_topk
    if step_size <= 0:
        raise ValueError(
            f"Invalid MoE shape for routed experts: num_layers={num_layers}, moe_router_topk={moe_router_topk}."
        )

    if isinstance(routed_experts_payload, str):
        if not routed_experts_payload:
            return None
        flat = np.frombuffer(
            pybase64.b64decode(routed_experts_payload.encode("ascii")),
            dtype=np.int32,
        )
    elif isinstance(routed_experts_payload, list):
        if len(routed_experts_payload) == 0:
            return None
        arr = np.asarray(routed_experts_payload, dtype=np.int32)
        if arr.ndim == 3:
            if arr.shape[1] != num_layers or arr.shape[2] != moe_router_topk:
                raise ValueError(
                    "Invalid routed_experts nested shape from rollout response: "
                    f"shape={arr.shape}, expected=(*, {num_layers}, {moe_router_topk})."
                )
            return arr
        flat = arr.reshape(-1)
    else:
        return None

    if flat.size % step_size != 0:
        raise ValueError(
            "Invalid routed_experts payload shape from rollout response: "
            f"size={flat.size}, step_size={step_size}."
        )
    return flat.reshape(flat.size // step_size, num_layers, moe_router_topk)


def _extract_routed_experts_payload(output: dict[str, Any]) -> Any:
    """Extract routed-experts payload across compatible response schemas."""
    meta_info = output.get("meta_info") if isinstance(output, dict) else None
    if isinstance(meta_info, dict):
        for key in ("routed_experts", "output_routed_experts"):
            if key in meta_info:
                return meta_info.get(key)
    if isinstance(output, dict):
        for key in ("routed_experts", "output_routed_experts"):
            if key in output:
                return output.get(key)
    return None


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
    error_case_reasons: list[str] = []
    if no_tool_calls:
        error_case_reasons.append("no_tool_calls")
    if not has_answer:
        error_case_reasons.append("missing_answer")
    if exceeded_limit:
        error_case_reasons.append("exceeded_search_step_limit")
    if stats.abnormal_parallel_tool_call_steps > 0:
        error_case_reasons.append("abnormal_parallel_tool_calls")
    if stats.repeated_query_count > 0:
        error_case_reasons.append("repeated_query")
    if stats.had_url_not_found_error:
        error_case_reasons.append("url_not_found")
    if stats.had_navigation_error:
        error_case_reasons.append("navigation_error")

    error_case = len(error_case_reasons) > 0
    sample.metadata["error_case"] = error_case
    sample.metadata["error_case_reasons"] = error_case_reasons
    # Backward-compatible alias: zero_advantage now follows error_case.
    sample.metadata["zero_advantage"] = error_case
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
    per_step_timeout = float(getattr(args, "search_r1_per_step_timeout_secs", 0) or 0)
    use_logprob = True
    use_rollout_routing_replay = bool(getattr(args, "use_rollout_routing_replay", False))
    rollout_routed_experts = None
    routed_payload_debug: list[tuple[int, str, int | None]] = []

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

        if use_rollout_routing_replay:
            # R3 path: use token-based requests, matching the built-in rollout
            # implementation and avoiding detokenization-side metadata drops.
            _llm_coro = _run_llm_step(
                url=url,
                input_ids=prompt_token_ids + response_token_ids,
                sampling_params=current_sp,
                use_logprob=use_logprob,
                return_routed_experts=True,
            )
        else:
            _llm_coro = _run_llm_step(
                url=url,
                # Keep rollout context append-only (prompt + exact emitted deltas)
                # so training-side replay sees the same token history.
                prompt_text=prompt_text + response_text,
                sampling_params=current_sp,
                use_logprob=use_logprob,
                return_routed_experts=False,
            )
        try:
            output = await (
                asyncio.wait_for(_llm_coro, timeout=per_step_timeout)
                if per_step_timeout > 0 else _llm_coro
            )
        except asyncio.TimeoutError:
            print(f"[generate] LLM step timed out after {per_step_timeout}s at turn {_turn_idx}, forcing truncation.")
            if response_token_ids:
                stats.forced_truncate = True
            break

        if output["meta_info"]["finish_reason"]["type"] == "abort":
            # If previous turns already produced tokens (context overflow mid-trajectory),
            # treat as forced truncation so the partial trajectory is preserved with
            # zero_advantage=True (no <answer> tag → reward=0 in post_process_rewards).
            # If no tokens yet (abort on very first turn), leave as ABORTED so downstream
            # can discard the empty sample.
            if response_token_ids:
                stats.forced_truncate = True
            break

        if use_rollout_routing_replay:
            routed_experts_b64 = _extract_routed_experts_payload(output)
            num_layers = int(args.num_layers)
            moe_router_topk = int(args.moe_router_topk)
            decoded_routed_experts = _decode_routed_experts(
                routed_experts_b64,
                num_layers=num_layers,
                moe_router_topk=moe_router_topk,
            )
            # Some backends may return empty payloads at early turns; a later turn may
            # still return the full cumulative routing trace.
            if decoded_routed_experts is None:
                payload_len = (
                    len(routed_experts_b64)
                    if isinstance(routed_experts_b64, (str, list))
                    else None
                )
                routed_payload_debug.append((_turn_idx, type(routed_experts_b64).__name__, payload_len))
                print(
                    "[generate] meta_info.routed_experts is empty or unsupported "
                    f"at turn {_turn_idx} (type={type(routed_experts_b64).__name__}, len={payload_len}); "
                    "skipping this turn's routing update."
                )
                if _turn_idx == 0:
                    print(
                        "[generate] debug routed_experts missing: "
                        f"top_level_keys={list(output.keys())}, "
                        f"meta_info_keys={list(output.get('meta_info', {}).keys())}"
                    )
            else:
                rollout_routed_experts = decoded_routed_experts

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
        try:
            async with SEMAPHORE:
                _tool_coro = browser_session.execute_tool_call((tool_name or "").lower(), execute_args)
                obs_content = await (
                    asyncio.wait_for(_tool_coro, timeout=per_step_timeout)
                    if per_step_timeout > 0 else _tool_coro
                )
        except asyncio.TimeoutError:
            print(f"[generate] Tool call '{tool_name}' timed out after {per_step_timeout}s at turn {_turn_idx}, forcing truncation.")
            stats.forced_truncate = True
            break
        stats.had_url_not_found_error = stats.had_url_not_found_error or bool(browser_session.had_url_not_found_error)
        stats.had_navigation_error = stats.had_navigation_error or bool(browser_session.had_navigation_error)

        obs_delta = _sanitize_surrogates(render_tool_response_delta(obs_content))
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

    if use_rollout_routing_replay:
        if rollout_routed_experts is None:
            raise ValueError(
                "rollout_routed_experts is missing in custom generate while "
                "use_rollout_routing_replay is enabled. This usually means the rollout "
                "backend did not return usable meta_info.routed_experts (for example [] on every turn). "
                f"debug_payloads={routed_payload_debug}. "
                "Please disable --use-rollout-routing-replay or upgrade/fix the "
                "SGLang backend to return routed experts. "
                "--use-routing-replay is optional and independent from R3."
            )
        sample.rollout_routed_experts = rollout_routed_experts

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
