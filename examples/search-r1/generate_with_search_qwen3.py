# Adapted from generate_with_search.py for Qwen3 native tool calling format.
# This version uses Qwen3's built-in tool calling support via apply_chat_template(tools=...).
#
# Key differences from the XML-tag version (generate_with_search.py):
# - Tool calls use <tool_call>...</tool_call> (Qwen3 native) instead of <search>...</search>
# - Tool responses are injected as <tool_response>...</tool_response> under user role
# - Initial prompt is generated via apply_chat_template with tools parameter
# - Subsequent turns use string concatenation (same pattern as original) to avoid
#   token misalignment from chat template re-rendering

import asyncio
import json
import os
import random
import re

from qa_em_format import em_check

from slime.rollout.sglang_rollout import GenerateState
from slime.utils.http_utils import post
from slime.utils.types import Sample

# Configuration for Search-R1 with Qwen3 native tool calling
SEARCH_R1_CONFIGS = {
    # ============== General Configuration ==============
    # Default max search-tool interaction turns before forcing a final answer.
    # Can be overridden via args.search_r1_max_turns.
    "max_turns": 10,
    "topk": 3,
    "search_concurrency": 256,
    # ============== Search Backend Selection ==============
    "search_backend": "local",  # Options: "local" or "google"
    # ============== Local Search Configuration ==============
    "local": {
        "search_url": os.environ.get("RETRIEVAL_URL", "http://127.0.0.1:8000/"),
        "proxy": None,
    },
    # ============== Google Search Configuration ==============
    "google": {
        "api_key": "your_api_key_here",
        "snippet_only": True,
        "proxy": None,
    },
    # ============== Log Probability Collection ==============
    "return_logprob": True,
    # ============== Reward Model Configuration ==============
    "format_score": 0.4,  # Increase from 0.2 to encourage <answer>...</answer> format (wrong-but-formatted gets higher reward)
    # ============== First Answer Truncation ==============
    "truncate_at_first_answer": True,  # If True, stop trajectory at first complete <answer>...</answer>. If False, use full response and do not stop.
}

SEMAPHORE = asyncio.Semaphore(SEARCH_R1_CONFIGS["search_concurrency"])

# Tool definition in OpenAI format for Qwen3's apply_chat_template(tools=...)
SEARCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search for information on the web. Use this tool when you need to find facts or information to answer the user's question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to look up information.",
                    }
                },
                "required": ["query"],
            },
        },
    }
]

SYSTEM_PROMPT = (
    "You are a helpful and thoughtful assistant that answers questions based on provided search results. "
    "You must follow a thought process before taking any action. "
    "Whenever you need to solve a problem, first write down your reasoning and search plan inside <think> and </think> tags. "
    "After thinking, if you need external knowledge, use the search tool. "
    "Evaluate the search results. If they are insufficient, think again and formulate a new search query. "
    "Once you have gathered enough information, directly provide the final answer inside <answer> and </answer> tags. "
    "For example: <answer> Beijing </answer>."
)

# SYSTEM_PROMPT = (
#     "You are a helpful assistant that answers questions based on provided search results. "
#     "If you find no further external knowledge needed, you can directly provide the answer "
#     "inside <answer> and </answer>, without detailed illustrations. "
#     "For example, <answer> Beijing </answer>."
# )

# Qwen3 tool response injection template.
# After the model generates a tool call and stops (at <|im_end|> which is NOT included
# in the output), this template closes the assistant turn, adds the tool response under
# the user role (Qwen3's convention), and starts a new assistant turn.
TOOL_RESPONSE_TEMPLATE = (
    "<|im_end|>\n"
    "<|im_start|>user\n"
    "<tool_response>\n"
    "{content}\n"
    "</tool_response>\n"
    "<|im_end|>\n"
    "<|im_start|>assistant\n"
)

# Template used when the search step limit is reached but the model has not
# produced a final <answer>...</answer>. We append this to the rollout to
# force the model to directly output the final answer.
FINALIZE_TEMPLATE = "\nThe final answer is <answer>"


def _passages2string(retrieval_result: list[dict]) -> str:
    """Convert retrieval results to a formatted string."""
    format_reference = ""
    for idx, doc_item in enumerate(retrieval_result):
        content = doc_item["document"]["contents"]
        title = content.split("\n")[0]
        text = "\n".join(content.split("\n")[1:])
        format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"
    return format_reference


async def search(query: str) -> str:
    """Perform search using either local or Google search backend."""
    backend = SEARCH_R1_CONFIGS["search_backend"]

    if backend == "local":
        from local_search_server import local_search

        local_config = SEARCH_R1_CONFIGS["local"]
        result = await local_search(
            local_config["search_url"],
            query,
            SEARCH_R1_CONFIGS["topk"],
            proxy=local_config["proxy"],
        )
    elif backend == "google":
        from google_search_server import google_search

        google_config = SEARCH_R1_CONFIGS["google"]
        result = await google_search(
            google_config["api_key"],
            query,
            SEARCH_R1_CONFIGS["topk"],
            snippet_only=google_config["snippet_only"],
            proxy=google_config["proxy"],
        )
    else:
        raise ValueError(f"Unknown search backend: {backend}. Must be either 'local' or 'google'.")

    return _passages2string(result)


def parse_tool_call(response: str) -> tuple[str | None, dict | None, bool]:
    """Parse the first <tool_call>...</tool_call> from Qwen3 response text.

    Returns:
        (tool_name, tool_args, parse_error_flag)

        parse_error_flag is True when a <tool_call> block is present but
        cannot be parsed (e.g., malformed JSON arguments).
    """
    match = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", response, re.DOTALL)
    if not match:
        return None, None, False
    try:
        call = json.loads(match.group(1))
        name = call.get("name")
        arguments = call.get("arguments", {})
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        return name, arguments, False
    except (json.JSONDecodeError, AttributeError):
        return None, None, True


def parse_all_tool_calls(response: str) -> list[tuple[str, dict]]:
    """Parse all <tool_call>...</tool_call> blocks in order. Returns list of (name, arguments)."""
    result = []
    for match in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", response, re.DOTALL):
        try:
            call = json.loads(match.group(1))
            name = call.get("name", "")
            arguments = call.get("arguments", {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            result.append((name, arguments))
        except (json.JSONDecodeError, AttributeError):
            continue
    return result


# When we collect log probabilities, we cannot postprocess strings (same reason as original).
# See generate_with_search.py for the detailed explanation.
def postprocess_responses(resp: str, truncate_at_first_answer: bool = True) -> str:
    """Ensure tag completeness. Only used when return_logprob=False.
    When truncate_at_first_answer is False, do not truncate at first </answer> (only ensure tool_call completeness if present).
    """
    if "</tool_call>" in resp:
        return resp.split("</tool_call>")[0] + "</tool_call>"
    if truncate_at_first_answer and "</answer>" in resp:
        return resp.split("</answer>")[0] + "</answer>"
    return resp


def truncate_at_first_closed_answer(resp: str) -> tuple[str, bool]:
    """Hard-stop text at the first complete <answer>...</answer> span."""
    m = re.search(r"<answer>.*?</answer>", resp, re.DOTALL)
    if not m:
        return resp, False
    return resp[: m.end()], True


async def generate(args, sample: Sample, sampling_params, *, generate_url: str | None = None) -> Sample:
    """Generate function using Qwen3's native tool calling format.

    Uses apply_chat_template(tools=...) for the initial prompt, then string
    concatenation for multi-turn tool interactions (same pattern as the original
    generate_with_search.py). This avoids token misalignment that would occur
    if we re-rendered the conversation through the chat template each turn.

    If generate_url is set (e.g. for teacher inference to a specific SGLang server),
    that URL is used instead of args.sglang_router_ip/port.
    """
    assert not args.partial_rollout, "Partial rollout is not supported for this function at the moment."

    state = GenerateState(args)
    url = generate_url if generate_url is not None else f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    # Keep original prompt for teacher-side reconstruction/debug.
    original_prompt = sample.prompt
    # Build conversation messages for initial prompt
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if isinstance(sample.prompt, list):
        messages.extend(sample.prompt)
    else:
        messages.append({"role": "user", "content": sample.prompt})

    # Do not add hint to the prompt used for generation (student never sees hint).
    # When --search-r1-use-hint is set, we will later store teacher_prompt_with_hint_token_ids
    # in metadata so that reward_func can send (prompt_with_hint | response) to the teacher
    # and take the last response_length log-probs → response tokens stay aligned for OPD loss.

    # Generate initial prompt using chat template with tool definitions
    prompt_text = state.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        tools=SEARCH_TOOLS,
    )
    prompt_token_ids = state.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

    # Allow overriding max_turns via CLI/config (args.search_r1_max_turns).
    max_turns = getattr(args, "search_r1_max_turns", SEARCH_R1_CONFIGS["max_turns"])

    response = ""
    response_token_ids = []
    loss_mask = []
    rollout_log_probs = [] if SEARCH_R1_CONFIGS["return_logprob"] else None
    num_search_turns = 0
    forced_truncate = False
    output = None
    finalize_output = None
    finalize_ran = False

    # Abnormal trajectory statistics
    abnormal_parallel_tool_call_steps = 0  # steps with many parallel tool calls
    repeated_query_count = 0
    seen_queries: set[str] = set()

    for _turn_idx in range(max_turns):
        # Enforce model max context length to avoid 400 errors from the backend.
        # Prefer args.rollout_max_context_len when provided; otherwise fall back to env/default.
        # Reserve a small margin so total < max_context_len (backend often rejects total == limit).
        max_context_len = getattr(args, "rollout_max_context_len", None)
        if max_context_len is None:
            max_context_len = int(os.getenv("MODEL_MAX_CONTEXT_LEN", "40960"))
        context_margin = int(os.getenv("MODEL_CONTEXT_MARGIN", "64"))
        context_len = len(prompt_token_ids) + len(response_token_ids)
        available_new_tokens = max(0, max_context_len - context_len - context_margin)
        if available_new_tokens <= 0:
            forced_truncate = True
            break

        current_sampling_params = sampling_params.copy()
        current_sampling_params["max_new_tokens"] = min(
            current_sampling_params.get("max_new_tokens", available_new_tokens),
            available_new_tokens,
        )

        payload = {
            "text": prompt_text + response,
            "sampling_params": current_sampling_params,
        }
        if SEARCH_R1_CONFIGS["return_logprob"]:
            payload["return_logprob"] = True

        output = await post(url, payload)

        # Handle abort
        if output["meta_info"]["finish_reason"]["type"] == "abort":
            sample.status = Sample.Status.ABORTED
            return sample

        raw_cur_response = output["text"]
        if SEARCH_R1_CONFIGS["truncate_at_first_answer"]:
            cur_response, stop_after_first_answer = truncate_at_first_closed_answer(raw_cur_response)
        else:
            cur_response = raw_cur_response
            stop_after_first_answer = False

        # Count tool calls in this assistant step (for parallel tool call bursts)
        tool_calls_in_step = re.findall(r"<tool_call>.*?</tool_call>", cur_response, re.DOTALL)
        num_tool_calls_in_step = len(tool_calls_in_step)
        # Consider many tool calls (e.g., 5+) in a single step as abnormal burst.
        if num_tool_calls_in_step >= 5:
            abnormal_parallel_tool_call_steps += 1

        # Extract tokens and log probs
        if SEARCH_R1_CONFIGS["return_logprob"]:
            if "output_token_logprobs" not in output["meta_info"]:
                raise RuntimeError(
                    "output_token_logprobs not found in output meta_info. "
                    "Make sure 'return_logprob': True is set in the payload."
                )
            all_logprobs = output["meta_info"]["output_token_logprobs"]
            if stop_after_first_answer:
                truncated_ids = state.tokenizer(cur_response, add_special_tokens=False)["input_ids"]
                keep_n = len(truncated_ids)
                all_logprobs = all_logprobs[:keep_n]
            cur_response_token_ids = [item[1] for item in all_logprobs]
            cur_response_log_probs = [item[0] for item in all_logprobs]
        else:
            if not stop_after_first_answer:
                cur_response = postprocess_responses(
                    cur_response, SEARCH_R1_CONFIGS["truncate_at_first_answer"]
                )
            cur_response_token_ids = state.tokenizer(cur_response, add_special_tokens=False)["input_ids"]

        response += cur_response
        response_token_ids += cur_response_token_ids
        loss_mask += [1] * len(cur_response_token_ids)

        if SEARCH_R1_CONFIGS["return_logprob"]:
            rollout_log_probs += cur_response_log_probs

        # Force-stop trajectory once a complete <answer>...</answer> is first observed.
        if stop_after_first_answer:
            break

        if output["meta_info"]["finish_reason"]["type"] == "length":
            break

        # Parse tool call from model output
        tool_name, tool_args, _ = parse_tool_call(cur_response)

        if tool_name is None:
            break

        # Track repeated queries: consider all tool calls in this turn (same turn can have multiple)
        all_calls_this_turn = parse_all_tool_calls(cur_response)
        for _name, args in all_calls_this_turn:
            q = (args.get("query", "") if isinstance(args, dict) else "").strip()
            if q:
                if q in seen_queries:
                    repeated_query_count += 1
                else:
                    seen_queries.add(q)

        # Execute only the first tool call this turn
        num_search_turns += 1
        query = tool_args.get("query", "") if isinstance(tool_args, dict) else ""

        if query:
            async with SEMAPHORE:
                search_result = await search(query)
            obs_content = search_result.strip()
        else:
            obs_content = "Error: search query is empty."

        # Inject tool response in Qwen3 format via string concatenation
        obs = TOOL_RESPONSE_TEMPLATE.format(content=obs_content)
        obs_token_ids = state.tokenizer(obs, add_special_tokens=False)["input_ids"]

        response += obs
        response_token_ids += obs_token_ids
        loss_mask += [0] * len(obs_token_ids)

        if SEARCH_R1_CONFIGS["return_logprob"]:
            rollout_log_probs += [0.0] * len(obs_token_ids)
            assert len(response_token_ids) == len(rollout_log_probs), (
                f"Token/logp length mismatch: {len(response_token_ids)} tokens vs {len(rollout_log_probs)} logps"
            )

    # After the main search loop, if we hit the search step limit without
    # producing a formatted final answer, force one more short completion
    # that directly gives the final answer.
    has_formatted_answer_before = bool(re.search(r"<answer>(.*?)</answer>", response, re.DOTALL))
    if (
        num_search_turns >= max_turns
        and not has_formatted_answer_before
        and not forced_truncate
        and output is not None
    ):
        finalize_ids = state.tokenizer(FINALIZE_TEMPLATE, add_special_tokens=False)["input_ids"]
        finalize_ran = True

        # Append finalize template as non-trainable tokens.
        response += FINALIZE_TEMPLATE
        response_token_ids += finalize_ids
        loss_mask += [0] * len(finalize_ids)
        if SEARCH_R1_CONFIGS["return_logprob"]:
            rollout_log_probs += [0.0] * len(finalize_ids)

        finalize_sampling_params = sampling_params.copy()
        finalize_sampling_params["max_new_tokens"] = min(
            finalize_sampling_params.get("max_new_tokens", 256),
            256,
        )

        payload = {"text": prompt_text + response, "sampling_params": finalize_sampling_params}
        if SEARCH_R1_CONFIGS["return_logprob"]:
            payload["return_logprob"] = True

        finalize_output = await post(url, payload)
        cur2 = finalize_output["text"]

        if SEARCH_R1_CONFIGS["return_logprob"]:
            if "output_token_logprobs" not in finalize_output["meta_info"]:
                raise RuntimeError(
                    "output_token_logprobs not found in finalize_output meta_info. "
                    "Make sure 'return_logprob': True is set in the payload."
                )
            tok2 = [item[1] for item in finalize_output["meta_info"]["output_token_logprobs"]]
            logp2 = [item[0] for item in finalize_output["meta_info"]["output_token_logprobs"]]
        else:
            cur2 = postprocess_responses(
                cur2, SEARCH_R1_CONFIGS["truncate_at_first_answer"]
            )
            tok2 = state.tokenizer(cur2, add_special_tokens=False)["input_ids"]

        response += cur2
        response_token_ids += tok2
        loss_mask += [1] * len(tok2)
        if SEARCH_R1_CONFIGS["return_logprob"]:
            rollout_log_probs += logp2

        # If we still do not have a closing </answer>, truncate the unfinished
        # tail so response/tokens/logprobs remain strictly aligned without
        # introducing synthetic trainable tokens with fake log-probs.
        if "<answer>" in response and "</answer>" not in response:
            open_pos = response.rfind("<answer>")
            if open_pos != -1:
                truncated_response = response[:open_pos]
                truncated_ids = state.tokenizer(
                    truncated_response, add_special_tokens=False
                )["input_ids"]
                keep_n = len(truncated_ids)
                response = truncated_response
                response_token_ids = response_token_ids[:keep_n]
                loss_mask = loss_mask[:keep_n]
                if SEARCH_R1_CONFIGS["return_logprob"]:
                    rollout_log_probs = rollout_log_probs[:keep_n]

    # Detect unclosed <think> tags over the full trajectory
    has_unclosed_think_tag = "<think>" in response and "</think>" not in response

    # Build final sample
    sample.tokens = prompt_token_ids + response_token_ids
    sample.response_length = len(response_token_ids)
    sample.response = response
    sample.loss_mask = loss_mask
    sample.prompt = prompt_text
    if not isinstance(sample.metadata, dict):
        sample.metadata = {}
    sample.metadata["rendered_prompt"] = prompt_text
    sample.metadata["original_prompt"] = original_prompt

    # Hint for OPD: when --search-r1-use-hint is set, search_r1_opd.reward_func builds
    # teacher text via _build_teacher_text_with_hint(sample) and takes the last
    # response_length log-probs so response tokens stay aligned.

    # Metadata for search turns and finalize stats
    exceeded_limit = num_search_turns >= max_turns
    sample.metadata["num_search_turns"] = num_search_turns
    sample.metadata["exceeded_search_step_limit"] = exceeded_limit

    has_formatted_answer_after = bool(re.search(r"<answer>(.*?)</answer>", sample.response, re.DOTALL))
    finalize_needed = exceeded_limit and (not has_formatted_answer_before) and (not forced_truncate)
    sample.metadata["finalize_needed"] = finalize_needed
    sample.metadata["finalize_ran"] = finalize_ran
    sample.metadata["finalize_success"] = finalize_needed and has_formatted_answer_after

    # Align with training: zero-advantage samples include
    #  - no valid <answer>...</answer> (format_invalid)
    #  - or abnormal search behavior: many parallel tools / repeated queries / unclosed <think>.
    zero_advantage = (
        (not has_formatted_answer_after)
        or (abnormal_parallel_tool_call_steps > 0)
        or (repeated_query_count > 0)
        or has_unclosed_think_tag
    )
    sample.metadata["zero_advantage"] = zero_advantage

    # Abnormal trajectory statistics
    sample.metadata["abnormal_parallel_tool_call_steps"] = abnormal_parallel_tool_call_steps
    sample.metadata["repeated_query_count"] = repeated_query_count
    sample.metadata["has_unclosed_think_tag"] = has_unclosed_think_tag

    # Format OK but answer wrong: has valid <answer>...</answer> but EM incorrect (for logging ratio)
    if has_formatted_answer_after:
        answer_matches = list(re.finditer(r"<answer>(.*?)</answer>", sample.response, re.DOTALL))
        last_answer = answer_matches[-1].group(1).strip()
        sample.metadata["format_ok_answer_wrong"] = not em_check(
            last_answer, sample.label["ground_truth"]["target"]
        )
    else:
        sample.metadata["format_ok_answer_wrong"] = False

    # Decide finish_reason: if we ran the finalize step, prefer its finish_reason.
    if finalize_ran and finalize_output is not None:
        finish_type = finalize_output["meta_info"]["finish_reason"]["type"]
    else:
        finish_type = output["meta_info"]["finish_reason"]["type"]
    sample.metadata["finish_reason"] = finish_type

    if SEARCH_R1_CONFIGS["return_logprob"]:
        sample.rollout_log_probs = rollout_log_probs if rollout_log_probs else None

    if forced_truncate:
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


async def reward_func(args, sample, **kwargs):
    """Reward function for Qwen3 tool-calling format.

    Decomposes reward into:
      - outcome_reward: 1.0 for correct EM, 0.0 otherwise
      - format_reward: 1.0 for wrong-but-well-formatted answer (has <answer> tags), 0.0 otherwise
    Final reward:
        outcome_reward + search_r1_format_score * format_reward
    (outcome_coef scaling is applied in rollout.py)

    Optional (--search-r1-reward-div-by-tool-calls): scale reward by 1 / max(1, num_tool_calls)
    so that fewer tool calls yield higher effective reward.

    Zero-advantage samples (e.g. finish_reason=turns or exceeded_search_step_limit): when
    --search-r1-zero-advantage-return-zero is True (default), returns 0.0 so rollout reward
    is not used for training; when False, computes reward normally for these samples too.
    """
    if not isinstance(sample, Sample):
        raise TypeError("Sample must be an instance of Sample class.")

    # Zero-advantage: same logic as search_r1_opd.post_process_rewards
    zero_adv = False
    if hasattr(sample, "metadata") and isinstance(sample.metadata, dict):
        if "zero_advantage" in sample.metadata:
            zero_adv = bool(sample.metadata["zero_advantage"])
        else:
            finish_reason = sample.metadata.get("finish_reason")
            exceeded_limit = sample.metadata.get("exceeded_search_step_limit", False)
            zero_adv = finish_reason == "turns" or exceeded_limit
    if zero_adv and getattr(args, "search_r1_zero_advantage_return_zero", True):
        return {"reward": 0.0, "raw_reward": 0.0}

    ground_truth = sample.label["ground_truth"]

    # Extract all <answer>...</answer> tags from the response
    answer_matches = list(re.finditer(r"<answer>(.*?)</answer>", sample.response, re.DOTALL))

    do_print = random.randint(1, 64) == 1
    if do_print:
        print("--------------------------------")
        print(f"Golden answers: {ground_truth['target']}")
        print(f"Num answer tags found: {len(answer_matches)}")
        print(f"Response: {sample.response}")

    if not answer_matches:
        if do_print:
            print("Score: 0.0 (no <answer> tags)")
        outcome_reward = 0.0
        format_reward = 0.0
    else:
        # Use the last <answer> tag as the model's final answer
        answer = answer_matches[-1].group(1).strip()

        if do_print:
            print(f"Extracted answer: {answer}")

        if em_check(answer, ground_truth["target"]):
            if do_print:
                print("Outcome reward: 1.0 (correct EM)")
            outcome_reward = 1.0
            # Optional: give a small format bonus when correct to further encourage <answer> format
            format_reward = 1.0 if getattr(args, "search_r1_format_bonus_when_correct", False) else 0.0
        else:
            if do_print:
                print("Outcome reward: 0.0 (wrong EM)")
                print("Format reward: 1.0 (wrong answer, valid <answer> format)")
            outcome_reward = 0.0
            format_reward = 1.0

    format_score = getattr(args, "search_r1_format_score", SEARCH_R1_CONFIGS["format_score"])

    total_reward = outcome_reward + format_score * format_reward

    # Optional: weight reward by inverse of tool-call count to favor fewer tool calls
    if getattr(args, "search_r1_reward_div_by_tool_calls", False):
        if hasattr(sample, "metadata") and isinstance(sample.metadata, dict):
            sample.metadata["search_r1_raw_reward"] = total_reward
        num_tool_calls = len(re.findall(r"<tool_call>.*?</tool_call>", sample.response, re.DOTALL))
        total_reward = total_reward / max(1, num_tool_calls)

    # Return dict so that --eval-reward-key raw_reward gives 0/1 EM for eval (same as search_r1_opd).
    # Training uses --reward-key reward to get total_reward.
    return {
        "reward": total_reward,
        "raw_reward": float(outcome_reward),
    }
