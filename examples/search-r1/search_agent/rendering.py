"""Rendering, tokenization, and hop-chain utilities for the search agent."""

import datetime
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from slime.utils.types import Sample


# ---------------------------------------------------------------------------
# Prompt rendering
# ---------------------------------------------------------------------------

def build_system_prompt(system_prompt_base: str) -> str:
    return f"{system_prompt_base}"


def render_prompt(
    messages: list[dict],
    tokenizer,
    search_tools: list[dict],
    add_generation_prompt: bool = True,
) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tools=search_tools,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=True,
        truncate_history_thinking=False,
    )


def render_and_tokenize(
    messages: list[dict],
    tokenizer,
    search_tools: list[dict],
    add_generation_prompt: bool = True,
):
    text = render_prompt(messages, tokenizer, search_tools, add_generation_prompt)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return text, ids


# Qwen3 chat-format for a tool-response turn injected by the environment.
# Starts with <|im_start|>tool to follow the preceding assistant turn (sglang strips
# the stop token from model output, so cur_response ends at </tool_call>).
_TOOL_RESPONSE_TEMPLATE = (
    "<|im_start|>tool\n"
    "<tool_response>\n"
    "{content}\n"
    "</tool_response>\n"
    "<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def render_tool_response_delta(obs_content: str) -> str:
    """Return the verbatim string for one tool-response + next-turn prefix.

    Using a fixed template avoids the fragile string-diff approach
    (new_rendered[len(prefix_rendered):]) which breaks when
    truncate_history_thinking=True shortens the assistant <think> block
    in new_rendered (history turn) but not in prefix_rendered (last turn),
    causing a length mismatch and a garbled obs_delta.
    """
    return _TOOL_RESPONSE_TEMPLATE.format(content=obs_content)


# ---------------------------------------------------------------------------
# Hop-chain helpers
# ---------------------------------------------------------------------------

def append_hop_chain_to_last_user_message(
    messages: list[dict], hop_chain: Any, *, max_steps: int
) -> None:
    """Append the first ``max_steps`` hop_chain entries (Step strings) to the last user message."""
    if max_steps <= 0 or not hop_chain:
        return
    if isinstance(hop_chain, str):
        steps = [hop_chain.strip()] if hop_chain.strip() else []
        steps = steps[:max_steps]
    elif isinstance(hop_chain, list):
        raw = [s.strip() for s in hop_chain if isinstance(s, str) and s.strip()]
        steps = raw[:max_steps]
    else:
        return
    if not steps:
        return
    block = (
        "Multi-hop reference chain (hints only; verify facts with the browsing tools):\n\n"
        + "\n\n".join(steps)
    )
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        c = msg.get("content")
        if isinstance(c, str):
            msg["content"] = f"{c.rstrip()}\n\n{block}\n"
        elif isinstance(c, list):
            msg["content"] = list(c) + [{"type": "text", "text": f"\n\n{block}\n"}]
        break


def parse_hop_step_variants(raw_variants: Any) -> list[int]:
    """Parse configured hop-step variants, e.g. '2,0' -> [2, 0]."""
    if raw_variants is None:
        return []
    if isinstance(raw_variants, int):
        return [max(0, raw_variants)]
    if isinstance(raw_variants, str):
        parts = [p.strip() for p in raw_variants.split(",")]
    elif isinstance(raw_variants, (list, tuple)):
        parts = [str(p).strip() for p in raw_variants]
    else:
        return []

    variants: list[int] = []
    for part in parts:
        if not part:
            continue
        try:
            value = int(part)
        except (TypeError, ValueError):
            continue
        variants.append(max(0, value))
    return variants


def select_hop_chain_steps(args: Any, sample: "Sample") -> tuple[int, int, list[int]]:
    """Pick hop-step variant for this sample within its prompt group."""
    variants = parse_hop_step_variants(getattr(args, "search_r1_hop_chain_step_variants", None))
    if not variants:
        return int(getattr(args, "search_r1_hop_chain_steps", 0) or 0), 0, []

    n_per_prompt = int(getattr(args, "n_samples_per_prompt", 1) or 1)
    if n_per_prompt <= 0:
        n_per_prompt = 1

    sample_index = int(getattr(sample, "index", 0) or 0)
    local_idx = sample_index % n_per_prompt
    variant_idx = local_idx % len(variants)
    return int(variants[variant_idx]), variant_idx, variants
