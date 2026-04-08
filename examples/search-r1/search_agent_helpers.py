"""Backward-compatible re-exports from the search_agent package.

Consumers that import from this module continue to work unchanged.
New code should import directly from the sub-modules:
  - search_agent.tools:    SEARCH_TOOLS, SYSTEM_PROMPT_BASE
  - search_agent.parsing:  parse_tool_call, parse_all_tool_calls, ...
  - search_agent.rendering: render_and_tokenize, build_system_prompt, ...
"""

import os as _os
import sys as _sys

# Ensure examples/search-r1 is on sys.path so the search_agent package is importable.
_DIR = _os.path.dirname(_os.path.abspath(__file__))
if _DIR not in _sys.path:
    _sys.path.insert(0, _DIR)

from search_agent.tools import SEARCH_TOOLS, SYSTEM_PROMPT_BASE  # noqa: E402
from search_agent.parsing import (  # noqa: E402
    extract_exact_answer,
    has_valid_format,
    parse_all_tool_calls,
    parse_prompt_to_messages,
    parse_tool_call,
    sanitize_response_for_tool_parsing,
    split_thinking_and_content,
    truncate_at_first_closed_answer,
)
from search_agent.rendering import (  # noqa: E402
    append_hop_chain_to_last_user_message,
    build_system_prompt,
    parse_hop_step_variants,
    render_and_tokenize,
    render_tool_response_delta,
    select_hop_chain_steps,
)

__all__ = [
    "SEARCH_TOOLS",
    "SYSTEM_PROMPT_BASE",
    "extract_exact_answer",
    "has_valid_format",
    "parse_all_tool_calls",
    "parse_prompt_to_messages",
    "parse_tool_call",
    "sanitize_response_for_tool_parsing",
    "split_thinking_and_content",
    "truncate_at_first_closed_answer",
    "append_hop_chain_to_last_user_message",
    "build_system_prompt",
    "parse_hop_step_variants",
    "render_and_tokenize",
    "render_tool_response_delta",
    "select_hop_chain_steps",
]
