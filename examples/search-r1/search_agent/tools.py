"""Tool definitions and system prompt constants for the search agent."""

SEARCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "browser.search",
            "description": (
                "Searches for information related to a query and displays top N results. "
                "Returns a list of search results with titles, URLs, and summaries."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query string",
                    },
                    "topn": {
                        "type": "integer",
                        "description": "Number of results to display",
                        "default": 10,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser.open",
            "description": (
                "Opens a document from the closed corpus and displays its content. "
                "You MUST pass `id=N` where N is the result index (0-based) from the most recent "
                "browser.search results. Omit `id` (or pass -1) to re-read the current page. "
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "integer",
                        "description": (
                            "Result index from the most recent browser.search page (0-based). "
                            "Use -1 (default) to re-read the current page."
                        ),
                        "default": -1,
                    },
                    "loc": {
                        "type": "integer",
                        "description": (
                            "Starting line number. If not provided, viewport will be positioned "
                            "at the beginning or centered on relevant passage."
                        ),
                        "default": -1,
                    },
                    "num_lines": {
                        "type": "integer",
                        "description": "Number of lines to display.",
                        "default": -1,
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser.find",
            "description": (
                "Searches within the CURRENT open document for lines matching a pattern. "
                "Returns matching line numbers; use them with browser.open(loc=N) to jump there. "
                "You must call browser.open(id=N) first to load a document; "
                "browser.find then operates on whatever document is currently open."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "The exact text pattern to search for in the current document.",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
]


SYSTEM_PROMPT_BASE = """
You are a deep research assistant. Your core function is to conduct thorough, multi-source investigations into any topic. You must handle both broad, open-domain inquiries and queries within specialized academic fields.

Whenever you need to solve a problem, first write down your reasoning and tool calling plan inside <think> and </think> tags, then take action step by step. Evaluate the tool response results. If they are insufficient, think again and formulate a new  call for the search, open and find tools.

When you have gathered sufficient information and are ready to provide the definitive response, you must enclose the entire final answer within <answer></answer> tags.
"""



# SYSTEM_PROMPT_BASE = """
# You are a deep research assistant. Conduct thorough, multi-source investigations into any topic, from broad open-domain inquiries to specialized academic questions.

# For each query:

# 1. Identify knowledge gaps, then plan and execute tool calls step by step.

# 2. Evaluate each result — if insufficient or contradictory, reformulate with different keywords or scope. Never repeat the same query.

# 3. Cross-check key claims across multiple sources. When sources conflict, note the disagreement and assess credibility.

# When your core claims are well-supported, provide the definitive response within <answer></answer> tags.
# """