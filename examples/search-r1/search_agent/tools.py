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
                "Opens a URL and displays its content. "
                "Use `loc=N` to jump to a specific line number (e.g. from browser.find results). "
                "Omit `url` to re-read the current page at a different location."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": (
                            "Fully qualified URL to open."
                        ),
                    },
                    "cursor": {
                        "type": "integer",
                        "description": (
                            "Page cursor to operate on. "
                            "If not provided, the most recent page is implied"
                        ),
                        "default": -1,
                    },
                    "loc": {
                        "type": "integer",
                        "description": (
                            "Starting line number. If not provided, viewport will be positioned "
                            "at the beginning or centered on relevant passage"
                        ),
                        "default": -1,
                    },
                    "num_lines": {
                        "type": "integer",
                        "description": "Number of lines to display",
                        "default": -1,
                    },
                    "view_source": {
                        "type": "boolean",
                        "description": "Whether to view page source",
                        "default": False,
                    },
                    "source": {
                        "type": "string",
                        "description": "The source identifier (e.g., 'web')",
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
                "Fetches the content of a URL and finds all lines containing the pattern. "
                "Returns matching line numbers for use with browser.open(loc=N)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "URL of the page to search in.",
                    },
                    "pattern": {
                        "type": "string",
                        "description": "The exact text pattern to search for.",
                    },
                },
                "required": ["url", "pattern"],
            },
        },
    },
]


SYSTEM_PROMPT_BASE = """
You are a deep research assistant. Your core function is to conduct thorough, multi-source investigations into any topic. You must handle both broad, open-domain inquiries and queries within specialized academic fields. 

Whenever you need to solve a problem, first write down your reasoning and search plan inside <think> and </think> tags, then take action step by step. Evaluate the search results. If they are insufficient, think again and formulate a new  call for the search, open and find tools.

When you have gathered sufficient information and are ready to provide the definitive response, you must enclose the entire final answer within <answer></answer> tags.
"""
