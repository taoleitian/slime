import importlib.util
import json
import os
import re
from typing import Any


_BROWSER_BACKEND_CLASS = None
_BROWSER_TOOL_CLASS = None
_SEARCH_AGENT_SESSION_CLASS = None
_HARMONY_MESSAGE_CLASS = None
_HARMONY_ROLE_CLASS = None
_HARMONY_TEXTCONTENT_CLASS = None
_BROWSER_BACKEND_LOAD_ATTEMPTED = False
_BROWSER_BACKEND_LOAD_ERROR: Exception | None = None


def _service_base_url(search_url: str) -> str:
    url = search_url.rstrip("/")
    if url.endswith("/search"):
        return url[: -len("/search")]
    return url


def _load_external_local_backend(search_url: str):
    global _BROWSER_BACKEND_CLASS, _BROWSER_TOOL_CLASS, _SEARCH_AGENT_SESSION_CLASS
    global _HARMONY_MESSAGE_CLASS, _HARMONY_ROLE_CLASS, _HARMONY_TEXTCONTENT_CLASS
    global _BROWSER_BACKEND_LOAD_ATTEMPTED, _BROWSER_BACKEND_LOAD_ERROR
    base_url = _service_base_url(search_url)
    if _BROWSER_BACKEND_LOAD_ATTEMPTED:
        if _BROWSER_BACKEND_CLASS is None:
            raise RuntimeError(
                "Failed to load examples/search-r1/browser.py LocalServiceBrowserBackend."
            ) from _BROWSER_BACKEND_LOAD_ERROR
        backend = _BROWSER_BACKEND_CLASS(base_url)
        return (
            backend,
            _BROWSER_TOOL_CLASS,
            _SEARCH_AGENT_SESSION_CLASS,
            _HARMONY_MESSAGE_CLASS,
            _HARMONY_ROLE_CLASS,
            _HARMONY_TEXTCONTENT_CLASS,
        )
    _BROWSER_BACKEND_LOAD_ATTEMPTED = True

    # browser.py lives one level up (examples/search-r1/), not inside the package dir
    browser_py = os.path.join(os.path.dirname(os.path.dirname(__file__)), "browser.py")
    try:
        spec = importlib.util.spec_from_file_location("search_r1_browser", browser_py)
        if spec is None or spec.loader is None:
            return None, None, None, None, None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        backend_cls = getattr(mod, "LocalServiceBrowserBackend", None)
        tool_cls = getattr(mod, "BrowserTool", None)
        session_cls = getattr(mod, "SearchAgentBrowserSession", None)
        message_cls = getattr(mod, "Message", None)
        role_cls = getattr(mod, "Role", None)
        textcontent_cls = getattr(mod, "TextContent", None)
        if backend_cls is None:
            return None, None, None, None, None, None
        _BROWSER_BACKEND_CLASS = backend_cls
        backend = backend_cls(base_url)
        _BROWSER_TOOL_CLASS = tool_cls
        _SEARCH_AGENT_SESSION_CLASS = session_cls
        _HARMONY_MESSAGE_CLASS = message_cls
        _HARMONY_ROLE_CLASS = role_cls
        _HARMONY_TEXTCONTENT_CLASS = textcontent_cls
        return (
            backend,
            _BROWSER_TOOL_CLASS,
            _SEARCH_AGENT_SESSION_CLASS,
            _HARMONY_MESSAGE_CLASS,
            _HARMONY_ROLE_CLASS,
            _HARMONY_TEXTCONTENT_CLASS,
        )
    except Exception as e:
        _BROWSER_BACKEND_LOAD_ERROR = e
        raise RuntimeError(
            "Failed to load examples/search-r1/browser.py LocalServiceBrowserBackend."
        ) from e


def _extract_text_from_harmony(messages: list[Any]) -> str:
    parts: list[str] = []
    for msg in messages:
        content = getattr(msg, "content", None)
        if isinstance(content, list):
            for item in content:
                text = getattr(item, "text", None)
                if isinstance(text, str) and text:
                    parts.append(text)
                elif isinstance(item, dict):
                    t2 = item.get("text")
                    if isinstance(t2, str) and t2:
                        parts.append(t2)
        elif isinstance(content, str) and content:
            parts.append(content)
    return "\n".join(parts).strip()


class SimpleBrowserToolSessionAdapter:
    """Adapter that preserves search_agent.py execute_tool_call() contract."""

    def __init__(
        self,
        *,
        tool,
        message_cls,
        role_cls,
        textcontent_cls,
    ):
        self.tool = tool
        self.message_cls = message_cls
        self.role_cls = role_cls
        self.textcontent_cls = textcontent_cls
        self.had_url_not_found_error: bool = False
        self.had_navigation_error: bool = False
        self.default_open_num_lines: int = 120
        self.max_open_num_lines: int = 240
        self.current_cursor: int = -1

    @staticmethod
    def _to_int(value: Any, default: int) -> int:
        if value is None:
            return default
        if isinstance(value, bool):
            return int(value)
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    async def _execute_recipient(self, recipient: str, args: dict[str, Any]) -> str:
        args_json = json.dumps(args, ensure_ascii=False)
        tool_msg = self.message_cls.from_role_and_content(
            self.role_cls.ASSISTANT,
            self.textcontent_cls(text=args_json),
        )
        tool_msg.recipient = recipient

        results = []
        async for msg in self.tool.process(tool_msg):
            results.append(msg)

        text = _extract_text_from_harmony(results)
        if "URL not found in corpus:" in text:
            self.had_url_not_found_error = True
        if "is not a search results page" in text:
            self.had_navigation_error = True
        return text

    async def execute_tool_call(self, tool_name: str, tool_args: dict[str, Any] | None) -> str:
        args = tool_args or {}
        normalized_name = (tool_name or "").lower()
        if normalized_name in ("browser.search", "search"):
            recipient = "browser.search"
        elif normalized_name in ("browser.open", "open"):
            recipient = "browser.open"
        elif normalized_name in ("browser.find", "find"):
            # url-based find: open the URL first, then delegate find to the backend
            find_url = (args.get("url") or "").strip()
            if find_url:
                await self._execute_recipient("browser.open", {"url": find_url})
            recipient = "browser.find"
        else:
            return (
                f"Unknown tool '{tool_name}'. Supported tools in this agent: "
                "browser.search, browser.open, browser.find."
            )

        return await self._execute_recipient(recipient, args)


def create_browser_session(
    *,
    search_url: str,
    topk: int,
):
    (
        backend,
        tool_cls,
        session_cls,
        message_cls,
        role_cls,
        textcontent_cls,
    ) = _load_external_local_backend(search_url)
    if backend is None:
        raise RuntimeError("Failed to initialize browser session from browser.py")
    if session_cls is not None:
        return session_cls(
            backend=backend,
            search_url=search_url,
            topk=topk,
        )
    if (
        tool_cls is None
        or message_cls is None
        or role_cls is None
        or textcontent_cls is None
    ):
        raise RuntimeError("No available browser session implementation in browser.py")
    tool = tool_cls(backend=backend)
    return SimpleBrowserToolSessionAdapter(
        tool=tool,
        message_cls=message_cls,
        role_cls=role_cls,
        textcontent_cls=textcontent_cls,
    )
