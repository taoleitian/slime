import logging
from aiohttp import ClientSession, ClientTimeout, TCPConnector
from typing import AsyncIterator, Any, List, Union
import time,json,html
import asyncio
import requests
import re
from gpt_oss.tools.simple_browser.page_contents import (
    process_html,
)
from gpt_oss.tools.simple_browser.backend import (
    VIEW_SOURCE_PREFIX,
    BackendError,
    maybe_truncate,
)

from openai_harmony import (
    Author,
    Message,
    Role,
    TextContent,
)

from gpt_oss.tools.simple_browser.simple_browser_tool import SimpleBrowserTool,maybe_get_function_args,function_the_model_can_call,handle_errors
from gpt_oss.tools.simple_browser.backend import BackendError, maybe_truncate

import os
from urllib.parse import urlsplit


logger = logging.getLogger(__name__)

_SHARED_CONNECTOR: TCPConnector | None = None
_SHARED_SESSION: ClientSession | None = None


def _get_shared_session() -> ClientSession:
    global _SHARED_CONNECTOR, _SHARED_SESSION
    if _SHARED_SESSION is None:
        _SHARED_CONNECTOR = TCPConnector(limit=512)
        _SHARED_SESSION = ClientSession(
            connector=_SHARED_CONNECTOR,
            connector_owner=False,
            timeout=ClientTimeout(total=60),
        )
    return _SHARED_SESSION


def sanitize_dict_keys(d):
    """Remove None keys from dictionary."""
    if not isinstance(d, dict):
        return d
    return {k: v for k, v in d.items() if k is not None}

class BrowserTool(SimpleBrowserTool):
    async def _process(self, message: Message) -> AsyncIterator[Message]:
        def make_error_message(error: str) -> Message:
            return self.make_response(
                content=TextContent(text=json.dumps({"error": error})),
                author=Author(role=Role.TOOL, name=message.recipient),
            )

        function_args = maybe_get_function_args(message, tool_name=self.name)
        if function_args is None:
            yield make_error_message("Invalid function arguments")
            return

        _, function_name = message.recipient.split(".")
        if function_name not in ["search", "open", "find"]:
            yield make_error_message(f"Unknown function: {function_name}")
            return

        # Compatibility: support explicit `url` while keeping legacy `id` behavior.
        if function_name == "open" and isinstance(function_args, dict):
            id_from_url = False
            raw_url = function_args.get("url", None)
            if isinstance(raw_url, str):
                url_text = raw_url.strip()
                if url_text:
                    # `url` has higher priority than `id` and is forwarded through legacy `id`.
                    function_args["id"] = url_text
                    id_from_url = True
            # Drop `url` to avoid unexpected-kwarg issues in inherited SimpleBrowserTool.open.
            function_args.pop("url", None)

            # Some models emit numeric link ids as strings (e.g. "0").
            # If `id` came from `url`, preserve it as text without numeric coercion.
            raw_id = function_args.get("id", None)
            if isinstance(raw_id, str) and not id_from_url:
                s = raw_id.strip()
                if s and (s.isdigit() or (s[0] == "-" and s[1:].isdigit())):
                    function_args["id"] = int(s)
        try:
            if function_name == "search":
                async for msg in self.search(**function_args):
                    yield msg
            elif function_name == "open":
                async for msg in self.open(**function_args):
                    yield msg
            elif function_name == "find":
                async for msg in self.find(**function_args):
                    yield msg
        except TypeError as e:
            error_text = f"Error: Invalid arguments for function '{function_name}'. Please check the function signature. Details: {e}"
            error_content = TextContent(text=error_text)
            yield self.make_response(
                content=error_content,
                author=Author(role=Role.TOOL, name=message.recipient)
            )
        except Exception as e:
            error_text = f"An unexpected error occurred while executing function '{function_name}': {e}"
            error_content = TextContent(text=error_text)
            yield self.make_response(
                content=error_content,
                author=Author(role=Role.TOOL, name=message.recipient)
            )
    
    async def _open_url(self, url: str, direct_url_open: bool):
        """Use the cache, if available."""
        backend = self.backend
        # direct_url_open should be regarded as a refresh
        if not direct_url_open and (page := self.tool_state.get_page_by_url(url)):
            assert page.url == url
            return page

        try:
            page = await backend.fetch(url, session=_get_shared_session())
            return page
        except Exception as e:
            msg = maybe_truncate(str(e))
            raise BackendError(
                f"Error fetching URL `{maybe_truncate(url)}`: {msg}"
            ) from e

class LocalServiceBrowserBackend:
    source = "web"
    
    def __init__(self,base_url):
        self.base_url = base_url
        
    async def _post(self, session: ClientSession, endpoint: str, payload: dict) -> dict:
        t0 = time.time()
        async with session.post(f"{self.base_url}{endpoint}", json=payload) as resp:
            # Special-case 404 for /get_content so the agent gets a graceful
            # "not found in corpus" page instead of repeatedly triggering errors.
            if resp.status == 404 and endpoint == "/get_content":
                try:
                    err = await resp.json()
                except Exception:
                    err = {"detail": await resp.text()}
                url = payload.get("url", "")
                detail = err.get("detail", f"URL not found in corpus: {url}")
                logger.warning(f"/get_content 404 for url={url}: {detail}")
                return {
                    "title": f"Doc {url or 'N/A'}",
                    "content": detail,
                    "__http_status__": 404,
                    "__endpoint__": endpoint,
                }

            if resp.status != 200:
                raise BackendError(
                    f"Search error {resp.status}: {await resp.text()}"
                )
            return await resp.json()
                
    async def _search_single(
        self,
        query: str,
        topn: int,
        session: ClientSession,
    ) -> tuple[str, list]:
        """Execute a single search query and return query with results."""
        data = await self._post(
            session,
            "/search",
            {"query": query, "topn": topn},
        )
        results = data.get("results", [])
        if not results:
            logger.warning(f"No results returned for query: '{query}'")
            return query, []
        # Enforce topn locally in case upstream service ignores/overrides it.
        if isinstance(results, list):
            results = results[: max(1, int(topn))]

        title_url_summary = []
        for result in results:
            title_url_summary.append((
                html.escape(result['title'], quote=True),
                html.escape(result['url'], quote=True),
                html.escape(result['summary'], quote=True)
            ))
        return query, title_url_summary

    async def search(
        self,
        query: Union[str, List[str]],
        topn: int = 5,
        session = None,
    ):
        """Search for one or more queries. If query is a list, searches are executed in parallel."""
        # Handle single query
        if isinstance(query, str):
            query_list = [query]
            title_str = query
        else:
            query_list = query
            # Create a title with all query names
            title_str = " | ".join(query_list)

        # Execute searches in parallel
        tasks = [self._search_single(q, topn, session) for q in query_list]
        all_results = await asyncio.gather(*tasks)

        # Merge all results
        title_url_summary_all = []
        for query_str, title_url_summary in all_results:
            # Add results from each query
            if title_url_summary:
                title_url_summary_all.extend(title_url_summary)

        # If no results from any query, raise error
        if not title_url_summary_all:
            raise BackendError(f"No results returned for any query: {query_list}")

        html_page = f"""
<html><body>
<h1>Search Results</h1>
<ul>
{"".join([f"<li><a href='{url}'>{title}</a> {summary}</li>" for title, url, summary in title_url_summary_all])}
</ul>
</body></html>
"""

        pseudo_url = f"web-search://ts={int(time.time())}"
        return process_html(
            html=html_page,
            url=pseudo_url,
            title=title_str,
            display_urls=True,
            session=session,
        )
        
    async def fetch(self, url:str, session=None):
        is_view_source = url.startswith(VIEW_SOURCE_PREFIX)
        if is_view_source:
            url = url[len(VIEW_SOURCE_PREFIX) :]
        
        data = await self._post(
            session,
            "/get_content",
            {"url": url},
        )
        
        if not data or not data.get("content"):
            raise BackendError(f"No content returned for {url}")
        return process_html(
            html=data.get("content", ""),
            url=url,
            title=data.get("title", ""),
            display_urls=True,
            session=session,
        )

class SerperServiceBrowserBackend:
    """Browser backend using Serper API for search and scraping."""
    source = "web"

    def __init__(self):
        self.api_key = os.getenv("SERPER_API_KEY")
        self.search_url = "https://google.serper.dev/search"
        self.scrape_url = "https://scrape.serper.dev/"

    async def _search_single(
        self,
        query: str,
        topn: int,
        session: ClientSession,
    ) -> tuple[str, list]:
        """Execute a single search query and return query with results."""
        payload = {
            "q": query,
            "num": topn
        }
        headers = {
            "X-API-KEY": self.api_key,
            "Content-Type": "application/json"
        }

        async with session.post(self.search_url, json=payload, headers=headers) as resp:
            if resp.status != 200:
                raise BackendError(
                    f"Search error {resp.status}: {await resp.text()}"
                )
            data = await resp.json()

        results = data.get("organic", [])
        if not results:
            logger.warning(f"No results returned for query: '{query}'")
            return query, []

        title_url_summary = []
        for result in results:
            title_url_summary.append((
                html.escape(result.get('title', ''), quote=True),
                html.escape(result.get('link', ''), quote=True),
                html.escape(result.get('snippet', ''), quote=True)
            ))
        return query, title_url_summary

    async def search(
        self,
        query: Union[str, List[str]],
        topn: int = 5,
        session = None,
    ):
        """Search using Serper API. Supports single query or list of queries (parallel)."""
        # Handle single query
        if isinstance(query, str):
            query_list = [query]
            title_str = query
        else:
            query_list = query
            # Create a title with all query names
            title_str = " | ".join(query_list)

        # Execute searches in parallel
        tasks = [self._search_single(q, topn, session) for q in query_list]
        all_results = await asyncio.gather(*tasks)

        # Merge all results
        title_url_summary_all = []
        for query_str, title_url_summary in all_results:
            # Add results from each query
            if title_url_summary:
                title_url_summary_all.extend(title_url_summary)

        # If no results from any query, raise error
        if not title_url_summary_all:
            raise BackendError(f"No results returned for any query: {query_list}")

        html_page = f"""
<html><body>
<h1>Search Results</h1>
<ul>
{"".join([f"<li><a href='{url}'>{title}</a> {summary}</li>" for title, url, summary in title_url_summary_all])}
</ul>
</body></html>
"""

        pseudo_url = f"web-search://ts={int(time.time())}"
        return process_html(
            html=html_page,
            url=pseudo_url,
            title=title_str,
            display_urls=True,
            session=session,
        )

    async def fetch(self, url: str, session=None):
        """Fetch and scrape a URL using Serper API."""
        is_view_source = url.startswith(VIEW_SOURCE_PREFIX)
        if is_view_source:
            url = url[len(VIEW_SOURCE_PREFIX):]

        payload = {
            "url": url
        }
        headers = {
            "X-API-KEY": self.api_key,
            "Content-Type": "application/json"
        }

        async with session.post(self.scrape_url, json=payload, headers=headers) as resp:
            if resp.status != 200:
                raise BackendError(
                    f"Fetch error {resp.status}: {await resp.text()}"
                )
            data = await resp.json()

        # Sanitize the response data to remove any None keys
        data = sanitize_dict_keys(data)

        if not data:
            raise BackendError(f"No content returned for {url}")

        # Serper scrape API returns 'text' (extracted content) and 'metadata' (with title)
        text_content = data.get("text", "")
        metadata = data.get("metadata", {})
        title = metadata.get("title", "") if isinstance(metadata, dict) else ""

        if not text_content:
            raise BackendError(f"No content returned for {url}")

        return process_html(
            html=text_content,
            url=url,
            title=title,
            display_urls=True,
            session=session,
        )


class SearchAgentBrowserSession:
    """Stateful browser session for Search-R1 tool execution."""

    def __init__(
        self,
        backend: LocalServiceBrowserBackend,
        *,
        search_url: str,
        topk: int = 10,
        default_open_num_lines: int = 120,
        max_open_num_lines: int = 240,
        max_get_content_chars: int = 50000,
    ):
        self.backend = backend
        self.search_url = search_url
        self.topk = int(topk)
        self.default_open_num_lines = int(default_open_num_lines)
        self.max_open_num_lines = int(max_open_num_lines)
        self.max_get_content_chars = int(max_get_content_chars)

        self.pages: list[dict[str, Any]] = []
        self.current_cursor: int = -1
        self.last_search_cursor: int = -1
        self.doc_page_cache: dict[str, int] = {}
        self.get_content_supported: bool | None = None
        self.had_url_not_found_error: bool = False
        self.had_navigation_error: bool = False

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

    @staticmethod
    def _strip_html_tags(text: str) -> str:
        text = re.sub(r"<\s*br\s*/?\s*>", "\n", text, flags=re.IGNORECASE)
        text = re.sub(r"<\s*/\s*p\s*>", "\n", text, flags=re.IGNORECASE)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\n\s*\n+", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip()

    @staticmethod
    def _normalize_doc_item(doc_item: dict) -> dict[str, str]:
        content = str(doc_item.get("document", {}).get("contents", ""))
        lines = [line.strip() for line in content.split("\n")]
        title = lines[0] if lines else "No title."
        title = title.strip('"')

        body_lines = [line for line in lines[1:] if line]
        url = ""
        summary_lines = body_lines
        if body_lines and re.match(r"^https?://", body_lines[-1]):
            url = body_lines[-1]
            summary_lines = body_lines[:-1]
        summary = "\n".join(summary_lines).strip()
        return {
            "title": title or "No title.",
            "summary": summary or "No snippet available.",
            "url": url,
        }

    @staticmethod
    def _candidate_search_urls(search_url: str) -> list[str]:
        base = search_url.strip()
        if not base:
            return []

        normalized = base.rstrip("/")
        parsed = urlsplit(base)
        is_root_url = parsed.scheme in {"http", "https"} and (parsed.path in {"", "/"})
        candidates = [] if is_root_url else [base]
        base_url = normalized[: -len("/search")] if normalized.endswith("/search") else normalized
        candidates.append(base_url + "/search")

        seen = set()
        deduped = []
        for u in candidates:
            if u not in seen:
                deduped.append(u)
                seen.add(u)
        return deduped

    @staticmethod
    def _service_base_url(search_url: str) -> str:
        url = search_url.rstrip("/")
        if url.endswith("/search"):
            return url[: -len("/search")]
        return url

    @staticmethod
    def _make_page(cursor: int, title: str, lines: list[str], *, kind: str, **extra) -> dict[str, Any]:
        page = {
            "cursor": cursor,
            "kind": kind,
            "title": title,
            "lines": lines,
        }
        page.update(extra)
        return page

    def _render_page(self, page: dict[str, Any], loc: int = -1, num_lines: int = -1) -> str:
        lines = page["lines"]
        if not lines:
            return f"[{page['cursor']}] {page['title']}\n(no content)"

        total = len(lines)
        start = 1 if loc is None or loc <= 0 else min(loc, total)
        if num_lines is None or num_lines <= 0:
            request_num_lines = self.default_open_num_lines
        else:
            request_num_lines = min(num_lines, self.max_open_num_lines)
        end = min(total, start + request_num_lines - 1)

        rendered = [f"[{page['cursor']}] {page['title']}"]
        for idx in range(start - 1, end):
            rendered.append(f"L{idx + 1}: {lines[idx]}")
        if end < total:
            rendered.append(
                f"[Showing lines {start}-{end} of {total}. "
                f"Use browser.open with loc={end + 1} to continue.]"
            )
        return "\n".join(rendered)

    @staticmethod
    def _render_find_result(page: dict[str, Any], pattern: str) -> str:
        matches = []
        for line_no, line in enumerate(page["lines"], start=1):
            if pattern in line:
                matches.append((line_no, line))

        if not matches:
            return f"[{page['cursor']}] No matches for pattern: {pattern}"

        rendered = [f"[{page['cursor']}] Found {len(matches)} matches for pattern: {pattern}"]
        for line_no, line in matches[:20]:
            rendered.append(f"L{line_no}: {line}")
        if len(matches) > 20:
            rendered.append(f"... and {len(matches) - 20} more matches.")
        return "\n".join(rendered)

    async def _fetch_page(self, url: str) -> tuple[str | None, list[str] | None, bool]:
        """Fetch page content from local browser service.

        Returns:
            (title, lines, is_404)
        """
        if self.get_content_supported is False:
            return None, None, False

        try:
            data = await self.backend._post(_get_shared_session(), "/get_content", {"url": url})
            if isinstance(data, dict) and data.get("__endpoint__") == "/get_content":
                http_status = data.get("__http_status__")
                if http_status == 404:
                    detail = str(data.get("content", "")).strip().lower()
                    if (
                        "404 not found" in detail
                        or "route not found" in detail
                        or "not found" == detail
                    ):
                        self.get_content_supported = False
                        return None, None, False
            detail = str(data.get("content", "")).strip() if isinstance(data, dict) else ""
            is_404 = detail.startswith("URL not found in corpus:")
            self.get_content_supported = True
            if is_404:
                return str(data.get("title", f"Doc {url or 'N/A'}")), [detail], True
        except Exception:
            return None, None, False

        if not isinstance(data, dict):
            return None, None, False
        title = str(data.get("title", "")).strip() or url
        raw_content = str(data.get("content", "")).strip()
        if not raw_content:
            return title, [f"URL: {url}", "No content returned by /get_content."], False

        if len(raw_content) > self.max_get_content_chars:
            raw_content = raw_content[: self.max_get_content_chars] + "\n\n[Truncated long page content]"

        cleaned = self._strip_html_tags(raw_content)
        lines = [line.strip() for line in cleaned.split("\n") if line.strip()]
        if not lines:
            lines = [cleaned] if cleaned else []
        if url:
            lines = [f"URL: {url}"] + lines
        return title, lines, False

    async def _search_docs(self, query: str, topn: int | None = None) -> list[dict[str, str]]:
        request_topn = topn if topn is not None else self.topk
        request_topn = max(1, int(request_topn))
        payload = {"query": query, "topn": request_topn}
        normalized: list[dict[str, str]] = []

        try:
            data = await self.backend._post(_get_shared_session(), "/search", payload)
            results = data.get("results", []) if isinstance(data, dict) else []
        except Exception:
            results = []

        if results:
            results = results[:request_topn]
            for item in results:
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title") or "No title.")
                url = str(item.get("url") or "")
                summary = str(item.get("summary") or "No snippet available.")
                normalized.append({"title": title, "url": url, "summary": summary})
            return normalized

        candidate_urls = self._candidate_search_urls(self.search_url)
        session = _get_shared_session()
        for candidate_url in candidate_urls:
                try:
                    async with session.post(candidate_url, json=payload) as resp:
                        if resp.status != 200:
                            continue
                        data = await resp.json()
                    legacy_results = []
                    if isinstance(data, dict) and "result" in data:
                        outer = data.get("result", [])
                        if isinstance(outer, list) and outer and isinstance(outer[0], list):
                            legacy_results = outer[0][:request_topn]
                    for item in legacy_results:
                        if not isinstance(item, dict):
                            continue
                        normalized.append(self._normalize_doc_item(item))
                    if normalized:
                        break
                except Exception:
                    continue
        return normalized

    async def search(self, query: str, topn: int | None = None) -> str:
        if not query:
            return "Error: search query is empty."

        docs = await self._search_docs(query, topn=max(1, int(topn or self.topk)))
        page_lines = [f"Search query: {query}", f"Total results: {len(docs)}"]
        for idx, doc in enumerate(docs):
            page_lines.append(f"Result {idx}: 【{idx}†{doc['title']}】")
            if doc["url"]:
                page_lines.append(f"URL: {doc['url']}")
            page_lines.append(f"Summary: {doc['summary']}")

        cursor = len(self.pages)
        search_page = self._make_page(
            cursor,
            f"Search Results - {query}",
            page_lines,
            kind="search",
            query=query,
            results=docs,
        )
        self.pages.append(search_page)
        self.current_cursor = cursor
        self.last_search_cursor = cursor
        return self._render_page(search_page)

    async def open(
        self,
        *,
        id_value: Any = -1,
        url: str | None = None,
        cursor: int = -1,
        loc: int = -1,
        num_lines: int = -1,
    ) -> str:
        if not self.pages:
            return "No page exists yet. Call browser.search first."

        target_cursor = self.current_cursor if cursor < 0 else cursor
        if not (0 <= target_cursor < len(self.pages)):
            return f"Invalid cursor: {target_cursor}"

        base_page = self.pages[target_cursor]
        open_id = id_value
        open_id_from_url = False
        if isinstance(url, str):
            url_text = url.strip()
            if url_text:
                open_id = url_text
                open_id_from_url = True

        if isinstance(open_id, str) and not open_id_from_url:
            s = open_id.strip()
            if s and (s.isdigit() or (s[0] == "-" and s[1:].isdigit())):
                open_id = int(s)

        selected_page = None
        if open_id == -1 or open_id is None:
            selected_page = base_page
        elif isinstance(open_id, str):
            key = open_id.strip()
            if key in self.doc_page_cache:
                selected_page = self.pages[self.doc_page_cache[key]]
            else:
                fetched_title, fetched_lines, fetched_404 = await self._fetch_page(key)
                if fetched_404:
                    self.had_url_not_found_error = True
                doc_lines = fetched_lines or [f"Source URL: {key}", "No cached body content for this URL."]
                cursor_val = len(self.pages)
                selected_page = self._make_page(
                    cursor_val,
                    fetched_title or f"Opened URL - {key}",
                    doc_lines,
                    kind="document",
                    url=key,
                )
                self.pages.append(selected_page)
                self.doc_page_cache[key] = cursor_val
        else:
            result_id = self._to_int(open_id, -2)
            if base_page.get("kind") != "search":
                # No explicit cursor given: automatically fall back to the last search results page.
                if cursor < 0 and 0 <= self.last_search_cursor < len(self.pages):
                    fallback = self.pages[self.last_search_cursor]
                    if fallback.get("kind") == "search":
                        base_page = fallback
                        target_cursor = self.last_search_cursor
                    else:
                        return (
                            f"Cursor {target_cursor} is not a search results page. "
                            "Use id=-1 to reopen this page or pass a URL string."
                        )
                else:
                    return (
                        f"Cursor {target_cursor} is not a search results page. "
                        "Use id=-1 to reopen this page or pass a URL string."
                    )
            results = base_page.get("results", [])
            if not (0 <= result_id < len(results)):
                return f"Invalid result id: {result_id}"
            doc = results[result_id]
            cache_key = doc["url"] or f"{base_page.get('query', '')}::{result_id}"
            if cache_key in self.doc_page_cache:
                selected_page = self.pages[self.doc_page_cache[cache_key]]
            else:
                fetched_title = None
                fetched_lines = None
                if doc["url"]:
                    fetched_title, fetched_lines, fetched_404 = await self._fetch_page(doc["url"])
                    if fetched_404:
                        self.had_url_not_found_error = True
                if fetched_lines:
                    doc_lines = fetched_lines
                else:
                    doc_lines = [f"Title: {doc['title']}"]
                    if doc["url"]:
                        doc_lines.append(f"URL: {doc['url']}")
                    doc_lines.extend([line for line in doc["summary"].split("\n") if line])
                cursor_val = len(self.pages)
                selected_page = self._make_page(
                    cursor_val,
                    fetched_title or doc["title"],
                    doc_lines,
                    kind="document",
                    url=doc["url"],
                    source_cursor=target_cursor,
                    source_result_id=result_id,
                )
                self.pages.append(selected_page)
                self.doc_page_cache[cache_key] = cursor_val

        if selected_page is None:
            return "Failed to open page."

        self.current_cursor = int(selected_page["cursor"])
        return self._render_page(selected_page, loc=loc, num_lines=num_lines)

    async def find(self, pattern: str, *, url: str | None = None) -> str:
        pattern = str(pattern).strip()
        if not pattern:
            return "Error: find pattern is empty."

        if url:
            url = url.strip()
            if url in self.doc_page_cache:
                page = self.pages[self.doc_page_cache[url]]
            else:
                fetched_title, fetched_lines, fetched_404 = await self._fetch_page(url)
                if fetched_404:
                    self.had_url_not_found_error = True
                doc_lines = fetched_lines or [f"URL: {url}", "No content found."]
                cursor_val = len(self.pages)
                page = self._make_page(
                    cursor_val,
                    fetched_title or f"Opened URL - {url}",
                    doc_lines,
                    kind="document",
                    url=url,
                )
                self.pages.append(page)
                self.doc_page_cache[url] = cursor_val
            self.current_cursor = page["cursor"]
        else:
            if not self.pages:
                return "No page exists yet. Call browser.search first."
            if not (0 <= self.current_cursor < len(self.pages)):
                return "No current page."
            page = self.pages[self.current_cursor]

        return self._render_find_result(page, pattern)

    async def execute_tool_call(self, tool_name: str, tool_args: dict[str, Any] | None) -> str:
        args = tool_args or {}
        normalized_name = tool_name.lower() if isinstance(tool_name, str) else ""
        if normalized_name in ("browser.search", "search"):
            topn = self._to_int(args.get("topn", self.topk), self.topk)
            return await self.search(str(args.get("query", "")).strip(), topn=max(1, topn))
        if normalized_name in ("browser.open", "open"):
            # `url` is no longer accepted: closed corpus, ID-only.
            if args.get("url"):
                self.had_url_not_found_error = True
                return (
                    "ERROR: browser.open does not accept `url`. This is a closed corpus; "
                    "use `id=N` where N is a result index from the most recent browser.search results."
                )
            result = await self.open(
                id_value=args.get("id", -1),
                url=None,
                cursor=self._to_int(args.get("cursor", -1), -1),
                loc=self._to_int(args.get("loc", -1), -1),
                num_lines=self._to_int(args.get("num_lines", -1), -1),
            )
            if "is not a search results page" in result:
                self.had_navigation_error = True
            return result
        if normalized_name in ("browser.find", "find"):
            # `url` is no longer accepted: find operates on the current page.
            if args.get("url"):
                self.had_url_not_found_error = True
                return (
                    "ERROR: browser.find does not accept `url`. Call browser.open(id=N) first to load "
                    "a document, then call browser.find(pattern=...) which searches the current page."
                )
            return await self.find(str(args.get("pattern", "")), url=None)
        return (
            f"Unknown tool '{tool_name}'. Supported tools in this agent: "
            "browser.search, browser.open, browser.find."
        )
