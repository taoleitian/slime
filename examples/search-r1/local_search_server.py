"""
Local Search Server for Search-R1

This module provides a local search engine interface that mimics the google_search_server.py API.
It sends requests to a local retrieval server (e.g., running retrieval_server.py from Search-R1)
and formats the results to match the expected output format.

Usage:
    In your generate_with_search.py, replace:
        from google_search_server import google_search
    with:
        from local_search_server import local_search as google_search

    And update SEARCH_R1_CONFIGS:
        SEARCH_R1_CONFIGS = {
            "search_url": "http://127.0.0.1:8000/",  # URL of local retrieval server
            "topk": 3,
            ...
        }
"""

import aiohttp
from urllib.parse import urlsplit


def _candidate_search_urls(search_url: str) -> list[str]:
    """Build candidate POST endpoints from user-provided retrieval URL."""
    base = search_url.strip()
    if not base:
        return []

    normalized = base.rstrip("/")
    parsed = urlsplit(base)
    is_root_url = parsed.scheme in {"http", "https"} and (parsed.path in {"", "/"})

    # Keep user-provided endpoint first only when it is not root.
    candidates = [] if is_root_url else [base]

    if not normalized.endswith("/search"):
        candidates.append(normalized + "/search")

    # De-duplicate while preserving order.
    seen = set()
    deduped = []
    for u in candidates:
        if u not in seen:
            deduped.append(u)
            seen.add(u)
    return deduped


async def local_search(
    search_url: str,
    query: str,
    top_k: int = 5,
    timeout: int = 60,
    proxy: str | None = None,
) -> list[dict]:
    """
    Call local search engine server and format results to match google_search_server.py output.

    This function provides the same interface as google_search() from google_search_server.py,
    making it a drop-in replacement. The only difference is that instead of using an API key,
    it uses a search_url parameter.

    Args:
        search_url: URL of the local retrieval server (e.g., "http://127.0.0.1:8000/search")
        query: Search query string
        top_k: Number of results to retrieve
        timeout: Request timeout in seconds (default: 60)
        proxy: Proxy URL if needed (not used for local retrieval, kept for API compatibility)

    Returns:
        List of dictionaries with format: [{"document": {"contents": '"<title>"\n<text>'}}]
        This matches the output format of google_search() from google_search_server.py
    """
    # Prepare request payload for local search server.
    # For OpenResearcher Tevatron backend (start_search_service.sh), we call /search with:
    #   {"query": query, "topn": top_k}
    payload = {
        "query": query,
        "topn": top_k,
    }

    # Send async request to local retrieval server
    timeout_obj = aiohttp.ClientTimeout(total=timeout)
    session_kwargs = {}
    # Note: proxy parameter is kept for API compatibility but typically not needed for local server
    if proxy:
        session_kwargs["proxy"] = proxy

    result = None
    last_error = None
    candidate_urls = _candidate_search_urls(search_url)
    try:
        async with aiohttp.ClientSession(**session_kwargs) as session:
            for candidate_url in candidate_urls:
                try:
                    async with session.post(
                        candidate_url, json=payload, timeout=timeout_obj
                    ) as resp:
                        resp.raise_for_status()
                        result = await resp.json()
                        break
                except Exception as e:
                    last_error = e
                    continue
    except Exception as e:
        last_error = e

    if result is None:
        print(f"Error calling local search engine at {search_url}: {last_error}")
        return []

    # Normalize different backend response formats into google_search-style output
    contexts: list[dict] = []

    if isinstance(result, dict) and "result" in result:
        # Legacy retrieval_server.py format:
        # {"result": [[{"document": {"id": "...", "contents": '"Title"\\nText...'}}]]}
        retrieval_results = result.get("result", [[]])[0]
        for item in retrieval_results:
            if not isinstance(item, dict):
                continue
            # Prefer nested document.contents if present
            doc = item.get("document") if "document" in item else item
            if isinstance(doc, dict):
                content = doc.get("contents", "")
            else:
                content = ""

            if content:
                contexts.append({"document": {"contents": content}})
            else:
                contexts.append({"document": {"contents": '"No title."\nNo snippet available.'}})

    elif isinstance(result, dict) and "results" in result:
        # OpenResearcher Tevatron /search format:
        # {"results": [{"title": "...", "summary": "...", "url": "..."}]}
        for item in result.get("results", []):
            if not isinstance(item, dict):
                continue
            title = item.get("title") or "No title."
            summary = item.get("summary") or ""
            url = item.get("url") or ""

            text_parts = [p for p in [summary, url] if p]
            text = "\n".join(text_parts) if text_parts else "No snippet available."
            contents = f"\"{title}\"\n{text}"
            contexts.append({"document": {"contents": contents}})

    # If no results found or unsupported format, contexts stays empty
    return contexts
