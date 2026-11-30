"""Wikipedia Fact-Checking & Knowledge Grounding Tool.

Uses the Wikipedia REST API with connection pooling, TTL caching, disambiguation
handling, and explicit offline-mode enforcement.
"""

from __future__ import annotations

import re
import threading
import time
import urllib.parse
from collections import OrderedDict

_WIKIPEDIA_USER_AGENT = (
    "DhatriBot/1.0 (https://github.com/Hardik01001000-code/Project-Dhatri) httpx/0.28.1"
)
_CACHE_TTL_SEC = 1800.0
_MAX_CACHE_ENTRIES = 64

_CACHE_LOCK = threading.Lock()
_SUMMARY_CACHE: OrderedDict[str, tuple[float, str]] = OrderedDict()
_CLIENT_LOCK = threading.Lock()
_HTTP_CLIENT = None

WIKIPEDIA_TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "search_wikipedia",
        "description": (
            "Search Wikipedia for factual, verified information about any real-world person, "
            "celebrity, historical figure, place, movie, organization, or concept. "
            "Call this for real-world factual queries when online."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Canonical name or topic to look up "
                        "(e.g. 'Cillian Murphy', 'James Webb Space Telescope')."
                    ),
                }
            },
            "required": ["query"],
        },
    },
}


def _get_http_client():
    with _CLIENT_LOCK:
        if _HTTP_CLIENT is None:
            import httpx

            globals()["_HTTP_CLIENT"] = httpx.Client(
                timeout=8.0,
                headers={"User-Agent": _WIKIPEDIA_USER_AGENT},
                follow_redirects=True,
            )
        return _HTTP_CLIENT


def _cache_get(key: str) -> str | None:
    now = time.monotonic()
    with _CACHE_LOCK:
        entry = _SUMMARY_CACHE.get(key)
        if not entry:
            return None
        ts, val = entry
        if (now - ts) > _CACHE_TTL_SEC:
            _SUMMARY_CACHE.pop(key, None)
            return None
        _SUMMARY_CACHE.move_to_end(key)
        return val


def _cache_put(key: str, val: str) -> None:
    with _CACHE_LOCK:
        _SUMMARY_CACHE[key] = (time.monotonic(), val)
        _SUMMARY_CACHE.move_to_end(key)
        while len(_SUMMARY_CACHE) > _MAX_CACHE_ENTRIES:
            _SUMMARY_CACHE.popitem(last=False)


def _is_offline_mode(offline: bool | None) -> bool:
    if offline is not None:
        return bool(offline)
    try:
        from config_manager import config

        return bool(config.get("brain", "offline_mode", False))
    except Exception:
        return False


def clean_query_term(raw_query: str) -> str:
    """Strip conversational prefixes so lookups hit canonical Wikipedia titles."""
    cleaned = raw_query.strip()
    patterns = [
        r"^(who\s+(is|was|are|were)|what\s+(is|was|are|were)|which\s+(is|was|are|were))\s+",
        r"^(tell\s+me\s+about|can\s+you\s+tell\s+me\s+about|explain|describe)\s+",
        r"^(search\s+for|search\s+wikipedia\s+for|look\s+up|find\s+out\s+about)\s+",
        r"^(information\s+about|details\s+on|bio\s+of|biography\s+of)\s+",
    ]
    for pattern in patterns:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip(" ?.!\"'#")


def search_wikipedia(query: str, offline: bool | None = None) -> str:
    """Search Wikipedia and return a concise verified factual summary."""
    if not query or not query.strip():
        return "Error: Empty search query."

    query = query.strip()
    cleaned = clean_query_term(query)
    search_term = cleaned if cleaned else query
    cache_key = search_term.lower()

    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    if _is_offline_mode(offline):
        return (
            "Offline mode is enabled, so external Wikipedia lookup is disabled. "
            "Answer honestly if you are not certain of the exact facts."
        )

    print(f"[Brain Wikipedia] Query: '{query}' -> Normalized: '{search_term}'")

    summary, is_disambig = _fetch_page_summary(search_term)
    if summary:
        _cache_put(cache_key, summary)
        return summary

    if search_term != query and not is_disambig:
        summary, _ = _fetch_page_summary(query)
        if summary:
            _cache_put(cache_key, summary)
            return summary

    titles = _search_for_titles(search_term)
    for title in titles:
        summary, disambig = _fetch_page_summary(title)
        if summary and not disambig:
            _cache_put(cache_key, summary)
            return summary

    if search_term != query:
        for title in _search_for_titles(query):
            summary, disambig = _fetch_page_summary(title)
            if summary and not disambig:
                _cache_put(cache_key, summary)
                return summary

    if titles:
        return f"'{search_term}' may refer to multiple Wikipedia topics: {', '.join(titles)}."

    return f"No Wikipedia article found for '{search_term}'."


def _truncate_extract(extract: str, limit: int = 800) -> str:
    if len(extract) <= limit:
        return extract
    truncated = extract[:limit]
    last_period = truncated.rfind(".")
    if last_period > limit // 2:
        return truncated[: last_period + 1]
    return truncated + "..."


def _fetch_page_summary(title: str) -> tuple[str | None, bool]:
    """Fetch summary extract via REST API v1. Returns `(summary, is_disambiguation)`."""
    try:
        client = _get_http_client()
    except ImportError:
        return _fetch_page_summary_fallback(title), False

    encoded_title = urllib.parse.quote(title.replace(" ", "_"))
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded_title}"

    try:
        response = client.get(url)
        if response.status_code != 200:
            return None, False

        data = response.json()
        if data.get("type") == "disambiguation":
            return None, True

        extract = data.get("extract", "")
        if not extract:
            return None, False

        page_title = data.get("title", title)
        description = data.get("description", "")
        desc_line = f" ({description})" if description else ""
        return f"[Wikipedia: {page_title}{desc_line}]\n{_truncate_extract(extract)}", False
    except Exception as exc:
        print(f"[Brain Wikipedia] REST API error for '{title}': {exc}")
        return None, False


def _search_for_titles(query: str, limit: int = 3) -> list[str]:
    """Return top matching Wikipedia titles using MediaWiki Action API."""
    try:
        client = _get_http_client()
    except ImportError:
        return []

    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": limit,
        "format": "json",
    }
    try:
        response = client.get("https://en.wikipedia.org/w/api.php", params=params)
        if response.status_code == 200:
            results = response.json().get("query", {}).get("search", [])
            return [r["title"] for r in results if r.get("title")]
    except Exception as exc:
        print(f"[Brain Wikipedia] Search API error for '{query}': {exc}")
    return []


def _fetch_page_summary_fallback(title: str) -> str | None:
    try:
        import requests
    except ImportError:
        return None

    encoded_title = urllib.parse.quote(title.replace(" ", "_"))
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded_title}"
    try:
        response = requests.get(url, timeout=8.0, headers={"User-Agent": _WIKIPEDIA_USER_AGENT})
        if response.status_code == 200:
            data = response.json()
            extract = data.get("extract", "")
            if extract:
                page_title = data.get("title", title)
                return f"[Wikipedia: {page_title}]\n{_truncate_extract(extract)}"
    except Exception:
        return None
    return None
