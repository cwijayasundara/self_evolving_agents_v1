# src/sera/tools/search.py
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from langchain_core.tools import tool


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


class LiveBackend:
    def search(self, query: str, max_results: int) -> list[SearchResult]:
        from ddgs import DDGS
        try:
            with DDGS() as ddgs:
                rows = list(ddgs.text(query, max_results=max_results))
        except Exception:
            return []
        return [
            SearchResult(r.get("title", ""), r.get("href", ""), r.get("body", ""))
            for r in rows
        ]

    def fetch(self, url: str) -> str:
        import httpx
        from bs4 import BeautifulSoup

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36 "
                "sera-research-agent/0.1"
            )
        }
        try:
            resp = httpx.get(url, timeout=20.0, follow_redirects=True, headers=headers)
            resp.raise_for_status()
        except Exception as e:  # network/HTTP errors must not abort the agent run
            return f"[could not fetch {url}: {type(e).__name__}: {e}]"
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = " ".join(soup.get_text(separator=" ").split())
        return text[:8000]


class MockBackend:
    def __init__(self, corpus: dict):
        self.corpus = corpus

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        return list(self.corpus.get(query, []))[:max_results]

    def fetch(self, url: str) -> str:
        return self.corpus.get(url, "")


def _cache_path(cache_dir: Path, kind: str, key: str) -> Path:
    digest = hashlib.sha256(f"{kind}:{key}".encode()).hexdigest()[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{kind}-{digest}.json"


def web_search(query, *, max_results, cache_dir, backend) -> list[SearchResult]:
    path = _cache_path(cache_dir, "search", f"{query}|{max_results}")
    if path.exists():
        return [SearchResult(**r) for r in json.loads(path.read_text())]
    results = backend.search(query, max_results)
    path.write_text(json.dumps([asdict(r) for r in results]))
    return results


def fetch_page(url, *, cache_dir, backend) -> str:
    path = _cache_path(cache_dir, "fetch", url)
    if path.exists():
        return json.loads(path.read_text())["text"]
    text = backend.fetch(url)
    path.write_text(json.dumps({"text": text}))
    return text


def make_tools(settings, backend, *, max_results: int | None = None) -> list:
    cache_dir = settings.cache_dir
    result_limit = 8 if max_results is None else int(max_results)

    @tool
    def web_search_tool(query: str) -> str:
        """Search the web (DuckDuckGo). Returns titled results with URLs and snippets."""
        results = web_search(query, max_results=result_limit, cache_dir=cache_dir, backend=backend)
        return "\n\n".join(f"{r.title}\n{r.url}\n{r.snippet}" for r in results) or "No results."

    @tool
    def fetch_page_tool(url: str) -> str:
        """Fetch a URL and return its readable text (truncated)."""
        return fetch_page(url, cache_dir=cache_dir, backend=backend) or "Empty page."

    return [web_search_tool, fetch_page_tool]
