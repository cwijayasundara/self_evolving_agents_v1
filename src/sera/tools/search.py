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

        with DDGS() as ddgs:
            rows = ddgs.text(query, max_results=max_results)
        return [
            SearchResult(r.get("title", ""), r.get("href", ""), r.get("body", ""))
            for r in rows
        ]

    def fetch(self, url: str) -> str:
        import httpx
        from bs4 import BeautifulSoup

        resp = httpx.get(url, timeout=20.0, follow_redirects=True)
        resp.raise_for_status()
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


def make_tools(settings, backend) -> list:
    cache_dir = settings.cache_dir
    max_results = 8

    @tool
    def web_search_tool(query: str) -> str:
        """Search the web (DuckDuckGo). Returns titled results with URLs and snippets."""
        results = web_search(query, max_results=max_results, cache_dir=cache_dir, backend=backend)
        return "\n\n".join(f"{r.title}\n{r.url}\n{r.snippet}" for r in results) or "No results."

    @tool
    def fetch_page_tool(url: str) -> str:
        """Fetch a URL and return its readable text (truncated)."""
        return fetch_page(url, cache_dir=cache_dir, backend=backend) or "Empty page."

    return [web_search_tool, fetch_page_tool]
