# tests/test_search.py
from pathlib import Path
from sera.tools.search import web_search, fetch_page, MockBackend, SearchResult

CORPUS = {
    "python gil": [SearchResult("GIL", "https://ex.com/gil", "the global lock")],
    "https://ex.com/gil": "The GIL is a mutex protecting Python objects.",
}

def test_mock_search_returns_results(tmp_path: Path):
    be = MockBackend(CORPUS)
    out = web_search("python gil", max_results=5, cache_dir=tmp_path, backend=be)
    assert out[0].url == "https://ex.com/gil"

def test_fetch_is_cached(tmp_path: Path):
    be = MockBackend(CORPUS)
    first = fetch_page("https://ex.com/gil", cache_dir=tmp_path, backend=be)
    be.corpus["https://ex.com/gil"] = "CHANGED"  # cache should shadow this
    second = fetch_page("https://ex.com/gil", cache_dir=tmp_path, backend=be)
    assert first == second == "The GIL is a mutex protecting Python objects."
