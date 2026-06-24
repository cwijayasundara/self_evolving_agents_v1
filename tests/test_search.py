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

def test_live_fetch_returns_string_on_http_error(monkeypatch):
    import httpx
    from sera.tools.search import LiveBackend
    def boom(*a, **k):
        raise httpx.HTTPStatusError("403", request=None, response=None)
    monkeypatch.setattr(httpx, "get", boom)
    out = LiveBackend().fetch("https://en.wikipedia.org/wiki/X")
    assert isinstance(out, str)
    assert "could not fetch" in out.lower()

def test_live_fetch_sends_user_agent_and_extracts_text(monkeypatch):
    import httpx
    from sera.tools.search import LiveBackend
    captured = {}
    class Resp:
        text = "<html><body><script>x</script>Hello World</body></html>"
        def raise_for_status(self): pass
    def fake_get(url, **kwargs):
        captured.update(kwargs)
        return Resp()
    monkeypatch.setattr(httpx, "get", fake_get)
    out = LiveBackend().fetch("https://example.com")
    assert "User-Agent" in captured["headers"]
    assert "Hello World" in out
    assert "x" not in out.split()  # script stripped

def test_live_search_returns_empty_on_provider_error(monkeypatch):
    import ddgs
    from sera.tools.search import LiveBackend, SearchResult
    class BoomDDGS:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def text(self, *a, **k): raise RuntimeError("rate limited")
    monkeypatch.setattr(ddgs, "DDGS", BoomDDGS)
    out = LiveBackend().search("anything", max_results=5)
    assert out == []
