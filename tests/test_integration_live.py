# tests/test_integration_live.py
import os
import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("OPENROUTER_API_KEY") or os.environ.get("SERA_LIVE") != "1",
    reason="set OPENROUTER_API_KEY and SERA_LIVE=1 to run the live smoke test",
)

def test_live_single_research_run():
    from sera.config import load_settings
    from sera.backend import make_backend
    from sera.tools.search import make_tools
    from sera.model import make_model
    from sera.research.run import run_research
    from sera.harness.h0 import initial_harness

    settings = load_settings(mock=False)
    backend = make_backend(settings)
    tools = make_tools(settings, backend)
    model = make_model(settings)
    res = run_research("live1", "What is the Python GIL?", initial_harness(),
                       model=model, tools=tools, cache_dir=settings.cache_dir)
    assert res.report.strip()
    assert isinstance(res.report, str)
