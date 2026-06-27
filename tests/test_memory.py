from sera.memory.store import MemoryStore
from sera.research.run import deepagents_runner
from sera.harness.h0 import initial_harness
from sera.model import make_fake_model


class _CapturingAgent:
    def __init__(self):
        self.content = None

    def invoke(self, state, config=None):
        self.content = state["messages"][0]["content"]
        return {"messages": [], "files": {"/report.md": {"content": "report"}}}


def test_add_pref_dedupes_and_persists(tmp_path):
    path = tmp_path / "memory.json"
    m = MemoryStore(path)
    m.add_pref("prefer primary sources")
    m.add_pref("prefer primary sources")   # duplicate ignored
    m.add_pref("always include dates")
    assert m.prefs() == ["prefer primary sources", "always include dates"]
    # persisted to disk and reloadable
    assert MemoryStore(path).prefs() == ["prefer primary sources", "always include dates"]


def test_recall_block_is_empty_when_no_memory(tmp_path):
    assert MemoryStore(tmp_path / "memory.json").recall_block() == ""


def test_recall_block_lists_prefs(tmp_path):
    m = MemoryStore(tmp_path / "memory.json")
    m.add_pref("prefer primary sources")
    block = m.recall_block()
    assert "prefer primary sources" in block
    assert "memory" in block.lower()   # labelled so the agent knows what it is


def test_missing_file_loads_empty(tmp_path):
    m = MemoryStore(tmp_path / "does_not_exist.json")
    assert m.prefs() == []
    assert m.recall_block() == ""


def test_runner_prepends_memory_context_but_keeps_question_pure(monkeypatch):
    agent = _CapturingAgent()
    monkeypatch.setattr("sera.harness.builder.build_research_agent",
                        lambda h, *, model, tools: agent)
    ctx = "Context from memory (user preferences to honor):\n- prefer primary sources"
    res = deepagents_runner("What is X?", initial_harness(), make_fake_model([]), [],
                            context=ctx)
    assert "prefer primary sources" in agent.content   # memory injected into the run
    assert "What is X?" in agent.content                # original question still present
    assert res.report == "report"


def test_runner_without_context_sends_bare_question(monkeypatch):
    agent = _CapturingAgent()
    monkeypatch.setattr("sera.harness.builder.build_research_agent",
                        lambda h, *, model, tools: agent)
    deepagents_runner("What is X?", initial_harness(), make_fake_model([]), [])
    assert agent.content == "What is X?"
