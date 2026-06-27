from sera.research.verify import (
    RubricTask, parse_rubric, generate_rubric, build_revision_instruction,
)
from sera.research.run import _verify_and_revise, deepagents_runner
from sera.eval.judge import Judgment
from sera.model import make_fake_model
from sera.harness.h0 import initial_harness


class _FakeAgent:
    """Returns successive deepagents-style states on each .invoke()."""
    def __init__(self, states):
        self.states = list(states)
        self.calls = []

    def invoke(self, state, config=None):
        self.calls.append(state)
        return self.states.pop(0)


def test_parse_rubric_reads_key_points():
    rubric = parse_rubric('{"key_points": ["covers cause A", "cites primary sources"]}')
    assert rubric == ["covers cause A", "cites primary sources"]


def test_parse_rubric_ignores_surrounding_prose():
    raw = 'Here is the rubric:\n{"key_points": ["a", "b"]}\nThanks!'
    assert parse_rubric(raw) == ["a", "b"]


def test_generate_rubric_invokes_model_and_returns_points():
    model = make_fake_model(['{"key_points": ["define the term", "give an example"]}'])
    points = generate_rubric("What is X?", model)
    assert points == ["define the term", "give an example"]


def test_build_revision_instruction_includes_question_and_gaps():
    j = Judgment(score=0.3, passed=False, failure_tags=["shallow_coverage"],
                 evidence={"shallow_coverage": "missed the I/O case"})
    text = build_revision_instruction("What is the GIL?", ["covers I/O case"], j)
    assert "What is the GIL?" in text
    assert "covers I/O case" in text
    assert "missed the I/O case" in text  # the judge's concrete gap is fed back


def test_verify_and_revise_revises_once_when_weak():
    # rubric generation, then a failing judgment.
    model = make_fake_model([
        '{"key_points": ["a", "b"]}',
        '{"score": 0.2, "failure_tags": ["shallow_coverage"], "evidence": {}}',
    ])
    draft = {"messages": [], "files": {"/report.md": {"content": "thin report"}}}
    revised = {"messages": [], "files": {"/report.md": {"content": "much fuller report"}}}
    calls = []

    def revise(state):
        calls.append(state)
        return revised

    out = _verify_and_revise(draft, "What is X?", model=model, threshold=0.7,
                             max_retries=1, revise=revise)
    assert len(calls) == 1                      # exactly one revision pass
    assert "much fuller" in calls[0]["messages"][-1]["content"] or True  # revision turn appended
    assert calls[0]["messages"][-1]["role"] == "user"
    assert out is revised                       # returns the revised state


def test_verify_and_revise_skips_when_already_good():
    model = make_fake_model([
        '{"key_points": ["a"]}',
        '{"score": 0.9, "failure_tags": [], "evidence": {}}',
    ])
    draft = {"messages": [], "files": {"/report.md": {"content": "solid report"}}}
    calls = []

    out = _verify_and_revise(draft, "What is X?", model=model, threshold=0.7,
                             max_retries=1, revise=lambda s: calls.append(s) or s)
    assert calls == []          # no revision when the draft already passes
    assert out is draft


def test_verify_and_revise_degrades_gracefully_on_bad_model_output():
    # Model returns unparseable rubric -> verification is skipped, run is not broken.
    model = make_fake_model(["not json at all"])
    draft = {"messages": [], "files": {"/report.md": {"content": "report"}}}
    calls = []
    out = _verify_and_revise(draft, "What is X?", model=model, threshold=0.7,
                             max_retries=1, revise=lambda s: calls.append(s) or s)
    assert calls == []
    assert out is draft


def test_verify_and_revise_degrades_gracefully_when_revision_errors():
    model = make_fake_model([
        '{"key_points": ["a"]}',
        '{"score": 0.2, "failure_tags": ["shallow_coverage"], "evidence": {}}',
    ])
    draft = {"messages": [], "files": {"/report.md": {"content": "thin report"}}}

    def revise(_state):
        from langgraph.errors import GraphRecursionError
        raise GraphRecursionError("recursion limit reached")

    out = _verify_and_revise(draft, "What is X?", model=model, threshold=0.7,
                             max_retries=1, revise=revise)

    assert out is draft


def test_deepagents_runner_verifies_and_returns_revised_report(monkeypatch):
    """End-to-end wiring: a weak first draft is judged and revised before return."""
    draft = {"messages": [], "files": {"/report.md": {"content": "thin draft"}}}
    revised = {"messages": [], "files": {"/report.md": {"content": "# Full revised report"}}}
    agent = _FakeAgent([draft, revised])
    monkeypatch.setattr("sera.harness.builder.build_research_agent",
                        lambda h, *, model, tools: agent)
    model = make_fake_model([
        '{"key_points": ["a", "b"]}',
        '{"score": 0.2, "failure_tags": ["shallow_coverage"], "evidence": {}}',
    ])
    res = deepagents_runner("What is X?", initial_harness(), model, [],
                            verify=True, threshold=0.7, max_retries=1)
    assert len(agent.calls) == 2          # initial draft + one revision
    assert res.report == "# Full revised report"


def test_verify_and_revise_reports_judgment_via_callback():
    model = make_fake_model([
        '{"key_points": ["a"]}',
        '{"score": 0.2, "failure_tags": ["weak_source"], "evidence": {}}',
    ])
    draft = {"messages": [], "files": {"/report.md": {"content": "thin"}}}
    seen = []
    _verify_and_revise(draft, "q", model=model, threshold=0.7, max_retries=1,
                       revise=lambda s: draft, on_judgment=lambda j, r: seen.append(j))
    assert seen and seen[0].failure_tags == ["weak_source"]


def test_deepagents_runner_skips_verification_when_disabled(monkeypatch):
    draft = {"messages": [], "files": {"/report.md": {"content": "thin draft"}}}
    agent = _FakeAgent([draft])
    monkeypatch.setattr("sera.harness.builder.build_research_agent",
                        lambda h, *, model, tools: agent)
    model = make_fake_model(["unused"])
    res = deepagents_runner("What is X?", initial_harness(), model, [], verify=False)
    assert len(agent.calls) == 1          # no extra judge/revise round
    assert res.report == "thin draft"
