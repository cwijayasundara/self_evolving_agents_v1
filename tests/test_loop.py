# tests/test_loop.py
from sera.evolve.loop import self_harness_loop
from sera.eval.tasks import Task
from sera.research.run import RunResult, Trace
from sera.harness.h0 import initial_harness
from sera.harness.schema import Harness
from sera.model import make_fake_model

IN = [Task("a", "Qa", ("k",), "in"), Task("b", "Qb", ("k",), "in")]
OUT = [Task("c", "Qc", ("k",), "out")]

def make_runner():
    # Reports differ once the search_strategy surface is edited, so the edited
    # harness can score better and be accepted.
    def runner(question, harness, model, tools):
        quality = "GOOD" if harness.search_strategy_instruction != initial_harness().search_strategy_instruction else "BAD"
        return RunResult(f"{quality} report for {question}", Trace(1, 3, [], [], {}))
    return runner

def test_loop_accepts_improving_edit_and_returns_final(tmp_path):
    # Judge: BAD reports score 0.4, GOOD reports score 0.9. Proposer edits search strategy.
    def fake_model_factory():
        # judge calls interleave with proposer calls; use a callable fake.
        pass
    # Scripted responses: round 0 baseline eval (a,b in; c out) = 3 judge calls (all BAD ->0.4),
    # 1 proposer call -> edit search_strategy, candidate eval 3 judge calls (GOOD->0.9).
    judge_bad = '{"score": 0.4, "failure_tags": ["shallow_coverage"]}'
    judge_good = '{"score": 0.9, "failure_tags": []}'
    proposer = '{"surface": "search_strategy_instruction", "new_value": "Search broadly then narrow.", "audit": {}}'
    responses = [judge_bad, judge_bad, judge_bad,        # baseline in(a,b)+out(c)
                 proposer,                               # propose
                 judge_good, judge_good, judge_good]     # candidate in(a,b)+out(c)
    model = make_fake_model(responses)
    final = self_harness_loop(initial_harness(), IN, OUT, model=model, tools=[],
                              cache_dir=tmp_path / "c", runs_dir=tmp_path / "r",
                              threshold=0.7, rounds=1, k=1, runner=make_runner())
    assert isinstance(final, Harness)
    assert final.search_strategy_instruction == "Search broadly then narrow."
    assert (tmp_path / "r" / "lineage" / "h0.json").exists()
    assert (tmp_path / "r" / "lineage" / "h1.json").exists()
