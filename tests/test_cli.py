# tests/test_cli.py
import app
import sera.cli as cli
from sera.cli import main


def test_eval_mock_runs_and_returns_zero(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path.parent if False else ".")  # run from repo root
    rc = main(["eval", "--split", "in", "--mock"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "passed" in out.lower()

def test_run_mock_prints_report(capsys):
    rc = main(["run", "What is the Python GIL?", "--mock"])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.strip()


def test_run_distinct_questions_do_not_collide(capsys):
    main(["run", "What is quantum entanglement physics?", "--mock"])
    out1 = capsys.readouterr().out
    main(["run", "How does photosynthesis convert light?", "--mock"])
    out2 = capsys.readouterr().out
    assert "quantum entanglement physics" in out1
    assert "photosynthesis convert light" in out2
    assert out1 != out2


def test_run_and_evolve_mock_runs_question_then_gated_loop(capsys):
    rc = main(["run-and-evolve", "What is the Python GIL?", "--mock",
               "--rounds", "1", "--proposals", "1", "--quiet"])
    captured = capsys.readouterr()

    assert rc == 0
    assert "Question: What is the Python GIL?" in captured.out
    assert "Final harness:" in captured.out


def test_run_and_evolve_defaults_to_no_research_timeout(monkeypatch):
    seen = {}

    def fake_run_research(*args, **kwargs):
        seen["timeout_seconds"] = kwargs["timeout_seconds"]
        from sera.research.run import RunResult, Trace
        return RunResult(report="report", trace=Trace())

    monkeypatch.setattr(cli, "run_research", fake_run_research)
    monkeypatch.setattr(cli, "_evolve_harness", lambda *args, **kwargs: None)

    rc = main(["run-and-evolve", "What is SpaceX doing?", "--mock", "--quiet"])

    assert rc == 0
    assert seen["timeout_seconds"] is None


def test_run_and_evolve_honors_explicit_research_timeout(monkeypatch):
    seen = {}

    def fake_run_research(*args, **kwargs):
        seen["timeout_seconds"] = kwargs["timeout_seconds"]
        from sera.research.run import RunResult, Trace
        return RunResult(report="report", trace=Trace())

    monkeypatch.setattr(cli, "run_research", fake_run_research)
    monkeypatch.setattr(cli, "_evolve_harness", lambda *args, **kwargs: None)

    rc = main([
        "run-and-evolve", "What is SpaceX doing?", "--mock", "--quiet",
        "--timeout-seconds", "300",
    ])

    assert rc == 0
    assert seen["timeout_seconds"] == 300.0


def test_app_py_exposes_python_file_entrypoint(capsys):
    rc = app.run(["eval", "--split", "in", "--mock"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "passed" in out.lower()
