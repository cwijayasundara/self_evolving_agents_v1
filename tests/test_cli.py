# tests/test_cli.py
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
