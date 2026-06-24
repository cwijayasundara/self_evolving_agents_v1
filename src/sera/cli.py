# src/sera/cli.py
import argparse

from sera.backend import make_backend, make_mock_runner
from sera.config import load_settings
from sera.eval.evaluate import evaluate
from sera.eval.tasks import load_tasks, split
from sera.evolve.loop import self_harness_loop
from sera.harness.h0 import initial_harness
from sera.harness.registry import load_harness
from sera.model import make_fake_model, make_model
from sera.research.run import run_research
from sera.tools.search import make_tools


def _setup(args):
    settings = load_settings(mock=args.mock)
    backend = make_backend(settings)
    tools = make_tools(settings, backend)
    runner = make_mock_runner() if settings.mock else None
    # In mock mode the judge/proposer use a fake model that always passes reports.
    model = make_fake_model(['{"score": 0.9, "failure_tags": []}'] * 1000) if settings.mock else make_model(settings)
    return settings, tools, runner, model


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="sera")
    parser.add_argument("--mock", action="store_true", help="run fully offline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run"); p_run.add_argument("question"); p_run.add_argument("--harness")
    p_eval = sub.add_parser("eval"); p_eval.add_argument("--split", default="all"); p_eval.add_argument("--harness")
    p_eu = sub.add_parser("evolve"); p_eu.add_argument("--rounds", type=int, default=2); p_eu.add_argument("--proposals", type=int, default=3)

    # Allow --mock anywhere in argv (e.g. after subcommand)
    if argv is not None and "--mock" in argv:
        argv = ["--mock"] + [a for a in argv if a != "--mock"]
    args = parser.parse_args(argv)
    settings, tools, runner, model = _setup(args)
    harness = load_harness(args.harness) if getattr(args, "harness", None) else initial_harness()

    if args.cmd == "run":
        res = run_research("adhoc", args.question, harness, model=model, tools=tools,
                           cache_dir=settings.cache_dir, runner=runner)
        print(res.report)
        return 0

    if args.cmd == "eval":
        tasks = load_tasks(settings.data_dir)
        chosen = tasks if args.split == "all" else split(tasks, args.split)
        res = evaluate(harness, chosen, model=model, tools=tools, cache_dir=settings.cache_dir,
                       threshold=settings.pass_threshold, runner=runner)
        print(f"{res.passed}/{res.total} passed")
        return 0

    if args.cmd == "evolve":
        tasks = load_tasks(settings.data_dir)
        final = self_harness_loop(initial_harness(), split(tasks, "in"), split(tasks, "out"),
                                  model=model, tools=tools, cache_dir=settings.cache_dir,
                                  runs_dir=settings.runs_dir, threshold=settings.pass_threshold,
                                  rounds=args.rounds, k=args.proposals, runner=runner)
        print(f"Final harness: {final.harness_hash()} (lineage in {settings.runs_dir}/lineage)")
        return 0
    return 1
