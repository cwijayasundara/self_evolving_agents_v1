# src/sera/cli.py
import argparse
import hashlib
import sys

from sera.backend import make_backend, make_mock_runner
from sera.config import load_settings
from sera.eval.evaluate import evaluate
from sera.eval.tasks import load_tasks, split
from sera.evolve.loop import self_harness_loop
from sera.harness.h0 import initial_harness
from sera.harness.registry import load_harness
from sera.memory.store import MemoryStore
from sera.model import make_fake_model, make_model
from sera.research.run import run_research
from sera.tools.search import make_tools


def _setup(args):
    settings = load_settings(mock=args.mock)
    backend = make_backend(settings)
    tools = make_tools(settings, backend)
    runner = make_mock_runner() if settings.mock else None
    # In mock mode the judge/proposer use a fake model that always passes reports.
    model = make_fake_model(['{"score": 0.9, "failure_tags": []}']) if settings.mock else make_model(settings)
    return settings, tools, runner, model


def main(argv=None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--mock", action="store_true", help="run fully offline")

    parser = argparse.ArgumentParser(prog="sera")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", parents=[common])
    p_run.add_argument("question")
    p_run.add_argument("--harness")
    p_run.add_argument("--quiet", action="store_true",
                       help="suppress live progress (stderr); only print the final report")
    p_run.add_argument("--no-verify", action="store_true",
                       help="skip the runtime self-check + one-pass revision (faster, cheaper)")

    p_eval = sub.add_parser("eval", parents=[common])
    p_eval.add_argument("--split", default="all")
    p_eval.add_argument("--harness")

    p_eu = sub.add_parser("evolve", parents=[common])
    p_eu.add_argument("--rounds", type=int, default=2)
    p_eu.add_argument("--proposals", type=int, default=3)

    p_rem = sub.add_parser("remember", parents=[common],
                           help="save a preference/note the agent reads on every run")
    p_rem.add_argument("note")

    args = parser.parse_args(argv)

    # `remember` only touches the memory file — no model/backend (so it needs no API key).
    if args.cmd == "remember":
        settings = load_settings(mock=args.mock)
        MemoryStore(settings.memory_path).add_pref(args.note)
        print(f"remembered: {args.note}")
        return 0

    settings, tools, runner, model = _setup(args)
    harness = load_harness(args.harness) if getattr(args, "harness", None) else initial_harness()

    if args.cmd == "run":
        question_id = "q" + hashlib.sha256(args.question.encode()).hexdigest()[:16]
        progress = None if args.quiet else (lambda msg: print(msg, file=sys.stderr, flush=True))
        res = run_research(question_id, args.question, harness, model=model, tools=tools,
                           cache_dir=settings.cache_dir, runner=runner, progress=progress,
                           verify=not args.no_verify, threshold=settings.pass_threshold,
                           memory=MemoryStore(settings.memory_path), runs_dir=settings.runs_dir)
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
        from sera.evolve.runtime import load_runtime_records
        tasks = load_tasks(settings.data_dir)
        extra = load_runtime_records(settings.runs_dir)  # real `sera run` failures, if any
        if extra:
            print(f"mining {len(extra)} runtime failure record(s) alongside held-in tasks",
                  file=sys.stderr)
        final = self_harness_loop(initial_harness(), split(tasks, "in"), split(tasks, "out"),
                                  model=model, tools=tools, cache_dir=settings.cache_dir,
                                  runs_dir=settings.runs_dir, threshold=settings.pass_threshold,
                                  rounds=args.rounds, k=args.proposals, runner=runner,
                                  extra_records=extra)
        print(f"Final harness: {final.harness_hash()} (lineage in {settings.runs_dir}/lineage)")
        return 0
    return 1
