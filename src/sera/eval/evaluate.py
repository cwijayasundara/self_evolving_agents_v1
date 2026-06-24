# src/sera/eval/evaluate.py
from dataclasses import dataclass

from sera.eval.judge import judge_report
from sera.research.run import run_research


@dataclass
class TraceRecord:
    task: object
    result: object
    judgment: object


@dataclass
class SplitResult:
    records: list
    passed: int
    total: int


def evaluate(harness, tasks, *, model, tools, cache_dir, threshold, runner=None) -> SplitResult:
    records = []
    for task in tasks:
        result = run_research(task.id, task.question, harness, model=model, tools=tools,
                              cache_dir=cache_dir, runner=runner)
        judgment = judge_report(task, result, model=model, threshold=threshold)
        records.append(TraceRecord(task=task, result=result, judgment=judgment))
    passed = sum(1 for r in records if r.judgment.passed)
    return SplitResult(records=records, passed=passed, total=len(records))
