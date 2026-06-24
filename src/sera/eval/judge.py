import json
from dataclasses import dataclass, field

FAILURE_TAGS = (
    "missing_citation", "shallow_coverage", "weak_source", "over_spawn",
    "duplicate_work", "unverified_claim", "off_topic",
)


@dataclass
class Judgment:
    score: float
    passed: bool
    failure_tags: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)


def build_judge_prompt(task, result) -> str:
    key_points = "\n".join(f"- {k}" for k in task.key_points)
    sources = "\n".join(result.trace.sources) or "(none recorded)"
    return f"""You are a strict research-quality judge. Score the report 0.0-1.0.

Question:
{task.question}

Expected key points (rubric):
{key_points}

Sources used by the agent:
{sources}

Report to evaluate:
{result.report}

Judge on: factual accuracy, citation accuracy, completeness vs key points,
source quality, and tool efficiency. Assign failure tags ONLY from this set:
{", ".join(FAILURE_TAGS)}.

Respond with ONLY a JSON object:
{{"score": <float 0-1>, "failure_tags": [<tags>], "evidence": {{<tag>: <reason>}}}}"""


def _extract_json_object(raw: str) -> str:
    start = raw.find("{")
    if start == -1:
        raise ValueError(f"no JSON object in judge output: {raw!r}")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(raw)):
        c = raw[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return raw[start : i + 1]
    raise ValueError(f"unbalanced JSON object in judge output: {raw!r}")


def parse_judgment(raw: str, *, threshold: float) -> Judgment:
    data = json.loads(_extract_json_object(raw))
    score = max(0.0, min(1.0, float(data.get("score", 0.0))))
    tags = [t for t in data.get("failure_tags", []) if t in FAILURE_TAGS]
    evidence = {k: v for k, v in (data.get("evidence", {}) or {}).items() if k in FAILURE_TAGS}
    return Judgment(score=score, passed=score >= threshold, failure_tags=tags, evidence=evidence)


def judge_report(task, result, *, model, threshold) -> Judgment:
    raw = model.invoke(build_judge_prompt(task, result)).content
    return parse_judgment(raw, threshold=threshold)
