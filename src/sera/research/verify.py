"""Runtime self-verification: grade a report against a self-generated rubric and,
if it falls short, ask the agent to revise once. This improves the single answer
in front of the user (Reflexion-style, ephemeral) and is distinct from the
held-out-gated harness evolution in `evolve/` which changes future behavior."""
import json
from dataclasses import dataclass

from sera.jsonx import extract_json_object


@dataclass(frozen=True)
class RubricTask:
    """Minimal task shape the judge needs: a question and its rubric key points."""
    question: str
    key_points: tuple


def build_rubric_prompt(question: str) -> str:
    return f"""You are setting the evaluation rubric for a research report, BEFORE it is written.
List the 3-6 most important things a strong answer to this question MUST cover
(key facts, sub-questions, or claims a reader would expect, each verifiable).

Question:
{question}

Respond with ONLY a JSON object:
{{"key_points": ["<point>", "<point>", ...]}}"""


def parse_rubric(raw: str) -> list:
    data = json.loads(extract_json_object(raw))
    points = data.get("key_points", [])
    return [str(p) for p in points if str(p).strip()]


def generate_rubric(question: str, model) -> list:
    raw = model.invoke(build_rubric_prompt(question)).content
    return parse_rubric(raw)


def build_revision_instruction(question, key_points, judgment) -> str:
    points = "\n".join(f"- {k}" for k in key_points) or "- (none generated)"
    gaps = "\n".join(f"- {tag}: {reason}" for tag, reason in judgment.evidence.items()) \
        or "\n".join(f"- {tag}" for tag in judgment.failure_tags) or "- coverage was judged insufficient"
    return f"""Your previous report scored {judgment.score:.2f} and did not meet the quality bar.

Original question:
{question}

The report must cover these key points:
{points}

Identified gaps to fix:
{gaps}

Research further as needed to close these gaps, then rewrite `report.md` so it fully
addresses the question with accurate citations. Return the improved report."""
