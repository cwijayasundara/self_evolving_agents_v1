import json
import re
from dataclasses import dataclass, field, replace

from sera.harness.schema import SURFACES


@dataclass
class HarnessEdit:
    surface: str
    new_value: str
    audit: dict = field(default_factory=dict)


def apply_edit(harness, edit) -> object:
    if edit.surface not in SURFACES:
        raise ValueError(f"unknown surface: {edit.surface}")
    return replace(harness, **{edit.surface: edit.new_value})


def parse_edit(raw: str) -> HarnessEdit:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in proposer output: {raw!r}")
    data = json.loads(match.group(0))
    surface = data.get("surface")
    if surface not in SURFACES:
        raise ValueError(f"unknown or missing surface: {surface}")
    return HarnessEdit(surface=surface, new_value=str(data.get("new_value", "")),
                       audit=data.get("audit", {}) or {})


def build_proposer_prompt(harness, bundle, *, avoid) -> str:
    top = bundle[0] if bundle else None
    mech = top.mechanism if top else "general"
    patterns = "\n".join(f"- {c.mechanism} (support {c.support}, tasks {c.examples})" for c in bundle) or "- none"
    editable = "\n".join(f"- {s}: {getattr(harness, s)!r}" for s in SURFACES)
    avoided = ", ".join(avoid) or "(none)"
    return f"""You are improving your OWN research-agent harness. Propose ONE minimal edit
to ONE editable surface that addresses the dominant failure mechanism: {mech}.

Observed failure patterns (clustered, evaluator-grounded):
{patterns}

Editable surfaces (current values):
{editable}

Constraints:
- Edit exactly ONE surface. Keep it minimal and targeted; do not rewrite everything.
- Do not propose edits to these already-tried surfaces this round: {avoided}.
- Preserve unrelated behavior.

Respond with ONLY a JSON object:
{{"surface": "<one of the surface names>", "new_value": "<full replacement text>",
  "audit": {{"target": "{mech}", "expected_effect": "...", "risks": "..."}}}}"""


def parallel_propose(harness, bundle, *, model, k) -> list:
    edits, seen, avoid = [], set(), []
    for _ in range(k):
        raw = model.invoke(build_proposer_prompt(harness, bundle, avoid=avoid)).content
        try:
            edit = parse_edit(raw)
        except ValueError:
            continue
        if edit.surface in seen:
            continue
        seen.add(edit.surface)
        avoid.append(edit.surface)
        edits.append(edit)
    return edits
