from collections import defaultdict
from dataclasses import dataclass, field


def failure_signature(record):
    if record.judgment.passed or not record.judgment.failure_tags:
        return None
    primary = record.judgment.failure_tags[0]
    causal = "agent" if record.result.trace.tool_calls > 0 else "setup"
    return (primary, causal, primary)


@dataclass
class Cluster:
    signature: tuple
    support: int
    mechanism: str
    examples: list = field(default_factory=list)


def build_evidence_bundle(records) -> list[Cluster]:
    groups = defaultdict(list)
    for r in records:
        sig = failure_signature(r)
        if sig is not None:
            groups[sig].append(r.task.id)
    clusters = [
        Cluster(signature=sig, support=len(ids), mechanism=sig[2], examples=ids)
        for sig, ids in groups.items()
    ]
    clusters.sort(key=lambda c: c.support, reverse=True)
    return clusters
