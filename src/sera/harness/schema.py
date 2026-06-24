import hashlib
import json
from dataclasses import asdict, dataclass, fields

SURFACES = (
    "lead_system_prompt",
    "subagent_system_prompt",
    "delegation_instruction",
    "complexity_scaling_rules",
    "search_strategy_instruction",
    "verification_citation_instruction",
    "failure_recovery_instruction",
)


@dataclass(frozen=True)
class Harness:
    lead_system_prompt: str
    subagent_system_prompt: str
    delegation_instruction: str
    complexity_scaling_rules: str
    search_strategy_instruction: str
    verification_citation_instruction: str
    failure_recovery_instruction: str
    runtime_policy: dict

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Harness":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def harness_hash(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]
