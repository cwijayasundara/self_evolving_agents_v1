from sera.harness.builder import compose_lead_prompt, build_subagent_def
from sera.harness.h0 import initial_harness


def test_lead_prompt_includes_all_surfaces():
    h = initial_harness()
    prompt = compose_lead_prompt(h)
    assert h.lead_system_prompt in prompt
    assert h.delegation_instruction in prompt
    assert h.complexity_scaling_rules in prompt
    assert "max_subagents" in prompt or str(h.runtime_policy["max_subagents"]) in prompt
    assert h.verification_citation_instruction in prompt
    assert h.failure_recovery_instruction in prompt


def test_subagent_def_schema():
    h = initial_harness()
    sa = build_subagent_def(h, tools=[])
    assert sa["name"] == "researcher"
    assert set(["name", "description", "system_prompt", "tools"]).issubset(sa)
    assert h.subagent_system_prompt in sa["system_prompt"]
    assert h.failure_recovery_instruction in sa["system_prompt"]
    assert h.search_strategy_instruction in sa["system_prompt"]
