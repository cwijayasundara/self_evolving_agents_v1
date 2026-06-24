from sera.harness.schema import Harness


def compose_lead_prompt(h: Harness) -> str:
    rp = h.runtime_policy
    return "\n\n".join([
        h.lead_system_prompt,
        f"## Delegation\n{h.delegation_instruction}",
        f"## Complexity scaling\n{h.complexity_scaling_rules}",
        f"## Verification & citations\n{h.verification_citation_instruction}",
        f"## Failure recovery\n{h.failure_recovery_instruction}",
        f"## Limits\nUse at most {rp['max_subagents']} subagents (max_subagents). "
        f"Delegate via the `task` tool to the `researcher` subagent. "
        f"Write the final report to `report.md`.",
    ])


def compose_subagent_prompt(h: Harness) -> str:
    rp = h.runtime_policy
    return "\n\n".join([
        h.subagent_system_prompt,
        f"## Search strategy\n{h.search_strategy_instruction}",
        f"## Verification & citations\n{h.verification_citation_instruction}",
        f"## Failure recovery\n{h.failure_recovery_instruction}",
        f"## Limits\nUse at most {rp['tool_calls_per_subagent']} tool calls. "
        f"Write findings to a file and return a concise summary with source URLs.",
    ])


def build_subagent_def(h: Harness, tools: list) -> dict:
    return {
        "name": "researcher",
        "description": "Researches one sub-question via web search and reports findings.",
        "system_prompt": compose_subagent_prompt(h),
        "tools": tools,
    }


def build_research_agent(h: Harness, *, model, tools):
    from deepagents import create_deep_agent

    subagent = build_subagent_def(h, tools)
    return create_deep_agent(
        model,
        tools,
        system_prompt=compose_lead_prompt(h),
        subagents=[subagent],
    )
