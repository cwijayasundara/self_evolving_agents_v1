# src/sera/harness/h0.py
from sera.harness.schema import Harness


def initial_harness() -> Harness:
    """Deliberately minimal starting harness (the Self-Harness h0)."""
    return Harness(
        lead_system_prompt=(
            "You are the lead research agent. Plan, then delegate research to "
            "subagents using the task tool, then write a final report."
        ),
        subagent_system_prompt=(
            "You are a research subagent. Use web_search and fetch_page to gather "
            "information, then report concise findings with source URLs."
        ),
        delegation_instruction="Split the question across subagents.",
        complexity_scaling_rules="Use 1 to 3 subagents.",
        search_strategy_instruction="Search the web for relevant sources.",
        verification_citation_instruction="Include source URLs in the report.",
        failure_recovery_instruction="If a tool fails, try again.",
        runtime_policy={
            "max_subagents": 3,
            "tool_calls_per_subagent": 8,
            "max_results": 8,
            "recursion_limit": 50,
        },
    )
