# Self-Evolving Deep Research Agent (sera)

A multi-agent deep research agent (DeepAgents orchestrator + parallel DuckDuckGo
researcher subagents) that improves its **own harness** over rounds via the
Self-Harness loop (arXiv:2606.09498), scored by a fixed LLM-as-judge.

## Install

Install into an **isolated virtual environment** — do not install into your
global/system Python. (Installing globally can clash with unrelated packages, e.g.
`nvidia-nat`, which pin older `langchain` versions and cause resolver conflicts.)

```bash
python3 -m venv .venv          # requires Python >= 3.11
source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env           # add OPENROUTER_API_KEY for live runs
```

Re-activate the venv (`source .venv/bin/activate`) in each new shell before running
`sera` or `pytest`.

## Offline demo (no API key)
```bash
sera eval --split in --mock
sera run "What is the Python GIL?" --mock
```

## Live runs (GLM-5.2 via OpenRouter)

Put your key in `.env` (auto-loaded from the repo root), or export it — an explicit
environment variable overrides the `.env` file:

```bash
# .env (copied from .env.example) is loaded automatically:
#   OPENROUTER_API_KEY=sk-or-...
#   SERA_MODEL_ID=z-ai/glm-5.2   # default; 1M context + tool-calling. Others: z-ai/glm-5.1, z-ai/glm-4.7
# ...or export to override:
export OPENROUTER_API_KEY=sk-or-...

sera run "What caused the 2008 financial crisis?"
sera eval --split all
sera evolve --rounds 2 --proposals 3   # writes harness lineage to runs/lineage/
```

## How it works
- `harness/` — the editable surfaces (`Harness`) and the `build_research_agent` compiler.
- `research/run.py` — one research run → report + execution trace (cached per harness×question).
- `eval/` — task rubrics, the LLM judge, and `evaluate` (pass counting per split).
- `evolve/` — weakness mining (clustered failure signatures), proposal of bounded edits,
  the acceptance rule, and the loop driver implementing Algorithm 1.

## Tests
```bash
pytest            # fully offline via the mock backend
SERA_LIVE=1 OPENROUTER_API_KEY=sk-or-... pytest tests/test_integration_live.py
```

## Known deviations from the paper / scoping

- **Fixed runtime policy**: The proposer edits only the 7 string harness surfaces (e.g. `system_prompt`, `search_strategy_instruction`). The `runtime_policy` fields (`max_subagents`, `tool_calls_per_subagent`, `max_results`, `recursion_limit`) are held fixed and are not proposer-editable in this implementation.
- **Soft vs. hard limits**: `runtime_policy["max_subagents"]` and `tool_calls_per_subagent` are conveyed to the agent as prompt instructions (soft limits) rather than enforced at the graph level. `max_results` is currently not wired into the search tool layer — the tools are constructed before a harness is selected, so changing it has no effect today.
- **Failure mining uses held-in records only**: `build_evidence_bundle` reads only the held-in split records passed to it. The held-out split is used purely as a regression gate in the acceptance rule (checking `delta_ho >= 0`), serving as a deliberate generalization check. The paper's BuildEvidenceBundle reads all records; this implementation makes that split explicit and separate.
- **Proposal diversity via `avoid` constraint, not sampling**: Proposal diversity across the `k` proposals per round is driven by the per-round `avoid` list (already-tried surfaces are excluded) rather than by model sampling temperature. The model runs at temperature 0 for reproducibility.

## Limitations

This is a local single-user demo. The `fetch_page` tool performs Server-Side Requests
to URLs the agent selects from search results and does NOT restrict private/link-local
addresses or cap response size. Before any hosted or multi-user deployment, restrict
`fetch_page` to http(s) schemes only and block internal IP ranges (e.g., 10.x, 172.16–31.x,
192.168.x, 127.x, and link-local) to prevent SSRF, and add a maximum response-size cap.
