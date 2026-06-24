# Self-Evolving Deep Research Agent (sera)

A multi-agent deep research agent (DeepAgents orchestrator + parallel DuckDuckGo
researcher subagents) that improves its **own harness** over rounds via the
Self-Harness loop (arXiv:2606.09498), scored by a fixed LLM-as-judge.

## Install
```bash
pip install -e ".[dev]"
cp .env.example .env   # add OPENROUTER_API_KEY for live runs
```

## Offline demo (no API key)
```bash
sera eval --split in --mock
sera run "What is the Python GIL?" --mock
```

## Live runs (GLM-5.2 via OpenRouter)
```bash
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

## Limitations

This is a local single-user demo. The `fetch_page` tool performs Server-Side Requests
to URLs the agent selects from search results and does NOT restrict private/link-local
addresses or cap response size. Before any hosted or multi-user deployment, restrict
`fetch_page` to http(s) schemes only and block internal IP ranges (e.g., 10.x, 172.16–31.x,
192.168.x, 127.x, and link-local) to prevent SSRF, and add a maximum response-size cap.
