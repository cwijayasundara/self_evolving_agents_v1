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

### Running without the `sera` console script

If the `sera` command fails with `ModuleNotFoundError: No module named 'sera'`
(see [Troubleshooting](#troubleshooting) — common on macOS in iCloud-synced
folders), use the repo-root entry point instead, which doesn't depend on the
editable install:

```bash
python main.py run "What caused the 2008 financial crisis?"
python main.py eval --split in --mock
python main.py evolve --rounds 2 --proposals 3
```

It takes the same arguments as `sera` and works from any directory.

## Troubleshooting

### macOS: `ModuleNotFoundError: No module named 'sera'` after `pip install -e .`

If `sera` is on your `PATH` but every command dies with:

```
File ".../.venv/bin/sera", line 3, in <module>
    from sera.cli import main
ModuleNotFoundError: No module named 'sera'
```

…the cause is a **macOS hidden-flag vs. editable-install collision**:

- `uv venv` (and some other tools) mark the entire `.venv` directory tree with the
  macOS `UF_HIDDEN` flag (`ls -lO` shows `hidden`).
- An editable install (`pip install -e .`) works by writing a `.pth` file
  (`_editable_impl_sera.pth`, one line pointing at `…/src`) into `site-packages`.
  Inside a hidden venv, that file is born hidden.
- **Python 3.13+ silently skips any `.pth` file carrying the hidden flag**, so `src`
  never reaches `sys.path` and `import sera` fails. It recurs on every reinstall
  because each one writes a fresh (hidden) `.pth`.

Confirm it:

```bash
ls -lO .venv/lib/python*/site-packages/*.pth   # look for "hidden"
```

Fix (pick one):

> Simplest: skip the `sera` console script and run `python main.py …` (see
> [Running without the `sera` console script](#running-without-the-sera-console-script)).
> It never touches the `.pth`, so the hidden flag is irrelevant. The options below
> repair the `sera` command itself.

```bash
# 1. Targeted — clear the flag on just the .pth (re-run after each editable reinstall)
chflags nohidden .venv/lib/python*/site-packages/*.pth

# 2. Whole venv — covers future .pth writes until a tool re-hides it
chflags -R nohidden .venv

# 3. Durable — recreate the venv with stdlib `venv`, which never sets the hidden flag
rm -rf .venv && python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
```

Using stdlib `python3 -m venv` (as in [Install](#install)) avoids this entirely.

## Offline demo (no API key)
```bash
sera eval --split in --mock
sera run "What is the Python GIL?" --mock
```

## Live runs (GLM-5.2, Qwen3.7-Max, … via OpenRouter)

Put your key in `.env` (auto-loaded from the repo root), or export it — an explicit
environment variable overrides the `.env` file:

```bash
# .env (copied from .env.example) is loaded automatically:
#   OPENROUTER_API_KEY=sk-or-...
#   SERA_MODEL_ID=z-ai/glm-5.2   # default; 1M context + tool-calling.
#   # Any OpenRouter tool-calling model works (pure config). Verified alternatives:
#   #   z-ai/glm-5.1, z-ai/glm-4.7, qwen/qwen3.7-max (1M ctx), qwen/qwen3-max
# ...or export to override:
export OPENROUTER_API_KEY=sk-or-...

sera run "What caused the 2008 financial crisis?"
sera eval --split all
sera evolve --rounds 2 --proposals 3   # writes harness lineage to runs/lineage/
```

## Three layers of "learning"

The agent improves on three distinct timescales — keep them separate (this is the
distinction the Self-Harness paper draws between procedure and everything else):

- **Runtime self-verification (per answer, ephemeral).** A `sera run` drafts the
  report, derives a 3–6 point rubric from the question, judges the draft against it,
  and if it scores below `pass_threshold` asks the agent to revise once before
  returning. This is Reflexion-style test-time self-correction — it improves *this*
  answer and persists nothing. On by default; disable with `--no-verify`. It does
  **not** run inside `eval`/`evolve`, so harness quality is still measured raw.
- **Memory (instance facts, persisted, ungated).** A small store of user
  preferences/notes the agent reads at the start of every run (`memory/memory.json`):

  ```bash
  sera remember "prefer primary sources and include publication dates"
  sera run "What caused the 2008 financial crisis?"   # recalls the note into the run
  ```

  Memory holds *facts/preferences*, **not procedure** — putting "how to research"
  into an ungated runtime memory would reintroduce the overfitting/poisoning risk
  that harness evolution's held-out gate exists to prevent.
- **Harness evolution (procedure, persisted + gated).** `sera evolve` mines
  clustered failures, proposes bounded harness edits, and keeps an edit only if it
  doesn't regress a **held-out** split (`accept(delta_in, delta_ho)`). This is the
  paper's core; durable *procedural* learning lives in the harness (`runs/lineage/`),
  not in the memory store or the weights.

  **Real-traffic bridge.** Every `sera run` self-check failure is appended to
  `runs/records/runtime.jsonl`; `sera evolve` mines those real failures alongside the
  held-in tasks. So live usage drives *what* the proposer targets, while the held-out
  delta still gates *what* is kept — real traffic learns through the gate, not around it.

## How it works
- `harness/` — the editable surfaces (`Harness`) and the `build_research_agent` compiler.
- `research/run.py` — one research run → report + execution trace (cached per harness×question);
  `verify.py` adds the runtime rubric self-check + one-pass revision.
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
