# Self-Evolving Deep Research Agent

A multi-agent deep research agent that improves its own operating harness over
time. The agent uses a DeepAgents-style orchestrator with researcher subagents,
DuckDuckGo search tools, runtime self-verification, persistent memory, and the
Self-Harness loop from arXiv:2606.09498.

The preferred entry point is a normal Python file:

```bash
python app.py run "What caused the 2008 financial crisis?" --mock
python app.py run-and-evolve "What is happening with SpaceX?" --rounds 1 --proposals 3
```

The installed `sera` console script still exists, but this README uses
`python app.py` so the app can be executed directly from the repository without
depending on editable-install `.pth` behavior.

## Recommended Use Case

The best first use case is a **self-improving market and technology research
analyst** for questions that change over time and need source-backed synthesis:

```bash
python app.py run-and-evolve "What is happening with SpaceX valuation, launch cadence, and Starship risk?" --rounds 1 --proposals 3
```

This is a good fit because the system can improve durable research procedure
without changing model weights:

- Runtime self-verification improves each answer before returning it.
- Memory stores user preferences such as "prefer primary sources" or "include dates".
- Real failed runs become evidence for future harness changes.
- Held-out evaluation prevents a fix for one market question from damaging general
  research quality.

Avoid using this as-is for hosted multi-user browsing or high-stakes financial,
medical, or legal decisions. The current app is a local research prototype, and
its web-fetch tool needs SSRF and response-size hardening before deployment.

## Combined Design Proposal

This project combines two lines of work:

- **Self-Harness**: improve a fixed model by evolving the surrounding harness -
  prompts, tool instructions, runtime policy, verification, and failure recovery -
  through a mine/propose/validate/merge loop.
- **Your auto-research self-improving agent repo**: continuous learning from real
  runs, middleware, trace capture, memory, skill extraction, sleep-time review,
  and an outer coding loop.

The recommended combined architecture is a gated continual-learning system:

```text
User task
  -> app.py
  -> src/sera/cli.py
  -> active Harness + model + tools + memory
  -> research runner + runtime self-verification
  -> report + structured trace
  -> failure mining + proposal generation
  -> held-in / held-out validation
  -> accepted harness lineage in runs/lineage/
```

The key design rule is to keep learning layers separate:

| Layer | What changes | Persistence rule |
|---|---|---|
| Runtime self-verification | The current answer only | Ephemeral |
| Memory | User facts and preferences | Persisted, but not procedural |
| Harness evolution | Research procedure and tool guidance | Persisted only after held-out gate |
| Skill evolution | Reusable successful or defensive behaviors | Candidate first, activate only after eval |
| Outer-loop code evolution | New tools, middleware, architecture | PR/CI/human gate before activation |

The next major upgrade should be a **harness portfolio**: separate harnesses for
general research, market research, literature review, code analysis, and fast
answers. A router would select the harness per task, and each harness would evolve
independently while sharing validated memory and skills.

## Resources Used

- Self-Harness paper: https://arxiv.org/abs/2606.09498
- Your reference repo: https://github.com/cwijayasundara/auto_research_self_improving_agents
- Local approved design:
  `docs/superpowers/specs/2026-06-23-self-evolving-research-agent-design.md`
- Current implementation modules under `src/sera/`
- Test suite under `tests/`
- DeepAgents dependency: `deepagents>=0.6.11,<0.7`
- DuckDuckGo search dependency: `ddgs`
- OpenRouter-compatible model configuration in `.env.example`

## Install

Install into an isolated virtual environment. Do not install into your
global/system Python.

```bash
python3 -m venv .venv          # requires Python >= 3.11
source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env           # add OPENROUTER_API_KEY for live runs
```

Re-activate the venv in each new shell before running `python app.py ...` or
`pytest`.

## Run The App

Offline demo, no API key required:

```bash
python app.py eval --split in --mock
python app.py run "What is the Python GIL?" --mock
python app.py run-and-evolve "What is the Python GIL?" --mock --rounds 1 --proposals 1
```

Live runs use OpenRouter. Put your key in `.env` or export it:

```bash
# .env
# OPENROUTER_API_KEY=sk-or-...
# SERA_MODEL_ID=z-ai/glm-5.2

export OPENROUTER_API_KEY=sk-or-...

python app.py run "What caused the 2008 financial crisis?"
python app.py eval --split all
python app.py evolve --rounds 2 --proposals 3
python app.py run-and-evolve "What is going on with SpaceX stock price?" --rounds 1 --proposals 3
```

`run-and-evolve` lets the research run complete by default before starting
evolution. For a bounded exploratory run, pass an explicit cap:

```bash
python app.py run-and-evolve "What is going on with SpaceX stock price?" --timeout-seconds 300 --rounds 1 --proposals 3
```

Store a durable user preference:

```bash
python app.py remember "prefer primary sources and include publication dates"
python app.py run "What caused the 2008 financial crisis?"
```

`main.py` remains as a backwards-compatible alias, but new usage should prefer
`app.py`.

## Modular App Structure

- `app.py` - Python-file executable entry point. It bootstraps imports and calls
  `sera.cli.main`.
- `main.py` - backwards-compatible entry point with the same behavior.
- `src/sera/cli.py` - command parsing and orchestration for `run`, `eval`,
  `evolve`, `run-and-evolve`, and `remember`.
- `src/sera/harness/` - editable harness surfaces, the initial harness, registry,
  and the agent builder.
- `src/sera/research/run.py` - one research run to report plus execution trace,
  cached per harness/question.
- `src/sera/research/verify.py` - runtime rubric self-check and one-pass revision.
- `src/sera/eval/` - tasks, rubrics, LLM judge, and pass-count evaluation.
- `src/sera/evolve/` - failure mining, proposal generation, acceptance rule, and
  the Self-Harness loop driver.
- `src/sera/memory/` - persisted instance facts and user preferences.
- `src/sera/tools/` - search/fetch tools and mock backends.
- `tests/` - offline tests for CLI behavior, schema, evaluation, mining,
  validation, memory, runtime bridge, and tools.

## Three Layers Of Learning

- **Runtime self-verification, per answer and ephemeral.** `python app.py run`
  drafts the report, derives a small rubric from the question, judges the draft,
  and revises once if the score is below the pass threshold. This improves the
  current answer and persists nothing.
- **Memory, persisted but not procedural.** User preferences and notes are stored
  in `memory/memory.json` and read at the start of each run. Memory should contain
  facts and preferences, not instructions for how to research.
- **Harness evolution, persisted and gated.** `python app.py evolve` mines
  clustered failures, proposes bounded harness edits, and keeps an edit only if it
  does not regress the held-out split. Durable procedural learning lives in the
  harness lineage under `runs/lineage/`.

Every `python app.py run` self-check failure is appended to
`runs/records/runtime.jsonl`. `python app.py evolve` mines those real failures
alongside held-in tasks, while the held-out delta still decides what is kept.

## Testing

Fast offline checks:

```bash
uv run pytest
uv run pytest tests/test_cli.py -q
python app.py eval --split in --mock
python app.py run "What is the Python GIL?" --mock --quiet
python app.py run-and-evolve "What is the Python GIL?" --mock --rounds 1 --proposals 1 --quiet
```

Live integration check:

```bash
SERA_LIVE=1 OPENROUTER_API_KEY=sk-or-... pytest tests/test_integration_live.py
```

After an evolution run, inspect:

- `runs/lineage/` - accepted harness versions.
- `runs/audit.jsonl` - accept/reject records with held-in and held-out deltas.
- `runs/records/runtime.jsonl` - real runtime self-check failures used as evolution
  evidence.

## Troubleshooting

### macOS: `ModuleNotFoundError: No module named 'sera'` after `pip install -e .`

If the installed `sera` command fails with:

```text
File ".../.venv/bin/sera", line 3, in <module>
    from sera.cli import main
ModuleNotFoundError: No module named 'sera'
```

use `python app.py ...`. It adds `src/` to `sys.path` directly and does not depend
on editable-install `.pth` files.

The underlying macOS issue is usually a hidden-flag collision:

- Some tools mark `.venv` with the macOS `UF_HIDDEN` flag.
- Editable installs write a `.pth` file into `site-packages`.
- Python 3.13+ can skip `.pth` files carrying the hidden flag, so `src` never
  reaches `sys.path`.

Confirm it:

```bash
ls -lO .venv/lib/python*/site-packages/*.pth
```

Repair the installed console script if you still want to use it:

```bash
chflags nohidden .venv/lib/python*/site-packages/*.pth
chflags -R nohidden .venv
```

## Known Deviations From The Paper

- The proposer edits only the seven string harness surfaces. Runtime policy fields
  such as `max_subagents`, `tool_calls_per_subagent`, `max_results`, and
  `recursion_limit` are currently fixed.
- `max_subagents` and `tool_calls_per_subagent` are soft prompt-level limits.
  `max_results` is enforced by the active search tool factory.
- Failure mining uses held-in eval records plus real runtime failures. The
  held-out split is used as a regression gate.
- Proposal diversity is driven by an `avoid` constraint over already-tried
  surfaces rather than model sampling temperature.

## Limitations

This is a local single-user demo. The `fetch_page` tool performs requests to URLs
selected from search results and does not yet restrict private/link-local
addresses or cap response size. Before hosted or multi-user deployment, restrict
fetching to HTTP(S), block internal IP ranges, and add a maximum response-size cap.
