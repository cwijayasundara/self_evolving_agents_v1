# Architecture: Self-Evolving Deep Research Agent

This document explains how this repository implements a local "self-evolving
agent" system. The short version is:

1. A DeepAgents-style research agent answers user questions with web tools.
2. The answer is judged against a rubric and may be revised before it is returned.
3. Failed runs are converted into structured evidence.
4. An evolution loop proposes small edits to the agent harness.
5. A candidate harness is kept only if it passes held-in and held-out evaluation
   gates.

The model weights never change. What evolves is the surrounding harness: prompts,
delegation instructions, search guidance, citation guidance, and recovery
instructions.

## Goals

The app is a local prototype for a self-improving research analyst. It is built
around a strict separation between three kinds of learning:

| Layer | What changes | Persistence model |
|---|---|---|
| Runtime self-verification | The current answer | Ephemeral; improves one response only |
| Memory | User preferences/facts | Persisted in `memory/*.json`, but not procedural |
| Harness evolution | Research procedure | Persisted only after evaluation gates pass |

This separation is the core architectural choice. It keeps immediate answer
repair, user preferences, and durable procedural learning from contaminating each
other.

## Entry Points

The preferred executable is `app.py`, which delegates into `src/sera/cli.py`.
The CLI exposes five commands:

| Command | Purpose |
|---|---|
| `run` | Run one research question and print a report |
| `eval` | Evaluate a harness against task fixtures |
| `evolve` | Run the harness evolution loop |
| `run-and-evolve` | Run a live question, record failures, then evolve |
| `remember` | Save a user preference/fact for future runs |

The key orchestration functions are in `src/sera/cli.py`:

- `_setup()` loads config, backend, runner, and model.
- `_tools_for_harness()` builds web tools from the active harness runtime policy.
- `_run_question()` runs one research task with memory and optional verification.
- `_evolve_harness()` loads held-in/held-out tasks and runtime failure records,
  then calls the self-harness loop.

## High-Level Data Flow

```text
User command
  -> app.py
  -> sera.cli.main
  -> Settings + model + backend + active Harness
  -> web tools from harness runtime policy
  -> run_research(...)
  -> DeepAgents lead agent + researcher subagent
  -> report + trace
  -> optional runtime self-check and revision
  -> optional runtime failure log
  -> optional evolve loop
  -> accepted harness lineage under runs/lineage/
```

For `run-and-evolve`, the full path is:

```text
question
  -> research run
  -> self-verification
  -> failing judgment written to runs/records/runtime.jsonl
  -> held-in/held-out evaluation
  -> failure clustering
  -> proposal generation
  -> candidate evaluation
  -> accept/reject audit
  -> persisted harness if accepted
```

## The Harness

The harness is the evolvable unit. It is defined in `src/sera/harness/schema.py`
as a frozen dataclass:

- `lead_system_prompt`
- `subagent_system_prompt`
- `delegation_instruction`
- `complexity_scaling_rules`
- `search_strategy_instruction`
- `verification_citation_instruction`
- `failure_recovery_instruction`
- `runtime_policy`

The current proposer can edit only the named surfaces in `SURFACES`. That means
it can change prompt and procedural text, but it does not currently edit
`runtime_policy`.

`src/sera/harness/h0.py` defines the initial minimal harness. It starts with:

- one lead research agent,
- one `researcher` subagent type,
- web search and fetch tools,
- 1 to 3 subagents,
- 8 tool calls per subagent,
- 8 search results per query,
- a recursion limit of 50.

`src/sera/harness/builder.py` converts a `Harness` into an executable DeepAgents
graph. It composes:

- a lead prompt from lead, delegation, scaling, citation, recovery, and limit
  instructions,
- a subagent prompt from subagent, search, citation, recovery, and limit
  instructions,
- a `researcher` subagent definition,
- a DeepAgents agent with the same model and tools.

Because the executable agent is rebuilt from the active harness, an accepted
harness edit changes future research behavior without changing application code
or model weights.

## Research Runtime

`src/sera/research/run.py` owns one research run.

`run_research()` is the public entry point. It:

1. Builds a cache key from harness hash and question/task id.
2. Returns a cached complete result when available.
3. Prepends memory context when memory exists.
4. Installs a callback that can log failed runtime judgments.
5. Runs the DeepAgents research graph.
6. Caches only complete results.

The returned `RunResult` contains:

- `report`: final report text,
- `trace`: structured execution metadata,
- `complete`: whether the run completed without timeout/recursion fallback.

The `Trace` records:

- subagent count,
- tool call count,
- search queries,
- fetched source URLs,
- files written by the agent.

### Streaming and Partial Results

`_stream_with_progress()` streams both the parent graph and subgraphs. This is
important because DeepAgents runs subagents as nested graphs. Without subgraph
streaming, the CLI can look stuck while subagents are searching.

If a run hits a timeout or graph recursion limit after a parent state exists, the
runner returns the latest parent state as an incomplete partial report. Incomplete
results are deliberately not cached, so a later rerun can produce a complete
answer.

`run` defaults to a 180-second timeout. `run-and-evolve` defaults to no research
timeout so evolution does not run on a knowingly partial answer unless the user
explicitly asks for a bounded run with `--timeout-seconds`.

## Runtime Self-Verification

Runtime self-verification is implemented in `src/sera/research/verify.py` and
called by `_verify_and_revise()` in `src/sera/research/run.py`.

For a user question, the system:

1. Asks the model to generate 3 to 6 rubric key points before judging.
2. Judges the draft report with the normal evaluator.
3. If the score is below the pass threshold, builds a revision instruction.
4. Runs the agent once more with the previous messages and files.

This is a Reflexion-style repair loop for the current answer. It is intentionally
ephemeral:

- it can improve the current report,
- it can log failures for later mining,
- it does not directly update prompts or harness files.

That distinction matters. Immediate revision is allowed to be opportunistic;
durable procedural change must pass the evolution gate.

## Evaluation and Judging

Evaluation fixtures live in `data/tasks.json`. Each task has:

- `id`,
- `split` (`in` or `out`),
- `question`,
- expected `key_points`.

`src/sera/eval/evaluate.py` runs a harness over a list of tasks and judges each
report. It returns:

- all trace records,
- number passed,
- total tasks.

`src/sera/eval/judge.py` builds the quality-judge prompt. The judge scores a
report from 0.0 to 1.0 and assigns failure tags from a fixed vocabulary:

- `missing_citation`
- `shallow_coverage`
- `weak_source`
- `over_spawn`
- `duplicate_work`
- `unverified_claim`
- `off_topic`

These tags become the raw material for failure mining.

## Failure Mining

Failure mining is in `src/sera/evolve/mine.py`.

`failure_signature()` ignores passing reports and reports with no failure tags.
For failures, it creates a simple signature:

```text
(primary_failure_tag, causal_bucket, primary_failure_tag)
```

The `causal_bucket` is:

- `agent` when the trace includes tool calls,
- `setup` when no tools were used.

`build_evidence_bundle()` groups records by signature and returns clusters sorted
by support. Each cluster includes:

- the signature,
- support count,
- mechanism,
- example task ids.

This is intentionally simple. The architecture treats mining as a lossy
compression step: turn many judgments into a small list of recurring failure
mechanisms that a proposer can act on.

## Proposal Generation

Proposal generation is in `src/sera/evolve/propose.py`.

`parallel_propose()` asks the model for up to `k` candidate edits. Each proposal
must be a JSON object with:

- `surface`: exactly one editable harness surface,
- `new_value`: the full replacement text for that surface,
- `audit`: explanation of target, expected effect, and risks.

The proposer prompt includes:

- dominant failure mechanism,
- clustered evidence,
- current editable harness surfaces,
- surfaces already tried in this round,
- constraints to keep edits minimal and targeted.

`parse_edit()` validates that the proposed surface is editable. `apply_edit()`
returns a new immutable `Harness` with that one surface replaced.

Despite the function name, proposal generation is sequential today: it asks for
`k` proposals while avoiding duplicate surfaces in a round. The important
property is not parallelism; it is bounded, auditable candidate generation.

## Gated Evolution Loop

The self-evolution loop is implemented in `src/sera/evolve/loop.py`.

For each round:

1. Save the current harness to `runs/lineage/h{round}.json`.
2. Evaluate the current harness on held-in tasks.
3. Evaluate the current harness on held-out tasks.
4. Mine held-in failures plus real runtime failure records.
5. Ask the model to propose candidate one-surface edits.
6. For each candidate:
   - apply the edit to create a candidate harness,
   - evaluate candidate on held-in tasks,
   - evaluate candidate on held-out tasks,
   - compute deltas against the baseline,
   - accept or reject.
7. Merge accepted edits that touch distinct surfaces.
8. Save the next harness version.

The acceptance rule is in `src/sera/evolve/validate.py`:

```python
delta_in >= 0 and delta_ho >= 0 and max(delta_in, delta_ho) > 0
```

In plain terms:

- do not regress held-in tasks,
- do not regress held-out tasks,
- require at least one improvement somewhere.

This is the main safety mechanism. Runtime failures can influence what the
system tries to fix, but they cannot force a procedural change into the harness.
The held-out gate decides what persists.

## Runtime Failure Bridge

`src/sera/evolve/runtime.py` bridges live user runs into the evolution loop.

When `run_research()` is called with `runs_dir`, failed self-check judgments are
logged to:

```text
runs/records/runtime.jsonl
```

Each record includes:

- task/question id,
- question text,
- score,
- failure tags,
- tool call count.

`load_runtime_records()` reconstructs lightweight records shaped like evaluator
records, so `build_evidence_bundle()` can mine them alongside held-in evaluation
failures.

This is how the app learns from real usage without bypassing validation:

```text
live failure -> runtime.jsonl -> evidence bundle -> proposal target
candidate edit -> held-in and held-out gate -> persisted or rejected
```

## Memory

Memory is implemented in `src/sera/memory/store.py`.

The `remember` command stores user preferences in `memory/memory.json` for live
runs or `memory/mock.json` for mock runs. At the start of a research run,
`MemoryStore.recall_block()` returns a labeled block:

```text
Context from memory (user preferences to honor):
- ...
```

That block is prepended to the user question.

Memory is explicitly not used for procedural learning. The code comments call
this out because ungated procedural memory would be a shortcut around the
held-out evolution gate. Preferences like "prefer primary sources" belong in
memory; durable changes to how the agent researches belong in the harness.

## Tools and Backends

Web tools live in `src/sera/tools/search.py`.

The live backend uses:

- DuckDuckGo search through `ddgs`,
- `httpx` for page fetches,
- BeautifulSoup to extract readable text,
- 8,000-character page truncation.

The mock backend returns deterministic fixture data and avoids network access.

`make_tools()` returns two LangChain tools:

- `web_search_tool(query)`
- `fetch_page_tool(url)`

Search and fetch results are cached under the configured cache directory. The
cache namespace differs for live and mock modes.

## Persistence Model

The app persists several different artifact types:

| Artifact | Location | Purpose |
|---|---|---|
| Complete research cache | `.cache/{live,mock}/runs/*.json` | Avoid rerunning completed harness/question pairs |
| Search/fetch cache | `.cache/{live,mock}/search-*.json`, `fetch-*.json` | Avoid repeated web calls |
| Memory | `memory/memory.json`, `memory/mock.json` | User preferences/facts |
| Harness lineage | `runs/lineage/h*.json` | Accepted harness versions by round |
| Evolution audit | `runs/lineage/audit.jsonl` | Accept/reject records for proposals |
| Runtime failures | `runs/records/runtime.jsonl` | Real failed self-checks for future mining |

The research cache key includes the harness hash, so a changed harness gets a
separate cache entry. This prevents old reports from being reused across evolved
harnesses.

## Why This Counts as "Self-Evolving"

The system is self-evolving because it closes a feedback loop over its own
operating procedure:

1. It runs itself on tasks.
2. It judges its own outputs.
3. It mines recurring failure patterns.
4. It asks the same model to propose edits to its own harness.
5. It tests edited harnesses.
6. It persists only edits that pass objective gates.

The evolving object is not the LLM. The evolving object is the harness around the
LLM. That is a practical design for local agent improvement because prompts,
delegation strategy, tool-use instructions, and failure recovery policies are
cheap to mutate and easy to validate.

## What Is Implemented vs. Aspirational

Implemented now:

- DeepAgents research runner with lead and researcher subagent.
- Web search/fetch tools.
- Per-answer self-verification and one-pass revision.
- Structured traces of tool calls, queries, sources, and files.
- Runtime failure logging from real user runs.
- Held-in and held-out task evaluation.
- Failure clustering by judge tags.
- Model-generated one-surface harness edits.
- Gated acceptance and lineage persistence.
- User preference memory.
- Offline mock mode and tests.

Not implemented yet:

- model weight fine-tuning,
- autonomous code modification,
- skill evolution,
- multiple harness portfolios by task type,
- semantic/vector failure clustering,
- sophisticated statistical evaluation,
- production-grade browser security/SSRF hardening,
- distributed or scheduled background evolution.

The README mentions some of these as future directions. The current codebase
implements harness evolution, not arbitrary self-modifying software.

## Safety and Control Boundaries

Several boundaries keep evolution constrained:

- Candidate edits can touch only whitelisted harness surfaces.
- Each proposal edits exactly one surface.
- The acceptance rule blocks held-in and held-out regressions.
- Runtime failures influence proposals but do not bypass evaluation.
- Memory stores preferences, not research procedures.
- Incomplete timeout/recursion results are not cached.
- Mock mode allows deterministic offline testing.

These controls make the system more conservative than an unconstrained
self-modifying agent. It can improve its instructions, but only through a narrow
and auditable path.

## How to Read the Code

Start with these files:

1. `src/sera/cli.py` for command orchestration.
2. `src/sera/harness/schema.py` for the evolvable harness shape.
3. `src/sera/harness/builder.py` for harness-to-agent construction.
4. `src/sera/research/run.py` for research execution, tracing, caching, and
   runtime verification.
5. `src/sera/research/verify.py` for rubric generation and revision prompts.
6. `src/sera/eval/judge.py` and `src/sera/eval/evaluate.py` for quality scoring.
7. `src/sera/evolve/loop.py` for the full self-harness algorithm.
8. `src/sera/evolve/propose.py` for model-generated harness edits.
9. `src/sera/evolve/validate.py` for the acceptance gate.
10. `src/sera/evolve/runtime.py` for live-run failure mining.

Tests mirror these boundaries under `tests/`. The highest-signal tests for the
self-evolving behavior are:

- `tests/test_loop.py`
- `tests/test_mine.py`
- `tests/test_propose.py`
- `tests/test_validate.py`
- `tests/test_runtime_bridge.py`
- `tests/test_verify.py`
- `tests/test_run.py`

## Operational Example

A typical live self-evolving run is:

```bash
python app.py run-and-evolve \
  "What is happening with SpaceX valuation, launch cadence, and Starship risk?" \
  --rounds 1 \
  --proposals 3
```

That command:

1. answers the SpaceX question,
2. self-checks the report,
3. logs any failed judgment,
4. evaluates the current harness,
5. mines failures,
6. proposes up to three harness edits,
7. keeps only edits that pass the held-in/held-out gate,
8. writes lineage and audit artifacts under `runs/`.

The result is not just one answer. It is an answer plus a chance for future runs
to use a better validated research procedure.
