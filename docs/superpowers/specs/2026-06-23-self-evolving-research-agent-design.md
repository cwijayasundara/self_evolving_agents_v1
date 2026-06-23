# Self-Evolving Deep Research Agent — Design

**Date:** 2026-06-23
**Status:** Approved for planning

## 1. Summary

Build a multi-agent deep research agent (Anthropic orchestrator-worker pattern,
implemented on the [DeepAgents](https://github.com/langchain-ai/deepagents)
framework) that **improves its own operating harness over time** using the
Self-Harness loop from *"Self-Harness: Harnesses That Improve Themselves"*
(Shanghai AI Lab, arXiv:2606.09498).

The base language model `M` and the evaluator `E` are held **fixed**. Only the
**harness** — the prompts, instructions, tool guidance, and runtime policies that
mediate how the model operates as a research agent — evolves across rounds:
`h₀ → h₁ → … → h_T`. Each transition is a bounded, validated edit that the agent
proposes to its *own* configuration based on judged research failures.

This combines three references:
- **Self-Harness paper** — the self-improvement loop (mine → propose → validate → merge).
- **Anthropic multi-agent research system** — the orchestrator-worker architecture
  and LLM-as-judge evaluation rubric.
- **DeepAgents** — the implementation framework (built-in planning/todo, filesystem,
  and sub-agent support); this is the same SDK the paper used for its harness.

### Goals
- A runnable, laptop-friendly example that demonstrates the full Self-Harness loop
  on a real (if small) multi-agent research task.
- Faithful to the paper's algorithm (clustered failure mining, diverse minimal
  proposals, regression-gated acceptance rule).
- Faithful to the Anthropic architecture (lead agent + parallel search subagents +
  filesystem artifacts + citation/synthesis + rubric judge).

### Non-goals
- Reproducing Terminal-Bench-2.0 or any containerized benchmark.
- Beating any benchmark number; the aim is a clear, correct, instructive instantiation.
- Production hardening (rainbow deployments, async orchestration, tracing infra).

## 2. Stack & external dependencies
- **Model `M`:** GLM-5.2 via **OpenRouter** (OpenAI-compatible API; configured with a
  custom `base_url` and the OpenRouter model id). Used for the lead agent, the
  subagents, the proposer, and the judge — all the *same* fixed model.
- **Web search:** **DuckDuckGo** via a custom tool (no API key required).
- **Framework:** DeepAgents (`create_deep_agent`) on LangGraph.
- **Auth:** single `OPENROUTER_API_KEY` env var.

## 3. The research agent (the thing that gets evaluated)

Orchestrator-worker, per the Anthropic design:

- **Lead / orchestrator agent** (a deep agent):
  1. Analyzes the question and writes a plan to the filesystem (context persistence).
  2. Uses `complexity_scaling_rules` to decide how many subagents to spawn
     (simple fact-find → 1; comparison → 2–4; broad → up to `max_subagents`).
  3. Spawns **researcher subagents in parallel** with explicit, bounded task
     assignments (objective, output format, tool/source guidance, boundaries).
  4. Synthesizes subagent findings into a final report and runs the
     citation/verification step before concluding.
- **Researcher subagent** (a DeepAgents sub-agent definition):
  - Breadth-first search: short broad queries first, then narrow.
  - Evaluates source quality (prefer primary/authoritative over content farms).
  - Writes structured findings to a file in the shared filesystem rather than
    funneling all raw text back through the orchestrator's context.
- **Tools:**
  - `web_search(query) -> results[]` (DuckDuckGo).
  - `fetch_page(url) -> text` (fetch + readable-text extraction).
  - DeepAgents built-ins: filesystem read/write, todo/planning.

**Output of one research run:** a `report.md` plus an **execution trace** recording
subagent count, tool calls, queries issued, sources used, and files written. The
trace is what the evaluator and the failure-mining stage consume.

## 4. The harness (the object that evolves)

The harness is a JSON-serializable configuration whose fields are the **editable
surfaces** the proposer may modify. Fields map Fig-3 builder functions onto the
Anthropic prompt-engineering principles:

| Field | Role | Anthropic principle |
|---|---|---|
| `lead_system_prompt` | orchestrator persona/goal | extended-thinking planning |
| `subagent_system_prompt` | researcher persona/goal | — |
| `delegation_instruction` | how to split work, avoid duplication | teach delegation explicitly |
| `complexity_scaling_rules` | how many subagents / tool calls per query type | embed complexity scaling |
| `search_strategy_instruction` | breadth-first, query shaping | search strategy |
| `verification_citation_instruction` | verify before concluding, attribute claims | — |
| `failure_recovery_instruction` | adapt on tool errors, don't loop | heuristics over rigid rules |
| `runtime_policy` | `max_subagents`, `tool_calls_per_subagent`, `max_results`, recursion limit | over-effort / token economics |

- `build_research_agent(harness) -> deep agent` composes these fields into a
  `create_deep_agent(...)` call (lead prompt assembled from the parts; one reusable
  researcher subagent definition; tools attached; limits taken from `runtime_policy`).
- `h₀` is intentionally **minimal** — short prompts and permissive/empty policies —
  mirroring the paper's deliberately weak starting harness, so there is room to improve.
- The registry serializes each harness in the lineage to `runs/lineage/hN.json` and
  can rebuild an agent from any saved harness.

## 5. The evaluator `E` (fixed LLM-as-judge)

- For each research question, a curated **rubric of expected key points** is authored
  once and stored with the task.
- The judge (same GLM-5.2, fixed) scores the report 0.0–1.0 against the rubric plus
  Anthropic's criteria: **factual accuracy, citation accuracy, completeness, source
  quality, tool efficiency**. It emits:
  - `score ∈ [0,1]`, `passed: bool` (threshold, e.g. ≥ 0.7),
  - `failure_tags: []` from a fixed vocabulary
    (`missing_citation`, `shallow_coverage`, `weak_source`, `over_spawn`,
    `duplicate_work`, `unverified_claim`, `off_topic`),
  - short evidence per tag.
- Single-call, single-prompt judging (the Anthropic finding: most consistent).

## 6. The evolution loop (Algorithm 1)

For each round `t = 0 … T-1`:

1. **EVALUATE(`M`, `hₜ`, `D_in`, `D_ho`, `E`)** — run the agent on both the held-in
   and held-out splits, judge each run, producing trace records
   `rᵢ = (xᵢ, τᵢ, yᵢ, zᵢ)` and pass counts `P_in(hₜ)`, `P_ho(hₜ)`.
2. **BuildEvidenceBundle(`Rₜ`)** — keep failed records `Fₜ = {r : z = fail}`; compute a
   failure signature `φ(r) = (c, q, m)` = (dominant failed criterion, causal status,
   abstract mechanism tag); cluster by **exact** signature; rank clusters by support;
   emit evidence bundle `Bₜ` (top patterns with representative examples + stats).
   Signatures are deterministic and evaluator-grounded (no semantic clustering).
3. **ParallelPropose(`M`, `hₜ`, `Bₜ`, `K`)** — invoke `M` as proposer `K` times to
   produce mutually distinct candidate edits `Pₜ = {(Δⱼ, aⱼ)}`. Each `Δⱼ` edits **one**
   surface to address **one** mechanism (bounded + minimal); `aⱼ` is an audit record
   (targeted failure pattern, edited surface, expected effect, regression risks).
   The proposer is given only: editable surfaces, the evidence bundle, behaviors to
   preserve, and summaries of prior attempts.
4. **Validate + merge** — for each `Δⱼ`: build `hₜ^(j) = Δⱼ(hₜ)`, EVALUATE on both
   splits, compute `Δ_in = P_in(hₜ^(j)) − P_in(hₜ)` and `Δ_ho` analogously. Accept iff
   `Δ_in ≥ 0 ∧ Δ_ho ≥ 0 ∧ max(Δ_in, Δ_ho) > 0`. Reject edits that change no surface or
   fail to execute. Merge non-conflicting accepted edits → `hₜ₊₁`; if none accepted,
   `hₜ₊₁ = hₜ`. Log changed surfaces, split outcomes, audit, and accept/reject so the
   lineage is fully auditable.

Return `h_T`.

## 7. Cost & laptop controls
- Small splits (default ~6 held-in, ~4 held-out), `K = 3`, `T = 2–3`.
- **Disk cache** for (a) DuckDuckGo results keyed by query, and (b) full research-run
  outputs keyed by `(harness_hash, question_id)` — so re-evaluating an unchanged
  harness on an unchanged question is free. This is the main cost lever, since
  validation re-evaluates many candidates.
- **Mock backend**: a fake deterministic model + fake search corpus, selectable via
  config, so the full pipeline (and all unit tests) run offline with no API spend.
- Concurrency caps on parallel subagents and parallel proposals.

## 8. Project layout
```
self_evolving_agents/
  pyproject.toml
  .env.example                  # OPENROUTER_API_KEY
  README.md
  data/tasks.json               # research questions + key-point rubrics + in/out splits
  src/sera/
    config.py                   # settings, paths, thresholds, mock toggle
    model.py                    # GLM-5.2 chat model via OpenRouter (+ mock model)
    tools/search.py             # web_search (DuckDuckGo) + fetch_page (+ mock corpus)
    harness/
      schema.py                 # Harness dataclass + (de)serialization
      builder.py                # build_research_agent(harness) -> deep agent
      h0.py                     # minimal initial harness
      registry.py               # save/load harness lineage, harness_hash
    research/run.py             # run one question -> report + trace (with caching)
    eval/
      tasks.py                  # load tasks + splits
      judge.py                  # LLM-as-judge -> score/pass/failure_tags
      evaluate.py               # EVALUATE(M,h,D,E) -> records + pass rates
    evolve/
      mine.py                   # BuildEvidenceBundle: signature + clustering
      propose.py                # ParallelPropose: K diverse minimal edits
      validate.py               # acceptance rule + edit apply/merge
      loop.py                   # Algorithm 1 driver
    cli.py                      # `run` | `eval` | `evolve`
  runs/                         # traces, lineage, audit records (gitignored)
  tests/                        # pure-logic unit tests (offline via mock backend)
```

## 9. Testing strategy
TDD on the deterministic logic, all runnable offline via the mock backend:
- acceptance rule (`Δ_in ≥ 0 ∧ Δ_ho ≥ 0 ∧ max > 0`) across edge cases,
- failure signature + exact-match clustering and ranking,
- harness serialization round-trip + `harness_hash` stability,
- edit application and non-conflicting merge (incl. conflict rejection),
- judge-output parsing/validation (schema, tag vocabulary, score bounds),
- run-output and search caching (cache hit/miss keys).
A thin integration smoke test exercises one real research run + judge + one evolution
round behind an opt-in flag requiring `OPENROUTER_API_KEY`.

## 10. CLI surface
- `sera run "<question>" [--harness runs/lineage/hN.json]` — one research run, prints report.
- `sera eval [--split in|out|all] [--harness …]` — evaluate a harness, print pass rates.
- `sera evolve [--rounds T] [--proposals K]` — run the Self-Harness loop, write lineage.
- Global `--mock` flag forces the offline backend.

## 11. Open risks / mitigations
- **Judge noise** → keyed rubrics + fixed single-prompt judge + pass threshold; optional
  repeat-and-aggregate (paper does this when evaluation is stochastic).
- **Small splits → unstable deltas** → conservative acceptance rule already guards
  against single-run flukes; document that splits should grow for serious use.
- **Cost of validation** → caching + small K/T + mock mode.
- **Proposer producing broad rewrites** → enforce single-surface, minimal edits with a
  structured edit schema and reject edits that touch unrelated surfaces.
