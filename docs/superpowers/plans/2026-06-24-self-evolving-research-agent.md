# Self-Evolving Deep Research Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a DeepAgents multi-agent research agent (lead + parallel DuckDuckGo
researcher subagents) that improves its own harness over rounds via the Self-Harness
loop (mine → propose → validate → merge), scored by a fixed LLM-as-judge.

**Architecture:** A JSON-serializable `Harness` (editable prompt/policy surfaces) is
compiled by `build_research_agent` into a `create_deep_agent` orchestrator-worker
system. An evolution loop evaluates the harness on held-in/held-out research questions,
mines clustered failures from judge output, asks the same model to propose bounded
minimal edits, and accepts only edits passing a regression rule. All non-deterministic
boundaries (model, web search, research runner) are dependency-injected so the whole
pipeline runs offline under a mock backend for tests.

**Tech Stack:** Python 3.11+, `deepagents`, `langchain-openai` (OpenRouter client for
GLM-5.2), `langchain-core`, `ddgs` (DuckDuckGo), `httpx` + `beautifulsoup4`, `pytest`.

## Global Constraints

- **Python:** `>=3.11`.
- **Model `M` and evaluator `E` are FIXED** across the entire loop. Only the `Harness`
  object changes. No task may make model choice depend on the harness.
- **Model access:** GLM-5.2 through OpenRouter, base URL `https://openrouter.ai/api/v1`,
  API key from env `OPENROUTER_API_KEY`, model id from env `SERA_MODEL_ID`
  (default `"z-ai/glm-5.2"` — verify exact id at openrouter.ai/models before a real run).
- **Web search:** DuckDuckGo via `ddgs` only. No paid search API. No API key for search.
- **Offline-first tests:** Every unit test runs with no network and no API key, using
  the mock backend. Only the opt-in integration smoke test may hit the network.
- **Acceptance rule (verbatim from spec):** accept a candidate edit iff
  `Δ_in ≥ 0 AND Δ_ho ≥ 0 AND max(Δ_in, Δ_ho) > 0`.
- **Edits are bounded:** one proposal edits exactly one harness surface. Edits touching
  an unknown or multiple surfaces are rejected before evaluation.
- **Package name:** `sera` (self-evolving research agent), under `src/sera/`.
- **Commit after every task.** TDD: failing test first, minimal code, passing test.

### Shared type vocabulary (defined in Task 4 and Task 8; referenced everywhere)

```python
# Harness surfaces (Task 4)
SURFACES = (
    "lead_system_prompt", "subagent_system_prompt", "delegation_instruction",
    "complexity_scaling_rules", "search_strategy_instruction",
    "verification_citation_instruction", "failure_recovery_instruction",
)
# runtime_policy keys: "max_subagents", "tool_calls_per_subagent", "max_results", "recursion_limit"

FAILURE_TAGS = (
    "missing_citation", "shallow_coverage", "weak_source", "over_spawn",
    "duplicate_work", "unverified_claim", "off_topic",
)
```

---

### Task 1: Project scaffold, config, dependencies

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `src/sera/__init__.py`
- Create: `src/sera/config.py`
- Create: `tests/__init__.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `sera.config.Settings` (dataclass) with attrs `model_id: str`,
  `openrouter_api_key: str | None`, `openrouter_base_url: str`, `mock: bool`,
  `pass_threshold: float`, `runs_dir: pathlib.Path`, `cache_dir: pathlib.Path`,
  `data_dir: pathlib.Path`. Factory `sera.config.load_settings(*, mock: bool = False) -> Settings`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py
from sera.config import load_settings, Settings

def test_defaults_are_offline_safe(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("SERA_MODEL_ID", raising=False)
    s = load_settings(mock=True)
    assert isinstance(s, Settings)
    assert s.mock is True
    assert s.model_id == "z-ai/glm-5.2"
    assert s.openrouter_base_url == "https://openrouter.ai/api/v1"
    assert s.pass_threshold == 0.7
    assert s.runs_dir.name == "runs"

def test_reads_env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("SERA_MODEL_ID", "custom/model")
    s = load_settings()
    assert s.openrouter_api_key == "sk-test"
    assert s.model_id == "custom/model"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'sera'`

- [ ] **Step 3: Create `pyproject.toml`**

```toml
[project]
name = "sera"
version = "0.1.0"
description = "Self-evolving deep research agent"
requires-python = ">=3.11"
dependencies = [
    "deepagents",
    "langchain-openai",
    "langchain-core",
    "ddgs",
    "httpx",
    "beautifulsoup4",
]

[project.optional-dependencies]
dev = ["pytest"]

[project.scripts]
sera = "sera.cli:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/sera"]

[tool.pytest.ini_options]
pythonpath = ["src"]
```

- [ ] **Step 4: Create `.env.example`**

```bash
# Copy to .env and fill in. Required only for real (non-mock) runs.
OPENROUTER_API_KEY=sk-or-...
# Optional: override the model id (verify exact id at https://openrouter.ai/models)
SERA_MODEL_ID=z-ai/glm-5.2
```

- [ ] **Step 5: Create `src/sera/__init__.py` and `tests/__init__.py`**

```python
# src/sera/__init__.py
"""Self-evolving deep research agent."""
```

```python
# tests/__init__.py  (empty file)
```

- [ ] **Step 6: Create `src/sera/config.py`**

```python
import os
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    model_id: str
    openrouter_api_key: str | None
    openrouter_base_url: str
    mock: bool
    pass_threshold: float
    runs_dir: Path
    cache_dir: Path
    data_dir: Path


def load_settings(*, mock: bool = False) -> Settings:
    return Settings(
        model_id=os.environ.get("SERA_MODEL_ID", "z-ai/glm-5.2"),
        openrouter_api_key=os.environ.get("OPENROUTER_API_KEY"),
        openrouter_base_url="https://openrouter.ai/api/v1",
        mock=mock,
        pass_threshold=0.7,
        runs_dir=_ROOT / "runs",
        cache_dir=_ROOT / ".cache",
        data_dir=_ROOT / "data",
    )
```

- [ ] **Step 7: Install and run test to verify it passes**

Run: `pip install -e ".[dev]" && pytest tests/test_config.py -v`
Expected: PASS (2 passed)

- [ ] **Step 8: Commit**

```bash
git add pyproject.toml .env.example src/sera/__init__.py src/sera/config.py tests/__init__.py tests/test_config.py
git commit -m "feat: project scaffold, config, dependencies"
```

---

### Task 2: Model factory (OpenRouter GLM-5.2 + fake model for tests)

**Files:**
- Create: `src/sera/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: `sera.config.Settings`.
- Produces:
  - `sera.model.make_model(settings: Settings) -> BaseChatModel` — real OpenRouter
    `ChatOpenAI` when `settings.mock` is False.
  - `sera.model.make_fake_model(responses: list[str]) -> BaseChatModel` — cycles the
    given strings as message content; used by judge/propose tests.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_model.py
from sera.model import make_fake_model

def test_fake_model_cycles_responses():
    m = make_fake_model(["alpha", "beta"])
    out1 = m.invoke("hi").content
    out2 = m.invoke("hi").content
    assert out1 == "alpha"
    assert out2 == "beta"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_model.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'sera.model'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/sera/model.py
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from sera.config import Settings


def make_model(settings: Settings) -> BaseChatModel:
    """The single fixed model M used for agents, judge, and proposer."""
    if settings.mock:
        # Deterministic stand-in; real callers in mock mode should inject scripted
        # fakes via make_fake_model. This default avoids accidental network use.
        return FakeListChatModel(responses=["mock-response"])
    if not settings.openrouter_api_key:
        raise RuntimeError("OPENROUTER_API_KEY is required for non-mock runs")
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.model_id,
        base_url=settings.openrouter_base_url,
        api_key=settings.openrouter_api_key,
        temperature=0.0,
    )


def make_fake_model(responses: list[str]) -> BaseChatModel:
    """A fake chat model that cycles `responses` as message content."""
    return FakeListChatModel(responses=responses)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_model.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sera/model.py tests/test_model.py
git commit -m "feat: model factory for OpenRouter GLM-5.2 and fake test model"
```

---

### Task 3: Web search tools (DuckDuckGo + fetch) with caching and mock corpus

**Files:**
- Create: `src/sera/tools/__init__.py`
- Create: `src/sera/tools/search.py`
- Test: `tests/test_search.py`

**Interfaces:**
- Consumes: `sera.config.Settings`.
- Produces:
  - `sera.tools.search.SearchResult` dataclass: `title: str`, `url: str`, `snippet: str`.
  - `sera.tools.search.web_search(query: str, *, max_results: int, cache_dir: Path, backend) -> list[SearchResult]`.
  - `sera.tools.search.fetch_page(url: str, *, cache_dir: Path, backend) -> str`.
  - `sera.tools.search.LiveBackend` and `sera.tools.search.MockBackend(corpus: dict)`
    — `backend.search(query, max_results) -> list[SearchResult]` and
    `backend.fetch(url) -> str`.
  - `sera.tools.search.make_tools(settings, backend) -> list` — returns two
    `langchain_core.tools` `@tool` callables (`web_search`, `fetch_page`) bound to the
    backend + cache, ready to pass to `create_deep_agent`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_search.py
from pathlib import Path
from sera.tools.search import web_search, fetch_page, MockBackend, SearchResult

CORPUS = {
    "python gil": [SearchResult("GIL", "https://ex.com/gil", "the global lock")],
    "https://ex.com/gil": "The GIL is a mutex protecting Python objects.",
}

def test_mock_search_returns_results(tmp_path: Path):
    be = MockBackend(CORPUS)
    out = web_search("python gil", max_results=5, cache_dir=tmp_path, backend=be)
    assert out[0].url == "https://ex.com/gil"

def test_fetch_is_cached(tmp_path: Path):
    be = MockBackend(CORPUS)
    first = fetch_page("https://ex.com/gil", cache_dir=tmp_path, backend=be)
    be.corpus["https://ex.com/gil"] = "CHANGED"  # cache should shadow this
    second = fetch_page("https://ex.com/gil", cache_dir=tmp_path, backend=be)
    assert first == second == "The GIL is a mutex protecting Python objects."
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_search.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'sera.tools'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/sera/tools/__init__.py
```

```python
# src/sera/tools/search.py
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from langchain_core.tools import tool


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


class LiveBackend:
    def search(self, query: str, max_results: int) -> list[SearchResult]:
        from ddgs import DDGS

        with DDGS() as ddgs:
            rows = ddgs.text(query, max_results=max_results)
        return [
            SearchResult(r.get("title", ""), r.get("href", ""), r.get("body", ""))
            for r in rows
        ]

    def fetch(self, url: str) -> str:
        import httpx
        from bs4 import BeautifulSoup

        resp = httpx.get(url, timeout=20.0, follow_redirects=True)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = " ".join(soup.get_text(separator=" ").split())
        return text[:8000]


class MockBackend:
    def __init__(self, corpus: dict):
        self.corpus = corpus

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        return list(self.corpus.get(query, []))[:max_results]

    def fetch(self, url: str) -> str:
        return self.corpus.get(url, "")


def _cache_path(cache_dir: Path, kind: str, key: str) -> Path:
    digest = hashlib.sha256(f"{kind}:{key}".encode()).hexdigest()[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{kind}-{digest}.json"


def web_search(query, *, max_results, cache_dir, backend) -> list[SearchResult]:
    path = _cache_path(cache_dir, "search", f"{query}|{max_results}")
    if path.exists():
        return [SearchResult(**r) for r in json.loads(path.read_text())]
    results = backend.search(query, max_results)
    path.write_text(json.dumps([asdict(r) for r in results]))
    return results


def fetch_page(url, *, cache_dir, backend) -> str:
    path = _cache_path(cache_dir, "fetch", url)
    if path.exists():
        return json.loads(path.read_text())["text"]
    text = backend.fetch(url)
    path.write_text(json.dumps({"text": text}))
    return text


def make_tools(settings, backend) -> list:
    cache_dir = settings.cache_dir
    max_results = 8

    @tool
    def web_search_tool(query: str) -> str:
        """Search the web (DuckDuckGo). Returns titled results with URLs and snippets."""
        results = web_search(query, max_results=max_results, cache_dir=cache_dir, backend=backend)
        return "\n\n".join(f"{r.title}\n{r.url}\n{r.snippet}" for r in results) or "No results."

    @tool
    def fetch_page_tool(url: str) -> str:
        """Fetch a URL and return its readable text (truncated)."""
        return fetch_page(url, cache_dir=cache_dir, backend=backend) or "Empty page."

    return [web_search_tool, fetch_page_tool]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_search.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/sera/tools/__init__.py src/sera/tools/search.py tests/test_search.py
git commit -m "feat: DuckDuckGo search + fetch tools with caching and mock backend"
```

---

### Task 4: Harness schema (dataclass, serialization, hash)

**Files:**
- Create: `src/sera/harness/__init__.py`
- Create: `src/sera/harness/schema.py`
- Test: `tests/test_harness_schema.py`

**Interfaces:**
- Produces:
  - `sera.harness.schema.Harness` frozen dataclass with fields: the 7 string surfaces
    in `SURFACES` plus `runtime_policy: dict`.
  - `Harness.to_dict() -> dict`, `Harness.from_dict(d: dict) -> Harness`.
  - `Harness.harness_hash() -> str` (stable sha256 over canonical JSON, 12 hex chars).
  - `sera.harness.schema.SURFACES: tuple[str, ...]`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_harness_schema.py
from sera.harness.schema import Harness, SURFACES

def _h(**over):
    base = {s: f"text-{s}" for s in SURFACES}
    base["runtime_policy"] = {"max_subagents": 3, "tool_calls_per_subagent": 8,
                              "max_results": 8, "recursion_limit": 50}
    base.update(over)
    return Harness(**base)

def test_roundtrip():
    h = _h()
    assert Harness.from_dict(h.to_dict()) == h

def test_hash_is_stable_and_sensitive():
    h1 = _h()
    h2 = _h()
    h3 = _h(delegation_instruction="different")
    assert h1.harness_hash() == h2.harness_hash()
    assert h1.harness_hash() != h3.harness_hash()
    assert len(h1.harness_hash()) == 12
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_harness_schema.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/sera/harness/__init__.py
```

```python
# src/sera/harness/schema.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_harness_schema.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/sera/harness/__init__.py src/sera/harness/schema.py tests/test_harness_schema.py
git commit -m "feat: Harness schema with serialization and stable hash"
```

---

### Task 5: Initial minimal harness `h₀`

**Files:**
- Create: `src/sera/harness/h0.py`
- Test: `tests/test_h0.py`

**Interfaces:**
- Consumes: `Harness`, `SURFACES`.
- Produces: `sera.harness.h0.initial_harness() -> Harness`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_h0.py
from sera.harness.h0 import initial_harness
from sera.harness.schema import Harness, SURFACES

def test_h0_is_valid_harness():
    h = initial_harness()
    assert isinstance(h, Harness)
    for s in SURFACES:
        assert isinstance(getattr(h, s), str) and getattr(h, s).strip()
    assert h.runtime_policy["max_subagents"] >= 1

def test_h0_hash_stable_across_calls():
    assert initial_harness().harness_hash() == initial_harness().harness_hash()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_h0.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_h0.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/sera/harness/h0.py tests/test_h0.py
git commit -m "feat: minimal initial harness h0"
```

---

### Task 6: Harness builder → DeepAgents agent

**Files:**
- Create: `src/sera/harness/builder.py`
- Test: `tests/test_builder.py`

**Interfaces:**
- Consumes: `Harness`, `sera.tools.search.make_tools`, `create_deep_agent`.
- Produces:
  - `sera.harness.builder.compose_lead_prompt(h: Harness) -> str` (pure).
  - `sera.harness.builder.compose_subagent_prompt(h: Harness) -> str` (pure).
  - `sera.harness.builder.build_subagent_def(h: Harness, tools: list) -> dict` →
    `{"name": "researcher", "description": ..., "system_prompt": ..., "tools": tools}`.
  - `sera.harness.builder.build_research_agent(h: Harness, *, model, tools) -> object`
    (a compiled deep agent).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_builder.py
from sera.harness.builder import compose_lead_prompt, build_subagent_def
from sera.harness.h0 import initial_harness

def test_lead_prompt_includes_all_surfaces():
    h = initial_harness()
    prompt = compose_lead_prompt(h)
    assert h.lead_system_prompt in prompt
    assert h.delegation_instruction in prompt
    assert h.complexity_scaling_rules in prompt
    assert "max_subagents" in prompt or str(h.runtime_policy["max_subagents"]) in prompt

def test_subagent_def_schema():
    h = initial_harness()
    sa = build_subagent_def(h, tools=[])
    assert sa["name"] == "researcher"
    assert set(["name", "description", "system_prompt", "tools"]).issubset(sa)
    assert h.subagent_system_prompt in sa["system_prompt"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_builder.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/sera/harness/builder.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_builder.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/sera/harness/builder.py tests/test_builder.py
git commit -m "feat: compose harness surfaces into a DeepAgents agent"
```

---

### Task 7: Harness lineage registry

**Files:**
- Create: `src/sera/harness/registry.py`
- Test: `tests/test_registry.py`

**Interfaces:**
- Consumes: `Harness`.
- Produces:
  - `sera.harness.registry.save_harness(h: Harness, round_idx: int, runs_dir: Path) -> Path`
    writes `runs_dir/lineage/h{round_idx}.json`.
  - `sera.harness.registry.load_harness(path: Path) -> Harness`.
  - `sera.harness.registry.append_audit(record: dict, runs_dir: Path) -> None`
    appends a JSON line to `runs_dir/lineage/audit.jsonl`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_registry.py
from sera.harness.registry import save_harness, load_harness, append_audit
from sera.harness.h0 import initial_harness

def test_save_load_roundtrip(tmp_path):
    h = initial_harness()
    p = save_harness(h, 0, tmp_path)
    assert p.name == "h0.json"
    assert load_harness(p) == h

def test_append_audit_writes_jsonl(tmp_path):
    append_audit({"round": 0, "decision": "accept"}, tmp_path)
    append_audit({"round": 0, "decision": "reject"}, tmp_path)
    lines = (tmp_path / "lineage" / "audit.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_registry.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/sera/harness/registry.py
import json
from pathlib import Path

from sera.harness.schema import Harness


def _lineage_dir(runs_dir: Path) -> Path:
    d = runs_dir / "lineage"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_harness(h: Harness, round_idx: int, runs_dir: Path) -> Path:
    path = _lineage_dir(runs_dir) / f"h{round_idx}.json"
    path.write_text(json.dumps(h.to_dict(), indent=2, sort_keys=True))
    return path


def load_harness(path: Path) -> Harness:
    return Harness.from_dict(json.loads(Path(path).read_text()))


def append_audit(record: dict, runs_dir: Path) -> None:
    path = _lineage_dir(runs_dir) / "audit.jsonl"
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_registry.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/sera/harness/registry.py tests/test_registry.py
git commit -m "feat: harness lineage registry (save/load/audit)"
```

---

### Task 8: Research run (trace + report) with output caching and injectable runner

**Files:**
- Create: `src/sera/research/__init__.py`
- Create: `src/sera/research/run.py`
- Test: `tests/test_run.py`

**Interfaces:**
- Consumes: `Harness`, `sera.harness.builder.build_research_agent`.
- Produces:
  - `sera.research.run.Trace` dataclass: `num_subagents: int`, `tool_calls: int`,
    `queries: list[str]`, `sources: list[str]`, `files: dict[str, str]`.
  - `sera.research.run.RunResult` dataclass: `report: str`, `trace: Trace`.
  - `sera.research.run.run_research(question_id, question, harness, *, model, tools,
    cache_dir, runner=None) -> RunResult`. `runner` is an optional callable
    `(question, harness, model, tools) -> RunResult`; when `None`, the default
    DeepAgents runner is used. Result is cached on disk keyed by
    `(harness.harness_hash(), question_id)`.
  - `sera.research.run.deepagents_runner(question, harness, model, tools) -> RunResult`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_run.py
from sera.research.run import run_research, RunResult, Trace
from sera.harness.h0 import initial_harness

def make_runner(calls):
    def runner(question, harness, model, tools):
        calls.append(question)
        return RunResult(report=f"REPORT for {question}",
                         trace=Trace(2, 5, ["q1"], ["https://s"], {"report.md": "x"}))
    return runner

def test_run_uses_injected_runner(tmp_path):
    calls = []
    res = run_research("q1", "What is X?", initial_harness(), model=None, tools=[],
                       cache_dir=tmp_path, runner=make_runner(calls))
    assert res.report == "REPORT for What is X?"
    assert res.trace.num_subagents == 2
    assert calls == ["What is X?"]

def test_run_is_cached_by_harness_and_question(tmp_path):
    calls = []
    runner = make_runner(calls)
    h = initial_harness()
    run_research("q1", "What is X?", h, model=None, tools=[], cache_dir=tmp_path, runner=runner)
    run_research("q1", "What is X?", h, model=None, tools=[], cache_dir=tmp_path, runner=runner)
    assert len(calls) == 1  # second call served from cache
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_run.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/sera/research/__init__.py
```

```python
# src/sera/research/run.py
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from sera.harness.schema import Harness


@dataclass
class Trace:
    num_subagents: int = 0
    tool_calls: int = 0
    queries: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    files: dict = field(default_factory=dict)


@dataclass
class RunResult:
    report: str
    trace: Trace


def _cache_path(cache_dir: Path, harness: Harness, question_id: str) -> Path:
    d = cache_dir / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{harness.harness_hash()}-{question_id}.json"


def run_research(question_id, question, harness, *, model, tools, cache_dir, runner=None) -> RunResult:
    path = _cache_path(cache_dir, harness, question_id)
    if path.exists():
        raw = json.loads(path.read_text())
        return RunResult(report=raw["report"], trace=Trace(**raw["trace"]))
    runner = runner or deepagents_runner
    result = runner(question, harness, model, tools)
    path.write_text(json.dumps({"report": result.report, "trace": asdict(result.trace)}))
    return result


def deepagents_runner(question, harness, model, tools) -> RunResult:
    from sera.harness.builder import build_research_agent

    agent = build_research_agent(harness, model=model, tools=tools)
    config = {"recursion_limit": harness.runtime_policy["recursion_limit"]}
    out = agent.invoke({"messages": [{"role": "user", "content": question}]}, config=config)
    messages = out.get("messages", [])
    report = _extract_report(out, messages)
    trace = _extract_trace(out, messages)
    return RunResult(report=report, trace=trace)


def _extract_report(out, messages) -> str:
    files = out.get("files") or {}
    if "report.md" in files:
        return files["report.md"]
    for m in reversed(messages):
        content = getattr(m, "content", "")
        if isinstance(content, str) and content.strip():
            return content
    return ""


def _extract_trace(out, messages) -> Trace:
    files = out.get("files") or {}
    tool_calls, queries, sources, subagents = 0, [], [], 0
    for m in messages:
        for call in getattr(m, "tool_calls", []) or []:
            tool_calls += 1
            name = call.get("name", "")
            args = call.get("args", {}) or {}
            if name == "task":
                subagents += 1
            if name in ("web_search_tool", "web_search") and "query" in args:
                queries.append(args["query"])
            if name in ("fetch_page_tool", "fetch_page") and "url" in args:
                sources.append(args["url"])
    return Trace(num_subagents=subagents, tool_calls=tool_calls,
                 queries=queries, sources=sources, files=dict(files))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_run.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/sera/research/__init__.py src/sera/research/run.py tests/test_run.py
git commit -m "feat: research run with trace extraction, caching, injectable runner"
```

---

### Task 9: Tasks dataset + loader

**Files:**
- Create: `data/tasks.json`
- Create: `src/sera/eval/__init__.py`
- Create: `src/sera/eval/tasks.py`
- Test: `tests/test_tasks.py`

**Interfaces:**
- Consumes: `sera.config.Settings`.
- Produces:
  - `sera.eval.tasks.Task` dataclass: `id: str`, `question: str`,
    `key_points: list[str]`, `split: str` (`"in"` or `"out"`).
  - `sera.eval.tasks.load_tasks(data_dir: Path) -> list[Task]`.
  - `sera.eval.tasks.split(tasks, name) -> list[Task]`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_tasks.py
from pathlib import Path
from sera.eval.tasks import load_tasks, split, Task

def test_load_and_split():
    tasks = load_tasks(Path("data"))
    assert all(isinstance(t, Task) for t in tasks)
    assert all(t.split in ("in", "out") for t in tasks)
    assert all(t.key_points for t in tasks)
    in_tasks = split(tasks, "in")
    out_tasks = split(tasks, "out")
    assert len(in_tasks) >= 4 and len(out_tasks) >= 3
    assert {t.id for t in in_tasks}.isdisjoint({t.id for t in out_tasks})
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tasks.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Create `data/tasks.json`** (10 tasks: 6 in, 4 out)

```json
[
  {"id": "in1", "split": "in",
   "question": "What is the Python GIL and why does it limit CPU-bound multithreading?",
   "key_points": ["GIL is a mutex over the interpreter", "only one thread runs Python bytecode at a time", "limits CPU-bound parallelism", "I/O-bound threads still benefit"]},
  {"id": "in2", "split": "in",
   "question": "Compare HTTP/1.1 and HTTP/2 in terms of multiplexing and head-of-line blocking.",
   "key_points": ["HTTP/1.1 one request per connection / pipelining issues", "HTTP/2 multiplexes streams over one connection", "HTTP/2 reduces app-layer HOL blocking", "TCP-level HOL blocking remains in HTTP/2"]},
  {"id": "in3", "split": "in",
   "question": "What are the main causes of the 2008 financial crisis?",
   "key_points": ["subprime mortgage lending", "mortgage-backed securities and CDOs", "housing bubble collapse", "excessive leverage / Lehman collapse"]},
  {"id": "in4", "split": "in",
   "question": "Explain how vaccines train the adaptive immune system.",
   "key_points": ["antigen exposure without disease", "B cells produce antibodies", "T cell response", "memory cells enable faster future response"]},
  {"id": "in5", "split": "in",
   "question": "What is retrieval-augmented generation (RAG) and what problem does it solve?",
   "key_points": ["retrieves external documents", "grounds LLM responses in sources", "reduces hallucination", "avoids retraining for new knowledge"]},
  {"id": "in6", "split": "in",
   "question": "Summarize the causes and effects of ocean acidification.",
   "key_points": ["CO2 absorbed by oceans", "forms carbonic acid / lowers pH", "harms shell-forming organisms", "threatens coral reefs and food chains"]},
  {"id": "out1", "split": "out",
   "question": "What is the difference between TCP and UDP, and when is each preferred?",
   "key_points": ["TCP connection-oriented reliable ordered", "UDP connectionless unreliable low-latency", "TCP for files/web", "UDP for streaming/gaming/DNS"]},
  {"id": "out2", "split": "out",
   "question": "Explain the greenhouse effect and the role of CO2.",
   "key_points": ["greenhouse gases trap infrared radiation", "CO2 is a major greenhouse gas", "human emissions raise CO2", "leads to global warming"]},
  {"id": "out3", "split": "out",
   "question": "What caused the dot-com bubble and how did it burst?",
   "key_points": ["speculative investment in internet companies", "overvaluation without profits", "Fed rate hikes / loss of confidence", "Nasdaq crash 2000-2002"]},
  {"id": "out4", "split": "out",
   "question": "How does the CRISPR-Cas9 system edit genes?",
   "key_points": ["guide RNA targets a DNA sequence", "Cas9 cuts double-stranded DNA", "cell repair introduces edits", "enables precise gene modification"]}
]
```

- [ ] **Step 4: Write minimal implementation**

```python
# src/sera/eval/__init__.py
```

```python
# src/sera/eval/tasks.py
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task:
    id: str
    question: str
    key_points: tuple
    split: str


def load_tasks(data_dir: Path) -> list:
    rows = json.loads((Path(data_dir) / "tasks.json").read_text())
    return [Task(r["id"], r["question"], tuple(r["key_points"]), r["split"]) for r in rows]


def split(tasks: list, name: str) -> list:
    return [t for t in tasks if t.split == name]
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_tasks.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add data/tasks.json src/sera/eval/__init__.py src/sera/eval/tasks.py tests/test_tasks.py
git commit -m "feat: research task dataset with key-point rubrics and splits"
```

---

### Task 10: LLM-as-judge (scoring, pass/fail, failure tags) with strict parsing

**Files:**
- Create: `src/sera/eval/judge.py`
- Test: `tests/test_judge.py`

**Interfaces:**
- Consumes: `Task`, `RunResult`, the fixed model, `FAILURE_TAGS`.
- Produces:
  - `sera.eval.judge.Judgment` dataclass: `score: float`, `passed: bool`,
    `failure_tags: list[str]`, `evidence: dict`.
  - `sera.eval.judge.FAILURE_TAGS: tuple[str, ...]`.
  - `sera.eval.judge.build_judge_prompt(task, result) -> str` (pure).
  - `sera.eval.judge.parse_judgment(raw: str, *, threshold: float) -> Judgment`
    — parses model JSON, clamps score to [0,1], drops tags not in `FAILURE_TAGS`,
    sets `passed = score >= threshold`. Raises `ValueError` on unparseable JSON.
  - `sera.eval.judge.judge_report(task, result, *, model, threshold) -> Judgment`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_judge.py
import pytest
from sera.eval.judge import parse_judgment, build_judge_prompt, judge_report, Judgment
from sera.eval.tasks import Task
from sera.research.run import RunResult, Trace
from sera.model import make_fake_model

TASK = Task("in1", "What is X?", ("point a", "point b"), "in")
RESULT = RunResult("a report", Trace(2, 5, [], ["https://s"], {}))

def test_parse_clamps_and_filters_tags():
    raw = '{"score": 1.4, "failure_tags": ["weak_source", "bogus"], "evidence": {"weak_source": "x"}}'
    j = parse_judgment(raw, threshold=0.7)
    assert j.score == 1.0 and j.passed is True
    assert j.failure_tags == ["weak_source"]

def test_parse_below_threshold_fails():
    j = parse_judgment('{"score": 0.5, "failure_tags": ["shallow_coverage"]}', threshold=0.7)
    assert j.passed is False

def test_parse_rejects_garbage():
    with pytest.raises(ValueError):
        parse_judgment("not json", threshold=0.7)

def test_prompt_includes_key_points_and_report():
    p = build_judge_prompt(TASK, RESULT)
    assert "point a" in p and "a report" in p

def test_judge_report_uses_model():
    model = make_fake_model(['{"score": 0.9, "failure_tags": []}'])
    j = judge_report(TASK, RESULT, model=model, threshold=0.7)
    assert isinstance(j, Judgment) and j.passed is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_judge.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/sera/eval/judge.py
import json
import re
from dataclasses import dataclass, field

FAILURE_TAGS = (
    "missing_citation", "shallow_coverage", "weak_source", "over_spawn",
    "duplicate_work", "unverified_claim", "off_topic",
)


@dataclass
class Judgment:
    score: float
    passed: bool
    failure_tags: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)


def build_judge_prompt(task, result) -> str:
    key_points = "\n".join(f"- {k}" for k in task.key_points)
    sources = "\n".join(result.trace.sources) or "(none recorded)"
    return f"""You are a strict research-quality judge. Score the report 0.0-1.0.

Question:
{task.question}

Expected key points (rubric):
{key_points}

Sources used by the agent:
{sources}

Report to evaluate:
{result.report}

Judge on: factual accuracy, citation accuracy, completeness vs key points,
source quality, and tool efficiency. Assign failure tags ONLY from this set:
{", ".join(FAILURE_TAGS)}.

Respond with ONLY a JSON object:
{{"score": <float 0-1>, "failure_tags": [<tags>], "evidence": {{<tag>: <reason>}}}}"""


def parse_judgment(raw: str, *, threshold: float) -> Judgment:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in judge output: {raw!r}")
    data = json.loads(match.group(0))
    score = max(0.0, min(1.0, float(data.get("score", 0.0))))
    tags = [t for t in data.get("failure_tags", []) if t in FAILURE_TAGS]
    evidence = {k: v for k, v in (data.get("evidence", {}) or {}).items() if k in FAILURE_TAGS}
    return Judgment(score=score, passed=score >= threshold, failure_tags=tags, evidence=evidence)


def judge_report(task, result, *, model, threshold) -> Judgment:
    raw = model.invoke(build_judge_prompt(task, result)).content
    return parse_judgment(raw, threshold=threshold)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_judge.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add src/sera/eval/judge.py tests/test_judge.py
git commit -m "feat: LLM-as-judge with strict parsing, tag filtering, threshold"
```

---

### Task 11: EVALUATE — run a harness over a split and count passes

**Files:**
- Create: `src/sera/eval/evaluate.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `Task`, `run_research`, `judge_report`, `Harness`.
- Produces:
  - `sera.eval.evaluate.TraceRecord` dataclass: `task: Task`, `result: RunResult`,
    `judgment: Judgment` (this is the paper's `r_i = (x, τ, y, z)`).
  - `sera.eval.evaluate.SplitResult` dataclass: `records: list[TraceRecord]`,
    `passed: int`, `total: int`.
  - `sera.eval.evaluate.evaluate(harness, tasks, *, model, tools, cache_dir, threshold,
    runner=None) -> SplitResult`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_evaluate.py
from sera.eval.evaluate import evaluate, SplitResult, TraceRecord
from sera.eval.tasks import Task
from sera.research.run import RunResult, Trace
from sera.model import make_fake_model
from sera.harness.h0 import initial_harness

TASKS = [Task("a", "Qa", ("k",), "in"), Task("b", "Qb", ("k",), "in")]

def runner(question, harness, model, tools):
    return RunResult(f"report {question}", Trace(1, 2, [], [], {}))

def test_evaluate_counts_passes(tmp_path):
    # judge passes 'a', fails 'b'
    model = make_fake_model(['{"score": 0.9, "failure_tags": []}',
                             '{"score": 0.4, "failure_tags": ["shallow_coverage"]}'])
    res = evaluate(initial_harness(), TASKS, model=model, tools=[],
                   cache_dir=tmp_path, threshold=0.7, runner=runner)
    assert isinstance(res, SplitResult)
    assert res.total == 2 and res.passed == 1
    assert len(res.records) == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_evaluate.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/sera/eval/evaluate.py
from dataclasses import dataclass

from sera.eval.judge import judge_report
from sera.research.run import run_research


@dataclass
class TraceRecord:
    task: object
    result: object
    judgment: object


@dataclass
class SplitResult:
    records: list
    passed: int
    total: int


def evaluate(harness, tasks, *, model, tools, cache_dir, threshold, runner=None) -> SplitResult:
    records = []
    for task in tasks:
        result = run_research(task.id, task.question, harness, model=model, tools=tools,
                              cache_dir=cache_dir, runner=runner)
        judgment = judge_report(task, result, model=model, threshold=threshold)
        records.append(TraceRecord(task=task, result=result, judgment=judgment))
    passed = sum(1 for r in records if r.judgment.passed)
    return SplitResult(records=records, passed=passed, total=len(records))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_evaluate.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sera/eval/evaluate.py tests/test_evaluate.py
git commit -m "feat: EVALUATE a harness over a split with pass counting"
```

---

### Task 12: Weakness mining — failure signatures, clustering, evidence bundle

**Files:**
- Create: `src/sera/evolve/__init__.py`
- Create: `src/sera/evolve/mine.py`
- Test: `tests/test_mine.py`

**Interfaces:**
- Consumes: `TraceRecord`, `FAILURE_TAGS`.
- Produces:
  - `sera.evolve.mine.failure_signature(record) -> tuple` =
    `(primary_tag, causal_status, mechanism)` where `primary_tag` is the first tag,
    `causal_status` is `"agent"` if the trace shows action (`tool_calls > 0`) else
    `"setup"`, and `mechanism` mirrors `primary_tag`. Returns `None` if the record passed.
  - `sera.evolve.mine.Cluster` dataclass: `signature: tuple`, `support: int`,
    `mechanism: str`, `examples: list` (task ids).
  - `sera.evolve.mine.build_evidence_bundle(records) -> list[Cluster]` — clusters failed
    records by exact signature, ranked by support descending.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_mine.py
from sera.evolve.mine import failure_signature, build_evidence_bundle, Cluster
from sera.eval.evaluate import TraceRecord
from sera.eval.judge import Judgment
from sera.research.run import RunResult, Trace
from sera.eval.tasks import Task

def rec(tid, score, tags, tool_calls=3):
    return TraceRecord(Task(tid, "Q", ("k",), "in"),
                       RunResult("r", Trace(1, tool_calls, [], [], {})),
                       Judgment(score, score >= 0.7, list(tags), {}))

def test_passing_record_has_no_signature():
    assert failure_signature(rec("a", 0.9, [])) is None

def test_signature_uses_primary_tag_and_causal_status():
    assert failure_signature(rec("a", 0.4, ["weak_source"], 5)) == ("weak_source", "agent", "weak_source")
    assert failure_signature(rec("b", 0.4, ["shallow_coverage"], 0)) == ("shallow_coverage", "setup", "shallow_coverage")

def test_bundle_clusters_and_ranks_by_support():
    records = [rec("a", 0.4, ["weak_source"]), rec("b", 0.4, ["weak_source"]),
               rec("c", 0.4, ["shallow_coverage"]), rec("d", 0.9, [])]
    bundle = build_evidence_bundle(records)
    assert isinstance(bundle[0], Cluster)
    assert bundle[0].mechanism == "weak_source" and bundle[0].support == 2
    assert sorted(bundle[0].examples) == ["a", "b"]
    assert bundle[1].support == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_mine.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/sera/evolve/__init__.py
```

```python
# src/sera/evolve/mine.py
from collections import defaultdict
from dataclasses import dataclass, field


def failure_signature(record):
    if record.judgment.passed or not record.judgment.failure_tags:
        return None
    primary = record.judgment.failure_tags[0]
    causal = "agent" if record.result.trace.tool_calls > 0 else "setup"
    return (primary, causal, primary)


@dataclass
class Cluster:
    signature: tuple
    support: int
    mechanism: str
    examples: list = field(default_factory=list)


def build_evidence_bundle(records) -> list:
    groups = defaultdict(list)
    for r in records:
        sig = failure_signature(r)
        if sig is not None:
            groups[sig].append(r.task.id)
    clusters = [
        Cluster(signature=sig, support=len(ids), mechanism=sig[2], examples=ids)
        for sig, ids in groups.items()
    ]
    clusters.sort(key=lambda c: c.support, reverse=True)
    return clusters
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_mine.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/sera/evolve/__init__.py src/sera/evolve/mine.py tests/test_mine.py
git commit -m "feat: weakness mining via deterministic failure signatures + clustering"
```

---

### Task 13: Harness proposal — edit schema, apply, parallel diverse proposals

**Files:**
- Create: `src/sera/evolve/propose.py`
- Test: `tests/test_propose.py`

**Interfaces:**
- Consumes: `Harness`, `SURFACES`, `Cluster`, the fixed model.
- Produces:
  - `sera.evolve.propose.HarnessEdit` dataclass: `surface: str`, `new_value: str`,
    `audit: dict`.
  - `sera.evolve.propose.apply_edit(harness, edit) -> Harness` — returns a new Harness
    with one surface replaced. Raises `ValueError` if `edit.surface not in SURFACES`.
  - `sera.evolve.propose.parse_edit(raw: str) -> HarnessEdit` — parses proposer JSON;
    raises `ValueError` on bad JSON or unknown surface.
  - `sera.evolve.propose.build_proposer_prompt(harness, bundle, *, avoid: list[str]) -> str`.
  - `sera.evolve.propose.parallel_propose(harness, bundle, *, model, k) -> list[HarnessEdit]`
    — calls the model `k` times, dedupes edits by `surface` (keeps first), returns valid ones.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_propose.py
import pytest
from sera.evolve.propose import (HarnessEdit, apply_edit, parse_edit,
                                  build_proposer_prompt, parallel_propose)
from sera.evolve.mine import Cluster
from sera.harness.h0 import initial_harness
from sera.model import make_fake_model

def test_apply_edit_replaces_one_surface():
    h = initial_harness()
    h2 = apply_edit(h, HarnessEdit("delegation_instruction", "NEW RULE", {"x": 1}))
    assert h2.delegation_instruction == "NEW RULE"
    assert h2.lead_system_prompt == h.lead_system_prompt
    assert h2 is not h

def test_apply_edit_rejects_unknown_surface():
    with pytest.raises(ValueError):
        apply_edit(initial_harness(), HarnessEdit("bogus", "x", {}))

def test_parse_edit_rejects_unknown_surface():
    with pytest.raises(ValueError):
        parse_edit('{"surface": "bogus", "new_value": "x", "audit": {}}')

def test_proposer_prompt_mentions_top_mechanism():
    bundle = [Cluster(("weak_source", "agent", "weak_source"), 3, "weak_source", ["a"])]
    p = build_proposer_prompt(initial_harness(), bundle, avoid=[])
    assert "weak_source" in p

def test_parallel_propose_dedupes_by_surface():
    edits = [
        '{"surface": "search_strategy_instruction", "new_value": "A", "audit": {}}',
        '{"surface": "search_strategy_instruction", "new_value": "B", "audit": {}}',
        '{"surface": "delegation_instruction", "new_value": "C", "audit": {}}',
    ]
    model = make_fake_model(edits)
    bundle = [Cluster(("weak_source", "agent", "weak_source"), 1, "weak_source", ["a"])]
    out = parallel_propose(initial_harness(), bundle, model=model, k=3)
    surfaces = [e.surface for e in out]
    assert surfaces == ["search_strategy_instruction", "delegation_instruction"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_propose.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/sera/evolve/propose.py
import json
import re
from dataclasses import dataclass, field, replace

from sera.harness.schema import SURFACES


@dataclass
class HarnessEdit:
    surface: str
    new_value: str
    audit: dict = field(default_factory=dict)


def apply_edit(harness, edit) -> object:
    if edit.surface not in SURFACES:
        raise ValueError(f"unknown surface: {edit.surface}")
    return replace(harness, **{edit.surface: edit.new_value})


def parse_edit(raw: str) -> HarnessEdit:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in proposer output: {raw!r}")
    data = json.loads(match.group(0))
    surface = data.get("surface")
    if surface not in SURFACES:
        raise ValueError(f"unknown or missing surface: {surface}")
    return HarnessEdit(surface=surface, new_value=str(data.get("new_value", "")),
                       audit=data.get("audit", {}) or {})


def build_proposer_prompt(harness, bundle, *, avoid) -> str:
    top = bundle[0] if bundle else None
    mech = top.mechanism if top else "general"
    patterns = "\n".join(f"- {c.mechanism} (support {c.support}, tasks {c.examples})" for c in bundle) or "- none"
    editable = "\n".join(f"- {s}: {getattr(harness, s)!r}" for s in SURFACES)
    avoided = ", ".join(avoid) or "(none)"
    return f"""You are improving your OWN research-agent harness. Propose ONE minimal edit
to ONE editable surface that addresses the dominant failure mechanism: {mech}.

Observed failure patterns (clustered, evaluator-grounded):
{patterns}

Editable surfaces (current values):
{editable}

Constraints:
- Edit exactly ONE surface. Keep it minimal and targeted; do not rewrite everything.
- Do not propose edits to these already-tried surfaces this round: {avoided}.
- Preserve unrelated behavior.

Respond with ONLY a JSON object:
{{"surface": "<one of the surface names>", "new_value": "<full replacement text>",
  "audit": {{"target": "{mech}", "expected_effect": "...", "risks": "..."}}}}"""


def parallel_propose(harness, bundle, *, model, k) -> list:
    edits, seen, avoid = [], set(), []
    for _ in range(k):
        raw = model.invoke(build_proposer_prompt(harness, bundle, avoid=avoid)).content
        try:
            edit = parse_edit(raw)
        except ValueError:
            continue
        if edit.surface in seen:
            continue
        seen.add(edit.surface)
        avoid.append(edit.surface)
        edits.append(edit)
    return edits
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_propose.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add src/sera/evolve/propose.py tests/test_propose.py
git commit -m "feat: harness proposal (edit schema, apply, diverse parallel proposals)"
```

---

### Task 14: Validation — acceptance rule and non-conflicting merge

**Files:**
- Create: `src/sera/evolve/validate.py`
- Test: `tests/test_validate.py`

**Interfaces:**
- Consumes: `Harness`, `HarnessEdit`, `apply_edit`.
- Produces:
  - `sera.evolve.validate.accept(delta_in: int, delta_ho: int) -> bool` — the verbatim
    acceptance rule.
  - `sera.evolve.validate.merge_accepted(harness, edits) -> Harness` — applies all
    accepted edits; if two edits target the same surface, only the first is applied
    (conflict avoidance).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_validate.py
from sera.evolve.validate import accept, merge_accepted
from sera.evolve.propose import HarnessEdit
from sera.harness.h0 import initial_harness

def test_acceptance_rule():
    assert accept(1, 0) is True       # improves in, holds ho
    assert accept(0, 1) is True       # holds in, improves ho
    assert accept(0, 0) is False      # no improvement
    assert accept(2, -1) is False     # degrades ho
    assert accept(-1, 3) is False     # degrades in

def test_merge_applies_nonconflicting_and_skips_conflicts():
    h = initial_harness()
    edits = [HarnessEdit("delegation_instruction", "D", {}),
             HarnessEdit("search_strategy_instruction", "S", {}),
             HarnessEdit("delegation_instruction", "D2", {})]  # conflict, skipped
    merged = merge_accepted(h, edits)
    assert merged.delegation_instruction == "D"
    assert merged.search_strategy_instruction == "S"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_validate.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/sera/evolve/validate.py
from sera.evolve.propose import apply_edit


def accept(delta_in: int, delta_ho: int) -> bool:
    return delta_in >= 0 and delta_ho >= 0 and max(delta_in, delta_ho) > 0


def merge_accepted(harness, edits) -> object:
    used = set()
    merged = harness
    for edit in edits:
        if edit.surface in used:
            continue
        used.add(edit.surface)
        merged = apply_edit(merged, edit)
    return merged
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_validate.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/sera/evolve/validate.py tests/test_validate.py
git commit -m "feat: acceptance rule and non-conflicting edit merge"
```

---

### Task 15: The Self-Harness loop (Algorithm 1 driver)

**Files:**
- Create: `src/sera/evolve/loop.py`
- Test: `tests/test_loop.py`

**Interfaces:**
- Consumes: `evaluate`, `build_evidence_bundle`, `parallel_propose`, `apply_edit`,
  `accept`, `merge_accepted`, registry `save_harness`/`append_audit`.
- Produces:
  - `sera.evolve.loop.self_harness_loop(h0, in_tasks, out_tasks, *, model, tools,
    cache_dir, runs_dir, threshold, rounds, k, runner=None) -> Harness` — runs
    Algorithm 1, saving each `h_t` and audit records; returns the final harness.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_loop.py
from sera.evolve.loop import self_harness_loop
from sera.eval.tasks import Task
from sera.research.run import RunResult, Trace
from sera.harness.h0 import initial_harness
from sera.harness.schema import Harness
from sera.model import make_fake_model

IN = [Task("a", "Qa", ("k",), "in"), Task("b", "Qb", ("k",), "in")]
OUT = [Task("c", "Qc", ("k",), "out")]

def make_runner():
    # Reports differ once the search_strategy surface is edited, so the edited
    # harness can score better and be accepted.
    def runner(question, harness, model, tools):
        quality = "GOOD" if harness.search_strategy_instruction != initial_harness().search_strategy_instruction else "BAD"
        return RunResult(f"{quality} report for {question}", Trace(1, 3, [], [], {}))
    return runner

def test_loop_accepts_improving_edit_and_returns_final(tmp_path):
    # Judge: BAD reports score 0.4, GOOD reports score 0.9. Proposer edits search strategy.
    def fake_model_factory():
        # judge calls interleave with proposer calls; use a callable fake.
        pass
    # Scripted responses: round 0 baseline eval (a,b in; c out) = 3 judge calls (all BAD ->0.4),
    # 1 proposer call -> edit search_strategy, candidate eval 3 judge calls (GOOD->0.9).
    judge_bad = '{"score": 0.4, "failure_tags": ["shallow_coverage"]}'
    judge_good = '{"score": 0.9, "failure_tags": []}'
    proposer = '{"surface": "search_strategy_instruction", "new_value": "Search broadly then narrow.", "audit": {}}'
    responses = [judge_bad, judge_bad, judge_bad,        # baseline in(a,b)+out(c)
                 proposer,                               # propose
                 judge_good, judge_good, judge_good]     # candidate in(a,b)+out(c)
    model = make_fake_model(responses)
    final = self_harness_loop(initial_harness(), IN, OUT, model=model, tools=[],
                              cache_dir=tmp_path / "c", runs_dir=tmp_path / "r",
                              threshold=0.7, rounds=1, k=1, runner=make_runner())
    assert isinstance(final, Harness)
    assert final.search_strategy_instruction == "Search broadly then narrow."
    assert (tmp_path / "r" / "lineage" / "h0.json").exists()
    assert (tmp_path / "r" / "lineage" / "h1.json").exists()
```

> Note: the fake model cycles responses in order. Because `run_research` is cached per
> `(harness_hash, question_id)`, each distinct harness runs each question once, so the
> judge-call ordering above holds. If you change caching, re-derive the response order.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_loop.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/sera/evolve/loop.py
from sera.eval.evaluate import evaluate
from sera.evolve.mine import build_evidence_bundle
from sera.evolve.propose import apply_edit, parallel_propose
from sera.evolve.validate import accept, merge_accepted
from sera.harness.registry import append_audit, save_harness


def self_harness_loop(h0, in_tasks, out_tasks, *, model, tools, cache_dir, runs_dir,
                      threshold, rounds, k, runner=None) -> object:
    harness = h0
    save_harness(harness, 0, runs_dir)
    for t in range(rounds):
        base_in = evaluate(harness, in_tasks, model=model, tools=tools,
                           cache_dir=cache_dir, threshold=threshold, runner=runner)
        base_ho = evaluate(harness, out_tasks, model=model, tools=tools,
                           cache_dir=cache_dir, threshold=threshold, runner=runner)
        bundle = build_evidence_bundle(base_in.records)
        if not bundle:
            append_audit({"round": t, "decision": "stop", "reason": "no failures"}, runs_dir)
            break
        proposals = parallel_propose(harness, bundle, model=model, k=k)
        accepted = []
        for edit in proposals:
            candidate = apply_edit(harness, edit)
            cand_in = evaluate(candidate, in_tasks, model=model, tools=tools,
                               cache_dir=cache_dir, threshold=threshold, runner=runner)
            cand_ho = evaluate(candidate, out_tasks, model=model, tools=tools,
                               cache_dir=cache_dir, threshold=threshold, runner=runner)
            d_in = cand_in.passed - base_in.passed
            d_ho = cand_ho.passed - base_ho.passed
            decision = accept(d_in, d_ho)
            append_audit({"round": t, "surface": edit.surface, "delta_in": d_in,
                          "delta_ho": d_ho, "decision": "accept" if decision else "reject",
                          "audit": edit.audit}, runs_dir)
            if decision:
                accepted.append(edit)
        harness = merge_accepted(harness, accepted) if accepted else harness
        save_harness(harness, t + 1, runs_dir)
    return harness
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_loop.py -v`
Expected: PASS

- [ ] **Step 5: Run the full offline suite**

Run: `pytest -v`
Expected: PASS (all tests green)

- [ ] **Step 6: Commit**

```bash
git add src/sera/evolve/loop.py tests/test_loop.py
git commit -m "feat: Self-Harness loop driver (Algorithm 1)"
```

---

### Task 16: CLI (`run` / `eval` / `evolve`) with `--mock` backend wiring

**Files:**
- Create: `src/sera/cli.py`
- Create: `src/sera/backend.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `sera.backend.make_backend(settings)` → `LiveBackend()` or, when `settings.mock`,
    a `MockBackend` over a tiny built-in corpus.
  - `sera.backend.make_mock_runner()` → a deterministic runner for `--mock` runs
    (returns a canned report referencing a key point so the judge can pass).
  - `sera.cli.main(argv: list[str] | None = None) -> int` — subcommands `run`, `eval`,
    `evolve`; global `--mock`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_cli.py
from sera.cli import main

def test_eval_mock_runs_and_returns_zero(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path.parent if False else ".")  # run from repo root
    rc = main(["eval", "--split", "in", "--mock"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "passed" in out.lower()

def test_run_mock_prints_report(capsys):
    rc = main(["run", "What is the Python GIL?", "--mock"])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.strip()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_cli.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write `src/sera/backend.py`**

```python
# src/sera/backend.py
from sera.research.run import RunResult, Trace
from sera.tools.search import LiveBackend, MockBackend

_MOCK_CORPUS = {
    "default": [],
}


def make_backend(settings):
    if settings.mock:
        return MockBackend(dict(_MOCK_CORPUS))
    return LiveBackend()


def make_mock_runner():
    def runner(question, harness, model, tools):
        report = (f"# Report\n\nQuestion: {question}\n\n"
                  f"Findings address the key points. Source: https://example.org/ref")
        return RunResult(report=report, trace=Trace(1, 3, [question], ["https://example.org/ref"], {}))
    return runner
```

- [ ] **Step 4: Write `src/sera/cli.py`**

```python
# src/sera/cli.py
import argparse

from sera.backend import make_backend, make_mock_runner
from sera.config import load_settings
from sera.eval.evaluate import evaluate
from sera.eval.tasks import load_tasks, split
from sera.evolve.loop import self_harness_loop
from sera.harness.h0 import initial_harness
from sera.harness.registry import load_harness
from sera.model import make_fake_model, make_model
from sera.research.run import run_research
from sera.tools.search import make_tools


def _setup(args):
    settings = load_settings(mock=args.mock)
    backend = make_backend(settings)
    tools = make_tools(settings, backend)
    runner = make_mock_runner() if settings.mock else None
    # In mock mode the judge/proposer use a fake model that always passes reports.
    model = make_fake_model(['{"score": 0.9, "failure_tags": []}'] * 1000) if settings.mock else make_model(settings)
    return settings, tools, runner, model


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="sera")
    parser.add_argument("--mock", action="store_true", help="run fully offline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run"); p_run.add_argument("question"); p_run.add_argument("--harness")
    p_eval = sub.add_parser("eval"); p_eval.add_argument("--split", default="all"); p_eval.add_argument("--harness")
    p_eu = sub.add_parser("evolve"); p_eu.add_argument("--rounds", type=int, default=2); p_eu.add_argument("--proposals", type=int, default=3)

    args = parser.parse_args(argv)
    settings, tools, runner, model = _setup(args)
    harness = load_harness(args.harness) if getattr(args, "harness", None) else initial_harness()

    if args.cmd == "run":
        res = run_research("adhoc", args.question, harness, model=model, tools=tools,
                           cache_dir=settings.cache_dir, runner=runner)
        print(res.report)
        return 0

    if args.cmd == "eval":
        tasks = load_tasks(settings.data_dir)
        chosen = tasks if args.split == "all" else split(tasks, args.split)
        res = evaluate(harness, chosen, model=model, tools=tools, cache_dir=settings.cache_dir,
                       threshold=settings.pass_threshold, runner=runner)
        print(f"{res.passed}/{res.total} passed")
        return 0

    if args.cmd == "evolve":
        tasks = load_tasks(settings.data_dir)
        final = self_harness_loop(initial_harness(), split(tasks, "in"), split(tasks, "out"),
                                  model=model, tools=tools, cache_dir=settings.cache_dir,
                                  runs_dir=settings.runs_dir, threshold=settings.pass_threshold,
                                  rounds=args.rounds, k=args.proposals, runner=runner)
        print(f"Final harness: {final.harness_hash()} (lineage in {settings.runs_dir}/lineage)")
        return 0
    return 1
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_cli.py -v`
Expected: PASS (2 passed). Note: `eval --mock` uses an always-pass fake judge, so it
exercises wiring end-to-end without network.

- [ ] **Step 6: Commit**

```bash
git add src/sera/backend.py src/sera/cli.py tests/test_cli.py
git commit -m "feat: CLI (run/eval/evolve) with mock backend wiring"
```

---

### Task 17: README + opt-in live integration smoke test

**Files:**
- Create: `README.md`
- Test: `tests/test_integration_live.py`

**Interfaces:**
- Consumes: the CLI and the live backend.
- Produces: documentation; one network-gated test.

- [ ] **Step 1: Write the gated integration test**

```python
# tests/test_integration_live.py
import os
import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("OPENROUTER_API_KEY") or os.environ.get("SERA_LIVE") != "1",
    reason="set OPENROUTER_API_KEY and SERA_LIVE=1 to run the live smoke test",
)

def test_live_single_research_run():
    from sera.config import load_settings
    from sera.backend import make_backend
    from sera.tools.search import make_tools
    from sera.model import make_model
    from sera.research.run import run_research
    from sera.harness.h0 import initial_harness

    settings = load_settings(mock=False)
    backend = make_backend(settings)
    tools = make_tools(settings, backend)
    model = make_model(settings)
    res = run_research("live1", "What is the Python GIL?", initial_harness(),
                       model=model, tools=tools, cache_dir=settings.cache_dir)
    assert res.report.strip()
```

- [ ] **Step 2: Run it to confirm it skips without creds**

Run: `pytest tests/test_integration_live.py -v`
Expected: SKIPPED (1 skipped)

- [ ] **Step 3: Write `README.md`**

````markdown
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
````

- [ ] **Step 4: Run the full offline suite once more**

Run: `pytest -v`
Expected: PASS (all offline tests pass; live test skipped)

- [ ] **Step 5: Commit**

```bash
git add README.md tests/test_integration_live.py
git commit -m "docs: README and opt-in live integration smoke test"
```

---

## Self-Review

**1. Spec coverage**
- §3 research agent (lead + parallel researcher subagents + FS + citation) → Tasks 6, 8 (builder composes lead + researcher subagent; report.md; trace).
- §3 DuckDuckGo + fetch tools → Task 3.
- §4 harness editable surfaces + builder + h0 + registry → Tasks 4, 5, 6, 7.
- §5 fixed LLM-as-judge with rubric + criteria + failure tags → Task 10.
- §6 Algorithm 1 (evaluate → mine → propose → validate → merge) → Tasks 11, 12, 13, 14, 15.
- §7 cost controls: caching (Tasks 3, 8), mock backend (Tasks 2, 16), small K/T defaults (Task 16 CLI defaults). 
- §8 project layout → matches Tasks 1–16 file paths.
- §9 testing strategy (acceptance, clustering, round-trip, edit/merge, judge parsing, caching) → Tasks 4, 8, 10, 12, 13, 14; integration smoke → Task 17.
- §10 CLI surface (`run`/`eval`/`evolve`, `--mock`) → Task 16.
- §11 risks: judge noise (threshold + single-prompt, Task 10), small-split deltas (acceptance rule, Task 14), validation cost (caching), broad rewrites (single-surface enforcement, Task 13). All addressed.

**2. Placeholder scan:** No TBD/TODO/"handle edge cases"/"similar to Task N" — every code step contains complete code. ✓

**3. Type consistency:** `Harness` fields and `SURFACES` consistent across Tasks 4–14;
`RunResult`/`Trace` consistent across Tasks 8, 10, 11, 12, 16; `Judgment` fields
consistent across Tasks 10, 11, 12; `HarnessEdit(surface, new_value, audit)` consistent
across Tasks 13, 14, 15; `evaluate(...) -> SplitResult(records, passed, total)`
consistent across Tasks 11, 15; `parallel_propose(harness, bundle, *, model, k)`
consistent across Tasks 13, 15. ✓
