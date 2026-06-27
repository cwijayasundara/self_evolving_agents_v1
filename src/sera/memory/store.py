"""Instance-fact memory the agent reads at the start of a run.

This stores *facts/preferences* (e.g. "prefer primary sources"), NOT procedure.
Durable procedural learning belongs in the held-out-gated harness evolution
(`evolve/`), per the Self-Harness paper — putting "how to research" in an ungated
runtime memory would reintroduce the overfitting/poisoning risks evolution avoids.
"""
import json
from pathlib import Path


class MemoryStore:
    def __init__(self, path):
        self.path = Path(path)
        self._data = self._load()

    def _load(self) -> dict:
        if not self.path.exists():
            return {"prefs": []}
        try:
            data = json.loads(self.path.read_text())
        except (json.JSONDecodeError, OSError):
            return {"prefs": []}
        data.setdefault("prefs", [])
        return data

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=2))

    def prefs(self) -> list:
        return list(self._data["prefs"])

    def add_pref(self, text: str) -> None:
        text = text.strip()
        if text and text not in self._data["prefs"]:
            self._data["prefs"].append(text)
            self._save()

    def recall_block(self) -> str:
        """A short, labelled context block to prepend to a run, or '' if empty."""
        prefs = self._data["prefs"]
        if not prefs:
            return ""
        lines = "\n".join(f"- {p}" for p in prefs)
        return f"Context from memory (user preferences to honor):\n{lines}"
