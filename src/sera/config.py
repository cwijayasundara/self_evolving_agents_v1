import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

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
    memory_path: Path


def load_settings(*, mock: bool = False, env_file: Path | None = None) -> Settings:
    env_file = Path(env_file) if env_file is not None else _ROOT / ".env"
    file_vals = dotenv_values(env_file) if env_file.exists() else {}

    def _get(key, default=None):
        return os.environ.get(key, file_vals.get(key, default))

    return Settings(
        model_id=_get("SERA_MODEL_ID", "z-ai/glm-5.2"),
        openrouter_api_key=_get("OPENROUTER_API_KEY"),
        openrouter_base_url="https://openrouter.ai/api/v1",
        mock=mock,
        pass_threshold=0.7,
        runs_dir=_ROOT / "runs",
        cache_dir=_ROOT / ".cache" / ("mock" if mock else "live"),
        data_dir=_ROOT / "data",
        memory_path=_ROOT / "memory" / ("mock.json" if mock else "memory.json"),
    )
