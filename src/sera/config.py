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
