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
