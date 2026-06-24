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

def test_loads_value_from_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("SERA_MODEL_ID", raising=False)
    env = tmp_path / ".env"
    env.write_text("OPENROUTER_API_KEY=sk-from-file\nSERA_MODEL_ID=file/model\n")
    s = load_settings(env_file=env)
    assert s.openrouter_api_key == "sk-from-file"
    assert s.model_id == "file/model"

def test_real_env_var_overrides_env_file(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-from-environ")
    env = tmp_path / ".env"
    env.write_text("OPENROUTER_API_KEY=sk-from-file\n")
    s = load_settings(env_file=env)
    assert s.openrouter_api_key == "sk-from-environ"  # explicit env wins

def test_missing_env_file_is_fine(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    s = load_settings(env_file=tmp_path / "does-not-exist.env")
    assert s.openrouter_api_key is None

def test_cache_dir_is_namespaced_by_mode(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    live = load_settings(mock=False)
    mock = load_settings(mock=True)
    assert live.cache_dir != mock.cache_dir
    assert live.cache_dir.name == "live"
    assert mock.cache_dir.name == "mock"
