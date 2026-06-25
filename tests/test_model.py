from sera.config import load_settings
from sera.model import make_fake_model, make_model

def test_fake_model_cycles_responses():
    m = make_fake_model(["alpha", "beta"])
    out1 = m.invoke("hi").content
    out2 = m.invoke("hi").content
    assert out1 == "alpha"
    assert out2 == "beta"


def test_make_model_routes_any_openrouter_id(monkeypatch):
    """Any OpenRouter model id (e.g. Qwen) flows through make_model unchanged,
    so model selection is purely SERA_MODEL_ID config."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("SERA_MODEL_ID", "qwen/qwen3.7-max")
    model = make_model(load_settings())
    assert model.model_name == "qwen/qwen3.7-max"
    assert "openrouter.ai" in str(model.openai_api_base)
