from sera.config import load_settings
from sera.model import make_fake_model, make_model

def test_fake_model_cycles_responses():
    m = make_fake_model(["alpha", "beta"])
    out1 = m.invoke("hi").content
    out2 = m.invoke("hi").content
    assert out1 == "alpha"
    assert out2 == "beta"


def test_make_model_uses_openai_api_directly(monkeypatch):
    """Model selection flows through SERA_MODEL_ID and uses OpenAI directly."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("SERA_MODEL_ID", "gpt-5.6-luna")
    model = make_model(load_settings())
    assert model.model_name == "gpt-5.6-luna"
    assert str(model.openai_api_base).rstrip("/") == "https://api.openai.com/v1"
