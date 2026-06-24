from sera.model import make_fake_model

def test_fake_model_cycles_responses():
    m = make_fake_model(["alpha", "beta"])
    out1 = m.invoke("hi").content
    out2 = m.invoke("hi").content
    assert out1 == "alpha"
    assert out2 == "beta"
