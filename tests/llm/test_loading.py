"""llm/loading.py: load_model passes the right id, dtype and device map (no download: the loaders are
replaced by fakes that return the tiny model)."""

import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")
pytest.importorskip("transformers", reason="optional: pip install transformers")

from elm.common.config import load_config, model_spec  # noqa: E402
from elm.llm import loading  # noqa: E402


@pytest.fixture()
def fake_loaders(monkeypatch, tiny_model, tokenizer):
    calls = {}

    def fake_tokenizer(hf_id, **kw):
        calls["tokenizer"] = hf_id
        return tokenizer

    def fake_model(hf_id, **kw):
        calls["model"] = (hf_id, kw.get("dtype"), kw.get("device_map"))
        return tiny_model.train()                       # load_model must put it back in eval mode
    monkeypatch.setattr(loading.AutoTokenizer, "from_pretrained", fake_tokenizer)
    monkeypatch.setattr(loading.AutoModelForCausalLM, "from_pretrained", fake_model)
    yield calls
    tiny_model.eval()


def test_load_model_with_explicit_id_and_dtype(fake_loaders, tiny_model, tokenizer):
    model, tok = loading.load_model("some/model", "float32")
    assert model is tiny_model and tok is tokenizer and not model.training
    assert fake_loaders == {"tokenizer": "some/model", "model": ("some/model", torch.float32, "auto")}


def test_load_model_defaults_come_from_config(fake_loaders):
    loading.load_model()
    hf_id = model_spec()["hf_id"]
    dtype = getattr(torch, load_config()["model"]["dtype"])
    assert fake_loaders == {"tokenizer": hf_id, "model": (hf_id, dtype, "auto")}
