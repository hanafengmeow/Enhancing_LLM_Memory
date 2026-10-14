"""llm/loading.py: load_model passes the right id, dtype and device map (no download: the loaders are
replaced by fakes that return the tiny model); device_map=auto only on a GPU with accelerate, else a
plain load with a note."""

import importlib.machinery
import importlib.util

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


def _gpu(monkeypatch, available: bool, accelerate: bool):
    """Pretend a GPU is (not) there and accelerate is (not) installed (the laptop has neither)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    real = importlib.util.find_spec
    spec = importlib.machinery.ModuleSpec("accelerate", None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: (spec if accelerate else None) if name == "accelerate" else real(name, *a))


def test_load_model_with_explicit_id_and_dtype_on_a_gpu_with_accelerate(fake_loaders, tiny_model, tokenizer, monkeypatch):
    _gpu(monkeypatch, True, True)
    model, tok = loading.load_model("some/model", "float32")
    assert model is tiny_model and tok is tokenizer and not model.training
    assert fake_loaders == {"tokenizer": "some/model", "model": ("some/model", torch.float32, "auto")}


def test_load_model_defaults_come_from_config(fake_loaders, monkeypatch):
    _gpu(monkeypatch, True, True)
    loading.load_model()
    hf_id = model_spec()["hf_id"]
    dtype = getattr(torch, load_config()["model"]["dtype"])
    assert fake_loaders == {"tokenizer": hf_id, "model": (hf_id, dtype, "auto")}


def test_without_accelerate_or_a_gpu_the_load_is_plain(fake_loaders, monkeypatch, capsys):
    _gpu(monkeypatch, True, False)                         # a GPU, no accelerate: plain load, a note
    assert loading.device_map() is None and "accelerate is not installed" in capsys.readouterr().out
    model, _ = loading.load_model("some/model", "float32", device="cpu")
    assert fake_loaders["model"] == ("some/model", torch.float32, None) and not model.training
    assert "accelerate is not installed" in capsys.readouterr().out      # the load said so too
    _gpu(monkeypatch, False, True)                         # no GPU: plain load, no note
    assert loading.device_map() is None and capsys.readouterr().out == ""
    loading.load_model("some/model", "float32")
    assert fake_loaders["model"] == ("some/model", torch.float32, None)
    _gpu(monkeypatch, True, True)
    assert loading.device_map() == "auto"


def test_model_identity_names_the_weights_and_the_template():
    from types import SimpleNamespace

    from elm.llm.loading import model_identity
    model = SimpleNamespace(config=SimpleNamespace(_commit_hash="abc123"))
    a = model_identity(model, SimpleNamespace(chat_template="{{ messages }}"))
    b = model_identity(model, SimpleNamespace(chat_template="{{ messages }} "))
    assert a["model_revision"] == "abc123" and len(a["chat_template_sha256"]) == 64
    assert a["chat_template_sha256"] != b["chat_template_sha256"]                 # any change of the template shows
    assert model_identity(SimpleNamespace(), SimpleNamespace()) == {"model_revision": None, "chat_template_sha256": None}
