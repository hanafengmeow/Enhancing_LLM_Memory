"""llm/loading.py: load_model passes the right id, dtype and device map (no download: the loaders are
replaced by fakes that return the tiny model); device_map=auto only on a GPU with accelerate, else a
plain load with a note; the model identity names the commit of the Hugging Face cache snapshot the
weights were really loaded from (a fake cache in a temporary folder, read offline), a file hash for a
plain folder, None only for a model built in memory."""

import importlib.machinery
import importlib.util
import shutil

import pytest

torch = pytest.importorskip("torch", reason="optional: pip install torch")
pytest.importorskip("transformers", reason="optional: pip install transformers")

from shared_core.common.config import load_config, model_spec  # noqa: E402
from shared_core.common.files import sha256_file  # noqa: E402
from shared_core.llm import loading  # noqa: E402

COMMIT = "0123456789abcdef0123456789abcdef01234567"
NEWER = "fedcba9876543210fedcba9876543210fedcba98"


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


def test_free_memory_reports_the_gpu_memory_left(monkeypatch):
    _gpu(monkeypatch, False, True)
    assert loading.free_memory() == "no GPU"
    _gpu(monkeypatch, True, True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    assert loading.free_memory() == "GPU memory still allocated by this process: 0.00 GB"


def _snapshot(hub, model, tokenizer, commit: str):
    """Save ``model`` and ``tokenizer`` as the repository x/y at ``commit`` of the Hugging Face cache ``hub``
    (models--x--y/snapshots/<commit>/ and refs/main naming it: the layout download_models.sh, or the copy
    of docs/cluster_explorer.md b, leaves in the course folder's hf_cache)."""
    repo = hub / "models--x--y"
    folder = repo / "snapshots" / commit
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    (repo / "refs").mkdir(parents=True, exist_ok=True)
    (repo / "refs" / "main").write_text(commit)
    return folder


@pytest.fixture()
def fake_cache(tmp_dir, monkeypatch):
    """A Hugging Face cache in a temporary folder, read offline as in every job (job.sh: HF_HUB_OFFLINE=1;
    env.sh: HF_HOME), so nothing is downloaded and the user's own cache is not touched."""
    import huggingface_hub
    hub = tmp_dir / "hub"
    hub.mkdir()
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(hub))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    return hub


def test_model_revision_is_the_commit_of_the_cache_snapshot_the_weights_were_loaded_from(fake_cache, tiny_model, tokenizer):
    snapshot = _snapshot(fake_cache, tiny_model, tokenizer, COMMIT)
    model, tok = loading.load_model("x/y", "float32")             # the real loaders, by Hugging Face id, offline
    assert model.name_or_path == "x/y" and not hasattr(model.config, "_commit_hash")   # transformers 5 sets no commit
    assert loading.weights_folder("x/y") == snapshot
    identity = loading.model_identity(model, tok)
    assert identity["model_revision"] == COMMIT and len(identity["chat_template_sha256"]) == 64

    _snapshot(fake_cache, tiny_model, tokenizer, NEWER)           # other weights arrive and refs/main moves to them
    newer, tok = loading.load_model("x/y", "float32")
    assert loading.model_identity(newer, tok)["model_revision"] == NEWER   # a run started on COMMIT now refuses it

    by_path, tok = loading.load_model(str(snapshot), "float32")   # the snapshot folder given as a path
    assert loading.model_identity(by_path, tok)["model_revision"] == COMMIT


def test_a_plain_folder_is_identified_by_a_file_hash_and_a_missing_model_is_refused(fake_cache, tiny_model, tokenizer, tmp_dir):
    plain = tmp_dir / "plain"
    shutil.copytree(_snapshot(fake_cache, tiny_model, tokenizer, COMMIT), plain)
    model, tok = loading.load_model(str(plain), "float32")
    assert not (plain / "model.safetensors.index.json").exists()  # the tiny model is one file: its config is hashed
    assert loading.model_identity(model, tok)["model_revision"] == "sha256:" + sha256_file(plain / "config.json")
    (plain / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    assert loading.weights_revision(str(plain)) == "sha256:" + sha256_file(plain / "model.safetensors.index.json")

    assert loading.model_identity(tiny_model, tokenizer)["model_revision"] is None   # built in memory: no files at all
    with pytest.raises(loading.ModelIdentityError, match="neither a folder nor in the Hugging Face cache"):
        loading.weights_revision("x/not-downloaded")
    (tmp_dir / "empty").mkdir()
    with pytest.raises(loading.ModelIdentityError, match="holds neither"):
        loading.weights_revision(str(tmp_dir / "empty"))


def test_model_identity_names_the_template():
    from types import SimpleNamespace

    from shared_core.llm.loading import model_identity
    a = model_identity(SimpleNamespace(), SimpleNamespace(chat_template="{{ messages }}"))
    b = model_identity(SimpleNamespace(), SimpleNamespace(chat_template="{{ messages }} "))
    c = model_identity(SimpleNamespace(), SimpleNamespace(chat_template={"tool_use": "t", "default": "d"}))
    assert len(a["chat_template_sha256"]) == 64 and len(c["chat_template_sha256"]) == 64
    assert a["chat_template_sha256"] != b["chat_template_sha256"]                 # any change of the template shows
    assert model_identity(SimpleNamespace(), SimpleNamespace()) == {"model_revision": None, "chat_template_sha256": None}
