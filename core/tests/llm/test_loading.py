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


# ── a model with models.yaml loading rules (Mistral Small 3.2: tekken.json only, no chat template) ──────────────────

MISTRAL = "mistral-small-3.2-24b"
SPECIAL_NAMES = ("<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
                 "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]", "<pad>", "[IMG_BREAK]", "[IMG_END]", "[PREFIX]", "[MIDDLE]",
                 "[SUFFIX]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[TOOL_CONTENT]")   # tekken.json's first 20, by rank


@pytest.fixture()
def tiny_tekken(tmp_dir):
    """A folder holding a tekken.json in the real file's format (version v11, the regex of Mistral Small 3.2, its 1,000
    control tokens with the first 20 names) over a 256-byte vocabulary, so every text encodes; nothing downloaded."""
    import base64
    import json
    pattern = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?"
               r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    tekken = {"config": {"pattern": pattern, "num_vocab_tokens": 256, "default_vocab_size": 1256,
                         "default_num_special_tokens": 1000, "version": "v11"},
              "vocab": [{"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode(),
                         "token_str": chr(i) if 32 <= i < 127 else None} for i in range(256)],
              "special_tokens": [{"rank": i, "token_str": SPECIAL_NAMES[i] if i < len(SPECIAL_NAMES) else f"<SPECIAL_{i}>",
                                  "is_control": True} for i in range(1000)]}
    (tmp_dir / "tekken.json").write_text(json.dumps(tekken), encoding="utf-8")
    return tmp_dir


def _entry(monkeypatch, hf_id, loading_rules):
    """models.yaml with one more entry, ``hf_id`` loaded by ``loading_rules`` (load_tokenizer and render_chat read it)."""
    from shared_core.llm import chat
    real = loading.load_models()
    models = {**real, "test-model": {"hf_id": hf_id, "openrouter_id": None, "thinking": False, "loading": loading_rules}}
    monkeypatch.setattr(loading, "load_models", lambda: models)
    monkeypatch.setattr(chat, "load_models", lambda: models)


def test_only_mistral_has_loading_rules_and_they_are_the_checked_ones():
    """Every other model loads exactly as before (no loading rules, so no argument is added); Mistral's are read."""
    models = loading.load_models()
    assert [k for k, spec in models.items() if loading.loading_of(spec["hf_id"])] == [MISTRAL]
    rules = loading.loading_of(models[MISTRAL]["hf_id"])
    assert rules["model_class"] == "image_text_to_text" and rules["tokenizer_kwargs"] == {"fix_mistral_regex": True}
    assert rules["special_tokens"] == {"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>"}
    assert (loading.CONFIG_DIR / rules["chat_template"]).is_file()
    assert loading.loading_of("some/model") == {}


def test_the_tokenizer_gets_its_names_and_the_template_writes_mistrals_format(tiny_tekken, monkeypatch):
    """The open question rendered in the template: <s>[SYSTEM_PROMPT]..[/SYSTEM_PROMPT][INST]..[/INST], the prompt ending
    where the answer starts; after an answer the end token </s> (id 2), a control token. (The template gave
    mistral_common's ids on 203 real papers: core/README.md, "Chat templates".)"""
    from shared_core.authorship.questions.open import open_messages
    from shared_core.llm.chat import render_chat
    _entry(monkeypatch, str(tiny_tekken), loading.loading_of(loading.load_models()[MISTRAL]["hf_id"]))
    tok = loading.load_tokenizer(str(tiny_tekken))
    assert (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) == (1, 2, 11)
    messages = open_messages("A Title", 2000)
    prompt = render_chat(tok, messages)
    assert prompt == f"<s>[SYSTEM_PROMPT]{messages[0]['content']}[/SYSTEM_PROMPT][INST]{messages[1]['content']}[/INST]"
    full = render_chat(tok, messages + [{"role": "assistant", "content": "Kay Moss; Lou Reed"}], add_generation_prompt=False)
    assert full == prompt + "Kay Moss; Lou Reed</s>"
    ids = tok(full, add_special_tokens=False)["input_ids"]
    assert ids[:2] == [1, 17] and ids[-1] == 2 and tok.added_tokens_decoder[2].special and 4 in ids
    with pytest.raises(Exception, match="only a first system message"):
        render_chat(tok, [{"role": "tool", "content": "x"}])


def test_loading_rules_are_checked_and_never_replace_a_tokenizer_s_own_template(tokenizer, monkeypatch):
    for rules, match in (({"model_klass": "causal_lm"}, "unknown keys"), ({"model_class": "seq2seq"}, "not one of"),
                         ({"special_tokens": {"sep_token": "x"}}, "unknown keys"),
                         ({"tokenizer_kwargs": {"fix_mistral_regx": True}}, "tokenizer_kwargs: unknown keys")):
        _entry(monkeypatch, "some/rules", rules)
        with pytest.raises(loading.ConfigError, match=match):
            loading.loading_of("some/rules")
    _entry(monkeypatch, "some/qwen", {"chat_template": "chat_templates/mistral_small_3_2.jinja"})
    monkeypatch.setattr(loading.AutoTokenizer, "from_pretrained", lambda hf_id, **kw: tokenizer)   # has its own template
    with pytest.raises(loading.ConfigError, match="has its own chat template"):
        loading.load_tokenizer("some/qwen")


def test_a_model_class_from_the_rules_is_loaded_and_runs_on_text_alone(tiny_tekken, monkeypatch):
    """model_class image_text_to_text: AutoModelForImageTextToText (Mistral3ForConditionalGeneration), used as the
    callers use a causal LM: input_ids and attention_mask, logits, generate."""
    from transformers import Mistral3Config, MistralConfig, PixtralVisionConfig
    cfg = Mistral3Config(text_config=MistralConfig(vocab_size=1256, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                                   num_attention_heads=2, num_key_value_heads=2, head_dim=16),
                         vision_config=PixtralVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                                           num_attention_heads=2, image_size=28, patch_size=14))
    torch.manual_seed(0)
    loading.AutoModelForImageTextToText.from_config(cfg).save_pretrained(tiny_tekken)
    _entry(monkeypatch, str(tiny_tekken), {"model_class": "image_text_to_text", "tokenizer_kwargs": {"fix_mistral_regex": True},
                                           "special_tokens": {"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>"},
                                           "chat_template": "chat_templates/mistral_small_3_2.jinja"})
    _gpu(monkeypatch, False, False)
    model, tok = loading.load_model(str(tiny_tekken), "float32")
    assert type(model).__name__ == "Mistral3ForConditionalGeneration" and not model.training and tok.pad_token_id == 11
    ids = torch.tensor([tok("[INST]hi[/INST]", add_special_tokens=False)["input_ids"]])
    assert model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits.shape == (1, ids.shape[1], 1256)
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=2, do_sample=False, pad_token_id=11)
    assert out.shape == (1, ids.shape[1] + 2)


def test_a_model_without_rules_is_loaded_with_exactly_the_arguments_of_before(monkeypatch, tiny_model, tokenizer):
    """Code review of dcd548d9: the plain path passes the id alone to the tokenizer and only dtype and device_map to
    the model, as before the loading rules (an added argument such as trust_remote_code would change every model)."""
    seen = {}
    monkeypatch.setattr(loading.AutoTokenizer, "from_pretrained", lambda *a, **kw: seen.setdefault("tokenizer", (a, kw)) and tokenizer)
    monkeypatch.setattr(loading.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: seen.setdefault("model", (a, kw)) and tiny_model)
    _gpu(monkeypatch, True, True)
    loading.load_model("some/model", "float32")
    assert seen == {"tokenizer": (("some/model",), {}), "model": (("some/model",), {"dtype": torch.float32, "device_map": "auto"})}


def test_a_model_with_rules_finds_its_tekken_vocabulary_in_the_cache_offline(fake_cache, tiny_tekken, monkeypatch):
    """Explorer, hq 649 (2026-12-16): loaded by id with HF_HUB_OFFLINE=1, transformers could not list the repository
    and never found the cached tekken.json. The tokenizer is now read from the cached snapshot folder, offline, and
    keeps the model's id as its name (render_chat's models.yaml lookup)."""
    import shutil
    import huggingface_hub
    snapshot = fake_cache / "models--org--tekken-only" / "snapshots" / COMMIT
    snapshot.mkdir(parents=True)
    shutil.copy(tiny_tekken / "tekken.json", snapshot / "tekken.json")
    (snapshot / "config.json").write_text('{"model_type": "mistral"}', encoding="utf-8")
    (fake_cache / "models--org--tekken-only" / "refs").mkdir()
    (fake_cache / "models--org--tekken-only" / "refs" / "main").write_text(COMMIT)

    def no_hub(*args, **kwargs):
        raise OSError("offline: the Hub cannot be asked")
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", no_hub)
    _entry(monkeypatch, "org/tekken-only", loading.loading_of(loading.load_models()[MISTRAL]["hf_id"]))
    tok = loading.load_tokenizer("org/tekken-only")
    assert tok.name_or_path == "org/tekken-only" and (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) == (1, 2, 11)
    assert tok("[INST]hi[/INST]", add_special_tokens=False)["input_ids"][0] == 3

