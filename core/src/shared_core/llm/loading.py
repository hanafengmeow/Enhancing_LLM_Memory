"""Load a model and its tokenizer into this process (a GPU on the cluster; the tests build a tiny random
model instead, tests/conftest.py), and say which weights and which chat template were loaded.

``device_map="auto"`` (the weights spread over the available GPUs) needs the ``accelerate`` package. On a
GPU with accelerate it is used; without a GPU, or when accelerate is not installed, the model is loaded
plainly (one copy, on the CPU, or moved to ``device`` when one is given) and a note says so, so a laptop
without accelerate still runs the tiny-model tests and smoke tests. ``free_memory`` is the end of a stage's GPU
work: once the caller has dropped its references to the model, it collects the garbage and hands the cached GPU
memory back, so a CPU-only tail (the vectors checks) holds no GPU memory.

A model whose Hugging Face files do not load as a plain causal LM with its own chat template says how in its
models.yaml entry, key ``loading`` (``loading_of``; every other model loads exactly as before, with no argument
added): ``model_class`` (causal_lm, or image_text_to_text for a model transformers maps only there, e.g.
Mistral3ForConditionalGeneration, used on text alone), ``tokenizer_kwargs`` (passed to AutoTokenizer.from_pretrained,
e.g. fix_mistral_regex), ``special_tokens`` (bos_token, eos_token, pad_token names the tokenizer files leave unset)
and ``chat_template`` (a file under core/config/, refused when the tokenizer already has a template). Example:
mistral-small-3.2-24b, whose repository holds only tekken.json and no chat template (core/README.md, "Chat
templates": the template was checked id for id against mistral_common).
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from ..common.config import CONFIG_DIR, ConfigError, check_keys, load_config, load_models, model_spec
from ..common.files import sha256_file

AUTO = "auto"
CONFIG_FILE = "config.json"
SNAPSHOTS_DIR = "snapshots"       # Hugging Face cache: models--<org>--<name>/snapshots/<commit>/ holds the files
# A model loaded from a plain folder: the first of these files that exists is hashed (a sharded model has the
# index, a model in one file only its config).
REVISION_FILES = ("model.safetensors.index.json", CONFIG_FILE)


LOADING_KEYS = ("model_class", "tokenizer_kwargs", "special_tokens", "chat_template")   # models.yaml -> <model> -> loading
CAUSAL_LM = "causal_lm"
MODEL_CLASSES = {CAUSAL_LM: AutoModelForCausalLM, "image_text_to_text": AutoModelForImageTextToText}
SPECIAL_TOKEN_KEYS = ("bos_token", "eos_token", "pad_token")
TOKENIZER_KWARG_KEYS = ("fix_mistral_regex",)   # AutoTokenizer.from_pretrained arguments a loading rule may set


class ModelIdentityError(RuntimeError):
    """The files a named model was loaded from cannot be found, so a run could not record which weights it
    used; it stops instead of writing ``model_revision: None``."""


def device_map(verbose: bool = True) -> str | None:
    """``"auto"`` when a GPU and accelerate are there; None (a plain load) otherwise, with a printed note
    when the fallback is due to accelerate missing on a GPU machine."""
    if not torch.cuda.is_available():
        return None
    if importlib.util.find_spec("accelerate") is None:
        if verbose:
            print("[loading] accelerate is not installed: plain load on one device instead of device_map=auto")
        return None
    return AUTO


def loading_of(hf_id: str | None) -> dict:
    """models.yaml -> ``loading`` of the model with this Hugging Face id (the module docstring), checked: unknown keys,
    an unknown model_class, special token name or tokenizer argument are refused (ConfigError); ``{}`` for a model without one and for an
    id no entry names (a tiny test model, a folder)."""
    specs = [spec for spec in load_models().values() if spec.get("hf_id") == hf_id]
    loading = check_keys(specs[0].get("loading") if specs else None, LOADING_KEYS, f"models.yaml loading of {hf_id}")
    if loading.get("model_class", CAUSAL_LM) not in MODEL_CLASSES:
        raise ConfigError(f"models.yaml loading of {hf_id}: model_class {loading['model_class']!r} is not one of "
                          f"{', '.join(MODEL_CLASSES)}")
    check_keys(loading.get("special_tokens"), SPECIAL_TOKEN_KEYS, f"models.yaml loading of {hf_id}: special_tokens")
    check_keys(loading.get("tokenizer_kwargs"), TOKENIZER_KWARG_KEYS, f"models.yaml loading of {hf_id}: tokenizer_kwargs")
    return loading


def load_tokenizer(hf_id: str):
    """The tokenizer of ``hf_id``, as models.yaml's ``loading`` says (tokenizer_kwargs, special_tokens, chat_template);
    exactly ``AutoTokenizer.from_pretrained(hf_id)`` for a model without one.

    A model with loading rules is read from its cached snapshot folder (``weights_folder``) when the cache holds one,
    and named by its id afterwards: transformers finds a vocabulary file other than tokenizer.json (Mistral's
    tekken.json) by listing the repository's files, which for an id means asking the Hub; a job runs offline
    (HF_HUB_OFFLINE=1), so loading by id failed there although tekken.json was cached (Explorer, hq 649,
    2026-12-16), while a folder is listed on disk. Not cached: by id (online only; offline it fails as before)."""
    loading = loading_of(hf_id)
    if not loading:
        return AutoTokenizer.from_pretrained(hf_id)
    folder = weights_folder(hf_id)
    tokenizer = AutoTokenizer.from_pretrained(str(folder) if folder is not None else hf_id,
                                              **(loading.get("tokenizer_kwargs") or {}),
                                              **(loading.get("special_tokens") or {}))
    tokenizer.name_or_path = hf_id                       # as loaded by id: render_chat finds the models.yaml entry
    if loading.get("chat_template"):
        if getattr(tokenizer, "chat_template", None):
            raise ConfigError(f"{hf_id} has its own chat template; models.yaml's chat_template "
                              f"{loading['chat_template']} would replace it")
        tokenizer.chat_template = (CONFIG_DIR / loading["chat_template"]).read_text(encoding="utf-8")
    return tokenizer


def load_model(hf_id: str | None = None, dtype: str | torch.dtype | None = None, device: str | torch.device | None = None):
    """Load a causal LM (default: the model of base.yaml -> model.default) in the dtype of base.yaml
    (bfloat16): across the available GPUs with ``device_map="auto"``, or plainly (``device_map``) and
    moved to ``device`` when one is given. Returns ``(model, tokenizer)``; the model is in eval mode. A model with a
    models.yaml ``loading`` is built as it says (``load_tokenizer``; its model_class); the callers use it the same way
    (input_ids and attention_mask, logits, generate)."""
    cfg = load_config()["model"]
    hf_id = hf_id or model_spec()["hf_id"]
    dtype = dtype or cfg.get("dtype", "bfloat16")
    torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype

    tokenizer = load_tokenizer(hf_id)
    placement = device_map()
    kwargs = {"dtype": torch_dtype, **({"device_map": placement} if placement else {})}
    model_class = MODEL_CLASSES[loading_of(hf_id).get("model_class", CAUSAL_LM)]
    model = model_class.from_pretrained(hf_id, **kwargs)
    if placement is None and device is not None:
        model = model.to(device)
    model.eval()
    return model, tokenizer


def free_memory() -> str:
    """After the caller dropped every reference to a model: collect the garbage and return the GPU memory torch
    cached to the driver. Returns a line for the log: the GPU memory still allocated by this process (0 when
    the model is gone), or "no GPU"."""
    gc.collect()
    if not torch.cuda.is_available():
        return "no GPU"
    torch.cuda.empty_cache()
    return f"GPU memory still allocated by this process: {torch.cuda.memory_allocated() / 2 ** 30:.2f} GB"


def weights_folder(name_or_path: str | None) -> Path | None:
    """The folder whose files ``from_pretrained(name_or_path)`` loaded: the folder itself when it is one; for a
    Hugging Face id, the snapshot of the Hugging Face cache (HF_HOME, the course folder's hf_cache on the
    cluster) that the id resolves to without the network: ``refs/main`` names the commit and
    ``snapshots/<commit>/`` holds the files, the resolution transformers makes in a job (HF_HUB_OFFLINE=1).
    None for an empty name (a model built in memory) and for an id that is not in the cache."""
    if not name_or_path:
        return None
    folder = Path(name_or_path)
    if folder.is_dir():
        return folder
    from huggingface_hub import try_to_load_from_cache
    try:
        cached = try_to_load_from_cache(str(name_or_path), CONFIG_FILE)
    except ValueError:                                    # not a valid repository id (e.g. a folder that is gone)
        return None
    return Path(cached).parent if isinstance(cached, str) else None


def weights_revision(name_or_path: str | None) -> str | None:
    """Which weights ``from_pretrained(name_or_path)`` loaded, as run.json records them:

    - a Hugging Face id (every job: Qwen/Qwen3-32B from the cache): the commit of the cache snapshot it
      resolves to (``weights_folder``), the 40 hex digits of the snapshot folder's name;
    - a snapshot folder given as a path: the same commit, its name;
    - any other folder: ``"sha256:"`` and the sha256 of its model.safetensors.index.json (config.json for a
      model in one file). That file changes with the shards and the config, not with every weight value, so
      a plain folder is identified less strictly than a cache snapshot.

    None only for an empty name (a model built in memory, e.g. the tests' tiny model). A named model whose
    files cannot be found raises ModelIdentityError, so a real model never gets None (transformers 5 no longer
    sets ``config._commit_hash``, which this replaces)."""
    from huggingface_hub.file_download import REGEX_COMMIT_HASH

    folder = weights_folder(name_or_path)
    if folder is None:
        if not name_or_path:
            return None
        from huggingface_hub import constants
        raise ModelIdentityError(f"{name_or_path!r} is neither a folder nor in the Hugging Face cache "
                                 f"({constants.HF_HUB_CACHE}): which weights were loaded is unknown")
    if folder.parent.name == SNAPSHOTS_DIR and REGEX_COMMIT_HASH.fullmatch(folder.name):
        return folder.name
    for name in REVISION_FILES:
        if (folder / name).is_file():
            return f"sha256:{sha256_file(folder / name)}"
    raise ModelIdentityError(f"{folder} holds neither {' nor '.join(REVISION_FILES)}: which weights were loaded is unknown")


IDENTITY_KEYS = ("model_revision", "chat_template_sha256")   # the keys of model_identity: known only once the model is loaded


def model_identity(model, tokenizer) -> dict:
    """What says exactly which weights and which chat template a run used (plan_v3_code.md section 1,
    principle 4): ``model_revision`` (``weights_revision`` of the name the model was loaded by: the commit
    of the Hugging Face cache snapshot, or a file hash for a plain folder; None for a model built in memory)
    and ``chat_template_sha256`` (of the tokenizer's chat template text; None without one). A GPU stage puts
    both into its settings, so a later segment with other weights or another template is refused instead of
    continuing the run."""
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, dict):                       # several named templates: hash them in a fixed order
        template = "\n".join(f"{k}\n{v}" for k, v in sorted(template.items()))
    revision = weights_revision(getattr(model, "name_or_path", None))
    return dict(zip(IDENTITY_KEYS, (revision, hashlib.sha256(template.encode("utf-8")).hexdigest() if template else None)))
