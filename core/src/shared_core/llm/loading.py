"""Load a model and its tokenizer into this process (a GPU on the cluster; the tests build a tiny random
model instead, tests/conftest.py), and say which weights and which chat template were loaded.

``device_map="auto"`` (the weights spread over the available GPUs) needs the ``accelerate`` package. On a
GPU with accelerate it is used; without a GPU, or when accelerate is not installed, the model is loaded
plainly (one copy, on the CPU, or moved to ``device`` when one is given) and a note says so, so a laptop
without accelerate still runs the tiny-model tests and smoke tests. ``free_memory`` is the end of a stage's GPU
work: once the caller has dropped its references to the model, it collects the garbage and hands the cached GPU
memory back, so a CPU-only tail (the vectors checks) holds no GPU memory.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..common.config import load_config, model_spec
from ..common.files import sha256_file

AUTO = "auto"
CONFIG_FILE = "config.json"
SNAPSHOTS_DIR = "snapshots"       # Hugging Face cache: models--<org>--<name>/snapshots/<commit>/ holds the files
# A model loaded from a plain folder: the first of these files that exists is hashed (a sharded model has the
# index, a model in one file only its config).
REVISION_FILES = ("model.safetensors.index.json", CONFIG_FILE)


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


def load_model(hf_id: str | None = None, dtype: str | torch.dtype | None = None, device: str | torch.device | None = None):
    """Load a causal LM (default: the model of base.yaml -> model.default) in the dtype of base.yaml
    (bfloat16): across the available GPUs with ``device_map="auto"``, or plainly (``device_map``) and
    moved to ``device`` when one is given. Returns ``(model, tokenizer)``; the model is in eval mode."""
    cfg = load_config()["model"]
    hf_id = hf_id or model_spec()["hf_id"]
    dtype = dtype or cfg.get("dtype", "bfloat16")
    torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    placement = device_map()
    kwargs = {"dtype": torch_dtype, **({"device_map": placement} if placement else {})}
    model = AutoModelForCausalLM.from_pretrained(hf_id, **kwargs)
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
