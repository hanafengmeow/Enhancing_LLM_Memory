"""Load a model and its tokenizer into this process (a GPU on the cluster; the tests build a tiny random
model instead, tests/conftest.py).

``device_map="auto"`` (the weights spread over the available GPUs) needs the ``accelerate`` package. On a
GPU with accelerate it is used; without a GPU, or when accelerate is not installed, the model is loaded
plainly (one copy, on the CPU, or moved to ``device`` when one is given) and a note says so, so a laptop
without accelerate still runs the tiny-model tests and smoke tests.
"""

from __future__ import annotations

import importlib.util

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..common.config import load_config, model_spec

AUTO = "auto"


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
