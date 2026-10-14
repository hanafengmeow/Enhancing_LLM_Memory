"""Load a model and its tokenizer into this process (a GPU on the cluster; the tests build a tiny random
model instead, tests/conftest.py)."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..common.config import load_config, model_spec


def load_model(hf_id: str | None = None, dtype: str | torch.dtype | None = None):
    """Load a causal LM (default: the model of base.yaml -> model.default) in the dtype of base.yaml
    (bfloat16) across the available GPUs. Returns ``(model, tokenizer)``; the model is in eval mode."""
    cfg = load_config()["model"]
    hf_id = hf_id or model_spec()["hf_id"]
    dtype = dtype or cfg.get("dtype", "bfloat16")
    torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch_dtype, device_map="auto")
    model.eval()
    return model, tokenizer
