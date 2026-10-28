"""Sampled answers to the open question, one left-padded batch at a time, and the seed of each batch.

gen-select's own code (structure.md section 6: it moves into core/ only when a second experiment samples). The
user's choice (2026-10-28, option A): the model library's own sampler (``model.generate(do_sample=True)``) in large
mixed batches, one seed per batch: ``batch_seed`` of the batch's first row (base seed, paper id, sample index), set
with ``torch.manual_seed`` right before that batch's ``generate``. With the same batch size and paper order a resumed
or repeated run forms the same batches, so it draws the same samples (up to the GPU's batch-dependent numerics, as
for greedy answers).

Every sampling argument is required (code.md: the settings come from the experiment file, the code holds no second
default). ``top_p`` / ``top_k`` None means no cut, and it is passed to ``generate`` as an explicit off value (top_p
1.0, top_k 0, min_p None), because Qwen3's own generation_config.json carries top_k 20 and top_p 0.95, which
``generate`` would otherwise use (``sampling_kwargs``).
"""

from __future__ import annotations

import hashlib

import torch
from shared_core.llm.batching import pad_rows, pad_token_id, token_ids
from shared_core.llm.generation import Generated, split_at_stop, stop_token_ids

TOP_P_OFF, TOP_K_OFF = 1.0, 0          # the values with which transformers adds no top-p / top-k cut
SEED_BITS = 63                         # torch.manual_seed takes a non-negative 64-bit integer
SEED_RULE = ("torch.manual_seed(int.from_bytes(sha256('<seed>:<paper_id>:<sample_index>' of the batch's first row)[:8]) "
             ">> 1) right before each batch's generate; batches of batch_size rows in paper order, each paper's "
             "sample indices 0..n_samples-1 in order")


def batch_seed(base_seed: int, paper_id: str, sample_index: int) -> int:
    """The seed of a batch whose first row is sample ``sample_index`` of ``paper_id`` (SEED_RULE). Example:
    ``batch_seed(42, "e7f4...", 0)`` is the same number in every run, on every machine."""
    digest = hashlib.sha256(f"{int(base_seed)}:{paper_id}:{int(sample_index)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") >> (64 - SEED_BITS)


def check_sampling(temperature, top_p, top_k) -> None:
    """Refuse values ``generate`` would take silently or that mean something else: a temperature that is not above
    0 (0 is greedy, which this is not), a top_p outside (0, 1], a top_k below 1."""
    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or not temperature > 0:
        raise ValueError(f"temperature must be a number above 0, got {temperature!r}")
    if top_p is not None and (isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not 0 < top_p <= 1):
        raise ValueError(f"top_p must be null (no cut) or in (0, 1], got {top_p!r}")
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1):
        raise ValueError(f"top_k must be null (no cut) or an integer of at least 1, got {top_k!r}")


def sampling_kwargs(temperature: float, top_p: float | None, top_k: int | None) -> dict:
    """The decoding arguments given to ``generate``: sampling at ``temperature``; a top-p / top-k cut only when set
    (None: the explicit off value, so the model's own generation config cannot add one); no min-p. The values were
    checked when the experiment file was read (pipeline.load_experiment -> ``check_sampling``)."""
    return {"do_sample": True, "temperature": float(temperature),
            "top_p": TOP_P_OFF if top_p is None else float(top_p),
            "top_k": TOP_K_OFF if top_k is None else int(top_k), "min_p": None}


@torch.no_grad()
def generate_sampled(model, tokenizer, prompts: list[str], *, seed: int, max_new_tokens: int, temperature: float,
                     top_p: float | None, top_k: int | None) -> list[Generated]:
    """One sampled answer per prompt (already in the chat template), all prompts in ONE left-padded batch, after
    ``torch.manual_seed(seed)``. Each answer is cut at the first end token, as the greedy answers are
    (shared_core.llm.generation): text, tokens, ``finish_reason`` "stop" or "length", the end token."""
    kwargs = sampling_kwargs(temperature, top_p, top_k)
    pad_id, stops = pad_token_id(tokenizer), stop_token_ids(model, tokenizer)
    input_ids, mask = pad_rows([token_ids(tokenizer, p) for p in prompts], pad_id, "left", model.device)
    torch.manual_seed(int(seed))
    gen = model.generate(input_ids=input_ids, attention_mask=mask, max_new_tokens=int(max_new_tokens),
                         pad_token_id=pad_id, eos_token_id=sorted(stops), **kwargs)
    out = []
    for ids in gen[:, input_ids.shape[1]:].tolist():
        kept, why = split_at_stop(ids, stops)
        out.append(Generated(tokenizer.decode(kept, skip_special_tokens=True), kept, why,
                             ids[len(kept)] if why == "stop" else None))
    return out
