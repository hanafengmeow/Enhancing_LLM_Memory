"""Greedy generation for a list of prompts in left-padded batches (the open answer, 96 tokens; the
first-name mode, 10), with an optional push per row (hooks.Steer). Each answer comes back with the
new text, why it stopped, the token it stopped at and its token count. ``generate`` is given the stop ids
(``stop_token_ids``) itself, so an answer ends at ``<|im_end|>`` even when the model's generation config
does not list it, instead of running on to max_new_tokens.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import torch

from ..common.config import load_config
from .batching import assistant_starts, pad_rows, pad_token_id, token_ids
from .hooks import Steer

FINISH_REASONS = ("stop", "length")


@dataclass
class Generated:
    """One answer: the new text (special tokens left out), its tokens up to the end-of-turn token,
    ``finish_reason`` "stop" (the model wrote an end token) or "length" (cut by max_new_tokens), and
    ``stop_token_id``, the end token it wrote (None when cut), so a run can count how many answers ended
    at ``<|im_end|>`` (the speed test prints it)."""

    text: str
    token_ids: list[int]
    finish_reason: str
    stop_token_id: int | None = None

    @property
    def n_tokens(self) -> int:
        return len(self.token_ids)


def stop_token_ids(model, tokenizer) -> set[int]:
    """The ids that end an answer, read from the model's generation config (Qwen3: ``<|im_end|>`` and
    ``<|endoftext|>``) and the tokenizer's end-of-text id (Qwen3: ``<|im_end|>``); never written down here.
    ``generate`` stops at every one of them (``_generate_rows`` passes them), and the answer is cut at the
    first one (``split_at_stop``). The pad id written after a finished row differs from the end-of-turn
    id, so the first stop token of a row is its own."""
    eos = getattr(model.generation_config, "eos_token_id", None)
    ids = set(eos) if isinstance(eos, (list, tuple)) else ({eos} if eos is not None else set())
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids


def split_at_stop(ids: list[int], stop_ids) -> tuple[list[int], str]:
    """The tokens before the first stop token, with "stop"; all of them with "length" when there is none."""
    for i, t in enumerate(ids):
        if t in stop_ids:
            return list(ids[:i]), "stop"
    return list(ids), "length"


@torch.no_grad()
def generate_batch(model, tokenizer, prompts: list[str], max_new_tokens: int | None = None,
                   steer: Steer | None = None, batch_size: int = 8) -> list[Generated]:
    """Greedy decoding of every prompt (already in the chat template), ``batch_size`` prompts per
    left-padded batch; ``steer`` adds its push to each row (its ``[B, d]`` vectors follow the prompts).
    One answer per prompt, in order. Default ``max_new_tokens``: base.yaml -> model.max_new_tokens."""
    max_new_tokens = max_new_tokens or int(load_config()["model"]["max_new_tokens"])
    pad_id, stops = pad_token_id(tokenizer), stop_token_ids(model, tokenizer)
    out: list[Generated] = []
    for b in range(0, len(prompts), batch_size):
        rows = [token_ids(tokenizer, p) for p in prompts[b:b + batch_size]]
        part = steer.rows(b, b + len(rows)) if steer is not None else None
        out += _generate_rows(model, tokenizer, rows, max_new_tokens, part, pad_id, stops)
    return out


def _generate_rows(model, tokenizer, rows: list[list[int]], max_new_tokens: int, steer: Steer | None,
                   pad_id: int, stops: set[int]) -> list[Generated]:
    """One left-padded batch, greedy; ``generate`` stops a row at any of ``stops`` (given explicitly, not
    left to the generation config)."""
    input_ids, mask = pad_rows(rows, pad_id, "left", model.device)
    hook = (steer.hook(model, prompt_len=[len(r) for r in rows], assistant_start=assistant_starts(tokenizer, rows))
            if steer is not None else nullcontext())
    with hook:
        gen = model.generate(
            input_ids=input_ids, attention_mask=mask, max_new_tokens=max_new_tokens,
            do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=pad_id,
            eos_token_id=sorted(stops),
        )
    return decode_rows(gen, input_ids.shape[1], tokenizer, stops)


def decode_rows(gen: torch.Tensor, prompt_width: int, tokenizer, stops: set[int]) -> list[Generated]:
    """The answers of one ``generate`` call: each row's tokens after the ``prompt_width`` columns of the padded
    prompt, cut at its first stop id (``split_at_stop``) and decoded without special tokens; the stop token it wrote,
    or None when cut by max_new_tokens. Shared by greedy decoding (``_generate_rows``) and an experiment's sampling."""
    out = []
    for ids in gen[:, prompt_width:].tolist():
        kept, why = split_at_stop(ids, stops)
        out.append(Generated(tokenizer.decode(kept, skip_special_tokens=True), kept, why,
                             ids[len(kept)] if why == "stop" else None))
    return out


def generate_greedy(model, tokenizer, prompt_text: str, max_new_tokens: int | None = None) -> str:
    """One prompt, greedy, the new text only (the filter stage's open answer)."""
    return generate_batch(model, tokenizer, [prompt_text], max_new_tokens)[0].text
