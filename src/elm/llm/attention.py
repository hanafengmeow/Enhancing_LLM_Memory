"""Attention weights at chosen query positions of each text, at every layer and head, summed over a span of key
tokens (``attention_mass_of_ids``): how much a position attends to, e.g., the title tokens of the prompt; and the
same pass with the hidden states read too (``states_and_mass_of_ids``: one forward pass, both kinds of hooks).

The weights exist only under the eager attention implementation (sdpa and flash attention never materialise
them), so the pass runs inside ``eager_attention`` (the model's attention implementation switched to eager and
restored after; transformers >= 4.48 looks the implementation up at every forward). The weights are read by a
forward hook on ``model.model.layers[L].self_attn``, whose output is ``(attn_output, attn_weights)`` with
``attn_weights`` ``[B, n_heads, T, T]`` (softmax in float32, cast to the model's dtype); the hook keeps only the mass
of the asked positions onto their span and the full tensor is freed with the layer, so the peak memory above the
model is ONE layer's weights, ``B x n_heads x T x T`` floats (Qwen3-32B, 64 heads, 8 rows of 300 tokens: about
0.2 GB), never the whole stack that ``output_attentions=True`` would keep (64 layers: about 12 GB). Eager attention
is slower than sdpa; a few hundred rows are seconds.

Rows are left-padded with position ids from the attention mask, as llm/states.py and llm/generation.py do, so a
batch equals the single runs (bf16 kernels aside).
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

from .batching import pad_rows, pad_token_id, position_ids_of
from .states import batch_positions, split_by_row, state_hooks

EAGER = "eager"


@contextmanager
def eager_attention(model):
    """The model's attention implementation switched to eager for the block, and restored after (so the rest
    of a stage keeps sdpa). A model that was loaded with eager is left alone."""
    before = model.config._attn_implementation
    if before != EAGER:
        model.set_attn_implementation(EAGER)
    try:
        yield
    finally:
        if before != EAGER:
            model.set_attn_implementation(before)


def _check_rows(rows, positions, spans) -> None:
    if len(positions) != len(rows) or len(spans) != len(rows):
        raise ValueError(f"{len(positions)} position lists and {len(spans)} spans for {len(rows)} rows")
    for row, (s, e) in zip(rows, spans):
        if not 0 <= s < e <= len(row):
            raise IndexError(f"span ({s}, {e}) outside a text of {len(row)} tokens")


@torch.no_grad()
def attention_mass_of_ids(model, tokenizer, rows: list[list[int]], positions: list[list[int]],
                          spans: list[tuple[int, int]], batch_size: int = 8) -> list[torch.Tensor]:
    """One ``[n_positions, n_layers, n_heads]`` float32 CPU tensor per row: for each query position of the row
    (``positions[i]``, indices into the row's tokens; negative counts from the end) the attention weights it puts
    on the key tokens ``spans[i] = (start, end)`` of the same row (token indices, ``end`` excluded), summed over
    that span, at every layer and head. A position before its span gets 0 (causal attention); the whole row as
    the span gives 1 at every position. ``batch_size`` rows per forward pass."""
    _check_rows(rows, positions, spans)
    pad_id, out = pad_token_id(tokenizer), []
    with eager_attention(model):
        for b in range(0, len(rows), batch_size):
            out += _mass_of_rows(model, rows[b:b + batch_size], positions[b:b + batch_size], spans[b:b + batch_size], pad_id)[1]
    return out


@torch.no_grad()
def states_and_mass_of_ids(model, tokenizer, rows: list[list[int]], positions: list[list[int]],
                           spans: list[tuple[int, int]], batch_size: int = 8) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """``attention_mass_of_ids`` and llm/states.hidden_states_of_ids from ONE eager forward pass per batch (both
    hooks on the same kernel: the states are read under eager attention too): ``(states, masses)``, per row
    ``[n_positions, n_layers, d]`` and ``[n_positions, n_layers, n_heads]`` float32 CPU tensors."""
    _check_rows(rows, positions, spans)
    pad_id, states, masses = pad_token_id(tokenizer), [], []
    with eager_attention(model):
        for b in range(0, len(rows), batch_size):
            s, m = _mass_of_rows(model, rows[b:b + batch_size], positions[b:b + batch_size], spans[b:b + batch_size], pad_id, states=True)
            states += s
            masses += m
    return states, masses


def mass_hooks(model, rows_t: torch.Tensor, cols_t: torch.Tensor, keys_t: torch.Tensor) -> tuple[list, list]:
    """Forward hooks on every layer's attention module that keep, per asked position ``(rows_t, cols_t)``, its
    weights summed over the key mask ``keys_t`` (``[n_positions, T]``) as a float32 CPU tensor ``[n_positions,
    n_heads]``: ``(handles, captured)``. The module must return its weights (eager); RuntimeError otherwise."""
    layers = model.model.layers
    captured: list[torch.Tensor | None] = [None] * len(layers)

    def capture(layer):
        def hook(module, args, output):
            weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
            if weights is None:
                raise RuntimeError(f"layer {layer}: the attention module returned no weights (attention implementation "
                                   f"{model.config._attn_implementation!r}, not eager)")
            w = weights[rows_t.to(weights.device), :, cols_t.to(weights.device), :].float()   # [n_pos, n_heads, T]
            captured[layer] = (w * keys_t.to(w.device)[:, None, :]).sum(dim=-1).cpu()          # [n_pos, n_heads]
        return hook

    return [layer.self_attn.register_forward_hook(capture(L)) for L, layer in enumerate(layers)], captured


def _mass_of_rows(model, rows: list[list[int]], positions: list[list[int]], spans: list[tuple[int, int]],
                  pad_id: int, states: bool = False) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """One batch: ``(states per row, masses per row)``; the states only when asked (``[]`` otherwise)."""
    input_ids, mask = pad_rows(rows, pad_id, "left", model.device)
    width = input_ids.shape[1]
    rows_t, cols_t = batch_positions(rows, positions, width)
    key_masks = []
    for row, pos, (s, e) in zip(rows, positions, spans):
        shift = width - len(row)                                # left padding shifts the row by its pad count
        keys = torch.zeros(width)
        keys[shift + s:shift + e] = 1.0
        key_masks += [keys] * len(pos)
    keys_t = torch.stack(key_masks) if key_masks else torch.zeros(0, width)   # [n_total_positions, T]
    handles, captured = mass_hooks(model, rows_t, cols_t, keys_t)
    state_handles, state_parts = state_hooks(model, rows_t, cols_t) if states else ([], [])
    try:
        model(input_ids=input_ids, attention_mask=mask, position_ids=position_ids_of(mask), use_cache=False, logits_to_keep=1)
    finally:
        for h in handles + state_handles:
            h.remove()
    masses = split_by_row(torch.stack(captured, dim=1), positions)       # [n_total_positions, n_layers, n_heads]
    return (split_by_row(torch.stack(state_parts, dim=1), positions) if states else []), masses
