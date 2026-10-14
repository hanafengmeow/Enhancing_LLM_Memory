"""Hidden states at chosen token positions of each text, at every decoder layer, read by forward hooks on
``model.model.layers[L]`` (the raw output of layer L). ``output_hidden_states`` is not used: its last
entry is the final norm's output, not the last layer's, and it keeps every position of every layer.
"""

from __future__ import annotations

import torch

from .batching import pad_rows, pad_token_id, position_ids_of, token_ids


@torch.no_grad()
def hidden_states_at(model, tokenizer, texts: list[str], positions: list[list[int]] | None = None,
                     batch_size: int = 8) -> list[torch.Tensor]:
    """One ``[n_positions, n_layers, d]`` float32 CPU tensor per text. ``positions[i]`` are indices into
    text i's tokens (negative counts from the end; default ``[-1]``, the last token). Texts run in
    left-padded batches with position ids from the attention mask, so a batch equals the single runs."""
    return hidden_states_of_ids(model, tokenizer, [token_ids(tokenizer, t) for t in texts], positions, batch_size)


@torch.no_grad()
def hidden_states_of_ids(model, tokenizer, rows: list[list[int]], positions: list[list[int]] | None = None,
                         batch_size: int = 8) -> list[torch.Tensor]:
    """The same as ``hidden_states_at`` for rows of token ids already made (a prompt and an answer joined
    by the caller's rule, e.g. stages/vectors/norms.py)."""
    positions = positions if positions is not None else [[-1] for _ in rows]
    if len(positions) != len(rows):
        raise ValueError(f"{len(positions)} position lists for {len(rows)} rows")
    pad_id, out = pad_token_id(tokenizer), []
    for b in range(0, len(rows), batch_size):
        out += _states_of_rows(model, rows[b:b + batch_size], positions[b:b + batch_size], pad_id)
    return out


def _states_of_rows(model, rows: list[list[int]], positions: list[list[int]], pad_id: int) -> list[torch.Tensor]:
    input_ids, mask = pad_rows(rows, pad_id, "left", model.device)
    width = input_ids.shape[1]
    row_idx, col_idx = [], []
    for i, (row, pos) in enumerate(zip(rows, positions)):
        for p in pos:
            c = p if p >= 0 else len(row) + p
            if not 0 <= c < len(row):
                raise IndexError(f"position {p} outside a text of {len(row)} tokens")
            row_idx.append(i)
            col_idx.append(width - len(row) + c)          # left padding shifts the row by its pad count
    rows_t = torch.tensor(row_idx, dtype=torch.long)
    cols_t = torch.tensor(col_idx, dtype=torch.long)
    layers = model.model.layers
    captured: list[torch.Tensor | None] = [None] * len(layers)

    def capture(layer):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            captured[layer] = h[rows_t.to(h.device), cols_t.to(h.device)].float().cpu()
        return hook

    handles = [layer.register_forward_hook(capture(L)) for L, layer in enumerate(layers)]
    try:
        model(input_ids=input_ids, attention_mask=mask, position_ids=position_ids_of(mask),
              use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    stacked = torch.stack(captured, dim=1)                # [n_total_positions, n_layers, d]
    out, k = [], 0
    for pos in positions:
        out.append(stacked[k:k + len(pos)])
        k += len(pos)
    return out


def last_token_states(model, tokenizer, texts: list[str]) -> torch.Tensor:
    """Hidden state of the LAST token of each text at every layer: ``[n_texts, n_layers, d]`` (float32,
    CPU). Entry ``L`` of the layer axis is the output of ``model.model.layers[L]``."""
    return torch.stack([s[0] for s in hidden_states_at(model, tokenizer, texts)])
