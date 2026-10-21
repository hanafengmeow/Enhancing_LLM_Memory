"""Hidden states at chosen token positions of each text, at every decoder layer, read by forward hooks on
``model.model.layers[L]`` (the raw output of layer L). ``output_hidden_states`` is not used: its last
entry is the final norm's output, not the last layer's, and it keeps every position of every layer.
``logit_lens`` reads such states the way the model reads its last layer's: the final norm and the lm_head
applied to the state of every layer, so a token's rank and log probability can be followed layer by layer.
The hooks (``state_hooks``) and the index math of a left-padded batch (``batch_positions``) are shared with
llm/attention.py, which reads the attention weights in the same pass.
"""

from __future__ import annotations

import torch

from .batching import pad_rows, pad_token_id, position_ids_of, token_ids

LENS_KEYS = ("rank", "logp", "entropy")   # what logit_lens returns per state and layer
LENS_DTYPE = torch.float32                # the lens logits' dtype: a bf16 lm_head ties often (0.125 apart at logit 20)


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


def batch_positions(rows: list[list[int]], positions: list[list[int]], width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The (row, column) of every asked position of a left-padded batch ``width`` tokens wide, in row order
    (``positions[i]``: indices into row i's tokens, negative from the end; IndexError outside the row): the row
    index and the column index as long tensors, one entry per position."""
    row_idx, col_idx = [], []
    for i, (row, pos) in enumerate(zip(rows, positions)):
        for p in pos:
            c = p if p >= 0 else len(row) + p
            if not 0 <= c < len(row):
                raise IndexError(f"position {p} outside a text of {len(row)} tokens")
            row_idx.append(i)
            col_idx.append(width - len(row) + c)          # left padding shifts the row by its pad count
    return torch.tensor(row_idx, dtype=torch.long), torch.tensor(col_idx, dtype=torch.long)


def state_hooks(model, rows_t: torch.Tensor, cols_t: torch.Tensor) -> tuple[list, list]:
    """Forward hooks on every decoder layer that keep its output at ``(rows_t, cols_t)`` as a float32 CPU tensor:
    ``(handles, captured)``, ``captured[L]`` ``[n_positions, d]`` after the pass. The caller removes the handles."""
    layers = model.model.layers
    captured: list[torch.Tensor | None] = [None] * len(layers)

    def capture(layer):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            captured[layer] = h[rows_t.to(h.device), cols_t.to(h.device)].float().cpu()
        return hook

    return [layer.register_forward_hook(capture(L)) for L, layer in enumerate(layers)], captured


def split_by_row(stacked: torch.Tensor, positions: list[list[int]]) -> list[torch.Tensor]:
    """``stacked`` (one entry per asked position, in row order) cut into one tensor per row."""
    out, k = [], 0
    for pos in positions:
        out.append(stacked[k:k + len(pos)])
        k += len(pos)
    return out


def _states_of_rows(model, rows: list[list[int]], positions: list[list[int]], pad_id: int) -> list[torch.Tensor]:
    input_ids, mask = pad_rows(rows, pad_id, "left", model.device)
    rows_t, cols_t = batch_positions(rows, positions, input_ids.shape[1])
    handles, captured = state_hooks(model, rows_t, cols_t)
    try:
        model(input_ids=input_ids, attention_mask=mask, position_ids=position_ids_of(mask),
              use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    return split_by_row(torch.stack(captured, dim=1), positions)         # [n_total_positions, n_layers, d]


def lens_weight(model, dtype: torch.dtype = LENS_DTYPE) -> torch.Tensor:
    """The lm_head's weight in ``dtype`` on its own device, cast once for a whole run of ``logit_lens`` calls
    (Qwen3-32B: 151,936 x 5,120 x 4 bytes, 3.1 GB in float32)."""
    return model.lm_head.weight.detach().to(dtype)


@torch.no_grad()
def logit_lens(model, states: torch.Tensor, targets: list[int], batch_size: int = 16,
               weight: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """The logit lens of ``states`` (``[n, n_layers, d]`` float32 CPU, as ``hidden_states_at`` returns them for one
    position each): the model's final norm and lm_head applied to the state of every layer, as the model itself
    reads its last layer (so at the last layer the result equals the model's own next-token distribution at that
    position), computed in LENS_DTYPE (float32; ``weight``: ``lens_weight`` made once, else cast here) so that the
    ranks are not decided by the ties of a bf16 lm_head. Per state and layer, for ``targets[i]`` (the token the
    model wrote next): ``rank`` (int64; 1 = the most probable token, 1 + the number of vocabulary entries with a
    higher logit), ``logp`` (float32, its log probability) and ``entropy`` (float32, of the whole distribution, in
    nats). Keys: LENS_KEYS; every tensor ``[n, n_layers]`` on the CPU. ``batch_size`` states per lm_head call (a 32B
    model: 64 layers x 152k logits in float32 are 39 MB a state, twice that with the log-softmax)."""
    if states.dim() != 3 or len(targets) != states.shape[0]:
        raise ValueError(f"states must be [n, n_layers, d] with one target per state; got {tuple(states.shape)} and {len(targets)} targets")
    weight = lens_weight(model) if weight is None else weight
    norm = model.model.norm
    ranks, logps, entropies = [], [], []
    for b in range(0, states.shape[0], batch_size):
        part = states[b:b + batch_size].to(device=weight.device, dtype=weight.dtype)   # [B, n_layers, d]
        logits = torch.nn.functional.linear(norm(part).to(weight.dtype), weight)       # [B, n_layers, V]
        logp = torch.log_softmax(logits, dim=-1)
        target = torch.tensor(targets[b:b + batch_size], device=weight.device, dtype=torch.long)
        own = logits.gather(-1, target[:, None, None].expand(-1, logits.shape[1], 1))   # [B, n_layers, 1]
        ranks.append((logits > own).sum(dim=-1).add_(1).cpu())
        logps.append(logp.gather(-1, target[:, None, None].expand(-1, logits.shape[1], 1)).squeeze(-1).cpu())
        entropies.append((-(logp.exp() * logp).sum(dim=-1)).cpu())
    return dict(zip(LENS_KEYS, (torch.cat(ranks), torch.cat(logps), torch.cat(entropies))))
