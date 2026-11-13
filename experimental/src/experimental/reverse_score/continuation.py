"""Log probabilities of a given continuation after a given prefix, token by token: the one scoring loop of the study.
scoring.py (the reverse direction: the title after a candidate list) and forward.py (the forward direction: an answer
after the open question) both prepare token ids and call it.

Taken out of scoring.score_titles (Codex, e3389d1) unchanged in what it computes: prefix and target ids are joined,
padded on the right, and only the target positions' logits are read (float32 for the log softmax); the first target
token is predicted by the last prefix position. Nothing is truncated, and a non-finite score is refused.
"""

from __future__ import annotations

import torch

from shared_core.llm.batching import pad_rows, pad_token_id, position_ids_of


@torch.inference_mode()
def score_spans(model, tokenizer, spans: list[tuple[str, list[int], list[int]]], *, batch_size: int,
                device=None) -> list[list[float]]:
    """For each ``(example id, prefix ids, target ids)`` the log probability of every target token, in order."""
    if model.training:
        raise ValueError("score_titles requires model.eval(); dropout would change the measurement")
    if device is None:
        device = model.get_input_embeddings().weight.device
    pad = pad_token_id(tokenizer)
    if pad is None:
        raise ValueError("tokenizer has neither a padding nor an EOS token id")
    context_limit = getattr(model.config, "max_position_embeddings", None)
    for example_id, prefix_ids, target_ids in spans:
        if not prefix_ids or not target_ids:
            raise ValueError(f"{example_id}: prefix and target must each contain at least one token")
        total = len(prefix_ids) + len(target_ids)
        if context_limit is not None and total > context_limit:
            raise ValueError(f"{example_id}: {total} tokens exceed context limit {context_limit}; not truncated")
    out = []
    for offset in range(0, len(spans), batch_size):
        part = spans[offset:offset + batch_size]
        ids, mask = pad_rows([p + t for _, p, t in part], pad, side="right", device=device)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=position_ids_of(mask), use_cache=False).logits
        for index, (example_id, prefix_ids, target_ids) in enumerate(part):
            start, count = len(prefix_ids), len(target_ids)
            target_logits = logits[index, start - 1:start + count - 1].float()
            targets = torch.tensor(target_ids, device=target_logits.device, dtype=torch.long)
            logps = target_logits.log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)
            if len(logps) != count or not torch.isfinite(logps).all():
                raise ValueError(f"{example_id}: missing or nonfinite title log probabilities")
            out.append(logps.cpu().tolist())
        del logits
    return out
