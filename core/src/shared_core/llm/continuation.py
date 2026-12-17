"""The log-probability of fixed answer continuations after a chat-templated prompt (scheme A's readout,
docs/discussions/codex/design/2026-12-16_name_selection_ab.md section 5): per prompt and per label, the label's token
ids, the log-probability of every label token given the prompt and the label tokens before it, and their sum; the top
next tokens at the first answer position; the sha256 of the prompt's token ids.

Rules:
- A label is tokenized alone (no special tokens). The labels must be non-empty, pairwise different, and none a prefix
  of another (``check_labels``); they may share a first token, and then each is still scored by its full sequence.
- The joined sequence is scored as the prompt's ids followed by the label's ids; a tokenizer that would merge the
  prompt's end with the label's start (the joined text tokenized whole differs) is refused (``check_boundary``), never
  re-tokenized. Both checks run on every prompt before the first forward.
- Fast path: when every label is one token, one forward of the prompt gives all labels from the next-token
  distribution. Otherwise each (prompt, label) row is scored whole. Both give the same numbers (tested).
- Rows are left-padded with position ids from the mask (batching.py), so a padded batch equals single runs, and only
  the last positions' logits are computed (``logits_to_keep``).
- NaN or infinite values are refused (scoring.NonFiniteProbabilityError), never stored.

Worked example (Qwen3 tokenizer): labels {"yes": "Yes", "no": "No"} -> ids {"yes": [9454], "no": [2753]}, the fast
path; {"yes": "Yes, it is", "no": "No, it is not"} -> 4 and 5 ids, the full path; {"yes": "Yes", "no": "Yes indeed"}
-> refused ([9454] is a prefix of [9454, 12824]).
"""

from __future__ import annotations

import hashlib
import json
import math

import torch

from .batching import pad_rows, pad_token_id, position_ids_of, token_ids
from .scoring import NonFiniteProbabilityError


def check_labels(tokenizer, labels: dict[str, str]) -> dict[str, list[int]]:
    """Each label's token ids (tokenized alone); refuses (ValueError) an empty id list, two equal id lists, or one a
    prefix of another. A shared first token is allowed."""
    ids = {name: token_ids(tokenizer, text) for name, text in labels.items()}
    for name, row in ids.items():
        if not row:
            raise ValueError(f"label {name!r} ({labels[name]!r}) is empty: it has no tokens")
    names = list(ids)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if ids[a] == ids[b]:
                raise ValueError(f"labels {a!r} and {b!r} have equal token ids {ids[a]}")
            short, long_ = (a, b) if len(ids[a]) <= len(ids[b]) else (b, a)
            if ids[long_][:len(ids[short])] == ids[short]:
                raise ValueError(f"label {short!r} {ids[short]} is a prefix of label {long_!r} {ids[long_]}: the "
                                 "longer label's probability would be part of the shorter's")
    return ids


def check_boundary(tokenizer, prompt: str, label: str) -> None:
    """Refuses (ValueError) when the prompt followed by the label, tokenized whole, is not the prompt's ids followed by
    the label's ids (the tokenizer would merge tokens across the boundary)."""
    whole, apart = token_ids(tokenizer, prompt + label), token_ids(tokenizer, prompt) + token_ids(tokenizer, label)
    if whole != apart:
        raise ValueError(f"label {label!r}: the tokenizer would merge it with the prompt's end across the boundary "
                         f"(prompt ends {prompt[-20:]!r}; joined ids end {whole[-6:]}, apart {apart[-6:]}): refused, "
                         "not re-tokenized")


def prompt_sha256(ids: list[int]) -> str:
    """The sha256 of a prompt's token ids, as compact JSON."""
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def _finite(values, where: str) -> None:
    if not all(math.isfinite(v) for v in values):
        raise NonFiniteProbabilityError(f"{where}: log-probabilities {list(values)[:8]} are not finite (NaN or "
                                        "infinite logits): not stored. Check the dtype, the weights and the batch.")


def _top(tokenizer, logp_row: torch.Tensor, top_k: int, where: str) -> list[list]:
    if not top_k:
        return []
    top = torch.topk(torch.exp(logp_row), top_k)
    probs = top.values.tolist()
    _finite(probs, where + ", top tokens")
    return [[int(i), tokenizer.decode([int(i)]), float(p)] for p, i in zip(probs, top.indices.tolist())]


def _forward(model, rows: list[list[int]], pad_id: int, keep: int) -> torch.Tensor:
    """Log-softmax over the last ``keep`` positions of left-padded rows: [B, keep, V], float32."""
    input_ids, mask = pad_rows(rows, pad_id, "left", model.device)
    logits = model(input_ids=input_ids, attention_mask=mask, position_ids=position_ids_of(mask),
                   use_cache=False, logits_to_keep=keep).logits[:, -keep:].float()
    return torch.log_softmax(logits, dim=-1)


def _fast(model, tokenizer, prompt_ids, ids, batch_size, top_k, pad_id):
    out = []
    for b in range(0, len(prompt_ids), batch_size):
        logp = _forward(model, prompt_ids[b:b + batch_size], pad_id, 1)[:, -1]
        for r in range(logp.shape[0]):
            where = f"prompt {b + r}"
            token_logps = {name: [float(logp[r, row[0]])] for name, row in ids.items()}
            _finite([v[0] for v in token_logps.values()], where)
            out.append((token_logps, _top(tokenizer, logp[r], top_k, where)))
    return out


def _full(model, tokenizer, prompt_ids, ids, batch_size, top_k, pad_id):
    """Every (prompt, label) row scored whole, batch_size rows per forward; top tokens from the prompt's first row."""
    pairs = [(p, name) for p in range(len(prompt_ids)) for name in ids]
    token_logps = [{} for _ in prompt_ids]
    tops: list[list] = [[] for _ in prompt_ids]
    for b in range(0, len(pairs), batch_size):
        chunk = pairs[b:b + batch_size]
        keep = max(len(ids[name]) for _, name in chunk) + 1
        logp = _forward(model, [prompt_ids[p] + ids[name] for p, name in chunk], pad_id, keep)
        for r, (p, name) in enumerate(chunk):
            n = len(ids[name])
            where = f"prompt {p}, label {name!r}"
            vals = [float(logp[r, keep - n - 1 + k, t]) for k, t in enumerate(ids[name])]
            _finite(vals, where)
            token_logps[p][name] = vals
            if name == next(iter(ids)):
                tops[p] = _top(tokenizer, logp[r, keep - n - 1], top_k, where)
    return list(zip(token_logps, tops))


@torch.no_grad()
def label_logps_batch(model, tokenizer, prompts: list[str], labels: dict[str, str], batch_size: int,
                      top_k: int) -> list[dict]:
    """Per prompt: {"label_ids": {name: ids}, "token_logps": {name: [floats]}, "logp": {name: their sum},
    "top_tokens": [[id, text, prob], ...] at the first answer position (top_k 0: none), "prompt_sha256"}.
    ``batch_size`` is the number of rows per forward: prompts on the fast path, (prompt, label) rows on the full path.
    The labels and every prompt's boundary are checked before the first forward."""
    ids = check_labels(tokenizer, labels)
    for prompt in prompts:
        for text in labels.values():
            check_boundary(tokenizer, prompt, text)
    prompt_ids = [token_ids(tokenizer, p) for p in prompts]
    path = _fast if all(len(row) == 1 for row in ids.values()) else _full
    reads = path(model, tokenizer, prompt_ids, ids, batch_size, top_k, pad_token_id(tokenizer))
    return [{"label_ids": {name: list(row) for name, row in ids.items()},
             "token_logps": {name: token_logps[name] for name in ids},
             "logp": {name: sum(token_logps[name]) for name in ids},
             "top_tokens": top, "prompt_sha256": prompt_sha256(p_ids)}
            for p_ids, (token_logps, top) in zip(prompt_ids, reads)]
