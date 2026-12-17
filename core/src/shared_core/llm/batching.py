"""Rows of token ids as one padded batch, so that every row equals its own single run.

Prompts are padded on the LEFT (the last prompt token stays at index -1, as ``generate`` wants);
teacher-forced sequences on the RIGHT. Position ids come from the attention mask, so a padded row sees
exactly the positions it would see alone ("content positions": 0, 1, 2, ... over its real tokens).
The steering hook (hooks.py) keys on these positions, which is what makes a padded batch and a single run
steer the same tokens.

(Copied from elm.llm.batching lines 1-78; the speed test's checks are left out.)
"""

from __future__ import annotations

import torch

PAD_SIDES = ("left", "right")
TURN_START_TOKEN = "<|im_start|>"     # opens every turn of the Qwen chat template; the assistant's is the last one
TURN_END_TOKEN = "<|im_end|>"         # closes every turn: an answer that ends as the template asks stops at it


def token_ids(tokenizer, text: str) -> list[int]:
    """The ids of a text that already carries the chat template (no special tokens are added)."""
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def pad_token_id(tokenizer) -> int:
    """The pad id, read from the tokenizer (Qwen3: 151643, not the end-of-turn id 151645); the end-of-text
    id when the tokenizer has no pad token."""
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id


def context_length(model) -> int:
    """The model's context in tokens: its config's max_position_embeddings, else its text config's (a multimodal
    wrapper such as Mistral3Config holds it only there); a model with neither is refused."""
    context = getattr(model.config, "max_position_embeddings", None)
    if context is None and hasattr(model.config, "get_text_config"):
        context = getattr(model.config.get_text_config(), "max_position_embeddings", None)
    if not isinstance(context, int) or context < 1:
        raise ValueError(f"the model's config gives no max_position_embeddings (top level or text config): {context!r}")
    return context


def pad_rows(rows: list[list[int]], pad_id: int, side: str = "left",
             device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(input_ids, attention_mask)`` as ``[B, T]`` long tensors, ``T`` the longest row."""
    if side not in PAD_SIDES:
        raise ValueError(f"side must be one of {PAD_SIDES}, got {side!r}")
    width = max((len(r) for r in rows), default=0)
    input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, r in enumerate(rows):
        where = slice(width - len(r), width) if side == "left" else slice(0, len(r))
        input_ids[i, where] = torch.tensor(r, dtype=torch.long)
        mask[i, where] = 1
    return input_ids.to(device), mask.to(device)


def position_ids_of(attention_mask: torch.Tensor) -> torch.Tensor:
    """Content positions of a padded batch: 0, 1, 2, ... over the real tokens of each row, 0 at the pads
    (the same rule as ``generate``)."""
    pos = attention_mask.long().cumsum(-1) - 1
    return pos.masked_fill(attention_mask == 0, 0)


def last_index(row: list[int], token_id: int) -> int:
    """The last index of ``token_id`` in ``row``, -1 when absent."""
    for i in range(len(row) - 1, -1, -1):
        if row[i] == token_id:
            return i
    return -1


def assistant_starts(tokenizer, rows: list[list[int]]) -> list[int]:
    """The index of the ``<|im_start|>`` that opens the assistant turn in each row (the last one in the row;
    -1 when the row has no turn at all)."""
    tid = tokenizer.convert_tokens_to_ids(TURN_START_TOKEN)
    return [last_index(r, tid) for r in rows]
