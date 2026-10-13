"""Old-style control: the old team's stage-14 construction. Mean hidden state at the last prompt token
(P1) of the open question for papers the model knows and says (the already_right set), minus the mean
for papers it does not know (the unknown set). Not a contrast pair: it mixes "knowing" with everything
else that differs between the two groups."""

from __future__ import annotations

import torch

from ....authorship.questions.open import open_messages
from ....llm.chat import render_chat
from ....llm.local import last_token_states

NAME = "old_style"


def p1_states(model, tokenizer, papers: list[dict], batch_size: int = 4) -> torch.Tensor:
    """Hidden state at the last prompt token (P1) of the open question, per paper: [n, n_layers, d]."""
    out = []
    for i in range(0, len(papers), batch_size):
        texts = [render_chat(tokenizer, open_messages(p["title"], p["year"])) for p in papers[i:i + batch_size]]
        out.append(last_token_states(model, tokenizer, texts))
    return torch.cat(out) if out else torch.empty(0)


def old_style(h_pos: torch.Tensor, h_neg: torch.Tensor) -> torch.Tensor:
    """mean(P1 states of knows_and_says papers) - mean(P1 states of does_not_know papers)."""
    return h_pos.float().mean(dim=0) - h_neg.float().mean(dim=0)
