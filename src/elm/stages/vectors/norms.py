"""The typical hidden-state norm per layer: the unit of the steer stage's strength (alpha_abs = alpha x
typical norm). Measured where the push goes (plan_v3_code.md section 11): at the last prompt token of
the open question and at the generated positions of about 200 papers' own answers, never over the
whole prompt (Qwen3 has a few huge activation dimensions and "\\n\\n" may be an outlier position).
"""

from __future__ import annotations

import pandas as pd
import torch

from ...authorship.questions.open import open_messages
from ...llm.batching import token_ids
from ...llm.chat import render_chat
from ...llm.generation import generate_batch
from ...llm.states import hidden_states_at
from .results import TYPICAL_NORM_COLUMNS


def open_prompts(tokenizer, papers: list[dict]) -> list[str]:
    """The open question of every paper in the chat template (the filter and steer stages' prompt)."""
    return [render_chat(tokenizer, open_messages(p["title"], p["year"])) for p in papers]


@torch.no_grad()
def position_norms(model, tokenizer, prompts: list[str], answers: list[str],
                   batch_size: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """``(last_prompt [n_papers, n_layers], generated [n_generated_positions, n_layers])``: the norm of the
    hidden state at the last prompt token of every prompt, and at every token of the answer written after
    it (the prompt and the answer tokenised together; generated positions = the tokens after the prompt)."""
    last, gen = [], []
    for b in range(0, len(prompts), batch_size):
        texts, positions = [], []
        for prompt, answer in zip(prompts[b:b + batch_size], answers[b:b + batch_size]):
            n_prompt = len(token_ids(tokenizer, prompt))
            n_total = len(token_ids(tokenizer, prompt + answer))
            texts.append(prompt + answer)
            positions.append(list(range(n_prompt - 1, n_total)))
        for s in hidden_states_at(model, tokenizer, texts, positions, batch_size=batch_size):
            n = s.norm(dim=-1)                       # [n_positions, n_layers]
            last.append(n[0])
            gen.append(n[1:])
    return torch.stack(last), torch.cat(gen) if gen else torch.empty(0, len(model.model.layers))


@torch.no_grad()
def typical_norm_table(model, tokenizer, papers: list[dict], max_new_tokens: int, batch_size: int = 8) -> pd.DataFrame:
    """One row per layer (TYPICAL_NORM_COLUMNS): ``typical_norm`` = the median norm over the last prompt
    token and the generated positions pooled, ``last_prompt`` and ``generated`` = the medians of each
    alone, ``n_papers``, ``n_positions`` (last prompt tokens + generated positions). The answers are the
    model's own greedy answers to the open question, generated here without a push."""
    prompts = open_prompts(tokenizer, papers)
    answers = [g.text for g in generate_batch(model, tokenizer, prompts, max_new_tokens, batch_size=batch_size)]
    last, gen = position_norms(model, tokenizer, prompts, answers, batch_size)
    pooled = torch.cat([last, gen]) if gen.numel() else last
    rows = []
    for L in range(last.shape[1]):
        rows.append({"layer": L, "typical_norm": float(pooled[:, L].median()), "last_prompt": float(last[:, L].median()),
                     "generated": float(gen[:, L].median()) if gen.numel() else float("nan"),
                     "n_papers": int(last.shape[0]), "n_positions": int(pooled.shape[0])})
    return pd.DataFrame(rows, columns=list(TYPICAL_NORM_COLUMNS))
