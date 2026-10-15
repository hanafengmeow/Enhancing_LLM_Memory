"""The typical hidden-state norm per layer: the unit of the steer stage's strength (alpha_abs = alpha x
typical norm). Measured where the push goes (plan_v3_code.md section 11): at the last prompt token of
the open question and at the generated positions of about 200 papers' own answers, never over the
whole prompt (Qwen3 has a few huge activation dimensions and "\\n\\n" may be an outlier position). The
answer is joined to the prompt by the gap stage's rule (the prompt's token ids must stay unchanged,
else the answer is tokenised apart), so the "last prompt token" is the token the model saw.
"""

from __future__ import annotations

import pandas as pd
import torch

from ...authorship.questions.open import open_messages
from ...llm.batching import token_ids
from ...llm.chat import render_chat
from ...llm.generation import generate_batch
from ...llm.scoring import candidate_tokens
from ...llm.states import hidden_states_of_ids
from .results import TYPICAL_NORM_COLUMNS


def open_prompts(tokenizer, papers: list[dict]) -> list[str]:
    """The open question of every paper in the chat template (the filter and steer stages' prompt)."""
    return [render_chat(tokenizer, open_messages(p["title"], p["year"])) for p in papers]


def joined_ids(tokenizer, prompt: str, answer: str) -> tuple[list[int], bool]:
    """The token ids of the prompt followed by the answer, with the prompt's own ids unchanged: the join
    rule of the gap stage (``llm.scoring.candidate_tokens``). When tokenising the two together changes
    the prompt's ids (the last prompt token merges with the answer's first), the answer is tokenised
    apart and appended, and ``fallback`` is True. So the prompt's last token always sits at index
    ``len(prompt ids) - 1`` and the answer's tokens after it."""
    prompt_ids = token_ids(tokenizer, prompt)
    answer_ids, _, fallback = candidate_tokens(tokenizer, prompt, prompt_ids, answer)
    return prompt_ids + answer_ids, fallback


@torch.no_grad()
def position_norms(model, tokenizer, prompts: list[str], answers: list[str],
                   batch_size: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    """``(last_prompt [n_papers, n_layers], generated [n_generated_positions, n_layers], n_fallback)``: the
    norm of the hidden state at the last prompt token of every prompt, and at every token of the answer
    written after it (generated positions = the answer's tokens), on ids joined by ``joined_ids`` so the
    prompt's tokens are the ones the model saw; ``n_fallback`` = answers tokenised apart. ``batch_size``:
    base.yaml ``vectors.norms_batch_size``."""
    last, gen, n_fallback = [], [], 0
    for b in range(0, len(prompts), batch_size):
        rows, positions = [], []
        for prompt, answer in zip(prompts[b:b + batch_size], answers[b:b + batch_size]):
            n_prompt = len(token_ids(tokenizer, prompt))
            ids, fallback = joined_ids(tokenizer, prompt, answer)
            n_fallback += int(fallback)
            rows.append(ids)
            positions.append(list(range(n_prompt - 1, len(ids))))
        for s in hidden_states_of_ids(model, tokenizer, rows, positions, batch_size=batch_size):
            n = s.norm(dim=-1)                       # [n_positions, n_layers]
            last.append(n[0])
            gen.append(n[1:])
    return torch.stack(last), torch.cat(gen) if gen else torch.empty(0, len(model.model.layers)), n_fallback


@torch.no_grad()
def typical_norm_table(model, tokenizer, papers: list[dict], max_new_tokens: int, batch_size: int) -> pd.DataFrame:
    """One row per layer (TYPICAL_NORM_COLUMNS): ``typical_norm`` = the median norm over the last prompt
    token and the generated positions pooled, ``last_prompt`` and ``generated`` = the medians of each
    alone, ``n_papers``, ``n_positions`` (last prompt tokens + generated positions). The answers are the
    model's own greedy answers to the open question, generated here without a push, ``batch_size`` prompts
    at a time (base.yaml ``vectors.norms_batch_size``)."""
    prompts = open_prompts(tokenizer, papers)
    answers = [g.text for g in generate_batch(model, tokenizer, prompts, max_new_tokens, batch_size=batch_size)]
    last, gen, n_fallback = position_norms(model, tokenizer, prompts, answers, batch_size)
    if n_fallback:
        print(f"[vectors] typical norm: {n_fallback} of {len(answers)} answers were tokenised apart from the prompt (the join changed its tokens)")
    pooled = torch.cat([last, gen]) if gen.numel() else last
    rows = []
    for L in range(last.shape[1]):
        rows.append({"layer": L, "typical_norm": float(pooled[:, L].median()), "last_prompt": float(last[:, L].median()),
                     "generated": float(gen[:, L].median()) if gen.numel() else float("nan"),
                     "n_papers": int(last.shape[0]), "n_positions": int(pooled.shape[0])})
    return pd.DataFrame(rows, columns=list(TYPICAL_NORM_COLUMNS))
