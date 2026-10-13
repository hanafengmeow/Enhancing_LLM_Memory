"""Open names ("contrast B"): the model's own open answer replayed, matched names minus made-up names.

The model's own filter-stage answer is replayed by teacher forcing (prompt +
stored ``generated_text`` in one forward pass, so the states are the ones the
model had while writing that answer). Every name in the answer is labelled
with the shared scorer: matched (a true author, match level <= 4) or
hallucinated (everything else). Position: the FIRST token of each name (the
state after the model has started that name). d = mean(h at matched names)
- mean(h at hallucinated names). Only papers with at least one matched and
one hallucinated name have a diff.
"""

from __future__ import annotations

import torch

from ....authorship.metrics.recall import Scorer, clean_generated_text, match_level_value
from ....authorship.questions.open import open_messages
from ....llm.chat import render_chat

NAME = "open_names"
POSITION = "first token of each name in the replayed answer"


def name_positions(tokenizer, prompt_text: str, answer_text: str, scorer: Scorer, gold: list[str]):
    """Token index (in prompt + answer) of the first token of every name in
    the answer, with its label. Returns ``(positions_matched, positions_hallucinated)``."""
    cleaned = clean_generated_text(answer_text)
    names = scorer.matcher.splitter.split(cleaned)
    raw = scorer.matcher.find_matches(list(gold), cleaned)
    matched_idx = {m["llm_index"] for m in raw["matches"] if match_level_value(m["match_level"]) <= scorer.threshold}

    full = prompt_text + answer_text
    enc = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    base = len(prompt_text)
    pos_m, pos_h = [], []
    cursor = 0
    for i, name in enumerate(names):
        start = answer_text.find(name, cursor)
        if start < 0:                       # the splitter changed the surface form: skip this name
            continue
        cursor = start + len(name)
        char = base + start
        tok = next((t for t, (s, e) in enumerate(offsets) if s <= char < e or s >= char), None)
        if tok is None:
            continue
        (pos_m if i in matched_idx else pos_h).append(tok)
    return pos_m, pos_h


@torch.no_grad()
def open_names_diff(model, tokenizer, paper: dict, answer_text: str, scorer: Scorer) -> torch.Tensor | None:
    """d = mean(h at matched names) - mean(h at hallucinated names): [n_layers, d], or None."""
    prompt_text = render_chat(tokenizer, open_messages(paper["title"], paper["year"]))
    pos_m, pos_h = name_positions(tokenizer, prompt_text, answer_text, scorer, paper["authors"])
    if not pos_m or not pos_h:
        return None
    enc = tokenizer(prompt_text + answer_text, return_tensors="pt", add_special_tokens=False)
    out = model(**enc.to(model.device), output_hidden_states=True)
    hs = torch.stack([h[0] for h in out.hidden_states[1:]], dim=0).float().cpu()   # [n_layers, seq, d]
    return hs[:, pos_m, :].mean(dim=1) - hs[:, pos_h, :].mean(dim=1)


def diff_function(model, tokenizer, answers: dict[str, str] | None = None):
    """``paper -> diff`` from the paper's stored answer (None without one matched and one made-up name)."""
    scorer = Scorer()

    def diff(paper: dict):
        return open_names_diff(model, tokenizer, paper, (answers or {}).get(paper["paper_id"], ""), scorer)
    return diff
