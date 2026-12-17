"""Scheme A: per-candidate binary recognition (docs/discussions/codex/design/2026-12-16_name_selection_ab.md section 5).
One prompt per candidate (rendered by the experiment from its own template); the readout is the log-probability of the
full "Yes" and "No" label sequences (llm/continuation.py); score = L_yes - L_no; label mass = exp(L_yes) + exp(L_no),
the probability of the two complete labels, kept as a diagnostic only (no filter, no adjustment).

Worked example: L_yes = -1.2, L_no = -0.4 -> score -0.8, label mass exp(-1.2) + exp(-0.4) = 0.972.
"""

from __future__ import annotations

import math

from ..llm.continuation import label_logps_batch
from .schema import Question

LABEL_NAMES = ("yes", "no")      # the keys of the labels an experiment passes: {"yes": <text>, "no": <text>}

ROW_COLUMNS = {                  # one raw row per candidate
    "question_id": str, "candidate_id": int, "text": str,
    "prompt_sha256": str,        # sha256 of the rendered prompt's token ids (continuation.prompt_sha256)
    "label_ids": dict,           # {"yes": [ids], "no": [ids]}
    "token_logps": dict,         # {"yes": [log p per label token], "no": [...]}
    "l_yes": float, "l_no": float,
    "score": float,              # l_yes - l_no
    "label_mass": float,         # exp(l_yes) + exp(l_no)
    "top_tokens": list,          # [[id, text, prob], ...] at the first answer position
}


def items(questions: list[Question]) -> list[dict]:
    """One item per candidate, in question order then place order (an empty pool gives none)."""
    return [{"question_id": c.question_id, "candidate_id": c.candidate_id, "text": c.text}
            for q in questions for c in q.candidates]


def score_rows(model, tokenizer, prompts: list[str], items: list[dict], labels: dict[str, str], batch_size: int,
               top_k: int) -> list[dict]:
    """The raw rows, one per item (``prompts[i]`` is item i's rendered prompt). The labels and every prompt's boundary
    are checked before the first forward (continuation.label_logps_batch)."""
    if set(labels) != set(LABEL_NAMES):
        raise ValueError(f"labels must have exactly the keys {LABEL_NAMES}, got {sorted(labels)}")
    if len(prompts) != len(items):
        raise ValueError(f"{len(prompts)} prompts for {len(items)} items: one prompt per item")
    reads = label_logps_batch(model, tokenizer, prompts, {n: labels[n] for n in LABEL_NAMES}, batch_size, top_k)
    rows = []
    for item, read in zip(items, reads):
        l_yes, l_no = read["logp"]["yes"], read["logp"]["no"]
        rows.append({"question_id": item["question_id"], "candidate_id": item["candidate_id"], "text": item["text"],
                     "prompt_sha256": read["prompt_sha256"], "label_ids": read["label_ids"],
                     "token_logps": read["token_logps"], "l_yes": l_yes, "l_no": l_no, "score": l_yes - l_no,
                     "label_mass": math.exp(l_yes) + math.exp(l_no), "top_tokens": read["top_tokens"]})
    return rows


def scores(rows: list[dict]) -> dict[tuple[str, int], float]:
    """{(question_id, candidate_id): score}; a candidate held twice is refused."""
    out: dict[tuple[str, int], float] = {}
    for r in rows:
        key = (r["question_id"], r["candidate_id"])
        if key in out:
            raise ValueError(f"candidate {key} has two rows")
        out[key] = r["score"]
    return out
