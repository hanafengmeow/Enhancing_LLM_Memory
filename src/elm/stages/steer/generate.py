"""The generate path under steering: several papers at one setting per left-padded batch (one push per
batch, the same vector in every row). Two modes: ``answers`` (greedy, model.max_new_tokens, scored with
the metric panel: plan v3 section 1.2) and ``first_name`` (S3 of section 5: at most a few tokens, the
text before the first ";" is the first name written; FA@1 and "any true author first" from the panel).
"""

from __future__ import annotations

from ...authorship.metrics.panel import panel
from ...llm.generation import generate_batch
from ...llm.hooks import Steer
from .directions import Directions
from .results import BASELINE
from .settings import Setting

NAME_END = (";", "\n")


def first_name_of(text: str) -> str:
    """The first name written: the text before the first ";" or line break, stripped."""
    out = text or ""
    for mark in NAME_END:
        out = out.split(mark, 1)[0]
    return out.strip()


def steer_for(setting: Setting | None, directions: Directions | None) -> Steer | None:
    """The push of one setting for a whole batch (None for the baseline)."""
    if setting is None:
        return None
    if directions is None:
        raise ValueError("steered settings need the directions of the vectors runs")
    return Steer(setting.layer, directions.vector(setting), directions.alpha_abs(setting), setting.position)


def answer_rows(model, tokenizer, papers: list[dict], prompts: list[str], setting: Setting | None,
                directions: Directions | None, max_new_tokens: int, batch_size: int) -> list[dict]:
    """One answers.jsonl row per paper under one setting (None = the baseline)."""
    setting_id = setting.setting_id if setting else BASELINE
    gens = generate_batch(model, tokenizer, prompts, max_new_tokens, steer=steer_for(setting, directions), batch_size=batch_size)
    rows = []
    for i, (p, g) in enumerate(zip(papers, gens)):
        rows.append({"paper_id": p["paper_id"], "setting_id": setting_id, "generated_text": g.text,
                     "finish_reason": g.finish_reason, "n_tokens": g.n_tokens,
                     **panel(p["authors"], g.text, g.finish_reason), "batch_id": f"{setting_id}:{i // batch_size}"})
    return rows


def first_name_rows(model, tokenizer, papers: list[dict], prompts: list[str], setting: Setting | None,
                    directions: Directions | None, max_new_tokens: int, batch_size: int) -> list[dict]:
    """One first_names.jsonl row per paper under one setting: the first name written, whether it is the
    first true author (``fa1``) and whether it is any true author (``any_true_first``)."""
    setting_id = setting.setting_id if setting else BASELINE
    gens = generate_batch(model, tokenizer, prompts, max_new_tokens, steer=steer_for(setting, directions), batch_size=batch_size)
    rows = []
    for i, (p, g) in enumerate(zip(papers, gens)):
        name = first_name_of(g.text)
        scored = panel(p["authors"], name)
        rows.append({"paper_id": p["paper_id"], "setting_id": setting_id, "first_name": name, "fa1": scored["fa1"],
                     "any_true_first": scored["first_is_any_true"], "batch_id": f"{setting_id}:{i // batch_size}"})
    return rows
