"""The answers of one setting: greedy generation of the open question (the pairs file's x_text, Step 1's prompt byte for
byte) with the setting's push at every position of the layer (shared_core.llm.generation.generate_batch with a
shared_core.llm.hooks.Steer in mode "all", as the vector was trained), each answer scored against the paper's true
authors by the metric panel (shared_core.authorship.metrics.panel), with the best match level for the rescued papers.
Every setting of a run is answered at the same batch size, the baseline among them (the comparison stays within one
job's batching)."""

from __future__ import annotations

from shared_core.authorship.metrics.panel import answer_matches, panel
from shared_core.llm.generation import generate_batch
from shared_core.llm.hooks import Steer
from shared_core.stats.rescues import best_level

POSITION = "all"
PAPER_COLUMNS = ("paper_id", "group", "block_id", "citation_bin")     # copied from the pairs file into every answer row
PANEL_COLUMNS = ("parse_class", "n_names", "names", "m", "h", "u", "hr2", "info", "m_strict")


def answer_rows(model, tokenizer, setting_id: str, papers: list[dict], pushed, layer: int, batch_size: int,
                max_new_tokens: int) -> list[dict]:
    """One row per paper (results.ANSWER_COLUMNS but batch_index), in the papers' order; ``pushed`` = settings.push's
    ``(direction, alpha_abs)`` or None for the baseline."""
    steer = None if pushed is None else Steer(layer, pushed[0], pushed[1], POSITION)
    gens = generate_batch(model, tokenizer, [p["x_text"] for p in papers], max_new_tokens, steer=steer,
                          batch_size=batch_size)
    rows = []
    for p, g in zip(papers, gens):
        scores = panel(p["authors"], g.text, g.finish_reason)
        levels = answer_matches(p["authors"], g.text, g.finish_reason)["levels"]
        rows.append({"setting": setting_id, **{c: p[c] for c in PAPER_COLUMNS}, "text": g.text,
                     "finish_reason": g.finish_reason, "n_tokens": g.n_tokens,
                     **{c: scores[c] for c in PANEL_COLUMNS}, "best_level": best_level(levels)})
    return rows
