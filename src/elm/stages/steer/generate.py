"""The generate path under steering: several papers at one setting per left-padded batch (one push per
batch, the same vector in every row). Two modes: ``answers`` (greedy, model.max_new_tokens, scored with
the metric panel: plan v3 section 1.2; with ``grid.rerun_cut_off`` = a budget, the papers whose answer hit the
limit are generated again under the same push with that budget, and the second answer is stored with its own
panel in the ``_rerun`` columns: plan v3 section 8, how much the budget hides) and ``first_name`` (S3 of
section 5: at most a few tokens, the text before the first ";" is the first name written; FA@1 and "the first
name is any true author" from the panel, under the panel's names).
"""

from __future__ import annotations

from pathlib import Path

from ...authorship.metrics.panel import CUT_OFF_REASON, PANEL_KEYS, panel
from ...common.config import ConfigError
from ...common.files import iter_jsonl_resume
from ...llm.generation import generate_batch
from ...llm.hooks import Steer
from .results import ANSWER_TEXT_KEYS, BASELINE, FIRST_NAME_METRICS, RERUN_KEYS, RERUN_SUFFIX, ROW_FILES
from .settings import Directions, Setting

NAME_END = (";", "\n")
ORDERS = ("by_setting", "by_cell")  # grid.order (base.yaml steer.order): expand_grid's order, or cell by cell (run_order)


def run_order(settings: list[Setting], order: str, first_layers=()) -> list[Setting]:
    """The order the settings are generated in; no row changes (each setting batches its own papers, generate.py).
    ``by_cell``: every setting of a cell (its real vectors, then its controls) before the next cell, the layers coarse
    to fine (0, 32, 16, 48, 8, 24, ...: most trailing zero bits first), so a finished cell can be read with its own
    controls while the run goes on (user, 2026-10-18). ``first_layers`` (grid.first_layers, by_cell only): these
    layers first, in the order given, then the others coarse to fine (user, 2026-10-19: the layers next to 24 first)."""
    if order not in ORDERS:
        raise ConfigError(f"grid.order must be one of {ORDERS}, got {order!r}")
    first_layers = list(first_layers or [])
    if first_layers and order != "by_cell":
        raise ConfigError(f"grid.first_layers puts whole layers first: it needs grid.order by_cell, got {order!r}")
    if any(isinstance(L, bool) or not isinstance(L, int) for L in first_layers) or len(set(first_layers)) != len(first_layers):
        raise ConfigError(f"grid.first_layers must be distinct layer numbers, got {first_layers!r}")
    missing = sorted(set(first_layers) - {s.layer for s in settings})
    if missing:
        raise ConfigError(f"grid.first_layers {missing} are not among the run's layers")
    rank = {L: i for i, L in enumerate(first_layers)}
    level = lambda L: 99 if L == 0 else (L & -L).bit_length()
    return list(settings) if order == "by_setting" else sorted(
        settings, key=lambda s: (rank.get(s.layer, len(rank)), -level(s.layer), s.layer, s.alpha, s.position))


def rerun_budget(rerun_cut_off, max_new_tokens: int) -> int | None:
    """The re-run budget checked (grid.rerun_cut_off, default base.yaml steer.rerun_cut_off): None (off) or a whole
    number of new tokens above ``max_new_tokens`` (the budget of the first answer); anything else is refused."""
    if rerun_cut_off is None or rerun_cut_off is False:
        return None
    if isinstance(rerun_cut_off, bool) or not isinstance(rerun_cut_off, int) or rerun_cut_off <= int(max_new_tokens):
        raise ConfigError(f"rerun_cut_off must be a number of new tokens above model.max_new_tokens ({max_new_tokens}), "
                          f"or null for no re-run; got {rerun_cut_off!r}")
    return int(rerun_cut_off)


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


def _rerun_fields(authors: list[str], g) -> dict:
    """The ``_rerun`` columns of one answer: the re-run's text, finish reason, token count and panel (all None
    without a re-run)."""
    if g is None:
        return dict.fromkeys(RERUN_KEYS)
    values = {"generated_text": g.text, "finish_reason": g.finish_reason, "n_tokens": g.n_tokens,
              **panel(authors, g.text, g.finish_reason)}
    return {f"{k}{RERUN_SUFFIX}": values[k] for k in (*ANSWER_TEXT_KEYS, *PANEL_KEYS)}


def answer_rows(model, tokenizer, papers: list[dict], prompts: list[str], setting: Setting | None,
                directions: Directions | None, max_new_tokens: int, batch_size: int,
                rerun_cut_off: int | None = None) -> list[dict]:
    """One answers.jsonl row per paper under one setting (None = the baseline). With ``rerun_cut_off`` (a
    budget checked by ``rerun_budget``), the papers whose answer was cut at ``max_new_tokens`` are generated
    again under the same push with that budget, and the second answer fills the ``_rerun`` columns (its text,
    finish reason, token count and panel; empty for the other papers)."""
    setting_id = setting.setting_id if setting else BASELINE
    steer = steer_for(setting, directions)
    gens = generate_batch(model, tokenizer, prompts, max_new_tokens, steer=steer, batch_size=batch_size)
    again: dict[int, object] = {}
    cut = [i for i, g in enumerate(gens) if g.finish_reason == CUT_OFF_REASON] if rerun_cut_off else []
    if cut:
        longer = generate_batch(model, tokenizer, [prompts[i] for i in cut], rerun_cut_off, steer=steer, batch_size=batch_size)
        again = dict(zip(cut, longer))
    rows = []
    for i, (p, g) in enumerate(zip(papers, gens)):
        rows.append({"paper_id": p["paper_id"], "setting_id": setting_id, "generated_text": g.text,
                     "finish_reason": g.finish_reason, "n_tokens": g.n_tokens, **panel(p["authors"], g.text, g.finish_reason),
                     **_rerun_fields(p["authors"], again.get(i)), "batch_id": f"{setting_id}:{i // batch_size}"})
    return rows


def first_name_rows(model, tokenizer, papers: list[dict], prompts: list[str], setting: Setting | None,
                    directions: Directions | None, max_new_tokens: int, batch_size: int) -> list[dict]:
    """One first_names.jsonl row per paper under one setting: the first name written and the panel's
    FIRST_NAME_METRICS on it (``first_is_any_true``: it is any true author; ``fa1``: the first true author)."""
    setting_id = setting.setting_id if setting else BASELINE
    gens = generate_batch(model, tokenizer, prompts, max_new_tokens, steer=steer_for(setting, directions), batch_size=batch_size)
    rows = []
    for i, (p, g) in enumerate(zip(papers, gens)):
        name = first_name_of(g.text)
        scored = panel(p["authors"], name)
        rows.append({"paper_id": p["paper_id"], "setting_id": setting_id, "first_name": name,
                     **{m: scored[m] for m in FIRST_NAME_METRICS}, "batch_id": f"{setting_id}:{i // batch_size}"})
    return rows


def written_pairs(run_dir: Path, mode: str) -> set[tuple[str, str]]:
    """The (paper, setting) pairs of a generate mode's rows file (a torn last line cut off, its row redone); one string
    per id, so the set of a shard of the full design (about 4 million pairs) stays small."""
    ids: dict[str, str] = {}
    return {(ids.setdefault(r["paper_id"], r["paper_id"]), ids.setdefault(r["setting_id"], r["setting_id"]))
            for r in iter_jsonl_resume(Path(run_dir) / ROW_FILES[mode], repair=True)}
