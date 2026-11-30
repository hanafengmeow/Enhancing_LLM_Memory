"""What a steer run (Step 3) leaves for the later stages: its modes, files, columns, the kinds of settings, the rule of a
setting's own controls, the baseline setting id (owned here only), the loaders. One mode a run: ``score`` (candidate log p,
shards ``scores/<shard>.jsonl`` + ``scores/index.json``), ``first_name`` (first_names.jsonl) or ``answers``
(answers.jsonl, cut-off answers re-run in ``_rerun`` columns); a complete run's rows file is compressed (``.gz``) and read
as a stream, the aggregates too (one accumulator, ``accumulate_effects``: a full run writes about 17 million rows).
No torch here: the evaluate stage reads these tables on a laptop. The stage README explains every file and column."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator
from pathlib import Path

import pandas as pd

from ...authorship.metrics.margins import MARGIN_KEYS
from ...authorship.metrics.panel import PANEL_KEYS, PANEL_METRICS
from ...common.files import float_or_nan, iter_jsonl_resume, stored_path
from ...common.runs import read_run_card, resolve_run
from ..label.results import KNOWN, UNKNOWN, with_new_group_names
from ..vectors.results import REAL, SHUFFLED

STAGE = "steer"
BASELINE = "baseline"                 # the setting_id of the unsteered condition, run inside every job

MODES = ("score", "first_name", "answers")
SCORE, FIRST_NAME, ANSWERS = MODES
FIRST_NAME_METRICS = ("first_is_any_true", "fa1")     # the panel's names (authorship/metrics/panel.py) for a first name
METRICS = {SCORE: MARGIN_KEYS, FIRST_NAME: FIRST_NAME_METRICS, ANSWERS: PANEL_METRICS}   # what each mode measures

GRID_FILE = "grid.json"
SCORES_DIR = "scores"                 # the score path: scores/<shard>.jsonl, one shard per layer and position
SCORES_INDEX_FILE = "index.json"      # scores/index.json: every shard's rows, bytes and sha256
SHARD_SUFFIX = ".jsonl"
SCORES_SHARD = f"{SCORES_DIR}/<shard>{SHARD_SUFFIX}"
SCORES_INDEX = f"{SCORES_DIR}/{SCORES_INDEX_FILE}"
FIRST_NAMES_FILE = "first_names.jsonl"
ANSWERS_FILE = "answers.jsonl"
KEPT_FILE = "kept_settings.json"
N_KNOWN_PAPERS = f"n_{KNOWN}_papers"  # run.json: the papers the selection uses (a run before 2026-10-18: n_target_papers)
CUT_OFF_FILE = "cut_off_by_team_size.csv"
ROW_FILES = {SCORE: SCORES_DIR, FIRST_NAME: FIRST_NAMES_FILE, ANSWERS: ANSWERS_FILE}
# The short name of each position mode of llm/hooks.POSITION_MODES (the same keys: tests/stages/steer/test_results.py;
# imported from there it would bring torch into this module).
POSITION_SHORT = {"p1_and_generated": "p1gen", "assistant_turn": "turn", "generated_only": "gen", "all": "all"}

RANDOM = "random"                     # a control drawn from its seed at run time (settings.random_direction)
KINDS = (REAL, RANDOM, SHUFFLED)      # what a setting pushes: a real vector, a random direction, a label-shuffled vector
CONTROL_KINDS = (RANDOM, SHUFFLED)
SETTING_KEYS = ("setting_id", "kind", "method", "aggregation", "seed", "layer", "alpha", "position", "sign")
SIGNS = (1, -1)                       # the values of ``sign``: +v, and -v (the sign control of the same +v setting)
PLUS, MINUS = SIGNS


def own_controls(settings: pd.DataFrame, method: str) -> pd.Series:
    """The rows of ``settings`` (a table with ``kind`` and ``method``: grid.json, a summary) a setting of ``method``
    counts against (plan v3 section 1.6): every random direction and the label-shuffled vectors of its own method
    only (never c2's for c1). The caller narrows them to the cell (``cell_name``) or takes the run (the bar)."""
    return settings["kind"].eq(RANDOM) | (settings["kind"].eq(SHUFFLED) & settings["method"].eq(method))


def rank_among_controls(effect: float, controls, sign: int) -> float:
    """How many of ``controls`` (their effects; NaN left out) are at least as good as ``effect``: 0 = it beats them
    all. ``sign`` is the metric's better direction (authorship/metrics/panel.better_sign): +1 counts the controls
    with an effect >= ``effect`` (M, Info), -1 those with an effect <= it (HR2, H, U: a fall is the gain), 0 gives
    NaN (n_names: neither better nor worse). NaN also when the effect itself is NaN (a setting without papers has
    no rank, rather than the worst one). The one rank of the steer summaries (``rank_in_cell``), the evaluate
    tables (``rank``) and the analysis E5 tables. Example: HR2 effect -0.0014 against controls -0.0010 and
    +0.0005 has rank 0 (it lowers HR2 most); with sign +1 it would have had rank 2, the worst."""
    if sign not in (1, 0, -1):
        raise ValueError(f"sign must be +1, -1 or 0 (panel.better_sign), got {sign!r}")
    if sign == 0 or effect is None or (isinstance(effect, float) and math.isnan(effect)):
        return math.nan
    return float(sum(1 for c in controls if c is not None and not (isinstance(c, float) and math.isnan(c))
                     and sign * c >= sign * effect))


def alpha_label(alpha: float) -> str:
    """An alpha as it is written in ids and cell names (4 significant digits)."""
    return f"{float(alpha):.4g}"


def cell_name(layer: int, alpha: float, position: str) -> str:
    """``L28-a0.08-p1gen``: a cell (layer, alpha, position) as a short name, the tail of its settings' ids
    (settings.py); the evaluate stage names a setting's cell with it (its controls are the cell's)."""
    return f"L{int(layer)}-a{alpha_label(alpha)}-{POSITION_SHORT[position]}"


RERUN_SUFFIX = "_rerun"               # the re-run of an answer cut at the token limit (grid.rerun_cut_off: its budget)
SCORE_KEYS = ("paper_id", "setting_id", "logp_true_per_position", *MARGIN_KEYS, "candidate_logp", "author_first_logp",
              "own_logp", "n_fallback", "batch_id")
INDEX_KEYS = ("shard", "file", "layer", "position", "n_rows", "bytes", "sha256")
ANSWER_TEXT_KEYS = ("generated_text", "finish_reason", "n_tokens")
RERUN_KEYS = tuple(f"{k}{RERUN_SUFFIX}" for k in (*ANSWER_TEXT_KEYS, *PANEL_KEYS))   # the re-run's answer and panel
ANSWER_KEYS = ("paper_id", "setting_id", *ANSWER_TEXT_KEYS, *PANEL_KEYS, *RERUN_KEYS, "batch_id")
FIRST_NAME_KEYS = ("paper_id", "setting_id", "first_name", *FIRST_NAME_METRICS, "batch_id")
STATS_COLUMNS = ("setting_id", "metric", "n", "mean", "effect")      # the per-setting aggregates of accumulate_effects
CELL_COLUMNS = ("z_cell", "z_pooled", "rank_in_cell", "n_controls_in_cell", "beats_all_controls", "bar", "above_bar")
UNKNOWN_Z = f"{UNKNOWN}_z_cell"             # z_cell of the same setting on the unknown papers (a run before 2026-10-18: control_z_cell)
SUMMARY_COLUMNS = (*SETTING_KEYS, "eligible", "metric", "n", "mean", "effect", *CELL_COLUMNS, UNKNOWN_Z)
GROUP_SUMMARY_COLUMNS = ("group", *SETTING_KEYS, "eligible", "metric", "n", "mean", "effect", *CELL_COLUMNS)
SIGN_COLUMNS = (*SETTING_KEYS, "metric", "n", "effect_plus", "effect_minus", "difference", "minus_setting_id")
CUT_OFF_COLUMNS = ("setting_id", "group", "n_authors", "n", "n_cut_off", "cut_off_share", "n_rerun", "n_cut_off_rerun")


def summary_file(mode: str) -> str:
    return f"summary_{mode}.csv"                # the selection table: effects on the known papers


def summary_by_group_file(mode: str) -> str:
    return f"summary_{mode}_by_group.csv"       # the same per group (known, recalled, unknown)


def sign_file(mode: str) -> str:
    return f"summary_{mode}_sign.csv"           # every +v setting next to its -v (the sign control), on known papers


# Every column this stage writes, per file (checked against README.md by tests/test_architecture.py).
WRITTEN_COLUMNS = {GRID_FILE: SETTING_KEYS, SCORES_SHARD: SCORE_KEYS, SCORES_INDEX: INDEX_KEYS, FIRST_NAMES_FILE: FIRST_NAME_KEYS,
                   ANSWERS_FILE: ANSWER_KEYS, summary_file("<mode>"): SUMMARY_COLUMNS, CUT_OFF_FILE: CUT_OFF_COLUMNS,
                   summary_by_group_file("<mode>"): GROUP_SUMMARY_COLUMNS, sign_file("<mode>"): SIGN_COLUMNS}


def load_grid(run: str | Path) -> list[dict]:
    """grid.json: every setting of the run as a dict (SETTING_KEYS), the baseline included."""
    return json.loads((resolve_run(run) / GRID_FILE).read_text(encoding="utf-8"))


def eligible_ids(grid: list[dict]) -> set[str]:
    """The ids of the real +v settings of a grid (``load_grid``): the settings a run tests, the only ones a test run
    may name (the steer stage's test rule) and the evaluate stage's headline candidates; never a control or -v."""
    return {g["setting_id"] for g in grid if g.get("kind") == REAL and g.get("sign") == PLUS}


def iter_rows(run: str | Path, mode: str) -> Iterator[dict]:
    """The rows of a mode one at a time (the score shards, or the mode's rows file, plain or compressed)."""
    return iter_scores(run) if mode == SCORE else iter_jsonl_resume(resolve_run(run) / ROW_FILES[mode])


def load_rows(run: str | Path, mode: str) -> pd.DataFrame:
    """The rows of a mode as a table, empty when nothing was written; it holds every row (small runs: iter_rows streams)."""
    rows = list(iter_rows(run, mode))
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def load_answers(run: str | Path) -> pd.DataFrame:
    return load_rows(run, ANSWERS)


# A run before 2026-10-18 is read with today's group names (label/results.with_new_group_names; control_z_cell too).
def load_summary(run: str | Path, mode: str) -> pd.DataFrame:
    return with_new_group_names(pd.read_csv(resolve_run(run) / summary_file(mode)), SUMMARY_COLUMNS)


def load_summary_by_group(run: str | Path, mode: str) -> pd.DataFrame:
    return with_new_group_names(pd.read_csv(resolve_run(run) / summary_by_group_file(mode)), value_columns=("group",))


def load_cut_offs(run: str | Path) -> pd.DataFrame:
    """cut_off_by_team_size.csv of an answers run (CUT_OFF_COLUMNS)."""
    return with_new_group_names(pd.read_csv(resolve_run(run) / CUT_OFF_FILE), value_columns=("group",))


def load_kept_settings(run: str | Path) -> dict:
    """kept_settings.json (keep.keep_settings): ``mode``, ``metric``, ``rule``, ``bar`` (per method), ``settings``."""
    return json.loads((resolve_run(run) / KEPT_FILE).read_text(encoding="utf-8"))


def _setting(run: str | Path, key: str):
    return ((read_run_card(resolve_run(run)) or {}).get("settings") or {}).get(key)


def load_from_run(run: str | Path) -> str | None:
    """The run this one continued (the ``from_run`` of its settings: the screen whose kept settings it took), or None."""
    return _setting(run, "from_run") or None


def load_vectors_runs(run: str | Path) -> list[str]:
    """The vectors runs whose vectors the run pushed (its settings' ``vectors_runs``, as named)."""
    return list(_setting(run, "vectors_runs") or [])


def load_alpha_reference(run: str | Path) -> dict | None:
    """The vector whose natural norm the run's strengths multiply (its settings' ``defaults.alpha_reference``:
    {method, aggregation}), or None when the run card does not hold it."""
    return (_setting(run, "defaults") or {}).get("alpha_reference")


def run_mode(run: str | Path) -> str:
    """The mode of a steer run, from the files it holds (the first mode whose rows file, plain or compressed, or folder exists)."""
    d = resolve_run(run)
    for mode, f in ROW_FILES.items():
        if stored_path(d / f).exists():
            return mode
    raise FileNotFoundError(f"{d} has no rows file of any mode {MODES}")


# ── the score shards ─────────────────────────────────────────────────────────

def shard_name(layer: int | None, position: str | None) -> str:
    """``L28_p1gen`` for the settings of layer 28 at position p1_and_generated; ``baseline`` (layer None) for
    the unsteered rows."""
    return BASELINE if layer is None else f"L{int(layer)}_{POSITION_SHORT[position]}"


def scores_dir(run: str | Path) -> Path:
    return resolve_run(run) / SCORES_DIR


def shard_file(run: str | Path, shard: str) -> Path:
    return scores_dir(run) / f"{shard}{SHARD_SUFFIX}"


def list_shards(run: str | Path) -> list[Path]:
    """Every shard of a run, the baseline first, then by name; [] without the folder."""
    d = scores_dir(run)
    if not d.is_dir():
        return []
    return sorted(d.glob(f"*{SHARD_SUFFIX}"), key=lambda p: (p.stem != BASELINE, p.name))


def iter_scores(run: str | Path) -> Iterator[dict]:
    """Every score row of a run, shard by shard (the baseline shard first; a torn last line left out)."""
    for shard in list_shards(run):
        yield from iter_jsonl_resume(shard)


# ── the per-setting aggregates ───────────────────────────────────────────────

def accumulate_effects(baseline: Iterable[dict], parts: Iterable[Iterable[dict]], metrics,
                       group_of: dict[str, str] | None = None) -> dict[str, pd.DataFrame]:
    """``{group: STATS_COLUMNS}`` in one pass: ``baseline`` = the unsteered rows, ``parts`` = all rows (a score
    shard each, or one rows file; a (paper, setting) repeated in a part counts once), ``group_of`` = paper -> group
    (None: one group ``""``). ``n`` = papers with the metric under the setting and the baseline, ``mean`` = its mean
    under the setting, ``effect`` = the paired mean difference (0 for the baseline); only the sums are held."""
    metrics = list(metrics)
    base: dict[str, dict[str, float]] = {}
    for r in baseline:
        pid = r["paper_id"]
        if (group_of is None or pid in group_of) and pid not in base:
            base[pid] = {m: float_or_nan(r.get(m)) for m in metrics}
    acc: dict[tuple[str, str, str], list] = {}        # (group, setting, metric) -> [sum of differences, n pairs, sum, n]
    present: set[str] = set()
    for part in parts:
        seen: set[tuple[str, str]] = set()
        for r in part:
            pid, sid = r["paper_id"], r["setting_id"]
            if (group_of is not None and pid not in group_of) or (pid, sid) in seen:
                continue
            seen.add((pid, sid))
            g = group_of[pid] if group_of is not None else ""
            for m in metrics:
                if m not in r:
                    continue
                present.add(m)
                a = acc.setdefault((g, sid, m), [0.0, 0, 0.0, 0])
                v = float_or_nan(r.get(m))
                if math.isnan(v):
                    continue
                a[2] += v
                a[3] += 1
                b = base.get(pid, {}).get(m, math.nan) if sid != BASELINE else math.nan
                if not math.isnan(b):
                    a[0] += v - b
                    a[1] += 1
    out: dict[str, list[dict]] = {}
    for (g, sid, m), a in acc.items():
        if m in present:
            out.setdefault(g, []).append({"setting_id": sid, "metric": m, "n": a[3] if sid == BASELINE else a[1],
                                          "mean": a[2] / a[3] if a[3] else math.nan,
                                          "effect": 0.0 if sid == BASELINE else (a[0] / a[1] if a[1] else math.nan)})
    return {g: pd.DataFrame(rows, columns=list(STATS_COLUMNS)) for g, rows in out.items()}


def effects_by_group(run: str | Path, mode: str, metrics, groups: dict[str, str]) -> dict[str, pd.DataFrame]:
    """``accumulate_effects`` of a run's rows for the papers of ``groups`` (paper -> group): the score shards one
    at a time (the baseline shard read first), or the mode's rows file twice (its baseline rows, then all)."""
    if mode == SCORE:
        return accumulate_effects(iter_jsonl_resume(shard_file(run, BASELINE)), (iter_jsonl_resume(f) for f in list_shards(run)),
                                  metrics, dict(groups))
    return accumulate_effects((r for r in iter_rows(run, mode) if r["setting_id"] == BASELINE), [iter_rows(run, mode)],
                              metrics, dict(groups))


def score_effects(run: str | Path, metrics, paper_ids=None) -> pd.DataFrame:
    """Per setting and metric (STATS_COLUMNS) of a score run, streamed (``accumulate_effects``); only the papers
    in ``paper_ids`` when given (the proxy check reads the score run on the papers of its answers run)."""
    group_of = None if paper_ids is None else {pid: "" for pid in paper_ids}
    parts = (iter_jsonl_resume(f) for f in list_shards(run))
    return accumulate_effects(iter_jsonl_resume(shard_file(run, BASELINE)), parts, metrics, group_of).get(
        "", pd.DataFrame(columns=list(STATS_COLUMNS)))
