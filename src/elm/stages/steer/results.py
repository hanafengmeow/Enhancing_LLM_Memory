"""What a steer run (Step 3; plan v3 steps 5-8) leaves for the later stages: its modes, file names, columns,
the baseline setting id (owned here and nowhere else) and the loaders.

A run has one mode: ``score`` (the fast score: candidate log p under every setting, written in shards
``scores/<shard>.jsonl``, one per layer and position plus ``baseline.jsonl``, with ``scores/index.json``),
``first_name`` (the first name generated, first_names.jsonl) or ``answers`` (full answers with the metric
panel, answers.jsonl). grid.json lists every setting of the run (settings.py); summary_<mode>.csv the
effects per setting on the TARGET papers (the selection table), summary_<mode>_by_group.csv the same per
group (target, guard, control), summary_<mode>_sign.csv every +v setting next to its -v, and
kept_settings.json what the run's keep rule kept for the next run.

A screen writes millions of score rows (about 11 GB), so the score loaders stream shard by shard:
``iter_scores`` yields the rows, ``score_effects`` / ``score_effects_by_group`` the per-setting
aggregates without holding the rows.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from ...authorship.metrics.panel import PANEL_KEYS
from ...common.files import read_jsonl
from ...common.runs import read_run_card, resolve_run

STAGE = "steer"
BASELINE = "baseline"                 # the setting_id of the unsteered condition, run inside every job

MODES = ("score", "first_name", "answers")
SCORE, FIRST_NAME, ANSWERS = MODES

GRID_FILE = "grid.json"
SCORES_DIR = "scores"                 # the score path: scores/<shard>.jsonl, one shard per layer and position
SCORES_INDEX_FILE = "index.json"      # scores/index.json: every shard's rows, bytes and sha256
SHARD_SUFFIX = ".jsonl"
SCORES_SHARD = f"{SCORES_DIR}/<shard>{SHARD_SUFFIX}"
SCORES_INDEX = f"{SCORES_DIR}/{SCORES_INDEX_FILE}"
FIRST_NAMES_FILE = "first_names.jsonl"
ANSWERS_FILE = "answers.jsonl"
KEPT_FILE = "kept_settings.json"
ROW_FILES = {SCORE: SCORES_DIR, FIRST_NAME: FIRST_NAMES_FILE, ANSWERS: ANSWERS_FILE}
POSITION_SHORT = {"p1_and_generated": "p1gen", "assistant_turn": "turn", "generated_only": "gen", "all": "all"}

SETTING_KEYS = ("setting_id", "kind", "method", "aggregation", "seed", "layer", "alpha", "position", "sign")
SIGNS = (1, -1)                       # the values of ``sign``: +v, and -v (the sign control of the same +v setting)
PLUS, MINUS = SIGNS


def rank_among_controls(effect: float, controls) -> float:
    """How many of ``controls`` (their effects; NaN left out) reach ``effect``: 0 = it beats them all. NaN when the
    effect itself is NaN (a setting without papers has no rank, rather than the worst one). The one rank of the
    steer summaries (``rank_in_cell``) and of the evaluate tables (``rank``)."""
    if effect is None or (isinstance(effect, float) and math.isnan(effect)):
        return math.nan
    return float(sum(1 for c in controls if c is not None and not (isinstance(c, float) and math.isnan(c)) and c >= effect))


def alpha_label(alpha: float) -> str:
    """An alpha as it is written in ids and cell names (4 significant digits)."""
    return f"{float(alpha):.4g}"


def cell_name(layer: int, alpha: float, position: str) -> str:
    """``L28-a0.08-p1gen``: a cell (layer, alpha, position) as a short name, the tail of its settings' ids
    (settings.py); the evaluate stage names a setting's cell with it (its controls are the cell's)."""
    return f"L{int(layer)}-a{alpha_label(alpha)}-{POSITION_SHORT[position]}"
SCORE_KEYS = ("paper_id", "setting_id", "logp_true_per_position", "margin_pos1", "margin_all", "margin_any_first",
              "own_margin", "candidate_logp", "author_first_logp", "own_logp", "n_fallback", "batch_id")
INDEX_KEYS = ("shard", "file", "layer", "position", "n_rows", "bytes", "sha256")
RERUN_KEYS = ("generated_text_160", "cut_off_160")      # the 160-token re-run of a cut-off answer (generate.py)
ANSWER_KEYS = ("paper_id", "setting_id", "generated_text", "finish_reason", "n_tokens", *RERUN_KEYS, *PANEL_KEYS, "batch_id")
FIRST_NAME_KEYS = ("paper_id", "setting_id", "first_name", "fa1", "any_true_first", "batch_id")
STATS_COLUMNS = ("setting_id", "metric", "n", "mean", "effect")      # the per-setting aggregates of score_effects
CELL_COLUMNS = ("z_cell", "z_pooled", "rank_in_cell", "n_controls_in_cell", "beats_all_controls", "bar", "above_bar")
SUMMARY_COLUMNS = (*SETTING_KEYS, "eligible", "metric", "n", "mean", "effect", *CELL_COLUMNS, "control_z_cell")
GROUP_SUMMARY_COLUMNS = ("group", *SETTING_KEYS, "eligible", "metric", "n", "mean", "effect", *CELL_COLUMNS)
SIGN_COLUMNS = (*SETTING_KEYS, "metric", "n", "effect_plus", "effect_minus", "difference", "minus_setting_id")


def summary_file(mode: str) -> str:
    """The selection table: effects on the target papers."""
    return f"summary_{mode}.csv"


def summary_by_group_file(mode: str) -> str:
    """The same per group (target, guard, control)."""
    return f"summary_{mode}_by_group.csv"


def sign_file(mode: str) -> str:
    """Every +v setting next to its -v (the sign control), on the target papers."""
    return f"summary_{mode}_sign.csv"


# Every column this stage writes, per file (checked against README.md by tests/test_architecture.py).
WRITTEN_COLUMNS = {GRID_FILE: SETTING_KEYS, SCORES_SHARD: SCORE_KEYS, SCORES_INDEX: INDEX_KEYS, FIRST_NAMES_FILE: FIRST_NAME_KEYS,
                   ANSWERS_FILE: ANSWER_KEYS, summary_file("<mode>"): SUMMARY_COLUMNS,
                   summary_by_group_file("<mode>"): GROUP_SUMMARY_COLUMNS, sign_file("<mode>"): SIGN_COLUMNS}


def load_grid(run: str | Path) -> list[dict]:
    """grid.json: every setting of the run as a dict (SETTING_KEYS), the baseline included."""
    return json.loads((resolve_run(run) / GRID_FILE).read_text(encoding="utf-8"))


def load_rows(run: str | Path, mode: str) -> pd.DataFrame:
    """The rows of a mode as a table (one row per paper and setting); empty when nothing was written.
    Score mode reads every shard: only for small runs (a smoke test); a screen uses the streaming loaders."""
    if mode == SCORE:
        return load_scores(run)
    rows = read_jsonl(resolve_run(run) / ROW_FILES[mode])
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def load_answers(run: str | Path) -> pd.DataFrame:
    return load_rows(run, ANSWERS)


def load_first_names(run: str | Path) -> pd.DataFrame:
    return load_rows(run, FIRST_NAME)


def load_summary(run: str | Path, mode: str) -> pd.DataFrame:
    return pd.read_csv(resolve_run(run) / summary_file(mode))


def load_summary_by_group(run: str | Path, mode: str) -> pd.DataFrame:
    return pd.read_csv(resolve_run(run) / summary_by_group_file(mode))


def load_sign_table(run: str | Path, mode: str) -> pd.DataFrame:
    return pd.read_csv(resolve_run(run) / sign_file(mode))


def load_kept_settings(run: str | Path) -> dict:
    """kept_settings.json: ``{"mode", "metric", "rule", "settings": [setting dicts + rank, effect, band]}``
    (written by report.py)."""
    return json.loads((resolve_run(run) / KEPT_FILE).read_text(encoding="utf-8"))


def load_from_run(run: str | Path) -> str | None:
    """The run this one continued (the ``from_run`` of its settings: the screen whose kept settings it took), or None."""
    card = read_run_card(resolve_run(run)) or {}
    return (card.get("settings") or {}).get("from_run") or None


def run_mode(run: str | Path) -> str:
    """The mode of a steer run, from the files it holds (the first mode whose rows file or folder exists)."""
    d = resolve_run(run)
    for mode, f in ROW_FILES.items():
        if (d / f).exists():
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


def iter_shard(path: str | Path, repair: bool = False) -> Iterator[dict]:
    """The rows of one shard, streamed. A torn last line (the run was killed in the middle of a write: no
    newline) is left out with a note; with ``repair`` it is also cut off the file, so the next append starts
    on a clean line and that row is redone (the writer's resume; a finished run is never repaired). A broken
    line elsewhere is corruption and raises."""
    path = Path(path)
    if not path.exists():
        return
    keep = 0
    with open(path, "rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break                                   # the torn tail
            keep += len(line)
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}: a line is not valid JSON: {e}") from None
    size = path.stat().st_size
    if keep < size:
        print(f"[scores] {path.name}: a torn last line ({size - keep} bytes) is left out" + ("; cut off the file" if repair else ""))
        if repair:
            with open(path, "r+b") as f:
                f.truncate(keep)


def iter_scores(run: str | Path) -> Iterator[dict]:
    """Every score row of a run, shard by shard (the baseline shard first)."""
    for shard in list_shards(run):
        yield from iter_shard(shard)


def load_scores(run: str | Path) -> pd.DataFrame:
    """All score rows as one table: only for small runs; a screen streams (iter_scores, score_effects)."""
    rows = list(iter_scores(run))
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def load_scores_index(run: str | Path) -> dict:
    """scores/index.json: ``{"n_rows", "n_shards", "columns", "shards": [INDEX_KEYS dicts]}``."""
    return json.loads((scores_dir(run) / SCORES_INDEX_FILE).read_text(encoding="utf-8"))


def _num(v) -> float:
    if v is None or isinstance(v, bool):
        return float(v) if isinstance(v, bool) else math.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def _accumulate(run: str | Path, metrics, group_of: dict[str, str] | None) -> dict[str, pd.DataFrame]:
    """``{group: STATS_COLUMNS table}`` from the shards in one pass (``group_of`` = paper -> group; None =
    every paper in the group ``""``). See ``score_effects`` for the numbers."""
    metrics = list(metrics)
    base: dict[str, dict[str, float]] = {}
    for r in iter_shard(shard_file(run, BASELINE)):
        pid = r["paper_id"]
        if (group_of is None or pid in group_of) and pid not in base:
            base[pid] = {m: _num(r.get(m)) for m in metrics}
    acc: dict[tuple[str, str, str], list] = {}        # (group, setting, metric) -> [sum of differences, n pairs, sum, n]
    present: set[str] = set()
    for shard in list_shards(run):
        seen: set[tuple[str, str]] = set()
        for r in iter_shard(shard):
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
                v = _num(r.get(m))
                if math.isnan(v):
                    continue
                a[2] += v
                a[3] += 1
                if sid == BASELINE:
                    continue
                b = base.get(pid, {}).get(m, math.nan)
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


def score_effects(run: str | Path, metrics, paper_ids=None) -> pd.DataFrame:
    """Per setting and metric (STATS_COLUMNS) from the shards, one shard at a time, nothing else held:
    ``n`` = papers with the metric under both the setting and the baseline (the baseline row: papers with
    the metric), ``mean`` = the metric's mean under the setting, ``effect`` = the mean over papers of
    (under the setting - under the baseline), paired (0 for the baseline, NaN without a pair). Only the
    papers in ``paper_ids`` when given; a paper repeated under a setting counts once; a metric no row
    carries is left out. The same numbers as report.stats_from_rows on one table."""
    group_of = None if paper_ids is None else {pid: "" for pid in paper_ids}
    return _accumulate(run, metrics, group_of).get("", pd.DataFrame(columns=list(STATS_COLUMNS)))


def score_effects_by_group(run: str | Path, metrics, groups: dict[str, str]) -> dict[str, pd.DataFrame]:
    """``{group: STATS_COLUMNS table}`` for the papers of ``groups`` (paper -> group), the same numbers as
    ``score_effects`` on each group's papers, from one pass over the shards."""
    return _accumulate(run, metrics, dict(groups))
