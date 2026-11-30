"""Writing a steer run's summary: summary_<mode>.csv (per setting and metric, on the KNOWN papers only:
the effect against the baseline, z against the setting's own controls in its cell and in the run, the rank
in the cell, the bar, the same setting's z on the unknown papers), summary_<mode>_by_group.csv (the same per
group: known, recalled, unknown), summary_<mode>_sign.csv (every +v setting next to its -v),
cut_off_by_team_size.csv (answers mode), kept_settings.json (the keep rule, applied at the end of the run),
run.json and README.md.

Effect of a setting = the mean over papers of (metric under the setting - under the baseline), paired per
paper (results.accumulate_effects: one accumulator for the score shards and the rows files). Selection (the
effect, z, the keep rules) uses the known papers only (plan v3 section 1.5); recalled and unknown papers get
their own per-setting summaries, and ``unknown_z_cell`` (the setting's z against its controls on the unknown
papers) is the "gains on unknown papers above the nulls" signature of section 7 (the plan's "control papers").

A cell = (layer, alpha, position); a setting's controls (plan v3 section 1.6: a setting counts only against its
own controls; results.own_controls) = the random directions and the label-shuffled vectors of its own method
(-v is not a control and not real: ``eligible`` = a real +v setting). z_cell = (effect - mean of its controls in
the cell) / their standard deviation (a control against the other controls of its cell that a setting of its
method would count against); z_pooled = the same against its controls in every cell (reported only);
rank_in_cell = how many of its controls in the cell reach the effect; bar = the largest effect any of its
controls reached in any cell; above_bar = the effect beats it; beats_all_controls = rank_in_cell is 0
(reported, not a filter). A run that keeps nothing while real settings ran prints a WARNING and records
``n_kept: 0`` with the reason in run.json; run.json also records ``n_settings_tried``, the distinct eligible
settings of this run and of every run it continued (the number a best setting was chosen from).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from ...authorship.metrics.panel import CUT_OFF_REASON, better_sign
from ...authorship.papers import load_candidate_papers
from ...common import runs
from ...common.files import compress_jsonl
from ...common.provenance import code_changes_lines
from ..label.results import KNOWN, UNKNOWN
from ..vectors.results import REAL
from .keep import keep_settings
from .results import (ANSWERS, BASELINE, CUT_OFF_COLUMNS, CUT_OFF_FILE, GROUP_SUMMARY_COLUMNS, KEPT_FILE,
                      METRICS, MINUS, N_KNOWN_PAPERS, PLUS, RERUN_SUFFIX, ROW_FILES, SCORE, SETTING_KEYS, SIGN_COLUMNS, SUMMARY_COLUMNS, UNKNOWN_Z,
                      effects_by_group, iter_rows, load_from_run, load_grid, own_controls, rank_among_controls, sign_file,
                      summary_by_group_file, summary_file)


def _z(value: float, others: pd.Series) -> float:
    others = others.dropna()
    if len(others) < 2 or math.isnan(value):
        return math.nan
    sd = float(others.std(ddof=1))
    return (value - float(others.mean())) / sd if sd > 0 else math.nan


def _empty(columns) -> pd.DataFrame:
    return pd.DataFrame(columns=list(columns))


# ── the comparison with the controls ─────────────────────────────────────────

def _best(effects: pd.Series, sign: int) -> float:
    """The best of ``effects`` in the metric's better direction ``sign`` (panel.better_sign): the largest for +1,
    the smallest for -1 (HR2, H, U); NaN for 0 (n_names has no bar) or without any effect."""
    if sign == 0 or not effects.notna().any():
        return math.nan
    return float(effects.max() if sign > 0 else effects.min())


def summary_from_stats(stats: pd.DataFrame, grid: list[dict]) -> pd.DataFrame:
    """One row per setting and metric (SUMMARY_COLUMNS without ``unknown_z_cell``) from the aggregates
    (results.STATS_COLUMNS) and the grid: the setting's fields, ``eligible`` (a real +v setting), then z
    against its own controls in the cell and in the run, the rank in the cell, its bar. Rows follow the grid's
    order (settings outside it last)."""
    cols = [c for c in SUMMARY_COLUMNS if c != UNKNOWN_Z]
    if stats.empty:
        return _empty(cols)
    settings = {g["setting_id"]: g for g in grid}
    order = {sid: i for i, sid in enumerate(settings)}
    out = []
    for metric, part in stats.groupby("metric", sort=False):
        part = part.drop_duplicates("setting_id")
        part = part.iloc[sorted(range(len(part)), key=lambda i: order.get(part["setting_id"].iat[i], len(order)))]
        t = pd.DataFrame([{**settings.get(sid, {k: None for k in SETTING_KEYS}), "setting_id": sid, "metric": metric,
                           "n": int(r["n"]), "mean": r["mean"], "effect": r["effect"]}
                          for sid, r in zip(part["setting_id"], part.to_dict("records"))])
        t["eligible"] = (t["kind"] == REAL) & (pd.to_numeric(t["sign"], errors="coerce") == PLUS)
        t["cell"] = list(zip(t["layer"], t["alpha"], t["position"]))
        own = {m: own_controls(t, m) for m in set(t["method"])}            # the controls each method counts against
        sign = better_sign(metric)                                          # +1, -1 (HR2, H, U) or 0 (n_names): panel.py
        bars = {m: _best(t.loc[mask, "effect"], sign) for m, mask in own.items()}
        for i in t.index:
            mask, e = own[t.at[i, "method"]] & (t.index != i), t.at[i, "effect"]
            cell_controls = t[mask & (t["cell"] == t.at[i, "cell"])]["effect"]
            t.at[i, "z_cell"] = _z(e, cell_controls)
            t.at[i, "z_pooled"] = _z(e, t[mask]["effect"])
            t.at[i, "rank_in_cell"] = rank_among_controls(e, cell_controls.tolist(), better_sign(metric))
            t.at[i, "n_controls_in_cell"] = int(cell_controls.notna().sum())
            t.at[i, "beats_all_controls"] = bool(t.at[i, "n_controls_in_cell"] > 0 and t.at[i, "rank_in_cell"] == 0)
            bar = bars[t.at[i, "method"]]
            t.at[i, "bar"] = bar
            t.at[i, "above_bar"] = bool(not math.isnan(bar) and not math.isnan(e) and sign * e > sign * bar)
        t.loc[t["setting_id"] == BASELINE, ["z_cell", "z_pooled", "rank_in_cell", "beats_all_controls", "bar", "above_bar"]] = math.nan
        out.append(t.drop(columns="cell"))
    return pd.concat(out, ignore_index=True)[cols]


def with_unknown_z(summary: pd.DataFrame, unknown_summary: pd.DataFrame | None) -> pd.DataFrame:
    """The selection table (SUMMARY_COLUMNS): ``summary`` (the known papers) plus ``unknown_z_cell``, the same
    setting's z_cell on the unknown papers (empty without unknown papers)."""
    t = summary.copy()
    if unknown_summary is None or unknown_summary.empty or t.empty:
        t[UNKNOWN_Z] = math.nan
    else:
        z = unknown_summary.drop_duplicates(["setting_id", "metric"]).set_index(["setting_id", "metric"])["z_cell"]
        t[UNKNOWN_Z] = [z.get((s, m), math.nan) for s, m in zip(t["setting_id"], t["metric"])]
    return t[list(SUMMARY_COLUMNS)]


def sign_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Every eligible setting whose -v was run, per metric (SIGN_COLUMNS): the effect of +v, of -v and
    their difference (+v minus -v; a push that works lowers what its opposite raises)."""
    if summary.empty:
        return _empty(SIGN_COLUMNS)
    fields = [k for k in SETTING_KEYS if k not in ("setting_id", "sign")]
    real = summary[summary["kind"] == REAL]
    minus = {(*(r[k] for k in fields), r["metric"]): r for r in real[pd.to_numeric(real["sign"], errors="coerce") == MINUS].to_dict("records")}
    rows = []
    for r in real[real["eligible"].astype(bool)].to_dict("records"):
        m = minus.get((*(r[k] for k in fields), r["metric"]))
        if m is None:
            continue
        rows.append({**{k: r[k] for k in SETTING_KEYS}, "metric": r["metric"], "n": r["n"], "effect_plus": r["effect"],
                     "effect_minus": m["effect"], "difference": r["effect"] - m["effect"], "minus_setting_id": m["setting_id"]})
    return pd.DataFrame(rows, columns=list(SIGN_COLUMNS))


def cut_off_table(rows: Iterable[dict], grid: list[dict], groups: dict[str, str], team_sizes: dict[str, int]) -> pd.DataFrame:
    """CUT_OFF_COLUMNS (plan v3 section 8: the cut-off class by team size): per setting, group and team size (the
    paper's number of true authors), the answers, those cut at the token limit (finish reason ``length``), their
    share, and with a re-run (``_rerun`` columns) how many were answered again and how many of those hit the
    larger budget too. A (paper, setting) written twice counts once. ``rows``: the answer rows, read one at a time
    (results.iter_rows), never held together: a run of the full design writes about 17 million."""
    counts: dict[tuple, list[int]] = {}
    seen: set[tuple[str, str]] = set()
    ids: dict[str, str] = {}                       # one string per paper and setting id, so the seen set stays small
    for r in rows:
        key = (ids.setdefault(r["paper_id"], r["paper_id"]), ids.setdefault(r["setting_id"], r["setting_id"]))
        if key in seen:
            continue
        seen.add(key)
        rerun = r.get(f"finish_reason{RERUN_SUFFIX}")
        c = counts.setdefault((key[1], groups.get(key[0]), team_sizes.get(key[0])), [0, 0, 0, 0])
        c[0] += 1
        c[1] += r["finish_reason"] == CUT_OFF_REASON
        c[2] += rerun is not None
        c[3] += rerun == CUT_OFF_REASON
    if not counts:
        return _empty(CUT_OFF_COLUMNS)
    g = pd.DataFrame([(*k, *v) for k, v in counts.items()],
                     columns=["setting_id", "group", "n_authors", "n", "n_cut_off", "n_rerun", "n_cut_off_rerun"])
    g["cut_off_share"] = g["n_cut_off"] / g["n"]
    order = {s["setting_id"]: i for i, s in enumerate(grid)}
    g = g.sort_values(["setting_id", "group", "n_authors"], key=lambda c: c.map(order) if c.name == "setting_id" else c, kind="stable")
    return g[list(CUT_OFF_COLUMNS)].reset_index(drop=True)


def n_settings_tried(run_dir: str | Path) -> int:
    """The distinct eligible (real +v) settings of a run and of every run it continued (``from_run``, followed
    back): how many settings a best one was chosen from (research.md: report it with every effect)."""
    ids, seen, d = set(), set(), str(run_dir)
    while d and d not in seen:
        seen.add(d)
        ids |= {g["setting_id"] for g in load_grid(d) if g.get("kind") == REAL and g.get("sign") == PLUS}
        d = load_from_run(d)
    return len(ids)


# ── the run's files ──────────────────────────────────────────────────────────

def summarize(run_dir: str | Path, mode: str, keep: dict | None, groups: dict[str, str],
              team_sizes: dict[str, int] | None = None) -> tuple[pd.DataFrame, dict]:
    """summary_<mode>.csv (the known papers), summary_<mode>_by_group.csv, summary_<mode>_sign.csv,
    cut_off_by_team_size.csv (answers mode; ``team_sizes`` = paper -> number of true authors, read from the
    candidate papers when not given), kept_settings.json, the run card (status complete) and README.md of a
    run. ``groups`` = the run's papers and their label-run group (paper -> group); ``keep`` = the experiment's
    keep rule (keep.keep_rule puts it on base.yaml's)."""
    run_dir = Path(run_dir)
    grid = load_grid(run_dir)
    by_group = effects_by_group(run_dir, mode, METRICS[mode], groups)
    summaries = {g: summary_from_stats(s, grid) for g, s in sorted(by_group.items())}
    summary = with_unknown_z(summaries.get(KNOWN, _empty(SUMMARY_COLUMNS)), summaries.get(UNKNOWN))
    summary.to_csv(run_dir / summary_file(mode), index=False, float_format="%.6g")
    per_group = pd.concat([s.assign(group=g) for g, s in summaries.items()], ignore_index=True) if summaries else _empty(GROUP_SUMMARY_COLUMNS)
    per_group.reindex(columns=list(GROUP_SUMMARY_COLUMNS)).to_csv(run_dir / summary_by_group_file(mode), index=False, float_format="%.6g")
    signs = sign_table(summary)
    signs.to_csv(run_dir / sign_file(mode), index=False, float_format="%.6g")
    cut_offs = None
    if mode == ANSWERS:
        sizes = team_sizes if team_sizes is not None else {p["paper_id"]: len(p["authors"]) for p in load_candidate_papers()}
        cut_offs = cut_off_table(iter_rows(run_dir, mode), grid, groups, sizes)
        cut_offs.to_csv(run_dir / CUT_OFF_FILE, index=False, float_format="%.6g")
    kept = keep_settings(summary, keep, mode)
    (run_dir / KEPT_FILE).write_text(json.dumps(kept, indent=2) + "\n", encoding="utf-8")
    metric = kept["metric"]
    real = summary[(summary["metric"] == metric) & summary["eligible"].astype(bool)].sort_values(["z_cell", "effect"], ascending=False)
    best = real.iloc[0] if len(real) else None
    n_settings, n_known, tried = len(grid) - 1, sum(g == KNOWN for g in groups.values()), n_settings_tried(run_dir)
    n_real = sum(1 for g in grid if g.get("kind") == REAL and g.get("sign") == PLUS)
    counts = {g: sum(x == g for x in groups.values()) for g in sorted(set(groups.values()))}
    warning = f"0 settings kept while {n_real} real settings ran: {kept['reason']}" if kept["n_kept"] == 0 and n_real else None
    if kept["note"]:
        print(f"[steer] note: {kept['note']}")
    if warning:
        print(f"[steer] WARNING: {warning}")
    one_line = (f"{mode}: {n_settings} settings on {len(groups)} papers ({n_known} known); best by {metric} on known papers: "
                f"{best['setting_id']} effect {best['effect']:+.3f}, z in cell {best['z_cell']:.2f}, unknown-paper z "
                f"{best[UNKNOWN_Z]:.2f}; {kept['n_kept']} kept ({kept['rule']['rule']}); {tried} settings tried" if best is not None
                else f"{mode}: {n_settings} settings on {len(groups)} papers ({n_known} known); no eligible setting")
    one_line += f"; {kept['note']}" if kept["note"] else ""
    one_line += f"; WARNING: {warning}" if warning else ""
    sentences = [f"Mode {mode}: {n_settings} settings ({n_real} eligible real +v; {tried} eligible settings tried over this run and "
                 f"the runs it continued) on {len(groups)} papers ({', '.join(f'{v} {k}' for k, v in counts.items())}), the baseline "
                 f"run in the same job; effects, z and the keep rule use the {n_known} known papers only.",
                 (f"The best eligible setting by {metric} is {best['setting_id']} (effect {best['effect']:+.4f} against the baseline on "
                  f"known papers, z {best['z_cell']:.2f} against its own controls in its cell, {best['z_pooled']:.2f} against them in every "
                  f"cell; its bar is {best['bar']:.4f}; on unknown papers its z is {best[UNKNOWN_Z]:.2f}, a gain there above the "
                  f"nulls is a failure signature)." if best is not None else "No eligible setting was run."),
                 f"The keep rule ({kept['rule']}) kept {kept['n_kept']} settings for the next run (kept_settings.json"
                 + (f"; {kept['note']}" if kept["note"] else "") + (f"; nothing kept: {kept['reason']}" if kept["reason"] else "")
                 + f"); {len(signs)} rows set +v next to -v in {sign_file(mode)}."]
    card = runs.write_run_card(run_dir, status=runs.COMPLETE, n_papers=len(groups), **{N_KNOWN_PAPERS: n_known}, n_papers_by_group=counts,
                               n_settings=n_settings, n_settings_tried=tried, mode=mode, n_kept=kept["n_kept"],
                               kept_reason=kept["reason"], keep_note=kept["note"], one_line_result=one_line, result_sentences=sentences)
    _write_readme(run_dir, card, mode, summary, signs, metric, cut_offs)
    if mode != SCORE and (run_dir / ROW_FILES[mode]).exists():
        compress_jsonl(run_dir / ROW_FILES[mode])      # 12 times smaller (a full-design run: about 23 GB -> 2 GB); readers take either
    return summary, kept


def finish_shard(run_dir: str | Path, mode: str, groups: dict[str, str]) -> dict:
    """One shard of a sharded run whose rows are all written (common/shards.py): the run card at status complete with
    its papers and settings, a short README, and the rows file compressed; no summaries, which the merge computes on
    every paper (a shard of the full design would spend many minutes of an idle GPU on them)."""
    run_dir = Path(run_dir)
    n_settings = len(load_grid(run_dir)) - 1
    counts = {g: sum(x == g for x in groups.values()) for g in sorted(set(groups.values()))}
    one_line = f"{mode} shard: {n_settings} settings on {len(groups)} papers ({counts}) written; the summaries are the merged run's"
    card = runs.write_run_card(run_dir, status=runs.COMPLETE, n_papers=len(groups), n_papers_by_group=counts, n_settings=n_settings,
                               mode=mode, one_line_result=one_line, result_sentences=[one_line])
    (run_dir / "README.md").write_text("\n".join([f"# Run `{card['run_id']}` -- one shard of a steer run", "", one_line, "",
                                                  f"Rows: `{ROW_FILES[mode]}` (compressed once complete). Settings and upstream runs: `run.json`;",
                                                  "the summaries, kept settings and README of the whole run: the merged run (common/shard_merge.py).",
                                                  "", *code_changes_lines(card)]), encoding="utf-8")
    if mode != SCORE and (run_dir / ROW_FILES[mode]).exists():
        compress_jsonl(run_dir / ROW_FILES[mode])
    return card


def _write_readme(run_dir: Path, card: dict, mode: str, summary: pd.DataFrame, signs: pd.DataFrame, metric: str,
                  cut_offs: pd.DataFrame | None) -> None:
    top = summary[summary["metric"] == metric].sort_values(["z_cell", "effect"], ascending=False).head(20)
    cols = ["setting_id", "eligible", "n", "mean", "effect", "z_cell", "z_pooled", "rank_in_cell", "beats_all_controls", "above_bar",
            UNKNOWN_Z]
    sign = signs[signs["metric"] == metric].sort_values("difference", ascending=False).head(20)
    lines = [f"# Run `{card['run_id']}` -- Step 3: steering ({mode})", "",
             "Written by the code (`elm.stages.steer.report`). Settings are in `run.json` and `grid.json`; the vectors come from",
             "the vectors runs in `upstream_runs`. Every file and column is defined in `src/elm/stages/steer/README.md`.",
             f"The effects, z and the keep rule below use the KNOWN papers only ({card.get(N_KNOWN_PAPERS)} of {card.get('n_papers')});",
             f"recalled and unknown papers have their own rows in `{summary_by_group_file(mode)}`. Settings tried over this run and the",
             f"runs it continued: {card.get('n_settings_tried')}.", "",
             "## Result in 3 sentences", ""] + [f"{i}. {s}" for i, s in enumerate(card.get("result_sentences", []), 1)] + ["",
             f"## Top settings by `{metric}` on known papers (z within the cell; -v rows are not eligible)", "", "```",
             top[cols].round(4).to_string(index=False) if len(top) else "(nothing)", "```", "",
             f"## +v against -v by `{metric}` on known papers (`{sign_file(mode)}`)", "", "```",
             sign[["setting_id", "n", "effect_plus", "effect_minus", "difference"]].round(4).to_string(index=False) if len(sign) else "(no -v was run)",
             "```", ""]
    if cut_offs is not None:
        base = cut_offs[cut_offs["setting_id"] == BASELINE].groupby("n_authors")[["n", "n_cut_off", "n_rerun", "n_cut_off_rerun"]].sum()
        base["cut_off_share"] = base["n_cut_off"] / base["n"]
        lines += [f"## Cut-off share by team size, no push, every group (`{CUT_OFF_FILE}`: every setting and group)", "", "```",
                  base.round(3).to_string() if len(base) else "(no baseline answer)", "```", ""]
    lines += code_changes_lines(card)
    (run_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def finish(run_dir: Path, mode: str, rule: dict, groups: dict[str, str], sizes: dict[str, int], shard) -> Path:
    """A run whose rows are all written: the summaries (report.summarize), or for one shard of a sharded run only its
    card and its compressed rows (report.finish_shard): the merge summarizes every paper, and a shard of the full
    design would hold an idle GPU for many minutes on summaries nobody reads."""
    if shard:
        finish_shard(run_dir, mode, groups)
    else:
        summarize(run_dir, mode, rule, groups, sizes)
    return run_dir
