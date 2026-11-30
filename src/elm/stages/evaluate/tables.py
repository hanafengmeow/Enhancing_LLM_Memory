"""The tables of an evaluate run, built from inputs pipeline.py has read and checked: the labels a paper is
reported by (``split_labels``: the group from the split, the multiple-choice outcome under the rule that
made it), the papers that share an author key with a build paper (``leaking_papers``: the no_leak
variant), the per-paper table (papers.csv), the metric means per condition and group (groups.csv) and per
citation bin (bins.csv), the paired tests of every real +v setting (tests.csv), the effect on the known papers
minus the effect on the unknown papers (known_minus_unknown.csv) and the papers behind the pooled result (``pooled_summary``,
run.json); the per-bin means with their intervals are intervals.py's (bin_intervals.csv), the rescued and lost papers
rescues.py's, the statistics stats.py's. Every column is named in results.py and explained in README.md.
"""

from __future__ import annotations

import math

import pandas as pd

from ...authorship.metrics.panel import CUT_OFF, PREAMBLE, REFUSAL, better_sign
from ...authorship.metrics.recall import Scorer
from ...authorship.names import author_keys
from ...authorship.papers import bins_in_order
from ...common import runs
from ...common.config import ConfigError
from ..label.results import GROUP_COLUMN, GROUP_COLUMNS, KNOWN, NOTSURE, TIGHT, UNKNOWN
from ..split.results import BUILD
from ..steer.results import BASELINE, CONTROL_KINDS, MINUS, PLUS, SETTING_KEYS, cell_name, own_controls, rank_among_controls
from ..vectors.results import REAL
from .chance import chance_corrected_m, null_pool, null_teams
from .results import (BASELINE_COMPARISON, BIN_ALL, BIN_COLUMNS, DIFFERENCE_COLUMNS, EFFECT_COLUMNS, FULL_NAME, GROUP_ALL,
                      GROUP_TABLE_COLUMNS, METRIC_COLUMNS, NO_LEAK, PAPER_TABLE_COLUMNS, TEST_COLUMNS)
from .stats import block_sums, bootstrap_ci, group_difference, helped_hurt, paired_permutation

REPORTED_LABELS = ("citation_bin", "group", "recall_level", "mc_team_outcome")   # the labels every paper is reported by
# The label column of the multiple-choice outcome under the rule that made a split's groups (its card's
# group_column): the plain rule's for ``group``, the tightened rule's for ``group_tight``.
OUTCOME_COLUMNS = dict(zip(GROUP_COLUMNS, ("mc_team_outcome", f"mc_team_outcome{TIGHT}")))
SHARES = {"refusal_share": REFUSAL, "preamble_share": PREAMBLE, "cut_off_share": CUT_OFF}
# PLUS / MINUS (steer/results.py): +v is tested, -v is its sign control.


def sign_partners(grid: list[dict]) -> dict[str, str]:
    """``{+v setting id: its -v setting id}`` for the real settings of a grid whose -v was run (the same
    kind, method, aggregation, seed, layer, alpha and position with sign -1)."""
    fields = [k for k in SETTING_KEYS if k not in ("setting_id", "sign")]
    minus = {tuple(g.get(k) for k in fields): g["setting_id"] for g in grid if g.get("kind") == REAL and g.get("sign") == MINUS}
    return {g["setting_id"]: minus[tuple(g.get(k) for k in fields)] for g in grid
            if g.get("kind") == REAL and g.get("sign") == PLUS and tuple(g.get(k) for k in fields) in minus}


def controls_of(grid: list[dict]) -> dict[str, set[str]]:
    """``{real setting id: the control ids of the grid it counts against}`` (plan v3 section 1.6; steer/results.own_controls:
    every random direction and the label-shuffled vectors of its own method, never another method's)."""
    table = pd.DataFrame(grid)
    if table.empty or "method" not in table:
        return {}
    controls = table[table["kind"].isin(CONTROL_KINDS)]
    return {g["setting_id"]: set(controls.loc[own_controls(controls, g["method"]), "setting_id"])
            for g in grid if g.get("kind") == REAL}


def cells_of(grid: list[dict]) -> dict[str, str]:
    """``{setting id: its cell name}`` (``L4-a0.1-p1gen``: layer, alpha, position) for every setting of a
    grid but the baseline; a setting's controls are the random and shuffled settings of its cell."""
    return {g["setting_id"]: cell_name(g["layer"], g["alpha"], g["position"]) for g in grid if g["setting_id"] != BASELINE}


def leaking_papers(split_df: pd.DataFrame, authors: dict[str, list[str]], text_papers=()) -> set[str]:
    """Papers that share surname + first initial (``names.author_keys``: the shown form, any field; a name
    without letters never counts) with a build paper of the split or with a paper whose list was written in a
    build text of the vectors pushed (``text_papers``: vectors/results.load_build_text_papers, the false lists'
    sources included, also those of the dev-pool fallback)."""
    def keys(pid):
        return author_keys(authors.get(pid, []))
    sources = set(split_df[split_df["part"] == BUILD]["paper_id"]) | set(text_papers)
    build = {k for pid in sources for k in keys(pid)}
    return {pid for pid in split_df["paper_id"] if keys(pid) & build}


def split_labels(labels: pd.DataFrame, split_df: pd.DataFrame, group_column: str = GROUP_COLUMN) -> pd.DataFrame:
    """The labels evaluate reports by (paper_id + REPORTED_LABELS), made to describe the papers the split's
    stages steered: ``group`` from split.csv (the vectors and steer stages read it there; for a split made
    with ``--group-column group_tight`` it is the tightened group), ``mc_team_outcome`` from the label column
    of the same rule (OUTCOME_COLUMNS), ``citation_bin`` and ``recall_level`` from the label run. A paper the
    split leaves out because the label run made it notsure under the split's rule (uncertain, a = 2) is
    ``notsure``, so that, if a steer run ever answers it, the pooled result names it (plan v3 section 8); any
    other paper absent from the split has no group."""
    if group_column not in OUTCOME_COLUMNS:
        raise ConfigError(f"the split's group_column must be one of {GROUP_COLUMNS}, got {group_column!r}")
    if "group" not in split_df.columns:
        raise runs.UpstreamError("the split has no group column: it is not a split from a label run")
    outcome = OUTCOME_COLUMNS[group_column]
    for column in (outcome, group_column):
        if column not in labels.columns:
            raise runs.UpstreamError(f"the label run has no column {column!r}, needed for a split made from {group_column!r}")
    out = labels[["paper_id", "citation_bin", "recall_level"]].copy()
    out["mc_team_outcome"] = labels[outcome].values
    out["group"] = out["paper_id"].map(dict(zip(split_df["paper_id"], split_df["group"])))
    out.loc[out["group"].isna() & (labels[group_column] == NOTSURE).values, "group"] = NOTSURE
    return out[["paper_id", *REPORTED_LABELS]]


def paper_table(run: str, answers: pd.DataFrame, grid: list[dict], labels: pd.DataFrame, parts: dict[str, str],
                leaks: set[str], papers: dict[str, dict], n_null: int, seed: int,
                blocks: dict[str, int] | None = None) -> pd.DataFrame:
    """One row per (paper, setting) of a steer run (PAPER_TABLE_COLUMNS): the panel, the chance-corrected M,
    the paper's labels, its part and author block of the split, and the effects ``d_<metric>`` against
    the baseline of the same paper."""
    kinds = {g["setting_id"]: g["kind"] for g in grid}
    signs = {g["setting_id"]: g.get("sign") for g in grid}
    pool, scorer, teams = null_pool(list(papers.values())), Scorer(), {}
    df = answers.copy()
    df["run"], df["kind"], df["sign"] = run, df["setting_id"].map(kinds), df["setting_id"].map(signs)
    m_chance = []
    reasons = df["finish_reason"] if "finish_reason" in df else [None] * len(df)
    for pid, text, m, reason in zip(df["paper_id"], df["generated_text"], df["m"], reasons):
        if pid not in teams:
            teams[pid] = null_teams(papers[pid], pool, n_null, seed) if pid in papers else []
        m_chance.append(chance_corrected_m(text, m, teams[pid], scorer, reason if isinstance(reason, str) else None))
    df["m_chance"] = m_chance
    lab = labels.set_index("paper_id")[list(REPORTED_LABELS)]
    df = df.join(lab, on="paper_id")
    df["part"] = df["paper_id"].map(parts)
    df["block_id"] = df["paper_id"].map(blocks or {})
    df["leaks"] = df["paper_id"].isin(leaks)
    base = df[df["setting_id"] == BASELINE].drop_duplicates("paper_id").set_index("paper_id")
    for m, col in zip(METRIC_COLUMNS, EFFECT_COLUMNS):
        df[col] = pd.to_numeric(df[m], errors="coerce") - df["paper_id"].map(pd.to_numeric(base[m], errors="coerce"))
        df.loc[df["setting_id"] == BASELINE, col] = math.nan
    return df.reindex(columns=list(PAPER_TABLE_COLUMNS))


def group_labels(row) -> list[str]:
    """The groups a paper counts in: every paper, its group, for a known paper also its outcome and recall
    level, and ``<group>:full_name`` when its first author is stored with a full first name (the papers
    on which the strict match, ``info_strict``, is meaningful)."""
    out = [GROUP_ALL, row["group"]]
    if row["group"] == KNOWN:
        out += [f"{KNOWN}:{row['mc_team_outcome']}", f"{KNOWN}:{row['recall_level']}"]
    if isinstance(row["group"], str) and row.get("first_author_full_name") == 1:
        out.append(f"{row['group']}:{FULL_NAME}")
    return [g for g in out if isinstance(g, str)]


def with_groups(papers: pd.DataFrame, variant: str) -> pd.DataFrame:
    """The per-paper rows of ``variant`` (no_leak: without the leaking papers), one row per group label a paper counts
    in (``group_label``, group_labels), as every table per group reads them."""
    df = papers[~papers["leaks"]] if variant == NO_LEAK else papers
    df = df.assign(group_label=[group_labels(r) for r in df.to_dict("records")]).explode("group_label")
    return df.assign(variant=variant)


def group_table(papers: pd.DataFrame, variant: str) -> pd.DataFrame:
    rows = []
    for (run, sid, kind, g), part in with_groups(papers, variant).groupby(["run", "setting_id", "kind", "group_label"], sort=False):
        rec = {"run": run, "setting_id": sid, "kind": kind, "group": g, "variant": variant, "n": len(part)}
        rec.update({m: pd.to_numeric(part[m], errors="coerce").mean() for m in METRIC_COLUMNS})
        rec.update({k: float((part["parse_class"] == v).mean()) for k, v in SHARES.items()})
        rows.append(rec)
    return pd.DataFrame(rows, columns=list(GROUP_TABLE_COLUMNS))


def bin_table(papers: pd.DataFrame, variant: str) -> pd.DataFrame:
    rows = []
    df = with_groups(papers, variant)
    df = df[~df["group_label"].str.contains(":", na=False)]
    for (run, sid, kind, g, b), part in df.groupby(["run", "setting_id", "kind", "group_label", "citation_bin"], sort=False):
        rec = {"run": run, "setting_id": sid, "kind": kind, "group": g, "variant": variant, "bin": b, "n": len(part)}
        rec.update({m: pd.to_numeric(part[m], errors="coerce").mean() for m in METRIC_COLUMNS})
        rows.append(rec)
    return pd.DataFrame(rows, columns=list(BIN_COLUMNS))


def cell_controls(controls, sid: str, cells: dict[str, str], own: dict[str, set[str]]) -> list[str]:
    """Of ``controls`` (the control ids a run holds), those a setting counts against: the controls of its own method
    (``own``: controls_of; every control when the setting is not listed) in its own cell (``cells``: cells_of; every
    control when the setting has no cell). The one rule behind tests.csv's rank and the condition ``<sid>:controls``
    (intervals.controls_condition)."""
    cell = cells.get(sid)
    return [c for c in controls if (sid not in own or c in own[sid]) and (cell is None or cells.get(c) == cell)]


def _paired_row(d: pd.Series, blocks: pd.Series, n_perm: int, n_boot: int, seed: int, level: float, sign: int) -> dict:
    """The statistics of one paired difference series: the permutation test and the bootstrap interval,
    both over the papers' author blocks (plan v3 section 8), the shares helped and hurt (in the metric's better
    direction ``sign``, panel.better_sign)."""
    stat, p = paired_permutation(d, n_perm, seed, blocks=blocks)
    lo, hi = bootstrap_ci(d, n_boot, seed, level, blocks=blocks)
    helped, hurt = helped_hurt(d, sign)
    return {"n": int(d.notna().sum()), "n_blocks": int(block_sums(d, blocks)[0].size), "statistic": stat, "p": p,
            "ci_low": lo, "ci_high": hi, "share_helped": helped, "share_hurt": hurt}


def tests_table(papers: pd.DataFrame, variant: str, n_perm: int, n_boot: int, seed: int, level: float,
                partners: dict[str, str] | None = None, cells: dict[str, str] | None = None,
                own: dict[str, set[str]] | None = None) -> pd.DataFrame:
    """For every real +v setting, group and metric: the paired test against the baseline (with the rank
    of its effect among the effects of the controls of its own cell -- ``cells`` = setting -> cell name,
    cells_of; without it every control of the run counts; with ``own`` (controls_of) only the controls of its own
    method -- and the helped / hurt shares), against each of those controls, and against its -v (``partners``: the sign control, comparison
    = the -v id). The permutation test flips the signs of whole author blocks and the bootstrap interval
    (at ``level``) resamples them (plan v3 section 8). Every row names the tested setting's ``cell``."""
    rows = []
    partners, cells, own = partners or {}, cells or {}, own or {}
    df = with_groups(papers, variant)
    for run, by_run in df.groupby("run", sort=False):
        controls = sorted(by_run[~by_run["kind"].isin([REAL, BASELINE])]["setting_id"].unique())
        for g, part in by_run.groupby("group_label", sort=False):
            effects = {sid: p for sid, p in part.groupby("setting_id")}
            tested = part[(part["kind"] == REAL) & (pd.to_numeric(part["sign"], errors="coerce") == PLUS)]
            for sid in sorted(tested["setting_id"].unique()):
                v = effects[sid].drop_duplicates("paper_id").set_index("paper_id")
                cell = cells.get(sid)
                mine = [c for c in controls if c in effects and (sid not in own or c in own[sid])]
                in_cell = cell_controls(mine, sid, cells, own)
                for m, col in zip(METRIC_COLUMNS, EFFECT_COLUMNS):
                    d = pd.to_numeric(v[col], errors="coerce")
                    ctrl = [pd.to_numeric(effects[c][col], errors="coerce").mean() for c in in_cell]
                    base = _paired_row(d, v["block_id"], n_perm, n_boot, seed, level, better_sign(m))
                    rows.append({"run": run, "setting_id": sid, "cell": cell, "group": g, "variant": variant, "metric": m,
                                 "comparison": BASELINE_COMPARISON, **base, "rank": rank_among_controls(base["statistic"], ctrl, better_sign(m)),
                                 "n_controls": len(ctrl)})
                    for c in [*mine, *([partners[sid]] if sid in partners else [])]:
                        if c not in effects:
                            continue
                        other = effects[c].drop_duplicates("paper_id").set_index("paper_id")
                        dc = (pd.to_numeric(v[m], errors="coerce") - pd.to_numeric(other[m], errors="coerce").reindex(v.index)).dropna()
                        rows.append({"run": run, "setting_id": sid, "cell": cell, "group": g, "variant": variant, "metric": m,
                                     "comparison": c, **_paired_row(dc, v.loc[dc.index, "block_id"], n_perm, n_boot, seed, level, better_sign(m)),
                                     "rank": math.nan, "n_controls": len(ctrl)})
    return pd.DataFrame(rows, columns=list(TEST_COLUMNS))


def difference_table(papers: pd.DataFrame, variant: str, n_boot: int, seed: int, level: float,
                     cells: dict[str, str] | None = None) -> pd.DataFrame:
    """known_minus_unknown.csv (DIFFERENCE_COLUMNS): for every real +v setting of every run and every metric, the
    effect on the known papers minus the effect on the unknown papers (plan v3 section 8: the gain on the known
    papers must exceed the gain on the unknown ones -- the plan's "target gain above the control gain"; the unknown
    group is the one the multiple choice did not predict to gain, so a push
    that only makes the model name more people, or favours famous papers, gains there too), with a percentile
    interval at ``level`` over author-block resamples (stats.group_difference). Three kinds of rows: over every
    paper (``bin`` all); matched within citation bins (``bin`` all, ``bin_matched`` true: the unknown papers weighted
    to the known papers' bins, so a difference made by fame cancels); and within each bin (the order of base.yaml
    prepare.bins, papers.bins_in_order)."""
    rows = []
    cells = cells or {}
    df = papers[~papers["leaks"]] if variant == NO_LEAK else papers
    df = df[df["group"].isin([KNOWN, UNKNOWN]) & (df["kind"] == REAL) & (pd.to_numeric(df["sign"], errors="coerce") == PLUS)]
    for (run, sid), part in df.groupby(["run", "setting_id"], sort=False):
        part = part.drop_duplicates("paper_id")
        first = (part["group"] == KNOWN).to_numpy()
        blocks, bins = part["block_id"].to_numpy(), part["citation_bin"].to_numpy(dtype=object)
        cases = [(BIN_ALL, False, slice(None), None), (BIN_ALL, True, slice(None), bins)]
        cases += [(b, False, bins == b, None) for b in bins_in_order(bins)]
        for m, col in zip(METRIC_COLUMNS, EFFECT_COLUMNS):
            d = pd.to_numeric(part[col], errors="coerce").to_numpy(dtype=float)
            for b, matched, keep, strata in cases:
                r = group_difference(d[keep], first[keep], n_boot, seed, level, blocks=blocks[keep],
                                     strata=None if strata is None else strata[keep])
                rows.append({"run": run, "setting_id": sid, "cell": cells.get(sid), "variant": variant, "metric": m, "bin": b,
                             "bin_matched": matched, f"n_{KNOWN}": r["n_first"], f"n_{UNKNOWN}": r["n_other"], "n_blocks": r["n_blocks"],
                             f"effect_{KNOWN}": r["effect_first"], f"effect_{UNKNOWN}": r["effect_other"], "difference": r["difference"],
                             "ci_low": r["ci_low"], "ci_high": r["ci_high"]})
    return pd.DataFrame(rows, columns=list(DIFFERENCE_COLUMNS))


def pooled_summary(papers: pd.DataFrame, notsure: set[str]) -> dict:
    """The papers behind the pooled "push every paper, no oracle" result (plan v3 section 8: the group ``all`` of
    groups.csv and tests.csv, every paper a run steered, whatever its label): per steer run, the papers per group
    and how many of the label run's notsure papers (``notsure``: uncertain under the split's rule, a = 2) it
    steered; and how many notsure papers the label run holds. A split before 2026-10-18 gives notsure papers no part,
    so a steer run on it steers none: the run says so, instead of a pooled result that silently leaves them out; split
    v3 splits them (split.group_fractions) and the full design steers them."""
    by_run = {}
    for run, part in papers.drop_duplicates(["run", "paper_id"]).groupby("run", sort=False):
        groups = part["group"].fillna("none").value_counts()
        by_run[run] = {"n_papers": int(len(part)), "groups": {str(k): int(v) for k, v in groups.items()},
                       f"n_{NOTSURE}_steered": int(part["paper_id"].isin(notsure).sum())}
    return {"runs": by_run, f"n_{NOTSURE}_label_run": len(notsure)}
