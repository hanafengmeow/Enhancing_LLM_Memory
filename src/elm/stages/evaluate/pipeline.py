"""Step 4 (evaluate; plan v3 step 9, CPU): the statistics of steer runs made with full answers.

For every steer run named: its answers.jsonl rows are joined with the split (the group, as the vectors and
steer stages read it; part and author block; whether the paper shares an author key with a build paper =
the leakage variant), the label run (recall level, bin, and the multiple-choice outcome under the rule
that made the split's groups: split_labels) and the chance-corrected M (chance.py). Then, per condition
(setting) and group: the metric means (groups.csv), the same per citation bin (bins.csv), the per-paper
values and effects against the baseline (papers.csv), and for every real +v setting the paired
permutation tests against the baseline, against each random or shuffled control and against its own -v
(the sign control: the paired difference +v minus -v; -v is never tested as a setting of its own), signs
flipped and intervals bootstrapped over author blocks (the unit of the split), its rank among the controls of its own cell (same
layer, alpha and position: a setting counts only against its own controls, plan v3 section 1.6), and
the shares of papers helped and hurt (tests.csv; stats.py). With ``proxy`` in the grid, the one steer
run must have continued a score run: proxy.csv and proxy_rule.json hold the proxy check (proxy.py). A
pre-registration file named is read first (results.load_prereg): one with a TODO left is refused, else its sha256
and the setting it names go into run.json. Output: data/runs/evaluate/<date>_<model>_<tag>/.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from ...authorship.metrics.panel import CUT_OFF, PREAMBLE, REFUSAL
from ...authorship.metrics.recall import Scorer
from ...authorship.names import author_keys
from ...authorship.papers import load_candidate_papers
from ...common import runs, upstream
from ...common.config import ConfigError, load_config
from ..label.results import GROUP_COLUMN, TARGET, TIGHT, load_labels
from ..label.results import GROUP_COLUMNS as LABEL_GROUP_COLUMNS
from ..split.results import BUILD, require_split
from ..steer.results import (ANSWERS, BASELINE, MINUS, PLUS, SCORE, SETTING_KEYS, cell_name, load_answers,
                             load_from_run, load_grid, load_kept_settings, rank_among_controls, run_mode,
                             score_effects)
from ..vectors.results import REAL
from .chance import chance_corrected_m, null_pool, null_teams
from .proxy import S2_METRIC, proxy_outcome, proxy_table
from .report import write_run
from .results import (ALL, BASELINE_COMPARISON, BIN_COLUMNS, EFFECT_COLUMNS, FULL_NAME, GROUP_ALL, GROUP_COLUMNS,
                      METRIC_COLUMNS, NO_LEAK, PAPER_COLUMNS, STAGE, TEST_COLUMNS, VARIANTS, load_prereg)
from .stats import block_sums, bootstrap_ci, helped_hurt, paired_permutation

LABEL_COLUMNS = ("citation_bin", "group", "recall_level", "mc_team_outcome")
# The label column of the multiple-choice outcome under the rule that made a split's groups (its card's
# group_column): the plain rule's for ``group``, the tightened rule's for ``group_tight``.
OUTCOME_COLUMNS = dict(zip(LABEL_GROUP_COLUMNS, ("mc_team_outcome", f"mc_team_outcome{TIGHT}")))
SHARES = {"refusal_share": REFUSAL, "preamble_share": PREAMBLE, "cut_off_share": CUT_OFF}
# PLUS / MINUS (steer/results.py): +v is tested, -v is its sign control.


def sign_partners(grid: list[dict]) -> dict[str, str]:
    """``{+v setting id: its -v setting id}`` for the real settings of a grid whose -v was run (the same
    kind, method, aggregation, seed, layer, alpha and position with sign -1)."""
    fields = [k for k in SETTING_KEYS if k not in ("setting_id", "sign")]
    minus = {tuple(g.get(k) for k in fields): g["setting_id"] for g in grid if g.get("kind") == REAL and g.get("sign") == MINUS}
    return {g["setting_id"]: minus[tuple(g.get(k) for k in fields)] for g in grid
            if g.get("kind") == REAL and g.get("sign") == PLUS and tuple(g.get(k) for k in fields) in minus}


def cells_of(grid: list[dict]) -> dict[str, str]:
    """``{setting id: its cell name}`` (``L4-a0.1-p1gen``: layer, alpha, position) for every setting of a
    grid but the baseline; a setting's controls are the random and shuffled settings of its cell."""
    return {g["setting_id"]: cell_name(g["layer"], g["alpha"], g["position"]) for g in grid if g["setting_id"] != BASELINE}


def leaking_papers(split_df: pd.DataFrame, authors: dict[str, list[str]]) -> set[str]:
    """Papers that share surname + first initial (``names.author_keys``: the shown form, any field; a name
    without letters never counts) with a build paper of the split."""
    def keys(pid):
        return author_keys(authors.get(pid, []))
    build = {k for pid in split_df[split_df["part"] == BUILD]["paper_id"] for k in keys(pid)}
    return {pid for pid in split_df["paper_id"] if keys(pid) & build}


def split_labels(labels: pd.DataFrame, split_df: pd.DataFrame, group_column: str = GROUP_COLUMN) -> pd.DataFrame:
    """The labels evaluate reports by (paper_id + LABEL_COLUMNS), made to describe the papers the split's
    stages steered: ``group`` from split.csv (the vectors and steer stages read it there; for a split made
    with ``--group-column group_tight`` it is the tightened group), ``mc_team_outcome`` from the label column
    of the same rule (OUTCOME_COLUMNS), ``citation_bin`` and ``recall_level`` from the label run. A paper
    absent from the split has no group."""
    if group_column not in OUTCOME_COLUMNS:
        raise ConfigError(f"the split's group_column must be one of {LABEL_GROUP_COLUMNS}, got {group_column!r}")
    if "group" not in split_df.columns:
        raise runs.UpstreamError("the split has no group column: it is not a split from a label run")
    outcome = OUTCOME_COLUMNS[group_column]
    if outcome not in labels.columns:
        raise runs.UpstreamError(f"the label run has no column {outcome!r}, needed for a split made from {group_column!r}")
    out = labels[["paper_id", "citation_bin", "recall_level"]].copy()
    out["mc_team_outcome"] = labels[outcome].values
    out["group"] = out["paper_id"].map(dict(zip(split_df["paper_id"], split_df["group"])))
    return out[["paper_id", *LABEL_COLUMNS]]


def paper_table(run: str, answers: pd.DataFrame, grid: list[dict], labels: pd.DataFrame, parts: dict[str, str],
                leaks: set[str], papers: dict[str, dict], n_null: int, seed: int,
                blocks: dict[str, int] | None = None) -> pd.DataFrame:
    """One row per (paper, setting) of a steer run (PAPER_COLUMNS): the panel, the chance-corrected M,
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
    lab = labels.set_index("paper_id")[list(LABEL_COLUMNS)]
    df = df.join(lab, on="paper_id")
    df["part"] = df["paper_id"].map(parts)
    df["block_id"] = df["paper_id"].map(blocks or {})
    df["leaks"] = df["paper_id"].isin(leaks)
    base = df[df["setting_id"] == BASELINE].drop_duplicates("paper_id").set_index("paper_id")
    for m, col in zip(METRIC_COLUMNS, EFFECT_COLUMNS):
        df[col] = pd.to_numeric(df[m], errors="coerce") - df["paper_id"].map(pd.to_numeric(base[m], errors="coerce"))
        df.loc[df["setting_id"] == BASELINE, col] = math.nan
    return df.reindex(columns=list(PAPER_COLUMNS))


def group_labels(row) -> list[str]:
    """The groups a paper counts in: every paper, its group, for a target also its outcome and recall
    level, and ``<group>:full_name`` when its first author is stored with a full first name (the papers
    on which the strict match, ``info_strict``, is meaningful)."""
    out = [GROUP_ALL, row["group"]]
    if row["group"] == TARGET:
        out += [f"{TARGET}:{row['mc_team_outcome']}", f"{TARGET}:{row['recall_level']}"]
    if isinstance(row["group"], str) and row.get("first_author_full_name") == 1:
        out.append(f"{row['group']}:{FULL_NAME}")
    return [g for g in out if isinstance(g, str)]


def _with_groups(papers: pd.DataFrame, variant: str) -> pd.DataFrame:
    df = papers[~papers["leaks"]] if variant == NO_LEAK else papers
    df = df.assign(group_label=[group_labels(r) for r in df.to_dict("records")]).explode("group_label")
    return df.assign(variant=variant)


def group_table(papers: pd.DataFrame, variant: str) -> pd.DataFrame:
    rows = []
    for (run, sid, kind, g), part in _with_groups(papers, variant).groupby(["run", "setting_id", "kind", "group_label"], sort=False):
        rec = {"run": run, "setting_id": sid, "kind": kind, "group": g, "variant": variant, "n": len(part)}
        rec.update({m: pd.to_numeric(part[m], errors="coerce").mean() for m in METRIC_COLUMNS})
        rec.update({k: float((part["parse_class"] == v).mean()) for k, v in SHARES.items()})
        rows.append(rec)
    return pd.DataFrame(rows, columns=list(GROUP_COLUMNS))


def bin_table(papers: pd.DataFrame, variant: str) -> pd.DataFrame:
    rows = []
    df = _with_groups(papers, variant)
    df = df[~df["group_label"].str.contains(":", na=False)]
    for (run, sid, kind, g, b), part in df.groupby(["run", "setting_id", "kind", "group_label", "citation_bin"], sort=False):
        rec = {"run": run, "setting_id": sid, "kind": kind, "group": g, "variant": variant, "bin": b, "n": len(part)}
        rec.update({m: pd.to_numeric(part[m], errors="coerce").mean() for m in METRIC_COLUMNS})
        rows.append(rec)
    return pd.DataFrame(rows, columns=list(BIN_COLUMNS))


def _paired_row(d: pd.Series, blocks: pd.Series, n_perm: int, n_boot: int, seed: int) -> dict:
    """The statistics of one paired difference series: the permutation test and the bootstrap interval,
    both over the papers' author blocks (plan v3 section 8), the shares helped and hurt."""
    stat, p = paired_permutation(d, n_perm, seed, blocks=blocks)
    lo, hi = bootstrap_ci(d, n_boot, seed, blocks=blocks)
    helped, hurt = helped_hurt(d)
    return {"n": int(d.notna().sum()), "n_blocks": int(block_sums(d, blocks)[0].size), "statistic": stat, "p": p,
            "ci_low": lo, "ci_high": hi, "share_helped": helped, "share_hurt": hurt}


def tests_table(papers: pd.DataFrame, variant: str, n_perm: int, n_boot: int, seed: int,
                partners: dict[str, str] | None = None, cells: dict[str, str] | None = None) -> pd.DataFrame:
    """For every real +v setting, group and metric: the paired test against the baseline (with the rank
    of its effect among the effects of the controls of its own cell -- ``cells`` = setting -> cell name,
    cells_of; without it every control of the run counts -- and the helped / hurt shares), against each
    random or shuffled control of the run, and against its -v (``partners``: the sign control, comparison
    = the -v id). The permutation test flips the signs of whole author blocks and the bootstrap interval
    resamples them (plan v3 section 8). Every row names the tested setting's ``cell``."""
    rows = []
    partners, cells = partners or {}, cells or {}
    df = _with_groups(papers, variant)
    for run, by_run in df.groupby("run", sort=False):
        controls = sorted(by_run[~by_run["kind"].isin([REAL, BASELINE])]["setting_id"].unique())
        for g, part in by_run.groupby("group_label", sort=False):
            effects = {sid: p for sid, p in part.groupby("setting_id")}
            tested = part[(part["kind"] == REAL) & (pd.to_numeric(part["sign"], errors="coerce") == PLUS)]
            for sid in sorted(tested["setting_id"].unique()):
                v = effects[sid].drop_duplicates("paper_id").set_index("paper_id")
                cell = cells.get(sid)
                own = [c for c in controls if c in effects and (cell is None or cells.get(c) == cell)]
                for m, col in zip(METRIC_COLUMNS, EFFECT_COLUMNS):
                    d = pd.to_numeric(v[col], errors="coerce")
                    ctrl = [pd.to_numeric(effects[c][col], errors="coerce").mean() for c in own]
                    base = _paired_row(d, v["block_id"], n_perm, n_boot, seed)
                    rows.append({"run": run, "setting_id": sid, "cell": cell, "group": g, "variant": variant, "metric": m,
                                 "comparison": BASELINE_COMPARISON, **base, "rank": rank_among_controls(base["statistic"], ctrl),
                                 "n_controls": len(ctrl)})
                    for c in [*controls, *([partners[sid]] if sid in partners else [])]:
                        if c not in effects:
                            continue
                        other = effects[c].drop_duplicates("paper_id").set_index("paper_id")
                        dc = (pd.to_numeric(v[m], errors="coerce") - pd.to_numeric(other[m], errors="coerce").reindex(v.index)).dropna()
                        rows.append({"run": run, "setting_id": sid, "cell": cell, "group": g, "variant": variant, "metric": m,
                                     "comparison": c, **_paired_row(dc, v.loc[dc.index, "block_id"], n_perm, n_boot, seed),
                                     "rank": math.nan, "n_controls": len(ctrl)})
    return pd.DataFrame(rows, columns=list(TEST_COLUMNS))


def proxy_check(steer_dir: Path, paper_rows: pd.DataFrame, rule: dict | None) -> tuple[pd.DataFrame, dict]:
    """proxy.csv and the rule's outcome for an answers run that continued a score run (its ``from_run``):
    the S2 effects of the settings that run kept are recomputed from its shards, streamed, on the papers of
    the answers run, and set against the generation deltas of the same papers."""
    ref, score_ref = runs.run_ref(steer_dir), load_from_run(steer_dir)
    if not score_ref:
        raise runs.UpstreamError(f"the proxy check needs a steer run that continued a score run (from_run); {ref} continued none")
    score_dir = upstream.check_upstream(score_ref, None)
    if run_mode(score_dir) != SCORE:
        raise runs.UpstreamError(f"the proxy check needs a score run; {score_ref} is of mode {run_mode(score_dir)!r}")
    rows = paper_rows[paper_rows["run"] == ref]
    s2 = score_effects(score_dir, [S2_METRIC], paper_ids=set(rows["paper_id"]))
    table = proxy_table(ref, runs.run_ref(score_dir), rows, load_kept_settings(score_dir), s2)
    return table, proxy_outcome(table, rule)


def run_evaluate(steer_runs: list[str], label_run: str, split_tag: str = "v2", prereg: str | Path | None = None,
                 tag: str | None = None, run_dir: str | Path | None = None, grid: dict | None = None) -> Path:
    """The entry point of scripts/evaluate/run.py: the tables of every steer run in ``steer_runs`` (answers
    mode), with the labels of ``label_run`` and the split ``split_tag``; ``grid`` overrides base.yaml ->
    evaluate (n_permutations, n_bootstrap, n_null_teams) and may ask for the proxy check (``proxy``: true,
    or its rule: k_top, k_top_delta, min_correlation, delta). The upstream runs are checked first."""
    cfg = load_config()
    ecfg = {**cfg["evaluate"], **(grid or {})}
    proxy_rule = ecfg.get("proxy")
    if proxy_rule and len(steer_runs) != 1:
        raise ConfigError(f"the proxy check takes exactly one steer run (the proxy answers run), not {len(steer_runs)}")
    if prereg:
        load_prereg(prereg)                    # exists and holds no TODO: the test is not evaluated before the rule is written
    label_dir = upstream.check_upstream(label_run, None)
    steer_dirs = [upstream.check_upstream(r, None) for r in steer_runs]
    split_df, split_card = require_split(split_tag)
    split_label = (split_card or {}).get("label_run")
    if split_label and runs.run_ref(runs.resolve_run(split_label)) != runs.run_ref(label_dir):
        raise runs.UpstreamError(f"split {split_tag!r} was made from label run {split_label}, not {runs.run_ref(label_dir)}: "
                                 "the groups would describe other papers than the ones steered")
    group_column = (split_card or {}).get("group_column") or GROUP_COLUMN
    labels = split_labels(load_labels(label_dir), split_df, group_column)
    papers = {p["paper_id"]: p for p in load_candidate_papers()}
    parts = dict(zip(split_df["paper_id"], split_df["part"]))
    blocks = dict(zip(split_df["paper_id"], split_df["block_id"])) if "block_id" in split_df.columns else {}
    leaks = leaking_papers(split_df, {pid: p["authors"] for pid, p in papers.items()})
    model = str(runs.read_run_card(steer_dirs[0]).get("model") or runs.read_run_card(label_dir).get("model") or "")

    tables, partners, cells = [], {}, {}
    for ref, d in zip(steer_runs, steer_dirs):
        answers = load_answers(d)
        if answers.empty:
            raise runs.UpstreamError(f"steer run {ref} has no answers.jsonl (mode {ANSWERS!r} is needed)")
        grid = load_grid(d)
        partners.update(sign_partners(grid))
        cells.update(cells_of(grid))
        tables.append(paper_table(runs.run_ref(d), answers, grid, labels, parts, leaks, papers, int(ecfg["n_null_teams"]),
                                  int(cfg["seed"]), blocks))
    paper_rows = pd.concat(tables, ignore_index=True)
    groups = pd.concat([group_table(paper_rows, v) for v in VARIANTS], ignore_index=True)
    bins = pd.concat([bin_table(paper_rows, v) for v in VARIANTS], ignore_index=True)
    tests = pd.concat([tests_table(paper_rows, v, int(ecfg["n_permutations"]), int(ecfg["n_bootstrap"]), int(cfg["seed"]), partners, cells)
                       for v in VARIANTS], ignore_index=True)
    tables = {"papers": paper_rows, "groups": groups, "bins": bins, "tests": tests}
    outcome = None
    if proxy_rule:
        tables["proxy"], outcome = proxy_check(steer_dirs[0], paper_rows, proxy_rule if isinstance(proxy_rule, dict) else None)
    run_dir = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, model or "unknown-model", tag or "full")
    settings = {"step": STAGE, "steer_runs": [runs.run_ref(d) for d in steer_dirs], "label_run": runs.run_ref(label_dir),
                "split_tag": split_tag, "group_column": group_column, "n_permutations": int(ecfg["n_permutations"]), "n_bootstrap": int(ecfg["n_bootstrap"]),
                "n_null_teams": int(ecfg["n_null_teams"]), "prereg": str(prereg) if prereg else None,
                "proxy": outcome["rule"] if outcome else None}
    runs.check_settings(run_dir, settings)
    write_run(run_dir, tables, settings, model, [runs.run_ref(label_dir), *settings["steer_runs"]], prereg, variant=ALL, proxy=outcome)
    print(f"[evaluate] {paper_rows['paper_id'].nunique()} papers, {len(tests)} tests" + (f"; proxy: {outcome['line']}" if outcome else "")
          + f" -> {run_dir}")
    return run_dir
