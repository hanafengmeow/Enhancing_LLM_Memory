"""Step 4 (evaluate; plan v3 step 9, CPU): the statistics of steer runs made with full answers. This module
reads and checks the inputs, then writes the run; the tables are built by tables.py, the proxy check by
proxy.py, the statistics by stats.py.

For every steer run named: its answers.jsonl rows are joined with the split (the group, as the vectors and
steer stages read it; part and author block; whether the paper shares an author key with a build paper =
the leakage variant), the label run (recall level, bin, and the multiple-choice outcome under the rule
that made the split's groups) and the chance-corrected M (chance.py). Then, per condition (setting) and
group: the metric means (groups.csv), the same per citation bin (bins.csv), the per-paper values and
effects against the baseline (papers.csv), and for every real +v setting the paired permutation tests
against the baseline, against each random or shuffled control and against its own -v, signs flipped and
intervals bootstrapped over author blocks, with its rank among the controls of its own cell (tests.csv).
With ``proxy`` in the grid, the one steer run must have continued a score run: proxy.csv and
proxy_rule.json hold the proxy check. Before anything is read, the experiment file's keys are checked at
every level (``check_experiment``), and a pre-registration file named is read (results.load_prereg): one
with a TODO left is refused, else its sha256 and the setting it names go into run.json. Output:
data/runs/evaluate/<date>_<model>_<tag>/.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...authorship.papers import load_candidate_papers
from ...common import runs, upstream
from ...common.config import ConfigError, check_keys, load_config, load_experiment
from ..label.results import GROUP_COLUMN, TARGET, load_labels
from ..split.results import require_split
from ..steer.results import (ANSWERS, SCORE, load_answers, load_from_run, load_grid, load_kept_settings, run_mode,
                             score_effects)
from .proxy import S2_METRIC, check_same_papers, proxy_outcome, proxy_table, read_rule
from .report import write_run
from .results import ALL, STAGE, VARIANTS, load_prereg
from .tables import bin_table, cells_of, group_table, leaking_papers, paper_table, sign_partners, split_labels, tests_table

# The keys this stage reads (config/experiments/README.md), per level; any other is refused before anything is
# read, so a misspelt key never falls back to a default unnoticed (code.md). STATS_KEYS are base.yaml's evaluate
# section, each of which an experiment's grid may override; ``proxy`` holds the proxy rule (proxy.PROXY_KEYS).
TOP_KEYS = ("description", "stage", "tag", "split", "label_run", "steer_runs", "prereg", "grid")
STATS_KEYS = ("n_permutations", "n_bootstrap", "n_null_teams", "ci_level")
GRID_KEYS = (*STATS_KEYS, "proxy")


def check_experiment(experiment: str | Path | None) -> None:
    """The experiment file (if any) holds only keys this stage reads: TOP_KEYS at the top level, GRID_KEYS in
    ``grid`` and the proxy rule's keys in ``grid.proxy`` (common.config.check_keys and proxy.read_rule;
    ConfigError names the unknown or missing keys). Without it a typo such as ``n_bootstraps`` would run with
    the base.yaml value unnoticed."""
    if not experiment:
        return
    exp = load_experiment(experiment, STAGE)
    check_keys(exp, TOP_KEYS, f"{experiment} (an experiment of the evaluate stage)")
    grid = check_keys(exp.get("grid"), GRID_KEYS, f"grid of {experiment}")
    read_rule(grid.get("proxy"), f"grid.proxy of {experiment}")


def stats_settings(grid: dict | None) -> tuple[dict, dict | None]:
    """``(statistics settings, proxy rule or None)``: base.yaml evaluate (every key of STATS_KEYS, no other)
    overridden by the grid's own values, and the grid's proxy rule (proxy.read_rule)."""
    base = check_keys(load_config()["evaluate"], STATS_KEYS, "config/base.yaml evaluate")
    missing = [k for k in STATS_KEYS if k not in base]
    if missing:
        raise ConfigError(f"config/base.yaml evaluate lacks {missing}")
    grid = check_keys(grid, GRID_KEYS, "the evaluate grid")
    ecfg = {**base, **{k: v for k, v in grid.items() if k != "proxy"}}
    return ({"n_permutations": int(ecfg["n_permutations"]), "n_bootstrap": int(ecfg["n_bootstrap"]),
             "n_null_teams": int(ecfg["n_null_teams"]), "ci_level": float(ecfg["ci_level"])}, read_rule(grid.get("proxy")))


def proxy_check(steer_dir: Path, paper_rows: pd.DataFrame, rule: dict) -> tuple[pd.DataFrame, dict]:
    """proxy.csv and the rule's outcome for an answers run that continued a score run (its ``from_run``):
    the S2 effects of the settings that run kept are recomputed from its shards, streamed, on the target papers
    of the answers run (the screens select on targets only), checked against the effects the score run kept
    (the same papers, proxy.check_same_papers), and set with their z within the cell against the generation
    deltas of the same papers."""
    ref, score_ref = runs.run_ref(steer_dir), load_from_run(steer_dir)
    if not score_ref:
        raise runs.UpstreamError(f"the proxy check needs a steer run that continued a score run (from_run); {ref} continued none")
    score_dir = upstream.check_upstream(score_ref, None)
    if run_mode(score_dir) != SCORE:
        raise runs.UpstreamError(f"the proxy check needs a score run; {score_ref} is of mode {run_mode(score_dir)!r}")
    rows = paper_rows[(paper_rows["run"] == ref) & (paper_rows["group"] == TARGET)]
    kept = load_kept_settings(score_dir)
    s2 = score_effects(score_dir, [S2_METRIC], paper_ids=set(rows["paper_id"]))
    table = proxy_table(ref, runs.run_ref(score_dir), rows, kept, s2)
    check_same_papers(table, kept)
    return table, proxy_outcome(table, rule)


def run_evaluate(steer_runs: list[str], label_run: str, split_tag: str = "v2", prereg: str | Path | None = None,
                 tag: str | None = None, run_dir: str | Path | None = None, grid: dict | None = None,
                 experiment: str | Path | None = None) -> Path:
    """The entry point of scripts/evaluate/run.py: the tables of every steer run in ``steer_runs`` (answers
    mode), with the labels of ``label_run`` and the split ``split_tag``; ``grid`` overrides base.yaml ->
    evaluate (STATS_KEYS) and may ask for the proxy check (``proxy``: its rule, every key written out);
    ``experiment`` = the experiment file the options came from (its keys are checked first). The upstream
    runs are checked before any table is computed."""
    check_experiment(experiment)
    cfg = load_config()
    ecfg, proxy_rule = stats_settings(grid)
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
    run_dir = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, model or "unknown-model", tag or "full")
    settings = {"step": STAGE, "steer_runs": [runs.run_ref(d) for d in steer_dirs], "label_run": runs.run_ref(label_dir),
                "split_tag": split_tag, "group_column": group_column, **ecfg, "prereg": str(prereg) if prereg else None,
                "proxy": proxy_rule}
    runs.check_settings(run_dir, settings)     # a finished run or other settings in the folder: refused before any table

    tables, partners, cells = [], {}, {}
    for ref, d in zip(steer_runs, steer_dirs):
        answers = load_answers(d)
        if answers.empty:
            raise runs.UpstreamError(f"steer run {ref} has no answers.jsonl (mode {ANSWERS!r} is needed)")
        grid = load_grid(d)
        partners.update(sign_partners(grid))
        cells.update(cells_of(grid))
        tables.append(paper_table(runs.run_ref(d), answers, grid, labels, parts, leaks, papers, ecfg["n_null_teams"],
                                  int(cfg["seed"]), blocks))
    paper_rows = pd.concat(tables, ignore_index=True)
    groups = pd.concat([group_table(paper_rows, v) for v in VARIANTS], ignore_index=True)
    bins = pd.concat([bin_table(paper_rows, v) for v in VARIANTS], ignore_index=True)
    tests = pd.concat([tests_table(paper_rows, v, ecfg["n_permutations"], ecfg["n_bootstrap"], int(cfg["seed"]), ecfg["ci_level"],
                                   partners, cells) for v in VARIANTS], ignore_index=True)
    tables = {"papers": paper_rows, "groups": groups, "bins": bins, "tests": tests}
    outcome = None
    if proxy_rule:
        tables["proxy"], outcome = proxy_check(steer_dirs[0], paper_rows, proxy_rule)
    write_run(run_dir, tables, settings, model, [runs.run_ref(label_dir), *settings["steer_runs"]], prereg, variant=ALL, proxy=outcome,
              experiment=experiment)
    print(f"[evaluate] {paper_rows['paper_id'].nunique()} papers, {len(tests)} tests" + (f"; proxy: {outcome['line']}" if outcome else "")
          + f" -> {run_dir}")
    return run_dir
