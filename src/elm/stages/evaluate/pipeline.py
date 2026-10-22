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
intervals bootstrapped over author blocks, with its rank among the controls of its own cell (tests.csv), and
its effect on the known papers minus its effect on the unknown papers, overall, matched within citation bins and
per bin (known_minus_unknown.csv); the per-bin means with their bootstrap intervals, the controls of each +v setting's
cell as a condition of their own (bin_intervals.csv, intervals.py; report.py draws the curves into figures/), and the
papers each condition rescues and loses, the rescued by match level (rescues.csv, rescues.py). run.json says which
groups the pooled result (group ``all``) holds and how many of the label run's notsure papers it lacks (``pooled``).
With ``proxy`` in the grid, the one steer run must have continued a score run: proxy.csv and
proxy_rule.json hold the proxy check.

Refusals before any table (code.md, data.md): the experiment file's keys at every level
(``check_experiment``); a pre-registration file with a TODO left (common/prereg.load_prereg); a steer run of
another split or label run (``check_same_split``: the split's name and the sha256 of its split.csv in the
run's run.json); and the test rule (``test_headline``; docs/experiment_design.md step 7, user 2026-10-22): a steer
run that steered papers of the split's test part answered exactly one real +v setting, and its headline is that
setting, never the largest effect (that would be selection on test); a pre-registration file, when one is named,
must be filled and name that setting, and its sha256 and setting id go into run.json. Output:
data/runs/evaluate/<date>_<model>_<tag>/.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...authorship.papers import load_candidate_papers
from ...common import runs, upstream
from ...common.config import ConfigError, check_experiment as check_experiment_file, check_keys, load_config
from ...common.files import sha256_file
from ...common.prereg import load_prereg
from ..label.results import GROUP_COLUMN, KNOWN, NOTSURE, load_labels
from ..split.results import TEST, require_split, split_file
from ..steer.results import (ANSWERS, SCORE, eligible_ids, load_answers, load_from_run, load_grid, load_kept_settings,
                             load_vectors_runs, run_mode, score_effects)
from ..vectors.results import REAL, load_build_text_papers
from .intervals import bin_intervals_table
from .proxy import S2_METRIC, check_same_papers, proxy_outcome, proxy_table, read_rule
from .report import write_run
from .rescues import rescues_table
from .results import ALL, STAGE, VARIANTS
from .tables import (bin_table, cells_of, controls_of, difference_table, group_table, leaking_papers, paper_table,
                     pooled_summary, sign_partners, split_labels, tests_table)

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
    exp = check_experiment_file(experiment, STAGE, {None: TOP_KEYS, "grid": GRID_KEYS})
    if exp:
        read_rule((exp.get("grid") or {}).get("proxy"), f"grid.proxy of {experiment}")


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


def check_same_split(run_dirs: list[Path], split_tag: str, split_sha256: str, label_dir: Path) -> None:
    """Every steer run read (the runs named, and the score run a proxy answers run continued) was made on the split
    named: its run.json records that split's name (settings.split_tag) and the sha256 of its split.csv
    (settings.split_sha256), which must equal the file's now; and on the label run named, when it records one
    (otherwise it is the split's, checked against the split card). Refused otherwise (UpstreamError: data.md, the
    upstream runs agree with each other), since another split's parts and groups would describe other papers."""
    label_ref = runs.run_ref(label_dir)
    for d in run_dirs:
        card = runs.read_run_card(d) or {}
        s, ref = card.get("settings") or {}, runs.run_ref(d)
        name = s.get("split_tag") or card.get("split_name")
        if name != split_tag:
            raise runs.UpstreamError(f"steer run {ref} was made on split {name!r}, not {split_tag!r}: its papers' parts and groups "
                                     "are another split's")
        if upstream.split_sha256_of(d) != split_sha256:
            raise runs.UpstreamError(f"steer run {ref} records split {split_tag!r} with sha256 {str(upstream.split_sha256_of(d))[:12]}, but its "
                                     f"split.csv now has {split_sha256[:12]}: the run read another split file")
        label = s.get("label_run")
        if label and runs.run_ref(runs.resolve_run(label)) != label_ref:
            raise runs.UpstreamError(f"steer run {ref} was made from label run {label}, not {label_ref}")


def score_run_of(steer_dir: Path) -> Path:
    """The score run a proxy answers run continued (its ``from_run``), checked: it exists, is complete and is of
    mode score."""
    ref, score_ref = runs.run_ref(steer_dir), load_from_run(steer_dir)
    if not score_ref:
        raise runs.UpstreamError(f"the proxy check needs a steer run that continued a score run (from_run); {ref} continued none")
    score_dir = upstream.check_upstream(score_ref, None)
    if run_mode(score_dir) != SCORE:
        raise runs.UpstreamError(f"the proxy check needs a score run; {score_ref} is of mode {run_mode(score_dir)!r}")
    return score_dir


def tested_settings(answers: pd.DataFrame, grid: list[dict]) -> set[str]:
    """The real +v settings a steer run answered (the settings tests.csv tests)."""
    return eligible_ids(grid) & set(answers["setting_id"])


def test_headline(prereg: str | Path | None, test_runs: dict[str, set[str]]) -> tuple[dict | None, str | None]:
    """The pre-registration entry the run reports ({"file", "sha256", "setting_id"}, common/prereg.load_prereg, or None
    without a file) and the headline setting of the test run (None without one), after the test rule (docs/
    experiment_design.md step 7, user 2026-10-22; code.md: a research rule a run could break is a refusal in code).
    ``test_runs`` = {reference of a steer run that steered papers of the split's test part: the real +v settings it
    answered}. With such a run: at most one per evaluation; its headline is the one real +v setting it answered (a
    run that answered several is refused: picking one on test would be selection on test), or, when a file is named,
    the setting the filled file names, which the run must have answered. Without one (the tune evaluation) the file
    is optional and the headline is the file's setting if any. ConfigError otherwise."""
    if not test_runs:
        entry = load_prereg(prereg) if prereg else None
        return entry, (entry or {}).get("setting_id")
    if len(test_runs) > 1:
        raise ConfigError(f"{len(test_runs)} steer runs steered test papers ({', '.join(sorted(test_runs))}): an evaluation reads "
                          "one test run")
    (ref, tested), = test_runs.items()
    if not prereg:
        if len(tested) != 1:
            raise ConfigError(f"test run {ref} answered {len(tested)} real +v settings ({sorted(tested) or 'none'}): a test run holds "
                              "exactly one, its headline (docs/experiment_design.md step 7); picking one here would be selection on test")
        return None, next(iter(tested))
    entry = load_prereg(prereg, require_setting=True)
    if entry["setting_id"] not in tested:
        raise ConfigError(f"{entry['file']} names setting {entry['setting_id']!r}, which test run {ref} did not answer as a real +v "
                          f"setting (it answered {sorted(tested) or 'none'}): the test confirms the pre-registered setting, no other")
    if tested - {entry["setting_id"]}:
        print(f"[evaluate] WARNING: test run {ref} also holds the real +v settings {sorted(tested - {entry['setting_id']})}; "
              f"the headline is the pre-registered {entry['setting_id']} only")
    return entry, entry["setting_id"]


def proxy_check(steer_dir: Path, score_dir: Path, paper_rows: pd.DataFrame, rule: dict) -> tuple[pd.DataFrame, dict]:
    """proxy.csv and the rule's outcome for an answers run that continued the score run ``score_dir``: the S2 effects
    of the settings that run kept are recomputed from its shards, streamed, on the known papers of the answers run
    (the screens select on the known papers only), checked against the effects the score run kept (the same papers,
    proxy.check_same_papers), and set with their z within the cell against the generation deltas of the same papers."""
    ref = runs.run_ref(steer_dir)
    rows = paper_rows[(paper_rows["run"] == ref) & (paper_rows["group"] == KNOWN)]
    kept = load_kept_settings(score_dir)
    s2 = score_effects(score_dir, [S2_METRIC], paper_ids=set(rows["paper_id"]))
    table = proxy_table(ref, runs.run_ref(score_dir), rows, kept, s2)
    check_same_papers(table, kept)
    return table, proxy_outcome(table, rule)


def run_evaluate(steer_runs: list[str], label_run: str, split_tag: str | None = None, prereg: str | Path | None = None,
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
    score_dir = score_run_of(steer_dirs[0]) if proxy_rule else None
    split_df, split_card = require_split(split_tag)
    split_label = (split_card or {}).get("label_run")
    if split_label and runs.run_ref(runs.resolve_run(split_label)) != runs.run_ref(label_dir):
        raise runs.UpstreamError(f"split {split_tag!r} was made from label run {split_label}, not {runs.run_ref(label_dir)}: "
                                 "the groups would describe other papers than the ones steered")
    check_same_split([*steer_dirs, *([score_dir] if score_dir else [])], split_tag, sha256_file(split_file(split_tag)), label_dir)
    parts = dict(zip(split_df["paper_id"], split_df["part"]))
    inputs = []
    for ref, d in zip(steer_runs, steer_dirs):
        answers = load_answers(d)
        if answers.empty:
            raise runs.UpstreamError(f"steer run {ref} has no answers.jsonl (mode {ANSWERS!r} is needed)")
        inputs.append((runs.run_ref(d), answers, load_grid(d)))
    test_runs = {ref: tested_settings(answers, grid) for ref, answers, grid in inputs
                 if any(parts.get(pid) == TEST for pid in answers["paper_id"])}
    entry, headline = test_headline(prereg, test_runs)
    test_run = next(iter(test_runs), None)
    group_column = (split_card or {}).get("group_column") or GROUP_COLUMN
    label_rows = load_labels(label_dir)
    labels = split_labels(label_rows, split_df, group_column)
    notsure = set(label_rows.loc[label_rows[group_column] == NOTSURE, "paper_id"])
    papers = {p["paper_id"]: p for p in load_candidate_papers()}
    blocks = dict(zip(split_df["paper_id"], split_df["block_id"])) if "block_id" in split_df.columns else {}
    text_papers = {p for ref, _, _ in inputs for vr in load_vectors_runs(ref) for p in load_build_text_papers(vr)}
    authors = {pid: p["authors"] for pid, p in papers.items()}
    leaks = leaking_papers(split_df, authors, text_papers)
    model = str(runs.read_run_card(steer_dirs[0]).get("model") or runs.read_run_card(label_dir).get("model") or "")
    run_dir = Path(run_dir) if run_dir else runs.new_run_dir(STAGE, model or "unknown-model", tag or "full")
    settings = {"step": STAGE, "steer_runs": [ref for ref, _, _ in inputs], "label_run": runs.run_ref(label_dir),
                "split_tag": split_tag, "group_column": group_column, **ecfg, "prereg": str(prereg) if prereg else None,
                "test_run": test_run, "proxy": proxy_rule}
    runs.check_settings(run_dir, settings)     # a finished run or other settings in the folder: refused before any table

    tables, partners, cells, own = [], {}, {}, {}
    for ref, answers, grid in inputs:
        partners.update(sign_partners(grid))
        cells.update(cells_of(grid))
        own.update(controls_of(grid))
        tables.append(paper_table(ref, answers, grid, labels, parts, leaks, papers, ecfg["n_null_teams"], int(cfg["seed"]), blocks))
    paper_rows = pd.concat(tables, ignore_index=True)
    groups = pd.concat([group_table(paper_rows, v) for v in VARIANTS], ignore_index=True)
    bins = pd.concat([bin_table(paper_rows, v) for v in VARIANTS], ignore_index=True)
    tests = pd.concat([tests_table(paper_rows, v, ecfg["n_permutations"], ecfg["n_bootstrap"], int(cfg["seed"]), ecfg["ci_level"],
                                   partners, cells, own) for v in VARIANTS], ignore_index=True)
    differences = pd.concat([difference_table(paper_rows, v, ecfg["n_bootstrap"], int(cfg["seed"]), ecfg["ci_level"], cells)
                             for v in VARIANTS], ignore_index=True)
    intervals = pd.concat([bin_intervals_table(paper_rows, v, ecfg["n_bootstrap"], int(cfg["seed"]), ecfg["ci_level"], cells, own)
                           for v in VARIANTS], ignore_index=True)
    rescues = pd.concat([rescues_table(paper_rows, {ref: a for ref, a, _ in inputs}, authors, v) for v in VARIANTS], ignore_index=True)
    tables = {"papers": paper_rows, "groups": groups, "bins": bins, "tests": tests, "differences": differences,
              "bin_intervals": intervals, "rescues": rescues}
    outcome = None
    if proxy_rule:
        tables["proxy"], outcome = proxy_check(steer_dirs[0], score_dir, paper_rows, proxy_rule)
    upstream_refs = [runs.run_ref(label_dir), *settings["steer_runs"], *([runs.run_ref(score_dir)] if score_dir else [])]
    write_run(run_dir, tables, settings, model, upstream_refs, entry, variant=ALL, proxy=outcome, experiment=experiment,
              test_run=test_run, pooled=pooled_summary(paper_rows, notsure), headline=headline)
    print(f"[evaluate] {paper_rows['paper_id'].nunique()} papers, {len(tests)} tests" + (f"; proxy: {outcome['line']}" if outcome else "")
          + f" -> {run_dir}")
    return run_dir
