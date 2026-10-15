"""Label (CPU, plan v3 step 2): the rules of plan_v3.md 1.3-1.5 applied to one filter run (open answers
and the team multiple choice) and, when given, one gap run (candidate log p for the margins).

Output: data/runs/label/<date>_<model>_<tag>/ with paper_labels.csv (one row per paper: recall level,
multiple-choice outcome, margins, group, each label under the plain and under the tightened rule; for
the papers with the second draw of the false lists, the outcome under it and the agreement columns),
bin_table.csv, rules.yaml, run.json (with the ``checks`` block: floor, known-positive, letter mass,
incomplete, second draw; and ``checks_passed``) and README.md. The model is the filter run's. A
finished run is never rewritten: new rules get a new tag (data.md).
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from ...authorship.papers import PAPERS_FILE
from ...common import runs, upstream
from ...common.config import prepared_dir
from ..prepare.results import KIND_COAUTHOR, KIND_TEAM_B
from .coauthor import coauthor_summary
from .margins import NO_MARGINS, paper_margins
from .report import checks_passed, write_report
from .results import (
    CANDIDATE_LOGP_FILE, LABEL_COLUMNS, LABELS_FILE, STAGE, load_candidate_logp,
    load_mc_rows, load_open_rows,
)
from .rules import apply_rules, load_rules, mc_team_summary, recall_level, second_draw_summary

PAPER_COLUMNS = ("paper_id", "citation_bin", "field")
OPEN_COLUMNS = ("m", "h", "u", "hr2", "fa1")


def load_papers() -> pd.DataFrame:
    """paper_id, citation_bin and field of every paper (data/prepared/papers_9108.csv)."""
    return pd.read_csv(prepared_dir() / PAPERS_FILE, dtype={"paper_id": str})[list(PAPER_COLUMNS)]


def first_is_any_true(open_row: dict):
    """1 if the first name the model wrote matches any true author. Read from the row when the filter
    run stored it; else from ``names`` (the parsed answer) and ``hallucinated`` (the names that matched
    no true author); NaN when neither is there."""
    v = open_row.get("first_is_any_true")
    if v is not None and not (isinstance(v, float) and math.isnan(v)):
        return int(v)
    names, wrong = open_row.get("names"), open_row.get("hallucinated")
    if isinstance(names, list) and isinstance(wrong, list):
        return int(len(names) > 0 and names[0] not in wrong)
    return math.nan


def build_labels(open_rows: pd.DataFrame, mc_rows: pd.DataFrame, papers: pd.DataFrame,
                 candidates: dict[str, list[dict]] | None, rules: dict,
                 mc_rows_b: pd.DataFrame | None = None, mc_rows_c: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """One row per paper that has an open answer, with the recall level, the multiple-choice summary
    of its team orders (a paper without exactly 4 distinct orders -- none at all included -- is
    ``incomplete`` and excluded), the margins (NaN without a gap run), the outcome and group under
    both rules, and, from ``mc_rows_b`` (the team_b orders of the sampled papers), the outcome under
    the second draw and the agreement columns (NaN for the other papers), and, from ``mc_rows_c`` (the
    coauthor orders), the coauthor outcome and the knows_full_list mark (coauthor.py). Returns the table and the
    ``checks`` block (see ``rules.apply_rules``)."""
    opens = {r["paper_id"]: r for r in open_rows.to_dict("records")} if len(open_rows) else {}
    mc = {pid: g.to_dict("records") for pid, g in mc_rows.groupby("paper_id")} if len(mc_rows) else {}
    mc_b = ({pid: g.to_dict("records") for pid, g in mc_rows_b.groupby("paper_id")}
            if mc_rows_b is not None and len(mc_rows_b) else {})
    mc_c = ({pid: g.to_dict("records") for pid, g in mc_rows_c.groupby("paper_id")}
            if mc_rows_c is not None and len(mc_rows_c) else {})
    rows = []
    for p in papers.to_dict("records"):
        pid = p["paper_id"]
        if pid not in opens:
            continue
        o = opens[pid]
        rec = {**{k: p[k] for k in PAPER_COLUMNS},
               "recall_level": recall_level(o.get("m"), o.get("hr2"), rules["recall_failure_threshold"]),
               **{k: o.get(k, math.nan) for k in OPEN_COLUMNS}, "first_is_any_true": first_is_any_true(o)}
        rec.update(mc_team_summary(mc.get(pid, []), rules["letter_mass_min"]))
        rec.update(paper_margins(candidates.get(pid, [])) if candidates is not None else NO_MARGINS)
        rec.update(second_draw_summary(mc_b.get(pid, []), rules["letter_mass_min"]))
        rec.update(coauthor_summary(mc_c.get(pid, []), rules["letter_mass_min"]))
        rows.append(rec)
    if not rows:
        raise ValueError("no paper has an open answer in the filter run")
    return apply_rules(pd.DataFrame(rows), rules)


def check_gap_filter_run(gap_dir: Path, filter_dir: Path) -> None:
    """Refuse a gap run whose recorded filter run (run.json -> settings.filter_run, the run whose own first
    names it scored) is not ``filter_dir``, or that records none: its ``own_margin`` would mix the first
    names of one filter run with the open answers and multiple choice of another."""
    recorded = ((runs.read_run_card(gap_dir) or {}).get("settings") or {}).get("filter_run")
    if not recorded:
        raise runs.UpstreamError(f"gap run {runs.run_ref(gap_dir)} records no filter run (run.json -> settings.filter_run): "
                                 f"it cannot be shown to come from {runs.run_ref(filter_dir)}")
    if runs.run_ref(runs.resolve_run(recorded)) != runs.run_ref(filter_dir):
        raise runs.UpstreamError(f"gap run {runs.run_ref(gap_dir)} scored the own first names of filter run {recorded}, "
                                 f"this label run reads filter run {runs.run_ref(filter_dir)}: own_margin would mix two runs")


def gap_coverage(df: pd.DataFrame, candidates: dict[str, list[dict]] | None) -> dict | None:
    """How many labelled papers (the filter run's papers with an open answer) have candidate rows in the
    gap run (``run.json -> checks.gap_coverage``); the others get empty margins. None without a gap run."""
    if candidates is None:
        return None
    n = len(df)
    covered = int(df["paper_id"].isin(set(candidates)).sum())
    return {"n_papers": n, "n_with_candidates": covered, "n_without_candidates": n - covered,
            "share": covered / n if n else None}


def make(filter_run: str | Path, gap_run: str | Path | None = None, tag: str | None = None,
         out_dir: str | Path | None = None, papers: pd.DataFrame | None = None, rules: dict | None = None) -> Path:
    """The entry point of scripts/label/make.py. The upstream runs are checked first (exist, complete;
    the gap run made with the filter run's model and from the same filter run, ``check_gap_filter_run``).
    A gap run that covers none of the labelled papers stops the run; the coverage is recorded in
    ``checks.gap_coverage``. ``papers`` and ``rules`` default to the prepared papers and base.yaml -> label.
    Returns the run folder."""
    filter_dir = upstream.check_upstream(filter_run, None)
    model = str(runs.read_run_card(filter_dir).get("model") or "")
    gap_dir = upstream.check_upstream(gap_run, model or None) if gap_run else None
    if gap_dir is not None:
        check_gap_filter_run(gap_dir, filter_dir)
    rules = rules or load_rules()
    papers = load_papers() if papers is None else papers
    run_dir = Path(out_dir) if out_dir else runs.new_run_dir(STAGE, model or "unknown-model", tag or "full")
    card = runs.read_run_card(run_dir)
    if card and card.get("status") == "complete":
        raise runs.RunConfigError(f"{run_dir} holds a finished run; a run is never rewritten: use a new --tag")

    candidates = load_candidate_logp(gap_dir) if gap_dir else None
    if gap_dir is not None and not candidates:      # a missing file would silently give NaN margins for every paper
        raise runs.UpstreamError(f"gap run {gap_run} has no candidate rows ({gap_dir / CANDIDATE_LOGP_FILE} is missing "
                                 "or empty); if it was too big for git, copy it from the cluster's clone (docs/cluster.md e)")
    df, checks = build_labels(load_open_rows(filter_dir), load_mc_rows(filter_dir), papers, candidates, rules,
                              mc_rows_b=load_mc_rows(filter_dir, kind=KIND_TEAM_B),
                              mc_rows_c=load_mc_rows(filter_dir, kind=KIND_COAUTHOR))
    coverage = gap_coverage(df, candidates)
    if coverage is not None:
        if coverage["n_with_candidates"] == 0:
            raise runs.UpstreamError(f"gap run {gap_run} has candidate rows for none of the {coverage['n_papers']} labelled papers "
                                     "of the filter run: every margin would be empty")
        if coverage["n_without_candidates"]:
            print(f"[label] WARNING: {coverage['n_without_candidates']} of {coverage['n_papers']} papers have no candidate rows "
                  "in the gap run: their margins stay empty")
    checks["gap_coverage"] = coverage
    run_dir.mkdir(parents=True, exist_ok=True)
    df[list(LABEL_COLUMNS)].to_csv(run_dir / LABELS_FILE, index=False)
    upstream_refs = [runs.run_ref(filter_dir)] + ([runs.run_ref(gap_dir)] if gap_dir else [])
    settings = {"step": STAGE, "filter_run": upstream_refs[0], "gap_run": upstream_refs[1] if gap_dir else None, "rules": rules}
    write_report(run_dir, df, checks, rules, model=model, upstream_runs=upstream_refs, settings=settings)
    print(f"[label] {len(df)} papers -> {run_dir}; checks_passed = {checks_passed(checks)}")
    return run_dir
