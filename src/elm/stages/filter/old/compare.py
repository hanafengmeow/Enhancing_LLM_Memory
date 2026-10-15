"""Comparing old-path filter runs (local, OpenRouter): one row per run with the group counts (a measure
run has no groups and is left out).

``compare_models`` (called by ``pipeline.compare_models``) prints the table; with a name it also saves
it as a run of this stage, data/runs/filter/<date>_compare-<name>/ (comparison.csv, run.json, README.md).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ....common import runs
from .groups import paper_groups
from ..results import COMPARISON_COLUMNS, COMPARISON_FILE, DOES_NOT_KNOW, KNOWS_AND_SAYS, KNOWS_BUT_CANT_SAY, STAGE, list_runs


def compare_runs(run_dirs: list[Path] | None = None) -> pd.DataFrame:
    """One row per run: how many papers fall in each group (for the model choice)."""
    rows = []
    for run in (run_dirs if run_dirs is not None else list_runs()):
        df = paper_groups(run)
        if df.empty:
            continue
        rows.append({
            "run": run.name,
            "n_papers": len(df),
            "mc_v1_both_right_%": 100 * df["mc_v1_all_correct"].mean(),
            "mc_v2_both_right_%": 100 * df["mc_v2_all_correct"].mean(),
            "mc_no_title_both_right_%": 100 * df["mc_no_title_all_correct"].mean(),
            "mc_collab_both_right_%": 100 * df["mc_collab_all_correct"].mean(),
            "open_perfect_%": 100 * df["perfect"].mean(),
            "mean_hr2": df["hr2"].mean(),
            "n_knows_but_cant_say": int((df["group"] == KNOWS_BUT_CANT_SAY).sum()),
            "n_kbcs_strict": int((df["group_strict"] == KNOWS_BUT_CANT_SAY).sum()),
            "n_knows_hard": int((df["knows_hard"] == True).sum()),  # noqa: E712
            "n_knows_and_says": int((df["group"] == KNOWS_AND_SAYS).sum()),
            "n_does_not_know": int((df["group"] == DOES_NOT_KNOW).sum()),
        })
    return pd.DataFrame(rows).set_index("run") if rows else pd.DataFrame()


def compare_models(name: str | None = None) -> pd.DataFrame:
    """Print one table comparing every filter run; with ``name``, save it as a comparison run."""
    run_dirs = list_runs()
    if not run_dirs:
        print("no filter runs found in data/runs/filter/")
        return pd.DataFrame()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    table = compare_runs(run_dirs)
    print(table.round(3).to_string())
    if name:
        out = save_comparison(table, run_dirs, name)
        print(f"saved -> {out}")
    return table


def save_comparison(table: pd.DataFrame, run_dirs: list[Path], name: str) -> Path:
    """Write the table as data/runs/filter/<date>_compare-<name>/ (comparison.csv, run.json, README.md)."""
    out = runs.new_compare_dir(STAGE, name)
    table.round(3).to_csv(out / COMPARISON_FILE)
    one_line = f"{len(table)} filter runs compared"
    card = runs.write_run_card(out, date=runs.today(), step=STAGE, model="compare", n_papers=None,
                               upstream_runs=[runs.run_ref(d) for d in run_dirs], status=runs.COMPLETE,
                               one_line_result=one_line)
    lines = [f"# Run `{card['run_id']}` -- comparison of filter runs", "",
             "Written by the code (`elm.stages.filter.old.compare`). The runs compared are listed in "
             "`run.json -> upstream_runs`.", "",
             "## Files", "", "| File | One row is |", "|------|------------|",
             f"| `{COMPARISON_FILE}` | one filter run |", "",
             f"### Columns of `{COMPARISON_FILE}`", "",
             "Explained in the Metrics table of `src/elm/stages/filter/README.md`: "
             + ", ".join(f"`{c}`" for c in COMPARISON_COLUMNS) + ".", "",
             "## Table", "", "```", table.round(3).to_string(), "```"]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
