"""Writing an evaluate run: tests.csv, groups.csv, bins.csv, papers.csv, run.json (with the sha256 of the
pre-registration file; it also rebuilds data/INDEX.md) and README.md."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...common import runs
from ..label.results import TARGET
from ..vectors.results import REAL
from .results import BASELINE_COMPARISON, BINS_FILE, GROUPS_FILE, PAPERS_FILE, TESTS_FILE

FILES = {"tests": TESTS_FILE, "groups": GROUPS_FILE, "bins": BINS_FILE, "papers": PAPERS_FILE}
README_METRICS = ("info", "truth", "f1", "hr2", "fa1", "m_chance", "n_names")
KEY_METRIC = "info"


def prereg_entry(prereg: str | Path | None) -> dict:
    """``{"prereg": {"file", "sha256"}}`` when a pre-registration file is named (it must exist), else {}."""
    if not prereg:
        return {}
    p = Path(prereg)
    p = p if p.is_absolute() or p.exists() else runs.ROOT / p
    if not p.exists():
        raise runs.UpstreamError(f"the pre-registration file {prereg} does not exist")
    return {"prereg": runs.file_entry(p)}


def write_run(run_dir: str | Path, tables: dict[str, pd.DataFrame], settings: dict, model: str, upstream: list[str],
              prereg: str | Path | None, variant: str) -> dict:
    """The four tables, the run card (status complete) and README.md. Returns the card."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for key, name in FILES.items():
        tables[key].to_csv(run_dir / name, index=False, float_format="%.6g")
    tests, groups = tables["tests"], tables["groups"]
    main = tests[(tests["comparison"] == BASELINE_COMPARISON) & (tests["group"] == TARGET) & (tests["variant"] == variant)
                 & (tests["metric"] == KEY_METRIC)]
    n_papers = int(tables["papers"]["paper_id"].nunique())
    if len(main):
        best = main.sort_values("statistic", ascending=False).iloc[0]
        one_line = (f"{n_papers} papers; {best['setting_id']} on targets: {KEY_METRIC} {best['statistic']:+.3f} vs baseline "
                    f"(p {best['p']:.3g}, CI [{best['ci_low']:+.3f}, {best['ci_high']:+.3f}], rank {int(best['rank'])} of "
                    f"{int(best['n_controls'])} controls, helped {best['share_helped']:.0%}, hurt {best['share_hurt']:.0%})")
        sentences = [f"{len(tests)} tests over {n_papers} papers of {len(settings['steer_runs'])} steer run(s), variants all and no_leak.",
                     f"On the target group, setting {best['setting_id']} changes {KEY_METRIC} by {best['statistic']:+.4f} against the baseline "
                     f"(permutation p {best['p']:.3g}; {best['share_helped']:.0%} of papers helped, {best['share_hurt']:.0%} hurt).",
                     f"Its effect ranks {int(best['rank'])} among {int(best['n_controls'])} controls (0 = beats them all); "
                     "the other metrics, groups, bins and the leakage variant are in the tables."]
    else:
        one_line = f"{n_papers} papers; no real setting on the target group"
        sentences = [f"{len(tests)} tests over {n_papers} papers; no real setting was found on the target group."]
    card = runs.write_run_card(run_dir, date=runs.today(), step="evaluate", model=model, settings=settings, upstream_runs=upstream,
                               n_papers=n_papers, status="complete", one_line_result=one_line, result_sentences=sentences,
                               **prereg_entry(prereg))
    _write_readme(run_dir, card, groups, main, variant)
    return card


def _write_readme(run_dir: Path, card: dict, groups: pd.DataFrame, main: pd.DataFrame, variant: str) -> None:
    g = groups[(groups["variant"] == variant) & (~groups["group"].str.contains(":", na=False))]
    g = g[g["kind"].isin([REAL, BASELINE_COMPARISON])] if len(g) else g
    cols = ["run", "setting_id", "group", "n", *README_METRICS]
    lines = [f"# Run `{card['run_id']}` -- Step 4: evaluation", "",
             "Written by the code (`elm.stages.evaluate.report`). Settings, upstream runs and the pre-registration file's",
             "sha256 are in `run.json`. Every file and column is defined in `src/elm/stages/evaluate/README.md`.", "",
             "## Result in 3 sentences", ""] + [f"{i}. {s}" for i, s in enumerate(card.get("result_sentences", []), 1)] + ["",
             f"## Metric means per condition and group (variant `{variant}`, real settings and the baseline)", "", "```",
             g[cols].round(3).to_string(index=False) if len(g) else "(nothing)", "```", "",
             f"## Tests on the target group against the baseline (`{KEY_METRIC}`)", "", "```",
             main[["run", "setting_id", "n", "statistic", "p", "ci_low", "ci_high", "rank", "n_controls", "share_helped", "share_hurt"]]
             .round(4).to_string(index=False) if len(main) else "(nothing)", "```", ""]
    (run_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
