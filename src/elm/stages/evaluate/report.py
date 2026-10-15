"""Writing an evaluate run: tests.csv, groups.csv, bins.csv, papers.csv, with a proxy check proxy.csv and
proxy_rule.json (strict JSON), run.json (with the sha256 of the pre-registration file and the setting it
names, and the proxy outcome; it also rebuilds data/INDEX.md) and README.md. The headline names the
pre-registered setting when the file names one that was tested, else the +v setting with the largest
Info effect on targets; -v is never tested as a setting (pipeline.tests_table), so it is never the headline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ...common import runs
from ..label.results import TARGET
from ..vectors.results import REAL
from .proxy import DELTA_NAMES, NO_SPREAD
from .results import (BASELINE_COMPARISON, BINS_FILE, GROUP_TABLE_FILE, PAPER_TABLE_FILE, PROXY_DELTAS, PROXY_FILE,
                      PROXY_RULE_FILE, STAGE, TESTS_FILE, load_prereg)

FILES = {"tests": TESTS_FILE, "groups": GROUP_TABLE_FILE, "bins": BINS_FILE, "papers": PAPER_TABLE_FILE, "proxy": PROXY_FILE}
README_METRICS = ("info", "truth", "f1", "hr2", "fa1", "m_chance", "n_names")
KEY_METRIC = "info"
PROXY_README_COLUMNS = ("setting_id", "kind", "band", "rank", "s2_effect", "s2_z_cell", "n_papers", *PROXY_DELTAS)


def prereg_entry(prereg: str | Path | None) -> dict:
    """``{"prereg": {"file", "sha256", "setting_id"}}`` when a pre-registration file is named (it must
    exist and hold no TODO, results.load_prereg), else {}."""
    return {"prereg": load_prereg(prereg)} if prereg else {}


def headline_row(main: pd.DataFrame, prereg: dict | None):
    """The row of the target-group Info test the headline is about, taken from the LAST steer run named in
    the config (the held-out test run when tune and test are evaluated together): the pre-registered setting
    when it was tested there, else the setting with the largest effect; None without rows."""
    if not len(main):
        return None
    if "run" in main.columns:
        main = main[main["run"] == main["run"].drop_duplicates().iloc[-1]]
    wanted = (prereg or {}).get("setting_id")
    named = main[main["setting_id"] == wanted] if wanted else main.iloc[:0]
    return named.iloc[0] if len(named) else main.sort_values("statistic", ascending=False).iloc[0]


def proxy_sentences(proxy: dict) -> list[str]:
    """The proxy check in words: the correlations on both rankings (z within the cell decides, the raw S2 effect
    is reported next to it), the top condition, the rule and the selector it gives."""
    r = proxy["rule"]
    name = DELTA_NAMES.get(r["delta"], r["delta"])

    def pairs(corr: dict) -> str:
        return ", ".join(f"{DELTA_NAMES.get(d, d)} {'n/a' if c is None else f'{c:.2f}'}" for d, c in corr.items())
    sel = proxy["selector"]
    why = (f" (reason: {NO_SPREAD}, the range of {name} over the settings is {proxy['spread']:.3g}: no setting changed generation)"
           if proxy.get("reason") == NO_SPREAD else "")
    return [f"Spearman between S2 and each delta over {proxy['n_settings']} settings ({proxy['n_real']} real): ranked by z within "
            f"the cell, as the screens rank (this decides): {pairs(proxy['spearman_z'])}; ranked by the raw S2 effect (reported): "
            f"{pairs(proxy['spearman_effect'])}.",
            proxy["line"] + ".",
            f"Rule (pre-registered, on the z ranking): correlation with {name} >= {r['min_correlation']} and the top condition (real "
            f"settings only) -> the screens select on S2. Outcome: S2 {'is' if proxy['s2_is_selector'] else 'is not'} the "
            f"selector{why}; the screens select on mode {sel['mode']}, metric {sel['metric']}."]


def write_run(run_dir: str | Path, tables: dict[str, pd.DataFrame], settings: dict, model: str, upstream: list[str],
              prereg: str | Path | None, variant: str, proxy: dict | None = None, experiment: str | Path | None = None) -> dict:
    """The tables given (the four of every run; ``proxy`` with the check), proxy_rule.json, the run card
    (status complete; the proxy outcome and the experiment file with its sha256 in it) and README.md.
    Returns the card."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    entry = prereg_entry(prereg)
    for key, name in FILES.items():
        if key in tables:
            tables[key].to_csv(run_dir / name, index=False, float_format="%.6g")
    if proxy:
        (run_dir / PROXY_RULE_FILE).write_text(json.dumps(proxy, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tests, groups = tables["tests"], tables["groups"]
    main = tests[(tests["comparison"] == BASELINE_COMPARISON) & (tests["group"] == TARGET) & (tests["variant"] == variant)
                 & (tests["metric"] == KEY_METRIC)]
    n_papers = int(tables["papers"]["paper_id"].nunique())
    best = headline_row(main, entry.get("prereg"))
    if best is not None:
        which = "the pre-registered setting" if best["setting_id"] == (entry.get("prereg") or {}).get("setting_id") else "the best +v setting"
        one_line = (f"{n_papers} papers; {best['setting_id']} ({which}) on targets: {KEY_METRIC} {best['statistic']:+.3f} vs baseline "
                    f"(p {best['p']:.3g}, CI [{best['ci_low']:+.3f}, {best['ci_high']:+.3f}], rank {int(best['rank'])} of "
                    f"{int(best['n_controls'])} controls of its cell {best['cell']}, helped {best['share_helped']:.0%}, hurt {best['share_hurt']:.0%})")
        sentences = [f"{len(tests)} tests over {n_papers} papers of {len(settings['steer_runs'])} steer run(s), variants all and no_leak.",
                     f"On the target group, {which} {best['setting_id']} changes {KEY_METRIC} by {best['statistic']:+.4f} against the baseline "
                     f"(permutation p {best['p']:.3g}; {best['share_helped']:.0%} of papers helped, {best['share_hurt']:.0%} hurt).",
                     f"Its effect ranks {int(best['rank'])} among the {int(best['n_controls'])} controls of its cell {best['cell']} (0 = beats them all); "
                     "the other metrics, groups, bins and the leakage variant are in the tables."]
    else:
        one_line = f"{n_papers} papers; no real setting on the target group"
        sentences = [f"{len(tests)} tests over {n_papers} papers; no real setting was found on the target group."]
    if proxy:
        one_line += f"; proxy: {proxy['line']}; S2 {'is' if proxy['s2_is_selector'] else 'is not'} the selector"
        sentences += proxy_sentences(proxy)
    card = runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=model, settings=settings, upstream_runs=upstream,
                               n_papers=n_papers, status=runs.COMPLETE, one_line_result=one_line, result_sentences=sentences,
                               **entry, **({"proxy": proxy} if proxy else {}), **runs.experiment_entry(experiment))
    _write_readme(run_dir, card, groups, main, variant, tables.get("proxy"), proxy)
    return card


def _write_readme(run_dir: Path, card: dict, groups: pd.DataFrame, main: pd.DataFrame, variant: str,
                  proxy_table: pd.DataFrame | None, proxy: dict | None) -> None:
    g = groups[(groups["variant"] == variant) & (~groups["group"].str.contains(":", na=False))]
    g = g[g["kind"].isin([REAL, BASELINE_COMPARISON])] if len(g) else g
    cols = ["run", "setting_id", "group", "n", *README_METRICS]
    lines = [f"# Run `{card['run_id']}` -- Step 4: evaluation", "",
             "Written by the code (`elm.stages.evaluate.report`). Settings, upstream runs and the pre-registration file's",
             "sha256 are in `run.json`. Every file and column is defined in `src/elm/stages/evaluate/README.md`.", "",
             "## Result in 3 sentences", ""] + [f"{i}. {s}" for i, s in enumerate(card.get("result_sentences", []), 1)] + ["",
             f"## Metric means per condition and group (variant `{variant}`, real settings and the baseline)", "", "```",
             g[cols].round(3).to_string(index=False) if len(g) else "(nothing)", "```", "",
             f"## Tests on the target group against the baseline (`{KEY_METRIC}`; rank among the controls of the setting's own cell)", "", "```",
             main[["run", "setting_id", "cell", "n", "statistic", "p", "ci_low", "ci_high", "rank", "n_controls", "share_helped", "share_hurt"]]
             .round(4).to_string(index=False) if len(main) else "(nothing)", "```", ""]
    if proxy is not None and proxy_table is not None:
        lines += ["## Proxy check (does the fast score S2 rank settings the way full generation does?)", "", "```",
                  proxy_table[list(PROXY_README_COLUMNS)].round(4).to_string(index=False) if len(proxy_table) else "(nothing)", "```", "",
                  *proxy_sentences(proxy), ""]
    (run_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
