"""Writing an evaluate run: tests.csv, groups.csv, bins.csv, papers.csv, with a proxy check proxy.csv and
proxy_rule.json, run.json (with the sha256 of the pre-registration file and the proxy outcome; it also
rebuilds data/INDEX.md) and README.md."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ...common import runs
from ..label.results import TARGET
from ..vectors.results import REAL
from .proxy import DELTA_NAMES
from .results import (BASELINE_COMPARISON, BINS_FILE, GROUPS_FILE, PAPERS_FILE, PROXY_DELTAS, PROXY_FILE, PROXY_RULE_FILE,
                      TESTS_FILE)

FILES = {"tests": TESTS_FILE, "groups": GROUPS_FILE, "bins": BINS_FILE, "papers": PAPERS_FILE, "proxy": PROXY_FILE}
README_METRICS = ("info", "truth", "f1", "hr2", "fa1", "m_chance", "n_names")
KEY_METRIC = "info"
PROXY_README_COLUMNS = ("setting_id", "kind", "band", "rank", "s2_effect", "n_papers", *PROXY_DELTAS)


def prereg_entry(prereg: str | Path | None) -> dict:
    """``{"prereg": {"file", "sha256"}}`` when a pre-registration file is named (it must exist), else {}."""
    if not prereg:
        return {}
    p = Path(prereg)
    p = p if p.is_absolute() or p.exists() else runs.ROOT / p
    if not p.exists():
        raise runs.UpstreamError(f"the pre-registration file {prereg} does not exist")
    return {"prereg": runs.file_entry(p)}


def proxy_sentences(proxy: dict) -> list[str]:
    """The proxy check in words: the correlations, the top condition, the rule and the selector it gives."""
    r, corr = proxy["rule"], proxy["spearman"]
    name = DELTA_NAMES.get(r["delta"], r["delta"])
    pairs = ", ".join(f"{DELTA_NAMES.get(d, d)} {c:.2f}" for d, c in corr.items())
    sel = proxy["selector"]
    return [f"Spearman between the S2 effect and each delta over {proxy['n_settings']} settings: {pairs}.",
            proxy["line"] + ".",
            f"Rule (pre-registered): correlation with {name} >= {r['min_correlation']} and the top condition -> the screens select on S2. "
            f"Outcome: S2 {'is' if proxy['s2_is_selector'] else 'is not'} the selector; the screens select on mode {sel['mode']}, metric {sel['metric']}."]


def write_run(run_dir: str | Path, tables: dict[str, pd.DataFrame], settings: dict, model: str, upstream: list[str],
              prereg: str | Path | None, variant: str, proxy: dict | None = None) -> dict:
    """The tables given (the four of every run; ``proxy`` with the check), proxy_rule.json, the run card
    (status complete; the proxy outcome in it) and README.md. Returns the card."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for key, name in FILES.items():
        if key in tables:
            tables[key].to_csv(run_dir / name, index=False, float_format="%.6g")
    if proxy:
        (run_dir / PROXY_RULE_FILE).write_text(json.dumps(proxy, indent=2) + "\n", encoding="utf-8")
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
    if proxy:
        one_line += f"; proxy: {proxy['line']}; S2 {'is' if proxy['s2_is_selector'] else 'is not'} the selector"
        sentences += proxy_sentences(proxy)
    card = runs.write_run_card(run_dir, date=runs.today(), step="evaluate", model=model, settings=settings, upstream_runs=upstream,
                               n_papers=n_papers, status="complete", one_line_result=one_line, result_sentences=sentences,
                               **prereg_entry(prereg), **({"proxy": proxy} if proxy else {}))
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
             f"## Tests on the target group against the baseline (`{KEY_METRIC}`)", "", "```",
             main[["run", "setting_id", "n", "statistic", "p", "ci_low", "ci_high", "rank", "n_controls", "share_helped", "share_hurt"]]
             .round(4).to_string(index=False) if len(main) else "(nothing)", "```", ""]
    if proxy is not None and proxy_table is not None:
        lines += ["## Proxy check (does the fast score S2 rank settings the way full generation does?)", "", "```",
                  proxy_table[list(PROXY_README_COLUMNS)].round(4).to_string(index=False) if len(proxy_table) else "(nothing)", "```", "",
                  *proxy_sentences(proxy), ""]
    (run_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
