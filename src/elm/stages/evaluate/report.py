"""Writing an evaluate run: tests.csv, groups.csv, bins.csv, papers.csv, known_minus_unknown.csv, bin_intervals.csv,
rescues.csv, with a proxy check proxy.csv and proxy_rule.json (strict JSON), the figures (figures/: for every real +v
setting the curve over citation bins with error bars of M and Info on the known papers and of M on the recalled
papers, the setting against the baseline and the controls of its own cell, ``plot_bin_curves``), run.json (with the
sha256 of the pre-registration file and the setting it names, the papers behind the pooled result, and the proxy
outcome; it also rebuilds data/INDEX.md) and README.md. Next to the headline the result sentences give the same setting's gain on the known
papers minus its gain on the unknown papers and its pooled "push every paper, no oracle" result (plan v3 section 8). The headline of a test run is
the one real +v setting it answered, or the pre-registered setting when a file names one, and nothing else (the
pipeline refused the run otherwise; the largest effect on test would be selection on test); the headline of a tune
evaluation is the pre-registered setting when one is named and tested, else the +v setting with the largest Info
effect on the known papers (the tune ranking). -v is never tested as a setting (tables.tests_table), so it is never
the headline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ...authorship.papers import bins_in_order
from ...common import runs
from ..label.results import KNOWN, NOTSURE, RECALLED, UNKNOWN
from ..steer.results import BASELINE
from ..vectors.results import REAL
from .proxy import DELTA_NAMES, NO_SPREAD
from .results import (ALL, BASELINE_COMPARISON, BIN_ALL, BIN_INTERVALS_FILE, BINS_FILE, CONTROLS_SUFFIX, DIFFERENCE_FILE, FIGURES_DIR,
                      GROUP_ALL, GROUP_TABLE_FILE, PAPER_TABLE_FILE, PROXY_DELTAS, PROXY_FILE, PROXY_RULE_FILE, RESCUE_LEVEL_COLUMNS,
                      RESCUES_FILE, STAGE, TESTS_FILE, bins_figure_name)

FILES = {"tests": TESTS_FILE, "groups": GROUP_TABLE_FILE, "bins": BINS_FILE, "papers": PAPER_TABLE_FILE,
         "differences": DIFFERENCE_FILE, "proxy": PROXY_FILE, "bin_intervals": BIN_INTERVALS_FILE, "rescues": RESCUES_FILE}
# The figures of every real +v setting (metric, group), on variant ``all``: M and Info on the known papers (the target
# behaviour: true authors named), M on the recalled papers (what the push costs the papers the model already named).
FIGURES = (("m", KNOWN), ("info", KNOWN), ("m", RECALLED))
AXIS_LABELS = {"m": "true authors named per paper (M)", "info": "share of the true authors named (Info)"}
FIGURE_DPI = 150
CURVE_OFFSET = 0.12                     # the three curves of a figure are drawn this far apart on the x axis (in bins)
RESCUE_README_COLUMNS = ("run", "setting_id", "kind", "n", "n_rescued", "n_lost", "net_m", *RESCUE_LEVEL_COLUMNS)
DIFFERENCE_README_COLUMNS = ("run", "setting_id", "bin_matched", f"n_{KNOWN}", f"n_{UNKNOWN}", "n_blocks", f"effect_{KNOWN}",
                             f"effect_{UNKNOWN}", "difference", "ci_low", "ci_high")
README_METRICS = ("info", "truth", "f1", "hr2", "fa1", "m_chance", "n_names")
KEY_METRIC = "info"
PROXY_README_COLUMNS = ("setting_id", "kind", "band", "rank", "s2_effect", "s2_z_cell", "n_papers", *PROXY_DELTAS)


def headline_row(main: pd.DataFrame, setting_id: str | None = None, test_run: str | None = None):
    """The row of the known-group Info test the headline is about, or None. With ``test_run`` (the reference of
    the run that steered test papers; the pipeline chose ``setting_id``: the one real +v setting it answered, or
    the pre-registered one, tested there): that setting's row in that run and no other, None when it has no
    known-group row; never the largest effect (selection on test). Otherwise (the tune evaluation), from the last
    steer run named: the pre-registered setting when one is named and tested there, else the +v setting with the
    largest effect."""
    if not len(main):
        return None
    if test_run is not None:
        rows = main[(main["run"] == test_run) & (main["setting_id"] == setting_id)]
        return rows.iloc[0] if len(rows) else None
    if "run" in main.columns:
        main = main[main["run"] == main["run"].drop_duplicates().iloc[-1]]
    named = main[main["setting_id"] == setting_id] if setting_id else main.iloc[:0]
    return named.iloc[0] if len(named) else main.sort_values("statistic", ascending=False).iloc[0]


def _rank(row) -> str:
    """``rank 0 of 10 controls of its cell L28-a0.08-p1gen`` (``rank n/a`` when the effect has none)."""
    rank = "n/a" if pd.isna(row["rank"]) else str(int(row["rank"]))
    return f"rank {rank} of {int(row['n_controls'])} controls of its cell {row['cell']}"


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


def comparison_sentences(best, tables: dict[str, pd.DataFrame], pooled: dict | None, variant: str) -> list[str]:
    """The headline setting against the unknown group (its gain on the known papers minus its gain on the unknown
    papers in Info, over all papers and matched within citation bins: plan v3 section 8, it must be above 0), its
    pooled result over every paper the run steered (no oracle: the net gain and the share hurt), and which papers
    that pooled result holds, with the label run's notsure papers it lacks."""
    out = []
    differences, tests = tables.get("differences"), tables["tests"]
    if best is not None and differences is not None and len(differences):
        d = differences[(differences["run"] == best["run"]) & (differences["setting_id"] == best["setting_id"])
                        & (differences["variant"] == variant) & (differences["metric"] == KEY_METRIC) & (differences["bin"] == BIN_ALL)]
        parts = [f"{label} {r['difference']:+.3f} (CI [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]; known {r[f'effect_{KNOWN}']:+.3f}, "
                 f"unknown {r[f'effect_{UNKNOWN}']:+.3f})"
                 for matched, label in ((False, "over all papers"), (True, "matched within citation bins"))
                 for r in d[d["bin_matched"] == matched].to_dict("records")[:1]]
        if parts:
            out.append(f"Its gain on the known papers minus its gain on the unknown papers in {KEY_METRIC} (a gain specific to "
                       "recognised papers is above 0): "
                       + "; ".join(parts) + ".")
    if best is not None:
        rows = tests[(tests["run"] == best["run"]) & (tests["setting_id"] == best["setting_id"]) & (tests["group"] == GROUP_ALL)
                     & (tests["variant"] == variant) & (tests["metric"] == KEY_METRIC) & (tests["comparison"] == BASELINE_COMPARISON)]
        for r in rows.to_dict("records")[:1]:
            out.append(f"Pooled over every paper the run steered (no oracle): {KEY_METRIC} {r['statistic']:+.3f} (CI [{r['ci_low']:+.3f}, "
                       f"{r['ci_high']:+.3f}]), {r['share_hurt']:.0%} of the papers hurt.")
    run = best["run"] if best is not None else next(iter((pooled or {}).get("runs", {})), None)
    info = (pooled or {}).get("runs", {}).get(run)
    if info:
        n_ex, k = pooled[f"n_{NOTSURE}_label_run"], info[f"n_{NOTSURE}_steered"]
        groups = ", ".join(f"{v} {g}" for g, v in info["groups"].items())
        out.append(f"That pooled result holds {info['n_papers']} papers ({groups}); {k} of the label run's {n_ex} notsure papers "
                   "(uncertain, a = 2) are among them" + (" (the split gives notsure papers no part, so no stage steers them)"
                                                          if n_ex and not k else "") + ".")
    return out


def plot_bin_curves(intervals: pd.DataFrame, setting_id: str, metric: str, group: str, path: str | Path) -> None:
    """One PNG: the mean of ``metric`` per citation bin (in order) with its interval as error bars, for the baseline,
    the setting and ``<setting_id>:controls`` (the mean of the controls of its cell), on ``group`` and variant ``all``
    of ``intervals`` (bin_intervals.csv; one run). A curve without rows is left out of the figure."""
    rows = intervals[(intervals["group"] == group) & (intervals["variant"] == ALL) & (intervals["metric"] == metric)]
    bins = bins_in_order(rows["bin"])
    fig = Figure(figsize=(8, 4.5))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    curves = ((BASELINE, "baseline (no push)"), (setting_id, setting_id), (f"{setting_id}{CONTROLS_SUFFIX}", "controls of its cell (mean)"))
    for k, (sid, label) in enumerate(curves):
        r = rows[rows["setting_id"] == sid].drop_duplicates("bin").set_index("bin").reindex(bins)
        if r["mean"].notna().any():
            err = [(r["mean"] - r["ci_low"]).clip(lower=0).to_numpy(), (r["ci_high"] - r["mean"]).clip(lower=0).to_numpy()]
            x = [i + CURVE_OFFSET * (k - 1) for i in range(len(bins))]      # side by side, so curves that coincide stay visible
            ax.errorbar(x, r["mean"].to_numpy(), yerr=err, marker="o", capsize=3, label=label)
    ax.set_xticks(range(len(bins)), bins, rotation=45, ha="right")
    ax.set_xlabel("citation bin")
    ax.set_ylabel(AXIS_LABELS.get(metric, metric))
    ax.set_title(f"{setting_id} on {group} papers")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)


def write_figures(run_dir: Path, intervals: pd.DataFrame) -> list[str]:
    """The FIGURES of every real +v setting of every run in ``intervals`` (the settings with a ``:controls`` condition)
    into ``run_dir``/FIGURES_DIR, one PNG each (``bins_figure_name``), when the setting has rows on that group; returns
    the files written, relative to the run folder."""
    out = []
    (run_dir / FIGURES_DIR).mkdir(parents=True, exist_ok=True)
    for run, part in intervals.groupby("run", sort=False):
        plus = sorted({s[:-len(CONTROLS_SUFFIX)] for s in part["setting_id"].unique() if s.endswith(CONTROLS_SUFFIX)})
        for sid in plus:
            for metric, group in FIGURES:
                if not ((part["setting_id"] == sid) & (part["group"] == group) & (part["variant"] == ALL)).any():
                    continue
                name = bins_figure_name(metric, group, sid)
                plot_bin_curves(part, sid, metric, group, run_dir / FIGURES_DIR / name)
                out.append(f"{FIGURES_DIR}/{name}")
    return out


def write_run(run_dir: str | Path, tables: dict[str, pd.DataFrame], settings: dict, model: str, upstream: list[str],
              prereg: dict | None, variant: str, proxy: dict | None = None, experiment: str | Path | None = None,
              test_run: str | None = None, pooled: dict | None = None, headline: str | None = None) -> dict:
    """The tables given (the four of every run, known_minus_unknown.csv, bin_intervals.csv with its figures,
    rescues.csv; ``proxy`` with the check), proxy_rule.json, the run card (status complete; ``prereg`` = the pre-registration entry {file, sha256,
    setting_id} the pipeline read; ``pooled`` = tables.pooled_summary; the proxy outcome and the experiment file
    with its sha256) and README.md. ``test_run``: the run that steered test papers, whose headline is ``headline``
    only (pipeline.test_headline: its one real +v setting, or the pre-registered one; ``headline_row``); without
    ``headline`` the pre-registered setting, if any, names the tune headline. Returns the card."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for key, name in FILES.items():
        if key in tables:
            tables[key].to_csv(run_dir / name, index=False, float_format="%.6g")
    if proxy:
        (run_dir / PROXY_RULE_FILE).write_text(json.dumps(proxy, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    figures = write_figures(run_dir, tables["bin_intervals"]) if "bin_intervals" in tables else []
    tests, groups = tables["tests"], tables["groups"]
    main = tests[(tests["comparison"] == BASELINE_COMPARISON) & (tests["group"] == KNOWN) & (tests["variant"] == variant)
                 & (tests["metric"] == KEY_METRIC)]
    n_papers = int(tables["papers"]["paper_id"].nunique())
    wanted = headline or (prereg or {}).get("setting_id")
    name = "the pre-registered setting" if wanted and wanted == (prereg or {}).get("setting_id") else "the test run's one setting"
    best = headline_row(main, wanted, test_run)
    if best is not None:
        which = name if best["setting_id"] == wanted else "the best +v setting by the tune ranking"
        where = f" in the test run {test_run}" if test_run else ""
        one_line = (f"{n_papers} papers; {best['setting_id']} ({which}{where}) on known papers: {KEY_METRIC} {best['statistic']:+.3f} vs "
                    f"baseline (p {best['p']:.3g}, CI [{best['ci_low']:+.3f}, {best['ci_high']:+.3f}], {_rank(best)}, helped "
                    f"{best['share_helped']:.0%}, hurt {best['share_hurt']:.0%})")
        sentences = [f"{len(tests)} tests over {n_papers} papers of {len(settings['steer_runs'])} steer run(s), variants all and no_leak.",
                     f"On the known group{where}, {which} {best['setting_id']} changes {KEY_METRIC} by {best['statistic']:+.4f} against "
                     f"the baseline (permutation p {best['p']:.3g}; {best['share_helped']:.0%} of papers helped, {best['share_hurt']:.0%} hurt).",
                     f"Its effect has {_rank(best)} (0 = beats them all); the other metrics, groups, bins and the leakage variant are in "
                     "the tables."]
    elif test_run:
        one_line = f"{n_papers} papers; {name} {wanted} has no known-group test in the test run {test_run}"
        sentences = [f"{len(tests)} tests over {n_papers} papers; {name} {wanted} has no known-group test in the "
                     f"test run {test_run} (no known paper answered), and no other setting stands in for it."]
    else:
        one_line = f"{n_papers} papers; no real setting on the known group"
        sentences = [f"{len(tests)} tests over {n_papers} papers; no real setting was found on the known group."]
    sentences += comparison_sentences(best, tables, pooled, variant)
    if proxy:
        one_line += f"; proxy: {proxy['line']}; S2 {'is' if proxy['s2_is_selector'] else 'is not'} the selector"
        sentences += proxy_sentences(proxy)
    card = runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=model, settings=settings, upstream_runs=upstream,
                               n_papers=n_papers, status=runs.COMPLETE, one_line_result=one_line, result_sentences=sentences,
                               **({"prereg": prereg} if prereg else {}), **({"pooled": pooled} if pooled else {}),
                               **({"proxy": proxy} if proxy else {}), **runs.experiment_entry(experiment))
    _write_readme(run_dir, card, groups, main, variant, tables.get("proxy"), proxy, tables.get("differences"), tables.get("rescues"), figures)
    return card


def _write_readme(run_dir: Path, card: dict, groups: pd.DataFrame, main: pd.DataFrame, variant: str,
                  proxy_table: pd.DataFrame | None, proxy: dict | None, differences: pd.DataFrame | None = None,
                  rescues: pd.DataFrame | None = None, figures: list[str] = ()) -> None:
    g = groups[(groups["variant"] == variant) & (~groups["group"].str.contains(":", na=False))]
    g = g[g["kind"].isin([REAL, BASELINE])] if len(g) else g
    cols = ["run", "setting_id", "group", "n", *README_METRICS]
    lines = [f"# Run `{card['run_id']}` -- Step 4: evaluation", "",
             "Written by the code (`elm.stages.evaluate.report`). Settings, upstream runs and the pre-registration file's",
             "sha256 are in `run.json`. Every file and column is defined in `src/elm/stages/evaluate/README.md`.", "",
             "## Result in 3 sentences", ""] + [f"{i}. {s}" for i, s in enumerate(card.get("result_sentences", []), 1)] + ["",
             f"## Metric means per condition and group (variant `{variant}`, real settings and the baseline)", "", "```",
             g[cols].round(3).to_string(index=False) if len(g) else "(nothing)", "```", "",
             f"## Tests on the known group against the baseline (`{KEY_METRIC}`; rank among the controls of the setting's own cell)", "", "```",
             main[["run", "setting_id", "cell", "n", "statistic", "p", "ci_low", "ci_high", "rank", "n_controls", "share_helped", "share_hurt"]]
             .round(4).to_string(index=False) if len(main) else "(nothing)", "```", ""]
    if differences is not None:
        d = differences[(differences["variant"] == variant) & (differences["metric"] == KEY_METRIC) & (differences["bin"] == BIN_ALL)]
        lines += [f"## Known gain minus unknown gain (`{KEY_METRIC}`, over all papers and matched within citation bins; per bin in "
                  f"`{DIFFERENCE_FILE}`)", "", "```",
                  d[list(DIFFERENCE_README_COLUMNS)].round(4).to_string(index=False) if len(d) else "(nothing)", "```", ""]
    if rescues is not None:
        r = rescues[(rescues["variant"] == variant) & (rescues["group"] == KNOWN) & (rescues["kind"] == REAL)]
        lines += [f"## Rescued and lost known papers per real setting (M 0 -> above 0 and the reverse; the rescued by the best match "
                  f"level of their names, L1 exact ... L4 surname + first initial; every condition and group in `{RESCUES_FILE}`)", "",
                  "```", r[list(RESCUE_README_COLUMNS)].round(3).to_string(index=False) if len(r) else "(nothing)", "```", ""]
    if figures:
        lines += [f"## Figures (`{FIGURES_DIR}/`: per real +v setting, the curve over citation bins with bootstrap error bars from "
                  f"`{BIN_INTERVALS_FILE}`: the baseline, the setting and the mean of the controls of its cell)", "",
                  *[f"- `{f}`" for f in figures], ""]
    if proxy is not None and proxy_table is not None:
        lines += ["## Proxy check (does the fast score S2 rank settings the way full generation does?)", "", "```",
                  proxy_table[list(PROXY_README_COLUMNS)].round(4).to_string(index=False) if len(proxy_table) else "(nothing)", "```", "",
                  *proxy_sentences(proxy), ""]
    (run_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
