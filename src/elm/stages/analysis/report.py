"""Writing an analysis run: one csv per entry (results.entry_file), examples.md (for the A, B and D entries the raw
answers of the example papers: title, bin, true authors as stored and as shown to the model, the model's text, the
panel's counts and the entry's note), README.md (the question of each entry, its table, its files with every column's
meaning read from the stage README's Metrics table, the skipped entries and why, "partial: N papers" for an unfinished
filter run) and run.json (status complete; the runs read, every input file with its sha256, the skipped entries, the
missing inputs, the counts of each entry). E5, a run of its own on the shards of one or several steer runs:
``write_steer_partial_run`` (its three tables, then its figures from the written tables, figures.write_figures,
run.json with ``partial``: how far each steer run was, and a short README)."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from ...authorship.names import initial_surnames
from ...common import runs
from .figures import write_figures
from .inputs import EntryResult, Inputs
from .results import CONTROLS, ENTRIES, EXAMPLE_ENTRIES, EXAMPLES_FILE, STAGE, WRITTEN_COLUMNS, entry_file

STAGE_README = Path(__file__).with_name("README.md")
# The panel columns examples.md shows under each answer (the scored table of inputs.score_open; all defined in the
# shared metrics README).
EXAMPLE_COUNTS = ("parse_class", "m", "h", "u", "hr2", "info")
_METRIC_ROW = re.compile(r"^\|\s*((?:`[^`]+`\s*,?\s*)+)\|\s*([^|]*)\|\s*(.*?)\s*\|\s*$")

# The question of each entry (docs/discussions/analysis/README.md, shortened).
QUESTIONS = {
    "A1": "Per citation bin: papers with at least one true author named, the recall levels R0 / R1 / R2, mean M, H, U, Info, Truth.",
    "A2": "The same papers answered by the compare run: the same recall level, the same text, the transitions.",
    "B1": "Refusals vs made-up names: the parse class of the answers and the number of names.",
    "B2": "The made-up names written most often across papers.",
    "B3": "Near misses: a made-up name with the surname of a true author not named.",
    "B4": "Where the true authors appear: the first name written, and the position of each matched name.",
    "C1": "Answers cut at the token limit, per team size.",
    "C2": "Answers that end with the end-of-turn token.",
    "C3": "The noise re-run: answers whose text, and whose recall level, changed with the batch size.",
    "D1": "Per bin: papers passing the team question (a >= 3 of 4 orders; strong a = 4) and the mean probability of the true option.",
    "D2": "Letter bias: how often each letter is chosen, and the accuracy per position of the true list.",
    "D3": "team vs team_b (the second draw of the false lists): agreement of pass / fail and kappa.",
    "D4": "The known group (pass and R0 or R1) per bin.",
    "E4": "Does the C1 direction mean 'the true list' or 'the option the model picks'? Separation of the tune contrasts on known papers, on unknown papers that chose the same false team, and on the other unknown papers.",
    "E5": "A partial look at a steer run still being written: per finished setting the effect against the baseline, per finished cell each real vector's rank among its own controls and among the controls of the same strength pooled over the layers within pool_layers, and the controls' effect per layer.",
    "E6": "Inside the model, where do recalling a true name and inventing a name differ, in its own answers? At the token before each name, its first and its last token: per layer the hidden state (a probe), the attention of every head onto the title, and the logit lens of the name's first token; the AUC of true vs made-up names under cross-validation grouped by paper, against three baselines.",
    "E7": "Does a citation bin's (or a group's) own mean difference point where the other build papers' does, per layer, against random subsets of the same size? And does the true-minus-made-up direction of the model's own answers (the E6 states) point along the real vectors, against the kinds shuffled within each paper?",
}


def write_run(run_dir: str | Path, inp: Inputs, results: dict[str, EntryResult], skipped: dict[str, str], settings: dict,
              model: str, upstream_runs: list[str], inputs: dict, checks: dict, partial: dict | None,
              missing: dict[str, str], experiment: str | Path | None = None) -> dict:
    """Every table of ``results``, examples.md, the run card and README.md. Returns the card."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for r in results.values():
        for name, table in r.tables.items():
            table.to_csv(run_dir / name, index=False, float_format="%.6g")
    (run_dir / EXAMPLES_FILE).write_text(examples_text(inp, results), encoding="utf-8")
    done = [e for e in ENTRIES if e in results]
    one_line = (f"{len(done)} entries ({', '.join(done) or 'none'}), {len(skipped)} skipped"
                + (f"; partial: {partial['n_papers']} papers" if partial else ""))
    card = runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=model, settings=settings,
                               upstream_runs=upstream_runs, inputs=inputs, status=runs.COMPLETE, one_line_result=one_line,
                               entries_done=done, skipped=skipped, missing_inputs=missing, partial=partial, checks=checks,
                               **runs.experiment_entry(experiment))
    (run_dir / "README.md").write_text(readme_text(card, results, skipped, partial), encoding="utf-8")
    write_figures(run_dir)                       # E7's figures from the written tables; nothing for the other entries
    return card


def _counts_line(row) -> str:
    """"the panel: parse class clean_list, M = 1, H = 1, U = 1, HR2 = 0.67, Info = 0.5" of one scored row."""
    def fmt(k):
        v = row.get(k)
        return f"{v:.2f}" if isinstance(v, float) else str(v)
    return ("the panel: parse class " + fmt("parse_class") + ", " + ", ".join(
        f"{k.upper() if k != 'info' else 'Info'} = {fmt(k)}" for k in EXAMPLE_COUNTS[1:]))


def examples_text(inp: Inputs, results: dict[str, EntryResult]) -> str:
    """examples.md: per A, B and D entry, each example paper's title, bin, true authors (as stored, and as the model
    sees them in a multiple-choice option: "initial. surname", names.initial_surnames), the model's raw answer to the
    open question, the panel's counts of that answer (EXAMPLE_COUNTS) and the entry's note."""
    scored = {} if inp.open is None else {r["paper_id"]: r for r in inp.open.to_dict("records")}
    lines = ["# Example answers", "",
             "For each entry of the analysis plan, papers evenly spaced through the papers that show what the entry counts",
             "(base.yaml analysis.n_examples per entry). Written by the code (`elm.stages.analysis.report`).", ""]
    for e in EXAMPLE_ENTRIES:
        if e not in results:
            continue
        r = results[e]
        lines += [f"## {e}: {QUESTIONS[e]}", ""]
        if not r.examples:
            lines += ["(no paper shows it)", ""]
        for pid in r.examples:
            p = inp.papers.get(pid, {})
            authors = list(p.get("authors", []))
            row = scored.get(pid)
            lines += [f"### {p.get('title', '(unknown title)')}", "",
                      f"- paper `{pid}`, bin {p.get('citation_bin', '?')}, {len(authors)} true authors",
                      f"- true authors: {'; '.join(authors)}",
                      f"- shown to the model as: {'; '.join(initial_surnames(authors))}",
                      f"- the model's answer: `{row['generated_text'] if row else '(no open answer)'!r}`",
                      *([f"- {_counts_line(row)}"] if row else []),
                      *[f"- {n}" for n in r.notes.get(pid, [])], ""]
    return "\n".join(lines)


@lru_cache(maxsize=1)
def metric_rows() -> tuple[tuple[str, str, str], ...]:
    """``(column, files, meaning)`` of every row of the Metrics table of the stage README next to this file (the one
    place the columns are defined, docs.md), so the run's README can explain every column without a second copy.
    A row that names several columns ("`a`, `b`") gives each its own entry."""
    out, in_metrics = [], False
    for line in STAGE_README.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            in_metrics = line.strip() == "## Metrics"
            continue
        m = _METRIC_ROW.match(line) if in_metrics else None
        if m and m.group(1).strip() != "`Column`":
            out += [(col, m.group(2).strip(), m.group(3).strip()) for col in re.findall(r"`([^`]+)`", m.group(1))]
    return tuple(out)


def column_meanings() -> dict[str, tuple[str, str]]:
    """``{column: (files, meaning)}`` (``metric_rows``; a column defined in several rows: the last)."""
    return {col: (files, meaning) for col, files, meaning in metric_rows()}


def meaning_of(column: str, file: str) -> str:
    """The meaning of ``column`` in ``file``: the Metrics row that names the file among its files (a column such as
    ``kind`` means one thing in d2.csv and another in e4.csv), else the column's first row (``n`` of a per-bin table)."""
    rows = [(files, meaning) for col, files, meaning in metric_rows() if col == column]
    named = [meaning for files, meaning in rows if file in [f.strip() for f in files.split(",")]]
    return (named or [meaning for _, meaning in rows] or ["(not in the stage README)"])[0]


def files_text(results: dict[str, EntryResult]) -> list[str]:
    """The files written and every column's meaning (``meaning_of``; columns that share one meaning share one
    row, as in the stage README; "(not in the stage README)" for a column the Metrics table does not define, which
    the architecture test refuses)."""
    lines = ["## Files and columns", "", "Each column as `src/elm/stages/analysis/README.md` -> Metrics defines it.", ""]
    for r in results.values():
        for name in r.tables:
            rows: list[tuple[list[str], str]] = []
            for c in WRITTEN_COLUMNS.get(name, ()):
                meaning = meaning_of(c, name)
                if rows and rows[-1][1] == meaning:
                    rows[-1][0].append(c)
                else:
                    rows.append(([c], meaning))
            lines += [f"`{name}`:", "", "| Column | Meaning |", "|---|---|",
                      *[f"| {', '.join(f'`{c}`' for c in cols)} | {meaning} |" for cols, meaning in rows], ""]
    return lines


def readme_text(card: dict, results: dict[str, EntryResult], skipped: dict[str, str], partial: dict | None) -> str:
    s = card["settings"]
    lines = [f"# Run `{card['run_id']}` -- analysis (not a pipeline step)", "",
             "Written by the code (`elm.stages.analysis.report`). Every file and column is defined in "
             "`src/elm/stages/analysis/README.md`;", "the questions and their conclusions are in docs/discussions/analysis/README.md. "
             "The runs read and every input file's sha256 are in `run.json`.", "",
             f"- Filter run: `{s['filter_run']}`" + (f" (partial: {partial['n_papers']} papers, its status {partial['filter_status']!r})"
                                                      if partial else ""),
             f"- Compare run (A2): `{s.get('compare_run')}`",
             f"- Result: {card['one_line_result']}", ""]
    if partial:
        lines += [f"**partial: {partial['n_papers']} papers.** The filter run was still being written; every share below is over "
                  "the papers answered so far, which need not be a fair sample of all papers.", ""]
    if skipped:
        lines += ["## Skipped entries", "", *[f"- {e}: {why}" for e, why in skipped.items()], ""]
    for e in ENTRIES:
        if e not in results:
            continue
        lines += [f"## {e}", "", QUESTIONS[e], ""]
        for name, table in results[e].tables.items():
            lines += [f"`{name}`:", "", "```", table.round(4).to_string(index=False) if len(table) else "(empty)", "```", ""]
    lines += files_text(results)
    return "\n".join(lines)


# ── E5: a partial look at a steer run (a run of its own) ─────────────────────

def write_steer_partial_run(run_dir: str | Path, result: EntryResult, settings: dict, model: str, upstream_runs: list[str],
                            inputs: dict, partial: dict, experiment: str | Path | None = None) -> dict:
    """E5's three tables, its figures (from the written tables: figures.write_figures), the run card (status complete:
    this look is complete, the steer runs are not; ``partial`` says how far each was) and README.md. Returns the card."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for name, table in result.tables.items():
        table.to_csv(run_dir / name, index=False, float_format="%.6g")
    figures = write_figures(run_dir)
    names = ", ".join(r["run"] for r in settings["steer_runs"])
    one_line = (f"E5 on {names} (partial): {partial['n_finished']} of {partial['n_settings']} settings finished, "
                f"{partial['n_cells_finished']} of {partial['n_cells']} cells; {partial['n_being_written']} being written left out")
    card = runs.write_run_card(run_dir, date=runs.today(), step=STAGE, model=model, settings=settings, upstream_runs=upstream_runs,
                               inputs=inputs, status=runs.COMPLETE, one_line_result=one_line, entries_done=["E5"], skipped={},
                               missing_inputs={}, partial=partial, checks={"E5": result.checks}, **runs.experiment_entry(experiment))
    (run_dir / "README.md").write_text(steer_partial_readme(card, result, partial, figures), encoding="utf-8")
    return card


def steer_partial_readme(card: dict, result: EntryResult, partial: dict, figures: list[str] = ()) -> str:
    """README.md of an E5 run: what was read, that it is partial (no conclusion), per steer run its shards, papers per
    group and finished cells per position and strength, how many controls were pooled, the intervals, the figures, and
    every file's columns."""
    s = card["settings"]
    cells = result.tables.get(entry_file("E5"))
    pooled = cells["n_controls_pooled"] if cells is not None and len(cells) else None
    lines = [f"# Run `{card['run_id']}` -- analysis E5: a partial look at a steer run (not a pipeline step)", "",
             "Written by the code (`elm.stages.analysis.report`). Every file and column is defined in "
             "`src/elm/stages/analysis/README.md`; the runs read and every input file's sha256 are in `run.json`.", "",
             f"**A partial look at unfinished runs, no conclusion.** {len(partial['runs'])} steer run(s) still being written "
             f"(each read against its own baseline; the `run` column of every table says which). Only the settings with a row for "
             f"every paper in every shard are read: {partial['n_finished']} of {partial['n_settings']} (the baselines included); "
             f"{partial['n_being_written']} still being written in some shard are left out, {partial['n_not_started']} had not started. "
             f"A cell (layer x strength x position) is read only when all its settings are finished: {partial['n_cells_finished']} of "
             f"{partial['n_cells']}. The ranks are among few controls and over part of the grid; tune ranks the settings and test "
             "confirms them (docs/experiment_design.md steps 6-7).", "",
             f"Every effect carries its {s['n_bootstrap']}-resample percentile bootstrap interval over the papers (`ci_low`, `ci_high`; "
             f"seed {s['bootstrap_seed']}), and every finished cell the condition `<cell>:controls` (kind `controls`): per paper the "
             f"mean over the cell's controls, with its own interval. Metrics: {', '.join(s['metrics'])}.", ""]
    for r in partial["runs"]:
        by_strength: dict[tuple, list] = {}
        for c in r["finished_cells"]:
            by_strength.setdefault((c["position"], c["strength"]), []).append(c["layer"])
        lines += [f"## Steer run `{r['run']}` ({len(r['shards'])} shards)", "",
                  "| Shard | Status | Rows read | Repeated rows |", "|---|---|---|---|",
                  *[f"| `{x['run']}` | {x['status']} | {x['n_rows_read']} | {x['n_repeated']} |" for x in r["shards"]], "",
                  f"Papers (split `{r['split']}`): {r['n_papers']}, "
                  + ", ".join(f"{g} {n}" for g, n in r["n_papers_by_group"].items())
                  + f". Settings finished: {r['n_finished']} of {r['n_settings']}; cells finished: {r['n_cells_finished']} of {r['n_cells']}.", "",
                  "| Position | Strength | Layers finished (in the run's order) |", "|---|---|---|",
                  *[f"| {p} | {st:g} | {', '.join(str(L) for L in layers)} |" for (p, st), layers in by_strength.items()], ""]
    lines += [f"Controls pooled per real vector (`n_controls_pooled` in `{entry_file('E5')}`): the cell's own and those of the same "
              f"strength and position at the finished layers of the same run within {s['pool_layers']}: "
              + (" to ".join(dict.fromkeys(str(int(v)) for v in (pooled.min(), pooled.max()))) if pooled is not None
                 else "none (no finished cell)")
              + f" (the design's 25 once the layers within 2 are finished). Check `{entry_file('E5', CONTROLS)}` first: the controls' "
              "effect should not change with the layer before they are pooled.", ""]
    if figures:
        lines += ["## Figures (`figures/`: the effect by layer, one panel per strength, every real vector with its interval and the "
                  "controls' mean as a dashed line; `figures/README.md` names the commit that drew them)", "",
                  *[f"- `{f}`" for f in figures], ""]
    lines += files_text({"E5": result})
    return "\n".join(lines)
