"""Writing an analysis run: one csv per entry (results.entry_file), examples.md (for the A, B and D entries the raw
answers of the example papers: title, bin, true authors, the model's text and the entry's note), README.md (the
question of each entry, its table, the skipped entries and why, "partial: N papers" for an unfinished filter run)
and run.json (status complete; the runs read, every input file with its sha256, the skipped entries, the missing
inputs, the counts of each entry)."""

from __future__ import annotations

from pathlib import Path

from ...common import runs
from .inputs import EntryResult, Inputs
from .results import ENTRIES, EXAMPLE_ENTRIES, EXAMPLES_FILE, STAGE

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
    "D4": "The target group (pass and R0 or R1) per bin.",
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
    return card


def examples_text(inp: Inputs, results: dict[str, EntryResult]) -> str:
    """examples.md: per A, B and D entry, each example paper's title, bin, true authors and the model's raw answer to
    the open question, with the entry's note."""
    answers = {} if inp.open is None else dict(zip(inp.open["paper_id"], inp.open["generated_text"]))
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
            lines += [f"### {p.get('title', '(unknown title)')}", "",
                      f"- paper `{pid}`, bin {p.get('citation_bin', '?')}, {len(p.get('authors', []))} true authors",
                      f"- true authors: {'; '.join(p.get('authors', []))}",
                      f"- the model's answer: `{answers.get(pid, '(no open answer)')!r}`",
                      *[f"- {n}" for n in r.notes.get(pid, [])], ""]
    return "\n".join(lines)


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
    return "\n".join(lines)
