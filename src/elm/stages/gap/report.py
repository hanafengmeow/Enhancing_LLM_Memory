"""Writing a gap run's summary: bin_table.csv (descriptive means of the candidate log p per bin; the margins
themselves are the label stage's), run.json (complete only with exactly the planned rows; it also rebuilds
data/INDEX.md) and README.md."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from ...authorship.papers import bins_in_order, load_candidate_papers
from ...common import runs
from ...common.provenance import code_changes_lines
from ...common.files import iter_jsonl_resume
from .results import AUTHOR_FIRST_KIND, BINS_FILE, CANDIDATE_LOGP_FILE, LIST_KIND, OWN_FIRST_CANDIDATE, TRUE_CANDIDATE

# The fields of a candidate row the summary reads (the token-level ones are left out while streaming the file).
SUMMARY_FIELDS = ("kind", "candidate_index", "per_name_logp", "fallback_join")


def candidate_paper_table(run_dir: Path) -> tuple[pd.DataFrame, int]:
    """One row per paper of candidate_logp.jsonl: the log p of the true first name and the mean over
    the false teams' first names, the same averaged over every list position, whether the true list is
    the likeliest of the lists, the own first name's log p and the number of lists and fallbacks; and the
    number of rows read. The file is streamed (``files.iter_jsonl_resume``: a torn last line of a run being
    written is left out, never repaired here) and only SUMMARY_FIELDS of a row are kept."""
    papers = {p["paper_id"]: p["citation_bin"] for p in load_candidate_papers()}
    by_paper: dict[str, list[dict]] = {}
    n_rows = 0
    for r in iter_jsonl_resume(run_dir / CANDIDATE_LOGP_FILE):
        by_paper.setdefault(r["paper_id"], []).append({k: r[k] for k in SUMMARY_FIELDS})
        n_rows += 1
    mean = lambda xs: sum(xs) / len(xs) if xs else math.nan  # noqa: E731
    rows = []
    for pid, rs in by_paper.items():
        lists = {int(r["candidate_index"]): r for r in rs if r["kind"] == LIST_KIND}
        true, own = lists.get(TRUE_CANDIDATE), lists.get(OWN_FIRST_CANDIDATE)
        false = [lists[i] for i in sorted(lists) if i > TRUE_CANDIDATE]
        t_lp = true["per_name_logp"] if true else []
        f_lp = [r["per_name_logp"] for r in false if r["per_name_logp"]]
        rows.append({"paper_id": pid, "citation_bin": papers.get(pid), "n_lists": len(false) + (true is not None),
                     "n_author_first": sum(r["kind"] == AUTHOR_FIRST_KIND for r in rs),
                     "true_pos1_logp": t_lp[0] if t_lp else math.nan, "false_pos1_logp": mean([f[0] for f in f_lp]),
                     "true_all_logp": mean(t_lp), "false_all_logp": mean([mean(f) for f in f_lp]),
                     "true_best": int(sum(t_lp) > max(sum(f) for f in f_lp)) if t_lp and f_lp else math.nan,
                     "own_pos1_logp": own["per_name_logp"][0] if own and own["per_name_logp"] else math.nan,
                     "n_fallback": sum(int(r["fallback_join"]) for r in rs)})
    return pd.DataFrame(rows), n_rows


def candidate_bin_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per citation bin (plus ``all``): BIN_COLUMNS, the means of the per-paper columns."""
    rows = []
    for b in bins_in_order(df["citation_bin"]) + ["all"]:
        g = df if b == "all" else df[df["citation_bin"] == b]
        rows.append({"bin": b, "n": len(g), "n_lists": g["n_lists"].mean(),
                     "true_pos1_logp": g["true_pos1_logp"].mean(), "false_pos1_logp": g["false_pos1_logp"].mean(),
                     "true_all_logp": g["true_all_logp"].mean(), "false_all_logp": g["false_all_logp"].mean(),
                     "true_best_%": 100 * g["true_best"].mean() if g["true_best"].notna().any() else math.nan,
                     "own_pos1_logp": g["own_pos1_logp"].mean(), "n_fallback": int(g["n_fallback"].sum())})
    return pd.DataFrame(rows).set_index("bin")


def summarize_candidates(run_dir: str | Path) -> pd.DataFrame:
    """bin_table.csv, run.json (complete when exactly the rows and papers the runner expected are there) and
    README.md of a gap run. Returns the per-bin table (empty without rows)."""
    run_dir = Path(run_dir)
    df, n_rows = candidate_paper_table(run_dir)
    if df.empty:
        print(f"[gap] no candidate rows yet in {run_dir}")
        return pd.DataFrame()
    table = candidate_bin_table(df)
    table.round(4).to_csv(run_dir / BINS_FILE)
    card = runs.read_run_card(run_dir) or {}
    expected = card.get("expected") or {}
    # complete only with exactly the papers and rows the runner planned: fewer is unfinished, more means rows of
    # another plan (another limit or candidates file) were mixed in; a card without a plan is never complete
    ok = bool(expected) and len(df) == expected.get("papers") and n_rows == expected.get("rows")
    a = table.loc["all"]
    one_line = (f"{len(df)} papers x {a['n_lists']:.1f} lists; log p of the first name: true {a['true_pos1_logp']:.2f} vs "
                f"false teams {a['false_pos1_logp']:.2f}; true list likeliest for {a['true_best_%']:.1f}%")
    sentences = [
        f"Under the open-question prompt the true first author has mean log p {a['true_pos1_logp']:.2f}, the first "
        f"authors of the false teams {a['false_pos1_logp']:.2f} (over all positions: {a['true_all_logp']:.2f} vs {a['false_all_logp']:.2f}).",
        f"The true list is the likeliest of its {a['n_lists']:.1f} lists for {a['true_best_%']:.1f}% of the {len(df)} papers.",
        f"The model's own first name has mean log p {a['own_pos1_logp']:.2f}; {int(a['n_fallback'])} candidates were tokenised "
        "apart from the prompt (fallback_join).",
    ]
    card = runs.write_run_card(run_dir, n_papers=len(df), requests={"ok": {"papers": len(df), "rows": n_rows}, "expected": expected},
                               status=runs.COMPLETE if ok else runs.PARTIAL, one_line_result=one_line, result_sentences=sentences)
    _write_readme(run_dir, card, table)
    return table


def _write_readme(run_dir: Path, card: dict, table: pd.DataFrame) -> None:
    lines = [f"# Run `{card['run_id']}` -- gap (plan v3 step 1.5): unsteered log p of the candidate lists", "",
             "Written by the code (`elm.stages.gap.report`). Settings are in `run.json`; the margins of plan v3 section 5 "
             "are computed from this file by the label stage.", "",
             "## Result in 3 sentences", ""] + [f"{i}. {s}" for i, s in enumerate(card.get("result_sentences", []), 1)] + ["",
             f"Rows: {card.get('requests', {}).get('ok')} (expected {card.get('expected')}) -> status: {card.get('status')}", "",
             "## Files", "",
             "| File | One line / row is |", "|------|-------------------|",
             f"| `{CANDIDATE_LOGP_FILE}` | one candidate of one paper |", f"| `{BINS_FILE}` | one citation bin (last row `all`) |", "",
             f"### Columns of `{CANDIDATE_LOGP_FILE}`", "",
             "| Key | Meaning |", "|-----|---------|",
             "| `paper_id` | The paper. |",
             "| `kind` | `list`: a candidate author list (`candidate_index` 0 = the true list, 1-19 = the real teams of other papers, -1 = the first name the model wrote in the filter run); `author_first`: one true author alone as the first name (`candidate_index` = its position in the true list, 0 first). |",
             "| `candidate_index` | See `kind`. |",
             "| `text` | The candidate as written after the prompt: \"initial. surname\" names joined by \"; \", at most 8 then \"et al.\"; a single name carries the \";\" that follows a first name when the true list has more than one name. |",
             "| `n_names` | List positions of the candidate that got a span: at most 8 (\"et al.\" is no name). |",
             "| `truncated` | 1 if the list had more than 8 names, so it was written with \"et al.\" and only its first 8 names got a span. |",
             "| `token_ids`, `per_token_logp` | The candidate's tokens and log p of each given the prompt and the tokens before it. |",
             "| `token_offsets` | `[start, end)` into `token_ids` for each name; the \";\" after a name belongs to it, the space before a name to that name. |",
             "| `per_name_logp` | `per_token_logp` summed over each name's span. |",
             "| `fallback_join` | 1 if joining the candidate to the prompt changed the prompt's own tokens, so the candidate was tokenised apart. |",
             "", f"### Columns of `{BINS_FILE}`", "", "Explained in the Metrics table of `src/elm/stages/gap/README.md`.", "",
             "## Per-bin table", "", "```", table.round(3).to_string(), "```", "", *code_changes_lines(card)]
    (run_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
