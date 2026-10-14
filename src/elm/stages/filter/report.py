"""Writing a filter run folder: summary printout, paper_groups.csv, bin_table.csv, run.json
(which also rebuilds data/INDEX.md), README.md and the raw-response archive.

``summarize_run`` is the entry point used by the scripts: it groups the
papers (groups.py), writes the CSV files, then refreshes the run card and
the generated README. A measure run of plan v3 (``results.is_measure_run``) is
handed to measure/report.py instead. A finished run is never rewritten (``pipeline.rebuild_check``
rebuilds its summaries in a temporary folder and compares them byte for byte).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ...authorship.papers import PAPERS_FILE, load_candidate_papers
from ...authorship.questions import mc_question_text
from ...authorship.questions.open import open_messages
from ...common import runs
from ...common.config import load_config, prepared_dir, prompt_path
from ...common.files import pack_raw as pack_raw_files
from ...common.files import read_jsonl
from ..prepare.results import load_mc_items, mc_file
from .groups import bin_table, paper_groups, verdict
from .runner import PROMPT_FILES
from .results import BINS_FILE, GROUPS_FILE, MC_FILE, OPEN_FILE, STAGE, cache_dir, is_measure_run


def summarize_run(out_dir: str | Path, write: bool = True, verbose: bool = True, pack_raw: bool = False):
    """Group the papers, write ``paper_groups.csv`` and ``bin_table.csv``,
    refresh ``run.json`` / ``README.md`` / the index, and print the per-bin table.
    Returns ``(groups_df, bin_table_df)``. A finished run under data/runs/ is refused
    before anything is written (``runs.check_not_finished``); an in-progress run is
    refreshed as before. ``pack_raw``: also pack the raw OpenRouter responses (``refresh_run``).
    A measure run (plan v3) returns ``(papers_df, bin_table_df)`` from measure/report.summarize_measure."""
    out_dir = Path(out_dir)
    if is_measure_run(out_dir):
        from .measure.report import summarize_measure
        return summarize_measure(out_dir, write=write, verbose=verbose)
    if write:
        runs.check_not_finished(out_dir)
    df = paper_groups(out_dir)
    if df.empty:
        print(f"[filter] no complete results in {out_dir}")
        return df, pd.DataFrame()
    table = bin_table(df)
    if write:
        df.to_csv(out_dir / GROUPS_FILE, index=False)
        table.round(3).to_csv(out_dir / BINS_FILE)
        refresh_run(out_dir, df=df, pack_raw=pack_raw)      # run.json, README.md (and, for real runs, data/INDEX.md)
    if verbose:
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 30)
        print(f"\n[filter] {out_dir}")
        print(table.round(3).to_string())
        print("\nsplit (knows = random_field right both times):")
        print("  ", verdict(df, "group"))
        print("split strict (knows AND the no-title control is NOT right both times):")
        print("  ", verdict(df, "group_strict"))
        n_hard = int((df["knows_hard"] == True).sum())  # noqa: E712
        n_cb = int(df["knows_hard"].notna().sum())
        print(f"knows_hard (collaborator_swap right both times): {n_hard} of {n_cb} papers that have that mode")
    return df, table


def _one_line_result(df: pd.DataFrame) -> str:
    pct = lambda s: "not run" if s.isna().all() else f"{100 * s.mean():.0f}%"  # noqa: E731
    strict = "not measured" if (df["group_strict"] == "not_measured").all() \
        else str(int((df["group_strict"] == "knows_but_cant_say").sum()))
    return (f"open perfect {100 * df['perfect'].mean():.1f}%; random_field both-right {pct(df['mc_v1_all_correct'])}; "
            f"no_title control {pct(df['mc_no_title_all_correct'])}; knows-but-can't-say "
            f"{int((df['group'] == 'knows_but_cant_say').sum())} (plain rule) / {strict} (strict rule)")


def _auto_sentences(df: pd.DataFrame) -> list[str]:
    n = len(df)
    kb = int((df["group"] == "knows_but_cant_say").sum())
    s = [f"Open question: the model gave the exact author list for {100 * df['perfect'].mean():.1f}% of the {n} papers "
         f"(mean HR2 {df['hr2'].mean():.2f}).",
         f"Multiple choice: random_field was right in both shuffles for {100 * df['mc_v1_all_correct'].mean():.0f}% of the papers"
         + ("; the no-title control was not run." if df["mc_no_title_all_correct"].isna().all() else
            f", but the no-title control (same options, title hidden) was still right for "
            f"{100 * df['mc_no_title_all_correct'].mean():.0f}%, so part of that is guessing from the look of the options.")]
    if (df["group_strict"] == "not_measured").all():
        s.append(f"Knows-but-can't-say papers: {kb} by the plain rule (strict rule not measured).")
    else:
        s.append(f"Knows-but-can't-say papers: {kb} by the plain rule and "
                 f"{int((df['group_strict'] == 'knows_but_cant_say').sum())} by the strict rule (the title was needed).")
    return s


def refresh_run(run_dir: str | Path, df: pd.DataFrame | None = None, pack_raw: bool = False) -> dict:
    """Bring ``run.json`` and ``README.md`` of a run up to date with its
    result files (writing run.json of a folder in data/runs/ rebuilds
    data/INDEX.md). With ``pack_raw=True`` also read the raw
    OpenRouter responses of this run from the cache: sum the token usage and
    cost, and pack them into ``raw.tar.gz`` (checked after writing)."""
    from collections import Counter

    run_dir = Path(run_dir)
    cfg = load_config()
    mc, op = read_jsonl(run_dir / MC_FILE), read_jsonl(run_dir / OPEN_FILE)
    card = runs.read_run_card(run_dir) or {}
    settings = card.get("settings", {})
    modes = [m for m in cfg["prepare"]["mc_modes"] if any(r["mode"] == m for r in mc)]
    n_shuffles = int(settings.get("n_shuffles", cfg["filter"]["n_shuffles"]))

    # how many requests this run should have made for the modes it has
    papers = load_candidate_papers(settings.get("limit"))
    items = load_mc_items(modes) if modes else {}
    expected = len(papers) + sum(n_shuffles for p in papers for m in modes if p["paper_id"] in items.get(m, {}))
    n_ok = len(mc) + len(op)

    inputs = [runs.file_entry(prepared_dir() / PAPERS_FILE)] + [
        runs.file_entry(mc_file(m)) for m in modes if mc_file(m).exists()]
    fields = {
        "date": card.get("date", runs.today()), "step": STAGE,
        "backend": settings.get("backend", card.get("backend")), "model": settings.get("model", card.get("model")),
        "providers": dict(Counter((r.get("provider") or "not recorded") for r in mc + op).most_common()),
        "decoding": settings.get("decoding"),
        "mc_modes": modes, "n_shuffles": n_shuffles,
        "n_papers": len({r["paper_id"] for r in op}),
        "requests": {"ok": n_ok, "failed_or_not_run": max(expected - n_ok, 0), "expected": expected},
        "inputs": inputs,
        "prompts": [runs.file_entry(prompt_path(f)) for f in PROMPT_FILES],
        "status": "complete" if n_ok >= expected else "partial",
    }

    if pack_raw:
        keys = sorted({r["cache_key"] for r in mc + op if r.get("cache_key")})
        files = [cache_dir() / f"{k}.json" for k in keys]
        present = [f for f in files if f.exists()]
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}
        for f in present:
            u = (json.loads(f.read_text(encoding="utf-8")).get("usage") or {})
            usage["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
            usage["completion_tokens"] += int(u.get("completion_tokens") or 0)
            usage["cost_usd"] += float(u.get("cost") or 0.0)
        usage["cost_usd"] = round(usage["cost_usd"], 4)
        usage["note"] = "summed from the 'usage' field of the raw responses (as billed by OpenRouter)"
        fields["usage"] = usage
        if present:
            fields["raw"] = {**pack_raw_files(run_dir, present), "missing_in_cache": len(files) - len(present)}

    if df is None:
        df = paper_groups(run_dir)
    if not df.empty:
        fields["one_line_result"] = card.get("one_line_result_manual") or _one_line_result(df)
        fields["result_sentences"] = card.get("result_sentences_manual") or _auto_sentences(df)

    card = runs.write_run_card(run_dir, **fields)    # real runs: also rebuilds data/INDEX.md
    write_run_readme(run_dir, card)
    return card


_MC_COLUMNS = """| Key | Meaning |
|-----|---------|
| `paper_id` | Paper id (same as in `data/prepared/papers_9108.csv`). |
| `mode` | Which multiple-choice construction: `random_field`, `same_field_swap`, `no_title` or `collaborator_swap`. |
| `shuffle` | 0 = options in the stored order; 1 = options shuffled so the correct letter moves. `no_title` uses the same shuffle as `random_field`. |
| `order` | The original option indexes in the order shown. `[2,0,3,1]` means stored option 2 was shown as A. |
| `correct_label` | The correct letter after the shuffle. |
| `probs` | Probability of each letter A-D. Local runs: from the model's next-token distribution. OpenRouter: from first-token logprobs, or empty (`null`) when the provider gives none. |
| `chosen` | The letter the model picked (`null` if no letter was found; counted as wrong). |
| `correct` | 1 if `chosen` equals `correct_label`, else 0. |
| `prob_correct` | `probs[correct_label]`, or `null`. |
| `answer_text` | OpenRouter: the raw text answer. Local: `null`. |
| `provider` | OpenRouter: the company that served this request (it can differ between requests). Local: `null`. |
| `cache_key` | OpenRouter: name of the raw response file (`raw/<cache_key>.json` inside `raw.tar.gz`). Local: `null`. |
"""

_OPEN_COLUMNS = """| Key | Meaning |
|-----|---------|
| `paper_id` | Paper id. |
| `citation_bin` | Citation bin of the paper (`0-2` ... `4097+`). |
| `generated_text` | The model's raw answer to the open question. |
| `provider`, `cache_key` | As in `mc_results.jsonl`. |
| `m` | Matched: true authors the model named correctly. |
| `h` | Hallucinated: names the model gave that are not true authors. |
| `u` | Unretrieved: true authors the model did not give. |
| `hr2` | (h + u) / (m + h + u). 0 = perfect, 1 = nothing right. Above 0.5 = "can't say". |
| `hr4` | h / (m + h): share of the model's names that are made up. `null` if it gave no names. |
| `hr5` | u / (m + u): share of the true authors that were missed. |
| `perfect` | 1 if the answer is exactly the true list (h = 0 and u = 0). |
| `n_names` | Number of names in the answer. |
| `matched`, `hallucinated`, `unretrieved` | The names behind m, h and u. |
"""

_GROUP_COLUMNS = """| Column | Meaning |
|--------|---------|
| `paper_id`, `title`, `year`, `field`, `citations`, `citation_bin`, `n_authors` | The paper (from `data/prepared/papers_9108.csv`). |
| `mc_v1_acc`, `mc_v1_all_correct` | `random_field`: share of its questions answered right, and 1 if right in EVERY shuffle. |
| `mc_v2_acc`, `mc_v2_all_correct` | The same for `same_field_swap`. Empty if not run. |
| `mc_no_title_acc`, `mc_no_title_all_correct` | The same for the `no_title` control. Empty if not run. |
| `mc_collab_acc`, `mc_collab_all_correct` | The same for `collaborator_swap`. Empty if the paper has no such question. |
| `generated_text`, `m`, `h`, `u`, `hr2`, `hr4`, `hr5`, `perfect`, `n_names` | The open answer and its score (from `open_results.jsonl`). |
| `knows` | True if `random_field` was right in every shuffle. |
| `cant_say` | True if `hr2` > 0.5. |
| `group` | Plain rule: `knows_but_cant_say`, `knows_and_says` or `does_not_know` (built from `knows` and `cant_say`). |
| `knows_strict` | True if `knows` AND the `no_title` control was NOT right in every shuffle (the model needed the title). Empty if the control was not run. |
| `knows_hard` | True if `collaborator_swap` was right in every shuffle. Empty if not run for this paper. |
| `group_strict` | Strict rule: like `group` but built from `knows_strict`; `not_measured` without the control. |
"""

_BIN_COLUMNS = """| Column | Meaning |
|--------|---------|
| `bin` | Citation bin; the last row `all` is every paper. |
| `n` | Number of papers. |
| `mc_v1_acc` | `random_field`: share of single questions answered right. |
| `mc_v1_both_right_%` | `random_field`: % of papers right in both shuffles. |
| `mc_v2_both_right_%`, `mc_no_title_both_right_%`, `mc_collab_both_right_%` | The same for the other modes (empty if not run). |
| `n_collab` | Papers that have a `collaborator_swap` question. |
| `open_perfect_%` | % of papers whose open answer is exactly the true list. |
| `mean_hr2` | Mean HR2 of the open answers. |
| `n_knows_but_cant_say` | Papers in that group by the plain rule. |
| `n_kbcs_strict` | The same by the strict rule. |
| `n_knows_hard` | Papers that pass `collaborator_swap` in both shuffles. |
"""


def write_run_readme(run_dir: str | Path, card: dict | None = None) -> Path:
    """Write the run's README.md: the question, the result, every file and
    every column, and one full sample prompt per MC mode plus the open one."""
    run_dir = Path(run_dir)
    card = card or runs.read_run_card(run_dir) or {}
    mc, op = read_jsonl(run_dir / MC_FILE), read_jsonl(run_dir / OPEN_FILE)
    L = [f"# Run `{card.get('run_id', run_dir.name)}`", "",
         "This file is written by the code (`elm.stages.filter.report.write_run_readme`). Do not edit it by hand: "
         "it is rebuilt by `scripts/filter/summarize.py`. All settings are in `run.json`.", "",
         "## The question this run answers", "",
         f"For the model **{card.get('model')}** (through {card.get('backend')}): which of the candidate papers does it "
         "**know** (it picks the true author list in a multiple-choice question, asked twice with shuffled options) and "
         "which can it **say** (it writes the authors when asked openly)? The papers it knows but cannot say are the "
         "ones we later try to fix with steering.", "",
         "## Result in 3 sentences", ""]
    L += [f"{i}. {s}" for i, s in enumerate(card.get("result_sentences") or ["Not summarised yet: run `scripts/filter/summarize.py`."], 1)]
    req, usage, raw = card.get("requests", {}), card.get("usage"), card.get("raw")
    L += ["", "## The run in numbers", "",
          f"- Papers: {card.get('n_papers')} | MC modes: {', '.join(card.get('mc_modes') or []) or 'none'} | shuffles per mode: {card.get('n_shuffles')}",
          f"- Requests: {req.get('ok')} answered, {req.get('failed_or_not_run')} failed or not run (expected {req.get('expected')}) -> status: {card.get('status')}",
          f"- Providers that served the requests: {card.get('providers')}"]
    if usage:
        L.append(f"- Tokens: {usage['prompt_tokens']:,} in, {usage['completion_tokens']:,} out | cost: ${usage['cost_usd']:.2f}")
    L += ["", "## Files", "",
          "| File | What it is | One row / line is |", "|------|------------|-------------------|",
          "| `run.json` | The run card: model, settings, providers, token usage, input files and prompt files with their sha256, code version, torch / transformers versions and GPU. | (one JSON object) |",
          "| `README.md` | This file. | |",
          f"| `{MC_FILE}` | Every multiple-choice answer. | one question asked once (paper x mode x shuffle) |",
          f"| `{OPEN_FILE}` | Every open-question answer with its score. | one paper |",
          f"| `{GROUPS_FILE}` | Everything about each paper in one row, with its group. | one paper |",
          f"| `{BINS_FILE}` | Summary per citation bin. | one citation bin |"]
    if raw:
        L.append(f"| `raw.tar.gz` | The raw, unchanged OpenRouter responses of this run ({raw['n_files']:,} JSON files, "
                 f"{raw['bytes'] / 1e6:.0f} MB, checked after packing). Unpack with `tar -xzf raw.tar.gz`. | one request |")
    if (run_dir / "run.log").exists():
        L.append("| `run.log` | What the script printed while running (progress, warnings). | |")
    L += ["", f"### Columns of `{MC_FILE}`", "", _MC_COLUMNS,
          f"### Columns of `{OPEN_FILE}`", "", _OPEN_COLUMNS,
          f"### Columns of `{GROUPS_FILE}`", "", _GROUP_COLUMNS,
          f"### Columns of `{BINS_FILE}`", "", _BIN_COLUMNS,
          "## Sample prompts (complete, exactly as sent)", "",
          "One example per multiple-choice mode and one open question, all for the same paper. "
          "Hosted models get these as chat messages; a local model gets them wrapped in its chat template.", ""]
    if op:
        by_id = {p["paper_id"]: p for p in load_candidate_papers()}
        first = next((r for r in mc if r["shuffle"] == 0), None)
        paper = by_id.get(first["paper_id"] if first else op[0]["paper_id"])
        if paper:
            L += [f"Paper: `{paper['paper_id']}` -- true authors: {', '.join(paper['authors'])}", ""]
            for mode in card.get("mc_modes") or []:
                rec = next((r for r in mc if r["paper_id"] == paper["paper_id"] and r["mode"] == mode and r["shuffle"] == 0), None)
                item = load_mc_items([mode]).get(mode, {}).get(paper["paper_id"])
                if not rec or not item:
                    continue
                q = mc_question_text(mode, paper, [item["options"][i] for i in rec["order"]])
                L += [f"### MC mode `{mode}` (shuffle 0) -- one user message", "", "```text", q.rstrip("\n"), "```", "",
                      f"Correct: {rec['correct_label']} | the model answered: {rec['chosen']}", ""]
            msgs = open_messages(paper["title"], paper["year"])
            ans = next((r["generated_text"] for r in op if r["paper_id"] == paper["paper_id"]), None)
            L += ["### Open question -- a system message and a user message", "", "```text",
                  f"[system] {msgs[0]['content']}", f"[user]   {msgs[1]['content']}", "```", "",
                  f"The model answered: `{ans}`", ""]
    out = run_dir / "README.md"
    out.write_text("\n".join(L).rstrip("\n") + "\n", encoding="utf-8")
    return out
