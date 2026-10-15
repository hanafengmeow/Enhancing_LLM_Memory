"""Writing a measure run (plan v3 step 1): the per-paper table, bin_table.csv, run.json (status from
the counts the runner expected; it also rebuilds data/INDEX.md) and README.md. No label is given here:
recall levels, outcomes and groups are the label stage's job (stages/label/). A finished run under
data/runs/ is never rewritten (pipeline.rebuild_check compares a rebuild in a temporary folder).
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from ....authorship.metrics.panel import CUT_OFF, REFUSAL
from ....authorship.names import shown_names
from ....authorship.papers import load_candidate_papers
from ....authorship.questions.mc4 import mc4_text
from ....authorship.questions.open import open_messages
from ....common import runs
from ....common.config import load_config, prompt_path
from ....common.files import read_jsonl
from ...prepare.results import papers_file
from ..results import BINS_FILE, MC_FILE, NOISE_FILE, OPEN_FILE, STAGE, load_measure_open, load_noise_rows
from .run import KINDS, PROMPT_FILES


def summarize_measure(run_dir: str | Path, write: bool = True, verbose: bool = True):
    """The per-paper table and the per-bin table of a measure run; with ``write``, also bin_table.csv,
    run.json (complete when every expected row is there) and README.md. Returns ``(papers_df, bin_df)``."""
    run_dir = Path(run_dir)
    if write:
        runs.check_not_finished(run_dir)
    df = paper_table(run_dir)
    if df.empty:
        print(f"[filter] no open answers yet in {run_dir}")
        return df, pd.DataFrame()
    kinds = [k for k in KINDS if f"{k}_n_orders" in df.columns]
    table = bin_table(df, kinds)
    if write:
        table.round(4).to_csv(run_dir / BINS_FILE)
        card = refresh_card(run_dir, df, table, kinds)
        write_readme(run_dir, card, kinds)
    if verbose:
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 30)
        print(f"\n[filter] {run_dir}")
        print(table.round(3).to_string())
    return df, table


def mc_rows(run_dir: Path) -> list[dict]:
    """The multiple-choice rows of a measure run, one per (paper, kind, order_index): a key written twice
    (which a run must not do; ``row_counts`` reports it) counts once, its last row wins."""
    return list({(r["paper_id"], r["kind"], int(r["order_index"])): r for r in read_jsonl(run_dir / MC_FILE)}.values())


def row_counts(run_dir: Path) -> dict:
    """The rows written twice per file: raw lines minus distinct keys (papers for the open and noise
    files, (paper, kind, order_index) for the multiple choice). All 0 in a sound run."""
    raw_open, raw_mc, raw_noise = (read_jsonl(run_dir / f) for f in (OPEN_FILE, MC_FILE, NOISE_FILE))
    return {"open": len(raw_open) - len({r["paper_id"] for r in raw_open}),
            "mc": len(raw_mc) - len(mc_rows(run_dir)),
            "noise": len(raw_noise) - len({r["paper_id"] for r in raw_noise})}


def paper_table(run_dir: Path) -> pd.DataFrame:
    """One row per paper with an open answer: its bin, the panel's scores, per kind the distinct orders
    asked and won and the mean letter mass (NaN without rows), and ``noise_changed`` (NaN if not
    re-answered)."""
    opens = load_measure_open(run_dir)
    if not opens:
        return pd.DataFrame()
    bins = {p["paper_id"]: p["citation_bin"] for p in load_candidate_papers()}
    rows = {o["paper_id"]: {"paper_id": o["paper_id"], "citation_bin": bins.get(o["paper_id"]),
                            **{k: o.get(k) for k in ("parse_class", "m", "h", "u", "hr2", "fa1", "first_is_any_true",
                                                     "exact", "n_names")}} for o in opens}
    for r in mc_rows(run_dir):
        row = rows.get(r["paper_id"])
        if row is None:
            continue
        k = r["kind"]
        row[f"{k}_n_orders"] = row.get(f"{k}_n_orders", 0) + 1
        row[f"{k}_n_correct"] = row.get(f"{k}_n_correct", 0) + int(r["correct"])
        row[f"{k}_mass_sum"] = row.get(f"{k}_mass_sum", 0.0) + float(r["mass"])
    for r in load_noise_rows(run_dir):
        if r["paper_id"] in rows:
            rows[r["paper_id"]]["noise_changed"] = int(r["changed"])
    df = pd.DataFrame(list(rows.values()))
    for k in KINDS:
        if f"{k}_n_orders" in df.columns:
            df[f"{k}_mass_mean"] = df[f"{k}_mass_sum"] / df[f"{k}_n_orders"]
    if "noise_changed" not in df.columns:
        df["noise_changed"] = math.nan
    return df


def bin_table(df: pd.DataFrame, kinds: list[str]) -> pd.DataFrame:
    """Per citation bin (plus ``all``): the open answers' rates and, per kind, the papers asked, the share
    of orders won, the share of papers right in every order and the mean letter mass; the noise re-run's
    papers and changed share. MEASURE_BIN_COLUMNS, with ``team_*`` repeated for every kind."""
    bins = [b for b in load_config()["prepare"]["bins"] if b in set(df["citation_bin"])]
    bins += sorted(b for b in set(df["citation_bin"].dropna()) - set(bins))
    pct = lambda s: 100 * s.mean() if s.notna().any() else math.nan  # noqa: E731
    rows = []
    for b in bins + ["all"]:
        g = df if b == "all" else df[df["citation_bin"] == b]
        row = {"bin": b, "n": len(g), "exact_%": pct(g["exact"]), "mean_hr2": g["hr2"].mean(), "fa1_%": pct(g["fa1"]),
               "first_any_true_%": pct(g["first_is_any_true"]), "refusal_%": 100 * (g["parse_class"] == REFUSAL).mean(),
               "cut_off_%": 100 * (g["parse_class"] == CUT_OFF).mean(), "mean_n_names": g["n_names"].mean()}
        for k in kinds:
            asked = g[g[f"{k}_n_orders"].notna()]
            n_orders = asked[f"{k}_n_orders"].sum()
            row.update({f"{k}_n": len(asked),
                        f"{k}_acc": asked[f"{k}_n_correct"].sum() / n_orders if n_orders else math.nan,
                        f"{k}_all_orders_%": pct(asked[f"{k}_n_correct"] == asked[f"{k}_n_orders"]) if len(asked) else math.nan,
                        f"{k}_mass_mean": asked[f"{k}_mass_sum"].sum() / n_orders if n_orders else math.nan})
        noise = g["noise_changed"].dropna()
        row.update({"noise_n": len(noise), "noise_changed_%": pct(noise)})
        rows.append(row)
    return pd.DataFrame(rows).set_index("bin")


# ── run.json and README.md ───────────────────────────────────────────────────

def is_complete(counts: dict, expected: dict, duplicates: dict) -> bool:
    """True when the distinct rows equal the runner's ``expected`` counts exactly (papers of the open and
    noise files; per kind, paper x order) and no row was written twice. Without ``expected`` (no runner
    card) nothing can be checked: False."""
    if not expected or any(duplicates.values()):
        return False
    exp_mc = expected.get("mc") or {}
    return (counts["open"] == expected.get("open") and counts["noise"] == expected.get("noise")
            and all(counts["mc"].get(k, 0) == n for k, n in exp_mc.items())
            and not set(k for k, n in counts["mc"].items() if n) - set(exp_mc))


def refresh_card(run_dir: Path, df: pd.DataFrame, table: pd.DataFrame, kinds: list[str]) -> dict:
    """run.json: the distinct counts against the runner's ``expected`` (status complete only when they are
    equal and no row is duplicated, ``is_complete``), the inputs and prompts with their sha256, and the
    result in one line and three sentences."""
    card = runs.read_run_card(run_dir) or {}
    settings, expected = card.get("settings", {}), card.get("expected") or {}
    n_mc = {k: int(df[f"{k}_n_orders"].sum()) for k in kinds}
    n_noise = int(df["noise_changed"].notna().sum())
    counts = {"open": len(df), "mc": n_mc, "noise": n_noise}
    duplicates = row_counts(run_dir)
    if any(duplicates.values()):
        print(f"[filter] WARNING: rows written twice in {run_dir.name}: {duplicates} (the last row of a key is "
              "used); the run stays partial")
    ok = is_complete(counts, expected, duplicates)
    a = table.loc["all"]
    inputs = [runs.file_entry(papers_file())] if papers_file().exists() else []
    inputs += [runs.file_entry(KINDS[k][1]()) for k in kinds if KINDS[k][1]().exists()]
    mc_text = "; ".join(f"{k}: all {int(settings.get('n_orders', 0))} orders right for {a[f'{k}_all_orders_%']:.1f}% "
                        f"(mean letter mass {a[f'{k}_mass_mean']:.2f})" for k in kinds) or "no multiple choice"
    noise_text = (f"Of the {n_noise} papers answered again at batch size {settings.get('noise_batch_size')}, "
                  f"{a['noise_changed_%']:.1f}% gave another text (batching noise)." if n_noise else
                  "No noise re-run.")
    fields = {
        "date": card.get("date", runs.today()), "step": STAGE, "backend": "local", "model": settings.get("model", card.get("model")),
        "decoding": settings.get("decoding"), "mc_kinds": kinds, "n_orders": settings.get("n_orders"),
        "n_papers": len(df), "requests": {"ok": counts, "expected": expected, "duplicate_rows": duplicates},
        "inputs": inputs,
        "prompts": [runs.file_entry(prompt_path(f)) for f in PROMPT_FILES],
        "status": "complete" if ok else "partial",
        "one_line_result": (f"open exact {a['exact_%']:.1f}%, mean HR2 {a['mean_hr2']:.2f}, FA@1 {a['fa1_%']:.1f}%; {mc_text}; "
                            f"noise changed {a['noise_changed_%']:.1f}% of {n_noise}" if n_noise else
                            f"open exact {a['exact_%']:.1f}%, mean HR2 {a['mean_hr2']:.2f}, FA@1 {a['fa1_%']:.1f}%; {mc_text}"),
        "result_sentences": [
            f"Open question: the model gave the exact author list for {a['exact_%']:.1f}% of the {len(df)} papers "
            f"(mean HR2 {a['mean_hr2']:.2f}); its first name was the first true author for {a['fa1_%']:.1f}% and any true "
            f"author for {a['first_any_true_%']:.1f}%; {a['refusal_%']:.1f}% refusals, {a['cut_off_%']:.1f}% cut off.",
            f"Multiple choice ({mc_text}).", noise_text],
    }
    return runs.write_run_card(run_dir, **fields)


_OPEN_COLUMNS = """| Key | Meaning |
|-----|---------|
| `paper_id` | Paper id (as in `data/prepared/papers_9108.csv`). |
| `generated_text` | The model's raw answer to the open question (greedy, at most `max_new_tokens` tokens). |
| `finish_reason` | `stop` (the model wrote an end-of-turn token) or `length` (cut by the token limit). |
| `n_tokens` | Tokens of the answer before the end token. |
| `parse_class` | `clean_list`, `preamble`, `refusal`, `empty` or `cut_off` (metrics/panel.py). |
| `names` | The names found in the answer after the stripping, in order. |
| `m`, `h`, `u`, `hr2` | Matched, hallucinated, unretrieved and HR2 = (h + u) / (m + h + u) (shared metrics). |
| `fa1`, `first_is_any_true` | 1 if the first name written is the first true author / any true author. |
| `exact` | 1 if h = 0 and u = 0. |
| `n_names` | Number of names in the answer. |
| `own_first_name` | The first name written, as "initial. surname" (the gap stage scores it as a candidate); `null` without a name. |
| `batch_id` | The batch (of `batch_size` prompts) this answer was generated in. |
"""
_MC_COLUMNS = """| Key | Meaning |
|-----|---------|
| `paper_id` | Paper id. |
| `kind` | The multiple-choice kind: `team` (the three wrong options are the real author lists of other papers); `team_b` (a second, independent draw of those lists, asked for the sampled papers of `mc_team_b.jsonl` only); `coauthor` (three lists that each replace the same author, never the first, by a real co-author of the first author, asked for the papers of `mc_coauthor.jsonl`). |
| `order_index` | Which of the stored orders (0-3: ABDC, BCAD, CDBA, DACB over the canonical options). |
| `order` | The canonical option shown as A, B, C, D; 0 is the true list. `[1, 2, 0, 3]` means the true list was C. |
| `correct_label` | The letter of the true list in this order. |
| `probs` | Probability of each letter A-D from the next-token distribution at the answer position ("A" and " A" summed). |
| `mass` | The four probabilities summed; low = the model does not answer with a letter. |
| `chosen` | The letter with the highest probability. |
| `correct` | 1 if `chosen` is `correct_label`. |
| `letter_token_probs` | Each letter token alone, keyed by its text (`"A"`, `" A"`, ...), 6 significant digits. |
| `top_tokens` | The {top_tokens} most probable next tokens (`mc_top_tokens` in run.json), `[token id, text, probability]` (6 significant digits): what the model writes instead when the mass is low. |
"""


def write_readme(run_dir: Path, card: dict, kinds: list[str]) -> Path:
    """README.md: the question, the result, the numbers, every file and column, one sample prompt per kind
    (order 0) and the open question, all for the first paper."""
    req = card.get("requests", {})
    mc_columns = _MC_COLUMNS.replace("{top_tokens}", str((card.get("settings") or {}).get("mc_top_tokens")))
    L = [f"# Run `{card.get('run_id', run_dir.name)}` -- filter, measure path (plan v3 step 1)", "",
         "This file is written by the code (`elm.stages.filter.measure.report.write_readme`). Do not edit it by hand; "
         "all settings are in `run.json`.", "",
         "## The question this run answers", "",
         f"For the model **{card.get('model')}** (local weights): what does it write when asked openly for the authors of "
         "each paper (scored with the metric panel), and does it pick the true author list among the real teams of three "
         f"other papers, in {card.get('n_orders')} orders of the options (kind `team_b`, when asked: the same with a second "
         "draw of the three teams, for the sampled papers; kind `coauthor`, when asked: three lists that each swap one author "
         "for a real co-author of the first author)? The label stage turns these rows into recall "
         "levels, outcomes and groups.", "",
         "## Result in 3 sentences", ""]
    L += [f"{i}. {s}" for i, s in enumerate(card.get("result_sentences") or [], 1)]
    L += ["", "## The run in numbers", "",
          f"- Papers: {card.get('n_papers')} | kinds: {', '.join(kinds) or 'none'} | orders per kind: {card.get('n_orders')}",
          f"- Rows: {req.get('ok')} (expected {req.get('expected')}; written twice: {req.get('duplicate_rows')}) "
          f"-> status: {card.get('status')}", "",
          "## Files", "",
          "| File | What it is | One row / line is |", "|------|------------|-------------------|",
          "| `run.json` | The run card: settings, expected and written counts, input and prompt files with their sha256, code version, torch / transformers versions and GPU. | |",
          "| `README.md` | This file. | |",
          f"| `{OPEN_FILE}` | Every open answer with the metric panel. | one paper |",
          f"| `{MC_FILE}` | Every multiple-choice order with its letter probabilities. | one paper x kind x order |",
          f"| `{NOISE_FILE}` | The noise re-run: some papers answered again at another batch size (`changed` = the text differs). | one paper |",
          f"| `{BINS_FILE}` | Summary per citation bin (last row `all`). | one citation bin |"]
    if (run_dir / "run.log").exists():
        L.append("| `run.log` | What the script printed while running. | |")
    L += ["", f"### Columns of `{OPEN_FILE}` (and of `{NOISE_FILE}`, plus `changed`)", "", _OPEN_COLUMNS,
          f"### Columns of `{MC_FILE}`", "", mc_columns,
          f"### Columns of `{BINS_FILE}`", "",
          "Explained in the Metrics table of `src/elm/stages/filter/README.md`.", "",
          "## Sample prompts (complete, as sent to the model inside its chat template)", ""]
    L += sample_prompts(run_dir, kinds)
    out = run_dir / "README.md"
    out.write_text("\n".join(L).rstrip("\n") + "\n", encoding="utf-8")
    return out


def sample_prompts(run_dir: Path, kinds: list[str]) -> list[str]:
    """The first paper's questions: each kind's order 0 (when its items are on this machine) and the open one."""
    opens = load_measure_open(run_dir)
    if not opens:
        return []
    first = opens[0]
    paper = next((p for p in load_candidate_papers() if p["paper_id"] == first["paper_id"]), None)
    if paper is None:
        return []
    L = [f"Paper: `{paper['paper_id']}` -- true authors: {', '.join(paper['authors'])}", ""]
    mc = [r for r in read_jsonl(run_dir / MC_FILE) if r["paper_id"] == paper["paper_id"] and r["order_index"] == 0]
    for kind in kinds:
        rec = next((r for r in mc if r["kind"] == kind), None)
        item = KINDS[kind][0]().get(paper["paper_id"]) if kind in KINDS else None
        if rec and item:
            q = mc4_text(paper["title"], paper["year"], [shown_names(item["options"][i]) for i in rec["order"]])
            L += [f"### Kind `{kind}`, order 0 -- one user message", "", "```text", q.rstrip("\n"), "```", "",
                  f"Correct: {rec['correct_label']} | the model answered: {rec['chosen']} (letter mass {rec['mass']:.2f})", ""]
    msgs = open_messages(paper["title"], paper["year"])
    L += ["### Open question -- a system message and a user message", "", "```text",
          f"[system] {msgs[0]['content']}", f"[user]   {msgs[1]['content']}", "```", "",
          f"The model answered: `{first['generated_text']}` ({first['parse_class']}, {first['finish_reason']})", ""]
    return L
