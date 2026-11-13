"""Step 1 of CAA-2 (caa2/docs/designdoc.md): the pairs file. ``run_pairs`` reads the experiment file, the copied inputs
(the papers, Step 1's open answers, the split), selects the papers of the asked parts and groups, writes one row per
paper (writing.pair_texts plus the split's and Step 1's columns, results.PAIR_COLUMNS) and the summary, and completes
the run ``data/runs/pairs/<date>_<model>_<tag>/`` through shared_core.common.runs. CPU only: the model's tokenizer
is loaded for the chat template and the token counts, the model is not.

Refused: an experiment file with a key missing or unknown, a part or group the split does not have, a selected paper
without a Step 1 row or a Step 1 row of a paper twice (no silent fallback), a run folder with other settings.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import yaml
from shared_core.authorship.names import SEPARATOR
from shared_core.authorship.papers import load_papers
from shared_core.authorship.questions.open import PROMPT_FILE
from shared_core.common.config import ConfigError, check_keys, model_spec, path, prompt_path
from shared_core.common.files import read_jsonl, sha256_file, write_jsonl, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, default_tag, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, run_ref, write_run_card)
from shared_core.llm.loading import model_identity, weights_revision

from .results import (ALL, CORRECTION, CORRECTION_COLUMNS, PAIR_COLUMNS, PAIRS_FILE, STEP, SUMMARY_COLUMNS, SUMMARY_FILE,
                      Y_MINUS, Y_PLUS, run_readme)
from .writing import StaleCorrection, lost_surname, pair_texts

FOLDER = Path(__file__).resolve().parents[3]                 # caa2/
EXPERIMENTS_DIR = FOLDER / "config" / "experiments"
INPUTS = ("inputs",)                                          # under data/: the copied input files (data.md)
KEYS = ("description", "step", "model", "tag", "papers", "open_results", "split", "corrections", "parts", "groups")
SPLIT_COLUMNS = ("paper_id", "citation_bin", "group", "block_id", "part")
OPEN_COLUMNS = ("paper_id", "generated_text", "finish_reason", "parse_class", "names", "m", "h", "u", "hr2")
SPLIT_COLUMNS_OUT = ("group", "part", "block_id")
OPEN_COLUMNS_OUT = ("finish_reason", "parse_class", "m", "h", "u", "hr2")


def experiment_file(name: str | Path) -> Path:
    """An experiment file given as a path, or by its name in caa2/config/experiments/; absolute, so run.json names
    exactly the file read."""
    p = Path(name)
    if p.is_file():
        return p.resolve()
    q = EXPERIMENTS_DIR / p.name
    if q.is_file():
        return q
    raise ConfigError(f"no experiment file {name} (nor {q})")


def load_experiment(name: str | Path) -> dict:
    """The settings of a pairs experiment file: every key of KEYS present, none other (the code holds no default);
    ``step`` pairs; ``parts`` a non-empty list of split parts; ``groups`` a non-empty list of groups or null (all);
    ``model`` a key of models.yaml. Returns the settings with ``file`` (the absolute path read)."""
    file = experiment_file(name)
    exp = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    check_keys(exp, KEYS, file.name)
    missing = [k for k in KEYS if k not in exp]
    if missing:
        raise ConfigError(f"{file.name}: missing keys {missing} (every key is required)")
    blank = [k for k in ("description", "tag", "papers", "open_results", "split", "corrections") if not isinstance(exp[k], str) or not exp[k].strip()]
    if blank:
        raise ConfigError(f"{file.name}: {blank} must be non-empty text")
    if exp["step"] != STEP:
        raise ConfigError(f"{file.name}: step is {exp['step']!r}, this is the {STEP!r} step")
    if not (isinstance(exp["parts"], list) and exp["parts"] and all(isinstance(p, str) for p in exp["parts"])):
        raise ConfigError(f"{file.name}: parts must be a non-empty list of split parts, e.g. [build]")
    if exp["groups"] is not None and not (isinstance(exp["groups"], list) and exp["groups"]
                                          and all(isinstance(g, str) for g in exp["groups"])):
        raise ConfigError(f"{file.name}: groups must be null (every group) or a non-empty list, e.g. [known]")
    model_spec(exp["model"])                                   # a key of models.yaml, else ConfigError
    return {**exp, "file": file}


def input_file(exp: dict, key: str) -> Path:
    """The copied input the experiment names under data/inputs/ (data.md: never the root's data/)."""
    return path("data").joinpath(*INPUTS, exp[key])


def corrections_file(exp: dict) -> Path:
    """The hand-written corrections table the experiment names, under caa2/config/ (edited by hand, so not a copied
    input of data/inputs/; run.json records its sha256)."""
    return FOLDER / "config" / exp["corrections"]


def load_split(file: Path) -> pd.DataFrame:
    """split.csv (SPLIT_COLUMNS); refused without them or with a paper twice."""
    df = pd.read_csv(file, dtype={"paper_id": str, "citation_bin": str, "group": str, "part": str})
    missing = [c for c in SPLIT_COLUMNS if c not in df.columns]
    if missing:
        raise RunConfigError(f"{file}: a split has the columns {SPLIT_COLUMNS}; missing {missing}")
    if df["paper_id"].duplicated().any():
        raise RunConfigError(f"{file}: a paper is in the split twice")
    return df


def load_open_rows(file: Path) -> dict[str, dict]:
    """Step 1's open answers by paper (OPEN_COLUMNS); refused when a row lacks one or a paper has two rows."""
    rows, out = read_jsonl(file), {}
    for r in rows:
        missing = [c for c in OPEN_COLUMNS if c not in r]
        if missing:
            raise RunConfigError(f"{file}: the open row of paper {r.get('paper_id')!r} lacks {missing}")
        if r["paper_id"] in out:
            raise RunConfigError(f"{file}: paper {r['paper_id']} has two open rows")
        out[r["paper_id"]] = r
    return out


def load_corrections(file: Path, paper_ids: set[str]) -> dict[str, dict[str, dict]]:
    """The hand corrections of rewritten values (CORRECTION_COLUMNS; the user, 2026-11-12: every one-off fix in one
    table the build applies, so the data stay reproducible): ``{paper_id: {side: row}}``. Refused: other columns, a
    side other than y_plus / y_minus, a paper not in the papers file, a paper and side twice, an empty ``reason``
    (``produced`` and ``corrected`` may be empty: no rewritable names before or after)."""
    df = pd.read_csv(file, dtype=str, keep_default_na=False)
    if tuple(df.columns) != CORRECTION_COLUMNS:
        raise RunConfigError(f"{file}: the columns are {CORRECTION_COLUMNS}, not {tuple(df.columns)}")
    out: dict[str, dict[str, dict]] = {}
    for r in df.to_dict("records"):
        if r["side"] not in (Y_PLUS, Y_MINUS):
            raise RunConfigError(f"{file}: paper {r['paper_id']}: side must be {Y_PLUS} or {Y_MINUS}, not {r['side']!r}")
        if r["paper_id"] not in paper_ids:
            raise RunConfigError(f"{file}: paper {r['paper_id']} is not in the papers file")
        if not r["reason"]:
            raise RunConfigError(f"{file}: paper {r['paper_id']}, {r['side']}: the reason must be given")
        if r["side"] in out.setdefault(r["paper_id"], {}):
            raise RunConfigError(f"{file}: paper {r['paper_id']}, {r['side']} is corrected twice")
        out[r["paper_id"]][r["side"]] = r
    return out


def select_papers(papers: list[dict], split: pd.DataFrame, parts: list[str], groups: list[str] | None) -> list[tuple[dict, dict]]:
    """``(paper, its split row)`` for every paper of the asked parts (and groups, when given), in the papers file's
    order; a part or group the split does not have is refused (a misspelling would select nothing silently)."""
    for name, asked, have in (("part", parts, set(split["part"])), ("group", groups or [], set(split["group"]))):
        unknown = sorted(set(asked) - have)
        if unknown:
            raise RunConfigError(f"the split has no {name} {unknown}; it has {sorted(have)}")
    chosen = split[split["part"].isin(parts) & (split["group"].isin(groups) if groups else True)]
    by_id = {r["paper_id"]: r for r in chosen.to_dict("records")}
    return [(p, by_id[p["paper_id"]]) for p in papers if p["paper_id"] in by_id]


def build_rows(tokenizer, selected: list[tuple[dict, dict]], open_rows: dict[str, dict],
               corrections: dict[str, dict[str, dict]] | None = None) -> list[dict]:
    """One row per selected paper, the columns of PAIR_COLUMNS in order, the corrections table applied (writing
    .corrected; a stale one is refused); a selected paper without a Step 1 row is refused (every build paper was
    answered in Step 1). Refused too, after the corrections: a rewritten name on either side whose surname is only
    initials (writing.lost_surname: "F. P", "D. H."), naming every such paper, side and name, so the table gets a row
    instead of the file a wrong rewriting."""
    out, lost = [], []
    for paper, s in selected:
        r = open_rows.get(paper["paper_id"])
        if r is None:
            raise RunConfigError(f"paper {paper['paper_id']} ({paper['title'][:40]!r}) has no Step 1 open row")
        try:
            texts = pair_texts(tokenizer, paper, r, (corrections or {}).get(paper["paper_id"]))
        except StaleCorrection as e:
            raise RunConfigError(f"the corrections table is stale: {e}") from None
        row = {"paper_id": paper["paper_id"], "title": paper["title"], "year": paper["year"],
               "citation_bin": paper["citation_bin"], "field": paper["field"],
               **{c: s[c] for c in SPLIT_COLUMNS_OUT}, **texts,
               **{c: r[c] for c in OPEN_COLUMNS_OUT}, "n_authors": len(paper["authors"]),
               "n_y_minus_names": len(r["names"])}
        row["block_id"] = int(row["block_id"])
        for side in (Y_PLUS, Y_MINUS):
            bad = [n for n in row[f"{side}_rewritten"].split(SEPARATOR) if n and lost_surname(n)]
            if bad:
                lost.append(f"{paper['paper_id']} {side}: {bad}")
        out.append({c: row[c] for c in PAIR_COLUMNS})
    if lost:
        raise RunConfigError(f"{len(lost)} rewritten side(s) lost a surname (a name that is only initials); correct them in "
                             f"config/rewrite_corrections.csv:\n  " + "\n  ".join(lost))
    return out


def bin_key(b: str) -> tuple[int, str]:
    """Sorts citation bins by their lower edge: 0-2, 3-4, ..., 4097+; ``all`` last."""
    m = re.match(r"\d+", b)
    return (int(m.group()) if m else 10**9, b)


def summarize(rows: list[dict]) -> pd.DataFrame:
    """SUMMARY_COLUMNS per citation bin and group, then per group over every bin (citation_bin all), then over all."""
    df = pd.DataFrame(rows, columns=list(PAIR_COLUMNS))

    def counts(sub: pd.DataFrame) -> dict:
        return {"n": len(sub), "n_m0": int((sub["m"] == 0).sum()), "n_cut_off": int((sub["parse_class"] == "cut_off").sum()),
                "n_no_names": int((sub["n_y_minus_names"] == 0).sum()), "n_styles_differ": int(sub["styles_differ"].sum()),
                "n_same_text": int(sub["same_text"].sum()), "n_dup_y_minus": int((sub["n_dup_y_minus"] > 0).sum()),
                "n_dup_rewriting": int((sub["n_dup_rewriting"] > 0).sum()), "n_repaired": int((sub["y_minus_repairs"] != "").sum()),
                "n_no_rewritten": int(((sub["n_y_minus_names"] > 0) & (sub["y_minus_rewritten"] == "")).sum()),
                "n_corrected": int(((sub["y_plus_rewrite_source"] == CORRECTION) | (sub["y_minus_rewrite_source"] == CORRECTION)).sum())}

    bins, groups = sorted(set(df["citation_bin"]), key=bin_key), sorted(set(df["group"]))
    out = [{"citation_bin": b, "group": g, **counts(df[(df["citation_bin"] == b) & (df["group"] == g)])}
           for b in bins for g in groups if ((df["citation_bin"] == b) & (df["group"] == g)).any()]
    out += [{"citation_bin": ALL, "group": g, **counts(df[df["group"] == g])} for g in groups]
    out.append({"citation_bin": ALL, "group": ALL, **counts(df)})
    return pd.DataFrame(out, columns=list(SUMMARY_COLUMNS))


def tokenizer_identity(tokenizer) -> dict:
    """What says which tokenizer rendered the texts, as Step 1 recorded its model: ``tokenizer`` (the name it was
    loaded by), ``tokenizer_revision`` (the Hugging Face cache snapshot's commit, shared_core.llm.loading
    .weights_revision; None for a tokenizer without a name) and ``chat_template_sha256`` (llm.loading.model_identity)."""
    name = getattr(tokenizer, "name_or_path", None)
    return {"tokenizer": name, "tokenizer_revision": weights_revision(name),
            "chat_template_sha256": model_identity(None, tokenizer)["chat_template_sha256"]}


def load_tokenizer(model_key: str):
    """The tokenizer of models.yaml's model (its chat template and vocabulary; the weights are not loaded)."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_spec(model_key)["hf_id"])


def run_pairs(exp_name: str | Path, limit: int | None = None, tag: str | None = None,
              accept_code_change: str | None = None, tokenizer=None) -> Path:
    """The pairs run of an experiment file (module docstring): the first ``limit`` selected papers with --limit (tag
    ``<tag>-smoke<N>``), the folder ``data/runs/pairs/<date>_<model>_<tag>/``; the same command again on a complete
    run does nothing. Returns the run folder."""
    exp = load_experiment(exp_name)
    papers_file, open_file, split_file = (input_file(exp, k) for k in ("papers", "open_results", "split"))
    corr_file = corrections_file(exp)
    papers = load_papers(papers_file)
    corrections = load_corrections(corr_file, {p["paper_id"] for p in papers})
    selected = select_papers(papers, load_split(split_file), exp["parts"], exp["groups"])
    if limit is not None:
        default_tag(limit)                                     # refuses a limit below 1
        selected = selected[:limit]
    run_tag = tag or (exp["tag"] if limit is None else f"{exp['tag']}-{default_tag(limit)}")
    run_dir = new_run_dir(STEP, exp["model"], run_tag)
    tokenizer = tokenizer if tokenizer is not None else load_tokenizer(exp["model"])
    settings = {"model": exp["model"], **tokenizer_identity(tokenizer),
                "papers_file": file_entry(papers_file)["file"], "papers_sha256": sha256_file(papers_file),
                "open_results_file": file_entry(open_file)["file"], "open_results_sha256": sha256_file(open_file),
                "split_file": file_entry(split_file)["file"], "split_sha256": sha256_file(split_file),
                "corrections_file": file_entry(corr_file)["file"], "corrections_sha256": sha256_file(corr_file),
                "parts": list(exp["parts"]), "groups": exp["groups"], "limit": limit, "n_papers": len(selected),
                "prompt_sha256": sha256_file(prompt_path(PROMPT_FILE))}
    if finished_with_settings(run_dir, settings):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings, accept_code_change=accept_code_change)
    rows = build_rows(tokenizer, selected, load_open_rows(open_file), corrections)    # a stale correction refuses before any card
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   inputs=[file_entry(f) for f in (papers_file, open_file, split_file, corr_file)], expected={STEP: len(selected)},
                   upstream_runs=[])
    applied = sum((r["y_plus_rewrite_source"] == CORRECTION) + (r["y_minus_rewrite_source"] == CORRECTION) for r in rows)
    n_table = sum(len(v) for v in corrections.values())
    write_jsonl(run_dir / PAIRS_FILE, rows)
    summarize(rows).to_csv(run_dir / SUMMARY_FILE, index=False)
    written = {STEP: len(rows)}
    output_sha256 = {f: sha256_file(run_dir / f) for f in (PAIRS_FILE, SUMMARY_FILE)}   # pairs.jsonl is not in git: a copy is checked against this
    card = write_run_card(run_dir, written=written, corrections_applied=applied, corrections_unused=n_table - applied,
                          output_sha256=output_sha256)
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    print(f"[{STEP}] {run_ref(run_dir)} complete: {written}")
    return run_dir
