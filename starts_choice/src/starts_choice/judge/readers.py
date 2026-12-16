"""The judge step read by Claude subagents ("readers") instead of the paid judge: ``run_export`` and ``run_import``.

Added 2026-12-16 (the user: subagents read, on a cheaper model, instead of paying the hosted judge about 34 USD a
model). Used for starts_choice step 2 (judge, designdoc.md) on the models added that day: Llama 3.1 8B, Mistral Small
3.2 24B, Qwen3 14B and Llama 3.3 70B. The runs of Qwen3-32B and Qwen2.5-72B keep their paid judge runs; nothing of
pipeline.py, results.py or the earlier runs changes.

How it differs from the paid judge (pipeline.run_judge):

| | paid judge (pipeline.py) | readers (this file) |
|---|---|---|
| who reads | a hosted model through OpenRouter, one call a paper | Claude subagents, one a batch of papers, launched by the session |
| what is read | every candidate | only the candidates the rule (screen.py) does not clear as a clean list of names |
| the cleared candidates | read like the others | labelled names by the rule, source "rule" |
| the labels and their meaning | results.LABELS | the same four, the same definitions (config/prompts/judge_readers_v1.txt) |
| the run | data/runs/judge/<date>_<model>_<tag>/ | the same place and the same verdict columns, plus per candidate its source and per paper the counts |

So the lists step reads a readers run exactly as a paid one (lists.pipeline.check_judge: the same answer runs, pool and
no limit).

The steps:
1. ``run_export``: the candidates the rule does not clear, grouped into batches of whole papers (a paper is never split,
   so one reader sees all of a paper's uncleared candidates and no two readers label the same candidate), written to
   ``data/cache/judge_readers/<model>_<tag>/batch_NNN.jsonl`` with ``manifest.json`` (not in git). A reader is sent
   the candidates' texts only: no title, no true authors. The same command again changes nothing; other settings on
   an existing folder are refused, so labels already written are never orphaned.
2. The readers (one subagent a batch, the session launches them): each reads ``config/prompts/<prompt>`` and its batch
   and writes only its own ``labels_NNN.jsonl`` beside it. One writer a file: no lock is needed.
3. ``run_import``: every batch's labels checked (check_labels: every item exactly once, a known label, the names of a
   names_plus_text candidate present and each found in its text, no names on another label; the batch file as
   exported, by sha256), then the run written: ``verdicts.jsonl`` (one row a paper, the paid judge's columns plus
   ``label_sources`` and the counts), ``readers.jsonl`` (one row per candidate read: what its reader wrote, raw).
   Anything wrong stops the import and names the batch and item; nothing is guessed.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml
from shared_core.common.config import ConfigError, check_keys, model_spec, path
from shared_core.common.files import compress_jsonl, iter_jsonl_resume, sha256_file, write_text_atomic
from shared_core.common.runs import (COMPLETE, STARTED, RunConfigError, check_settings, default_tag, experiment_entry,
                                     file_entry, finished_with_settings, new_run_dir, read_run_card, run_ref, write_run_card)

from ..answer.results import load_inputs, load_shards
from .results import LABELS, NAMES, NAMES_PLUS_TEXT, STEP, VERDICT_COLUMNS, VERDICTS_FILE
from .screen import RULE, is_clean_list

FOLDER = Path(__file__).resolve().parents[3]                 # starts_choice/
EXPERIMENTS_DIR, PROMPTS_DIR = FOLDER / "config" / "experiments", FOLDER / "config" / "prompts"
WAY = "readers"
KEYS = ("description", "step", "way", "tag", "model", "answer_tag", "shards", "papers", "reader_model", "prompt",
        "batch_candidates")
READERS_FILE, MANIFEST = "readers.jsonl", "manifest.json"
RULE_SOURCE, READER_SOURCE = "rule", "reader"
LABEL_KEYS = ("item", "label", "names")
EXTRA_COLUMNS = {
    "label_sources": "per candidate: rule (cleared by screen.py as a clean list of names, labelled names) or reader",
    "n_names": "candidates labelled names", "n_names_plus_text": "candidates labelled names_plus_text",
    "n_no_names": "candidates labelled no_names (the model said it does not know, asked for more, or wrote no name)",
    "n_broken": "candidates labelled broken", "n_cleared": "candidates cleared by the rule", "n_read": "candidates read by a reader",
}
READER_COLUMNS = {
    "paper_id": "the paper", "candidate": "the candidate's place in the paper's pool, from 0",
    "batch": "the batch it was read in (batch_NNN.jsonl)", "item": "its item number in the batch",
    "text_sha256": "the sha256 of the text the reader was given",
    "label": "the label the reader wrote", "names": "the names it read out of a names_plus_text text; else null",
    "raw": "the reader's line as written",
}


class ReaderLabelsError(RuntimeError):
    """Labels that are missing, incomplete or do not fit their batch."""


def load_experiment(name: str | Path) -> dict:
    """Every key of KEYS present and none other (no default in code), each checked; returns them with ``file``."""
    p = Path(name)
    file = p.resolve() if p.is_file() else EXPERIMENTS_DIR / p
    if not file.is_file():
        raise ConfigError(f"no experiment file {name} (nor {file})")
    exp = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    check_keys(exp, KEYS, file.name)
    missing = [k for k in KEYS if k not in exp]
    if missing:
        raise ConfigError(f"{file.name}: missing keys {missing} (every key is required)")
    if exp["step"] != STEP:
        raise ConfigError(f"{file.name}: step is {exp['step']!r}, this is the {STEP!r} step")
    if exp["way"] != WAY:
        raise ConfigError(f"{file.name}: way is {exp['way']!r}; this file is for the readers ({WAY!r})")
    for k in ("shards", "batch_candidates"):
        if not isinstance(exp[k], int) or isinstance(exp[k], bool) or exp[k] < 1:
            raise ConfigError(f"{file.name}: {k} must be a whole number, at least 1")
    files = exp["papers"]
    if not (isinstance(files, list) and files and all(isinstance(f, str) and f.strip() for f in files) and len(set(files)) == len(files)):
        raise ConfigError(f"{file.name}: papers must be a list of different file names of data/inputs/")
    for k in ("description", "tag", "answer_tag", "reader_model", "prompt"):
        if not isinstance(exp[k], str) or not exp[k].strip():
            raise ConfigError(f"{file.name}: {k} must be non-empty text")
    if not (PROMPTS_DIR / exp["prompt"]).is_file():
        raise ConfigError(f"{file.name}: no prompt file {PROMPTS_DIR / exp['prompt']}")
    model_spec(exp["model"])                                   # the answer runs' model, a key of models.yaml
    return {**exp, "file": file}


def plan_batches(ids: list[str], to_read: dict[str, list[int]], batch_candidates: int) -> list[list[tuple[str, int]]]:
    """The batches, in the papers' order: whole papers are added until a batch holds at least ``batch_candidates``
    candidates, then the next batch starts (a paper is never split, so a batch may hold more). Papers with nothing to
    read are in no batch."""
    out, cur = [], []
    for pid in ids:
        cur += [(pid, k) for k in to_read[pid]]
        if len(cur) >= batch_candidates:
            out.append(cur)
            cur = []
    return out + ([cur] if cur else [])


def check_labels(items: list[dict], lines: list[str], where: str) -> list[dict]:
    """A reader's lines for its batch's ``items``, checked (module docstring, step 3): each line becomes
    ``{"item", "label", "names", "raw"}`` in the items' order. ReaderLabelsError lists every problem found."""
    texts = {it["item"]: it["text"] for it in items}
    got, problems = {}, []
    for n, line in enumerate((x for x in lines if x.strip()), 1):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            problems.append(f"line {n} is not a JSON line")
            continue
        if not isinstance(r, dict) or sorted(r) != sorted(LABEL_KEYS):
            problems.append(f"line {n}: keys must be {LABEL_KEYS}")
            continue
        item, label, names = r["item"], r["label"], r["names"]
        if item not in texts:
            problems.append(f"item {item} is not an item of the batch")
            continue
        if item in got:
            problems.append(f"item {item} is labelled twice")
            continue
        if label not in LABELS:
            problems.append(f"item {item}: unknown label {label!r}")
        elif label == NAMES_PLUS_TEXT:
            if not (isinstance(names, list) and names and all(isinstance(x, str) and x.strip() for x in names)):
                problems.append(f"item {item}: names_plus_text without names")
            else:
                problems += [f"item {item}: {x!r} is not in its text" for x in names if x not in texts[item]]
        elif names not in (None, []):
            problems.append(f"item {item}: {label} with names")
        got[item] = {"item": item, "label": label, "names": names if label == NAMES_PLUS_TEXT else None, "raw": line.strip()}
    problems += [f"item {i} has no label" for i in texts if i not in got]
    if problems:
        raise ReaderLabelsError(f"{where}: " + "; ".join(problems[:20]) + (f" (and {len(problems) - 20} more)" if len(problems) > 20 else ""))
    return [got[it["item"]] for it in items]


def verdict_rows(ids: list[str], texts: dict[str, list[str]], read: dict[tuple[str, int], dict], pool: str,
                 reader_model: str) -> list[dict]:
    """One row a paper in the paid judge's columns (results.VERDICT_COLUMNS) plus EXTRA_COLUMNS: a candidate the rule
    clears is names (source rule), any other takes its reader's label (``read[(paper, candidate)]``). ReaderLabelsError
    for an uncleared candidate without a reader's label."""
    rows = []
    for pid in ids:
        labels, names, sources, raws, batches = [], [], [], [], set()
        for k, text in enumerate(texts[pid]):
            if is_clean_list(text):
                labels.append(NAMES), names.append(None), sources.append(RULE_SOURCE)
                continue
            if (pid, k) not in read:
                raise ReaderLabelsError(f"{pid} candidate {k} is not a clean list and has no reader's label")
            r = read[(pid, k)]
            labels.append(r["label"]), names.append(r["names"]), sources.append(READER_SOURCE)
            raws.append(r["raw"]), batches.add(r["batch"])
        c = Counter(labels)
        rows.append({"paper_id": pid, "pool": pool, "n_candidates": len(labels), "labels": labels, "names": names,
                     "raw": json.dumps(raws, ensure_ascii=False) if raws else None, "judge_model": reader_model,
                     "response_id": None, "finish_reason": None, "usage": None, "attempts": 1,
                     "source": ("readers: " + ", ".join(f"batch_{b:03d}" for b in sorted(batches))) if batches else RULE_SOURCE,
                     "label_sources": sources, **{f"n_{lab}": c[lab] for lab in LABELS},
                     "n_cleared": sources.count(RULE_SOURCE), "n_read": sources.count(READER_SOURCE)})
        assert list(rows[-1])[:len(VERDICT_COLUMNS)] == list(VERDICT_COLUMNS)
    return rows


def _setup(exp_name, limit: int | None, tag: str | None) -> dict:
    """What export and import both need: the experiment, the papers, the answer runs, the texts, the settings."""
    exp = load_experiment(exp_name)
    papers_files = [path("data") / "inputs" / f for f in exp["papers"]]
    ids = [p["paper_id"] for p in load_inputs(papers_files)]
    shards = load_shards(exp["answer_tag"], exp["shards"], exp["model"], ids)
    ids = ids if limit is None else ids[:limit]
    name = (tag or exp["tag"]) + ("" if limit is None else f"-{default_tag(limit)}")
    texts = {pid: [c["text"] for c in shards["candidates"][pid]] for pid in ids}
    prompt = PROMPTS_DIR / exp["prompt"]
    settings = {"way": WAY, "answer_tag": exp["answer_tag"], "shards": exp["shards"], "answer_runs": shards["runs"],
                "model": exp["model"], "pool": shards["settings"]["pool"], "rule": RULE, "reader_model": exp["reader_model"],
                "prompt": exp["prompt"], "prompt_sha256": sha256_file(prompt), "batch_candidates": exp["batch_candidates"],
                "limit": limit, "n_papers": len(ids)}
    return {"exp": exp, "ids": ids, "texts": texts, "shards": shards, "name": name, "settings": settings,
            "papers_files": papers_files, "prompt": prompt,
            "folder": path("data") / "cache" / "judge_readers" / f"{exp['model']}_{name}"}


def run_export(exp_name: str | Path, limit: int | None = None, tag: str | None = None) -> Path:
    """Step 1 (module docstring): the batches for the readers; ``limit``: the first N papers, into ``<tag>-smokeN``.
    Returns the folder."""
    s = _setup(exp_name, limit, tag)
    folder, ids, texts = s["folder"], s["ids"], s["texts"]
    old = folder / MANIFEST
    if old.exists():
        if json.loads(old.read_text(encoding="utf-8"))["settings"] != s["settings"]:
            raise RunConfigError(f"{folder}: exported with other settings; its labels belong to those. Use another tag.")
        print(f"[{STEP}/{WAY}] {folder} is exported with these settings: nothing to do")
        return folder
    to_read = {pid: [k for k, t in enumerate(texts[pid]) if not is_clean_list(t)] for pid in ids}
    batches = plan_batches(ids, to_read, s["exp"]["batch_candidates"])
    folder.mkdir(parents=True, exist_ok=True)
    entries = []
    for b, batch in enumerate(batches, 1):
        f = folder / f"batch_{b:03d}.jsonl"
        write_text_atomic(f, "".join(json.dumps({"item": i, "paper_id": pid, "candidate": k, "text": texts[pid][k]},
                                                ensure_ascii=False) + "\n" for i, (pid, k) in enumerate(batch, 1)))
        entries.append({"file": f.name, "sha256": sha256_file(f), "papers": sorted({pid for pid, _ in batch}), "items": len(batch)})
    n = sum(len(t) for t in texts.values())
    n_read = sum(len(v) for v in to_read.values())
    write_text_atomic(old, json.dumps({"settings": s["settings"], "counts": {"papers": len(ids), "candidates": n,
                                                                             "cleared": n - n_read, "to_read": n_read,
                                                                             "batches": len(batches)},
                                       "batches": entries}, indent=1))
    print(json.dumps({"folder": str(folder), "batches": len(batches), "to_read": n_read, "candidates": n}))
    return folder


def run_import(exp_name: str | Path, limit: int | None = None, tag: str | None = None,
               accept_code_change: str | None = None) -> Path:
    """Step 3 (module docstring): the readers' labels checked and the judge run written. Returns the run folder; a
    complete run with these settings is left as it is."""
    s = _setup(exp_name, limit, tag)
    folder, ids, texts, settings = s["folder"], s["ids"], s["texts"], s["settings"]
    if not (folder / MANIFEST).exists():
        raise ReaderLabelsError(f"{folder}: not exported (run_export first)")
    manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    if manifest["settings"] != settings:
        raise RunConfigError(f"{folder}: exported with other settings than this import's")
    run_dir = new_run_dir(STEP, s["exp"]["model"], s["name"])
    if finished_with_settings(run_dir, settings):
        print(f"[{STEP}/{WAY}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    read, missing = {}, []
    for b, entry in enumerate(manifest["batches"], 1):
        f, lab = folder / entry["file"], folder / f"labels_{b:03d}.jsonl"
        if sha256_file(f) != entry["sha256"]:
            raise ReaderLabelsError(f"{f.name} was changed after the export")
        if not lab.exists():
            missing.append(lab.name)
            continue
        items = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        for it, r in zip(items, check_labels(items, lab.read_text(encoding="utf-8").splitlines(), lab.name)):
            read[(it["paper_id"], it["candidate"])] = {**r, "batch": b, "text": it["text"]}
    if missing:
        raise ReaderLabelsError(f"{folder}: {len(missing)} batch(es) have no labels yet: {', '.join(missing[:10])}")
    rows = verdict_rows(ids, texts, read, settings["pool"], settings["reader_model"])
    check_settings(run_dir, settings, accept_code_change=accept_code_change)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(s["exp"]["file"]),
                   inputs=[*(file_entry(f) for f in s["papers_files"]), file_entry(s["prompt"])],
                   expected={STEP: len(ids)}, upstream_runs=s["shards"]["runs"])
    write_text_atomic(run_dir / VERDICTS_FILE, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    write_text_atomic(run_dir / READERS_FILE, "".join(json.dumps(
        {"paper_id": pid, "candidate": k, "batch": r["batch"], "item": r["item"], "text_sha256": _sha(r["text"]),
         "label": r["label"], "names": r["names"], "raw": r["raw"]}, ensure_ascii=False) + "\n"
        for (pid, k), r in sorted(read.items(), key=lambda x: (x[1]["batch"], x[1]["item"]))))
    labels = Counter(lab for r in rows for lab in r["labels"])
    sources = Counter(src for r in rows for src in r["label_sources"])
    by_source = Counter(f"{src}:{lab}" for r in rows for src, lab in zip(r["label_sources"], r["labels"]))
    card = write_run_card(run_dir, written={STEP: len(rows)}, label_counts=dict(sorted(labels.items())),
                          sources=dict(sorted(sources.items(), key=lambda x: x[0] != RULE_SOURCE)),
                          labels_by_source=dict(sorted(by_source.items())), batches=len(manifest["batches"]))
    write_text_atomic(run_dir / "README.md", run_readme({**card, "status": COMPLETE}))
    write_run_card(run_dir, status=COMPLETE)
    for name in (VERDICTS_FILE, READERS_FILE):
        compress_jsonl(run_dir / name)
    print(json.dumps({"run": str(run_dir), "papers": len(rows), "labels": dict(labels), "sources": dict(sources)}))
    return run_dir


def _sha(text: str) -> str:
    """The sha256 of a text as UTF-8."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_readme(card: dict) -> str:
    """A readers run's README.md: what it is, how it differs from a paid judge run, its settings, the counts, the columns."""
    s = card.get("settings") or {}
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "starts_choice, the judge step (starts_choice/docs/designdoc.md, step 2), READ BY CLAUDE SUBAGENTS, not by the "
        "paid judge (judge/readers.py, added 2026-12-16): a candidate the rule judge/screen.py clears as a clean list of "
        "names is labelled names; every other candidate was read by a reader and given one of the paid judge's four "
        "labels with the same definitions. The readers saw the candidates' texts only: no title, no true authors. The "
        "verdict file has the paid judge's columns, so the lists step reads this run as it reads a paid one.", "",
        f"- status: {card.get('status')}; papers: {s.get('n_papers')}; limit: {s.get('limit')}",
        f"- rule: {s.get('rule')}; readers: {s.get('reader_model')}, instructions {s.get('prompt')} "
        f"({str(s.get('prompt_sha256'))[:8]}); batches of at least {s.get('batch_candidates')} candidates, whole papers",
        f"- candidates: the answer runs tagged {s.get('answer_tag')} ({s.get('shards')} shards), pool {s.get('pool')}",
        f"- written: {card.get('written')}; batches: {card.get('batches')}",
        f"- labels: {card.get('label_counts')}",
        f"- sources: {card.get('sources')}; labels by source: {card.get('labels_by_source')}",
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Columns", "", f"`{VERDICTS_FILE}.gz`, one row per paper:", "", "| Column | Meaning |", "|---|---|",
        *(f"| {k} | {v} |" for k, v in {**VERDICT_COLUMNS, **EXTRA_COLUMNS}.items()), "",
        f"`{READERS_FILE}.gz`, one row per candidate a reader read:", "", "| Column | Meaning |", "|---|---|",
        *(f"| {k} | {v} |" for k, v in READER_COLUMNS.items()), "",
    ])
