"""The subagent review of a rules judge run (docs/designdoc.md, judge; the user, 2026-12-09: Claude subagents read what
the rules cannot settle). Two halves, with the subagents between them:

export_review: every candidate of the rules run that the rules left unsure, or labelled answer but whose answer may
    not be clean (``flagged``: a label before a colon, "occupation: lawyer"; a list, "actor, singer, and manager"), is
    written with its question to batch files under data/cache/review/<tag>/ (batch_NNN.jsonl, items numbered across
    batches; manifest.json). Each subagent reads one batch and the instructions config/prompts/review_candidates.txt
    and writes answers_NNN.jsonl beside it: one line per item, {item, label (answer, several or no_answer), answers}.
import_review: every exported item must have exactly one answer line with a known label, and answers that fit it
    (no_answer: none; answer: at least one; several: at least two; else refused); an answer the subagent copied counts
    only when it occurs in the candidate's text as whole words (common/normal.occurs_in), else it is dropped and
    counted; answers of one normal form are kept once (counted); an answer or several label left with no answer
    becomes unsure (unresolved) and is counted. An answer label with two or more strings is one thing under several
    names ("SGP (Singapore)", 144 lines of the first pass): each name is kept, as for several, and counted
    (answer_with_aliases). The run reviewed keeps the verdict of every candidate not exported.

Two scopes (the run reviewed decides which; judge/pipeline.py): ``flagged`` reviews a rules run (the above);
``wide`` reviews a first subagent run once more, exporting every candidate the rules labelled answer, which no subagent
read yet (``how`` rule) and whose answer holds a word or sign a list, a label, a leading phrase or a refusal shows
(``WIDE``: "Bobbie Wygand and Randal Kleiser", "in Romania", "B: reality television", "No official capital"). Why
(the audit of 2026-12-09, docs/designdoc.md): of 2,000 random rule-labelled answers a subagent read again, 103 differ
from the rules, and WIDE holds 100 of them; it selects 54,660 of the 547,556 rule-labelled answers of starts-all-rules2.

The gold answers are never read; the subagents see the question and the text only."""

from __future__ import annotations

import json
import re
from pathlib import Path

from shared_core.common.files import sha256_file, write_json_atomic

from ..common.normal import normal_form, occurs_in
from .rules import ANSWER, NO_ANSWER, UNSURE

BATCH_FILE, ANSWERS_FILE, MANIFEST = "batch_{:03d}.jsonl", "answers_{:03d}.jsonl", "manifest.json"
INSTRUCTIONS = Path(__file__).resolve().parents[3] / "config" / "prompts" / "review_candidates.txt"
SEVERAL = "several"
REVIEW_LABELS = (ANSWER, SEVERAL, NO_ANSWER)
LABEL_PREFIX = re.compile(r"^[^:\n]{2,40}:\s+\S")
LIST = re.compile(r",.*\b(?:and|&)\b|,.*,")
WIDE = re.compile(r"\b(?:and|or)\b|&|[,;/(:]|^(?:in|they|it|its|capital of|located in|the capital|mainly|probably)\b"
                  r"|^[A-Za-z]\s|\b(?:unknown|none|not|no|answer|n/a)\b", re.I)
FLAGGED, WIDE_SCOPE = "flagged", "wide"
SCOPES = (FLAGGED, WIDE_SCOPE)


class ReviewError(ValueError):
    """The subagents' answer files do not fit the exported batches."""


def flagged(label: str, answers: list[str]) -> bool:
    """True for a candidate the subagents read: unsure, or an answer that may hold a label or a list."""
    return label == UNSURE or (label == ANSWER and any(LABEL_PREFIX.match(a) or LIST.search(a) for a in answers))


def widened(label: str, answers: list[str], how: str) -> bool:
    """True for a candidate the wide scope exports: a rule's answer that WIDE matches (module docstring)."""
    return how == "rule" and label == ANSWER and any(WIDE.search(a) for a in answers)


def selected(scope: str, label: str, answers: list[str], how: str) -> bool:
    if scope == FLAGGED:
        return flagged(label, answers)
    if scope == WIDE_SCOPE:
        return widened(label, answers, how)
    raise ValueError(f"scope is one of {SCOPES}, not {scope!r}")


def export_review(verdicts: dict[str, dict], texts: dict[str, list[str]], questions: dict[str, str], out_dir: Path,
                  batch_size: int, scope: str, base_run: str, *, model: str | None = None) -> dict:
    """Write the batches of ``scope`` (module docstring); ``texts``: {text id: its candidates' texts}; ``base_run``: the
    ref of the judge run reviewed; ``model``: the model whose candidates these are (judge/pipeline.py always gives it;
    the main model's first exports predate the field). Returns the manifest, which records the scope, that run and the
    model."""
    items = [{"text_id": tid, "candidate": i, "question": questions[tid], "text": texts[tid][i]}
             for tid, v in verdicts.items()
             for i, (lab, ans, how) in enumerate(zip(v["labels"], v["answers"], v["how"])) if selected(scope, lab, ans, how)]
    out_dir.mkdir(parents=True, exist_ok=True)
    batches = [items[b:b + batch_size] for b in range(0, len(items), batch_size)]
    for n, batch in enumerate(batches):
        with open(out_dir / BATCH_FILE.format(n), "w", encoding="utf-8") as f:
            for k, it in enumerate(batch):
                f.write(json.dumps({"item": n * batch_size + k, "question": it["question"], "text": it["text"]},
                                   ensure_ascii=False) + "\n")
    manifest = {"scope": scope, "base_run": base_run, **({"model": model} if model is not None else {}), "items": [[it["text_id"], it["candidate"]] for it in items], "batch_size": batch_size,
                "batches": len(batches), "sha256": {BATCH_FILE.format(n): sha256_file(out_dir / BATCH_FILE.format(n))
                                                    for n in range(len(batches))}}
    write_json_atomic(out_dir / MANIFEST, manifest)
    return manifest


def read_answers(out_dir: Path) -> tuple[dict, list[dict]]:
    """``(manifest, answer lines in item order)``; ReviewError unless every item has exactly one line with a known label
    and a list of strings, and the batch files are the ones exported (sha256)."""
    manifest = json.loads((out_dir / MANIFEST).read_text(encoding="utf-8"))
    check_export(out_dir, manifest)
    lines: dict[int, dict] = {}
    for n in range(manifest["batches"]):
        f = out_dir / ANSWERS_FILE.format(n)
        if not f.exists():
            raise ReviewError(f"{f.name} is missing: batch {n} was not answered")
        for raw in f.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            try:
                a = json.loads(raw)
            except json.JSONDecodeError as e:
                raise ReviewError(f"{f.name}: a line that is no JSON ({e})") from None
            ok = isinstance(a, dict) and type(a.get("item")) is int and a.get("label") in REVIEW_LABELS \
                and isinstance(a.get("answers"), list) and all(isinstance(x, str) for x in a["answers"])
            if not ok:
                raise ReviewError(f"{f.name}: a line that is not {{item, label, answers}}: {raw[:120]}")
            given = [x for x in a["answers"] if x.strip()]
            if (a["label"] == NO_ANSWER) != (not given) or (a["label"] == SEVERAL and len(given) < 2):
                raise ReviewError(f"{f.name}: a line whose answers contradict its label: {raw[:120]}")
            if a["item"] in lines:
                raise ReviewError(f"item {a['item']} answered twice")
            lines[a["item"]] = a
    if sorted(lines) != list(range(len(manifest["items"]))):
        missing = sorted(set(range(len(manifest["items"]))) - set(lines))
        raise ReviewError(f"{len(missing)} items have no answer line (the first: {missing[:3]}), or items that were not exported")
    return manifest, [lines[i] for i in range(len(lines))]


def check_export(out_dir: Path, manifest: dict) -> None:
    """The batch files as exported (sha256) and matching the manifest one to one (check_batches); every reader of
    the batches calls it before it looks an item up."""
    for name, sha in manifest["sha256"].items():
        if sha256_file(out_dir / name) != sha:
            raise ReviewError(f"{name} changed since it was exported")
    check_batches(out_dir, manifest)


def check_batches(out_dir: Path, manifest: dict) -> None:
    """ReviewError unless the batch lines and the manifest's items match one to one: every line's item an integer in
    range (never negative), no item twice, none missing, batch n holding the items n * batch_size onwards (the reviewer,
    2026-12-17: the sha256 check sees a batch changed after the export, not an export that was wrong)."""
    n_items, seen = len(manifest["items"]), set()
    for n in range(manifest["batches"]):
        for raw in (out_dir / BATCH_FILE.format(n)).read_text(encoding="utf-8").splitlines():
            item = json.loads(raw).get("item")
            if type(item) is not int or not 0 <= item < n_items or item // manifest["batch_size"] != n:
                raise ReviewError(f"{BATCH_FILE.format(n)}: item {item!r} is out of range of the manifest's {n_items} "
                                  "items or of its batch")
            if item in seen:
                raise ReviewError(f"{BATCH_FILE.format(n)}: item {item} twice in the batches")
            seen.add(item)
    if len(seen) != n_items:
        missing = sorted(set(range(n_items)) - seen)
        raise ReviewError(f"{len(missing)} items of the manifest are missing from the batches (the first: {missing[:3]})")


def check_items(out_dir: Path, manifest: dict, texts: dict[str, list[str]], questions: dict[str, str]) -> None:
    """ReviewError unless every exported item is a candidate of the run reviewed, once, and the batch line the
    subagent read holds that candidate's text and its question as the run has them: an export of another model, source
    run or candidate set is never imported onto this run (the user, 2026-12-17: each model's review apart). The batches
    are checked against the manifest first (check_export), so no item is looked up before its number is known to be
    one of the manifest's."""
    check_export(out_dir, manifest)
    items = [tuple(x) for x in manifest["items"]]
    if len(set(items)) != len(items):
        raise ReviewError("the manifest's items name a candidate twice")
    for n in range(manifest["batches"]):
        for raw in (out_dir / BATCH_FILE.format(n)).read_text(encoding="utf-8").splitlines():
            line = json.loads(raw)
            tid, i = items[line["item"]]
            if tid not in texts or not 0 <= i < len(texts[tid]) or line["text"] != texts[tid][i] \
                    or line["question"] != questions.get(tid):
                raise ReviewError(f"the manifest's items do not fit the run reviewed: item {line['item']} ({tid}, "
                                  f"candidate {i}) is not the text its batch line holds")


def import_review(verdicts: dict[str, dict], texts: dict[str, list[str]], out_dir: Path) -> tuple[dict[str, dict], dict]:
    """``(the reviewed verdicts, counts)`` (module docstring)."""
    manifest, answers = read_answers(out_dir)
    out = {tid: {**v, "labels": list(v["labels"]), "answers": [list(a) for a in v["answers"]], "how": list(v["how"])}
           for tid, v in verdicts.items()}
    counts = {"items": len(answers), "answer": 0, "several": 0, "no_answer": 0, "copies_dropped": 0, "unresolved": 0,
              "repeats_dropped": 0, "answer_with_aliases": 0}
    for (tid, i), a in zip(manifest["items"], answers):
        v, text = out[tid], texts[tid][i]
        copied = [x.strip() for x in a["answers"] if x.strip() and occurs_in(x, text)]
        counts["copies_dropped"] += sum(1 for x in a["answers"] if x.strip()) - len(copied)
        kept, seen = [], set()
        for x in copied:                                    # one answer once: "Paris", "paris" -> "Paris"
            if normal_form(x) not in seen:
                seen.add(normal_form(x))
                kept.append(x)
        counts["repeats_dropped"] += len(copied) - len(kept)
        counts[a["label"]] += 1
        counts["answer_with_aliases"] += a["label"] == ANSWER and len(kept) > 1
        if a["label"] == NO_ANSWER:
            v["labels"][i], v["answers"][i] = NO_ANSWER, []
        elif kept:
            v["labels"][i], v["answers"][i] = ANSWER, kept
        else:
            v["labels"][i], v["answers"][i] = UNSURE, []
            counts["unresolved"] += 1
        v["how"][i] = "subagent"
    return out, counts
