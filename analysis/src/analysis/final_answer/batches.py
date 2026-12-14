"""The two halves around the readers (README.md), after popqa's subagent review (popqa/src/popqa/judge/review.py):

export_batches: the replies in the readers' scope (common.replies.needs_reader) are written to batch files
    (batch_NNN.jsonl, items numbered across batches) with manifest.json, which keeps for every item its paper, order,
    finish reason, number of paragraphs and the sha256 of the reply as written, and the sha256 of every batch file and
    of the instructions (config/prompts/final_answer_readers.txt). A reader reads one batch and the instructions and
    writes labels_NNN.jsonl beside it: one line an item, {item, final, cut_before_final}.
read_labels: every exported item must have exactly one label line; ``final`` names a paragraph of that reply (a whole
    number of 1..n) or is "none"; ``cut_before_final`` is true or false, and true only for a reply cut at the token
    limit; a line for an item that was not exported, a second line for an item, a missing label file and a batch file
    changed since the export are refused (LabelError). Nothing is guessed or repaired.

The true authors are never read here: a reader sees the reply and nothing about the paper but its id.
"""

from __future__ import annotations

import json
from pathlib import Path

from shared_core.authorship.metrics.panel import CUT_OFF_REASON
from shared_core.common.files import sha256_file, write_json_atomic

from ..common.replies import NONE, needs_reader, paragraphs, text_sha256

BATCH_FILE, LABEL_FILE, MANIFEST = "batch_{:03d}.jsonl", "labels_{:03d}.jsonl", "manifest.json"
INSTRUCTIONS = Path(__file__).resolve().parents[3] / "config" / "prompts" / "final_answer_readers.txt"
ITEM_FIELDS = ("paper_id", "order", "finish_reason", "n_paragraphs", "text_sha256")       # what the manifest keeps of an item


class LabelError(ValueError):
    """The readers' label files do not fit the exported batches."""


def scope_items(questions: dict[str, list[dict]], paper_ids: list[str]) -> list[dict]:
    """The replies of ``questions`` ({paper: its rows, each with order, generated_text, finish_reason}) that a reader
    must read, in the order of ``paper_ids`` and of each paper's orders: ITEM_FIELDS and ``paragraphs``."""
    items = []
    for pid in paper_ids:
        for q in questions.get(pid, []):
            if needs_reader(q["generated_text"]):
                parts = paragraphs(q["generated_text"])
                items.append({"paper_id": pid, "order": q["order"], "finish_reason": q["finish_reason"], "n_paragraphs": len(parts),
                              "text_sha256": text_sha256(q["generated_text"]), "paragraphs": parts})
    return items


def export_batches(items: list[dict], out_dir: Path, batch_size: int, about: dict) -> dict:
    """Write ``items`` (``scope_items``) to the batch files of ``out_dir`` and the manifest; ``about``: what was read
    (the model, the choose runs, the rules), kept in the manifest for the import to check. ``about["choose_tag"]`` is
    the ``run`` of every batch line. Returns the manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    batches = [items[b:b + batch_size] for b in range(0, len(items), batch_size)]
    for n, batch in enumerate(batches):
        with open(out_dir / BATCH_FILE.format(n), "w", encoding="utf-8") as f:
            for k, it in enumerate(batch):
                f.write(json.dumps({"item": n * batch_size + k, "paper_id": it["paper_id"], "order": it["order"],
                                    "run": about["choose_tag"], "finish_reason": it["finish_reason"],
                                    "paragraphs": [{"n": i, "text": t} for i, t in enumerate(it["paragraphs"], start=1)]},
                                   ensure_ascii=False) + "\n")
    manifest = {"about": about, "batch_size": batch_size, "batches": len(batches),
                "items": [{k: it[k] for k in ITEM_FIELDS} for it in items],
                "sha256": {BATCH_FILE.format(n): sha256_file(out_dir / BATCH_FILE.format(n)) for n in range(len(batches))},
                "instructions_sha256": sha256_file(INSTRUCTIONS)}
    write_json_atomic(out_dir / MANIFEST, manifest)
    return manifest


def _label(raw: str, name: str) -> dict:
    """One label line as a dict; LabelError unless it is {item, final, cut_before_final} with values of the right kind."""
    try:
        a = json.loads(raw)
    except json.JSONDecodeError as e:
        raise LabelError(f"{name}: a line that is no JSON ({e})") from None
    ok = isinstance(a, dict) and set(a) == {"item", "final", "cut_before_final"} and type(a["item"]) is int \
        and (type(a["final"]) is int or a["final"] == NONE) and type(a["cut_before_final"]) is bool
    if not ok:
        raise LabelError(f"{name}: a line that is not {{item, final (a paragraph number or \"{NONE}\"), cut_before_final "
                         f"(true or false)}}: {raw[:120]}")
    return a


def read_labels(out_dir: Path) -> tuple[dict, list[dict], list[dict]]:
    """``(manifest, the labels in item order, the readers' lines in item order)``. A label: ITEM_FIELDS of its item,
    ``final`` and ``cut_before_final``. LabelError as the module docstring says."""
    manifest = json.loads((out_dir / MANIFEST).read_text(encoding="utf-8"))
    for name, sha in manifest["sha256"].items():
        if not (out_dir / name).exists() or sha256_file(out_dir / name) != sha:
            raise LabelError(f"{name} is missing or changed since it was exported")
    items, lines = manifest["items"], {}
    for n in range(manifest["batches"]):
        f = out_dir / LABEL_FILE.format(n)
        if not f.exists():
            raise LabelError(f"{f.name} is missing: batch {n} was not read")
        for raw in f.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            a = _label(raw, f.name)
            if not 0 <= a["item"] < len(items):
                raise LabelError(f"{f.name}: item {a['item']} was not exported (the items are 0..{len(items) - 1})")
            if a["item"] // manifest["batch_size"] != n:
                raise LabelError(f"{f.name}: item {a['item']} belongs to batch {a['item'] // manifest['batch_size']}")
            if a["item"] in lines:
                raise LabelError(f"item {a['item']} is labelled twice")
            it = items[a["item"]]
            if a["final"] != NONE and not 1 <= a["final"] <= it["n_paragraphs"]:
                raise LabelError(f"{f.name}: item {a['item']} has {it['n_paragraphs']} paragraph(s), its label names paragraph {a['final']}")
            if a["cut_before_final"] and it["finish_reason"] != CUT_OFF_REASON:
                raise LabelError(f"{f.name}: item {a['item']} is labelled cut_before_final, but its reply was not cut "
                                 f"(finish_reason {it['finish_reason']!r})")
            lines[a["item"]] = a
    missing = sorted(set(range(len(items))) - set(lines))
    if missing:
        raise LabelError(f"{len(missing)} item(s) have no label (the first: {missing[:3]})")
    labels = [{**items[i], "final": lines[i]["final"], "cut_before_final": lines[i]["cut_before_final"]} for i in range(len(items))]
    return manifest, labels, [lines[i] for i in range(len(items))]
