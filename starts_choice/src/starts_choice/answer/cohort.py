"""The step's input rows, built once on the CPU (scripts/answer/build_inputs.py), and the view the method arms get.

One row per paper of a part of the split, EVERY paper of the part (no group or citation-bin filter); one file per
part, and a run reads the files its experiment names, in that order (``read_all``). The row holds what a method may
see (the open question, the stored greedy answer, the paper's first stored samples exactly as generated: text, finish
reason, token count; none when the file was built with ``n_ordinary`` 0, which serves the starts pool only) and,
apart, what only the evaluate step may see: ``gold`` (the true authors). ``method_view`` drops it. From
experimental/routes/cohort.py without its ``evaluation`` part.
"""

from __future__ import annotations

import ast
import gzip
import json
from pathlib import Path

from shared_core.common.files import read_jsonl, sha256_file
from shared_core.common.runs import RunConfigError

EVAL_KEYS = ("gold",)                    # everything a method arm must never read
INPUTS_MODEL = "qwen3-32b"               # whose answers the rows hold: the question, the greedy answer, the stored samples (manifest.csv)
SAMPLE_FIELDS = ("sample_index", "text", "finish_reason", "n_tokens")
INPUT_FIELDS = ("paper_id", "title", "year", "field", "citation_bin", "block_id", "group", "part", "question",
                "greedy_text", "greedy_finish", "ordinary_samples", "gold")
PAIR_FIELDS = ("paper_id", "title", "year", "field", "citation_bin", "block_id", "group", "part", "x_text", "y_minus",
               "finish_reason", "authors")       # what a row of the pairs file must hold
BUILDER = "starts_choice/scripts/answer/build_inputs.py"


def authors_of(pair: dict) -> list[str]:
    """The true author list of a pairs-file row (stored as a list or as its Python text)."""
    a = pair["authors"]
    return list(a) if isinstance(a, list) else list(ast.literal_eval(a))


def stored_samples(paper_id: str, rows: list[dict], n: int) -> list[dict]:
    """A paper's first ``n`` stored samples in sample order, as generated (SAMPLE_FIELDS). Refuses a paper whose
    sample indices are not 0 .. k-1 without gaps, or with fewer than ``n`` samples."""
    rows = sorted(rows, key=lambda r: r["sample_index"])
    if [r["sample_index"] for r in rows] != list(range(len(rows))):
        raise ValueError(f"{paper_id}: sample indices are not 0 .. k-1")
    if n > len(rows):
        raise ValueError(f"{paper_id}: {n} samples asked, {len(rows)} stored")
    return [{k: r[k] for k in SAMPLE_FIELDS} for r in rows[:n]]


def build_row(pair: dict, samples: list[dict], n_ordinary: int) -> dict:
    """One input row (INPUT_FIELDS): the method's view, and apart the paper's gold part."""
    return {"paper_id": pair["paper_id"], "title": pair["title"], "year": pair["year"], "field": pair["field"],
            "citation_bin": pair["citation_bin"], "block_id": pair["block_id"], "group": pair["group"], "part": pair["part"],
            "question": pair["x_text"], "greedy_text": pair["y_minus"], "greedy_finish": pair["finish_reason"],
            "ordinary_samples": stored_samples(pair["paper_id"], samples, n_ordinary),
            "gold": {"authors": authors_of(pair)}}


def method_view(paper: dict) -> dict:
    """The paper without its gold part: the only form a method arm is given."""
    return {k: v for k, v in paper.items() if k not in EVAL_KEYS}


def read_papers(file: str | Path, part: str | None = None) -> list[dict]:
    """The input rows in file order. Refused (RunConfigError): a row without a field of INPUT_FIELDS, a paper twice, a
    row of another part than ``part`` (when given), a paper without a true author, an empty file."""
    rows, seen = read_jsonl(file), set()
    for r in rows:
        missing = [k for k in INPUT_FIELDS if k not in r]
        if missing:
            raise RunConfigError(f"{file}: the row of paper {r.get('paper_id')!r} lacks {missing}")
        if r["paper_id"] in seen:
            raise RunConfigError(f"{file}: paper {r['paper_id']} has two rows")
        seen.add(r["paper_id"])
        if part is not None and r["part"] != part:
            raise RunConfigError(f"{file}: paper {r['paper_id']} is of part {r['part']!r}; this run is on the {part!r} part")
        if not r["gold"].get("authors"):
            raise RunConfigError(f"{file}: paper {r['paper_id']} has no true author")
    if not rows:
        raise RunConfigError(f"{file}: no papers")
    return rows


def read_all(files: list[str | Path]) -> list[dict]:
    """The rows of several input files, one after another in the order given (each read by ``read_papers``); a paper in
    two files and an empty list of files are refused."""
    if not files:
        raise RunConfigError("no input files")
    rows, seen = [], {}
    for file in files:
        for r in read_papers(file):
            if r["paper_id"] in seen:
                raise RunConfigError(f"paper {r['paper_id']} is in {seen[r['paper_id']]} and in {file}")
            seen[r["paper_id"]] = file
            rows.append(r)
    return rows


def build_inputs(pairs_file: str | Path, samples_file: str | Path | None, part: str, out_file: str | Path, n_ordinary: int) -> dict:
    """Write the input file of ``part`` from a pairs file (CAA-2's pairs run of that part) and an extract of gen-select's
    sample run (JSON lines, gzip: paper_id and SAMPLE_FIELDS per sample), every paper of the pairs file kept, in its
    order. ``n_ordinary`` 0 takes no samples file (``samples_file`` None): an input for the starts pool only. Refused
    (ValueError): a pairs row without a field of PAIR_FIELDS or of another part, a paper twice, a paper with fewer than
    ``n_ordinary`` stored samples or with sample indices that are not 0 .. k-1, a samples file with ``n_ordinary`` 0 or
    none with more. Returns the counts and the line for data/inputs/manifest.csv (file, source naming the sources with
    their sha256, sha256 of the output)."""
    if (samples_file is None) != (n_ordinary == 0):
        raise ValueError(f"n_ordinary {n_ordinary} with {'no' if samples_file is None else 'a'} samples file: 0 takes none, "
                         "more needs one")
    pairs = {}
    for p in read_jsonl(pairs_file):
        missing = [k for k in PAIR_FIELDS if k not in p]
        if missing:
            raise ValueError(f"{pairs_file}: the row of paper {p.get('paper_id')!r} lacks {missing}")
        if p["part"] != part:
            raise ValueError(f"{p['paper_id']} is a {p['part']} paper: this input is the {part} part")
        if p["paper_id"] in pairs:
            raise ValueError(f"{pairs_file}: paper {p['paper_id']} has two rows")
        pairs[p["paper_id"]] = p
    samples = {pid: [] for pid in pairs}
    if samples_file is not None:
        with gzip.open(samples_file, "rt", encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                if s["paper_id"] in samples:
                    samples[s["paper_id"]].append(s)
    rows = [build_row(p, samples[pid], n_ordinary) for pid, p in pairs.items()]      # the pairs file's order
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    groups = {g: sum(r["group"] == g for r in rows) for g in sorted({r["group"] for r in rows})}
    stored = "no stored samples" if samples_file is None else \
        f"{samples_file} (sha256 {sha256_file(samples_file)}), the first {n_ordinary} stored samples in the view"
    source = f"built by {BUILDER} from {pairs_file} (sha256 {sha256_file(pairs_file)}) and {stored}; part {part}, every paper"
    return {"papers": len(rows), "groups": groups, "manifest_line": f'{out_file.name},"{source}",{sha256_file(out_file)}'}
