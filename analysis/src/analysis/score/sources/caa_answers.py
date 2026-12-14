"""Source ``caa_answers``: a test run of CAA (version 3, src/elm's steer stage). analysis/ never imports elm and never
reads the root's data/: the run's answers file is read from its byte copy in analysis/data/inputs/, listed in
manifest.csv with the repo path it was copied from and its sha256 (structure.md section 6, data.md). The file holds,
for every test paper, the answer to the open question under each setting: the unpushed baseline, the CAA vector
(``real-c1-mean-L24-a0.1544-p1gen-plus``), the random and the label-shuffled controls. The method's answer of a paper
is its answer under ``setting``, one a paper (orders 1); the baseline is its unpushed answer of the same run
(``baseline_setting``), which ``load`` hands over as ``baseline_answers`` (the baseline kind ``same_run``). The file is
read as a stream; the two settings are picked and checked by rows/steer_rows.py.

The section of the experiment file (KEYS): ``input`` (the copy's file name in analysis/data/inputs/) and
rows/steer_rows.py's keys (``setting``, ``baseline_setting``, ``paper_table``). ``load`` returns what
sources/starts_lists.py documents, and ``baseline_answers``: {paper: (text, finish_reason)}.

Refused (besides rows/steer_rows.py): a copy that is missing, not listed in manifest.csv, or whose sha256 is not the
manifest's; a copy whose manifest source is not the answers file of a steer run of the model named
(data/runs/steer/<date>_<model>_<tag>/answers.jsonl.gz: a run id carries its model, data.md). The run's card is not
copied, so its completeness is checked on the rows: exactly one row for every test paper under each of the two
settings (steer_rows.py).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path, PurePosixPath

from shared_core.common.config import ConfigError, path
from shared_core.common.files import iter_lines, sha256_file
from shared_core.common.runs import UpstreamError, file_entry, model_slug

from ...common.experiment import EXPERIMENT
from ..answers import NO_READER, Answer
from ..rows import steer_rows

KIND = "caa_answers"
KEYS = ("input", *steer_rows.KEYS)
OWN_BASELINE = True                                       # ``load`` hands over the unpushed answers of the same run
PART = steer_rows.PART
FINAL_ANSWER = NO_READER
MANIFEST = "manifest.csv"                                 # analysis/data/inputs/manifest.csv: file, source, sha256
SOURCE_RUNS = PurePosixPath("data/runs/steer")            # CAA's steer runs, below the repository root
SOURCE_FILE = "answers.jsonl.gz"                          # a complete steer run's answers, compressed
SETTING_COLUMN, TEXT_COLUMN = "setting_id", "generated_text"      # the columns of a steer run's answers file


def check_section(spec: dict, where: str) -> None:
    name = spec["input"]
    if not isinstance(name, str) or not name.strip() or name == MANIFEST or Path(name).name != name:
        raise ConfigError(f"{where}: input must be the name of a copied file of {EXPERIMENT}/data/inputs/")
    steer_rows.check_section(spec, where)


def copied_answers(name: str, model: str) -> tuple[Path, dict]:
    """``(the copy analysis/data/inputs/<name>, its manifest row)``: the copy is there, listed in manifest.csv, has the
    sha256 the manifest gives, and its manifest source is the answers file of a steer run of ``model`` (module
    docstring); UpstreamError otherwise."""
    inputs = path("data") / "inputs"
    file, manifest = inputs / name, inputs / MANIFEST
    if not file.is_file() or not manifest.is_file():
        raise UpstreamError(f"{EXPERIMENT}/data/inputs/{name}: no such copied input (or no {MANIFEST} beside it)")
    with open(manifest, newline="", encoding="utf-8") as f:
        listed = [r for r in csv.DictReader(f) if r.get("file") == name]
    if len(listed) != 1:
        raise UpstreamError(f"{EXPERIMENT}/data/inputs/{MANIFEST} lists {name} {len(listed)} times: a copied input has one row "
                            "(file, source, sha256)")
    row, sha = listed[0], sha256_file(file)
    if row.get("sha256") != sha:
        raise UpstreamError(f"{EXPERIMENT}/data/inputs/{name} has the sha256 {sha[:8]}, {MANIFEST} gives "
                            f"{str(row.get('sha256'))[:8]}: the copy is not the file the manifest names")
    source = PurePosixPath(row.get("source") or "")
    if source.parent.parent != SOURCE_RUNS or source.name != SOURCE_FILE:
        raise UpstreamError(f"{name} is a copy of {row.get('source')!r}: a {KIND} source reads a copy of "
                            f"{SOURCE_RUNS}/<run id>/{SOURCE_FILE}")
    run_id = source.parent.name.split("_", 2)             # <date>_<model>_<tag>
    if len(run_id) != 3 or run_id[1] != model_slug(model):
        raise UpstreamError(f"{name} is a copy of the answers of {source.parent.name}, a run of another model than {model!r}")
    return file, row


def _rows(file: Path):
    """The file's rows, streamed (plain or gzip-compressed JSON lines)."""
    for line in iter_lines(file):
        if line.strip():
            yield json.loads(line)


def load(spec: dict, model: str) -> dict:
    file, row = copied_answers(spec["input"], model)
    run = (PurePosixPath(row["source"]).parent.relative_to(SOURCE_RUNS.parent)).as_posix()       # steer/<run id>
    got = steer_rows.load_steer_rows(spec, _rows(file), SETTING_COLUMN, TEXT_COLUMN, (), f"{spec['input']} ({run})")
    ids = got["read_ids"]
    return {"kind": KIND, "folder": EXPERIMENT, "papers": got["papers"], "read_ids": ids,
            "answers": {pid: [Answer(*got["method"][pid])] for pid in ids}, "orders": dict.fromkeys(ids, 1),
            "baseline_answers": got["baseline"],
            "settings": {"answers_copy": spec["input"], "copied_from": row["source"], "sha256": row["sha256"], "caa_run": run,
                         "setting": spec["setting"], "baseline_setting": spec["baseline_setting"], "reading": steer_rows.READING},
            "upstream_runs": [], "inputs": [*got["inputs"], file_entry(file)], "papers_sha256": got["papers_sha256"],
            "answer_runs": None, "readers": {}, "partial": None}
