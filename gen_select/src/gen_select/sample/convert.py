"""Another team's sampled answers written as a sample run, so Step 2 reads them as it reads ours (the user, 2026-10-28:
Step 2 on Minyan's answers).

The source: a folder of ``*.jsonl.gz`` files (the teammate's format, the gen-select direction of the team project),
one line per paper with exactly ``paper_id``, ``texts``, ``finish`` and ``n_tokens``, the last three lists of one
length, the paper's answers in order. Each line becomes that many rows of results.SAMPLE_COLUMNS: ``sample_index`` =
the answer's position in ``texts``; ``text``, ``finish_reason`` (stop or length) and ``n_tokens`` copied as they are
(``n_tokens`` as the source counted them); ``batch_index``, ``batch_seed``, ``token_ids``, ``token_logp`` and
``end_logp`` null (the source has no batches of ours and no log p, so Step 2's probability rule refuses the run).

Refused: a line with other fields, lists of different lengths, papers with different answer counts, a finish reason
other than stop or length, a paper twice, or a paper not in the papers file. Rows are written in the papers file's
order through a temporary file, each checked against SAMPLE_COLUMNS, then read back and compared with the source
answer by answer (paper, index, text, finish reason, tokens) before the run is completed and compressed; nothing is
dropped or changed. The run records the source (where it came from, the sampling settings it states) and the sha256
of every source file; the source folder itself stays outside the repository (it may be a scratch copy).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from shared_core.common.files import jsonl_line, sha256_file, stored_path, temp_file_for
from shared_core.common.runs import (STARTED, RunConfigError, check_settings, experiment_entry, file_entry,
                                     finished_with_settings, new_run_dir, run_ref, write_run_card)

from ..common.answer_run import finish_run, readme_text, run_papers
from ..common.experiment import load_experiment
from ..common.rows import check_row
from .results import SAMPLE_COLUMNS, SAMPLES_FILE, STEP
from .sampling import check_sampling

KEYS = ("description", "step", "model", "tag", "papers", "source", "temperature", "top_p", "top_k")
SOURCE_FIELDS = ("paper_id", "texts", "finish", "n_tokens")
FINISH = ("stop", "length")


def read_source(source_dir: str | Path, paper_ids: set[str]) -> tuple[list[Path], dict[str, dict]]:
    """The source files (sorted) and every paper's line, checked (module docstring)."""
    files = sorted(Path(source_dir).glob("*.jsonl.gz"))
    if not files:
        raise RunConfigError(f"{source_dir}: no *.jsonl.gz files")
    lines: dict[str, dict] = {}
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for n, raw in enumerate(fh, 1):
                r = json.loads(raw)
                where = f"{f.name} line {n}"
                if sorted(r) != sorted(SOURCE_FIELDS):
                    raise RunConfigError(f"{where}: fields {sorted(r)}, expected {list(SOURCE_FIELDS)}")
                if not len(r["texts"]) == len(r["finish"]) == len(r["n_tokens"]):
                    raise RunConfigError(f"{where}: texts, finish and n_tokens differ in length")
                if any(x not in FINISH for x in r["finish"]):
                    raise RunConfigError(f"{where}: a finish reason other than {FINISH}")
                if r["paper_id"] in lines:
                    raise RunConfigError(f"{where}: paper {r['paper_id']} a second time")
                if r["paper_id"] not in paper_ids:
                    raise RunConfigError(f"{where}: paper {r['paper_id']} is not in the papers file")
                lines[r["paper_id"]] = r
    counts = {len(r["texts"]) for r in lines.values()}
    if len(counts) != 1 or 0 in counts:
        raise RunConfigError(f"{source_dir}: the papers have different (or no) answer counts: {sorted(counts)}")
    return files, lines


def rows_of(line: dict) -> list[dict]:
    """The sample rows of one source line (module docstring)."""
    return [{"paper_id": line["paper_id"], "sample_index": j, "batch_index": None, "batch_seed": None, "text": t,
             "finish_reason": f, "n_tokens": n, "token_ids": None, "token_logp": None, "end_logp": None}
            for j, (t, f, n) in enumerate(zip(line["texts"], line["finish"], line["n_tokens"]))]


def convert_sample(exp_name: str | Path, source_dir: str | Path, tag: str | None = None) -> Path:
    """The sample run of the source answers in ``source_dir`` described by the experiment file ``exp_name``."""
    exp = load_experiment(exp_name, STEP, KEYS, ())
    check_sampling(exp["temperature"], exp["top_p"], exp["top_k"])
    papers_file, papers = run_papers(exp, None, None)
    files, lines = read_source(source_dir, {p["paper_id"] for p in papers})
    order = [p["paper_id"] for p in papers if p["paper_id"] in lines]
    n_samples = len(next(iter(lines.values()))["texts"])
    run_dir = new_run_dir(STEP, exp["model"], tag or exp["tag"])
    settings = {"model": exp["model"], "papers_file": file_entry(papers_file)["file"],
                "papers_sha256": sha256_file(papers_file), "n_papers": len(order), "n_samples": n_samples,
                "temperature": exp["temperature"], "top_p": exp["top_p"], "top_k": exp["top_k"], "source": exp["source"],
                "source_files": [{"name": f.name, "sha256": sha256_file(f)} for f in files]}
    if finished_with_settings(run_dir, settings):
        print(f"[{STEP}] {run_ref(run_dir)} is complete with these settings: nothing to do")
        return run_dir
    check_settings(run_dir, settings)
    write_run_card(run_dir, status=STARTED, settings=settings, **experiment_entry(exp["file"]),
                   inputs=[file_entry(papers_file)], expected={STEP: len(order) * n_samples}, compressed=True,
                   upstream_runs=[])
    out, tmp = run_dir / SAMPLES_FILE, temp_file_for(run_dir / SAMPLES_FILE)
    with open(tmp, "w", encoding="utf-8") as f:
        for pid in order:
            rows = rows_of(lines[pid])
            f.write("".join(jsonl_line(check_row(r, SAMPLE_COLUMNS, f"{SAMPLES_FILE} (convert)")) for r in rows))
    tmp.replace(out)
    _compare(out, order, lines)
    finish_run(STEP, run_dir, SAMPLES_FILE, True, lambda card: readme_text(
        card, f"answers converted from another team's run ({exp['source']}); sampling as the source states it: "
              f"temperature {exp['temperature']}, top_p {exp['top_p']}, top_k {exp['top_k']} (null = no cut); "
              f"no log p (the probability rule refuses this run)", SAMPLES_FILE, "(paper, sample index)", SAMPLE_COLUMNS))
    print(f"[{STEP}] {run_ref(run_dir)}: {len(order)} papers x {n_samples} answers from {len(files)} files, "
          f"file {stored_path(out).name}")
    return run_dir


def _compare(out: Path, order: list[str], lines: dict[str, dict]) -> None:
    """The written rows read back equal the source, answer by answer, in the papers file's order, none more or less."""
    want = [r for pid in order for r in rows_of(lines[pid])]
    with open(out, encoding="utf-8") as fh:
        got = [json.loads(raw) for raw in fh]
    if len(got) != len(want):
        raise RunConfigError(f"{out}: {len(got)} rows written, the source has {len(want)}")
    for n, (g, w) in enumerate(zip(got, want), 1):
        if g != w:
            raise RunConfigError(f"{out}: row {n} differs from the source ({w['paper_id']}, {w['sample_index']})")
