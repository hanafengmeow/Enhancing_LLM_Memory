"""Source ``bipo_answers``: a test run of the BiPO experiment (bipo/, its tune step with ``part: test``). The run's
answers file holds, for every test paper, the answer to the open question under each setting: the unpushed baseline,
the trained vector at one strength (``bipo-ep<k>-m<x>``) and the random controls. The method's answer of a paper is
its answer under ``setting``, one a paper (orders 1); the baseline is its unpushed answer of the same run
(``baseline_setting``), which ``load`` hands over as ``baseline_answers`` (the baseline kind ``same_run``: a pushed and
an unpushed answer are compared within one job at the same batch size). The rows are read through bipo's own loader
(bipo.tune.results.load_answers) and the two settings picked and checked by rows/steer_rows.py.

The section of the experiment file (KEYS): ``folder`` (bipo), ``answers_run`` (the run's reference:
tune/2026-11-16_qwen3-32b_test-verbatim-L24) and rows/steer_rows.py's keys (``setting``, ``baseline_setting``,
``paper_table``). ``load`` returns what sources/starts_lists.py documents, and ``baseline_answers``: {paper: (text,
finish_reason)}.

Refused (besides rows/steer_rows.py): another folder than bipo; a run that is not a complete run of the tune step,
is its summary run or one shard of it (bipo's loader), was answered on another part than test, or with another model;
a run whose answers file is not on disk (run data live on Hugging Face; nothing is fetched here); another number of
rows than the run's card recorded.
"""

from __future__ import annotations

from bipo.tune.results import ANSWERS_FILE, STEP, complete_run_dir, load_answers
from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError, read_run_card, run_ref

from ...common.experiment import reading, sibling_folder
from ..answers import NO_READER, Answer
from ..rows import steer_rows

KIND = "bipo_answers"
FOLDER = "bipo"                                           # the experiment whose loader reads the run
KEYS = ("folder", "answers_run", *steer_rows.KEYS)
OWN_BASELINE = True                                       # ``load`` hands over the unpushed answers of the same run
PART = steer_rows.PART
FINAL_ANSWER = NO_READER
SETTING_COLUMN, TEXT_COLUMN = "setting", "text"           # bipo.tune.results.ANSWER_COLUMNS
PAPER_COLUMNS = ("group", "block_id", "citation_bin")     # what a row repeats from the split: compared with the table's
RUN_SETTINGS = ("train_run", "layer", "version", "position", "epochs", "multipliers", "n_random", "batch_size", "max_new_tokens")


def check_section(spec: dict, where: str) -> None:
    if spec["folder"] != FOLDER:
        raise ConfigError(f"{where}: folder is {spec['folder']!r}; a {KIND} source reads a run of {FOLDER}/")
    sibling_folder(FOLDER)                                             # registered in experiments.txt
    if not isinstance(spec["answers_run"], str) or not spec["answers_run"].strip():
        raise ConfigError(f"{where}: answers_run must be non-empty text (a run reference, {STEP}/<run id>)")
    steer_rows.check_section(spec, where)


def load(spec: dict, model: str) -> dict:
    with reading(spec["folder"]):
        run_dir = complete_run_dir(spec["answers_run"])                # a complete run of the tune step
        ref, card = run_ref(run_dir), read_run_card(run_dir)
        rows = load_answers(run_dir)                                   # refuses a summary run and a shard
        on_disk = (run_dir / ANSWERS_FILE).is_file()
    s = card["settings"]
    if s.get("part") != PART:
        raise UpstreamError(f"{ref} was answered on the part {s.get('part')!r}; a {KIND} source reads a {PART} run")
    if s.get("model") != model:
        raise UpstreamError(f"{ref} was answered by {s.get('model')!r}, this run names {model!r}")
    if not on_disk:
        raise UpstreamError(f"{ref}: its {ANSWERS_FILE} is not on disk (run data live on Hugging Face; nothing is fetched "
                            f"here): python core/scripts/fetch.py --experiment {FOLDER} --runs {ref}")
    written = (card.get("written") or {}).get(STEP)
    if len(rows) != written:
        raise UpstreamError(f"{ref}: {ANSWERS_FILE} holds {len(rows)} rows, the run's card recorded {written}")
    got = steer_rows.load_steer_rows(spec, rows, SETTING_COLUMN, TEXT_COLUMN, PAPER_COLUMNS, ref)
    ids = got["read_ids"]
    return {"kind": KIND, "folder": spec["folder"], "papers": got["papers"], "read_ids": ids,
            "answers": {pid: [Answer(*got["method"][pid])] for pid in ids}, "orders": dict.fromkeys(ids, 1),
            "baseline_answers": got["baseline"],
            "settings": {"answers_run": ref, "setting": spec["setting"], "baseline_setting": spec["baseline_setting"],
                         "run": {k: s.get(k) for k in RUN_SETTINGS}, "rows_in_file": len(rows), "reading": steer_rows.READING},
            "upstream_runs": [ref], "inputs": got["inputs"], "papers_sha256": got["papers_sha256"], "answer_runs": None,
            "readers": {}, "partial": None}
