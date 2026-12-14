"""One choose run of gen-select as a score source reads it (sources/gen_select_lists.py, gen_select_names.py): the
paper table, the run's rows grouped by paper, and, paper by paper, the names behind the option ids its question showed.
The runs are read through gen-select's own results modules inside ``reading``; nothing is fetched: a run whose file is
not here is refused with the command that fetches it.

The section of an experiment file (KEYS, every key required):

    folder        the experiment folder read (gen_select)
    choose_run    the choose run, as a run reference: choose/<date>_<model>_<tag>
    paper_table   the paper table every source scores against (paper_table.py): a mapping with ``folder`` and
                  ``inputs`` (starts_choice's input files, in order)

Memory: the choose rows are small (a row holds its reply and up to 50 option ids) and are read first; the group file
(about 145 kB a paper, 1.3 GB a run) is then read as a stream, one paper's line at a time, and only the answers the
caller makes of a line are kept (``answers_by_paper``).

Refused before anything is returned (UpstreamError; ConfigError for the section and a missing input file):
- the choose run: not complete, not of the choose step, of another model, of another question than the kind's, asked on
  a share of the papers only (``paper_fraction``), its counts (``n_papers``, ``n_papers_asked``, rows written) other
  than the table's papers, the papers with rows and the rows read; a row of a paper the table lacks; a row whose
  ``n_options`` is not the length of ``shown``; a paper whose rows are not exactly the orders and shifts its question
  has (shared_core numbered.shifts: ``n_orders`` rotations, fewer when the paper has fewer options; a duplicate or a
  missing order);
- the papers file: the choose card's ``papers_file`` is read from analysis's own data/inputs/ (manifest.csv); a missing
  copy, a copy with another sha256 than the card's ``papers_sha256``, a paper the table lacks or lacking in the file,
  other true authors than the table's (paper_table.check_same_papers);
- the group run: not complete, not of the group step, of another model, not ranked by the choose run's rule, its file
  not here, or with another sha256 than the choose card lists among its inputs; a line of a paper the table lacks or
  twice; a table paper without a line; a question that does not show exactly the options the line gives (the top
  ``options`` of ``rule``, or every option); a paper with enough options to be asked and no row.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from shared_core.authorship.papers import load_papers
from shared_core.authorship.questions.numbered import shifts
from shared_core.common.config import ConfigError, check_keys, path
from shared_core.common.files import sha256_file, stored_path
from shared_core.common.runs import COMPLETE, UpstreamError, file_entry, read_run_card, resolve_run, run_ref

from .experiment import reading, sibling_folder
from .paper_table import TABLE_KEYS, check_same_papers, check_table_keys, load_paper_table

KEYS = ("folder", "choose_run", "paper_table")
COLUMNS = ("paper_id", "order", "shift", "shown", "n_options", "generated_text", "finish_reason")   # what a row keeps
ALL_OPTIONS = "all"                             # the choose setting ``options`` that shows every option (``rule`` null)
# gen-select's two questions: the name, in gen_select.group.results, of the group run setting that lists the rules its
# options are ranked by, and the fewest options that make a question (gen_select's choose/questions/<name>.py
# MIN_ASKED, which analysis may not import, as gen_select.choose.results.option_ids states them: the list question
# needs two lists to choose from, the names question one name).
QUESTIONS = {"lists": {"ranked": "RANKED_LISTS", "min_asked": 2}, "names": {"ranked": "RANKED_PEOPLE", "min_asked": 1}}


def gen_select_results():
    """gen-select's results modules (choose, group), imported when a gen-select run is named and not with this module:
    they import the model library (gen_select.common.answer_run -> shared_core.llm.loading: torch, transformers), and a
    score run of another source must need none (the cluster's CPU environment has none; tests/score/test_pipeline.py)."""
    import gen_select.choose.results as choose
    import gen_select.group.results as group
    return choose, group


def check_section(spec: dict, where: str) -> None:
    """Refuse (ConfigError) a section whose values do not fit (module docstring); the section's own keys are checked
    by the caller (common.experiment.load_section), the paper table's here."""
    sibling_folder(spec["folder"])
    ref, step = spec["choose_run"], gen_select_results()[0].STEP
    if not isinstance(ref, str) or not ref.startswith(f"{step}/") or not ref[len(step) + 1:].strip():
        raise ConfigError(f"{where}: choose_run is a run reference, {step}/<date>_<model>_<tag>")
    table = check_keys(spec["paper_table"], TABLE_KEYS, f"{where}: paper_table")
    missing = [k for k in TABLE_KEYS if k not in table]
    if missing:
        raise ConfigError(f"{where}: paper_table: missing keys {missing} (every key is required)")
    check_table_keys(table, f"{where}: paper_table")


def complete_card(ref: str, step: str) -> tuple[Path, dict]:
    """The folder and the card of the complete run ``ref`` of ``step`` (inside ``reading``); UpstreamError otherwise."""
    d = resolve_run(ref)
    card = read_run_card(d)
    if not run_ref(d).startswith(f"{step}/") or not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete {step} run there (run.json status {card.get('status') if card else None!r})")
    return d, card


def _checked_papers(settings: dict, table: dict, ref: str) -> dict:
    """analysis's copy of the papers file the choose run read, checked against the run and the table (module
    docstring); its run.json entry."""
    name = Path(str(settings.get("papers_file"))).name
    file = path("data") / "inputs" / name
    if not file.is_file():
        raise ConfigError(f"{ref} read {settings.get('papers_file')}; analysis has no copy of it ({file})")
    if sha256_file(file) != settings.get("papers_sha256"):
        raise UpstreamError(f"{ref} read a papers file with the sha256 {str(settings.get('papers_sha256'))[:8]}, analysis's "
                            f"{name} has {sha256_file(file)[:8]}")
    theirs = {p["paper_id"]: p["authors"] for p in load_papers(file)}
    check_same_papers(table["papers"], theirs, name)
    lacking = [p["paper_id"] for p in table["papers"] if p["paper_id"] not in theirs]
    if lacking:
        raise UpstreamError(f"{name}: {len(lacking)} paper(s) of the paper table are not in it (the first: {lacking[0]})")
    return file_entry(file)


def _checked_group(folder: str, choose_card: dict, model: str, question: str, ref: str) -> str:
    """The reference of the group run a choose run read, checked (module docstring; inside ``reading``)."""
    group = gen_select_results()[1]
    s = choose_card["settings"]
    d, card = complete_card(str(s.get("group_run")), group.STEP)
    group_ref, theirs = run_ref(d), card.get("settings") or {}
    if theirs.get("model") != model:
        raise UpstreamError(f"{group_ref} was made with {theirs.get('model')!r}, this run names {model!r}")
    ranked = getattr(group, QUESTIONS[question]["ranked"])
    if s.get("options") != ALL_OPTIONS and s.get("rule") not in (theirs.get(ranked) or []):
        raise UpstreamError(f"{group_ref} has {ranked} {theirs.get(ranked)}, not the rule {s.get('rule')!r} of {ref}")
    file = stored_path(d / group.GROUPS_FILE)
    if not file.exists():
        raise UpstreamError(f"{group_ref}: its {group.GROUPS_FILE} is not here (nothing is fetched by this analysis); fetch it first: "
                            f"python core/scripts/fetch.py --experiment {folder} --runs {group_ref}")
    listed = [e.get("sha256") for e in choose_card.get("inputs") or [] if e.get("file") == f"{folder}/data/runs/{group_ref}/{file.name}"]
    if len(listed) != 1:
        raise UpstreamError(f"{ref}: its card does not list {group_ref}/{file.name} among its inputs")
    if sha256_file(file) != listed[0]:
        raise UpstreamError(f"{group_ref}/{file.name} here has the sha256 {sha256_file(file)[:8]}, {ref} read one with {str(listed[0])[:8]}")
    return group_ref


def _checked_rows(ref: str, settings: dict, card: dict, table_ids: set[str]) -> dict[str, list[dict]]:
    """The rows of the choose run by paper, in the order of their orders, cut down to COLUMNS and checked (module
    docstring; inside ``reading``)."""
    choose = gen_select_results()[0]
    questions: dict[str, list[dict]] = {}
    n = 0
    for row in choose.iter_choices(ref):
        n += 1
        pid = row["paper_id"]
        if pid not in table_ids:
            raise UpstreamError(f"{ref}: paper {pid} is not in the paper table")
        if row["n_options"] != len(row["shown"]) or len(set(row["shown"])) != len(row["shown"]):
            raise UpstreamError(f"{ref}: paper {pid}, order {row['order']}: n_options {row['n_options']}, shown "
                                f"{len(row['shown'])} ids ({len(set(row['shown']))} different)")
        questions.setdefault(pid, []).append({k: row[k] for k in COLUMNS})
    if type(settings.get("n_orders")) is not int or settings["n_orders"] < 1:
        raise UpstreamError(f"{ref}: its card names no n_orders")
    for pid, rows in questions.items():
        rows.sort(key=lambda r: r["order"])
        expected = shifts(rows[0]["n_options"], settings["n_orders"])
        if ([r["order"] for r in rows] != list(range(len(expected))) or [r["shift"] for r in rows] != expected
                or any(sorted(r["shown"]) != sorted(rows[0]["shown"]) for r in rows)):
            raise UpstreamError(f"{ref}: paper {pid} has the orders {[r['order'] for r in rows]} with the shifts "
                                f"{[r['shift'] for r in rows]}; a question of {rows[0]['n_options']} options has the shifts {expected}, "
                                "each once, over the same options")
    counts = {"rows written": ((card.get("written") or {}).get(choose.STEP), n),
              "n_papers_asked": (settings.get("n_papers_asked"), len(questions)), "n_papers": (settings.get("n_papers"), len(table_ids))}
    differ = {k: v for k, v in counts.items() if v[0] != v[1]}
    if differ or not n:
        raise UpstreamError(f"{ref}: its card and what was read here differ (card, here): {differ or 'no row'}")
    return questions


def load_rows(spec: dict, model: str, question: str) -> dict:
    """The paper table and the rows of the choose run a section names (``check_section`` first), every check of the
    module docstring made that needs no group line: ``{"folder" (the paper table's: where a baseline reads answer
    runs), "run_folder" (gen_select), "papers" (every paper of the table: paper_table.PAPER_FIELDS and ``authors``),
    "questions": {paper: its rows by order, COLUMNS; no entry for a paper not asked}, "choose_run", "group_run",
    "question", "options", "rule", "n_orders", "inputs" (run.json entries: the table's files, then analysis's papers
    file), "papers_sha256" (the table's)}``. ``question``: the question the caller reads (QUESTIONS)."""
    table = load_paper_table(spec["paper_table"]["folder"], spec["paper_table"]["inputs"])
    ids = {p["paper_id"] for p in table["papers"]}
    with reading(spec["folder"]):
        d, card = complete_card(spec["choose_run"], gen_select_results()[0].STEP)
        ref, s = run_ref(d), card.get("settings") or {}
        if s.get("model") != model:
            raise UpstreamError(f"{ref} was made with {s.get('model')!r}, this run names {model!r}")
        if s.get("question") != question:
            raise UpstreamError(f"{ref} asks the question {s.get('question')!r}, the {question} question is read here")
        if s.get("paper_fraction") is not None:
            raise UpstreamError(f"{ref} asked a share of the papers only (paper_fraction {s['paper_fraction']}): a paper without "
                                "a row would be read as not asked for lack of options")
        group_ref = _checked_group(spec["folder"], card, model, question, ref)
        questions = _checked_rows(ref, s, card, ids)
    papers_entry = _checked_papers(s, table, ref)
    return {"folder": spec["paper_table"]["folder"], "run_folder": spec["folder"], "papers": table["papers"], "questions": questions,
            "choose_run": ref, "group_run": group_ref, "question": question, "options": s.get("options"), "rule": s.get("rule"),
            "n_orders": s["n_orders"], "inputs": [*table["inputs"], papers_entry], "papers_sha256": table["sha256"]}


def answers_by_paper(rows: dict, read: Callable[[list[dict], dict[int, list[str]]], list]) -> dict[str, list]:
    """``{paper: read(its rows, {option id: the names the question showed for it})}`` for every paper of the table,
    the group file read as a stream (``rows``: ``load_rows``'s). A paper that was asked gets its rows and the options
    its question showed; a paper that was not asked gets no row and the options its question would have shown (fewer
    than the question needs: at most one list, or no name). The options and their names are gen-select's own
    (gen_select.choose.results.option_ids, option_names: the question code that built the prompt, each name on one
    line without a final full stop). Refused: module docstring; a line gen-select's code cannot read an option of."""
    choose, group = gen_select_results()
    question, need = rows["question"], QUESTIONS[rows["question"]]["min_asked"]
    table_ids, group_ref, out = {p["paper_id"] for p in rows["papers"]}, rows["group_run"], {}
    with reading(rows["run_folder"]):
        for line in group.iter_groups(group_ref):
            pid = line["paper_id"]
            if pid not in table_ids or pid in out:
                raise UpstreamError(f"{group_ref}: paper {pid} is {'there twice' if pid in out else 'not in the paper table'}")
            asked = rows["questions"].get(pid, [])
            try:                                                  # gen-select's own refusals do not name the paper
                ids = choose.option_ids(question, line, rows["options"], rows["rule"])
                names = {i: choose.option_names(question, line, i) for i in ids}
            except ValueError as e:
                raise UpstreamError(f"paper {pid}, {group_ref}: {e}") from None
            if asked and sorted(asked[0]["shown"]) != sorted(ids):
                raise UpstreamError(f"paper {pid}: its question shows the options {sorted(asked[0]['shown'])[:5]}... "
                                    f"({len(asked[0]['shown'])}), its line of {group_ref} gives {sorted(ids)[:5]}... ({len(ids)})")
            if not asked and len(ids) >= need:
                raise UpstreamError(f"paper {pid} has {len(ids)} options in {group_ref} (a question is asked from {need}) "
                                    f"and no row in {rows['choose_run']}")
            out[pid] = read(asked, names)
    lacking = sorted(table_ids - set(out))
    if lacking:
        raise UpstreamError(f"{group_ref}: {len(lacking)} paper(s) of the paper table have no line (the first: {lacking[0]})")
    return out


def source(kind: str, rows: dict, answers: dict[str, list], settings: dict) -> dict:
    """What a source's ``load`` returns (sources/starts_lists.py documents it) for a gen-select choose run: every paper
    of the table is read (``partial`` None); ``orders``: a paper's rows, 0 for a paper not asked; ``settings``: the
    runs, the question and what the caller adds (how it read the replies, its counts)."""
    ids = [p["paper_id"] for p in rows["papers"]]
    orders = {pid: len(rows["questions"].get(pid, [])) for pid in ids}
    return {"kind": kind, "folder": rows["folder"], "papers": rows["papers"], "read_ids": ids, "answers": answers, "orders": orders,
            "settings": {"choose_run": rows["choose_run"], "group_run": rows["group_run"], "question": rows["question"],
                         "options": rows["options"], "rule": rows["rule"], "n_orders": rows["n_orders"],
                         "papers_asked": sum(n > 0 for n in orders.values()), "papers_not_asked": sum(n == 0 for n in orders.values()),
                         **settings},
            "upstream_runs": [rows["choose_run"], rows["group_run"]], "inputs": rows["inputs"], "papers_sha256": rows["papers_sha256"],
            "answer_runs": None, "readers": {}, "partial": None}
