"""What a people run writes and how it is read back: the names, the two files, every column with its meaning, the
rules a run records, the loader, and the run's README.

    data/runs/people/<date>_<model>_<tag>/options.jsonl.gz     one row per paper and shown spelling: an option of the names question
    data/runs/people/<date>_<model>_<tag>/spellings.jsonl.gz   one row per paper and spelling, shown or not

An option here is one name spelling, as a candidate in an option of the lists run wrote it (every member of the option,
not only the one it shows); nothing is merged (the user, 2026-12-09). Its number counts from 1 within its paper, in the
order the spellings are shown (options.py); a question shows the options again in the order of its own. An option row has the columns ``text`` and ``names`` of a lists run's option (``names`` a
list of one), so code that reads list options reads these too.
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.files import iter_jsonl_resume
from shared_core.common import tagged_runs
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref


STEP = "people"
OPTIONS_FILE, SPELLINGS_FILE = "options.jsonl", "spellings.jsonl"
NAME_SEPARATOR = "; "            # between the names of the names question's line; a shown name never holds ";"
NAME_RULE = ("every distinct spelling is shown, nothing merged: the distinct names written by the candidates in an "
             "option of the lists run (its candidates.jsonl names, cut rule applied, of every candidate whose option is "
             "not null), each on one line as the lists step writes an option's names (numbered.one_line), in the order "
             "first written (the options by number; within an option first the shown candidate's names, then the other "
             "members' by candidate number, each in the order written); candidates in a flagged list or in no option "
             "stay out, and so does a member's spelling that carries a format flag the lists run excluded "
             "(settings.exclude_flags; common.name_flags.flags_of on the name alone; invisible_removed is not judged per "
             "spelling); the person of each spelling (shared_core.authorship.people, settings.people_rule) is recorded "
             "and changes nothing shown")
COUNT_RULE = ("candidates = the candidates in an option of the lists run that wrote that exact spelling themselves "
              "(their names in candidates.jsonl), each counted once; lists = the options whose members wrote it")
PERSON = ("the spelling's person within the paper, from 0, in the order first written (shared_core.authorship.people, "
          "rule A, over the paper's spellings): recorded for later counts, never used for what is shown; two spellings "
          "with one person are two options")
LISTS = ("the numbers of the options of the lists run (its options.jsonl) whose members wrote the spelling, "
         "ascending")
OPTION_COLUMNS = {
    "paper_id": "the paper",
    "option": "the option's number within its paper, from 1, in the order the spellings are shown (show all: the order "
              "first written; show k: the order of their ranks)",
    "text": "the option as a question shows it: the spelling, on one line with single spaces, without a final full stop "
            "and without ';', as a candidate in an option of the lists run wrote it",
    "names": "[text], a list of one name: the column a lists run's option has, so later code reads list options and name "
             "options alike",
    "spelling": "the spelling's number within the paper, from 0, in the order first written (spellings.jsonl)",
    "person": PERSON,
    "candidates": "how many candidates in an option of the lists run wrote that exact spelling, each counted once "
                  "(COUNT_RULE)",
    "lists": LISTS,
}
SPELLING_COLUMNS = {
    "paper_id": "the paper",
    "spelling": "the spelling's number within the paper, from 0, in the order first written",
    "name": "the spelling as a candidate in an option of the lists run wrote it, on one line (numbered.one_line)",
    "person": PERSON,
    "candidates": "how many candidates in an option of the lists run wrote that exact spelling, each counted once "
                  "(COUNT_RULE)",
    "lists": LISTS,
    "rank": "the spelling's rank within the paper, from 1: the most candidates first, a tie in the order first written",
    "option": "the spelling's number in options.jsonl; null when it is not shown",
}


def complete_run_dir(ref: str | Path) -> Path:
    """The folder of a complete people run; UpstreamError for a run of another step, a missing or incomplete run."""
    d = resolve_run(ref)
    if not run_ref(d).startswith(f"{STEP}/"):
        raise UpstreamError(f"{ref}: not a run of the {STEP} step (its runs are {STEP}/<run id>)")
    card = read_run_card(d)
    if not card or card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: no complete {STEP} run there (run.json status {card.get('status') if card else None!r})")
    return d


def run_of_tag(tag: str, model: str) -> Path:
    """The one complete people run tagged ``tag`` of ``model``, whatever its date (shared_core.common.tagged_runs.run_of_tag)."""
    return tagged_runs.run_of_tag(STEP, model, tag)


def load_options(ref: str | Path) -> dict:
    """A complete run's options by paper: ``{"card", "options": {paper: [rows in the order of their numbers]}}``; a
    paper without a shown spelling has no entry. Refused (UpstreamError): a missing file; a paper whose options are not
    numbered 1, 2, ... in the file's order; another number of rows or of papers than run.json recorded."""
    d = complete_run_dir(ref)
    card = read_run_card(d)
    if not (d / OPTIONS_FILE).exists() and not (d / (OPTIONS_FILE + ".gz")).exists():
        raise UpstreamError(f"{run_ref(d)}: the complete run has no {OPTIONS_FILE}.gz here; fetch it: "
                            f"python core/scripts/fetch.py --experiment starts_choice --runs {run_ref(d)}")
    out: dict[str, list[dict]] = {}
    for r in iter_jsonl_resume(d / OPTIONS_FILE):
        rows = out.setdefault(r["paper_id"], [])
        if r["option"] != len(rows) + 1:
            raise UpstreamError(f"{run_ref(d)}: option {r['option']} of paper {r['paper_id']} is out of order in {OPTIONS_FILE}")
        rows.append(r)
    written = card.get("written") or {}
    n = sum(len(v) for v in out.values())
    if n != written.get("options") or len(out) != written.get("papers_with_options"):
        raise UpstreamError(f"{run_ref(d)}: {n} options of {len(out)} papers, run.json recorded {written.get('options')} of "
                            f"{written.get('papers_with_options')}")
    return {"card": card, "options": out}


def run_readme(card: dict) -> str:
    """A run's README.md: what it is, its settings and upstream run, what it wrote, the files with every column."""
    s, w = card.get("settings") or {}, card.get("written") or {}

    def table(columns: dict) -> list[str]:
        return ["| Column | Meaning |", "|---|---|", *(f"| `{k}` | {v} |" for k, v in columns.items()), ""]
    return "\n".join([
        f"# {card.get('run_id')}", "",
        "starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the distinct name spellings the "
        "candidates in the options of a lists run wrote (every member of an option, not only the one it shows), one "
        "spelling an option of the names question, nothing merged. Nothing is scored "
        "against the true authors and nothing is chosen here.", "",
        f"- status: {card.get('status')}; papers: {s.get('n_papers')}; lists run: {s.get('lists_run')}",
        f"- spellings shown: {s.get('show')} (all: every spelling, in the order first written; a number k: the k "
        f"spellings written by the most candidates); ranked by: {s.get('rank_by')}",
        f"- the spellings: {s.get('name_rule')}",
        f"- the people rule (the recorded person of each spelling): {s.get('people_rule')}",
        f"- the count rule: {s.get('count_rule')}",
        f"- written: {card.get('written')}",
        f"- options a paper: {card.get('options_per_paper')}; spellings a paper: {card.get('spellings_per_paper')}; "
        f"people a paper: {card.get('people_per_paper')}",
        f"- the lists run told {card.get('lists_run_people')} people apart in the same options, over every spelling of "
        f"every kept candidate; the recorded persons here are told apart over the spellings of the candidates in an option only: "
        f"{w.get('papers_where_people_differ_from_lists')} papers have another number of people here (information, "
        "not an error)",
        "- inputs: " + ", ".join(f"{e['file']} ({e['sha256'][:8]})" for e in card.get("inputs", [])),
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Files", "", f"`{OPTIONS_FILE}.gz`, one row per paper and shown spelling:", "", *table(OPTION_COLUMNS),
        f"`{SPELLINGS_FILE}.gz`, one row per paper and spelling, shown or not, in the order first written:", "",
        *table(SPELLING_COLUMNS),
    ])
