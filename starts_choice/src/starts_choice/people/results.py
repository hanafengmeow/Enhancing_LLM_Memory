"""What a people run writes and how it is read back: the names, the two files, every column with its meaning, the
rules a run records, the loader, and the run's README.

    data/runs/people/<date>_<model>_<tag>/options.jsonl.gz   one row per paper and shown person: an option of the names question
    data/runs/people/<date>_<model>_<tag>/people.jsonl.gz    one row per paper and person, shown or not

An option here is one person's name. Its number counts from 1 within its paper, in the order the people are shown
(options.py); a question numbers the options again in the order it shows them. An option row has the columns ``text``
and ``names`` of a lists run's option (``names`` a list of one), so code that reads list options reads these too.
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref

from ..common import tagged_runs

STEP = "people"
OPTIONS_FILE, PEOPLE_FILE = "options.jsonl", "people.jsonl"
NAME_RULE = ("this step numbers the people itself: the distinct names of the paper's options of the lists run, in the "
             "order first written (the options by number, each option's names in the order written), are told apart by "
             "shared_core.authorship.people (settings.people_rule); a person is shown as its first spelling")
COUNT_RULE = ("candidates = the candidates of the paper's pool that named the person: the members of every option of the "
              "lists run that shows a name of the person, each candidate counted once")
OPTION_COLUMNS = {
    "paper_id": "the paper",
    "option": "the option's number within its paper, from 1, in the order the people are shown (show all: the order the "
              "people are first written; show k: the order of their ranks)",
    "text": "the option as a question shows it: the person's name (the first spelling written, NAME_RULE), on one line "
            "with single spaces and without a final full stop, as the lists run wrote it",
    "names": "[text], a list of one name: the column a lists run's option has, so later code reads list options and name "
             "options alike",
    "person": "the person's number within the paper, from 0, in the order first written; this step's own "
              "(shared_core.authorship.people, rule A, over the options' shown names), not the lists run's number",
    "candidates": "how many candidates of the paper's pool named the person (COUNT_RULE)",
    "lists": "the numbers of the options of the lists run (its options.jsonl) that show a name of the person, ascending",
}
PEOPLE_COLUMNS = {
    "paper_id": "the paper",
    "person": "the person's number within the paper, from 0, in the order first written; this step's own "
              "(shared_core.authorship.people, rule A, over the options' shown names), not the lists run's number",
    "name": "the person's name: the first spelling written (NAME_RULE)",
    "candidates": "how many candidates of the paper's pool named the person (COUNT_RULE)",
    "lists": "the numbers of the options of the lists run (its options.jsonl) that show a name of the person, ascending",
    "rank": "the person's rank within the paper, from 1: the most candidates first, a tie in the order first written",
    "option": "the person's number in options.jsonl; null when the person is not shown",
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
    """The one complete people run tagged ``tag`` of ``model``, whatever its date (common.tagged_runs.run_of_tag)."""
    return tagged_runs.run_of_tag(STEP, model, tag)


def load_options(ref: str | Path) -> dict:
    """A complete run's options by paper: ``{"card", "options": {paper: [rows in the order of their numbers]}}``; a
    paper without a shown person has no entry. Refused (UpstreamError): a missing file; a paper whose options are not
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
        "starts_choice, the people step (starts_choice/docs/designdoc.md): per paper the people named in the options of "
        "a lists run, one person an option of the names question. Nothing is scored against the true authors and "
        "nothing is chosen here.", "",
        f"- status: {card.get('status')}; papers: {s.get('n_papers')}; lists run: {s.get('lists_run')}",
        f"- people shown: {s.get('show')} (all: every person, in the order first written; a number k: the k people with "
        f"the most candidates); ranked by: {s.get('rank_by')}",
        f"- the people: {s.get('name_rule')}",
        f"- the people rule: {s.get('people_rule')}",
        f"- the count rule: {s.get('count_rule')}",
        f"- written: {card.get('written')}",
        f"- options a paper: {card.get('options_per_paper')}; people a paper: {card.get('people_per_paper')}",
        f"- the lists run told {card.get('lists_run_people')} people apart in the same options, over every spelling of "
        f"every kept candidate; this step tells them apart over the shown names, and the rule depends on the spellings "
        f"and their order: {w.get('papers_where_people_differ_from_lists')} papers have another number of people here "
        "(information, not an error)",
        "- inputs: " + ", ".join(f"{e['file']} ({e['sha256'][:8]})" for e in card.get("inputs", [])),
        f"- experiment file: {(card.get('experiment') or {}).get('file')}; code commit: {card.get('git_commit')}", "",
        "## Files", "", f"`{OPTIONS_FILE}.gz`, one row per paper and shown person:", "", *table(OPTION_COLUMNS),
        f"`{PEOPLE_FILE}.gz`, one row per paper and person, shown or not, in the order first written:", "",
        *table(PEOPLE_COLUMNS),
    ])
