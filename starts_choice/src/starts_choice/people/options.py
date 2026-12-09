"""One paper's options of a lists run turned into its name spellings and into the options of the names question, and
the checks every row must pass before a run is written.

- The spellings (results.NAME_RULE): the distinct names of the paper's options of the lists run, in the order first
  written (the options in the order of their numbers, each option's names in the order written); a name is the same
  spelling when it is the same text. A spelling counts from 0 within the paper, in the order first written.
- Every spelling is its own option: nothing is merged (the user, 2026-12-09). The rule before showed one option a
  person (the core's assign_people, surname + first initial among its matches) by its first spelling, and so merged
  different people: on the lists run lists/2026-12-01_qwen3-32b_starts-all-v3 "Karen L. Schmitz" and "Kathryn H.
  Schmitz" were one option, as were "Tetsuo Imai" and "Toshio Imai". What it gives up: one person written in two
  spellings ("Ann Lee", "A. Lee") is shown twice, and the line is longer (a median of 26 spellings a paper over the
  first 8 starts, 93 over all 32, against 24 and 83 people; Qwen3-32B, counted 2026-12-09).
- ``person`` (recorded, never shown): the person of each spelling by the core's rule over the paper's spellings
  (shared_core.authorship.people.assign_people, PEOPLE_RULE: rule A, the prior work's matcher), from 0 in the order
  first written; kept so that later code can count people. It changes nothing that is shown.
- ``candidates`` (results.COUNT_RULE): how many candidates of the paper's pool wrote the spelling: the members of
  every option that shows it, each candidate counted once. ``lists``: the numbers of those options, ascending.
- ``rank``: 1 for the spelling written by the most candidates, a tie in the order first written. Every spelling has a
  rank, shown or not.
- Which spellings are shown (the experiment file's ``show`` and ``rank_by``, both required): ``show: all`` with
  ``rank_by: null`` shows every spelling in the order first written (the user, 2026-12-09); ``show: k`` (a whole
  number, at least 1) with ``rank_by: candidates`` shows the k spellings of the ranks 1..k in that order, and a paper
  with fewer than k spellings shows them all. Any other pair is refused (``show_problem``).
- The shown spellings are numbered 1, 2, ... in the order shown: the option's number.
- ``check_rows`` refuses what must never be written (a bug, not data): options not numbered 1, 2, ...; a shown name
  that is empty, is not on one line with single spaces and without a final full stop (numbered.one_line), or holds
  the character that separates the names of the question's line (results.NAME_SEPARATOR, ";"); a ``names`` that is
  not the one shown name; two options showing the same text; two rows of one spelling; ranks that are not 1, 2, ...;
  a spelling whose option number is not the one options.jsonl gives.

Worked example (the tests' made-up paper p1). Its options in the lists run: 1 "Ann Lee, Bo Park" (written by the
candidates 0 and 1), 2 "Quin Wrong" (candidate 2), 3 "A. Lee" (candidate 3). Its spellings in the order first
written: Ann Lee (2 candidates, list 1, person 0, rank 1), Bo Park (2 candidates, list 1, person 1, rank 2), Quin
Wrong (1, list 2, person 2, rank 3), A. Lee (1, list 3, person 0: the matcher takes it for Ann Lee, rank 4).
``show: all`` gives the options 1 "Ann Lee", 2 "Bo Park", 3 "Quin Wrong", 4 "A. Lee".
"""

from __future__ import annotations

from shared_core.authorship.people import assign_people
from shared_core.authorship.questions.numbered import one_line

from .results import NAME_SEPARATOR

ALL = "all"                                  # show: every spelling, in the order first written
BY_CANDIDATES = "candidates"                 # rank_by: the spellings written by the most candidates first


def show_problem(show, rank_by) -> str | None:
    """What is wrong with an experiment file's ``show`` and ``rank_by`` together, or None (module docstring)."""
    if show == ALL:
        return None if rank_by is None else (f"show {ALL!r} takes rank_by null (every spelling is shown, in the order "
                                             f"first written), not {rank_by!r}")
    if not isinstance(show, int) or isinstance(show, bool) or show < 1:
        return f"show is {ALL!r} or a whole number, at least 1, not {show!r}"
    return None if rank_by == BY_CANDIDATES else (f"show {show} needs rank_by {BY_CANDIDATES!r} (the {show} spellings "
                                                  f"written by the most candidates), not {rank_by!r}")


def paper_spellings(options: list[dict]) -> list[dict]:
    """The spellings of one paper in the order first written, each ``{spelling, name, person, candidates, lists,
    rank}`` (module docstring). ``options``: the paper's rows of the lists run (``option``, ``names``, ``members``;
    its ``people`` is not read); none gives no spelling."""
    options = sorted(options, key=lambda o: o["option"])
    seen: dict[str, dict] = {}                                                 # a dict keeps the order first met
    for o in options:
        for name in o["names"]:
            s = seen.setdefault(name, {"members": set(), "lists": set()})
            s["members"].update(o["members"])
            s["lists"].add(o["option"])
    names = list(seen)
    persons = assign_people(names)                                             # recorded only: it changes nothing shown
    rows = [{"spelling": i, "name": n, "person": persons[i], "candidates": len(seen[n]["members"]),
             "lists": sorted(seen[n]["lists"])} for i, n in enumerate(names)]
    by_rank = sorted(range(len(rows)), key=lambda i: (-rows[i]["candidates"], i))
    rank = {i: r for r, i in enumerate(by_rank, 1)}
    return [{**s, "rank": rank[i]} for i, s in enumerate(rows)]


def lists_run_people(options: list[dict]) -> int:
    """How many people the lists run told apart in a paper's options (the distinct person numbers of their ``people``),
    to count the papers where this step's ``person`` tells another number apart."""
    return len({q for o in options for q in o["people"]})


def shown_spellings(spellings: list[dict], show, rank_by) -> list[dict]:
    """The spellings a question shows, in the order shown (module docstring). ``spellings``: as ``paper_spellings``
    returns them. ValueError for a ``show`` and ``rank_by`` that do not fit (``show_problem``)."""
    problem = show_problem(show, rank_by)
    if problem:
        raise ValueError(problem)
    return list(spellings) if show == ALL else sorted(spellings, key=lambda s: s["rank"])[:show]


def paper_rows(spellings: list[dict], show, rank_by) -> tuple[list[dict], list[dict]]:
    """``(option rows, spelling rows)`` of one paper, without the paper's id (results.OPTION_COLUMNS,
    SPELLING_COLUMNS): the shown spellings numbered 1, 2, ... in the order shown, and every spelling with its option
    number (None: not shown), in the order first written."""
    shown = shown_spellings(spellings, show, rank_by)
    number = {s["spelling"]: i for i, s in enumerate(shown, 1)}
    options = [{"option": i, "text": s["name"], "names": [s["name"]], "spelling": s["spelling"], "person": s["person"],
                "candidates": s["candidates"], "lists": s["lists"]} for i, s in enumerate(shown, 1)]
    return options, [{**s, "option": number.get(s["spelling"])} for s in spellings]


def check_rows(paper_id: str, options: list[dict], spellings: list[dict]) -> None:
    """Refuse (ValueError) a paper whose rows must not be written (module docstring). ``options``, ``spellings``: as
    ``paper_rows`` returns them."""
    def fail(what: str):
        raise ValueError(f"paper {paper_id}: {what}")
    if [o["option"] for o in options] != list(range(1, len(options) + 1)):
        fail(f"its options are numbered {[o['option'] for o in options]}, not 1 to {len(options)}")
    for o in options:
        if not o["text"]:
            fail(f"option {o['option']}: its name is empty")
        if o["text"] != one_line(o["text"]):
            fail(f"option {o['option']}: its name {o['text']!r} is not on one line with single spaces and without a "
                 "final full stop")
        if NAME_SEPARATOR.strip() in o["text"]:
            fail(f"option {o['option']}: its name {o['text']!r} holds {NAME_SEPARATOR.strip()!r}, which separates the "
                 "names of the question's line")
        if o["names"] != [o["text"]]:
            fail(f"option {o['option']}: its names {o['names']} are not its one name {o['text']!r}")
    texts = [o["text"] for o in options]
    if len(set(texts)) != len(texts):
        fail(f"two options show the same text {next(t for t in texts if texts.count(t) > 1)!r}")
    for what, rows in (("options", options), ("spelling rows", spellings)):
        numbers = [r["spelling"] for r in rows]
        if len(set(numbers)) != len(numbers):
            fail(f"two {what} are the same spelling {next(n for n in numbers if numbers.count(n) > 1)}")
    if sorted(s["rank"] for s in spellings) != list(range(1, len(spellings) + 1)):
        fail(f"its spellings have the ranks {sorted(s['rank'] for s in spellings)}, not 1 to {len(spellings)}")
    if {s["spelling"]: s["option"] for s in spellings if s["option"] is not None} != \
            {o["spelling"]: o["option"] for o in options}:
        fail("the option numbers of its spellings are not the numbers of its options")
