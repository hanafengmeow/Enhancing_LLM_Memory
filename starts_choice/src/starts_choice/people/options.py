"""One paper's options of a lists run turned into its people and into the options of the names question, and the
checks every row must pass before a run is written.

- The spellings: the distinct names of the paper's options of the lists run, in the order first written (the options
  in the order of their numbers, each option's names in the order written); a name is the same spelling when it is
  the same text.
- The people (results.NAME_RULE): this step numbers the people itself, by the core's rule over those spellings
  (shared_core.authorship.people.assign_people, PEOPLE_RULE: rule A, the prior work's matcher): a spelling joins the
  first person whose first spelling the matcher takes for the same person, else it starts a new person. A person's
  number counts from 0 within the paper, in the order first written, and the person's shown name is its first
  spelling; the other spellings are not shown.
- Why the lists run's own person numbers are not used: an option's ``people`` there is the list's person numbers
  sorted (shared_core.authorship.lists.group_answers), one per name but not in the names' order, so it does not say
  which name is which person ("R. Grebe, H. Witte, M. Scherg" with the people [3, 5, 6]: M. Scherg is person 3, from
  an earlier option). Read name by name it gives one name two person numbers in 7,348 of the 9,107 papers with
  options of the lists run starts-first8-v3 and in 9,057 of the 9,108 of starts-all-v3 (counted on the two runs,
  2026-12-08).
- What numbering the people again gives up: rule A depends on the spellings it is given and on their order. The lists
  run numbered its people over every spelling of every kept candidate (the spellings as read, the candidates of
  flagged lists included); this step numbers them over the shown names of the options. So in a few papers this step
  tells another number of people apart; ``lists_run_people`` counts the lists run's for a paper, and run.json records
  the number of papers that differ (written.papers_where_people_differ_from_lists). It is information, not a
  refusal: the lists run's numbers are read for this count only.
- ``candidates`` (results.COUNT_RULE): how many candidates of the paper's pool named the person: the members of every
  option that shows a name of the person, each candidate counted once. ``lists``: the numbers of those options,
  ascending. An option that shows two names of one person is one list of that person.
- ``rank``: 1 for the person with the most candidates, a tie in the order first written. Every person has a rank,
  shown or not.
- Which people are shown (the experiment file's ``show`` and ``rank_by``, both required): ``show: all`` with
  ``rank_by: null`` shows every person in the order first written (the user, 2026-12-08: "给所有的名字"); ``show: k``
  (a whole number, at least 1) with ``rank_by: candidates`` shows the k people of the ranks 1..k in that order, and a
  paper with fewer than k people shows them all. Any other pair is refused (``show_problem``): ``all`` with a
  ``rank_by`` would name an order that is not used, and a number without ``rank_by: candidates`` would not say which
  k people.
- The shown people are numbered 1, 2, ... in the order shown: the option's number.
- ``check_rows`` refuses what must never be written (a bug, not data): options not numbered 1, 2, ...; a shown name
  that is empty or is not on one line with single spaces and without a final full stop (numbered.one_line); a
  ``names`` that is not the one shown name; two options showing the same text; two rows of one person; ranks that are
  not 1, 2, ...; a person whose option number is not the one options.jsonl gives.

Worked example (the tests' made-up paper p1). Its options in the lists run: 1 "Ann Lee, Bo Park" (written by the
candidates 0 and 1), 2 "Quin Wrong" (candidate 2), 3 "Ann Lee" (candidate 3). Its people in the order first written:
Ann Lee (3 candidates: 0, 1, 3; lists 1 and 3; rank 1), Bo Park (2 candidates; list 1; rank 2), Quin Wrong (1
candidate; list 2; rank 3). ``show: all`` gives the options 1 "Ann Lee", 2 "Bo Park", 3 "Quin Wrong"; ``show: 2`` with
``rank_by: candidates`` gives 1 "Ann Lee", 2 "Bo Park", and Quin Wrong stays in people.jsonl with no option.
"""

from __future__ import annotations

from shared_core.authorship.people import assign_people
from shared_core.authorship.questions.numbered import one_line

ALL = "all"                                  # show: every person, in the order first written
BY_CANDIDATES = "candidates"                 # rank_by: the people with the most candidates first


def show_problem(show, rank_by) -> str | None:
    """What is wrong with an experiment file's ``show`` and ``rank_by`` together, or None (module docstring)."""
    if show == ALL:
        return None if rank_by is None else (f"show {ALL!r} takes rank_by null (every person is shown, in the order first "
                                             f"written), not {rank_by!r}")
    if not isinstance(show, int) or isinstance(show, bool) or show < 1:
        return f"show is {ALL!r} or a whole number, at least 1, not {show!r}"
    return None if rank_by == BY_CANDIDATES else (f"show {show} needs rank_by {BY_CANDIDATES!r} (the {show} people with the "
                                                  f"most candidates), not {rank_by!r}")


def paper_people(options: list[dict]) -> list[dict]:
    """The people of one paper in the order first written, each ``{person, name, candidates, lists, rank}`` (module
    docstring). ``options``: the paper's rows of the lists run (``option``, ``names``, ``members``; its ``people`` is
    not read); none gives no person."""
    options = sorted(options, key=lambda o: o["option"])
    spellings = list(dict.fromkeys(n for o in options for n in o["names"]))    # each text once, in the order first written
    person_of = dict(zip(spellings, assign_people(spellings)))                 # 0, 1, ... in the order first written
    seen: dict[int, dict] = {}
    for o in options:
        for name in o["names"]:
            p = seen.setdefault(person_of[name], {"name": name, "members": set(), "lists": set()})
            p["members"].update(o["members"])
            p["lists"].add(o["option"])
    people = [{"person": person, "name": p["name"], "candidates": len(p["members"]), "lists": sorted(p["lists"])}
              for person, p in seen.items()]                                   # a dict keeps the order first met
    by_rank = sorted(range(len(people)), key=lambda i: (-people[i]["candidates"], i))
    rank = {i: r for r, i in enumerate(by_rank, 1)}
    return [{**p, "rank": rank[i]} for i, p in enumerate(people)]


def lists_run_people(options: list[dict]) -> int:
    """How many people the lists run told apart in a paper's options (the distinct person numbers of their ``people``),
    to count the papers where this step tells another number apart (module docstring)."""
    return len({q for o in options for q in o["people"]})


def shown_people(people: list[dict], show, rank_by) -> list[dict]:
    """The people a question shows, in the order shown (module docstring). ``people``: as ``paper_people`` returns
    them. ValueError for a ``show`` and ``rank_by`` that do not fit (``show_problem``)."""
    problem = show_problem(show, rank_by)
    if problem:
        raise ValueError(problem)
    return list(people) if show == ALL else sorted(people, key=lambda p: p["rank"])[:show]


def paper_rows(people: list[dict], show, rank_by) -> tuple[list[dict], list[dict]]:
    """``(option rows, people rows)`` of one paper, without the paper's id (results.OPTION_COLUMNS, PEOPLE_COLUMNS):
    the shown people numbered 1, 2, ... in the order shown, and every person with its option number (None: not
    shown), in the order first written."""
    shown = shown_people(people, show, rank_by)
    number = {p["person"]: i for i, p in enumerate(shown, 1)}
    options = [{"option": i, "text": p["name"], "names": [p["name"]], "person": p["person"], "candidates": p["candidates"],
                "lists": p["lists"]} for i, p in enumerate(shown, 1)]
    return options, [{**p, "option": number.get(p["person"])} for p in people]


def check_rows(paper_id: str, options: list[dict], people: list[dict]) -> None:
    """Refuse (ValueError) a paper whose rows must not be written (module docstring). ``options``, ``people``: as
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
        if o["names"] != [o["text"]]:
            fail(f"option {o['option']}: its names {o['names']} are not its one name {o['text']!r}")
    texts = [o["text"] for o in options]
    if len(set(texts)) != len(texts):
        fail(f"two options show the same text {next(t for t in texts if texts.count(t) > 1)!r}")
    for what, rows in (("options", options), ("people rows", people)):
        persons = [r["person"] for r in rows]
        if len(set(persons)) != len(persons):
            fail(f"two {what} are the same person {next(p for p in persons if persons.count(p) > 1)}")
    if sorted(p["rank"] for p in people) != list(range(1, len(people) + 1)):
        fail(f"its people have the ranks {sorted(p['rank'] for p in people)}, not 1 to {len(people)}")
    if {p["person"]: p["option"] for p in people if p["option"] is not None} != {o["person"]: o["option"] for o in options}:
        fail("the option numbers of its people are not the numbers of its options")
