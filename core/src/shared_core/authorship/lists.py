"""One question's answers grouped into distinct author lists, and a list written as one option of a numbered question.

- Names: each answer split as the scores split it (metrics.panel.answer_names: the prior work's splitter; the last
  name of an answer cut at the token limit is dropped). An answer with no name is in no list.
- People: people.py (the prior work's matcher, level 1-4, rule A) over the answers' distinct spellings in the order
  written. Within one answer two names of one person stay two (a list is a multiset of people), as the scores count
  every name written.
- Lists: answers that name the same people (the same multiset) are one list, the order of the names ignored, as in the
  scores. Its ``shown_text`` (what a question shows) is the text of one of its answers that the model ended itself
  (finish_reason stop), the one written most often (a tie: the earliest), so no option ends in a name cut at the token
  limit (the user, 2026-10-28); when every answer of the list was cut, its earliest answer's names joined with "; "
  (the cut last name is already left out). ``shown_names`` are the names of that answer, in the order written.
- ``unique_by`` (starts_choice, 2026-12-01): a name of an answer is kept once, at its first place, where two names are
  the same when ``unique_by(name)`` is the same text. It is applied before the people are told apart, so the lists,
  their people and the shown names all rest on the names that remain; ``shown_text`` of a stopped answer is still its
  text as written. Without it (gen-select) every name written counts, as the scores count them.
- An option (``option_text``): the list's names, each on one line without a final full stop, joined by ", "
  (questions.numbered.one_line, NAME_JOIN; the user, 2026-11-01).

Moved here from gen_select/src/gen_select/group/grouping.py (the list rule) and choose/questions/lists.py (the option
text) on 2026-11-30, when starts_choice became the second experiment to group answers and number them (code.md: a
helper two experiments need lives in the core); gen-select's Step 2 calls ``group_answers`` and adds what its ranking
rules read.
"""

from __future__ import annotations

from collections import Counter

from .metrics.panel import answer_names
from .people import assign_people
from .questions.numbered import NAME_JOIN, one_line

# The rule a run records (gen_select's group run.json; starts_choice's answer run.json), worded once here.
LIST_RULE = ("one list = the same multiset of people, name order ignored; shown as its answer that stopped by itself "
             "written most often (a tie: the earliest), or, when all were cut, the earliest answer's names joined by '; '")
SHOWN_JOIN = "; "


def group_answers(answers: list[tuple[str, str | None]], unique_by=None) -> dict:
    """The groups of ``answers`` ((text, finish_reason), in the order written): ``names`` (per answer its names, [] for
    an answer without one), ``person_of`` ({spelling: person}, the people numbered in the order first written) and
    ``lists``, in the order first written: ``{"people": the list's people, sorted; "members": the places of the answers
    that wrote it; "shown": the place of the answer it is shown as; "shown_text"; "shown_names"}``. ``unique_by``
    (a function of a name, or None): each answer keeps a name once (module docstring)."""
    names = [answer_names(text, finish) for text, finish in answers]
    if unique_by is not None:
        names = [_first_of_each(ns, unique_by) for ns in names]
    spellings = list(dict.fromkeys(n for ns in names for n in ns))               # in the order written
    person_of = dict(zip(spellings, assign_people(spellings)))
    members: dict[tuple, list[int]] = {}
    for i, ns in enumerate(names):
        if ns:
            members.setdefault(tuple(sorted(person_of[n] for n in ns)), []).append(i)
    lists = []
    for people, places in members.items():
        shown = _shown(answers, names, places)
        lists.append({"people": list(people), "members": places, "shown": shown,
                      "shown_text": answers[shown][0] if answers[shown][1] == "stop" else SHOWN_JOIN.join(names[shown]),
                      "shown_names": names[shown]})
    return {"names": names, "person_of": person_of, "lists": lists}


def _first_of_each(names: list[str], key) -> list[str]:
    """``names`` without the ones whose ``key`` stood before, in the order written: C; A; B; A; C -> C; A; B."""
    seen, out = set(), []
    for n in names:
        if key(n) not in seen:
            seen.add(key(n))
            out.append(n)
    return out


def _shown(answers: list[tuple[str, str | None]], names: list[list[str]], places: list[int]) -> int:
    """The place of the answer a list is shown as (module docstring): its most often written stopped answer (a tie:
    the earliest; the first answer with that text), else its earliest answer."""
    stopped = Counter(answers[i][0] for i in places if answers[i][1] == "stop")
    if not stopped:
        return places[0]
    most = max(stopped.values())
    text = next(t for t in stopped if stopped[t] == most)                         # a Counter keeps the order first written
    return next(i for i in places if answers[i][1] == "stop" and answers[i][0] == text)


def option_text(names: list[str]) -> str:
    """A list as one option: its names on one line, joined by NAME_JOIN."""
    return NAME_JOIN.join(one_line(n) for n in names)
