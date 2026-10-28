"""Which spellings of one paper's answers are one person: the prior work's matcher, rule A (the user, 2026-10-28).

- Two spellings are one person when the prior work's matcher (shared_core.vendor.matcher, the one the scores use)
  matches them at level 1 to 4: the same text, the same text after unicode or punctuation clean-up, the same surname
  and full first name, or the same surname and first initial. Its level 5 (surname only, "Peter Wurman" and "Adam
  Wurman") is not a match, as the scores demote it (shared_core...recall.Scorer, threshold 4).
- The matcher's two rescues count too, tried as find_matches tries them: the plain comparison first, then the name
  with its last word moved to the front ("van Oudenaarden Alexander"), then the first word read as the surname
  ("Teplov A" = "A. Teplov"). So "Teplov A" and "Alexander Teplov" are one person, which surname + first initial
  alone splits ("a_teplov" against "teplov_a").
- The matcher compares a true author with a model's name and is not symmetric; here neither spelling is the truth, so
  two spellings are one person when it matches them either way round.
- Rule A, the first spelling stands for its person: the spellings are taken in the order the answers wrote them
  (sample index, then position in the answer); each joins the first person whose first spelling it matches, else
  starts a new person. Each spelling is compared with one written spelling, as the matcher compares a name with one
  true author.

Why A and not the connected components of the match (B) or surname + first initial alone (the rule before): on the
teammate's 30 answers per paper (Qwen3-32B, temperature 1.0, all 9,108 papers; counted 2026-10-28), the three rules
split the spellings into people differently in 13% (A vs B) and 39% (A vs surname + initial) of papers, but split the
answers into lists differently in only 6 and 34 papers; where A and surname + initial differ, A joins answers the
matcher scores as the same team ("Teplov A; Imai K" and "Alexander Teplov; Kosuke Imai"). B chains through the
rescues: "James R. Busch" ~ "Richard B. James" ~ "James R. Lang" become one person; A compares each spelling with the
first spelling only. What A gives up: its people depend on the order of the answers (fixed by the seeds, so rebuilt
the same every time), and a rescue can still join two people through the first spelling.
"""

from __future__ import annotations

from shared_core.vendor.matcher import NameMatcher

PEOPLE_RULE = ("one person = spellings the prior matcher matches at level 1-4 either way round, its swap and "
               "surname-first rescues included; each spelling joins the first person whose first spelling it matches "
               "(spellings in sample order, then answer order); two names of one person in one answer stay two")
MAX_LEVEL = 4.0          # the scores' threshold: level 5 (surname only) is no match

_matcher = NameMatcher()


def _level(label: str) -> float:
    return float(label.split("_")[0][1:])      # "L3.5_full_component_swapped" -> 3.5, as find_matches reads it


def _forms(spelling: str) -> tuple[dict, dict, dict]:
    """The matcher's parse of a spelling, plain, with its last word first, and with its first word as the surname."""
    parsed = _matcher._parse_single_name(spelling)
    return parsed, _matcher._create_swapped_name(parsed), _matcher._create_bibliographic_name(parsed)


def _matches(gt: tuple, other: tuple) -> bool:
    """find_matches' comparison of the true author ``gt`` with the model's name ``other``: plain, then swapped, then
    surname first, each tried only when the one before found nothing; a match up to MAX_LEVEL."""
    found = (_matcher._get_match(gt[0], other[0])
             or _matcher._get_match(gt[0], other[1], swapped=True)
             or _matcher._get_match(gt[0], other[2]))
    return found is not None and _level(found[0]) <= MAX_LEVEL


def _same(fa: tuple, fb: tuple) -> bool:
    """One person: the matcher matches the two parsed spellings either way round (neither is the truth)."""
    return _matches(fa, fb) or _matches(fb, fa)


def same_person(a: str, b: str) -> bool:
    """True when the matcher matches the spellings ``a`` and ``b`` at level 1-4, either way round."""
    return _same(_forms(a), _forms(b))


def assign_people(spellings: list[str]) -> list[int]:
    """The person of each spelling (rule A; ``spellings`` distinct, in the order written): 0, 1, ... in the order
    each person is first written."""
    firsts: list[tuple] = []
    out = []
    for s in spellings:
        forms = _forms(s)
        person = next((i for i, f in enumerate(firsts) if _same(f, forms)), None)
        if person is None:
            firsts.append(forms)
            person = len(firsts) - 1
        out.append(person)
    return out
