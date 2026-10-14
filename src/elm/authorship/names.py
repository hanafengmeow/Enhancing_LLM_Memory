"""How an author name is written and keyed (plan v3, section 4): ``initial_surname`` ("Shelley Wu" ->
"S. Wu", the shared format of every multiple-choice option and candidate list), ``format_list`` (a list as
answer text: at most LIST_CAP names, then "et al.") and ``author_key`` (surname + first initial, the
matcher's level-4 rule; used for "no shared author" between option lists and for the split blocks).

The name parts come from the same parser as the matcher (nameparser's HumanName after the matcher's
"W.M." -> "W. M." spacing), so the formatted name is one the matcher grades as the same person. Names
the parser cannot split keep their text: a single token ("Arndt"), a bare surname with a lower-case
particle ("van Oudenaarden"), a name whose first word the parser reads as a title ("MD Rausher").
"""

from __future__ import annotations

import re

from nameparser import HumanName

from ..vendor.matcher import NameMatcher

FORMAT = "initial_surname"   # the value of the ``format`` column of mc_team.jsonl and candidates.jsonl
LIST_CAP = 8                 # names shown of a list; a longer list ends with ET_AL
ET_AL = "et al."
SEPARATOR = "; "             # the open question asks for a semicolon-separated list

_matcher = NameMatcher()     # the key follows this parser's reading of a name, nothing else
_JOINED_INITIALS = re.compile(r"([A-Z])\.([A-Z])")   # the matcher's preprocessing: "W.M." -> "W. M."


def _first_last(name: str) -> tuple[str, str]:
    """(first, last) as the matcher's parser reads them; '' where it finds none."""
    h = HumanName(_JOINED_INITIALS.sub(r"\1. \2", name))
    return h.first, h.last


def initial_surname(name: str) -> str:
    """"Shelley Wu" -> "S. Wu"; "P. Shaver" -> "P. Shaver"; "A. D. de Weck" -> "A. de Weck" (particles
    stay with the surname); "Jean-Pierre Dupont" -> "J. Dupont"; "Arndt" -> "Arndt". Deterministic."""
    name = " ".join(name.split())
    words = name.split()
    if len(words) < 2 or (words[0].islower() and words[0] in _matcher.surname_particles):
        return name
    first, last = _first_last(name)
    initial = next((c for c in first if c.isalpha()), "")
    if not initial or not last:
        return name
    return f"{initial.upper()}. {last}"


def shown_names(names: list[str], cap: int = LIST_CAP) -> list[str]:
    """The names a multiple-choice option shows, as a list: at most ``cap`` names, then "et al." (the question
    joins them with ", "). The same rule as format_list, which joins with "; " for answer text."""
    shown = list(names[:cap])
    if len(names) > cap:
        shown.append(ET_AL)
    return shown


def format_list(names: list[str], cap: int = LIST_CAP) -> str:
    """The list as answer text, "S. Wu; J. Park": at most ``cap`` names, then "; et al." when it is longer."""
    shown = list(names[:cap])
    if len(names) > cap:
        shown.append(ET_AL)
    return SEPARATOR.join(shown)


def author_key(name: str) -> str:
    """Surname + first initial as the matcher compares two names at level 4: "Yan Wang" and "Y. Wang" ->
    "wang_y"; "A. D. de Weck" -> "weck_a" (unidecoded, letters only, lower case, surname particles
    removed). A name in which the parser finds no first name or no surname ("Arndt", "MD Rausher") keeps
    its whole text and an empty initial ("arndt_"): the matcher matches such a name only as a whole."""
    parsed = _matcher._parse_single_name(name)
    parts = parsed["parsed_alpha"]
    last = parts["last_stripped"] or parts["last"]
    if not last or not parts["first"]:
        return f"{parsed['normalized_alpha']}_"
    return f"{last}_{parts['first'][0]}"
