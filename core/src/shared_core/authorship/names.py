"""How an author name is written and keyed (plan v3, section 4): ``initial_surname`` ("Shelley Wu" ->
"S. Wu", the shared format of every multiple-choice option and candidate list; ``initial_surnames`` for a
whole list), ``format_list`` (a list as
answer text: at most LIST_CAP names, then "et al."), ``scored_names`` (the names of a list that are
scored: the first LIST_CAP, never "et al."; the one rule of the gap stage, the label margins and the
steer score), ``first_name_text`` (one name written as the first name of a list: the gap stage's and the
steer score's rule; a single name is capped at OWN_NAME_MAX_WORDS words, ``cap_words``, so the model's
own first name -- the first thing it wrote, which may be a sentence -- cannot make ``own_margin`` a
length comparison), ``author_key`` (surname + first initial, the matcher's level-4 rule on one name as
written), ``shown_key`` and ``author_keys`` (the key of a name's SHOWN form, "initial. surname": the one
key of every comparison of authors' identity, see below), ``valid_key`` (the one filter for a key
without letters) and ``has_full_first_name`` (is the first name stored in full, not as an initial: the
papers on which a strict match is meaningful).

Identity is compared on the shown form (audit DUP-C2, 2026-10-14): the "no shared author" rule of the
team items, the coauthor stand-ins, the split blocks and leakage shares, the vectors build texts and
evaluate's leakage variant all use ``author_keys``. The model sees "initial. surname", so two names are
the same person for these rules when their shown forms key the same. Keying the stored text instead gave
5 of the 31,756 stored authors a second key: "Sanghyun (Hugh) Kim" is shown "S. Kim" (kim_s) but its stored
text keys hugh_s, so a false list could show the same "S. Kim" as the true list; the others are
"J. F. S. Júnior" (s_j, shown junior_j), "Ph.D V. Daniel Castracane" (castracane_v, shown castracane_p),
"邓晓斌 Deng Xiaobin" and "FR Ins. Astron. e Geof.".

The name parts come from the same parser as the matcher (nameparser's HumanName after the matcher's
"W.M." -> "W. M." spacing), so the formatted name is one the matcher grades as the same person. Names
the parser cannot split keep their text: a single token ("Arndt"), a bare surname with a lower-case
particle ("van Oudenaarden"), a name whose first word the parser reads as a title ("MD Rausher").

The two caps are settings (config/base.yaml, read once here; this module is their one owner, so every
importer of LIST_CAP or OWN_NAME_MAX_WORDS gets the base.yaml value): ``prepare.list_cap`` (8) and
``filter.own_name_max_words`` (6). The build card of the plan-v3 items (data/prepared/team_items_card.json)
records the list cap that built them.
"""

from __future__ import annotations

import re

from nameparser import HumanName

from ..common.config import load_config
from ..vendor.matcher import NameMatcher

FORMAT = "initial_surname"   # the value of the ``format`` column of mc_team.jsonl and candidates.jsonl
LIST_CAP = int(load_config()["prepare"]["list_cap"])   # names shown of a list; a longer list ends with ET_AL; only these names are scored
ET_AL = "et al."
SEPARATOR = "; "             # the open question asks for a semicolon-separated list
OWN_NAME_MAX_WORDS = int(load_config()["filter"]["own_name_max_words"])   # a single name written as a candidate keeps at most this many words (the own first name)

_matcher = NameMatcher()     # the key follows this parser's reading of a name, nothing else
# The words of the surname particles the matcher knows ("de", "van", "der", "los", ...): a lower-case word of a name
# that is one of these is part of the surname, not a sign that the string is a sentence (caa2's repairs read it).
PARTICLE_WORDS = frozenset(w for p in _matcher.surname_particles for w in p.split())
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


def initial_surnames(names: list[str]) -> list[str]:
    """Every name of a list in the shared format, in order and uncapped: ``["Shelley Wu", "Jae Park"]`` ->
    ``["S. Wu", "J. Park"]``. The true option of a team or coauthor item and the true list of a vectors
    build text (a question shows at most LIST_CAP of them, ``shown_names``)."""
    return [initial_surname(n) for n in names]


def shown_names(names: list[str], cap: int = LIST_CAP) -> list[str]:
    """The names a list shows, as a list: at most ``cap`` names, then "et al." when it is longer. The one
    owner of the cap: a multiple-choice option joins them with ", " (the question), ``format_list`` with
    "; " (answer text)."""
    shown = list(names[:cap])
    if len(names) > cap:
        shown.append(ET_AL)
    return shown


def format_list(names: list[str], cap: int = LIST_CAP) -> str:
    """The list as answer text, "S. Wu; J. Park": ``shown_names`` joined with SEPARATOR, so a longer list
    ends with "; et al."."""
    return SEPARATOR.join(shown_names(names, cap))


def scored_names(items: list) -> list:
    """The entries of a list that are scored, in order: the first LIST_CAP. A longer list is written with
    "et al." after them (``format_list``), and "et al." is never a name: the gap stage records no span for
    it, and the label margins and the steer score read the same first LIST_CAP positions, so the three
    agree on ``n_names`` and ``margin_all`` for every list length. Takes names or their per-name values."""
    return list(items[:LIST_CAP])


def cap_words(name: str, max_words: int = OWN_NAME_MAX_WORDS) -> str:
    """The first ``max_words`` words of a name (whitespace-joined). The model's own first name is the
    first thing it wrote before a ";" and can be a whole sentence; capping it keeps ``own_margin`` a
    comparison of names, not of lengths."""
    return " ".join(name.split()[:max_words])


def first_name_text(name: str, true_list: list[str]) -> str:
    """A single name written as the first name of a list of the true list's length: followed by ";" when
    the true list has more than one name, so its tokens are exactly the first name's tokens of such a
    list (the true first author alone then scores the same as position 1 of the true list). The name is
    capped at OWN_NAME_MAX_WORDS words (``cap_words``; a true author's formatted name is never that long).
    The one rule for the gap stage's candidates and the steer stage's fast score."""
    name = cap_words(name)
    return name + SEPARATOR.strip() if len(true_list) > 1 else name


def has_full_first_name(name: str) -> bool:
    """True when the first name is stored in full ("Shelley Wu", "Jean-Pierre Dupont"), False when it is
    an initial or initials ("S. Wu", "W.M. Lastname", "H.-P. Lee") or when the parser finds no first
    name ("Arndt", "MD Rausher"). A strict match (levels L1-L3) is meaningful only on such names."""
    first, last = _first_last(" ".join(name.split()))
    if not first or not last:
        return False
    return any(len([c for c in token if c.isalpha()]) >= 2 for token in re.split(r"[\s.\-]+", first))


def author_key(name: str) -> str:
    """Surname + first initial as the matcher compares two names at level 4: "Yan Wang" and "Y. Wang" ->
    "wang_y"; "A. D. de Weck" -> "weck_a" (unidecoded, letters only, lower case, surname particles
    removed). A name in which the parser finds no first name or no surname ("Arndt", "MD Rausher") keeps
    its whole text and an empty initial ("arndt_"): the matcher matches such a name only as a whole.
    This keys the name as written; to compare authors' identity use ``author_keys`` (the shown form)."""
    parsed = _matcher._parse_single_name(name)
    parts = parsed["parsed_alpha"]
    last = parts["last_stripped"] or parts["last"]
    if not last or not parts["first"]:
        return f"{parsed['normalized_alpha']}_"
    return f"{last}_{parts['first'][0]}"


def shown_key(name: str) -> str:
    """The key of a name as the model sees it: ``author_key(initial_surname(name))``. "Sanghyun (Hugh) Kim"
    -> "S. Kim" -> "kim_s" (``author_key`` of the stored text: "hugh_s"); "Yan Wang" and "Y. Wang" ->
    "wang_y". The same for a stored name and for its shown form (checked on all 31,756 stored authors,
    2026-10-14), so a caller may pass either."""
    return author_key(initial_surname(name))


def author_keys(names) -> set[str]:
    """The identity keys of some names, the one rule of every comparison of authors (the team items' "no
    shared author", the coauthor stand-ins, the split blocks and leakage shares, the vectors build texts,
    evaluate's leakage variant): ``shown_key`` of each name, names as stored or as shown, without the key of
    a name without letters (``valid_key``). ``["Sanghyun (Hugh) Kim", "", "Y. Wang"]`` -> {"kim_s", "wang_y"}."""
    return {k for k in map(shown_key, names) if valid_key(k)}


def valid_key(key: str) -> bool:
    """False for the key of a name without letters ("" or "_": an empty or punctuation-only name), which
    would link every such paper to every other. The one filter of such keys (``author_keys``, the coauthor
    stand-ins)."""
    return bool(key) and key != "_"
