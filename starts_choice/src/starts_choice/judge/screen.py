"""The rule that clears a candidate as a clean list of names, so that only the other candidates are read (readers.py).

Added 2026-12-16 for the judge step of starts_choice (designdoc.md, step 2) on the models added that day (Llama 3.1 8B,
Mistral Small 3.2 24B, Qwen3 14B, Llama 3.3 70B; the user: Claude subagents read, not the paid judge). It is NOT used
by the paid judge (pipeline.run_judge), which reads every candidate, and it changes no earlier run.

A candidate is cleared (labelled "names" without a reader) when it is ONE line of ";"-separated items, each item a
person's name, and nothing else:
  - no digit, no quote mark, no ( ) :, no CJK or Hangul letter;
  - a trailing ";" is allowed (an answer cut at the token limit); an empty item inside the list is not;
  - an item is "Given Surname" or "Surname, Given" of 2 to 10 words; every word starts with a capital letter (letters
    with accents, hyphens and apostrophes allowed), or is an initial ("M."), or a name particle (van, der, de, ...);
    an item of initials only, or of 3 or more words of which half or more repeat ("S. S. S. S."), is not a name;
  - a name may be written twice, but a list where more than half of the items are repeats is a degenerate loop and
    goes to a reader.
Everything else goes to a reader: refusals, sentences, names with other words, repeated initials, one-word items.

Checked against the paid judge (2026-12-16, scratch, not a run): on all 291,456 candidates of Qwen3-32B's answer runs
starts-all-v3 the rule clears 272,237 (93.4%); the paid judge (judge/2026-11-30_qwen3-32b_starts-all-v3-sonnet55)
labelled 272,210 of them names, 16 names_plus_text and 11 broken, none no_names (on Qwen2.5-72B's candidates the code
review counted, with this rule before a lone capital counted as an initial, 10 of 275,950 cleared ones labelled
otherwise, 2 of them no_names). Shares sent to a reader on the new models' answer runs (same day): Llama 3.1 8B 36.8%,
Mistral Small 3.2 24B 6.5%, Qwen3 14B 15.2%.

Why a rule at all: the readers then read about 6 to 37% of the candidates instead of all 291,456 a model. What it gives
up: a text the rule clears is never read, so a list of real-looking but made-up words passes as names (as it would
with the paid judge, which never judges whether a name is real).
"""

from __future__ import annotations

import re

RULE = "screen_v1"                        # recorded in run.json; a changed rule is a new name
PARTICLES = frozenset({"van", "der", "den", "de", "la", "le", "von", "da", "di", "du", "del", "della", "dos", "das", "do",
                       "y", "e", "al", "el", "bin", "ben", "ter", "ten", "zu", "st.", "dela", "des", "het", "af"})
_NOT_IN_A_LIST = re.compile(r'[0-9"():\u201c\u201d\u3000-\u9fff\uac00-\ud7af]')
_INITIAL = re.compile(r"^[A-Z](?:[a-z]?\.)?$")          # "M.", "Th.", or a lone capital "S" (an initial without its ".")
_WORD = re.compile(r"^(?:[A-Z][a-z]?\.(?:-?[A-Z][a-z]?\.)*|[A-ZÀ-ɏ][\w'À-ɏ.-]*)$")
MIN_WORDS, MAX_WORDS = 2, 10


def _is_name(item: str) -> bool:
    """One item of the list: a person's name as the module docstring says."""
    if "," in item:                                    # "Surname, Given": one comma only
        surname, _, given = item.partition(",")
        if "," in given:
            return False
        words = surname.split() + given.split()
    else:
        words = item.split()
    if not MIN_WORDS <= len(words) <= MAX_WORDS or all(_INITIAL.match(w) for w in words):
        return False
    if any(w.lower() not in PARTICLES and not _WORD.match(w) for w in words):
        return False
    return not (len(words) >= 3 and len(set(words)) <= len(words) // 2)


def is_clean_list(text: str) -> bool:
    """True when ``text`` is cleared as a clean list of names (module docstring); False sends it to a reader.
    TypeError for anything that is not text: a missing candidate is a bug, never a list."""
    if not isinstance(text, str):
        raise TypeError(f"a candidate's text is text, got {type(text).__name__}")
    body = text.strip()
    if not body or "\n" in body or _NOT_IN_A_LIST.search(body):
        return False
    items = [x.strip() for x in body.split(";")]           # a final "." stays on its word ("Witt." is a name word, "S." an initial)
    if items and not items[-1]:                        # a trailing ";"
        items = items[:-1]
    if not items or any(not x for x in items) or not all(_is_name(x) for x in items):
        return False
    return len(set(items)) * 2 >= len(items)           # more than half repeats: a loop, to a reader
