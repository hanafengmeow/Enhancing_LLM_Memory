"""One paper's kept candidates turned into its options, and the checks every option must pass before a run is
written (the user, 2026-11-30: the numbers and the format are checked; no stray symbol or space may reach a question).

- What enters: a candidate labelled names enters with its text as written; one labelled names_plus_text with the names
  the judge read out of it, joined by "; " (the scores' separator); no other label can be kept (KEEPABLE).
- Two things are taken out of a kept text before its names are read (``visible``, AND_ITEM). (1) Every invisible
  character that is no white space (Unicode categories Cc and Cf; a line break or a tab stays, the splitter reads
  them): found in the second trial run as a backspace after every name of one answer. (2) The word "and" at the start
  of an item after a semicolon on the same line ("A; B; and C"): the scores' splitter drops that word after a comma or
  between two names, not after a semicolon, so "and C" became a name, a person of its own, and "A; B; and C" another
  list than "A; B; C" (394 options of the first trial run on all papers).
- The last name of an answer cut at the token limit is dropped, as the scores drop it, for a candidate labelled names.
  A candidate labelled names_plus_text keeps every name the judge read, also when the answer was cut (the user,
  2026-12-01: "截断的保留最后一个名字"): the judge read the names out of the text, and the cut often fell in the words
  after them.
- The lists: shared_core.authorship.lists.group_answers (the same people = one list, name order and spelling ignored).
- A name written more than once in an answer is kept once, at its first place (results.REPEAT_RULE; the user,
  2026-12-01: "去重"): "A; B; A; B; A" names two people, not five. Lists that hold the same people once the repeats
  are gone are one option, shown as the first of them written without a repeat, else the first. Why: 11.3% of the
  lists hold a repeated name (the model loops when it does not know), they name a true author as often as plain lists
  (6.7% and 5.6% against 6.3%), 243 papers have a true author only in such lists, and shown as written about 12,000
  options would be one name dozens of times.
- An option's text: the names of the list's shown candidate, each once, on one line with single spaces and without a
  final full stop (numbered.one_line), joined by ", ".
- ``check_options`` refuses what must never be written (a bug, not data): numbers that do not run 1, 2, ...; an empty
  text or name; white space at an end or doubled; a line break, a tab or any other control, format or separator
  character; a name twice in one option; a candidate in two options or a kept candidate with names in none; two
  options with the same people or showing the same text.
- ``flags_of`` reports (results.FLAG_MEANING) what a name list rarely holds but a model may write, such as a digit, a
  symbol, a name of one word. A list with a flag the experiment file excludes is no option (the user, 2026-12-01:
  "带标记的先不进数据集"): it is written to flagged.jsonl with its flags, nothing is deleted, and the options are
  numbered over the lists that remain.
"""

from __future__ import annotations

import re
import unicodedata

from shared_core.authorship.lists import SHOWN_JOIN, group_answers
from shared_core.authorship.questions.numbered import NAME_JOIN, one_line

from ..judge.results import NAMES, NAMES_PLUS_TEXT
from .results import OUT_FLAGGED, OUT_LABEL, OUT_NO_NAME

PLAIN_PUNCTUATION = ".-'’,"                  # what a plain name list holds besides letters and spaces
INVISIBLE = ("Cc", "Cf")                     # control and format characters: never part of a shown name
AND_ITEM = re.compile(r";(?:[^\S\n]|[*_])*and[^\S\n]+(?=\S)", re.IGNORECASE)   # "; and C" (also "*;* and C") on one line: the
#                                                                    list word before the last item; never across a line break
KEEPABLE = (NAMES, NAMES_PLUS_TEXT)          # the labels a run may keep: the ones used_text has a rule for
STOP = "stop"                                # the finish reason of an answer the model ended itself
ORDINALS = "ªº"                              # "M.ª Teresa": Spanish abbreviations, no other script


def visible(text: str) -> str:
    """``text`` without its invisible characters: every character of INVISIBLE that is no white space is taken out.
    White space stays as written: the scores' splitter reads a line break as the end of a name in a list written one
    name a line, and as the end of the list before a remark (code review LISTS-1: made a space, "Len Bass\\nPaul
    Clements" was one person). "Ann\\u200b Lee \\x08; Bo\\nPark" -> "Ann Lee ; Bo\\nPark"."""
    return "".join(ch for ch in text if ch.isspace() or unicodedata.category(ch) not in INVISIBLE)


def has_invisible(text: str) -> bool:
    """Whether ``visible`` takes a character out of ``text``."""
    return any(not ch.isspace() and unicodedata.category(ch) in INVISIBLE for ch in text)


def used_text(label: str, text: str, read_names: list[str] | None, keep: tuple[str, ...]) -> str | None:
    """What a candidate enters with (module docstring); None when its label is not kept."""
    if label not in keep:
        return None
    if label == NAMES:
        return AND_ITEM.sub("; ", visible(text))
    if label == NAMES_PLUS_TEXT:
        return AND_ITEM.sub("; ", visible(SHOWN_JOIN.join(read_names or [])))
    raise ValueError(f"no rule for a kept candidate labelled {label!r}")


def flags_of(names: list[str], removed: bool) -> list[str]:
    """The format flags of an option with these shown names (results.FLAG_MEANING), in that table's order."""
    text = NAME_JOIN.join(names)
    letters = [ch for ch in text if ch.isalpha()]
    tokens = [[t.strip(PLAIN_PUNCTUATION) for t in n.split()] for n in names]
    found = {
        "one_token_name": any(len(n.split()) == 1 for n in names),
        "initials_only_name": any(t and all(len(x) == 1 and x.isalpha() for x in t) for t in tokens),
        "no_letter_name": any(not any(ch.isalpha() for ch in n) for n in names),
        "comma_in_name": any("," in n for n in names),
        "and_word": any(n.lower() == "and" or n.lower().startswith("and ") for n in names),
        "digit": any(unicodedata.category(ch).startswith("N") for ch in text),      # Nd, and "Ⅲ" (Nl), "³" (No)
        "symbol": any(not (ch.isalnum() or ch == " " or ch in PLAIN_PUNCTUATION) for ch in text),
        "non_latin": any("LATIN" not in unicodedata.name(ch, "") and ch not in ORDINALS for ch in letters),
        "invisible_removed": removed,
    }
    return [k for k, v in found.items() if v]


def paper_options(candidates: list[dict], labels: list[str], read_names: list, keep: tuple[str, ...],
                  exclude: tuple[str, ...]) -> tuple[list[dict], list[dict], list[dict]]:
    """``(candidate rows, option rows, flagged list rows)`` of one paper, without the paper's id (results.
    CANDIDATE_COLUMNS, OPTION_COLUMNS, FLAGGED_COLUMNS): ``candidates`` the answer run's rows in the pool's order,
    ``labels`` and ``read_names`` the judge's, one per candidate. A list that carries a flag of ``exclude`` is no
    option: it goes to the flagged rows (the user, 2026-12-01: flagged lists stay out of the dataset for now), and the
    options are numbered 1, 2, ... over the lists that remain, in the order first written."""
    used = [used_text(lab, c["text"], names, keep) for c, lab, names in zip(candidates, labels, read_names)]
    removed = [has_invisible(c["text"] if lab == NAMES else SHOWN_JOIN.join(names or []))
               for c, lab, names in zip(candidates, labels, read_names)]
    places = [i for i, u in enumerate(used) if u is not None]
    # the names the judge read are complete: only a candidate entering with its own text loses the last name of a cut answer
    grouped = group_answers([(used[i], candidates[i]["finish_reason"] if labels[i] == NAMES else STOP) for i in places])
    option_of, flagged_members, options, flagged = {}, set(), [], []
    same_people: dict[tuple, list[dict]] = {}                   # the lists by their people, each person once
    for lst in grouped["lists"]:
        same_people.setdefault(tuple(sorted(set(lst["people"]))), []).append(lst)
    for people, lists in same_people.items():
        written = [[one_line(n) for n in lst["shown_names"]] for lst in lists]
        first = next((i for i, names in enumerate(written) if len(set(names)) == len(names)), 0)
        names = list(dict.fromkeys(written[first]))             # each name once, at its first place
        shown = places[lists[first]["shown"]]
        row = {"text": NAME_JOIN.join(names), "names": names, "people": list(people),
               "members": sorted(places[m] for lst in lists for m in lst["members"]), "shown": shown,
               "repeats_removed": len(written[first]) - len(names), "flags": flags_of(names, removed[shown])}
        if set(row["flags"]) & set(exclude):
            flagged.append(row)
            flagged_members.update(row["members"])
        else:
            options.append({"option": len(options) + 1, **row})
            option_of.update({m: len(options) for m in row["members"]})
    names_of = dict(zip(places, grouped["names"]))

    def out(i: int) -> str | None:
        return (OUT_LABEL if used[i] is None else OUT_NO_NAME if not names_of.get(i) else
                OUT_FLAGGED if i in flagged_members else None)
    rows = [{"candidate": i, "label": labels[i], "kept": used[i] is not None, "used_text": used[i],
             "finish_reason": c["finish_reason"], "names": names_of.get(i, []), "option": option_of.get(i), "out": out(i)}
            for i, c in enumerate(candidates)]
    return rows, options, flagged


def text_problem(text: str) -> str | None:
    """What is wrong with a shown text (an option or one of its names), or None: empty; white space at an end or
    doubled; a character that is a line break, a tab, another control or format character, or a space other than the
    plain one."""
    if not text:
        return "empty"
    if text != text.strip():
        return "white space at an end"
    if "  " in text:
        return "two spaces in a row"
    for ch in text:
        cat = unicodedata.category(ch)
        if cat in INVISIBLE or (cat.startswith("Z") and ch != " "):
            return f"the character U+{ord(ch):04X} ({cat})"
    return None


def check_options(paper_id: str, rows: list[dict], options: list[dict], flagged: list[dict], exclude: tuple[str, ...]) -> None:
    """Refuse (ValueError) a paper whose options must not be written (module docstring). ``rows``, ``options``,
    ``flagged``: as ``paper_options`` returns them; ``exclude``: the flags that keep a list out of the options."""
    def fail(what: str):
        raise ValueError(f"paper {paper_id}: {what}")
    if [o["option"] for o in options] != list(range(1, len(options) + 1)):
        fail(f"its options are numbered {[o['option'] for o in options]}, not 1 to {len(options)}")
    for o in [*options, *flagged]:
        name = f"option {o['option']}" if "option" in o else f"the flagged list of candidate {o['shown']}"
        for what, text in [("text", o["text"]), *(("name", n) for n in o["names"])]:
            wrong = text_problem(text)
            if wrong:
                fail(f"{name}: its {what} {text!r}: {wrong}")
        if o["text"] != NAME_JOIN.join(o["names"]):
            fail(f"{name}: its text is not its names joined by {NAME_JOIN!r}")
        if o["shown"] not in o["members"]:
            fail(f"{name}: its shown candidate {o['shown']} is not one of its members")
        if len(set(o["names"])) != len(o["names"]):
            fail(f"{name}: a name is written twice in {o['text']!r}")
        if ("option" in o) == bool(set(o["flags"]) & set(exclude)):
            fail(f"{name}: its flags {o['flags']} do not fit the excluded flags {sorted(exclude)}")
    people = [tuple(o["people"]) for o in [*options, *flagged]]
    if len(set(people)) != len(people):
        fail("two lists hold the same people")
    texts = [o["text"] for o in options]
    if len(set(texts)) != len(texts):
        fail(f"two options show the same text {next(t for t in texts if texts.count(t) > 1)!r}")
    members = [m for o in [*options, *flagged] for m in o["members"]]
    if len(set(members)) != len(members):
        fail("a candidate is in two lists")
    by_member = {m: o["option"] for o in options for m in o["members"]}
    in_flagged = {m for o in flagged for m in o["members"]}
    for r in rows:
        want = by_member.get(r["candidate"])
        if r["option"] != want:
            fail(f"candidate {r['candidate']} says option {r['option']}, the options say {want}")
        reason = (OUT_LABEL if not r["kept"] else OUT_NO_NAME if not r["names"] else
                  OUT_FLAGGED if r["candidate"] in in_flagged else None)
        if r["out"] != reason or (r["option"] is None) != (reason is not None):
            fail(f"candidate {r['candidate']}: kept {r['kept']} with {len(r['names'])} names, option {r['option']}, out "
                 f"{r['out']!r} where {reason!r} is expected")
