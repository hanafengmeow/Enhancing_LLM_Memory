"""One paper's kept candidates turned into its options, and the checks every option must pass before a run is
written (the user, 2026-11-30: the numbers and the format are checked; no stray symbol or space may reach a question).

- What enters: a candidate labelled names enters with its text as written; one labelled names_plus_text with the names
  the judge read out of it, joined by "; " (the scores' separator); no other label can be kept (KEEPABLE).
- Two things are taken out of a kept text before its names are read (``visible``, AND_ITEM). (1) Every invisible
  character that is no white space (Unicode categories Cc and Cf; a line break or a tab stays, the splitter reads
  them): found in the second trial run as a backspace after every name of one answer. (2) The word "and" at the start
  of an item after a semicolon ("A; B; and C"; on the semicolon's line): the scores' splitter drops that word after a comma or
  between two names, not after a semicolon, so "and C" became a name, a person of its own, and "A; B; and C" another
  list than "A; B; C" (394 options of the first trial run on all papers).
- The last name of an answer cut at the token limit is dropped, as the scores drop it, for a candidate labelled names.
  A candidate labelled names_plus_text keeps every name the judge read, also when the answer was cut (the user,
  2026-12-01: "截断的保留最后一个名字"): the judge read the names out of the text, and the cut often fell in the words
  after them.
- The lists: shared_core.authorship.lists.group_answers (the same people = one list, name order and spelling ignored).
- A name written more than once in an answer is kept once, at its first place (results.REPEAT_RULE; the user,
  2026-12-01: "去重"): "A; B; A; B; A" names two people, not five. The same name is the same text once it is on one
  line with single spaces and without a final full stop (numbered.one_line), nothing looser (the user, 2026-12-01,
  code review LISTS-6: "规则一"): the matcher's "same person" is a surname and a first initial, so "J. H. Kim" and
  "J. S. Kim" would be one name, and two spellings of one person ("Len Bass", "L. Bass") stay two names. The repeats
  go before the lists are formed (group_answers, unique_by), so the lists, their people and the shown names all rest
  on the names that remain. Why repeats go at all: 11.3% of the lists hold a repeated name (the model loops when it
  does not know), they name a true author as often as plain lists (6.7% and 5.6% against 6.3%), 243 papers have a true
  author only in such lists, and shown as written about 12,000 options would be one name dozens of times.
- An option's text: the names of the list's shown candidate, each once, on one line with single spaces and without a
  final full stop (numbered.one_line), joined by ", ".
- ``check_options`` refuses what must never be written (a bug, not data): numbers that do not run 1, 2, ...; an empty
  text or name; white space at an end or doubled; a line break, a tab or any other control, format or separator
  character; a text that is not its names joined; a name twice in one option; an option with an excluded flag; two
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
from shared_core.authorship.metrics.panel import answer_names
from shared_core.authorship.questions.numbered import NAME_JOIN, one_line
from shared_core.llm.generation import FINISH_REASONS

from ..judge.results import NAMES, NAMES_PLUS_TEXT
from .results import OUT_FLAGGED, OUT_LABEL, OUT_NO_NAME

PLAIN_PUNCTUATION = ".-'’,"                  # what a plain name list holds besides letters and spaces
INVISIBLE = ("Cc", "Cf")                     # control and format characters: never part of a shown name
# "; and C" (also "*;* and C"): the list word before the last item, on the line of its semicolon. The item may follow
# on the next line ("A; and\nB"). A line that starts with the word is left alone ("A; B;\nAnd I am not sure" is a remark;
# "A;\nand B" then keeps the name "and B", which the flag and_word marks), and an empty line is never crossed.
_GAP = r"(?:[^\S\n]|[*_])*"
AND_ITEM = re.compile(rf";{_GAP}and(?:[^\S\n]+|[^\S\n]*\n[^\S\n]*)(?=\S)", re.IGNORECASE)
KEEPABLE = (NAMES, NAMES_PLUS_TEXT)          # the labels a run may keep: the ones used_text has a rule for
STOP = FINISH_REASONS[0]                     # "stop": the finish reason of an answer the model ended itself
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
    answers = [(used[i], candidates[i]["finish_reason"] if labels[i] == NAMES else STOP) for i in places]
    read = dict(zip(places, (answer_names(text, finish) for text, finish in answers)))        # as read, repeats included
    grouped = group_answers(answers, unique_by=one_line)       # each name once (REPEAT_RULE), then the lists
    option_of, flagged_members, options, flagged = {}, set(), [], []
    for lst in grouped["lists"]:
        names = [one_line(n) for n in lst["shown_names"]]
        shown = places[lst["shown"]]
        row = {"text": NAME_JOIN.join(names), "names": names, "people": lst["people"],
               "members": [places[m] for m in lst["members"]], "shown": shown,
               "repeats_removed": len(read[shown]) - len(names), "flags": flags_of(names, removed[shown])}
        if set(row["flags"]) & set(exclude):
            flagged.append(row)
            flagged_members.update(row["members"])
        else:
            options.append({"option": len(options) + 1, **row})
            option_of.update({m: len(options) for m in row["members"]})

    def out(i: int) -> str | None:
        return (OUT_LABEL if used[i] is None else OUT_NO_NAME if not read[i] else
                OUT_FLAGGED if i in flagged_members else None)
    rows = [{"candidate": i, "label": labels[i], "kept": used[i] is not None, "used_text": used[i],
             "finish_reason": c["finish_reason"], "names": read.get(i, []), "option": option_of.get(i), "out": out(i)}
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


def check_options(paper_id: str, options: list[dict], flagged: list[dict], exclude: tuple[str, ...]) -> None:
    """Refuse (ValueError) a paper whose options must not be written (module docstring). ``options``, ``flagged``: as
    ``paper_options`` returns them; ``exclude``: the flags that keep a list out of the options."""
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
