"""How a reply to a numbered names question is read (gen-select's question ``names``: the paper's candidate names are
numbered 1..n and the model writes the numbers of every name it takes for an author, separated by commas, or "none").
Pure functions of the reply's text, its finish reason and n; which name stands behind a number is the caller's
(``shown`` of the row, gen_select.choose.results.option_names).

The three forms of a reply (``read_numbers``), after a leading "Answer:" is removed (common.replies.without_answer_prefix):

    none      the reply "none" (common.replies.is_none): the model takes no name
    numbers   nothing but ASCII numbers separated by "," or ";" (spaces allowed, one trailing separator allowed). The
              answer is the options behind the numbers within 1..n, each once, in the order written. A number that is
              no number of the question stands for nothing; a number written again counts once
    other     anything else (names written out, "34: none", an explanation, an empty reply): the caller hands the
              reply over as written, and the common scoring steps read whatever names it holds

The rule for cut answers (the user, 2026-12-14) applied to a number list: a reply cut at the token limit
(finish_reason "length", the panel's CUT_OFF_REASON) that does not end in a separator loses its last number first,
since that number may be unfinished ("4, 1" may be the start of "4, 12").

Worked examples (n = 30 options):
    "3, 17, 5"                 -> numbers 3, 17, 5
    "Answer: 3; 17;"           -> numbers 3, 17 (a leading "Answer:"; ";" separates; a trailing separator)
    "3, 31, 3, 5"              -> numbers 3, 5 (31 is no number of the question; the second 3 counts once)
    "4, 1" cut at the limit    -> numbers 4 (the last number is dropped); "4, 1," cut -> numbers 4, 1
    "none", "None.", "Answer: none" -> none
    "Kaiming He, Jian Sun", "34: none", "3 and 5", "" -> other
"""

from __future__ import annotations

import re
from typing import Iterable, NamedTuple

from shared_core.authorship.metrics.panel import CUT_OFF_REASON

from ...common.replies import is_none, without_answer_prefix

NONE, NUMBERS, OTHER = "none", "numbers", "other"            # the forms of a reply
SEPARATORS = ",;"
NUMBER_RULE = ("after a leading 'Answer:' is removed: 'none' takes no name; a reply of nothing but ASCII numbers separated by "
               "',' or ';' takes the options behind the numbers within 1..n, each once, in the order written (a number out of "
               "range stands for nothing); a number list cut at the token limit that does not end in a separator loses its "
               "last number first; any other reply is scored as written")
_NUMBER = re.compile(r"[0-9]+")
_NUMBER_LIST = re.compile(r"[0-9]+(?:\s*[,;]\s*[0-9]+)*\s*[,;]?")

# What ``reply_counts`` counts over the replies of a run (the one definition; a source records them in its settings).
COUNTS = {
    "replies": "replies read (one an order of every paper asked)",
    "none": "replies that are 'none'",
    "number_lists": "replies that are a list of numbers",
    "other_text": "replies that are neither: scored as written",
    "answer_prefix": "replies that began with 'Answer:' (removed before the form is told)",
    "out_of_range": "number lists holding a number that is no number of the question (it stands for nothing)",
    "repeated": "number lists holding a number of the question more than once (it counts once)",
    "cut": "replies cut at the token limit",
    "cut_last_number_dropped": "of those, number lists that lost their last number (it may be unfinished)",
}


class NumberedReply(NamedTuple):
    """One reply as read. ``numbers``: the numbers chosen, within 1..n, each once, in the order written (empty unless
    the form is NUMBERS); ``out_of_range``, ``repeated``: how many written numbers were left out as no number of the
    question, and as written before; ``last_dropped``: the cut rule took the last number; ``cut``: the reply was cut
    at the token limit; ``answer_prefix``: it began with "Answer:"."""
    form: str
    numbers: tuple[int, ...] = ()
    out_of_range: int = 0
    repeated: int = 0
    last_dropped: bool = False
    cut: bool = False
    answer_prefix: bool = False


def read_numbers(text: str | None, finish_reason: str | None, n_options: int) -> NumberedReply:
    """The reply ``text`` of a question with ``n_options`` numbered options, read by the module's rule."""
    body = without_answer_prefix(text)
    cut, prefix = finish_reason == CUT_OFF_REASON, body != (text or "").strip()
    if is_none(body):
        return NumberedReply(NONE, cut=cut, answer_prefix=prefix)
    if not _NUMBER_LIST.fullmatch(body):
        return NumberedReply(OTHER, cut=cut, answer_prefix=prefix)
    written = [int(x) for x in _NUMBER.findall(body)]
    dropped = cut and body[-1] not in SEPARATORS
    if dropped:
        written = written[:-1]
    of_question = [k for k in written if 1 <= k <= n_options]
    chosen = tuple(dict.fromkeys(of_question))
    return NumberedReply(NUMBERS, chosen, len(written) - len(of_question), len(of_question) - len(chosen), dropped, cut, prefix)


def reply_counts(replies: Iterable[NumberedReply]) -> dict:
    """COUNTS over ``replies``, every key present (0 where nothing was counted)."""
    out = dict.fromkeys(COUNTS, 0)
    for r in replies:
        out["replies"] += 1
        out[{NONE: "none", NUMBERS: "number_lists", OTHER: "other_text"}[r.form]] += 1
        out["answer_prefix"] += r.answer_prefix
        out["out_of_range"] += r.out_of_range > 0
        out["repeated"] += r.repeated > 0
        out["cut"] += r.cut
        out["cut_last_number_dropped"] += r.last_dropped
    return out
