"""The question over a paper's options (designdoc.md, Step choose; the user, 2026-12-01): every option of the paper's
table from the options run is shown, in a seeded base order and its rotations (shared_core.authorship.questions.
numbered, gen-select's Step 3b), asked with the experiment's prompt file (config/prompts/). The model writes its
answer; the answer is recorded as written, with the options in the order shown and the log probability of each token
it wrote. Nothing is parsed, voted, averaged or picked here (the user, 2026-11-30: the orders may disagree, so each is
kept; reading them comes after the data).

Two questions; the experiment file names the options run and the prompt, and the options step decides the question
(the user, 2026-12-08: which options are fed back is decided where the options are made, never here):

    lists    one author list an option (the lists step), numbered 1..n one a line ("1: <list>"); the model writes one
             number (mc_choose_lists_v2.txt); the positions a number is written at are read out (below). ``ask``
    people   one name spelling an option (the people step), all on one line separated by "; " in the order shown;
             the model writes the names it is sure of, separated by "; ", or "none" (mc_write_names_v2.txt; the user,
             2026-12-09). There is no number, so no position is read out. Its prompt and rows: names.py

Each prompt names its options by its own placeholder ({options}: the numbered lines; {names}: the line of names);
``check_prompt`` refuses a prompt file that lacks its question's placeholder or holds the other's.

The read-out of the numbered question. A number above 9 is two tokens ("17" = "1", "7"), so one position does not
give a number's probability:

    first    the first position of the answer: the log p of each digit 0..9, of the end-of-turn token, and the 5 most
             likely tokens (the same forward pass the written answer starts from)
    second   the same read-out of the position after the prompt followed by a digit d, for the digits the experiment
             file names (``second_digits``): "leading", each digit that can begin a two-digit number of the question
             (10 * d <= n; a question of at most 9 options has none), or "all", every digit 1..9.
             P(a number of two digits d e) = P(first = d) x P(second = e after d);
             P(the one-digit number d) = P(first = d) x P(no digit after d).
             With "leading" the position after a digit that begins no number of the question is not read (after "4"
             when n = 32), so P(no digit after it) is not known there and has to be taken as 1; "all" reads it. What a
             model would write after a second digit is read in neither (code review Q15; the user, 2026-12-01: the
             smoke test reads all, the run of all papers is decided on what it shows).

A paper with fewer options than the options step's least (results.OPTION_STEPS: lists 2, since one list leaves
nothing to choose; people 1, since one name is still a yes-or-no question) is not asked and gets no row.
"""

from __future__ import annotations

from pathlib import Path

from shared_core.authorship.questions.numbered import question_prompt, rotated, shifts, shuffled
from shared_core.common.config import ConfigError
from shared_core.llm.batching import token_ids

from .readout import digit_ids, next_tokens, word_ids, written_answers
from .results import MIN_ASKED                       # noqa: F401  (the list question's least, read by the tests)

PROMPTS_DIR = Path(__file__).resolve().parents[3] / "config" / "prompts"
TOP = 5                  # the most likely tokens kept at each read-out position


NUMBER_KEYS = ("second_digits", "first_words")      # the experiment keys only the numbered question reads
FORM_KEYS = {"lists": NUMBER_KEYS, "people": ()}     # options_step -> the experiment keys its question reads beyond the rest
PLACEHOLDERS = {"lists": "{options}", "people": "{names}"}       # options_step -> where its prompt puts the options


def prompt_file(name: str) -> Path:
    """The prompt file ``name`` of starts_choice/config/prompts/; ConfigError when there is none."""
    file = PROMPTS_DIR / name
    if not file.is_file():
        raise ConfigError(f"no prompt file {file}")
    return file


def check_prompt(file: Path, options_step: str) -> None:
    """ConfigError when the prompt file does not hold the placeholder of ``options_step``'s question, or holds the
    other question's (a numbered prompt asked over names, or the reverse, would show no option)."""
    text = file.read_text(encoding="utf-8")
    mine = PLACEHOLDERS[options_step]
    others = [p for step, p in PLACEHOLDERS.items() if step != options_step and p in text]
    if mine not in text or others:
        raise ConfigError(f"{file.name}: the question over a {options_step} run puts its options at {mine}; this prompt "
                          f"{'holds ' + ', '.join(others) if others else 'lacks it'}")


def planned(options: dict[str, list[dict]], paper_ids: list[str], seed: int, n_orders: int, min_asked: int) -> list[dict]:
    """Every question to ask: per paper of ``paper_ids`` with ``min_asked`` options or more (``options``: {paper: its
    option rows of the options run}), one question per rotation of the paper's seeded base order: ``{"paper_id", "order",
    "shift", "shown" (the option numbers at the question's numbers 1..n), "texts" (their texts)}``, in the papers'
    order, then by order. The base order depends on the seed, the paper and the option's number only."""
    out = []
    for pid in paper_ids:
        rows = options.get(pid, [])
        if len(rows) < min_asked:
            continue
        base = shuffled([{"id": r["option"], "text": r["text"]} for r in rows], seed, pid)
        for order, shift in enumerate(shifts(len(base), n_orders)):
            shown = rotated(base, shift)
            out.append({"paper_id": pid, "order": order, "shift": shift, "shown": [o["id"] for o in shown],
                        "texts": [o["text"] for o in shown]})
    return out


SECOND_DIGITS = ("leading", "all")


def leading_digits(n_options: int) -> list[int]:
    """The digits that begin a two-digit number of a question of ``n_options`` options: 1 .. n_options // 10 (at most 9)."""
    return list(range(1, min(n_options // 10, 9) + 1))


def digits_read(n_options: int, second_digits: str) -> list[int]:
    """The digits after which the second position is read (module docstring): the leading digits, or all of 1..9."""
    if second_digits not in SECOND_DIGITS:
        raise ValueError(f"second_digits is one of {SECOND_DIGITS}, got {second_digits!r}")
    return leading_digits(n_options) if second_digits == "leading" else list(range(1, 10))


def ask(model, tokenizer, prompt: Path, papers: dict[str, dict], items: list[dict], max_new_tokens: int,
        batch_size: int, second_digits: str, first_words: list[str]) -> list[dict]:
    """The rows of the planned questions ``items`` (results.QUESTION_COLUMNS), in their order: the written answer of
    each, its tokens' log probabilities and its read-out (module docstring). ``papers``: {paper: its title and year};
    ``first_words``: the words whose log p is read at the first position beside the digits (each one token, else
    refused; [] reads none). The questions are asked longest prompt first (a batch is padded to its longest prompt,
    and the largest batch comes first, so a run that does not fit in memory fails at once)."""
    rows = [token_ids(tokenizer, question_prompt(tokenizer, prompt, papers[it["paper_id"]]["title"],
                                                 papers[it["paper_id"]]["year"], it["texts"])) for it in items]
    by_length = sorted(range(len(items)), key=lambda i: (-len(rows[i]), i))
    written = dict(zip(by_length, written_answers(model, tokenizer, [rows[i] for i in by_length], max_new_tokens,
                                                  batch_size, TOP, word_ids(tokenizer, first_words))))
    digits = digit_ids(tokenizer)
    after = [(i, d) for i in by_length for d in digits_read(len(items[i]["shown"]), second_digits)]
    second: dict[int, dict[str, dict]] = {}
    for (i, d), read in zip(after, next_tokens(model, tokenizer, [rows[i] + [digits[d]] for i, d in after], batch_size, TOP)):
        second.setdefault(i, {})[str(d)] = read
    return [{**answer_row(it, written[i], len(rows[i])), "first": written[i][1], "second": second.get(i, {})}
            for i, it in enumerate(items)]


def answer_row(item: dict, written: tuple, prompt_tokens: int) -> dict:
    """The columns every question's row has (results.ANSWER_COLUMNS), from a planned item and its ``written_answers``
    tuple (the numbered question here, the names question in names.py)."""
    answer, _, token_logps, end_logp = written
    return {"paper_id": item["paper_id"], "order": item["order"], "shift": item["shift"], "shown": item["shown"],
            "n_options": len(item["shown"]), "generated_text": answer.text, "finish_reason": answer.finish_reason,
            "n_tokens": answer.n_tokens, "token_ids": answer.token_ids, "token_logps": token_logps,
            "end_logp": end_logp, "prompt_tokens": prompt_tokens}
