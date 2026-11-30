"""The numbered question over a menu's lists (designdoc.md; the user, 2026-11-30): every distinct list of a pool's
first k candidates is one option, numbered 1..n, in a seeded base order and its rotations
(shared_core.authorship.questions.numbered, gen-select's Step 3b), asked with the experiment's prompt file
(config/prompts/). The model writes its answer; the answer is recorded as written, with the lists at the numbers it was
shown and the raw read-out of the answer's positions. Nothing is parsed, voted, averaged or picked here (the user:
the four orders may disagree, so each is kept; reading them comes after the data).

The read-out. A number above 9 is two tokens ("17" = "1", "7"), so one position does not give a number's probability:

    first    the first position of the answer: the log p of each digit 0..9, of the end-of-turn token, and the 5 most
             likely tokens (the same forward pass the written answer starts from)
    second   for each digit d that can begin a two-digit number of the menu (10 * d <= n): the same read-out of the
             position after the prompt followed by d. P(a number of two digits d e) = P(first = d) x P(second = e
             after d); P(the one-digit number d) = P(first = d) x P(no digit after d). A menu of at most 9 lists has
             no ``second``.

A menu with one list or none is not asked and gets no row (a question with one option has one answer to give).
"""

from __future__ import annotations

from pathlib import Path

from shared_core.authorship.questions.numbered import question_prompt, rotated, shifts, shuffled
from shared_core.common.config import ConfigError
from shared_core.llm.batching import token_ids

from .generate import digit_ids, next_tokens, written_answers

PROMPTS_DIR = Path(__file__).resolve().parents[3] / "config" / "prompts"
MIN_ASKED = 2            # one list leaves nothing to choose
TOP = 5                  # the most likely tokens kept at each read-out position


def prompt_file(name: str) -> Path:
    """The prompt file ``name`` of starts_choice/config/prompts/; ConfigError when there is none."""
    file = PROMPTS_DIR / name
    if not file.is_file():
        raise ConfigError(f"no prompt file {file}")
    return file


def menu_id(paper_id: str, pool: str, k: int) -> str:
    """What a menu's seeded base order is keyed by: each menu of a paper gets its own order."""
    return f"{paper_id}|{pool}@{k}"


def planned(lists: list[dict], seed: int, n_orders: int) -> list[dict]:
    """Every question to ask, from the list rows (results.LIST_COLUMNS) of the run: per menu (paper, pool, k) with
    MIN_ASKED lists or more, one question per rotation of its seeded base order: ``{"paper_id", "pool", "k", "order",
    "shift", "shown" (the list ids at numbers 1..n), "texts" (their options)}``, in the rows' menu order, then by
    order."""
    menus: dict[tuple, list[dict]] = {}
    for row in lists:
        menus.setdefault((row["paper_id"], row["pool"], row["k"]), []).append(row)
    out = []
    for (pid, pool, k), rows in menus.items():
        if len(rows) < MIN_ASKED:
            continue
        base = shuffled([{"id": r["list_id"], "text": r["option"]} for r in rows], seed, menu_id(pid, pool, k))
        for order, shift in enumerate(shifts(len(base), n_orders)):
            shown = rotated(base, shift)
            out.append({"paper_id": pid, "pool": pool, "k": k, "order": order, "shift": shift,
                        "shown": [o["id"] for o in shown], "texts": [o["text"] for o in shown]})
    return out


def leading_digits(n_options: int) -> list[int]:
    """The digits that begin a two-digit number of a menu of ``n_options`` lists: 1 .. n_options // 10 (at most 9)."""
    return list(range(1, min(n_options // 10, 9) + 1))


def ask(model, tokenizer, prompt: Path, papers: dict[str, dict], items: list[dict], max_new_tokens: int,
        batch_size: int) -> list[dict]:
    """The rows of the planned questions ``items`` (results.QUESTION_COLUMNS), in their order: the written answer of
    each and its read-out (module docstring). The questions are asked longest prompt first (a batch is padded to its
    longest prompt, and the largest batch comes first, so a run that does not fit in memory fails at once)."""
    rows = [token_ids(tokenizer, question_prompt(tokenizer, prompt, papers[it["paper_id"]]["title"],
                                                 papers[it["paper_id"]]["year"], it["texts"])) for it in items]
    by_length = sorted(range(len(items)), key=lambda i: (-len(rows[i]), i))
    written = dict(zip(by_length, written_answers(model, tokenizer, [rows[i] for i in by_length], max_new_tokens,
                                                  batch_size, TOP)))
    digits = digit_ids(tokenizer)
    after = [(i, d) for i in by_length for d in leading_digits(len(items[i]["shown"]))]
    second: dict[int, dict[str, dict]] = {}
    for (i, d), read in zip(after, next_tokens(model, tokenizer, [rows[i] + [digits[d]] for i, d in after], batch_size, TOP)):
        second.setdefault(i, {})[str(d)] = read
    out = []
    for i, it in enumerate(items):
        answer, first = written[i]
        out.append({"paper_id": it["paper_id"], "pool": it["pool"], "k": it["k"], "order": it["order"], "shift": it["shift"],
                    "shown": it["shown"], "n_options": len(it["shown"]), "generated_text": answer.text,
                    "finish_reason": answer.finish_reason, "n_tokens": answer.n_tokens, "token_ids": answer.token_ids,
                    "prompt_tokens": len(rows[i]), "first": first, "second": second.get(i, {})})
    return out
