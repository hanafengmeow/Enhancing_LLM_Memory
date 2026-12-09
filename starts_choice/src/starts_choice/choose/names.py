"""The names question (designdoc.md, Step choose; the user, 2026-12-09): a paper's options are name spellings (a people
run: every distinct spelling, nothing merged), shown on one line separated by "; " (people.results.NAME_SEPARATOR) in
the order of the question (questions.planned: a seeded base order and its rotations); the model writes the names it
is sure of, separated by "; ", or "none" (config/prompts/mc_write_names.txt, the user's text). The answer is written
greedily and stored raw: its text, token ids, finish reason, each token's log p and the end token's, with the options
in the order shown. There is no number, so no position is read out, and nothing is parsed here: which names the model
wrote is read later, on the CPU.

Example: the spellings "Karen L. Schmitz", "Tetsuo Imai", "Kathryn H. Schmitz", "Toshio Imai" (one person each pair
to the core's matcher, all four shown) give the line "Candidate names: Karen L. Schmitz; Tetsuo Imai; Kathryn H.
Schmitz; Toshio Imai". A name that holds ";" would read as two names: refused (the people step refuses it first).
"""

from __future__ import annotations

from pathlib import Path

from shared_core.authorship.questions.mc4 import mc_messages
from shared_core.llm.batching import token_ids
from shared_core.llm.chat import render_chat

from ..people.results import NAME_SEPARATOR
from .questions import answer_row
from .readout import written_answers


def names_text(prompt: Path, title: str, year, names: list[str]) -> str:
    """The names question of ``prompt`` for the names in the order shown: {title}, {year} and {names}, the names joined
    by NAME_SEPARATOR on one line. ValueError for an empty name or one holding the separator's ";" (the people step
    refuses both before they are written; here the line would read otherwise)."""
    bad = [n for n in names if not n or NAME_SEPARATOR.strip() in n]
    if bad or not names:
        raise ValueError(f"the names question needs names without {NAME_SEPARATOR.strip()!r}, at least one: {bad or names}")
    return prompt.read_text(encoding="utf-8").format(title=title, year=year, names=NAME_SEPARATOR.join(names))


def names_prompt(tokenizer, prompt: Path, title: str, year, names: list[str]) -> str:
    """The names question in the model's chat template, one user message (as every question of the project), ending
    where the answer begins."""
    return render_chat(tokenizer, mc_messages(names_text(prompt, title, year, names)))


def ask_names(model, tokenizer, prompt: Path, papers: dict[str, dict], items: list[dict], max_new_tokens: int,
              batch_size: int) -> list[dict]:
    """The rows of the planned names questions ``items`` (results.NAMES_QUESTION_COLUMNS), in their order: the answer
    each question got, written greedily and stored raw (its text, token ids, finish reason and each token's log p, the
    end token's), with the options in the order shown. No position is read out and nothing is parsed (module
    docstring). Asked longest prompt first, as questions.ask (a batch is padded to its longest prompt)."""
    rows = [token_ids(tokenizer, names_prompt(tokenizer, prompt, papers[it["paper_id"]]["title"],
                                              papers[it["paper_id"]]["year"], it["texts"])) for it in items]
    by_length = sorted(range(len(items)), key=lambda i: (-len(rows[i]), i))
    written = dict(zip(by_length, written_answers(model, tokenizer, [rows[i] for i in by_length], max_new_tokens,
                                                  batch_size, None)))
    return [answer_row(it, written[i], len(rows[i])) for i, it in enumerate(items)]
