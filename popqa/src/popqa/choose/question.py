"""The choice question of one text (docs/designdoc.md, choose): the prompt file config/prompts/choose_answer.txt (the
user's approval of 2026-12-09) with the question and the options put in by replacement (never str.format, so braces
in a question or an option are sent as written), one user message in the chat template (thinking off).

Orders: the options in a seeded order of the text (shared_core numbered.shuffled: sha256 of seed, text id, option)
and its n_orders rotations, each by 1/n_orders of the list (numbered.shifts, rotated): n_orders orders with that many
options or more, else one per option (2 options: 2 orders), so every option stands once in each 1/n_orders of the
line (the full run: n_orders 8)."""

from __future__ import annotations

from pathlib import Path

from shared_core.authorship.questions.numbered import rotated, shifts, shuffled
from shared_core.common.files import sha256_file
from shared_core.llm.chat import render_chat

PROMPT_FILE = Path(__file__).resolve().parents[3] / "config" / "prompts" / "choose_answer.txt"
SEPARATOR = "; "
FIELDS = ("{question}", "{options}")


def template() -> str:
    t = PROMPT_FILE.read_text(encoding="utf-8")
    if any(t.count(f) != 1 for f in FIELDS):
        raise ValueError(f"{PROMPT_FILE.name}: {FIELDS} must each appear once")
    return t


def prompt_sha256() -> str:
    return sha256_file(PROMPT_FILE)


def question_text(question: str, options: list[str]) -> str:
    """The question for the options in the order shown; an option holding "; " is refused (merge writes it ", ")."""
    if any(SEPARATOR.strip() in o for o in options):
        raise ValueError("an option holds the separator ';'")
    return template().replace("{options}", SEPARATOR.join(options)).replace("{question}", question)


def question_prompt(tokenizer, question: str, options: list[str]) -> str:
    return render_chat(tokenizer, [{"role": "user", "content": question_text(question, options)}])


def orders(options: list[dict], seed: int, text_id: str, n_orders: int) -> list[dict]:
    """The orders of one text's options (``{"option", "text"}``): ``{"order", "shift", "shown" (the option numbers in
    the order shown), "texts"}`` each."""
    base = shuffled([{"id": o["option"], "text": o["text"]} for o in options], seed, text_id)
    out = []
    for order, shift in enumerate(shifts(len(base), n_orders)):
        shown = rotated(base, shift)
        out.append({"order": order, "shift": shift, "shown": [o["id"] for o in shown], "texts": [o["text"] for o in shown]})
    return out
