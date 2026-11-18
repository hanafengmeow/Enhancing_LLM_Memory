"""The prompts of the study and the choice judgment shared by the selector and the diagnostic.

A choice question lists up to 8 author lists as options (A, B, ...), each in the shared "initial. surname" form and
capped as every multiple-choice option of the project (shared_core.authorship.names), and is asked in each of the given
option orders; the letter probabilities of each order (renormalised over the shown letters) are mapped back to the
options and averaged. The template is the experiment file's; it is a single user message in the chat template.
"""

from __future__ import annotations

import random

from shared_core.authorship.metrics.panel import answer_names
from shared_core.authorship.names import initial_surnames, shown_key, shown_names
from shared_core.authorship.questions.open import open_messages
from shared_core.llm.chat import render_chat
from shared_core.llm.scoring import letter_readout_batch

LETTERS = ("A", "B", "C", "D", "E", "F", "G", "H")


def option_names(text: str, finish_reason: str | None = None) -> list[str]:
    """An answer's names as an option shows them: the panel's names, "initial. surname", capped."""
    return shown_names(initial_surnames(answer_names(text, finish_reason)))


def answer_key(text: str, finish_reason: str | None = None) -> tuple:
    """Which distinct answer a text is: the keys of its shown names, in order (spelling variants of one list agree)."""
    return tuple(shown_key(n) for n in initial_surnames(answer_names(text, finish_reason)))


def question_prompt(tokenizer, title: str, year) -> str:
    """The open question in the chat template (the project's prompt, word for word)."""
    return render_chat(tokenizer, open_messages(title, year))


def cue_prompt(tokenizer, title: str, year, cue_request: str) -> str:
    """The cue request: the open question's system message, then the request about the paper."""
    system = open_messages(title, year)[0]
    return render_chat(tokenizer, [system, {"role": "user", "content": cue_request.format(title=title, year=year)}])


def after_cue_prompt(tokenizer, title: str, year, cue_request: str, cue_text: str) -> str:
    """The open question asked after the model's own cue, as the next turn of the same conversation."""
    system, question = open_messages(title, year)
    return render_chat(tokenizer, [system, {"role": "user", "content": cue_request.format(title=title, year=year)},
                                   {"role": "assistant", "content": cue_text}, question])


def choice_prompt(tokenizer, template: str, title: str, year, options: list[list[str]]) -> str:
    lines = "\n".join(f"({LETTERS[i]}) {', '.join(o)}" for i, o in enumerate(options))
    return render_chat(tokenizer, [{"role": "user", "content": template.format(title=title, year=year, options=lines,
                                                                                 letters=", ".join(LETTERS[:len(options)]))}])


def rotations(n: int, count: int) -> list[list[int]]:
    """``count`` option orders spread over the cyclic rotations of ``n`` options (each option in ``count`` positions)."""
    count = min(count, n)
    steps = sorted({round(i * n / count) % n for i in range(count)})
    return [[(j + s) % n for j in range(n)] for s in steps]


def orders_for(item_id: str, n: int, count: int, seed: int) -> list[list[int]]:
    """The option orders of one question: a seeded random base order of the ``n`` options, then ``count`` of its
    cyclic rotations. The base order is random per item, so no answer role (gold first, greedy second, the most written
    first) is tied to a fixed subset of letters across the cohort (Codex's review, 2026-11-17)."""
    base = list(range(n))
    random.Random(f"{seed}-{item_id}").shuffle(base)
    return [[base[k] for k in rot] for rot in rotations(n, count)]


def choose(model, tokenizer, template: str, items: list[dict], orders_per_item: int, batch_size: int, seed: int) -> list[dict]:
    """For each item ``{"item_id", "title", "year", "options": [names lists]}`` (2 to 8 options): per option the
    probability averaged over its orders (orders_for), the chosen option (a tie between options is broken by a seeded
    draw and flagged, never by the options' stored order), each order's chosen option, the orders, the letter mass and
    the prompt tokens."""
    prompts, where = [], []
    for i, it in enumerate(items):
        n = len(it["options"])
        if not 2 <= n <= len(LETTERS):
            raise ValueError(f"item {i}: {n} options")
        for order in orders_for(it["item_id"], n, orders_per_item, seed):
            prompts.append(choice_prompt(tokenizer, template, it["title"], it["year"], [it["options"][k] for k in order]))
            where.append((i, order))
    reads = [None] * len(prompts)
    for n in sorted({len(order) for _, order in where}):      # one readout per option count: the letters match the prompt
        idx = [k for k, (_, order) in enumerate(where) if len(order) == n]
        for k, r in zip(idx, letter_readout_batch(model, tokenizer, [prompts[k] for k in idx], LETTERS[:n],
                                                  batch_size=batch_size, top_k=0)):
            reads[k] = r
    out = [{"probs": [0.0] * len(it["options"]), "orders": [], "order_choices": [], "mass": [], "prompt_tokens": 0}
           for it in items]
    for k, (r, (i, order)) in enumerate(zip(reads, where)):
        total = sum(r.probs.values()) or 1.0
        for pos, opt in enumerate(order):
            out[i]["probs"][opt] += r.probs[LETTERS[pos]] / total
        out[i]["orders"].append(order)
        out[i]["order_choices"].append(order[LETTERS.index(r.chosen)])
        out[i]["mass"].append(r.mass)
        out[i]["prompt_tokens"] += len(tokenizer(prompts[k], add_special_tokens=False)["input_ids"])
    for it, o in zip(items, out):
        o["probs"] = [p / len(o["orders"]) for p in o["probs"]]
        top = max(o["probs"])
        tied = [j for j, p in enumerate(o["probs"]) if p == top]
        o["tie"] = len(tied) > 1
        o["chosen"] = tied[0] if len(tied) == 1 else random.Random(f"{seed}-{it['item_id']}-tie").choice(tied)
    return out
