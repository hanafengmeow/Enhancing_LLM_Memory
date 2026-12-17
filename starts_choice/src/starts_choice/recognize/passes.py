"""The GPU pass of each method, as the items a run plans and the function that answers one batch of them
(shared_core.common.answer_runs.batches.append_batches writes the rows batch by batch). The core does the model work
and is called through the registry's module at call time (``method(name).score_rows``), so a run reads the kernel as
it stands.

    binary (A)        one item per candidate (binary.items: paper order, then pool order); a row: the candidate's
                      ids and text, then the core's raw readout (results.BINARY_COLUMNS)
    comparative (B)   one item per window (grouping.schedule(n, group_size, seed, paper id, K): window i, in paper
                      order); a row: the window's places, ids and names, the raw greedy reply within the window's
                      budget, stopped at the model's EOS and the chat template's turn-end tokens, and its exact-copy parse
                      (results.WINDOW_COLUMNS, in its order)
"""

from __future__ import annotations

from shared_core.llm.batching import token_ids
from shared_core.llm.continuation import prompt_sha256
from shared_core.recognition import grouping
from shared_core.recognition.registry import method
from shared_core.recognition.schema import Question

from .prompts import binary_text, chat_prompt, comparative_text
from .results import BINARY_COLUMNS

BINARY_RAW = tuple(k for k in BINARY_COLUMNS if k not in ("paper_id", "candidate_id", "place", "text", "batch_index"))


def binary_pass(exp: dict, questions: list[Question], template, model, tokenizer) -> tuple[list[dict], object, object, object]:
    """``(items, key_of item, key_of row, answer(batch_index, batch))`` of scheme A."""
    fields = {q.question_id: q.fields for q in questions}
    places = {(c.question_id, c.candidate_id): c.place for q in questions for c in q.candidates}
    items = method("binary").items(questions)

    def answer(b: int, batch: list[dict]) -> list[dict]:
        prompts = [chat_prompt(tokenizer, binary_text(template, fields[it["question_id"]], it["text"])) for it in batch]
        raw = method("binary").score_rows(model, tokenizer, prompts, batch, exp["labels"], exp["batch_size"], exp["top_k"])
        return [{"paper_id": r["question_id"], "candidate_id": r["candidate_id"],
                 "place": places[(r["question_id"], r["candidate_id"])], "text": r["text"], "batch_index": b,
                 **{k: r[k] for k in BINARY_RAW}} for r in raw]

    return items, (lambda it: (it["question_id"], it["candidate_id"])), (lambda r: (r["paper_id"], r["candidate_id"])), answer


def windows(exp: dict, questions: list[Question], k: int) -> list[dict]:
    """Scheme B's items: every window of every paper, in paper order then window order; an empty pool has none."""
    out = []
    for q in questions:
        for i, w in enumerate(grouping.schedule(len(q.candidates), exp["group_size"], exp["seed"], q.question_id, k)):
            out.append({"paper_id": q.question_id, "window": i, "members": list(w),
                        "candidate_ids": [q.candidates[p].candidate_id for p in w],
                        "shown": [q.candidates[p].text for p in w]})
    return out


def comparative_pass(exp: dict, questions: list[Question], template, model, tokenizer, k: int,
                     stop_ids: set[int]) -> tuple[list[dict], object, object, object]:
    """``(items, key_of item, key_of row, answer(batch_index, batch))`` of scheme B."""
    fields = {q.question_id: q.fields for q in questions}
    fmt, empty = exp["reply_format"], exp["empty_reply"]

    def answer(b: int, batch: list[dict]) -> list[dict]:
        core = method("comparative")
        prompts = [chat_prompt(tokenizer, comparative_text(template, fields[it["paper_id"]], it["shown"])) for it in batch]
        ids = [token_ids(tokenizer, p) for p in prompts]
        budgets = [core.budget(tokenizer, it["shown"], fmt, empty, exp["reply_margin_tokens"]) for it in batch]
        replies = core.generate_windows(model, tokenizer, prompts, budgets, exp["batch_size"], stop_ids)
        rows = []
        for it, row_ids, o in zip(batch, ids, replies):
            parsed = core.parse_reply(o["text"], o["finish_reason"], it["shown"], fmt, empty)
            rows.append({"paper_id": it["paper_id"], "window": it["window"], "batch_index": b, "members": it["members"],
                         "candidate_ids": it["candidate_ids"], "shown": it["shown"], "prompt_sha256": prompt_sha256(row_ids),
                         "prompt_tokens": len(row_ids), "budget": o["budget"], "text": o["text"], "token_ids": o["token_ids"],
                         "token_logps": o["token_logps"], "finish_reason": o["finish_reason"],
                         **{key: parsed[key] for key in ("status", "picked", "unmatched", "repeats")}})
        return rows

    return windows(exp, questions, k), (lambda it: (it["paper_id"], it["window"])), (lambda r: (r["paper_id"], r["window"])), answer
