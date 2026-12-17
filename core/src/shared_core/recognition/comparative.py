"""Scheme B: comparative recognition in balanced windows (docs/discussions/codex/design/2026-12-16_name_selection_ab.md
sections 6.1, 6.2). The experiment renders each window's prompt (grouping.schedule gives the windows) from its own
template; this module checks the shown texts, sizes each reply's budget, generates the replies greedily, parses them
and turns the votes into scores.

    check_shown       preflight: no text equal to the reserved reply, no duplicate, no ";" in a multi-format text, no
                      outer whitespace, no empty text
    budget            tokens of "; ".join(shown) (multi) or of the longest shown text (single), at least the reserved
                      reply's, plus the margin; the margin includes room for the stop token
    generate_windows  greedy; batches of rows sorted by budget; each row cut at its own budget, so a reply does not
                      depend on its batch; a reply that hits its budget before a stop token is "length"
    parse_reply       exact spellings only: the reply's and each field's outer whitespace is all that is removed
    vote_scores       votes / m per place; invalid, abstaining, empty, truncated and mixed windows stay in the
                      denominator m and give no vote

Worked example (papers, multi): shown ("Bob Kay", "Ann Lee", "A. Lee"), reply "Ann Lee; A Lee" -> status partial,
picked [1] (window positions), unmatched ["A Lee"]: "A. Lee" is never repaired into a match.
"""

from __future__ import annotations

import torch

from ..llm.batching import pad_rows, pad_token_id, token_ids
from ..llm.generation import FINISH_REASONS, split_at_stop
from ..llm.scoring import NonFiniteProbabilityError
from .grouping import appearances, companions
from .schema import REPLY_FORMATS, VOTING_STATUSES, WINDOW_STATUSES

FIELD_SEPARATOR = ";"            # multi format: the only split of a reply
JOINED_SEPARATOR = "; "          # multi format: how the budget joins the window's texts (the prompt's instruction)

ROW_COLUMNS = {                  # one raw row per window
    "question_id": str,
    "window": int,               # 0 .. n-1
    "members": list,             # the pool places shown, in display order
    "shown": list,               # their texts, as displayed
    "prompt_sha256": str,        # sha256 of the rendered prompt's token ids
    "budget": int,               # the reply's token budget (stop token included)
    "text": str,                 # the reply, decoded from token_ids (stop token left out)
    "token_ids": list,
    "token_logps": list,         # log p of each reply token under the model
    "finish_reason": str,        # "stop" or "length"
    "status": str,               # one of schema.WINDOW_STATUSES
    "picked": list,              # window positions of the exact fields, once each, in reply order
    "unmatched": list,           # fields that match no shown text, in reply order
    "repeats": list,             # extra occurrences of an already picked field
}


def _check_format(reply_format: str) -> None:
    if reply_format not in REPLY_FORMATS:
        raise ValueError(f"reply format {reply_format!r}: one of {REPLY_FORMATS}")


def check_shown(texts: list[str], reply_format: str, empty_reply: str) -> None:
    """Refuses (ValueError) a window's texts that a reply could not name exactly and alone (module docstring)."""
    _check_format(reply_format)
    for t in texts:
        if t == "" or t != t.strip():
            raise ValueError(f"shown text {t!r} is empty or has outer whitespace")
        if t == empty_reply:
            raise ValueError(f"shown text {t!r} is the reserved reply")
        if reply_format == "multi" and FIELD_SEPARATOR in t:
            raise ValueError(f"shown text {t!r} holds the field separator {FIELD_SEPARATOR!r}")
    if len(set(texts)) != len(texts):
        raise ValueError(f"duplicate shown texts: {sorted(t for t in set(texts) if texts.count(t) > 1)}")


def budget(tokenizer, shown: list[str], reply_format: str, empty_reply: str, margin: int) -> int:
    """The reply's token budget for one window (module docstring)."""
    _check_format(reply_format)
    if not shown:
        raise ValueError("a window shows at least one text")
    if margin < 0:
        raise ValueError(f"margin {margin} < 0")
    if reply_format == "multi":
        copy = len(token_ids(tokenizer, JOINED_SEPARATOR.join(shown)))
    else:
        copy = max(len(token_ids(tokenizer, t)) for t in shown)
    return max(copy, len(token_ids(tokenizer, empty_reply))) + margin


@torch.no_grad()
def generate_windows(model, tokenizer, prompts: list[str], budgets: list[int], batch_size: int,
                     stop_ids: set[int]) -> list[dict]:
    """Greedy replies, one per prompt, in prompt order: {"text", "token_ids", "token_logps", "finish_reason",
    "budget"}. Rows are batched in order of budget, no batch wider than the context (_batches); each is cut at its own
    budget and at its first stop id (the stop token is not kept). Refuses, before any inference, a prompt whose
    length plus budget exceeds the model's context."""
    if len(budgets) != len(prompts):
        raise ValueError(f"{len(budgets)} budgets for {len(prompts)} prompts")
    if any(b < 1 for b in budgets):
        raise ValueError(f"every budget must be >= 1: {budgets}")
    if batch_size < 1:
        raise ValueError(f"batch size {batch_size} < 1")
    if not stop_ids:
        raise ValueError("no stop ids")
    rows = [token_ids(tokenizer, p) for p in prompts]
    context = context_length(model)
    over = [i for i, (r, b) in enumerate(zip(rows, budgets)) if len(r) + b > context]
    if over:
        raise ValueError(f"prompts {over} plus their budgets exceed the model's context of {context} tokens")
    out: list[dict | None] = [None] * len(prompts)
    pad_id, stops = pad_token_id(tokenizer), set(stop_ids)
    for part in _batches(rows, budgets, batch_size, context):
        for i, row in zip(part, _generate_rows(model, [rows[i] for i in part], [budgets[i] for i in part],
                                               pad_id, stops)):
            ids, logps, why = row
            out[i] = {"text": tokenizer.decode(ids), "token_ids": ids, "token_logps": logps, "finish_reason": why,
                      "budget": budgets[i]}
    return out


def context_length(model) -> int:
    """The model's context in tokens: its config's max_position_embeddings, else its text config's (a multimodal
    wrapper such as Mistral3Config holds it only there); a model with neither is refused."""
    context = getattr(model.config, "max_position_embeddings", None)
    if context is None and hasattr(model.config, "get_text_config"):
        context = getattr(model.config.get_text_config(), "max_position_embeddings", None)
    if not isinstance(context, int) or context < 1:
        raise ValueError(f"the model's config gives no max_position_embeddings (top level or text config): {context!r}")
    return context


def _batches(rows: list[list[int]], budgets: list[int], batch_size: int, context: int) -> list[list[int]]:
    """Row indices in order of budget, cut into batches of at most ``batch_size`` rows whose padded width (the longest
    prompt plus the largest budget of the batch) stays within ``context``; every row fits alone (checked before)."""
    batches: list[list[int]] = []
    widest = 0
    for i in sorted(range(len(rows)), key=lambda i: (budgets[i], i)):
        if batches and len(batches[-1]) < batch_size and max(widest, len(rows[i])) + budgets[i] <= context:
            batches[-1].append(i)                    # budgets ascend, so budgets[i] is the batch's largest
            widest = max(widest, len(rows[i]))
        else:
            batches.append([i])
            widest = len(rows[i])
    return batches


def _generate_rows(model, rows: list[list[int]], budgets: list[int], pad_id: int, stops: set[int]):
    """One left-padded batch up to its largest budget; each row cut at its own budget, then at its first stop. Plain
    greedy: the model's generation config may not change a reply (Qwen2.5-72B-Instruct's sets repetition_penalty 1.05,
    so it is set to 1.0 here, as are the sampling values to None)."""
    input_ids, mask = pad_rows(rows, pad_id, "left", model.device)
    gen = model.generate(input_ids=input_ids, attention_mask=mask, max_new_tokens=max(budgets), do_sample=False,
                         temperature=None, top_p=None, top_k=None, repetition_penalty=1.0, pad_token_id=pad_id,
                         eos_token_id=sorted(stops), output_logits=True, return_dict_in_generate=True)
    new = gen.sequences[:, input_ids.shape[1]:]
    logps = torch.stack(gen.logits, dim=1).float().log_softmax(-1)          # [B, steps, V]
    chosen = logps.gather(-1, new.unsqueeze(-1)).squeeze(-1)
    out = []
    for r, b in enumerate(budgets):
        ids, why = split_at_stop(new[r, :b].tolist(), stops)
        kept = chosen[r, :len(ids)]
        if not torch.isfinite(kept).all():
            raise NonFiniteProbabilityError(f"row {r}: a non-finite reply token log-probability")
        out.append((ids, kept.tolist(), why))
    return out


def parse_reply(text: str, finish_reason: str, shown: list[str], reply_format: str, empty_reply: str) -> dict:
    """{"status", "picked", "unmatched", "repeats"} of one window's reply (module docstring; schema.WINDOW_STATUSES).
    Truncated, empty and abstaining replies pick nothing; a mixed reply records its exact fields, which never vote."""
    check_shown(shown, reply_format, empty_reply)
    if finish_reason not in FINISH_REASONS:
        raise ValueError(f"finish reason {finish_reason!r}: one of {FINISH_REASONS}")
    out = {"status": None, "picked": [], "unmatched": [], "repeats": []}
    reply = text.strip()
    if finish_reason == "length":
        return {**out, "status": "truncated"}
    if reply == "":
        return {**out, "status": "empty"}
    if reply == empty_reply:
        return {**out, "status": "abstain"}
    fields = [f.strip() for f in reply.split(FIELD_SEPARATOR)] if reply_format == "multi" else [reply]
    position = {t: j for j, t in enumerate(shown)}
    marker = False
    for f in fields:
        if reply_format == "multi" and f == empty_reply:
            marker = True
        elif f in position and position[f] in out["picked"]:
            out["repeats"].append(f)
        elif f in position:
            out["picked"].append(position[f])
        else:
            out["unmatched"].append(f)
    if marker:
        out["status"] = "mixed"
    elif not out["picked"]:
        out["status"] = "invalid"
    else:
        out["status"] = "partial" if out["unmatched"] else "valid"
    return out


def vote_scores(window_rows: list[dict], n: int, m: int) -> list[dict]:
    """Per place 0 .. n-1: {"place", "votes", "appearances", "score" = votes / m, "companions"} from the parsed rows
    {"window", "members", "status", "picked"}. Refuses a missing or duplicate window (an incomplete run), a window
    that is not m distinct places, a place not shown exactly m times, an unknown status, a picked position outside
    the window or picked twice."""
    if n == 0:
        if window_rows:
            raise ValueError("windows for an empty pool")
        return []
    if not 1 <= m <= n:
        raise ValueError(f"m {m} outside 1 .. {n}")
    got = sorted(r["window"] for r in window_rows)
    if got != list(range(n)):
        raise ValueError(f"windows {got} are not exactly 0 .. {n - 1}")
    votes = [0] * n
    for r in window_rows:
        members, picked = list(r["members"]), list(r["picked"])
        if len(members) != m or len(set(members)) != m:
            raise ValueError(f"window {r['window']}: members {members} are not {m} distinct places")
        if r["status"] not in WINDOW_STATUSES:
            raise ValueError(f"window {r['window']}: unknown status {r['status']!r}")
        if len(set(picked)) != len(picked) or any(not 0 <= j < m for j in picked):
            raise ValueError(f"window {r['window']}: picked positions {picked} repeat or leave 0 .. {m - 1}")
        if r["status"] in VOTING_STATUSES:
            for j in picked:
                votes[members[j]] += 1
    wins = [tuple(r["members"]) for r in window_rows]
    seen, met = appearances(wins, n), companions(wins, n)
    if any(a != m for a in seen):
        raise ValueError(f"places not shown exactly {m} times: {[p for p, a in enumerate(seen) if a != m]}")
    return [{"place": p, "votes": votes[p], "appearances": seen[p], "score": votes[p] / m, "companions": met[p]}
            for p in range(n)]
