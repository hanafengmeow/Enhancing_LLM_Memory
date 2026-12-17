"""The model code of the GPU steps, copied from starts_choice (the user, 2026-12-09: popqa holds a copy, so
starts_choice stays untouched; code.md's no-copy rule is set aside by that decision, docs/designdoc.md "Code").

Copied at commit 832c6efd, unchanged in what they compute:
- starts_choice/src/starts_choice/answer/generate.py: ``continue_rows``, ``answer_starts``, ``score_spans``;
- starts_choice/src/starts_choice/answer/model_profile.py: ``GREEDY``, ``special_ids``, ``turn_end_id``,
  ``turn_end_ids``. One change: the conversation in which the turn-end token is found is popqa's open question
  (``_token_after_answer``), not the authorship question; both ask the same chat template what it writes after an
  assistant answer, so the token found is the same (tests/common/test_decoding.py checks it for Qwen3).

Rows are token ids, not text, so a forced start token is never re-tokenized. Nothing here reads a question's answers.
"""

from __future__ import annotations

import torch

from shared_core.llm.batching import context_length, pad_rows, pad_token_id, position_ids_of, token_ids
from shared_core.llm.chat import render_chat
from shared_core.llm.generation import decode_rows, stop_token_ids

from .prompt import open_messages

GREEDY = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None,
          "repetition_penalty": 1.0}     # Qwen2.5-Instruct's generation_config sets 1.05, Qwen3-32B's none (starts_choice code review P1, 2026-12-07)
MARKER = "Kay Moss; Lou Reed"            # an answer text to find in a rendered conversation


def special_ids(tokenizer) -> set[int]:
    """The tokenizer's special token ids: its named special tokens and every added token marked special. A start must
    be answer text, never such a control token (Gemma 4's thinking channel opener; none of the Qwen3-32B run's 291,456
    starts was one, 2026-12-07)."""
    added = getattr(tokenizer, "added_tokens_decoder", {}) or {}
    return set(tokenizer.all_special_ids) | {i for i, t in added.items() if getattr(t, "special", False)}


def _token_after_answer(tokenizer, more: list[dict]) -> int:
    """The first token the chat template writes after the answer MARKER, in the open question's conversation followed
    by ``more`` messages; it must be a special token, else refused."""
    messages = open_messages("What is the capital of Tattnall County?") + [{"role": "assistant", "content": MARKER}] + more
    text = render_chat(tokenizer, messages, add_generation_prompt=False)
    if MARKER not in text:
        raise ValueError("the chat template does not write an assistant answer as given")
    after = token_ids(tokenizer, text[text.rindex(MARKER) + len(MARKER):])
    if not after or after[0] not in special_ids(tokenizer):
        raise ValueError(f"the chat template writes no special token right after an answer: {after[:3]}")
    return after[0]


def turn_end_id(tokenizer) -> int:
    """The token the model's chat template writes right after the final assistant answer (Qwen: ``<|im_end|>``;
    Gemma 4: ``<turn|>``; OLMo 3: ``<|endoftext|>``): the token a forward score ends with."""
    return _token_after_answer(tokenizer, [])


def turn_end_ids(tokenizer) -> set[int]:
    """Every token the chat template writes right after an answer: after the final one (turn_end_id) and after one
    that another turn follows (OLMo 3: ``<|im_end|>``). Each ends a continuation, with the generation_config's."""
    return {turn_end_id(tokenizer), _token_after_answer(tokenizer, [{"role": "user", "content": "Thank you."}])}


@torch.no_grad()
def continue_rows(model, tokenizer, rows: list[list[int]], max_new_tokens: int, batch_size: int) -> list:
    """One greedy continuation per row (``Generated``: text, token ids, finish reason), with model_profile.GREEDY's
    arguments whatever the model's generation_config holds; it ends at a stop token of the generation_config or any
    token the chat template writes after an answer (model_profile.turn_end_ids)."""
    pad_id, stops = pad_token_id(tokenizer), stop_token_ids(model, tokenizer) | turn_end_ids(tokenizer)
    device = model.get_input_embeddings().weight.device
    out = []
    for b in range(0, len(rows), batch_size):
        ids, mask = pad_rows(rows[b:b + batch_size], pad_id, "left", device)
        gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, pad_token_id=pad_id,
                             eos_token_id=sorted(stops), **GREEDY)
        out += decode_rows(gen, ids.shape[1], tokenizer, stops)
    return out


@torch.no_grad()
def answer_starts(model, tokenizer, rows: list[list[int]], k: int, batch_size: int) -> list[list[dict]]:
    """For each prompt row, the ``k`` most likely first answer tokens that differ as text (stripped, lower case),
    leaving out stop tokens, the tokenizer's special tokens (model_profile.special_ids) and tokens that are only white
    space: ``{"token_id", "text", "logp", "rank"}``, rank 1 = the most likely token of the whole vocabulary."""
    pad_id, stops = pad_token_id(tokenizer), stop_token_ids(model, tokenizer)
    stops = set(stops) | special_ids(tokenizer)
    device = model.get_input_embeddings().weight.device
    out = []
    for b in range(0, len(rows), batch_size):
        part = rows[b:b + batch_size]
        ids, mask = pad_rows(part, pad_id, "left", device)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=position_ids_of(mask), use_cache=False,
                       logits_to_keep=1).logits[:, -1].float()
        logps = logits.log_softmax(-1)
        if not torch.isfinite(logps).all():
            raise ValueError("non-finite first-token log probabilities")
        order = torch.argsort(logps, dim=-1, descending=True)
        for r in range(len(part)):
            chosen, seen = [], set()
            for rank, t in enumerate(order[r].tolist(), start=1):
                if t in stops:
                    continue
                text = tokenizer.decode([t])
                key = text.strip().lower()
                if not key or key in seen:
                    continue
                seen.add(key)
                chosen.append({"token_id": t, "text": text, "logp": float(logps[r, t]), "rank": rank})
                if len(chosen) == k:
                    break
            out.append(chosen)
    return out


@torch.inference_mode()
def score_spans(model, tokenizer, spans: list[tuple[str, list[int], list[int]]], *, batch_size: int,
                end_ids: set[int] | None = None) -> list[list[float]]:
    """For each ``(example id, prefix ids, target ids)`` the log probability of every target token, in order: prefix
    and target are joined, padded on the right, and only the target positions' logits are read (float32 for the log
    softmax); the first target token is predicted by the last prefix position. With ``end_ids`` of more than one token,
    the last target position reads the log of their summed probability ("the answer ends here", whichever end token;
    model_profile.turn_end_ids); with one, its own log probability as for any token. Nothing is truncated, and a
    non-finite score is refused."""
    if model.training:
        raise ValueError("score_spans requires model.eval(); dropout would change the measurement")
    device = model.get_input_embeddings().weight.device
    pad = pad_token_id(tokenizer)
    if pad is None:
        raise ValueError("tokenizer has neither a padding nor an EOS token id")
    context_limit = context_length(model)                 # the text config's for Mistral3; refused if none
    for example_id, prefix_ids, target_ids in spans:
        if not prefix_ids or not target_ids:
            raise ValueError(f"{example_id}: prefix and target must each contain at least one token")
        total = len(prefix_ids) + len(target_ids)
        if total > context_limit:
            raise ValueError(f"{example_id}: {total} tokens exceed context limit {context_limit}; not truncated")
    out = []
    for offset in range(0, len(spans), batch_size):
        part = spans[offset:offset + batch_size]
        ids, mask = pad_rows([p + t for _, p, t in part], pad, side="right", device=device)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=position_ids_of(mask), use_cache=False).logits
        for index, (example_id, prefix_ids, target_ids) in enumerate(part):
            start, count = len(prefix_ids), len(target_ids)
            target_logits = logits[index, start - 1:start + count - 1].float()
            targets = torch.tensor(target_ids, device=target_logits.device, dtype=torch.long)
            logps = target_logits.log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)
            if end_ids and len(end_ids) > 1:
                ends = torch.tensor(sorted(end_ids), device=target_logits.device, dtype=torch.long)
                logps[-1] = target_logits[-1].log_softmax(-1)[ends].logsumexp(-1)
            if len(logps) != count or not torch.isfinite(logps).all():
                raise ValueError(f"{example_id}: missing or nonfinite log probabilities")
            out.append(logps.cpu().tolist())
        del logits
    return out
