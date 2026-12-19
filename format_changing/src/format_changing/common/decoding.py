"""Decoding, BOS-aware tokenization, stop-string truncation, and memory-safe scoring for format_changing.

All rules are derived from the model's tokenizer, chat template, and generation_config so no model-specific
token ids are hard-coded here.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from shared_core.authorship.questions.open import open_messages
from shared_core.llm.batching import context_length, pad_rows, pad_token_id, position_ids_of, token_ids
from shared_core.llm.chat import render_chat
from shared_core.llm.generation import stop_token_ids

GREEDY = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None, "repetition_penalty": 1.0}
_MARKER = "Kay Moss; Lou Reed"


@dataclass
class DecodedGeneration:
    """Result of cutting a generated id sequence at stop tokens and format stop strings."""

    raw_text: str
    trimmed_text: str
    token_ids: list[int]
    finish_reason: str
    stop_kind: str
    stop_token_id: int | None
    matched_stop_str: str | None


def encode_prompt(tokenizer, prompt_text: str, wrapper: str) -> list[int]:
    """Encode prompt: chat adds no special tokens; raw guarantees one leading BOS if defined."""
    if wrapper == "chat":
        return token_ids(tokenizer, prompt_text)
    if wrapper == "raw":
        ids = token_ids(tokenizer, prompt_text)
        bos_id = getattr(tokenizer, "bos_token_id", None)
        return [bos_id] + ids if (bos_id is not None and ids[:1] != [bos_id]) else ids
    raise ValueError(f"wrapper must be 'chat' or 'raw', got {wrapper!r}")


def special_ids(tokenizer) -> set[int]:
    """All special token ids, including added tokens flagged special."""
    added = getattr(tokenizer, "added_tokens_decoder", {}) or {}
    return set(tokenizer.all_special_ids) | {i for i, t in added.items() if getattr(t, "special", False)}


def _token_after_answer(tokenizer, more: list[dict]) -> int:
    messages = open_messages("A Title", 2000) + [{"role": "assistant", "content": _MARKER}] + more
    text = render_chat(tokenizer, messages, add_generation_prompt=False)
    if _MARKER not in text:
        raise ValueError("the chat template does not write an assistant answer as given")
    after = token_ids(tokenizer, text[text.rindex(_MARKER) + len(_MARKER):])
    if not after or after[0] not in special_ids(tokenizer):
        raise ValueError(f"the chat template writes no special token right after an answer: {after[:3]}")
    return after[0]


def turn_end_id(tokenizer) -> int:
    return _token_after_answer(tokenizer, [])


def turn_end_ids(tokenizer) -> set[int]:
    return {turn_end_id(tokenizer), _token_after_answer(tokenizer, [{"role": "user", "content": "Thank you."}])}


def stop_token_ids_for(model, tokenizer) -> set[int]:
    return stop_token_ids(model, tokenizer) | turn_end_ids(tokenizer)


def _is_valid_stop_pos(text: str, pos: int, stop_str: str, escape_aware_quote: bool) -> bool:
    if not (escape_aware_quote and stop_str.startswith('"')):
        return True
    backslashes, i = 0, pos - 1
    while i >= 0 and text[i] == "\\":
        backslashes, i = backslashes + 1, i - 1
    return backslashes % 2 == 0


def find_stop_string(
    text: str, stop_strings: tuple[str, ...], *, escape_aware_quote: bool = False,
) -> tuple[int, str] | None:
    """Earliest valid (pos, stop_str); ties broken by longest string then order in stop_strings."""
    best, best_key = None, None
    for order, stop_str in enumerate(stop_strings):
        if not stop_str:
            raise ValueError("stop_strings must not contain an empty string")
        start = 0
        while (pos := text.find(stop_str, start)) != -1:
            if _is_valid_stop_pos(text, pos, stop_str, escape_aware_quote):
                key = (pos, -len(stop_str), order)
                if best_key is None or key < best_key:
                    best_key, best = key, (pos, stop_str)
                break
            start = pos + 1
    return best


def _cut_at_stop_token(ids: list[int], stop_tokens: set[int]) -> tuple[list[int], int | None]:
    for i, tid in enumerate(ids):
        if tid in stop_tokens:
            return list(ids[:i]), int(tid)
    return list(ids), None


class StopStringCriteria(StoppingCriteria):
    """Per-row stopping criteria matching valid format stop strings after the prompt."""

    def __init__(
        self, prompt_width: int, tokenizer, stop_strings: tuple[str, ...],
        *, escape_aware_quote: bool = False, stop_tokens: set[int] | None = None,
    ) -> None:
        self.prompt_width = prompt_width
        self.tokenizer = tokenizer
        self.stop_strings = tuple(stop_strings)
        self.escape_aware_quote = escape_aware_quote
        self.stop_tokens = set(stop_tokens) if stop_tokens is not None else set()

    def __call__(self, input_ids: torch.LongTensor, scores=None, **kwargs) -> torch.BoolTensor:
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if not self.stop_strings:
            return done
        for r, seq in enumerate(input_ids[:, self.prompt_width:].tolist()):
            kept, _ = _cut_at_stop_token(seq, self.stop_tokens)
            if kept:
                text = self.tokenizer.decode(kept, skip_special_tokens=True)
                if find_stop_string(text, self.stop_strings, escape_aware_quote=self.escape_aware_quote) is not None:
                    done[r] = True
        return done


def cut_generation(
    gen_ids: list[int], tokenizer, stop_tokens: set[int], stop_strings: tuple[str, ...],
    *, escape_aware_quote: bool = False,
) -> DecodedGeneration:
    """Cut generated ids at stop tokens first, then earliest valid stop string, recording stop metadata."""
    kept_ids, hit_stop_token_id = _cut_at_stop_token(gen_ids, stop_tokens)
    decoded = tokenizer.decode(kept_ids, skip_special_tokens=True)
    if stop_strings:
        match = find_stop_string(decoded, stop_strings, escape_aware_quote=escape_aware_quote)
        if match is not None:
            pos, stop_str = match
            cut_ids, raw_text = kept_ids, decoded
            for k in range(1, len(kept_ids) + 1):
                prefix_text = tokenizer.decode(kept_ids[:k], skip_special_tokens=True)
                if find_stop_string(prefix_text, stop_strings, escape_aware_quote=escape_aware_quote) == match:
                    cut_ids, raw_text = kept_ids[:k], prefix_text
                    break
            return DecodedGeneration(raw_text, raw_text[:pos], cut_ids, "stop", "string", None, stop_str)
    if hit_stop_token_id is not None:
        return DecodedGeneration(decoded, decoded, kept_ids, "stop", "token", hit_stop_token_id, None)
    return DecodedGeneration(decoded, decoded, kept_ids, "length", "length", None, None)


def _input_device(model):
    """Device of input embeddings (safe under multi-GPU device_map='auto')."""
    get_emb = getattr(model, "get_input_embeddings", None)
    emb = get_emb() if callable(get_emb) else None
    weight = getattr(emb, "weight", None)
    return weight.device if weight is not None else model.device


def _require_eval_and_pad(model, tokenizer) -> int:
    """Check model is in eval mode and tokenizer provides a pad id."""
    if model.training:
        raise ValueError("model must be in eval mode")
    pad_id = pad_token_id(tokenizer)
    if pad_id is None:
        raise ValueError("tokenizer provides neither pad_token_id nor eos_token_id")
    return pad_id


@torch.no_grad()
def score_spans(
    model, tokenizer, spans: list[tuple[str, list[int], list[int]]], *, batch_size: int,
) -> list[list[float]]:
    """Teacher-forced log-probs for (item_id, prefix_ids, target_ids) using logits_to_keep."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not spans:
        return []
    pad_id = _require_eval_and_pad(model, tokenizer)
    ctx_len = context_length(model)
    for item_id, prefix, target in spans:
        if not prefix or not target:
            raise ValueError(f"span {item_id!r} has empty prefix or target")
        if len(prefix) + len(target) > ctx_len:
            raise ValueError(f"span {item_id!r} length {len(prefix) + len(target)} exceeds context_length {ctx_len}")

    device = _input_device(model)
    results: list[list[float]] = []
    for b in range(0, len(spans), batch_size):
        part = spans[b:b + batch_size]
        ids, mask = pad_rows([p + t for _, p, t in part], pad_id, side="left", device=device)
        pos = position_ids_of(mask)
        max_count = max(len(t) for _, _, t in part)
        logits = model(
            input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=max_count + 1,
        ).logits
        for r, (item_id, _, target_ids) in enumerate(part):
            count_r = len(target_ids)
            row_logits = logits[r, -count_r - 1:-1].float()
            target_t = torch.tensor(target_ids, dtype=torch.long, device=row_logits.device)
            logps = torch.log_softmax(row_logits, dim=-1).gather(-1, target_t.unsqueeze(-1)).squeeze(-1)
            if not torch.isfinite(logps).all():
                raise ValueError(f"non-finite log-probability for span {item_id!r}")
            results.append(logps.detach().cpu().tolist())
            del row_logits, logps, target_t
        del logits, ids, mask, pos
    return results


@torch.no_grad()
def generate_and_score(
    model, tokenizer, prompt_rows: list[list[int]], stop_strings: tuple[str, ...],
    *, max_new_tokens: int, batch_size: int, score_batch_size: int, escape_aware_quote: bool = False,
) -> list[dict]:
    """Greedily generate continuations with stop-string handling, then score exact kept spans."""
    if batch_size < 1 or score_batch_size < 1 or max_new_tokens < 1:
        raise ValueError("batch_size, score_batch_size, and max_new_tokens must be >= 1")
    if not prompt_rows:
        return []
    if any(not p for p in prompt_rows):
        raise ValueError("prompt_rows must not contain empty prompts")
    pad_id, stops = _require_eval_and_pad(model, tokenizer), stop_token_ids_for(model, tokenizer)
    decoded_rows: list[DecodedGeneration] = []
    for b in range(0, len(prompt_rows), batch_size):
        batch = prompt_rows[b:b + batch_size]
        input_ids, mask = pad_rows(batch, pad_id, side="left", device=_input_device(model))
        prompt_width = input_ids.shape[1]
        gen_kwargs = {
            "input_ids": input_ids, "attention_mask": mask, "max_new_tokens": max_new_tokens,
            "pad_token_id": pad_id, "eos_token_id": sorted(stops), **GREEDY,
        }
        if stop_strings:
            crit = StopStringCriteria(
                prompt_width, tokenizer, stop_strings, escape_aware_quote=escape_aware_quote, stop_tokens=stops,
            )
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([crit])
        gen = model.generate(**gen_kwargs)
        for seq in gen[:, prompt_width:].tolist():
            decoded_rows.append(
                cut_generation(seq, tokenizer, stops, stop_strings, escape_aware_quote=escape_aware_quote)
            )
        del gen, input_ids, mask
    spans, span_indices = [], []
    for i, (prompt, dec) in enumerate(zip(prompt_rows, decoded_rows, strict=True)):
        if dec.stop_kind == "token":
            spans.append((str(i), prompt, dec.token_ids + [dec.stop_token_id]))
            span_indices.append(i)
        elif dec.token_ids:
            spans.append((str(i), prompt, dec.token_ids))
            span_indices.append(i)
    scored = score_spans(model, tokenizer, spans, batch_size=score_batch_size) if spans else []
    logps_by_row = dict(zip(span_indices, scored, strict=True))
    out: list[dict] = []
    for i, (prompt, dec) in enumerate(zip(prompt_rows, decoded_rows, strict=True)):
        n, logps = len(dec.token_ids), logps_by_row.get(i, [])
        token_logps = logps[:n] if dec.stop_kind == "token" else logps
        logp_sum = float(sum(token_logps))
        out.append({
            "raw_text": dec.raw_text, "trimmed_text": dec.trimmed_text,
            "finish_reason": dec.finish_reason, "stop_kind": dec.stop_kind,
            "stop_token_id": dec.stop_token_id, "matched_stop_str": dec.matched_stop_str,
            "prompt_tokens": len(prompt), "token_ids": dec.token_ids, "token_logps": token_logps,
            "n_scored": n, "logp_sum": logp_sum, "logp_mean": float(logp_sum / n) if n > 0 else None,
            "stop_logp": logps[n] if dec.stop_kind == "token" else None,
        })
    return out
