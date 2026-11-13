"""Reverse likelihood of specified titles and deterministic matched-title controls.

The candidate is a conditioning input, not a scored target. The prefix and title
are tokenized separately without special tokens and concatenated, matching the
explicit continuation boundary used in BiPO. Only title tokens are scored; no
EOS is appended. The first title token is predicted by the final prefix position.
Scores retain every target token's log probability, in addition to sum and mean.
This module neither loads weights nor writes runs; the study runner owns both.
"""

from __future__ import annotations

import hashlib
import json
from string import Formatter

import torch

from shared_core.llm.batching import pad_rows, pad_token_id, position_ids_of, token_ids

TOKENIZATION = "prefix_and_title_separately_no_special_tokens"
OUTPUT_KEYS = {"prefix", "prefix_token_ids", "title_token_ids", "title_logps", "sum_logp",
               "mean_logp", "n_tokens", "title_start", "tokenization"}
TITLE_FIELDS = ("paper_id", "title", "field", "citation_bin", "part")


def _text(row: dict, key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be nonempty text, got {value!r}")
    return value


def _positive_integer(value, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _validate_template(template: str) -> None:
    if not isinstance(template, str) or not template:
        raise ValueError("template must be nonempty text")
    fields = [(field, spec, conversion) for _, field, spec, conversion in Formatter().parse(template)
              if field is not None]
    if fields != [("candidate", "", None)]:
        raise ValueError("template must have exactly one plain {candidate} field and no other fields")


def _prepare(tokenizer, rows: list[dict], template: str) -> list[dict]:
    _validate_template(template)
    if not rows:
        raise ValueError("score_titles requires at least one row")
    prepared, seen = [], set()
    for row in rows:
        example_id = _text(row, "example_id")
        if example_id in seen:
            raise ValueError(f"duplicate example_id: {example_id}")
        seen.add(example_id)
        if collision := OUTPUT_KEYS.intersection(row):
            raise ValueError(f"{example_id}: input overwrites score fields: {sorted(collision)}")
        candidate, title = _text(row, "candidate_text"), _text(row, "title")
        prefix = template.format(candidate=candidate)
        prefix_ids, target_ids = token_ids(tokenizer, prefix), token_ids(tokenizer, title)
        if not prefix_ids or not target_ids:
            raise ValueError(f"{example_id}: prefix and title must each contain at least one token")
        prepared.append({**row, "prefix": prefix, "prefix_token_ids": prefix_ids,
                         "title_token_ids": target_ids, "title_start": len(prefix_ids),
                         "n_tokens": len(target_ids), "tokenization": TOKENIZATION})
    return prepared


@torch.inference_mode()
def score_titles(model, tokenizer, rows: list[dict], *, template: str, batch_size: int,
                 device=None) -> list[dict]:
    """Return one dictionary per input, preserving row order and metadata.

    Required inputs: unique ``example_id``, ``candidate_text``, and ``title``.
    Outputs are OUTPUT_KEYS: unscored prefix text/IDs, scored title IDs and logps,
    sum/mean logp, title-token count/start, and the tokenization convention.
    The model must already be in eval mode. Nonfinite target distributions, empty
    inputs, truncation, and duplicate IDs fail explicitly rather than lose rows.
    Only title-position logits are converted to float32 for log softmax.
    """
    _positive_integer(batch_size, "batch_size")
    prepared = _prepare(tokenizer, rows, template)
    if model.training:
        raise ValueError("score_titles requires model.eval(); dropout would change the measurement")
    if device is None:
        device = model.get_input_embeddings().weight.device
    pad = pad_token_id(tokenizer)
    if pad is None:
        raise ValueError("tokenizer has neither a padding nor an EOS token id")
    context_limit = getattr(model.config, "max_position_embeddings", None)
    for row in prepared:
        total = row["title_start"] + row["n_tokens"]
        if context_limit is not None and total > context_limit:
            raise ValueError(f"{row['example_id']}: {total} tokens exceed context limit {context_limit}; not truncated")
    results = []
    for offset in range(0, len(prepared), batch_size):
        part = prepared[offset:offset + batch_size]
        sequences = [r["prefix_token_ids"] + r["title_token_ids"] for r in part]
        ids, mask = pad_rows(sequences, pad, side="right", device=device)
        logits = model(input_ids=ids, attention_mask=mask,
                       position_ids=position_ids_of(mask), use_cache=False).logits
        for index, row in enumerate(part):
            start, count = row["title_start"], row["n_tokens"]
            target_logits = logits[index, start - 1:start + count - 1].float()
            targets = torch.tensor(row["title_token_ids"], device=target_logits.device, dtype=torch.long)
            logps = target_logits.log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)
            if len(logps) != count or not torch.isfinite(logps).all():
                raise ValueError(f"{row['example_id']}: missing or nonfinite title log probabilities")
            values = logps.cpu().tolist()
            total = sum(values)
            results.append({**row, "title_logps": values, "sum_logp": total, "mean_logp": total / count})
        del logits
    return results


def _title_records(rows: list[dict], where: str) -> dict[str, dict]:
    records = {}
    for row in rows:
        record = {key: _text(row, key) for key in TITLE_FIELDS}
        paper_id = record["paper_id"]
        if record["part"] not in ("build", "tune"):
            raise ValueError(f"{where} {paper_id}: only build/tune rows are allowed, got {record['part']}")
        if paper_id in records:
            raise ValueError(f"{where}: duplicate paper_id {paper_id}")
        records[paper_id] = record
    return records


def select_control_titles(targets: list[dict], pool: list[dict], *, count: int, seed: int) -> dict[str, list[str]]:
    """Select distinct other titles of each target's field and citation bin.

    Requires TITLE_FIELDS; all other columns, including author labels, are ignored.
    SHA256(seed, target ID, control ID) orders eligible papers independent of input
    order, shards, and Python's randomized hash. Titles equal after case/whitespace
    normalization are excluded/deduplicated. Insufficient strata fail explicitly.
    """
    _positive_integer(count, "count")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    target_rows, pool_rows = _title_records(targets, "targets"), _title_records(pool, "pool")
    if not target_rows or not pool_rows:
        raise ValueError("targets and pool must both be nonempty")
    for paper_id in target_rows.keys() & pool_rows.keys():
        if target_rows[paper_id] != pool_rows[paper_id]:
            raise ValueError(f"{paper_id}: target and pool metadata disagree")

    def title_key(title: str) -> str:
        return " ".join(title.casefold().split())

    def priority(target_id: str, other_id: str) -> bytes:
        material = json.dumps([seed, target_id, other_id], ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(material.encode("utf-8")).digest()

    selected = {}
    for target_id, target in target_rows.items():
        eligible = [r for r in pool_rows.values() if r["paper_id"] != target_id
                    and r["field"] == target["field"] and r["citation_bin"] == target["citation_bin"]]
        eligible.sort(key=lambda r: (priority(target_id, r["paper_id"]), r["paper_id"]))
        seen_titles, chosen = {title_key(target["title"])}, []
        for record in eligible:
            normalized = title_key(record["title"])
            if normalized in seen_titles:
                continue
            seen_titles.add(normalized)
            chosen.append(record["paper_id"])
            if len(chosen) == count:
                break
        if len(chosen) < count:
            raise ValueError(f"{target_id}: only {len(chosen)} distinct eligible control titles for requested {count} "
                             f"in field={target['field']!r}, citation_bin={target['citation_bin']!r}")
        selected[target_id] = chosen
    return selected
