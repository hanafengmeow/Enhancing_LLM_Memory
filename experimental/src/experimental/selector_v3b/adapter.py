"""From the inputs that exist today to selector_v3_1 items (contract.py), without A's working tree.

    load_split            the split file (paper_id, block_id, citation_bin, part), pinned by sha256 and counts; the part
                          and the block of every paper, the test ids apart; the citation column is not read into it
    item_from_v2_bundle   one paper row of a V2 input bundle (carbon-selector, learned_revision_gen/*.jsonl.gz) -> the
                          item and, apart from it, what must stay outside X (the true authors, the citation bin)

The split decides a paper's part, whatever a file name or a row says: a row whose part disagrees is refused, a test
paper is never converted. A signal the bundle does not hold stays None: the bundle writes zeros under ``has_span`` 0,
the item writes None there, and ``support_starts`` (which starts wrote the name) is None unless the row gives it.
Rows in this layout that carry A's ``signal_state`` per option (V3-A's shared fixtures) keep it as ``a_state``.
"""

from __future__ import annotations

import csv
from pathlib import Path

from shared_core.authorship.metrics.answers import read_names
from shared_core.common.files import sha256_file

from . import contract

PATH_FIELDS = ("path_prob_sum", "path_mean_prob_sum", "path_fmean_max", "path_fmean_mean", "path_fsum_max",
               "start_rank_min", "start_rank_mean", "start_logp_max", "first_pos_frac", "rel_pos_mean",
               "cand0_present")
SPAN_FIELDS = ("span_cov_frac", "span_logp_mean_max", "span_logp_mean_avg", "span_logp_min_max",
               "span_first_tok_logp_max", "span_minus_path_fmean")
A_FIELDS = {"a_score": "score", "a_l_yes": "l_yes", "a_l_no": "l_no", "a_label_mass": "label_mass"}
NO_SIGNAL = {"rel_pos_mean": 1.0}       # what V2 wrote under a flag of 0 where it is not 0 (its PATH_DEFAULTS)
OUTSIDE_X = ("gold", "citation_bin")
# A's vocabulary for the state of an A readout (its signal_state) and the contract's word for each
STATE_MAP = {"measured": contract.MEASURED, "abstention": contract.ABSTAINED, "unavailable": contract.UNAVAILABLE}
SPLIT_PARTS = ("build", "tune", "test")


def load_split(file: str | Path, expected_sha256: str, expected_counts: dict) -> dict:
    """``{"version" (the file's stem), "sha256", "parts": {paper: part}, "blocks": {paper: block}, "test_ids",
    "counts"}``. Refuses another file than the pinned one (sha256), other counts per part than expected, a paper held
    twice, an unknown part, and an author block that lies in two parts."""
    file = Path(file)
    sha = sha256_file(file)
    if sha != expected_sha256:
        raise contract.ContractError(f"{file.name}: sha256 {sha[:12]}, the pinned split is {expected_sha256[:12]}")
    parts, blocks, part_of_block = {}, {}, {}
    with file.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            pid, part, block = r["paper_id"], r["part"], int(r["block_id"])
            if pid in parts:
                raise contract.ContractError(f"{file.name}: paper {pid} twice")
            if part not in SPLIT_PARTS:
                raise contract.ContractError(f"{file.name}: paper {pid} has the unknown part {part!r}")
            if part_of_block.setdefault(block, part) != part:
                raise contract.ContractError(f"{file.name}: block {block} lies in {part_of_block[block]} and {part}")
            parts[pid], blocks[pid] = part, block
    counts = {p: sum(1 for v in parts.values() if v == p) for p in SPLIT_PARTS}
    if counts != {p: int(expected_counts.get(p, 0)) for p in SPLIT_PARTS}:
        raise contract.ContractError(f"{file.name}: counts {counts}, expected {dict(expected_counts)}")
    return {"version": file.stem, "sha256": sha, "parts": parts, "blocks": blocks,
            "test_ids": {p for p, v in parts.items() if v == "test"}, "counts": counts}


def item_from_v2_bundle(row: dict, split: dict, *, task: str, model: str, model_revision: str, pool_run: str,
                        greedy_origin: str, prompt_hashes: dict, source_hashes: dict) -> tuple[dict, dict]:
    """``(item, outside)`` of one bundle row. ``outside`` holds the row's true authors and citation bin, which no
    feature code receives. Refused: a test paper (TestAccessError), a paper that is not in the split, a row whose part
    or block disagrees with the split, a legacy ``group`` label, and whatever contract.check_item refuses."""
    pid = row["paper_id"]
    if pid in split["test_ids"] or row.get("part") == "test":
        raise contract.TestAccessError(f"paper {pid}: a test paper (no test access in development)")
    if pid not in split["parts"]:
        raise contract.ContractError(f"paper {pid}: not in the split {split['version']}")
    part, block = split["parts"][pid], split["blocks"][pid]
    if "part" in row and row["part"] != part:
        raise contract.ContractError(f"paper {pid}: part {row['part']!r} disagrees with the split's {part!r}")
    if "block_id" in row and int(row["block_id"]) != block:
        raise contract.ContractError(f"paper {pid}: block {row['block_id']} is not the split's block {block}")
    if "group" in row:
        raise contract.ContractError(f"paper {pid}: a legacy group label on the row")
    candidates = [_candidate(o) for o in sorted(row["options"], key=lambda o: o["option"])]
    by_text = {c["text"]: c["candidate_id"] for c in candidates}
    incumbents = [{"slot": slot, "text": name, "candidate_id": by_text.get(name)}
                  for slot, name in enumerate(read_names(row["greedy_text"], row["greedy_finish"]))]
    item = {"schema": contract.SCHEMA, "task": task, "split_version": split["version"], "model": model,
            "model_revision": model_revision, "k": int(row["k"]), "item_id": pid, "block_id": block, "part": part,
            "prompt_hashes": dict(prompt_hashes), "pool_run": pool_run, "greedy_origin": greedy_origin,
            "source_hashes": dict(source_hashes), "greedy_text": row["greedy_text"] or "",
            "greedy_finish": row["greedy_finish"], "incumbents": incumbents, "candidates": candidates}
    contract.check_item(item)
    outside = {"gold": list((row.get("gold") or {}).get("authors", [])), "citation_bin": row.get("citation_bin")}
    return item, outside


def _candidate(option: dict) -> dict:
    """One pool option as a candidate: the original id and text, the frequency, the A readout, the path and span
    signals (None where the bundle's flag says there is none), the supporting starts when the row holds them."""
    spellings = [list(option[k]) for k in ("support_starts", "supporting_starts") if option.get(k) is not None]
    if len(spellings) == 2 and spellings[0] != spellings[1]:       # A's shared rows hold the starts under both names
        raise contract.ContractError(f"option {option['option']}: support_starts {spellings[0]} and "
                                     f"supporting_starts {spellings[1]} differ")
    out = {"candidate_id": int(option["option"]), "text": option["text"], "frequency": int(option["candidates"]),
           "support_starts": spellings[0] if spellings else None}
    if "signal_state" in option:                                   # the row says how the A readout came out
        if option["signal_state"] not in STATE_MAP:
            raise contract.ContractError(f"option {option['option']}: signal_state {option['signal_state']!r} is "
                                         f"not one of {sorted(STATE_MAP)}")
        out["a_state"] = STATE_MAP[option["signal_state"]]
    out.update({name: float(option[source]) if option.get(source) is not None else None
                for name, source in A_FIELDS.items()})
    out.update(signal_fields(option, f"option {option['option']}"))
    return out


def signal_fields(record: dict, where: str) -> dict:
    """The path and span signals of one option row with their flags: under a flag of 1 every field must hold a
    value; under 0 none may (V2's zeros, and its 1.0 for rel_pos_mean, mean "none") and the item gets None; a flag
    the row does not hold is None (not exported: unknown). Anything else is refused: no value is read past its flag
    and none is filled in."""
    out: dict = {}
    for flag, fields in (("has_path", PATH_FIELDS), ("has_span", SPAN_FIELDS)):
        has = record.get(flag)
        if has is None:
            out.update({flag: None, **dict.fromkeys(fields)})
        elif has not in (0, 1):
            raise contract.ContractError(f"{where}: {flag} {has!r} is not 0 or 1")
        elif has:
            lacking = [f for f in fields if record.get(f) is None]
            if lacking:
                raise contract.ContractError(f"{where}: {flag} 1, yet {lacking} hold no value")
            out.update({flag: 1, **{f: float(record[f]) for f in fields}})
        else:
            held = [f for f in fields if record.get(f) not in (None, 0, 0.0, NO_SIGNAL.get(f))]
            if held:
                raise contract.ContractError(f"{where}: {flag} 0, yet {held} hold a value")
            out.update({flag: 0, **dict.fromkeys(fields)})
    return out
