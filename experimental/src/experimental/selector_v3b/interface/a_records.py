"""The explicit adapter from V3-A's export (the pinned versions b9718da0 and 1546d2e0) to selector_v3b items and pairs. Both branches call their
schema selector_v3_1 and share the join key; the other fields differ, and each difference is one line here:

    A's field                         B's field
    schema_version                    schema
    prompt_sha256 (one hash)          prompt_hashes = {"a_export": hash}   A does not say which prompt it hashes
    source_sha256 (one hash)          source_hashes = {"a_export": hash}
    option (items) / candidate_id     candidate_id
    candidates                        frequency
    score, l_yes, l_no, label_mass    a_score, a_l_yes, a_l_no, a_label_mass
    signal_state: measured,           a_state: measured, abstained, unavailable (contract's three states)
      abstention, unavailable
    supporting_starts                 support_starts ([] for a name that was written: None, A's default for unknown)
    incumbent_candidate_id (pairs)    old_candidate_id
    incumbent_text, candidate_text    checked against the item's texts, then dropped (the item holds them)
    gold_authors, citation_bin,       returned apart, never in the item
      fixture_case

A exports three shapes: items with their options (fixtures_for_b.jsonl), flat candidate records, and pair records
(its contract.py). ``items_from_a_items``, ``item_from_a_candidate_records`` and ``pairs_from_a_pair_records`` adapt
them. What a shape does not hold is named in the report's ``missing`` and left None in the item (a candidate record
has no path or span signal: has_path None, which the V2 reference refuses by name; no record holds the Greedy
answer: MissingFromA unless the caller gives it). Nothing is inferred, defaulted or repaired: a key the adapter does
not know, a number that is not an integer where one is expected, starts out of order, a flag that contradicts its
values, a hash that is not the item's, is refused by name (a_fields.py holds the names and these checks).

Since 1546d2e0 A's records also carry companion keys under B's names (schema, frequency, a_score, a_l_yes, a_l_no,
a_label_mass, support_starts, v3b_signal_state) and name the entries of prompt_hashes ({"A": hash}) and source_hashes
({"primary": hash}). B still reads A's own fields; a companion is only compared with the field it mirrors, and a
record whose two spellings disagree is refused. The named hash dictionaries are kept as A wrote them, after checking
that the single hash is one of their values. ``a_schema`` (A's schema file of the version) turns on the aliases that
version declares ("abstained" for "abstention"); without it only A's three own state words are read.

A's exported views (views_v1, written by its exporter after 1546d2e0 under the same schema file) are items with
three more fields: ``paper_id`` (must equal item_id), ``lists_run`` (kept), and per option ``span_len``, the token
count of the name's span (kept; None where the option has no span). Their source_hashes name every source file and
hold the single source hash under "aggregate".

Worked example (A's fixture fx_unmatched, Greedy "Unseen Name; Seen Wrong", pool 1 "Seen Wrong", 2 "True Cand"):
incumbents (slot 0, "Unseen Name", None) and (slot 1, "Seen Wrong", candidate 1); A's pair record (incumbent_slot 1,
incumbent_candidate_id 1, candidate_id 2) becomes the pair (slot 1, old_candidate_id 1, candidate_id 2) after its
two texts were compared with the item's.
"""

from __future__ import annotations

import math

from shared_core.authorship.metrics.answers import read_names

from .. import contract
from ..adapter import STATE_MAP, signal_fields
from .a_fields import (A_NUMBERS, CANDIDATE_MAP, COMPANIONS, META_MAP, OPTION_MAP, OUTSIDE_X, PAIR_MAP, RECORD_META,
                       SINGLE_HASHES, VIEW_EXTRAS, aliases, companions, hashes, integer, need)
from .a_report import HASH_KEY, MISSING, MISSING_IN_RECORDS
from .a_report import report as _report

__all__ = ["A_NUMBERS", "CANDIDATE_MAP", "COMPANIONS", "HASH_KEY", "META_MAP", "MissingFromA", "OPTION_MAP",
           "OUTSIDE_X", "PAIR_MAP", "STATE_MAP", "VIEW_EXTRAS", "item_from_a_candidate_records",
           "items_from_a_items", "pairs_from_a_pair_records"]


class MissingFromA(contract.ContractError):
    """A's export does not hold what the requested step needs."""


def _view(record: dict, split: dict | None, where: str) -> dict:
    """The item key and metadata of one A record, the part and block checked against the split when one is given."""
    pid, part = record["item_id"], record["part"]
    if part == "test" or (split is not None and pid in split["test_ids"]):
        raise contract.TestAccessError(f"{where}: a test item (no test access in development)")
    if split is not None:
        if record["split_version"] != split["version"]:
            raise contract.ContractError(f"{where}: split_version {record['split_version']!r}, the split given is "
                                         f"{split['version']!r}")
        if pid not in split["parts"]:
            raise contract.ContractError(f"{where}: not in the split {split['version']}")
        if split["parts"][pid] != part:
            raise contract.ContractError(f"{where}: part {part!r} disagrees with the split's {split['parts'][pid]!r}")
        if str(split["blocks"][pid]) != str(record["block_id"]):
            raise contract.ContractError(f"{where}: block {record['block_id']!r} is not the split's block "
                                         f"{split['blocks'][pid]!r}")
    return {"schema": contract.SCHEMA, **{k: record[k] for k in contract.ITEM_KEY if k != "k"},
            "k": integer(record["k"], "k", where), "block_id": record["block_id"], "part": part,
            "pool_run": record["pool_run"], "greedy_origin": record["greedy_origin"],
            "prompt_hashes": hashes(record, "prompt_sha256", where),
            "source_hashes": hashes(record, "source_sha256", where),
            "a_single_hashes": {single: record[single] for single in SINGLE_HASHES}}


def _candidate(record: dict, id_field: str, shape: str, where: str, state_aliases: dict) -> dict:
    """One A option or candidate record as a candidate; the state and its numbers must agree."""
    need(record, (id_field, *(f for f in CANDIDATE_MAP if f != "candidate_id")), shape, where)
    companions(record, where, state_aliases)
    state = state_aliases.get(record["signal_state"], record["signal_state"])
    if state not in STATE_MAP:
        raise contract.ContractError(f"{where}: signal_state {record['signal_state']!r} is not one of A's "
                                     f"{sorted(STATE_MAP)} (aliases of this version: {sorted(state_aliases)})")
    numbers = {b: record[a] for a, b in A_NUMBERS.items()}
    held = [a for a in A_NUMBERS if record[a] is not None]
    if state == "unavailable" and held:
        raise contract.ContractError(f"{where}: signal_state unavailable, yet {held} hold a number")
    if state != "unavailable" and len(held) != len(A_NUMBERS):
        raise contract.ContractError(f"{where}: signal_state {state!r} (measured or abstention), yet "
                                     f"{sorted(set(A_NUMBERS) - set(held))} hold none")
    starts = [integer(s, "a start of supporting_starts", where) for s in record["supporting_starts"]]
    if starts != sorted(starts):
        raise contract.ContractError(f"{where}: supporting_starts {starts} are not in ascending order")
    out = {"candidate_id": integer(record[id_field], id_field, where), "text": record["text"],
           "frequency": integer(record["candidates"], "candidates", where),
           "support_starts": starts or None, "a_state": STATE_MAP[state],
           **{b: None if v is None else float(v) for b, v in numbers.items()}, **signal_fields(record, where)}
    if "span_len" in record:                                          # the views carry the span's token count
        count = record["span_len"]
        if out["has_span"] == 1 and not (isinstance(count, (int, float)) and math.isfinite(count) and count > 0):
            raise contract.ContractError(f"{where}: span_len {count!r} is not a token count of its span")
        if out["has_span"] != 1 and count not in (None, 0, 0.0):
            raise contract.ContractError(f"{where}: span_len {count!r} without a span")
        out["span_len"] = float(count) if out["has_span"] == 1 else None
    return out


def _item(view: dict, candidates: list[dict], greedy_text: str, greedy_finish: str | None) -> dict:
    by_text = {c["text"]: c["candidate_id"] for c in candidates}
    incumbents = [{"slot": slot, "text": name, "candidate_id": by_text.get(name)}
                  for slot, name in enumerate(read_names(greedy_text, greedy_finish))]
    item = {**view, "greedy_text": greedy_text or "", "greedy_finish": greedy_finish,      # the finish as A gave it
            "incumbents": incumbents, "candidates": candidates}
    contract.check_item(item)
    return item


def items_from_a_items(rows: list[dict], split: dict | None = None, *,
                       a_schema: dict | None = None) -> tuple[list[dict], dict, dict]:
    """``(items, {item_id: what stays outside X}, report)`` of A's items with options (fixtures_for_b.jsonl's
    shape, and the rows of an exported view). ``split`` (adapter.load_split's layout) is optional: with it every
    item's split version, part and block must be the split's; without it the report says the part was not checked.
    Refused: a test item (TestAccessError), an item held twice, an unknown key, a state that contradicts its
    numbers, and what contract.check_item refuses."""
    items, outside, seen, state_aliases = [], {}, set(), aliases(a_schema)
    for row in rows:
        where = f"A item {row.get('item_id')!r}"
        need(row, (*(f for f in META_MAP), "options"), "item", where)
        companions(row, where, state_aliases)
        view = _view(row, split, where)
        if "paper_id" in row and row["paper_id"] != row["item_id"]:
            raise contract.ContractError(f"{where}: paper_id {row['paper_id']!r} is not its item_id")
        if "lists_run" in row:
            view["lists_run"] = row["lists_run"]
        if contract.item_key(view) in seen:
            raise contract.ContractError(f"{where}: duplicate item key")
        seen.add(contract.item_key(view))
        options = [(integer(o.get("option"), "option", where), o) for o in row["options"]]
        candidates = [_candidate(o, "option", "option", f"{where} option {number}", state_aliases)
                      for number, o in sorted(options, key=lambda pair: pair[0])]
        items.append(_item(view, candidates, row["greedy_text"], row["greedy_finish"]))
        outside[row["item_id"]] = {k: row.get(k) for k in OUTSIDE_X}
    return items, outside, _report(items, split, MISSING)


def item_from_a_candidate_records(records: list[dict], greedy_text: str | None = None,
                                  greedy_finish: str | None = None, split: dict | None = None, *,
                                  a_schema: dict | None = None) -> tuple[dict, dict]:
    """``(item, report)`` of the candidate records of ONE item view. They hold no Greedy answer (MissingFromA unless
    ``greedy_text`` is given) and no path or span signal (None in the item, named in the report). Refused: records
    of several views or with differing metadata (the misaligned field is named), a candidate held twice."""
    if not records:
        raise MissingFromA("no candidate record: an item A exported nothing for cannot be built")
    first, cands, seen, state_aliases = records[0], [], set(), aliases(a_schema)
    for i, r in enumerate(records):
        where = f"A candidate record {i} of {r.get('item_id')!r}"
        need(r, (*contract.ITEM_KEY, *RECORD_META, *CANDIDATE_MAP), "candidate", where)
        differs = [f for f in (*contract.ITEM_KEY, *RECORD_META) if r[f] != first[f]]
        if differs:
            raise contract.ContractError(f"{where}: {differs} differ from the item's first record (misaligned)")
        for single, named in SINGLE_HASHES.items():
            if hashes(r, single, where) != hashes(first, single, where):
                raise contract.ContractError(f"{where}: {named} differ from the item's first record (misaligned)")
        if r["candidate_id"] in seen:
            raise contract.ContractError(f"{where}: duplicate candidate key {r['candidate_id']}")
        seen.add(r["candidate_id"])
        cands.append(_candidate(r, "candidate_id", "candidate", where, state_aliases))
    view = _view(first, split, f"A item {first['item_id']!r}")
    if greedy_text is None:
        raise MissingFromA(f"A item {first['item_id']!r}: the Greedy answer is not in A's candidate records; "
                           "incumbent slots cannot be built without it")
    item = _item(view, sorted(cands, key=lambda c: c["candidate_id"]), greedy_text, greedy_finish)
    return item, _report([item], split, MISSING + MISSING_IN_RECORDS[:1])


def pairs_from_a_pair_records(records: list[dict], item: dict) -> list[dict]:
    """A's pair records of ``item`` as pairs (the key and ``old_candidate_id``), in A's order. Each record is
    compared with the item first: its view and metadata, its two single hashes and, where both name them, its hash
    dictionaries, its slot's incumbent (id and text), its challenger (id and text). Refused: a record of another
    view, a shifted slot, a foreign or renamed candidate, a hash that is not the item's, a duplicate key."""
    out = []
    slots = {i["slot"]: i for i in item["incumbents"]}
    texts = {c["candidate_id"]: c["text"] for c in item["candidates"]}
    expected = {"block_id": item["block_id"], "part": item["part"], "pool_run": item["pool_run"],
                "greedy_origin": item["greedy_origin"]}
    singles = item.get("a_single_hashes")                 # an item built from A's export knows its two single hashes
    for i, r in enumerate(records):
        where = f"A pair record {i} of {r.get('item_id')!r}"
        need(r, (*contract.PAIR_KEY, *RECORD_META, *PAIR_MAP), "pair", where)
        if tuple(r[k] for k in contract.ITEM_KEY) != contract.item_key(item):
            raise contract.ContractError(f"{where}: a pair of another view than item {item['item_id']!r}")
        companions(r, where, {})
        differs = [f for f, v in expected.items() if r[f] != v]
        for single, named in SINGLE_HASHES.items():
            own = hashes(r, single, where)                # a named dictionary on the record must hold its hash
            if (r[single] != singles[single]) if singles else (r[single] not in item[named].values()):
                differs.append(single)
            elif named in r and HASH_KEY not in item[named] and own != item[named]:
                differs.append(named)
        if differs:
            raise contract.ContractError(f"{where}: {differs} differ from the item's (misaligned)")
        slot = integer(r["incumbent_slot"], "incumbent_slot", where)
        new_id = integer(r["candidate_id"], "candidate_id", where)
        if new_id not in texts:
            raise contract.ContractError(f"{where}: candidate {new_id} is not in this pool (wrong pool)")
        if slot not in slots:
            raise contract.ContractError(f"{where}: incumbent_slot {slot}, the answer has {len(slots)} slot(s)")
        if r["incumbent_text"] != slots[slot]["text"]:
            raise contract.ContractError(f"{where}: incumbent_text {r['incumbent_text']!r} is not the item's "
                                         f"{slots[slot]['text']!r} at slot {slot} (shifted)")
        if r["incumbent_candidate_id"] != slots[slot]["candidate_id"]:
            raise contract.ContractError(f"{where}: incumbent_candidate_id {r['incumbent_candidate_id']!r} is not "
                                         f"the item's {slots[slot]['candidate_id']!r} at slot {slot}")
        if r["candidate_text"] != texts[new_id]:
            raise contract.ContractError(f"{where}: candidate_text {r['candidate_text']!r} is not the pool's "
                                         f"{texts[new_id]!r} for candidate {new_id}")
        out.append({**{k: item[k] for k in contract.ITEM_KEY}, "incumbent_slot": slot, "candidate_id": new_id,
                    "old_candidate_id": slots[slot]["candidate_id"]})
    contract.check_pairs(out, item)
    return out
