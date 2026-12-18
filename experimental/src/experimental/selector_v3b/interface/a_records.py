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
answer: MissingFromA unless the caller gives it). Nothing is inferred, defaulted or repaired.

Since 1546d2e0 A's records also carry companion keys under B's names (schema, frequency, a_score, a_l_yes, a_l_no,
a_label_mass, support_starts, v3b_signal_state) and name the entries of prompt_hashes ({"A": hash}) and source_hashes
({"primary": hash}). B still reads A's own fields; a companion is only compared with the field it mirrors, and a
record whose two spellings disagree is refused. The named hash dictionaries are kept as A wrote them, after checking
that the single hash is one of their values. ``a_schema`` (A's schema file of the version) turns on the aliases that
version declares ("abstained" for "abstention"); without it only A's three own state words are read.

Worked example (A's fixture fx_unmatched, Greedy "Unseen Name; Seen Wrong", pool 1 "Seen Wrong", 2 "True Cand"):
incumbents (slot 0, "Unseen Name", None) and (slot 1, "Seen Wrong", candidate 1); A's pair record (incumbent_slot 1,
incumbent_candidate_id 1, candidate_id 2) becomes the pair (slot 1, old_candidate_id 1, candidate_id 2) after its
two texts were compared with the item's.
"""

from __future__ import annotations

from shared_core.authorship.metrics.answers import read_names

from .. import contract
from ..adapter import PATH_FIELDS, SPAN_FIELDS, STATE_MAP

HASH_KEY = "a_export"
META_MAP = {"task": "task", "split_version": "split_version", "model": "model", "model_revision": "model_revision",
            "k": "k", "item_id": "item_id", "block_id": "block_id", "part": "part", "pool_run": "pool_run",
            "greedy_origin": "greedy_origin", "prompt_sha256": "prompt_hashes", "source_sha256": "source_hashes",
            "greedy_text": "greedy_text", "greedy_finish": "greedy_finish"}
A_NUMBERS = {"score": "a_score", "l_yes": "a_l_yes", "l_no": "a_l_no", "label_mass": "a_label_mass"}
CANDIDATE_MAP = {"candidate_id": "candidate_id", "text": "text", "candidates": "frequency", **A_NUMBERS,
                 "signal_state": "a_state", "supporting_starts": "support_starts"}
OPTION_MAP = {"option": "candidate_id", **{k: v for k, v in CANDIDATE_MAP.items() if k != "candidate_id"},
              "support_starts": "support_starts", "has_path": "has_path", "has_span": "has_span", **{f: f for f in PATH_FIELDS + SPAN_FIELDS}}
PAIR_MAP = {"incumbent_slot": "incumbent_slot", "candidate_id": "candidate_id",
            "incumbent_candidate_id": "old_candidate_id", "incumbent_text": None, "candidate_text": None}
COMPANIONS = {"schema_version": "schema", "candidates": "frequency", **A_NUMBERS,        # A's field -> its mirror
              "supporting_starts": "support_starts", "signal_state": "v3b_signal_state"}
OUTSIDE_X = ("gold_authors", "citation_bin", "fixture_case")
RECORD_META = ("block_id", "part", "prompt_sha256", "pool_run", "greedy_origin", "source_sha256")
MISSING = (
    "which prompt prompt_sha256 hashes (A exports one hash; kept under the key a_export, no B prompt hash)",
    "the hash of each source file (A exports one source_sha256; kept under the key a_export)",
    "a check of the model revision (A's value is kept as exported; B has no run card to compare it with)",
    "a span token count per name (span_len): B1's span_token_count columns are NaN",
    "B votes: every B2 column and B3's six B rules are unavailable until a vote table is joined",
)
MISSING_IN_RECORDS = (
    "path and span signals (candidate records hold none): has_path and has_span are None, the 41- and 58-column "
    "sets and the top-ten membership are refused, B1's path and span columns are NaN",
    "the Greedy answer (text and finish): the caller gives it, or the item cannot be built",
)


class MissingFromA(contract.ContractError):
    """A's export does not hold what the requested step needs."""


def _need(record: dict, fields, where: str) -> None:
    if record.get("schema_version") != contract.SCHEMA:
        raise contract.ContractError(f"{where}: schema_version {record.get('schema_version')!r}, not "
                                     f"{contract.SCHEMA} (schema)")
    if "group" in record:
        raise contract.ContractError(f"{where}: a legacy group label")
    lacking = [f for f in fields if f not in record]
    if lacking:
        raise contract.ContractError(f"{where}: A's record lacks {lacking}")


def _aliases(a_schema: dict | None) -> dict:
    """The state aliases A's schema of the version declares; refuses a schema whose states are not the three."""
    if a_schema is None:
        return {}
    if set(a_schema["signal_states"]) != set(STATE_MAP):
        raise contract.ContractError(f"A's schema lists the states {a_schema['signal_states']}, the adapter knows "
                                     f"{sorted(STATE_MAP)}")
    return dict(a_schema.get("signal_state_aliases", {}))


def _companions(record: dict, where: str, aliases: dict) -> None:
    """Refuses a record whose companion key (B's name, emitted by A since 1546d2e0) is not the field it mirrors."""
    for field, mirror in COMPANIONS.items():
        if mirror not in record or field not in record:
            continue
        own = record[field]
        if field == "signal_state":
            own = STATE_MAP.get(aliases.get(own, own))
        if record[mirror] != own:
            raise contract.ContractError(f"{where}: {mirror} {record[mirror]!r} is not A's {field} {record[field]!r}")


def _hashes(record: dict, single: str, named: str, where: str) -> dict:
    """A's named hash dictionary when the record holds one (the single hash must be one of its values), else the
    single hash under the key a_export."""
    if named not in record:
        return {HASH_KEY: record[single]}
    value = record[named]
    if not isinstance(value, dict) or record[single] not in value.values():
        raise contract.ContractError(f"{where}: {named} {value!r} does not hold A's {single}")
    return dict(value)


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
    return {"schema": contract.SCHEMA, **{k: record[k] for k in contract.ITEM_KEY if k != "k"}, "k": int(record["k"]),
            "block_id": record["block_id"], "part": part, "pool_run": record["pool_run"],
            "greedy_origin": record["greedy_origin"],
            "prompt_hashes": _hashes(record, "prompt_sha256", "prompt_hashes", where),
            "source_hashes": _hashes(record, "source_sha256", "source_hashes", where)}


def _candidate(record: dict, id_field: str, where: str, aliases: dict) -> dict:
    """One A option or candidate record as a candidate; the state and its numbers must agree."""
    _need({"schema_version": contract.SCHEMA, **record}, (id_field, *(f for f in CANDIDATE_MAP if f != "candidate_id")),
          where)
    _companions(record, where, aliases)
    state = aliases.get(record["signal_state"], record["signal_state"])
    if state not in STATE_MAP:
        raise contract.ContractError(f"{where}: signal_state {record['signal_state']!r} is not one of A's "
                                     f"{sorted(STATE_MAP)} (aliases of this version: {sorted(aliases)})")
    numbers = {b: record[a] for a, b in A_NUMBERS.items()}
    held = [a for a in A_NUMBERS if record[a] is not None]
    if state == "unavailable" and held:
        raise contract.ContractError(f"{where}: signal_state unavailable, yet {held} hold a number")
    if state != "unavailable" and len(held) != len(A_NUMBERS):
        raise contract.ContractError(f"{where}: signal_state {state!r} (measured or abstention), yet "
                                     f"{sorted(set(A_NUMBERS) - set(held))} hold none")
    starts = [int(s) for s in record["supporting_starts"]]
    out = {"candidate_id": int(record[id_field]), "text": record["text"], "frequency": int(record["candidates"]),
           "support_starts": sorted(starts) if starts else None, "a_state": STATE_MAP[state],
           **{b: None if v is None else float(v) for b, v in numbers.items()}}
    for flag, fields in (("has_path", PATH_FIELDS), ("has_span", SPAN_FIELDS)):
        has = None if record.get(flag) is None else int(record[flag])       # None: A's record does not hold it
        out[flag] = has
        if flag == "has_span" and has == 0 and any(record.get(f) not in (None, 0, 0.0) for f in fields):
            raise contract.ContractError(f"{where}: has_span 0, yet a span field holds a value")
        out.update({f: float(record[f]) if has and record.get(f) is not None else None for f in fields})
    return out


def _item(view: dict, candidates: list[dict], greedy_text: str, greedy_finish: str | None) -> dict:
    by_text = {c["text"]: c["candidate_id"] for c in candidates}
    incumbents = [{"slot": slot, "text": name, "candidate_id": by_text.get(name)}
                  for slot, name in enumerate(read_names(greedy_text, greedy_finish))]
    item = {**view, "greedy_text": greedy_text or "", "greedy_finish": greedy_finish or "stop",
            "incumbents": incumbents, "candidates": candidates}
    contract.check_item(item)
    return item


def _report(items: list[dict], split: dict | None, missing) -> dict:
    cands = [c for item in items for c in item["candidates"]]
    named = {"prompt_hashes": MISSING[0], "source_hashes": MISSING[1]}      # not missing once A names the entries
    missing = [m for m in missing if not any(m == line and all(HASH_KEY not in i[key] for i in items)
                                             for key, line in named.items())]
    return {"n_items": len(items), "candidates": len(cands), "split_checked": split is not None,
            "candidates_by_state": {s: sum(1 for c in cands if c["a_state"] == s) for s in STATE_MAP.values()},
            "candidates_without_starts": sum(1 for c in cands if c["support_starts"] is None),
            "candidates_without_path_signals": sum(1 for c in cands if c["has_path"] is None),
            "missing": list(missing)}


def items_from_a_items(rows: list[dict], split: dict | None = None, *,
                       a_schema: dict | None = None) -> tuple[list[dict], dict, dict]:
    """``(items, {item_id: what stays outside X}, report)`` of A's items with options (fixtures_for_b.jsonl's
    shape). ``split`` (adapter.load_split's layout) is optional: with it every item's split version, part and block
    must be the split's; without it the report says the part was not checked. Refused: a test item
    (TestAccessError), an item held twice, a state that contradicts its numbers, and what contract.check_item
    refuses."""
    items, outside, seen, aliases = [], {}, set(), _aliases(a_schema)
    for row in rows:
        where = f"A item {row.get('item_id')!r}"
        _need(row, (*(f for f in META_MAP), "options"), where)
        view = _view(row, split, where)
        if contract.item_key(view) in seen:
            raise contract.ContractError(f"{where}: duplicate item key")
        seen.add(contract.item_key(view))
        candidates = [_candidate(o, "option", f"{where} option {o.get('option')!r}", aliases)
                      for o in sorted(row["options"], key=lambda o: int(o["option"]))]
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
    first, cands, seen, aliases = records[0], [], set(), _aliases(a_schema)
    for i, r in enumerate(records):
        where = f"A candidate record {i} of {r.get('item_id')!r}"
        _need(r, (*contract.ITEM_KEY, *RECORD_META, *CANDIDATE_MAP), where)
        differs = [f for f in (*contract.ITEM_KEY, *RECORD_META) if r[f] != first[f]]
        if differs:
            raise contract.ContractError(f"{where}: {differs} differ from the item's first record (misaligned)")
        for single, named in (("prompt_sha256", "prompt_hashes"), ("source_sha256", "source_hashes")):
            if _hashes(r, single, named, where) != _hashes(first, single, named, where):
                raise contract.ContractError(f"{where}: {named} differ from the item's first record (misaligned)")
        if r["candidate_id"] in seen:
            raise contract.ContractError(f"{where}: duplicate candidate key {r['candidate_id']}")
        seen.add(r["candidate_id"])
        cands.append(_candidate(r, "candidate_id", where, aliases))
    view = _view(first, split, f"A item {first['item_id']!r}")
    if greedy_text is None:
        raise MissingFromA(f"A item {first['item_id']!r}: the Greedy answer is not in A's candidate records; "
                           "incumbent slots cannot be built without it")
    item = _item(view, sorted(cands, key=lambda c: c["candidate_id"]), greedy_text, greedy_finish)
    return item, _report([item], split, MISSING + MISSING_IN_RECORDS[:1])


def pairs_from_a_pair_records(records: list[dict], item: dict) -> list[dict]:
    """A's pair records of ``item`` as pairs (the key and ``old_candidate_id``), in A's order. Each record is
    compared with the item first: its view and metadata, its slot's incumbent (id and text), its challenger (id and
    text). Refused: a record of another view, a shifted slot, a foreign or renamed candidate, a duplicate key."""
    out = []
    slots = {i["slot"]: i for i in item["incumbents"]}
    texts = {c["candidate_id"]: c["text"] for c in item["candidates"]}
    expected = {"block_id": item["block_id"], "part": item["part"], "pool_run": item["pool_run"],
                "greedy_origin": item["greedy_origin"]}
    hashes = {"prompt_sha256": ("prompt_hashes", set(item["prompt_hashes"].values())),
              "source_sha256": ("source_hashes", set(item["source_hashes"].values()))}
    for i, r in enumerate(records):
        where = f"A pair record {i} of {r.get('item_id')!r}"
        _need(r, (*contract.PAIR_KEY, *RECORD_META, *PAIR_MAP), where)
        if tuple(r[k] for k in contract.ITEM_KEY) != contract.item_key(item):
            raise contract.ContractError(f"{where}: a pair of another view than item {item['item_id']!r}")
        _companions(r, where, {})
        differs = [f for f, v in expected.items() if r[f] != v] + [f for f, (_, held) in hashes.items()
                                                                   if r[f] not in held]
        if differs:
            raise contract.ContractError(f"{where}: {differs} differ from the item's (misaligned)")
        for single, (named, _) in hashes.items():
            _hashes(r, single, named, where)                  # a named dictionary on the record must hold its hash
        slot, new_id = int(r["incumbent_slot"]), int(r["candidate_id"])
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
