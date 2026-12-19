"""The field names of V3-A's export and the primitive checks the adapter (a_records.py) applies to every row: required
and unknown keys, integers, companion keys, hash dictionaries. Nothing here repairs a value: a number that is not
an integer where one is expected, an unknown key, a companion that differs, a hash dictionary that is not hashes, is
refused by name."""

from __future__ import annotations

import re

from .. import contract
from ..adapter import PATH_FIELDS, SPAN_FIELDS, STATE_MAP
from .a_report import HASH_KEY

META_MAP = {"task": "task", "split_version": "split_version", "model": "model", "model_revision": "model_revision",
            "k": "k", "item_id": "item_id", "block_id": "block_id", "part": "part", "pool_run": "pool_run",
            "greedy_origin": "greedy_origin", "prompt_sha256": "prompt_hashes", "source_sha256": "source_hashes",
            "greedy_text": "greedy_text", "greedy_finish": "greedy_finish"}
A_NUMBERS = {"score": "a_score", "l_yes": "a_l_yes", "l_no": "a_l_no", "label_mass": "a_label_mass"}
CANDIDATE_MAP = {"candidate_id": "candidate_id", "text": "text", "candidates": "frequency", **A_NUMBERS,
                 "signal_state": "a_state", "supporting_starts": "support_starts"}
COMPANIONS = {"schema_version": "schema", "candidates": "frequency", **A_NUMBERS,        # A's field -> its mirror
              "supporting_starts": "support_starts", "signal_state": "v3b_signal_state"}
OPTION_MAP = {"option": "candidate_id", **{k: v for k, v in CANDIDATE_MAP.items() if k != "candidate_id"},
              "support_starts": "support_starts", "span_len": "span_len", "has_path": "has_path",
              "has_span": "has_span", **{f: f for f in PATH_FIELDS + SPAN_FIELDS}}
PAIR_MAP = {"incumbent_slot": "incumbent_slot", "candidate_id": "candidate_id",
            "incumbent_candidate_id": "old_candidate_id", "incumbent_text": None, "candidate_text": None}
OUTSIDE_X = ("gold_authors", "citation_bin", "fixture_case")
VIEW_EXTRAS = ("schema", "paper_id", "lists_run", "prompt_hashes", "source_hashes")    # item keys of a views_v1 row
RECORD_META = ("block_id", "part", "prompt_sha256", "pool_run", "greedy_origin", "source_sha256")
SINGLE_HASHES = {"prompt_sha256": "prompt_hashes", "source_sha256": "source_hashes"}
ALLOWED = {         # every key a row of each shape may hold; anything else is refused, not read past
    "item": {*META_MAP, *VIEW_EXTRAS, *OUTSIDE_X, "schema_version", "options"},
    "option": {*OPTION_MAP, *COMPANIONS.values()},
    "candidate": {*contract.ITEM_KEY, *RECORD_META, *CANDIDATE_MAP, *COMPANIONS.values(), "schema_version",
                  *SINGLE_HASHES.values()},
    "pair": {*contract.PAIR_KEY, *RECORD_META, *PAIR_MAP, "schema_version", "schema", *SINGLE_HASHES.values()},
}
SHA256 = re.compile(r"[0-9a-f]{64}")


def need(record: dict, fields, shape: str, where: str) -> None:
    """Refuses another schema, a legacy group label, a missing field, and a key the shape does not know."""
    if shape != "option" and record.get("schema_version") != contract.SCHEMA:
        raise contract.ContractError(f"{where}: schema_version {record.get('schema_version')!r}, not "
                                     f"{contract.SCHEMA} (schema)")
    if "group" in record:
        raise contract.ContractError(f"{where}: a legacy group label")
    lacking = [f for f in fields if f not in record]
    if lacking:
        raise contract.ContractError(f"{where}: A's record lacks {lacking}")
    unknown = sorted(set(record) - ALLOWED[shape])
    if unknown:
        raise contract.ContractError(f"{where}: unknown key(s) {unknown}: not read, so not accepted")


def integer(value, name: str, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise contract.ContractError(f"{where}: {name} {value!r} is not an integer")
    return value


def aliases(a_schema: dict | None) -> dict:
    """The state aliases A's schema of the version declares; refuses a schema whose states are not the three."""
    if a_schema is None:
        return {}
    if set(a_schema["signal_states"]) != set(STATE_MAP):
        raise contract.ContractError(f"A's schema lists the states {a_schema['signal_states']}, the adapter knows "
                                     f"{sorted(STATE_MAP)}")
    return dict(a_schema.get("signal_state_aliases", {}))


def companions(record: dict, where: str, state_aliases: dict) -> None:
    """Refuses a record whose companion key (B's name, emitted by A since 1546d2e0) is not the field it mirrors."""
    for field, mirror in COMPANIONS.items():
        if mirror not in record or field not in record:
            continue
        own = record[field]
        if field == "signal_state":
            own = STATE_MAP.get(state_aliases.get(own, own))
        if record[mirror] != own:
            raise contract.ContractError(f"{where}: {mirror} {record[mirror]!r} is not A's {field} {record[field]!r}")


def hashes(record: dict, single: str, where: str) -> dict:
    """A's named hash dictionary when the record holds one, else the single hash under the key a_export. A
    dictionary must map plain names to sha256 hex strings and hold the single hash among its values."""
    named = SINGLE_HASHES[single]
    if named not in record:
        return {HASH_KEY: record[single]}
    value = record[named]
    ok = isinstance(value, dict) and record[single] in value.values() and all(
        isinstance(k, str) and k not in contract.FORBIDDEN_KEYS and k not in OUTSIDE_X
        and isinstance(v, str) and SHA256.fullmatch(v) for k, v in value.items())
    if not ok:
        raise contract.ContractError(f"{where}: {named} is not a dictionary of sha256 hashes that holds A's {single}")
    return dict(value)
