"""The selector_v3_1 record contract (docs/discussions/codex/design/2026-12-18_selector_v3_inputs.md, "Snapshot and
keys"): the join key, what an item and a pair may hold, which names a feature may never carry, and joins and filters
that count what they drop.

    item    one question in one view (task, split version, model, model revision, K): its incumbents (the Greedy
            answer's names in their original zero-based slots, spelling unchanged) and its candidates (the pool's
            options in pool order, original ids, one per spelling: nothing is merged)
    pair    one possible replacement: an incumbent slot and a challenger candidate of the same item

Worked example: paper p, Greedy "Ann Lee; Cy Poe", pool 1 "Ann Lee", 3 "A. Lee" -> incumbents (slot 0, "Ann Lee",
candidate 1) and (slot 1, "Cy Poe", candidate None: not in the pool, kept); the pair (slot 0, candidate 3) has the key
(task, split_version, model, model_revision, k, p, 0, 3). A pair on slot 1 is refused: nothing to compare.
"""

from __future__ import annotations

import math
import re

SCHEMA = "selector_v3_1"
ITEM_KEY = ("task", "split_version", "model", "model_revision", "k", "item_id")
PAIR_KEY = ITEM_KEY + ("incumbent_slot", "candidate_id")
METADATA = ("block_id", "part", "prompt_hashes", "pool_run", "greedy_origin", "source_hashes")
PARTS = {"starts_choice": ("build", "tune"),      # development never reads the test part
         "popqa": ("transfer",)}                  # explored transfer: never fitted, normalised, balanced or tuned on
MEASURED, ABSTAINED, UNAVAILABLE = "measured", "abstained", "unavailable"   # three states, never folded into a zero

# Nothing of these may sit in an item or a feature matrix: labels, outcomes, citation metadata, identifiers.
FORBIDDEN_KEYS = frozenset({"gold", "authors", "label", "labels", "group", "citation_bin", "citations",
                            "delta_m", "delta_h", "delta_recall", "y_gain", "y_loss"})
FORBIDDEN_FEATURE = re.compile(          # by token, any case; label_mass (the Yes/No mass) is a signal
    r"gold|citation|paperid|cited|(^|_)(labels?(?!_mass)|outcomes?|oracle|win_rate|wins?|recall|correct|target|gains?|"
    r"hits?|em|y|delta_m|delta_h|authors?|group|block|part|year|field|slot|ids?|qids?)(_|$)", re.IGNORECASE)
CONTROL_ONLY_PREFIXES = ("rule_a_cutoff", "rule_freq_cutoff")   # thresholds tuned on old labels: reported, never fitted
A_TOLERANCE = 1e-6                                             # a_score against a_l_yes - a_l_no; the mass above 1
SIGNAL_NUMBERS = ("a_score", "a_l_yes", "a_l_no", "a_label_mass")


class ContractError(ValueError):
    """A record that breaks the selector_v3_1 contract."""


class TestAccessError(ContractError):
    """A test-part row reached development code."""

    __test__ = False                               # not a pytest class


TRAINABLE = ("starts_choice", "build")            # the only rows a model may be fitted, normalised or balanced on


def check_trainable_part(task: str, part: str, what: str) -> None:
    """Refuses rows of (task, part) that may not be fitted on (check_trainable)."""
    if (task, part) != TRAINABLE:
        why = ("is a transfer task and is never fitted, normalised, balanced or tuned on" if task != TRAINABLE[0]
               else f"is a {part} row, and only build rows are fitted on")
        raise ContractError(f"{what} of {task} {why}")


def check_trainable(items) -> None:
    """Refuses any item that may not be fitted on: only build items of the paper task train; a tune item selects and
    is not fitted on; PopQA is explored transfer and is never fitted, normalised, balanced or tuned on."""
    for item in items:
        check_trainable_part(item["task"], item["part"], f"item {item['item_id']!r}")


def control_only_names(names) -> list[str]:
    """The names among ``names`` that are controls only (the historical cut-off columns)."""
    return [n for n in names if n.startswith(CONTROL_ONLY_PREFIXES)]


def check_fit_names(names) -> None:
    """Refuses a list of columns to fit that holds a control-only column."""
    bad = control_only_names(names)
    if bad:
        raise ContractError(f"column(s) {bad} are control only (thresholds tuned on old labels): never fitted")


def item_key(item: dict) -> tuple:
    return tuple(item[k] for k in ITEM_KEY)


def pair_key(pair: dict) -> tuple:
    return tuple(pair[k] for k in PAIR_KEY)


def _forbidden(record: dict, where: str) -> None:
    bad = sorted(FORBIDDEN_KEYS & set(record))
    if bad:
        raise ContractError(f"{where}: forbidden field(s) {bad} (labels and citation metadata stay outside the item)")


def check_item(item: dict) -> None:
    """Refuses (ContractError) an item that is not a selector_v3_1 item: module docstring and the comments below."""
    where = f"item {item.get('item_id')!r}"
    if item.get("schema") != SCHEMA:
        raise ContractError(f"{where}: schema {item.get('schema')!r}, not {SCHEMA}")
    missing = [k for k in (*ITEM_KEY, *METADATA, "incumbents", "candidates") if k not in item]
    if missing:
        raise ContractError(f"{where}: missing field(s) {missing}")
    _forbidden(item, where)
    if item["task"] not in PARTS:
        raise ContractError(f"{where}: task {item['task']!r}, not one of {sorted(PARTS)}")
    if item["part"] == "test":
        raise TestAccessError(f"{where}: a test-part item (no test access in development)")
    if item["part"] not in PARTS[item["task"]]:
        raise ContractError(f"{where}: part {item['part']!r}, not one of {PARTS[item['task']]}")
    k = item["k"]
    if not isinstance(k, int) or k < 1:
        raise ContractError(f"{where}: k {k!r} is not a positive integer")
    by_text = _check_candidates(item["candidates"], k, where)
    _check_incumbents(item["incumbents"], by_text, where)


def _check_candidates(candidates: list[dict], k: int, where: str) -> dict[str, int]:
    """One candidate per id and per exact text; a frequency within 1 .. k; starts, when given, within the view's K."""
    ids, by_text = set(), {}
    for c in candidates:
        _forbidden(c, f"{where} candidate {c.get('candidate_id')!r}")
        cid, text = c["candidate_id"], c["text"]
        if cid in ids:
            raise ContractError(f"{where}: candidate id {cid} held twice")
        ids.add(cid)
        if not text or text != text.strip() or text in by_text:
            raise ContractError(f"{where}: candidate text {text!r} is empty, padded or held twice")
        by_text[text] = cid
        freq = c["frequency"]
        if not isinstance(freq, int) or not 1 <= freq <= k:
            raise ContractError(f"{where} candidate {cid}: frequency {freq!r} outside 1 .. {k}")
        starts = c.get("support_starts")
        if starts is not None:
            if any(s >= k for s in starts):
                raise ContractError(f"{where} candidate {cid}: future start(s) {[s for s in starts if s >= k]} "
                                    f"in support_starts of a K={k} view")
            if sorted(set(starts)) != list(starts) or len(starts) != freq or any(s < 0 for s in starts):
                raise ContractError(f"{where} candidate {cid}: support_starts {starts} are not {freq} distinct "
                                    "ascending starts")
        for name, value in c.items():           # every number of a candidate: A, path and span signals alike
            if isinstance(value, float) and not math.isfinite(value):
                raise ContractError(f"{where} candidate {cid}: non-finite {name} {value!r} (unavailable is None)")
        for flag in ("has_path", "has_span"):   # 1: the signals are there; 0: there are none; None: not exported
            if c.get(flag) not in (None, 0, 1):
                raise ContractError(f"{where} candidate {cid}: {flag} {c[flag]!r} is not 0, 1 or None")
        score, yes, no, mass = (c.get(n) for n in SIGNAL_NUMBERS)
        if None not in (score, yes, no) and abs(score - (yes - no)) > A_TOLERANCE:
            raise ContractError(f"{where} candidate {cid}: a_score {score!r} is not a_l_yes - a_l_no ({yes - no!r})")
        if mass is not None and not 0.0 < mass <= 1.0 + A_TOLERANCE:
            raise ContractError(f"{where} candidate {cid}: a_label_mass {mass!r} is not a probability above 0")
        state = c.get("a_state")                # optional: the state of the A readout, when the source exports one
        if state is not None:
            held = [n for n in SIGNAL_NUMBERS if c.get(n) is not None]
            if state not in (MEASURED, ABSTAINED, UNAVAILABLE):
                raise ContractError(f"{where} candidate {cid}: a_state {state!r} is not one of the three states")
            if (state == UNAVAILABLE) == bool(held) or (held and len(held) != len(SIGNAL_NUMBERS)):
                raise ContractError(f"{where} candidate {cid}: a_state {state!r} with A numbers {held}: an "
                                    "unavailable readout holds none, a measured or abstained one holds all")
    return by_text


def _check_incumbents(incumbents: list[dict], by_text: dict[str, int], where: str) -> None:
    """Slots 0 .. n-1 in order; each incumbent bound to the pool candidate of its exact text, or to None."""
    if [i["slot"] for i in incumbents] != list(range(len(incumbents))):
        raise ContractError(f"{where}: incumbent slot numbers {[i['slot'] for i in incumbents]} are not 0, 1, ...")
    texts = [i["text"] for i in incumbents]
    if len(set(texts)) != len(texts):
        raise ContractError(f"{where}: an incumbent text held twice: {texts}")
    for i in incumbents:
        if i["candidate_id"] != by_text.get(i["text"]):
            raise ContractError(f"{where}: incumbent slot {i['slot']} {i['text']!r} is bound to candidate "
                                f"{i['candidate_id']!r}, its pool candidate is {by_text.get(i['text'])!r}")


def check_pairs(pairs: list[dict], item: dict) -> None:
    """Refuses pairs that are not replacements within ``item``: a missing key field, another view's key, a duplicate,
    a slot that does not exist or whose incumbent is not in the pool, a candidate of another pool, an incumbent as
    the challenger."""
    where = f"item {item['item_id']!r}"
    view = item_key(item)
    incumbents = {i["slot"]: i for i in item["incumbents"]}
    pool = {c["candidate_id"] for c in item["candidates"]}
    held = {i["candidate_id"] for i in item["incumbents"] if i["candidate_id"] is not None}
    seen = set()
    for p in pairs:
        missing = [k for k in PAIR_KEY if k not in p]
        if missing:
            raise ContractError(f"{where}: a pair without {missing}")
        if tuple(p[k] for k in ITEM_KEY) != view:
            raise ContractError(f"{where}: a pair of another view {tuple(p[k] for k in ITEM_KEY)}")
        key = pair_key(p)
        if key in seen:
            raise ContractError(f"{where}: duplicate pair key {key[-2:]}")
        seen.add(key)
        slot, cid = p["incumbent_slot"], p["candidate_id"]
        if slot not in incumbents:
            raise ContractError(f"{where}: pair on slot {slot}, the answer has {len(incumbents)} slot(s)")
        if incumbents[slot]["candidate_id"] is None:
            raise ContractError(f"{where}: pair on slot {slot}, whose incumbent is not in the pool")
        if cid not in pool:
            raise ContractError(f"{where}: candidate {cid} is not in this pool (wrong pool)")
        if cid in held:
            raise ContractError(f"{where}: candidate {cid} is an incumbent, not a challenger")


def check_feature_names(names) -> None:
    """Refuses duplicate feature names and names of an outcome, a label, a citation count or an identifier."""
    names = list(names)
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ContractError(f"duplicate feature name(s) {twice}")
    bad = [n for n in names if FORBIDDEN_FEATURE.search(n)]
    if bad:
        raise ContractError(f"forbidden feature name(s) {bad}: no outcome, label, citation or identifier in X")


def exact_join(left_keys, right: dict, what: str) -> list:
    """``right``'s value for every left key, in the left order; refuses when any key is missing (no silent inner
    join)."""
    left_keys = list(left_keys)
    missing = [k for k in left_keys if k not in right]
    if missing:
        raise ContractError(f"{what}: {len(missing)} of {len(left_keys)} keys have no row, first {missing[:3]}")
    return [right[k] for k in left_keys]


def left_join(left_keys, right: dict) -> tuple[list, list]:
    """``(values, missing keys)``: ``right``'s value or None for every left key, in the left order. For an optional
    signal: the caller reports the missing keys as unavailable, never as a zero."""
    left_keys = list(left_keys)
    return [right.get(k) for k in left_keys], [k for k in left_keys if k not in right]


class FilterLog:
    """The counts and reasons of every filter a table went through, in order."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def record(self, step: str, reason: str, n_in: int, n_out: int) -> None:
        if not 0 <= n_out <= n_in:
            raise ContractError(f"filter {step!r} ({reason}): {n_in} rows in, {n_out} out")
        self.rows.append({"step": step, "reason": reason, "n_in": n_in, "n_out": n_out, "n_dropped": n_in - n_out})

    def dropped(self) -> int:
        return sum(r["n_dropped"] for r in self.rows)
