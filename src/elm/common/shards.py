"""Sharding a GPU stage over several jobs that run at the same time, and merging the shards back into one run.

A stage whose papers are independent (filter's measure path, gap, steer) takes ``--shard K/N`` (1-based, N >= 2):
shard K works on papers K, K+N, K+2N, ... of the stage's paper list AFTER every other selection (``take_shard``,
so every shard spans every citation bin) and writes its own run folder ``<date>_<model>_<tag>.shard<K>of<N>/``
(``shard_tag``) whose run.json carries ``shard: {k, n}`` (SHARD_FIELD); complete when its own rows are done, but
never an upstream (upstream.check_upstream refuses it): the shards are merged first. ``merge_shards`` makes the
merged run ``<date>_<model>_<tag>/`` from the N shard folders through a ``MergeSpec`` the stage builds (common
knows no stage): it refuses unless all N shards exist, are complete, agree on every setting except ``shard``
(the model identity is a setting), on the model, the upstream runs, the experiment file and the code commit (a
differing commit only when no file that can change the rows differs, provenance.output_changes, the rule of
runs.check_code_commit), and together hold every expected paper exactly once; then it writes each row file as
the shards' lines in the order of the stage's paper list (the lines verbatim: the merged file equals an
unsharded run's except where a row names the batch it came from, ``batch_id``), copies the shard-independent
files (identical in every shard), writes run.json with ``shards: [refs]`` (SHARDS_FIELD) and the expected counts
summed, and rebuilds the summaries and README through the stage's own report, which sets the status (not
complete then: an error). The shard folders stay (raw data, data.md). One row file at a time is held in memory.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .config import ConfigError
from .files import temp_file_for, torn_tail_bytes
from .provenance import SEGMENT_KEYS, output_changes
from .runs import COMPLETE, STARTED, RunConfigError, check_not_finished, read_run_card, run_ref, settings_diff, write_run_card

SHARD_FIELD = "shard"                # run.json and settings of a shard run: {"k": K, "n": N}; None in any other run
SHARDS_FIELD = "shards"              # run.json of a merged run: the references of the shard runs it was merged from
SHARD_SUFFIX = re.compile(r"\.shard(\d+)of(\d+)$")
# The run-card keys the merge sets itself or the stage's report writes again, never copied from a shard's card.
_NOT_COPIED = ("run_id", "created", "updated", "status", "segments", "code_warning", SHARD_FIELD, SHARDS_FIELD,
               "expected", "requests", "n_papers", "one_line_result", "result_sentences", *SEGMENT_KEYS)


class ShardMergeError(RunConfigError):
    """The shards cannot be merged as they are (the message says which shard and why)."""


# ── naming and taking a shard ────────────────────────────────────────────────

def parse_shard(text: str) -> tuple[int, int]:
    """``"2/3"`` -> (2, 3): shard K of N, 1 <= K <= N, N >= 2; anything else is refused (ConfigError)."""
    m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", str(text))
    if not m:
        raise ConfigError(f"--shard takes K/N, e.g. 2/3 (shard 2 of 3); got {text!r}")
    k, n = int(m.group(1)), int(m.group(2))
    if n < 2 or not 1 <= k <= n:
        raise ConfigError(f"--shard K/N needs N >= 2 (one shard is an unsharded run) and 1 <= K <= N; got {text!r}")
    return k, n


def shard_tag(tag: str, shard: tuple[int, int] | None) -> str:
    """The tag of shard K of N: ``<tag>.shard<K>of<N>`` (the stage adds it, never the user); ``tag`` unchanged
    without a shard. A tag that already carries a shard suffix is refused."""
    if SHARD_SUFFIX.search(tag):
        raise ConfigError(f"the tag {tag!r} already names a shard: give the plain tag, --shard K/N adds the suffix")
    if shard is None:
        return tag
    k, n = shard
    return f"{tag}.shard{k}of{n}"


def shard_dir(out_dir: str | Path, k: int, n: int) -> Path:
    """The folder of shard K of N next to the merged run's folder ``out_dir``."""
    out_dir = Path(out_dir)
    return out_dir.with_name(shard_tag(out_dir.name, (k, n)))


def shard_of_name(name: str) -> tuple[int, int] | None:
    """(K, N) when a run folder's name ends in ``.shard<K>of<N>``, else None."""
    m = SHARD_SUFFIX.search(name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def plain_name(name: str) -> str:
    """A run folder's name without its ``.shard<K>of<N>`` suffix (the merged run's name); unchanged without one."""
    return SHARD_SUFFIX.sub("", name)


def shard_card(shard: tuple[int, int] | None) -> dict | None:
    """The run.json / settings value of a shard: ``{"k": K, "n": N}``, or None."""
    return None if shard is None else {"k": int(shard[0]), "n": int(shard[1])}


def shard_of_card(card: dict | None) -> tuple[int, int] | None:
    """(K, N) of a shard run's card, else None."""
    s = (card or {}).get(SHARD_FIELD)
    return (int(s["k"]), int(s["n"])) if s else None


def take_shard(items: list, shard: tuple[int, int] | None) -> list:
    """Items K-1, K-1+N, K-1+2N, ... (0-based) of ``items`` for shard K of N: every shard spans the whole list (the
    papers are stored bin by bin, so each shard holds papers of every citation bin); unchanged without a shard."""
    if shard is None:
        return list(items)
    k, n = shard
    return list(items)[k - 1::n]


# ── merging ──────────────────────────────────────────────────────────────────

@dataclass
class MergeSpec:
    """What the merge needs to know about one stage (built by the stage's merge.py)."""

    stage: str
    row_files: Callable[[Path], list[str]]        # the JSON-lines files of a run folder, relative paths
    order_key: Callable[[str, dict], tuple]       # (file, row) -> the row's place in an unsharded run's file
    summarize: Callable[[Path], object]           # the stage's report: summaries, README, run.json status
    expected_papers: dict[str, list[str]] = field(default_factory=dict)   # file -> the paper ids it holds once each
    copied_files: tuple[str, ...] = ()            # files identical in every shard, copied from shard 1
    rewritten_fields: tuple[str, ...] = ()        # run-card fields the report writes again (not copied)
    paper_id: Callable[[str, dict], str] = lambda file, row: row["paper_id"]


def check_shards(dirs: list[Path], n: int) -> list[dict]:
    """The run cards of the N shard folders after the checks of the module docstring (ShardMergeError names the
    first failing shard and why)."""
    if n < 2:
        raise ShardMergeError(f"a merge needs at least 2 shards, got {n}")
    cards = []
    for k, d in enumerate(dirs, 1):
        card = read_run_card(d)
        if card is None:
            raise ShardMergeError(f"shard {k} of {n} is missing: no run folder {d}")
        if shard_of_card(card) != (k, n):
            raise ShardMergeError(f"{run_ref(d)} is not shard {k} of {n} (its run.json says {card.get(SHARD_FIELD)!r})")
        if card.get("status") != COMPLETE:
            raise ShardMergeError(f"shard {k} of {n} ({run_ref(d)}) is not complete (status {card.get('status')!r}): "
                                  "wait for it, or continue it with the same command")
        cards.append(card)
    first = cards[0]
    for k, card in enumerate(cards[1:], 2):
        diff = settings_diff(first.get("settings") or {}, card.get("settings") or {}, ignore=(SHARD_FIELD,))
        if diff:
            lines = "\n".join(f"  {key}: shard 1 has {a!r}, shard {k} has {b!r}" for key, (a, b) in diff.items())
            raise ShardMergeError(f"shard {k} of {n} was run with other settings than shard 1 (shards are merged only "
                                  f"when every setting but the shard agrees):\n{lines}")
        for key in ("model", "upstream_runs", "experiment", "step"):
            if first.get(key) != card.get(key):
                raise ShardMergeError(f"shard {k} of {n} differs from shard 1 in {key}: {first.get(key)!r} vs {card.get(key)!r}")
    check_commits(cards)
    return cards


def check_commits(cards: list[dict]) -> None:
    """Every shard was written by the same code: the commits a card records (its segments', then its own) differ
    from the first shard's only in files that cannot change the rows (provenance.output_changes); an unknown
    commit or one git cannot compare is refused."""
    experiment = (cards[0].get("experiment") or {}).get("file")
    commits = []
    for k, card in enumerate(cards, 1):
        found = [*(s.get("git_commit") for s in card.get("segments") or []), card.get("git_commit")]
        own = list(dict.fromkeys(c for c in found if c))
        if not own:
            raise ShardMergeError(f"shard {k} records no code commit, so it cannot be checked against the other shards")
        commits += [(k, c) for c in own]
    base = commits[0][1]
    for k, c in commits:
        if c == base:
            continue
        try:
            changed = output_changes(base, c, experiment)
        except RuntimeError as e:
            raise ShardMergeError(f"shard {k} was written by commit {c[:9]}, shard 1 by {base[:9]}, and git cannot "
                                  f"compare the two ({e})") from None
        if changed:
            raise ShardMergeError(f"shard {k} was written by commit {c[:9]}, shard 1 by {base[:9]}, and files that can "
                                  f"change the rows differ: {', '.join(changed[:10])}{' ...' if len(changed) > 10 else ''}")


def sum_expected(cards: list[dict]) -> dict:
    """The shards' ``expected`` counts added up (nested dicts recursively; a non-number must be the same in every shard)."""
    def add(values):
        values = [v for v in values if v is not None]
        if not values:
            return None
        if all(isinstance(v, dict) for v in values):
            keys = list(dict.fromkeys(k for v in values for k in v))
            return {k: add([v.get(k) for v in values]) for k in keys}
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            return sum(values)
        if all(v == values[0] for v in values):
            return values[0]
        raise ShardMergeError(f"the shards' expected counts cannot be added: {values!r}")
    return add([c.get("expected") for c in cards]) or {}


def _lines(file: Path) -> list[bytes]:
    """The lines of a JSON-lines file of a complete shard (a torn last line is refused: the shard is not sound)."""
    torn = torn_tail_bytes(file)
    if torn:
        raise ShardMergeError(f"{file} ends in a torn line ({torn} bytes): the shard is not sound (continue it with the "
                              "same command first)")
    with open(file, "rb") as f:
        return [ln for ln in f.readlines() if ln.strip()]


def _keyed(spec: MergeSpec, name: str, dirs: list[Path], keep_lines: bool) -> tuple[list[tuple], list[set]]:
    """Every shard's rows of ``name``: ``(order key, shard, line number, line or None)`` and the paper ids per
    shard; read once to check (without the lines) and once to write (with them)."""
    import json
    keyed, by_shard = [], []
    for k, d in enumerate(dirs, 1):
        papers = set()
        for i, line in enumerate(_lines(d / name) if (d / name).exists() else []):
            row = json.loads(line)
            papers.add(spec.paper_id(name, row))
            keyed.append((spec.order_key(name, row), k, i, line if keep_lines else None))
        by_shard.append(papers)
    return keyed, by_shard


def check_file(spec: MergeSpec, name: str, dirs: list[Path]) -> None:
    """A paper in two shards, or a paper set other than ``spec.expected_papers[name]``, is refused."""
    _, by_shard = _keyed(spec, name, dirs, keep_lines=False)
    for k, papers in enumerate(by_shard, 1):
        for j, others in enumerate(by_shard[k:], k + 1):
            both = papers & others
            if both:
                raise ShardMergeError(f"{name}: {len(both)} papers are in shard {k} and in shard {j} (e.g. {sorted(both)[0]}): "
                                      "the shards do not partition the papers (another --limit or paper list?)")
    if name in spec.expected_papers:
        expected, found = set(spec.expected_papers[name]), set().union(*by_shard)
        if found != expected:
            missing, extra = sorted(expected - found), sorted(found - expected)
            raise ShardMergeError(f"{name}: the shards do not hold exactly the expected papers: {len(missing)} missing"
                                  f"{' (e.g. ' + missing[0] + ')' if missing else ''}, {len(extra)} unexpected"
                                  f"{' (e.g. ' + extra[0] + ')' if extra else ''}")


def write_merged(spec: MergeSpec, name: str, dirs: list[Path], out_dir: Path) -> int:
    """One row file (checked by ``check_file``): every shard's lines in the order of ``spec.order_key`` (stable: shard,
    then line), verbatim. Returns the rows written."""
    keyed, _ = _keyed(spec, name, dirs, keep_lines=True)
    keyed.sort(key=lambda t: t[:3])
    target = out_dir / name
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = temp_file_for(target)
    with open(tmp, "wb") as f:
        f.writelines(line for _, _, _, line in keyed)
    os.replace(tmp, target)
    return len(keyed)


def check_identical(name: str, dirs: list[Path]) -> bytes | None:
    """The bytes of ``name`` when every shard holds the same; None when no shard has it; else refused."""
    present = [(d / name).exists() for d in dirs]
    if not any(present):
        return None
    if not all(present):
        raise ShardMergeError(f"{name} is missing in shard {present.index(False) + 1}")
    data = (dirs[0] / name).read_bytes()
    for k, d in enumerate(dirs[1:], 2):
        if (d / name).read_bytes() != data:
            raise ShardMergeError(f"{name} differs between shard 1 and shard {k}: the shards were not run alike")
    return data


def merge_shards(spec: MergeSpec, out_dir: str | Path, n: int) -> dict:
    """The merged run ``out_dir`` from its N shard folders (module docstring): every check first, nothing written
    by a refused merge. Returns ``{"shards": refs, "rows": {file: rows}, "copied": files}``."""
    out_dir = Path(out_dir)
    if shard_of_name(out_dir.name):
        raise ShardMergeError(f"{out_dir.name} is itself a shard folder: merge into the plain run folder (no .shard suffix)")
    check_not_finished(out_dir)
    dirs = [shard_dir(out_dir, k, n) for k in range(1, n + 1)]
    cards = check_shards(dirs, n)
    names = sorted(set(f for d in dirs for f in spec.row_files(d)))
    for name in names:
        check_file(spec, name, dirs)
    identical = {name: data for name in spec.copied_files if (data := check_identical(name, dirs)) is not None}
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {name: write_merged(spec, name, dirs, out_dir) for name in names}
    for name, data in identical.items():
        target = out_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = temp_file_for(target)
        tmp.write_bytes(data)
        os.replace(tmp, target)
    copied = list(identical)
    first = cards[0]
    fields = {k: v for k, v in first.items() if k not in _NOT_COPIED and k not in spec.rewritten_fields}
    fields["settings"] = {**(first.get("settings") or {}), SHARD_FIELD: None}
    write_run_card(out_dir, **fields, status=STARTED, expected=sum_expected(cards),
                   **{SHARD_FIELD: None, SHARDS_FIELD: [run_ref(d) for d in dirs]})
    spec.summarize(out_dir)
    card = read_run_card(out_dir) or {}
    if card.get("status") != COMPLETE:
        raise ShardMergeError(f"the merged run {run_ref(out_dir)} is not complete after the merge (status "
                              f"{card.get('status')!r}): its rows do not add up to the expected counts "
                              f"(run.json: requests against expected)")
    print(f"[{spec.stage}] merged {n} shards into {run_ref(out_dir)}: " + ", ".join(f"{k} ({v} rows)" for k, v in rows.items()))
    return {"shards": card.get(SHARDS_FIELD), "rows": rows, "copied": copied}
