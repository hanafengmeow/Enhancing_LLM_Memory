"""Merging the N shard folders of a run (common/shards.py) back into one run. ``merge_shards`` makes the merged run
``<date>_<model>_<tag>/`` through a ``MergeSpec`` the stage builds (common knows no stage): it refuses unless all N shards
exist, are complete, agree on every setting except ``shard`` (the model identity is a setting), on the model, the
upstream runs, the experiment file and the code commit (a differing commit only when no file that can change the rows
differs, provenance.output_changes, the rule of runs.check_code_commit), together hold every expected paper exactly
once, and (when the stage computes it, ``MergeSpec.expected_rows``) each shard's file holds exactly the rows its
settings and its share of the papers give; then it writes each row file as the shards' lines in the order of the stage's paper list (the lines verbatim: the
merged file equals an unsharded run's except where a row names the batch it came from, ``batch_id``), copies the
shard-independent files (identical in every shard), writes run.json with ``shards: [refs]`` (SHARDS_FIELD) and the
expected counts summed, and rebuilds the summaries and README through the stage's own report, which sets the status
(not complete then: an error). The shard folders stay (raw data, data.md). The row files are read as streams (plain or
compressed, files.stored_path) and, when every shard's rows come in order (as a run appends them), merged as streams
too: a file of tens of GB never sits in memory; a shard out of order is sorted in memory.
"""

from __future__ import annotations

import gzip
import heapq
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .files import GZ_SUFFIX, compressed_path, iter_lines, stored_path, temp_file_for, torn_tail_bytes
from .provenance import SEGMENT_KEYS, output_changes
from .runs import COMPLETE, STARTED, RunConfigError, check_not_finished, read_run_card, run_ref, settings_diff, write_run_card
from .shards import SHARD_FIELD, SHARDS_FIELD, shard_dir, shard_of_card, shard_of_name

# The run-card keys the merge sets itself or the stage's report writes again, never copied from a shard's card.
_NOT_COPIED = ("run_id", "created", "updated", "status", "segments", "code_warning", SHARD_FIELD, SHARDS_FIELD,
               "expected", "requests", "n_papers", "one_line_result", "result_sentences", *SEGMENT_KEYS)


class ShardMergeError(RunConfigError):
    """The shards cannot be merged as they are (the message says which shard and why)."""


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
    # (file, shard k) -> the rows shard k's file must hold, computed by the stage from the run's settings and the
    # shard's share of the papers (a steer shard: settings + baseline, times its papers); None: not counted. A shard's
    # card records no such count, so the check needs no card field and reads shards written by older code.
    expected_rows: Callable[[str, int], int | None] | None = None


def check_shards(dirs: list[Path], n: int, require_complete: bool = True) -> list[dict]:
    """The run cards of the N shard folders after the checks of the module docstring (ShardMergeError names the
    first failing shard and why). ``require_complete`` False: shards still being written (analysis E5 reads the
    settings every shard has finished): each must have started (a run.json), be shard K of N and have the settings of
    shard 1 but the shard; its status, the other card fields and its commits are not checked (a run being written
    may continue across a code change its card records as accepted)."""
    if n < 2:
        raise ShardMergeError(f"a merge needs at least 2 shards, got {n}")
    cards = []
    for k, d in enumerate(dirs, 1):
        card = read_run_card(d)
        if card is None:
            raise ShardMergeError(f"shard {k} of {n} is missing: no run folder {d}" if require_complete
                                  else f"shard {k} of {n} has not started (no run.json in {d})")
        if shard_of_card(card) != (k, n):
            raise ShardMergeError(f"{run_ref(d)} is not shard {k} of {n} (its run.json says {card.get(SHARD_FIELD)!r})")
        if require_complete and card.get("status") != COMPLETE:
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
        for key in ("model", "upstream_runs", "experiment", "step") if require_complete else ():
            if first.get(key) != card.get(key):
                raise ShardMergeError(f"shard {k} of {n} differs from shard 1 in {key}: {first.get(key)!r} vs {card.get(key)!r}")
    if require_complete:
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


def _lines(file: Path):
    """The lines of a JSON-lines file of a complete shard, stored plain or compressed (files.stored_path), streamed;
    a torn last line is refused (the shard is not sound)."""
    torn = torn_tail_bytes(file)
    if torn:
        raise ShardMergeError(f"{file} ends in a torn line ({torn} bytes): the shard is not sound (continue it with the "
                              "same command first)")
    return (ln for ln in iter_lines(file) if ln.strip())


def _has(d: Path, name: str) -> bool:
    return stored_path(d / name).exists()


def _keyed(spec: MergeSpec, name: str, k: int, d: Path):
    """Shard ``k``'s rows of ``name``, streamed: ``(order key, shard, line number, line)``."""
    for i, line in enumerate(_lines(d / name) if _has(d, name) else ()):
        yield spec.order_key(name, json.loads(line)), k, i, line


def check_file(spec: MergeSpec, name: str, dirs: list[Path]) -> bool:
    """A paper in two shards, a paper set other than ``spec.expected_papers[name]``, or a shard whose rows are not
    the ``spec.expected_rows`` of its file (a shard marked complete with a setting missing or a row twice) is
    refused. Returns whether every shard's rows already come in the order of ``spec.order_key`` (as a run appends
    them), so ``write_merged`` can stream them; read once, holding only the paper ids and the counts."""
    by_shard, counts, in_order = [], [], True
    for d in dirs:
        papers, last, n = set(), None, 0
        for line in (_lines(d / name) if _has(d, name) else ()):
            row = json.loads(line)
            papers.add(spec.paper_id(name, row))
            key = spec.order_key(name, row)
            in_order = in_order and (last is None or key >= last)
            last = key
            n += 1
        by_shard.append(papers)
        counts.append(n)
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
    if spec.expected_rows is not None:
        for k, n in enumerate(counts, 1):
            want = spec.expected_rows(name, k)
            if want is not None and n != want:
                raise ShardMergeError(f"{name}: shard {k} of {len(dirs)} holds {n} rows, {want} expected from the run's settings "
                                      f"and its share of the papers: the shard is not sound although its card says complete "
                                      f"(a setting missing, or a row twice); look at its rows before merging")
    return in_order


def write_merged(spec: MergeSpec, name: str, dirs: list[Path], out_dir: Path, in_order: bool = False) -> int:
    """One row file (checked by ``check_file``): every shard's lines in the order of ``spec.order_key`` (stable: shard,
    then line), verbatim. With ``in_order`` (every shard already sorted, the normal case) the shards are merged as
    streams; else they are read whole and sorted. When every shard's file is compressed (a steer shard, compressed
    once complete) the merged file is written compressed too (``<name>.gz``), so no plain copy of tens of GB is ever
    on disk; a failed write leaves no temporary file. Returns the rows written."""
    streams = [_keyed(spec, name, k, d) for k, d in enumerate(dirs, 1)]
    merged = heapq.merge(*streams, key=lambda t: t[:3]) if in_order else sorted((t for s in streams for t in s), key=lambda t: t[:3])
    stored = [stored_path(d / name) for d in dirs if _has(d, name)]
    target = compressed_path(out_dir / name) if stored and all(s.name.endswith(GZ_SUFFIX) for s in stored) else out_dir / name
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = temp_file_for(target)
    n = 0
    try:
        with (gzip.open(tmp, "wb", compresslevel=6) if target.name.endswith(GZ_SUFFIX) else open(tmp, "wb")) as f:
            for _, _, _, line in merged:
                f.write(line)
                n += 1
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return n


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
    in_order = {name: check_file(spec, name, dirs) for name in names}
    identical = {name: data for name in spec.copied_files if (data := check_identical(name, dirs)) is not None}
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {name: write_merged(spec, name, dirs, out_dir, in_order[name]) for name in names}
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
