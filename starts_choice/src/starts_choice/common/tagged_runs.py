"""The shards of a step's runs: a run split into shards is ``n`` complete runs tagged ``<tag>-s<i>of<n>``, found by
their tag whatever the date in the run folder's name (shared_core.common.tagged_runs: runs_of_tag, run_of_tag, which
the steps' results modules call for the one run a later step reads: the judge run, the lists run). Used by the answer
and choose steps' shards (answer.results.shard_runs, choose.results.shard_runs)."""

from __future__ import annotations

from pathlib import Path

from shared_core.common.runs import UpstreamError, run_ref
from shared_core.common.tagged_runs import runs_of_tag


def shard_tag(tag: str, shard: tuple[int, int] | None) -> str:
    """The run tag of shard i of n, ``<tag>-s<i>of<n>``; the tag itself without a shard. Not
    shared_core.common.shards.shard_tag: that one gives ``<tag>.shard<i>of<n>``, the name of a part of a run that must be
    merged (upstream.check_upstream refuses it); a shard here is a complete run of its own that nothing merges."""
    return tag if shard is None else f"{tag}-s{shard[0]}of{shard[1]}"


def shard_runs(step: str, tag: str, n_shards: int, model: str, only: list[int] | None = None) -> tuple[list[Path], list[str]]:
    """``(the one complete run of each shard, the references of the incomplete runs beside them)`` for the runs of
    ``step`` tagged ``<tag>-s<i>of<n_shards>`` (``n_shards`` 1: the unsharded run ``<tag>``) of ``model``, whatever
    their dates. ``only``: the shard numbers to find, in that order, instead of all of 1..n_shards (a reader that
    names the shards it reads; the others are not looked at); numbers twice or outside 1..n_shards are refused
    (ValueError). UpstreamError when a shard has no run, no complete run, or two complete runs. A run tagged with
    another total (``<tag>-s3of455``: a smoke test) or a longer tag (``<tag>-p2-s3of45``) is never one of these."""
    numbers = list(range(1, n_shards + 1)) if only is None else list(only)
    if len(set(numbers)) != len(numbers) or not numbers or any(type(i) is not int or not 1 <= i <= n_shards for i in numbers):
        raise ValueError(f"the shards to read must be different numbers of 1..{n_shards}, at least one: {numbers}")
    found, ignored = [], []
    for i in numbers:
        want = shard_tag(tag, None if n_shards == 1 else (i, n_shards))
        done, other = runs_of_tag(step, model, want)
        if not done and not other:
            raise UpstreamError(f"shard {i} of {n_shards} is missing: no run tagged {want} under {step}/")
        if not done:
            raise UpstreamError(f"shard {i} of {n_shards} is incomplete: {', '.join(run_ref(p) for p in other)}")
        if len(done) > 1:
            raise UpstreamError(f"shard {i} of {n_shards} is present twice: {', '.join(run_ref(p) for p in done)}")
        found.append(done[0])
        ignored += [run_ref(p) for p in other]
    return found, ignored
