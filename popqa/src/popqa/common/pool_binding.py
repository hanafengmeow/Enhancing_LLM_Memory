"""The pool a step binds (design 8; the recognize step, and the select step's frequency control): the merge run of the exact reference the pools table names, never "the
newest run that looks right". Before anything runs, it must be complete, of the run's model, built (merge -> its one
judge run -> that judge's answer run, every shard) from the same input files as this step reads (the answer runs'
recorded inputs manifest equals popqa/data/inputs/manifest.csv), and of the K the table says: the merge run's
``first_candidates``, or, without the key (or "all"), the answer run's ``n_candidates``. Anything else is refused
(UpstreamError). The binding returns the chain (answer shards, judge, merge) for the run card. Without a model or K
(the select step's frequency control binds a merge run by its reference alone) they are read from the chain."""

from __future__ import annotations

from pathlib import Path

from shared_core.common.runs import COMPLETE, UpstreamError, read_run_card, resolve_run, run_ref

from ..merge.results import load_options
from .answer_run import inputs_dir
from .questions import MANIFEST
from .upstream import shard_runs

ALL = "all"


def _card(run: Path, ref: str) -> dict:
    card = read_run_card(run)
    if card is None:
        raise UpstreamError(f"{ref}: no such run (fetch it, or check the pools table)")
    if card.get("status") != COMPLETE:
        raise UpstreamError(f"{ref}: not complete")
    return card


def bind_pool(ref: str, model: str | None, k: int | None) -> dict:
    """``{"run" (the merge run folder), "model", "k", "upstream" (answer shard refs, judge ref, ref), "options" ({text
    id: merge row})}`` of the pool ``ref`` (module docstring); ``model`` / ``k`` None: the chain's, not checked."""
    run = resolve_run(ref)
    s = _card(run, ref)["settings"]
    model = s.get("model") if model is None else model
    if s.get("model") != model:
        raise UpstreamError(f"{ref} is a run of {s.get('model')!r}, not {model!r}")
    judges = (read_run_card(run) or {}).get("upstream_runs") or []
    if len(judges) != 1 or not judges[0].startswith("judge/"):
        raise UpstreamError(f"{ref}: upstream runs {judges}, expected one judge run")
    js = _card(resolve_run(judges[0]), judges[0])["settings"]
    if js.get("source_step") != "answer" or js.get("model") != model:
        raise UpstreamError(f"{judges[0]} judged {js.get('source_step')} of {js.get('model')!r}, not an answer run of {model!r}")
    answers = shard_runs("answer", model, js["source_tag"], js["source_shards"])
    manifest = (inputs_dir() / MANIFEST).read_text(encoding="utf-8")
    n_candidates = set()
    for a in answers:
        a_s = read_run_card(a)["settings"]
        if a_s.get("model") != model or a_s.get("inputs_manifest") != manifest:
            raise UpstreamError(f"the answer run {a.name} behind {ref} was not run by {model!r} on these input files")
        n_candidates.add(a_s.get("n_candidates"))
    if len(n_candidates) != 1:
        raise UpstreamError(f"the answer shards behind {ref} differ in n_candidates: {sorted(map(str, n_candidates))}")
    first = s.get("first_candidates", ALL)
    pool_k = n_candidates.pop() if first in (None, ALL) else first
    if k is not None and pool_k != k:
        raise UpstreamError(f"{ref} is a pool of the first {pool_k} candidates, not {k}")
    return {"run": run, "model": model, "k": pool_k, "upstream": [*(run_ref(a) for a in answers), judges[0], ref],
            "options": load_options(run)}
