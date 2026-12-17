"""A people run bound as a candidate pool (docs/discussions/codex/design/2026-12-16_name_selection_ab.md, section 8),
shared by the recognize step and the select step's frequency control: the run is named by its reference
(``people/<run id>``), never found by its tag or date, and checked before anything is read from it.

A people run is sparse: a paper with no spelling has no row in its options.jsonl and is counted in run.json's
``options_per_paper.papers_by_number["0"]``. A paper of the input files absent from the options is an empty pool only
when that count equals the number of absent papers and the bound lists run (the people run's ``lists_run``) holds no
option for it; a missing row is never read as an empty pool by itself.

The pool's K (``pool_k``) is the forced starts it was built from: the lists run's ``first_candidates``, or, for
"all" or without the key (lists/2026-12-01_qwen3-32b_starts-all-v3 predates it; lists.results reads its absence as
"all"), the ``n_candidates`` of the answer runs that lists run read. A pool bound for a K (the pools table's) must be
of that K.
"""

from __future__ import annotations

from pathlib import Path

from shared_core.common.files import sha256_file
from shared_core.common.runs import UpstreamError, read_run_card, resolve_run, run_ref

from ..answer import results as answer_results
from ..lists import results as lists_results
from ..people import results as people_results
from .upstream import check_options_run


ALL = "all"


def pool_k(lists_card: dict) -> int:
    """K of the pool a lists run built (module docstring), from its run.json. UpstreamError for a first_candidates that
    is no whole number or "all", or, when the answer runs decide, none named, one not complete, or answer runs that
    differ in n_candidates."""
    s = lists_card["settings"]
    first = s.get("first_candidates", ALL)
    if first != ALL:
        if not isinstance(first, int) or isinstance(first, bool) or first < 1:
            raise UpstreamError(f"{lists_card.get('run_id')}: first_candidates {first!r} is no K")
        return first
    runs = s.get("answer_runs") or []
    if not runs:
        raise UpstreamError(f"{lists_card.get('run_id')}: every candidate of its answer runs, but it names none")
    counts = {read_run_card(answer_results.complete_run_dir(r))["settings"].get("n_candidates") for r in runs}
    if len(counts) != 1 or not isinstance(next(iter(counts)), int):
        raise UpstreamError(f"{lists_card.get('run_id')}: its answer runs differ in n_candidates {sorted(map(str, counts))}")
    return counts.pop()


def bind_people_pool(ref: str, model: str, papers_files: list[str | Path], paper_ids: list[str],
                     k: int | None = None) -> dict:
    """The pool of the complete people run ``ref`` for the papers ``paper_ids`` of the input files ``papers_files``:
    ``{"people_run", "lists_run", "k" (pool_k), "chain" ({people, lists, judge, answer: [runs]}: the runs behind the
    pool, design 8), "card" (the people run's run.json), "options" ({paper: option rows in the order of their
    numbers}), "empty" (the papers of ``paper_ids`` whose empty pool is confirmed, in their order)}``. ``k``: the K
    the pool is bound for (a pools table's); the pool must be of it. Without ``k`` nothing is compared and the
    caller reads the pool's own K from ``"k"``.

    Refused (UpstreamError): a reference that is not a complete people run; a run of another model; a run of other input
    files (sha256), another number of papers or a paper not in the input files (common.upstream.check_options_run);
    a lists run that is not complete or of another model; a pool of another K than ``k``; absent papers whose number
    differs from ``papers_by_number["0"]``, or that hold an option in the lists run."""
    people = people_results.load_options(ref)
    people_ref = run_ref(resolve_run(ref))
    card = people["card"]
    theirs = card["settings"].get("model")
    if theirs != model:
        raise UpstreamError(f"{people_ref}: a people run of the model {theirs}, not of {model}")
    check_options_run(people, people_ref, list(paper_ids), [sha256_file(f) for f in papers_files])
    lists_ref = card["settings"].get("lists_run")
    lists = lists_results.load_options(lists_ref, columns=("paper_id", "option"))
    if lists["card"]["settings"].get("model") != model:
        raise UpstreamError(f"{lists_ref}: the lists run of {people_ref} is of the model "
                            f"{lists['card']['settings'].get('model')}, not of {model}")
    own_k = pool_k(lists["card"])
    if k is not None and own_k != k:
        raise UpstreamError(f"{people_ref} is a pool of the first {own_k} candidates (its lists run {lists_ref}), not {k}")
    absent = [pid for pid in paper_ids if pid not in people["options"]]
    counted = ((card.get("options_per_paper") or {}).get("papers_by_number") or {}).get("0", 0)
    if len(absent) != counted:
        raise UpstreamError(f"{people_ref}: {len(absent)} papers have no option ({absent[:5]}), but its run.json counts "
                            f"{counted} in options_per_paper.papers_by_number['0']: a missing row is not an empty pool")
    listed = [pid for pid in absent if lists["options"].get(pid)]
    if listed:
        raise UpstreamError(f"{people_ref}: papers {listed[:5]} have no option here but options in its lists run "
                            f"{lists_ref}: their empty pool is not confirmed")
    lists_ref = run_ref(resolve_run(lists_ref))
    ls = lists["card"]["settings"]
    chain = {"people": people_ref, "lists": lists_ref, "judge": ls.get("judge_run"), "answer": list(ls.get("answer_runs") or [])}
    return {"people_run": people_ref, "lists_run": lists_ref, "k": own_k, "chain": chain, "card": card,
            "options": people["options"], "empty": absent}
