"""The baseline of a score run: the same model's own greedy answer to the open question, read and scored by the same
steps as the method's answers (the user, 2026-12-14). Named in the experiment file's ``baseline`` section by its kind
(KINDS; every key of the kind required):

    inputs         the greedy answer the source's papers carry (``greedy_text``, ``greedy_finish``): starts_choice's
                   input files store Step 1's answer of Qwen3-32B. Refused for any other model
    answer_runs    candidate 0 of the model's forced-starts answer runs (``answer_tag``, ``shards``): the start of
                   rank 1 continued greedily is the model's greedy answer (starts_choice.answer.results.load_greedy,
                   which reads the runs as a stream and keeps candidate 0's text alone). Refused for the model whose
                   greedy answer the input files store, for runs of other input files (sha256), and for other runs
                   than the ones the source's options were made from, when the source knows them
    same_run       the unpushed answer of the source's own answers run, handed over by the source (``baseline_answers``:
                   the steering sources bipo_answers and caa_answers). In this project a pushed and an unpushed answer
                   are compared within one job at the same batch size: batching alone changes the text of 45.5% of
                   greedy answers (CAA's test run: its unpushed text is Step 1's stored greedy text for 2,000 of 3,829
                   papers). The one kind of a source that has its own baseline, and refused for every other source

Which kind fits which source and model is checked once, when the experiment file is loaded (``check_section``, called
by pipeline.load_score_experiment, the one way to ``load_baseline``): no run scores a steering source against another
job's answer, or another source against a run it has no unpushed answer of.
"""

from __future__ import annotations

from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError
from starts_choice.answer.results import has_stored_greedy, load_greedy

from ..common.experiment import reading

INPUTS, ANSWER_RUNS, SAME_RUN = "inputs", "answer_runs", "same_run"
KINDS = {INPUTS: (), ANSWER_RUNS: ("answer_tag", "shards"), SAME_RUN: ()}          # kind -> its keys beside ``kind``


def check_section(spec: dict, model: str, where: str, own_baseline: bool) -> None:
    """Refuse (ConfigError) a baseline section whose kind does not fit the source or the model, or whose values do not
    fit; the keys are checked by the caller. ``own_baseline``: the source hands over the unpushed answers of its own
    run (sources.has_own_baseline): its baseline is SAME_RUN, which no other source may name."""
    if own_baseline != (spec["kind"] == SAME_RUN):
        raise ConfigError(f"{where}: " + (f"the source's answers run holds its own unpushed answers: its baseline kind is {SAME_RUN} "
                                          "(a pushed and an unpushed answer are compared within one job)" if own_baseline else
                                          f"{SAME_RUN} is the baseline of a source whose answers run holds an unpushed setting; "
                                          f"this source has none: its baseline kind is {INPUTS} or {ANSWER_RUNS}"))
    if spec["kind"] == SAME_RUN:
        return
    stored = has_stored_greedy(model)
    if (spec["kind"] == INPUTS) != stored:
        raise ConfigError(f"{where}: the input files {'store' if stored else 'do not store'} the greedy answer of {model}: "
                          f"its baseline kind is {INPUTS if stored else ANSWER_RUNS}")
    if spec["kind"] == ANSWER_RUNS:
        if not isinstance(spec["answer_tag"], str) or not spec["answer_tag"].strip():
            raise ConfigError(f"{where}: answer_tag must be non-empty text")
        if type(spec["shards"]) is not int or spec["shards"] < 1:
            raise ConfigError(f"{where}: shards must be a whole number, at least 1")


def load_baseline(spec: dict, model: str, source: dict) -> dict:
    """``{"answers": {paper: (text, finish_reason)} for every paper of the source's inputs, "source": where they came
    from (INPUTS, the answer runs' references, or SAME_RUN), "upstream_runs"}``. ``spec``: a baseline section that
    passed ``check_section`` for the source's kind (module docstring: the kind is fitted to the source there, not
    again here). ``source``: what a source module's ``load`` returns (its papers, folder, papers_sha256 and, when
    known, the answer runs its options were made from; ``baseline_answers`` when it has its own baseline). A source
    whose module says it has its own baseline and whose ``load`` hands none over is refused (UpstreamError)."""
    if spec["kind"] == SAME_RUN:
        own = source.get("baseline_answers")
        if own is None:
            raise UpstreamError(f"the baseline kind {SAME_RUN} does not fit the source {source.get('kind')}: {SAME_RUN} is the "
                                "baseline of a source that hands over its own unpushed answers (baseline_answers), and this "
                                "one handed over none")
        return {"answers": dict(own), "source": SAME_RUN, "upstream_runs": []}
    papers = source["papers"]
    if spec["kind"] == INPUTS:
        return {"answers": {p["paper_id"]: (p["greedy_text"], p["greedy_finish"]) for p in papers}, "source": INPUTS, "upstream_runs": []}
    with reading(source["folder"]):
        got = load_greedy(spec["answer_tag"], spec["shards"], model, [p["paper_id"] for p in papers])
    if got["settings"].get("papers_sha256") != source["papers_sha256"]:
        theirs = got["settings"].get("papers_sha256") or []
        raise UpstreamError(f"the answer runs read input files with the sha256 {[x[:8] for x in theirs]}, the input files read "
                            f"here have {[x[:8] for x in source['papers_sha256']]}")
    if source.get("answer_runs") is not None and got["runs"] != source["answer_runs"]:
        raise UpstreamError(f"the source's options were made from the answer runs {source['answer_runs'][:2]}..., the complete "
                            f"answer runs tagged {spec['answer_tag']} are {got['runs'][:2]}...")
    return {"answers": {pid: (g["text"], g["finish_reason"]) for pid, g in got["greedy"].items()}, "source": got["runs"],
            "upstream_runs": got["runs"]}
