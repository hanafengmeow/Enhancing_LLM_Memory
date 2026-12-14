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
"""

from __future__ import annotations

from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError
from starts_choice.answer.results import has_stored_greedy, load_greedy

from ..common.experiment import reading

INPUTS, ANSWER_RUNS = "inputs", "answer_runs"
KINDS = {INPUTS: (), ANSWER_RUNS: ("answer_tag", "shards")}          # kind -> its keys beside ``kind``


def check_section(spec: dict, model: str, where: str) -> None:
    """Refuse (ConfigError) a baseline section whose kind does not fit the model, or whose values do not fit; the keys
    are checked by the caller."""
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
    from (INPUTS, or the answer runs' references), "upstream_runs"}``. ``source``: what a source module's ``load``
    returns (its papers, folder, papers_sha256 and, when known, the answer runs its options were made from)."""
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
