"""The model's own greedy answer of every paper, the baseline the evaluate and the select steps compare with: the input
files' stored answer for the model whose answers they hold (answer.model_profile.INPUTS_MODEL, Qwen3-32B), candidate 0
of the model's starts answer runs (the runs a lists run read) for any other model. Moved here unchanged from
evaluate/pipeline.py when the select step needed it too (code.md: reuse, never copy)."""

from __future__ import annotations

from shared_core.common.runs import UpstreamError

from ..answer.results import has_stored_greedy, load_greedy

FROM_INPUTS = "inputs"                                # settings.greedy_source of the model whose greedy answer the inputs store


def greedy_baseline(model: str, lists_card: dict, papers: list[dict], papers_sha256: list[str]) -> tuple[list[dict], str | list[str]]:
    """``(the papers with the greedy answer compared with, where it came from)``. For the model whose greedy answer the
    input files store (answer.results.has_stored_greedy) the papers are returned as read and the source is
    FROM_INPUTS. For any other model, each paper's ``greedy_text`` and ``greedy_finish`` become the text and finish
    reason of candidate 0 of the model's own starts answer runs, the ones the lists run read (its settings: answer_tag,
    shards, answer_runs), and the source is those runs' references. Refused (UpstreamError) before anything is written:
    answer runs that do not fit (answer.results.load_greedy), other runs than the lists run read (a run of the tag made
    later), runs of other input files (their sha256)."""
    if has_stored_greedy(model):
        return papers, FROM_INPUTS
    s = lists_card["settings"]
    got = load_greedy(s["answer_tag"], s["shards"], model, [p["paper_id"] for p in papers])
    if got["runs"] != s["answer_runs"]:
        raise UpstreamError(f"the lists run read the answer runs {s['answer_runs'][:2]}..., the complete answer runs tagged "
                            f"{s['answer_tag']} are now {got['runs'][:2]}...")
    if got["settings"].get("papers_sha256") != papers_sha256:
        theirs = got["settings"].get("papers_sha256") or []
        raise UpstreamError(f"the answer runs read input files with the sha256 {[x[:8] for x in theirs]}, the input files read "
                            f"here have {[x[:8] for x in papers_sha256]}")
    g = got["greedy"]
    return ([{**p, "greedy_text": g[p["paper_id"]]["text"], "greedy_finish": g[p["paper_id"]]["finish_reason"]} for p in papers],
            got["runs"])
