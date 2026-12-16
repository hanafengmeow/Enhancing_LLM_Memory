"""Source ``starts_pool``: the pool of the forced-starts experiment (starts_choice) BEFORE the model picks, measured
by the same score as the pick (the user, 2026-12-14: the generation stage by the same metric as the choice stage). Per
paper the candidates of its first ``first`` forced starts (the answer runs: candidate 0 is the start of the most likely
first token, the greedy answer; candidate i the start of rank i + 1 among the kept first tokens) are each read and
scored like any answer (answers.score_answer), and the paper's answer is the candidate with the highest ``best_by``
(recall), the earliest candidate where several have it: "best of k". The choice is made with the true authors, so
this is what the pool holds for a perfect picker of one answer, never a method: an upper bound of the list question's
Recall over the same starts, up to the text cleaning the options get (below). One answer a paper (orders 1).

The candidates are the answer runs' texts as generated. The list question's options are made from the same candidates
after a judge kept the author lists among them (starts_choice's judge and lists steps); a candidate the judge dropped
(a sentence, a refusal) is read here like any answer and scores no true author, so it is the best of a paper only
where no candidate names one.

How far the bound goes (README.md, "The pool before the pick"; the numbers were measured by the code review of 8036c9f3,
2026-12-14):
- up to the text cleaning: the pool scores a candidate's raw text, an option is a cleaned candidate (the lists step:
  a candidate with text beside its names enters as the names the judge read out of it; invisible characters and an
  "and" at the start of an item are taken out), so an option can score above every raw candidate. Qwen3-32B, all 32
  starts: 3 papers where an option beats the pool's best, mean Recall gap 0.00012; Qwen2.5-72B, first 8 starts: none;
- on Recall only: picking by Recall can lower M (one true name alone, Recall 1/4 of four true authors, is picked
  before 2 true names among 8 made-up ones, Recall 2/12), so the M, H, precision and coverage of a pool run are those
  of the best-Recall answer and are not bounds;
- the baseline of Qwen3-32B is the stored Step 1 greedy answer (baseline kind ``inputs``), whose text differs from
  candidate 0's in 4,109 of 9,108 papers, so a paper's pool can score below its baseline (first 8 starts: 62 papers
  below), and ``best_is_greedy`` counts candidate 0, not the baseline.

The section of the experiment file (KEYS, every key required): the paper table's keys (``folder``: starts_choice,
``inputs``: its input files in the order the answer runs read them), ``answer_tag`` and ``shards`` (the answer runs
<date>_<model>_<answer_tag>-s<i>of<shards>), ``first`` (k: the first k candidates of each paper's pool) and
``best_by`` (the measure the best candidate has the most of: recall). ``load`` returns what sources/starts_lists.py
documents; ``answer_runs``: the runs read, so the baseline (candidate 0 of the same runs, or the stored greedy answer
of Qwen3-32B) is checked against them; ``settings["pool"]``: counts over the papers (POOL_COUNTS).

Refused (ConfigError for the section; UpstreamError): what starts_choice.answer.results.load_shards refuses (a shard
missing or incomplete (of two complete runs of a shard the earlier is read), shards with other settings, a paper without its whole pool); runs of the ordinary pool,
of another model or of other input files (sha256); ``first`` above the pool's size.
"""

from __future__ import annotations

from shared_core.common.config import ConfigError
from shared_core.common.runs import UpstreamError
from starts_choice.answer.results import STARTS, load_shards

from ...common.experiment import reading
from ...common.paper_table import TABLE_KEYS, check_table_keys, load_paper_table
from ..answers import NO_READER, Answer, score_answer

KIND = "starts_pool"
KEYS = (*TABLE_KEYS, "answer_tag", "shards", "first", "best_by")
FINAL_ANSWER = NO_READER
BEST_BY = ("recall",)                              # the measures a pool's best answer may be chosen by
COLUMNS = ("text", "finish_reason")                # what a candidate keeps while the runs are read
READING = ("the candidate with the highest {best_by} among the paper's first {first} forced starts, chosen with the true "
           "authors (the earliest where several have it): an upper bound, not a method")
POOL_COUNTS = {
    "papers": "papers read",
    "candidates": "candidates scored (papers x first)",
    "best_is_greedy": "papers whose best candidate is candidate 0, the greedy start (no later start has a higher value)",
    "best_is_later": "papers whose best candidate is a later start",
}


def check_section(spec: dict, where: str) -> None:
    check_table_keys(spec, where)
    if not isinstance(spec["answer_tag"], str) or not spec["answer_tag"].strip():
        raise ConfigError(f"{where}: answer_tag must be non-empty text")
    for key in ("shards", "first"):
        if type(spec[key]) is not int or spec[key] < 1:
            raise ConfigError(f"{where}: {key} must be a whole number, at least 1")
    if spec["best_by"] not in BEST_BY:
        raise ConfigError(f"{where}: best_by is one of {BEST_BY}")


def best_candidate(authors: list[str], candidates: list[dict], best_by: str) -> int:
    """The place of the candidate with the highest ``best_by`` against ``authors`` (the earliest where several have it).

    Worked example (true authors Ann Lee, Bo Park; best_by recall): candidates "Zed Nobody" (recall 0), "Ann Lee; Zed
    Nobody" (1/3), "Ann Lee" (1/2), "Ann Lee; Cy Di" cut at the token limit (the cut name is dropped: 1/2) -> 2, the
    first of the two with 1/2."""
    values = [score_answer(authors, c["text"], c["finish_reason"])[best_by] for c in candidates]
    return max(range(len(values)), key=lambda i: (values[i], -i))


def load(spec: dict, model: str) -> dict:
    table = load_paper_table(spec["folder"], spec["inputs"])
    papers, k = table["papers"], spec["first"]
    ids = [p["paper_id"] for p in papers]
    with reading(spec["folder"]):
        shards = load_shards(spec["answer_tag"], spec["shards"], model, ids, columns=COLUMNS, first=k)
    s = shards["settings"]
    if s.get("pool") != STARTS:
        raise UpstreamError(f"the answer runs tagged {spec['answer_tag']} hold the {s.get('pool')} pool, the {STARTS} pool is read here")
    if s.get("model") != model:
        raise UpstreamError(f"the answer runs tagged {spec['answer_tag']} were made with {s.get('model')!r}, this run names {model!r}")
    if s.get("papers_sha256") != table["sha256"]:
        raise UpstreamError(f"the answer runs read input files with the sha256 {[x[:8] for x in s.get('papers_sha256') or []]}, "
                            f"the input files read here have {[x[:8] for x in table['sha256']]}")
    if k > s["n_candidates"]:
        raise UpstreamError(f"first is {k}; the answer runs tagged {spec['answer_tag']} hold {s['n_candidates']} candidates a paper")
    answers, later = {}, 0
    for p in papers:
        pool = shards["candidates"][p["paper_id"]][:k]
        best = best_candidate(p["authors"], pool, spec["best_by"])
        later += best > 0
        answers[p["paper_id"]] = [Answer(pool[best]["text"], pool[best]["finish_reason"])]
    counts = {"papers": len(papers), "candidates": len(papers) * k, "best_is_greedy": len(papers) - later, "best_is_later": later}
    return {"kind": KIND, "folder": spec["folder"], "papers": papers, "read_ids": ids, "answers": answers, "orders": dict.fromkeys(ids, 1),
            "settings": {"answer_runs": shards["runs"], "first": k, "best_by": spec["best_by"], "n_candidates": s["n_candidates"],
                         "reading": READING.format(best_by=spec["best_by"], first=k), "pool": counts},
            "upstream_runs": list(shards["runs"]), "inputs": table["inputs"], "papers_sha256": table["sha256"],
            "answer_runs": shards["runs"], "readers": {}, "partial": None}
