"""The questions and the pools of the recognize and select steps (design 2.4, 4, 8).

popqa_texts   PopQA's own file only (14,267 qids, 13,068 distinct question texts; LongTailQA's rows are not asked here),
              each distinct text once, keyed by its text id (the qid of its first PopQA question), with every PopQA qid
              that has it; method views only, so no gold answer reaches the GPU. ``limit``: that many texts taken in
              turn from every relation (answer_run.smoke_texts); ``shard``: texts K, K+N, ... of that list.
pool_rows     each text's merge row turned into its pool: ``{"text_id", "qids", "question", "options": [{"option",
              "text", "normal"}]}``. A text with no merge row is refused (a missing row is never read as an empty
              pool); an explicit empty ``options`` list is an empty pool; options must be numbered 0, 1, ... in order,
              as merge writes them, so an option's number is also its place in the pool.
to_questions  the pools as the core's Question records (candidate id = option number, place = its index).
"""

from __future__ import annotations

from shared_core.common.runs import UpstreamError, default_tag
from shared_core.common.shards import take_shard
from shared_core.recognition.schema import Candidate, Question

from .answer_run import inputs_dir, smoke_texts
from .questions import POPQA, load_questions, method_view, texts

OPTION_FIELDS = ("option", "text", "normal")      # what a pool keeps of a merge option (candidates, spellings: not shown)


def popqa_texts(limit: int | None, shard: tuple[int, int] | None = None) -> list[dict]:
    """The distinct PopQA question texts a run answers (module docstring)."""
    questions = [method_view(q) for q in load_questions(inputs_dir()) if q["source"] == POPQA]
    out = texts(questions)
    if limit is not None:
        default_tag(limit)                                      # refuses a limit below 1
        group = {q["qid"]: (q["source"], q["relation"]) for q in questions}
        out = smoke_texts(out, {t["text_id"]: group[t["text_id"]] for t in out}, limit)
    return take_shard(out, shard)


def pool_rows(run_texts: list[dict], merge_rows: dict[str, dict]) -> list[dict]:
    """One pool per text, in the texts' order (module docstring)."""
    out = []
    for t in run_texts:
        row = merge_rows.get(t["text_id"])
        if row is None:
            raise UpstreamError(f"text {t['text_id']} has no row in the merge run: a missing row is not an empty pool")
        options = row["options"]
        if [o["option"] for o in options] != list(range(len(options))):
            raise UpstreamError(f"text {t['text_id']}: merge options numbered {[o['option'] for o in options]}, "
                                "not 0, 1, ... in order")
        out.append({"text_id": t["text_id"], "qids": list(t["qids"]), "question": t["question"],
                    "options": [{k: o[k] for k in OPTION_FIELDS} for o in options]})
    return out


def to_questions(pools: list[dict]) -> list[Question]:
    return [Question(p["text_id"], {"question": p["question"]},
                     tuple(Candidate(p["text_id"], o["option"], o["text"], i) for i, o in enumerate(p["options"])))
            for p in pools]
