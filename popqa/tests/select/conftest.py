"""Fixtures of the select tests: a hand-written recognize run (``fake_recognize``), its pools and score rows as the
recognize step's results.py names them, so select's policy is tested on chosen scores, ties and window replies without
a model. Every column the step writes is present (filled with None unless a test sets it), and the merge run it names
is written too (answer, judge and merge cards, the options as given), so the run reads as a real one through
recognize.results.load_scores, which re-binds that merge run and compares the pools."""

import json

import pytest

from shared_core.common.runs import COMPLETE, run_ref, write_run_card

from popqa.common.normal import normal_form

from ..recognize.conftest import POOLS, merge_row, write_chain   # noqa: F401  (write_chain: a fixture)

POOL = POOLS[8]


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def fake_recognize(inputs, data_root, write_chain):
    """``make(method, options, scores=None, windows=None, limit=5, tag=None)``: a complete recognize run over
    ``popqa_texts(limit)``, text i holding ``options[i]`` (texts), A rows with ``scores[i]`` (one score per option),
    B rows from ``windows[i]`` (``(status, picked places)`` per window, the members those of grouping.schedule as the
    recognize step plans them, so the run passes load_scores' plan check); returns its reference (no shards)."""

    from popqa.common.pool_candidates import popqa_texts                 # imported here: a missing step fails its tests,
    from popqa.recognize.results import POOLS_FILE, ROW_COLUMNS, ROWS_FILE, STEP   # not the whole collection

    def make(method, options, scores=None, windows=None, limit=5, tag=None, group_size=8):
        texts = popqa_texts(limit)
        assert len(options) == len(texts)
        k = 8
        write_chain(k, [merge_row(t["text_id"], list(o)) for t, o in zip(texts, options)])
        tag = tag or f"{method}-k{k}-v1" + (f"-smoke{limit}" if limit else "")
        d = data_root / "data" / "runs" / STEP / f"2026-12-16_qwen3-32b_{tag}"
        d.mkdir(parents=True)
        pools = [{"text_id": t["text_id"], "qids": t["qids"], "question": t["question"],
                  "options": [{"option": i, "text": o, "normal": normal_form(o)} for i, o in enumerate(opts)]}
                 for t, opts in zip(texts, options)]
        _jsonl(d / POOLS_FILE, pools)
        blank = {c: None for c in ROW_COLUMNS[method]}
        rows = []
        for t, opts, i in zip(texts, options, range(len(texts))):
            if method == "binary":
                rows += [{**blank, "question_id": t["text_id"], "candidate_id": j, "text": o, "score": scores[i][j],
                          "batch_index": 0} for j, o in enumerate(opts)]
            else:
                from shared_core.recognition.grouping import schedule
                plan = schedule(len(opts), group_size, 42, t["text_id"], k)
                assert len(windows[i]) == len(plan)
                rows += [{**blank, "question_id": t["text_id"], "window": w, "members": list(m),
                          "shown": [opts[p] for p in m], "status": st, "picked": [list(m).index(p) for p in places],
                          "batch_index": 0} for w, (m, (st, places)) in enumerate(zip(plan, windows[i]))]
        _jsonl(d / ROWS_FILE[method], rows)
        settings = {"model": "qwen3-32b", "method": method, "k": k, "pool": POOL, "limit": limit, "shard": None}
        if method == "comparative":
            settings.update(group_size=group_size, seed=42, reply_format="single", empty_reply="NO_MATCH")
        write_run_card(d, status=COMPLETE, settings=settings, upstream_runs=[POOL],
                       written={STEP: len(rows)})
        return run_ref(d)
    return make
