"""What the recognize tests share: a people run and its lists run written by hand on the six made-up papers (no model,
no judge), and the experiment files a test writes (YAML, so the pools table keeps its whole-number K keys).

The pool POOL is the worked example: per paper the people options (one name spelling an option, numbered from 1 in
this order). p4 has no spelling: the people run writes no row for it (sparse) and counts it in
options_per_paper.papers_by_number["0"], and its lists run holds no option for it. p3 has 10 spellings (more than a
group of 8, not a multiple of 8); p5 one; p1 keeps "Ann Lee" and "A. Lee" apart (two spellings, two candidates). p1's
true authors "Cy Diaz" and "Di Evans" are in no pool: a row or prompt that holds them read the gold answer."""

from collections import Counter

import pytest
import yaml

POOL = {
    "p1": ["Ann Lee", "A. Lee", "Bo Park", "Quin Wrong"],
    "p2": ["Max Other", "Eve Stone"],
    "p3": ["Flo Ward", "Gus Hill", "Ned Stray", "Al Ames", "Bea Burr", "Cal Cole", "Dot Dunn", "Ed Eng", "Fay Fox",
           "Gil Gray"],
    "p5": ["Ivy Chen"],
    "p6": ["Lou Reed", "Kay Moss", "Flo Ward"],
}
IDS = ["p1", "p2", "p3", "p4", "p5", "p6"]          # the papers of the input file, in its order (tests/conftest.PAPERS)
GOLD_ONLY = ("Cy Diaz", "Di Evans")                  # p1's true authors that no pool holds

COMMON = dict(description="test", step="recognize", version="v1", papers=["papers_tune.jsonl"], batch_size=3)
BINARY = dict(COMMON, method="binary", prompt="recognize_binary_v1.txt", labels={"yes": "Yes", "no": "No"}, top_k=5)
COMPARATIVE = dict(COMMON, method="comparative", prompt="recognize_comparative_v1.txt", group_size=8, seed=42,
                   reply_format="multi", empty_reply="NO_MATCH", reply_margin_tokens=16)
METHODS = {"binary": BINARY, "comparative": COMPARATIVE}


def option_rows(pool: dict) -> list[dict]:
    """The rows of a people run's options.jsonl for ``pool`` ({paper: [spellings]}), in the order of IDS then any other
    paper of ``pool``: the columns of people.results.OPTION_COLUMNS."""
    order = [*(p for p in IDS if p in pool), *(p for p in pool if p not in IDS)]
    return [{"paper_id": pid, "option": i, "text": t, "names": [t], "spelling": i - 1, "person": i - 1, "candidates": 1,
             "lists": [1]} for pid in order for i, t in enumerate(pool[pid], 1)]


@pytest.fixture
def pool_run(data_root, input_rows, write_rows):
    """``make(pool=POOL, lists_pool=None, zero=None, model="qwen3-32b", tag="pp", status="complete", lists_status=
    "complete", sha256=None, n_papers=6, first_candidates=8, answer_n=(32, 32), answer_status="complete")``: the input
    file papers_tune.jsonl of the six made-up papers, the chain behind a people run written by hand with the run cards
    the recognize step reads: two answer shard runs (``answer_n``: each one's n_candidates), a judge run, a lists run
    of ``lists_pool`` (default ``pool``: one option a paper holding its spellings; ``first_candidates``: its setting,
    None: the key absent, as in the runs of 2026-12-01) and a people run of ``pool`` bound to it (model, n_papers,
    inputs, written counts, options_per_paper.papers_by_number; ``zero``: the count of papers with no option the people
    card records instead of the true one; ``sha256``: the input's sha256 the people card records instead of the
    file's). Returns the people run's folder."""
    from shared_core.common.files import compress_jsonl, write_jsonl
    from shared_core.common.runs import file_entry, new_run_dir, run_ref, write_run_card

    def make(pool=None, lists_pool=None, zero=None, model="qwen3-32b", tag="pp", status="complete",
             lists_status="complete", sha256=None, n_papers=6, first_candidates=8, answer_n=(32, 32),
             answer_status="complete"):
        pool = POOL if pool is None else pool
        lists_pool = pool if lists_pool is None else lists_pool
        papers = write_rows(data_root / "data" / "inputs" / "papers_tune.jsonl", input_rows())
        entry = file_entry(papers)
        answers = []
        for i, n in enumerate(answer_n, 1):
            a = new_run_dir("answer", model, f"a-{tag}-s{i}of{len(answer_n)}")
            write_run_card(a, status=answer_status if i == len(answer_n) else "complete",
                           settings={"model": model, "pool": "starts", "n_candidates": n}, inputs=[entry])
            answers.append(run_ref(a))
        judge = new_run_dir("judge", model, f"j-{tag}")
        write_run_card(judge, status="complete", settings={"model": model}, upstream_runs=answers)
        lists = new_run_dir("lists", model, f"l-{tag}")
        rows = [{"paper_id": pid, "option": 1, "text": ", ".join(names), "names": list(names), "people": list(range(len(names))),
                 "members": [0], "shown": 0, "repeats_removed": 0, "flags": []} for pid, names in lists_pool.items() if names]
        compress_jsonl(write_jsonl(lists / "options.jsonl", rows))
        write_run_card(lists, status=lists_status, settings={"model": model, "n_papers": n_papers, "answer_runs": answers,
                                 "judge_run": run_ref(judge),
                                 **({} if first_candidates is None else {"first_candidates": first_candidates})},
                       inputs=[entry], upstream_runs=[*answers, run_ref(judge)], written={"papers": n_papers, "options": len(rows),
                                                "papers_with_options": len({r["paper_id"] for r in rows})})
        people = new_run_dir("people", model, tag)
        options = option_rows(pool)
        compress_jsonl(write_jsonl(people / "options.jsonl", options))
        shown = [len(pool.get(pid, [])) for pid in IDS]
        by_number = {str(k): v for k, v in sorted(Counter(shown).items())}
        if zero is not None:
            by_number["0"] = zero
        write_run_card(people, status=status,
                       settings={"model": model, "lists_tag": f"l-{tag}", "lists_run": run_ref(lists), "show": "all",
                                 "rank_by": None, "n_papers": n_papers},
                       inputs=[entry if sha256 is None else {**entry, "sha256": sha256}], upstream_runs=[run_ref(lists)],
                       written={"papers": n_papers, "options": len(options),
                                "papers_with_options": len({r["paper_id"] for r in options}),
                                "papers_without_spellings": sum(n == 0 for n in shown)},
                       options_per_paper={"min": min(shown), "max": max(shown), "papers_by_number": by_number})
        return people
    return make


@pytest.fixture
def example():
    """The worked example's constants (a test file cannot import this conftest by name): POOL, IDS, GOLD_ONLY, BINARY,
    COMPARATIVE."""
    import copy
    from types import SimpleNamespace
    return SimpleNamespace(POOL=copy.deepcopy(POOL), IDS=list(IDS), GOLD_ONLY=GOLD_ONLY, BINARY=copy.deepcopy(BINARY),
                           COMPARATIVE=copy.deepcopy(COMPARATIVE))


@pytest.fixture
def recognize_exp(tmp_path):
    """``write(kind, pools=None, name=None, drop=(), **change)``: a recognize experiment file of the method ``kind`` (BINARY or
    COMPARATIVE with ``change``, without the keys of ``drop``; ``pools`` the pools table, a placeholder by default),
    written as YAML; its path."""
    def write(kind, pools=None, name=None, drop=(), **change):
        exp = {**METHODS[kind], "pools": {"qwen3-32b": {8: "people/2026-12-09_qwen3-32b_starts-first8-v3c"}}
               if pools is None else pools,
               **change}
        f = tmp_path / "exp" / (name or f"recognize_{kind}_t.yaml")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(yaml.safe_dump({k: v for k, v in exp.items() if k not in drop}, sort_keys=False), encoding="utf-8")
        return f
    return write


@pytest.fixture
def bound_exp(pool_run, recognize_exp):
    """``make(method, k=8, model="qwen3-32b", run_kwargs=None, **change)``: a people run (``pool_run(**run_kwargs)``) and
    an experiment file whose pools table maps ``model`` and ``k`` to it; ``(experiment file, people run folder)``."""
    from shared_core.common.runs import run_ref

    def make(method, k=8, model="qwen3-32b", run_kwargs=None, **change):
        people = pool_run(**(run_kwargs or {}))
        return recognize_exp(method, pools={model: {k: run_ref(people)}}, **change), people
    return make
