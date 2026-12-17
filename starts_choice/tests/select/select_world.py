"""The select tests' made-up world (conftest.py's fixtures and the tests import it; tests/judge/fakes.py is the
precedent): input files of three parts, a people run, the lists run it names and an answer run card written into the
test's data root, and the recognition scores of every paper as the select step's seam ``pipeline.scores_of`` returns
them (so these tests do not depend on how the recognize step stores its rows).

The world (WORLD): 6 tune papers in 4 author blocks, 1 build paper, 1 test paper. In every tune paper the true names
score 3.0 and the made-up names -2.0, and every stored greedy answer holds one made-up name (greedy H 1). So on tune the
threshold 3.0 names every true author with no made-up name, and the fit picks it (M 6, H 0; the next level -2.0 gives
the same M with H 6). The build paper's true name scores 2.0 and its made-up name 2.5: had the fit read it, the level
2.0 would add one true name for one made-up name inside the budget and win (M 7 > 6), so a fit that leaks build or
test rows gets another tau.
"""

import json

MODEL = "qwen3-32b"                       # the model whose greedy answer the input files store
OTHER = "qwen2.5-72b"                     # a model whose greedy answer comes from its own answer runs
GREEDY_TEXT = "Zed Nobody"                # every stored greedy answer: one made-up name

# paper -> (part, block, true authors, [(option number, text, score, candidates)])
WORLD = {
    "t1": ("tune", 10, ["Ann Lee"], [(1, "Ann Lee", 3.0, 5), (2, "Zed Fake", -2.0, 1)]),
    "t2": ("tune", 10, ["Bo Park"], [(1, "Bo Park", 3.0, 4), (2, "Yan Fake", -2.0, 2)]),
    "t3": ("tune", 11, ["Cy Diaz"], [(1, "Xi Fake", -2.0, 3), (2, "Cy Diaz", 3.0, 3)]),
    "t4": ("tune", 12, ["Di Evans"], [(1, "Di Evans", 3.0, 8), (2, "Wu Fake", -2.0, 1)]),
    "t5": ("tune", 13, ["Eve Stone"], [(1, "Eve Stone", 3.0, 2), (2, "Vi Fake", -2.0, 2)]),
    "t6": ("tune", 13, ["Flo Ward"], [(1, "Flo Ward", 3.0, 6), (2, "Uma Fake", -2.0, 1)]),
    "b1": ("build", 20, ["Bea True"], [(1, "Bea True", 2.0, 1), (2, "Bad Name", 2.5, 7)]),
    "s1": ("test", 30, ["Sue True"], [(1, "Sam Wrong", 2.9, 1), (2, "Sue True", 3.5, 2)]),
}
FILES = {"build": "papers_build.jsonl", "tune": "papers_tune.jsonl", "test": "papers_test.jsonl"}
SELECT = dict(description="test", step="select", tag="select-t", papers=[FILES["build"], FILES["tune"], FILES["test"]],
              policy="threshold", folds=2, fold_seed=7, h_at_most="greedy")


def input_row(pid: str, greedy: str = GREEDY_TEXT) -> dict:
    """The input row of a WORLD paper (answer.cohort.INPUT_FIELDS)."""
    part, block, gold, _ = WORLD[pid]
    return {"paper_id": pid, "title": f"Title of {pid}", "year": 2000, "field": "medicine", "citation_bin": "0-2",
            "block_id": block, "group": "known", "part": part, "question": f"Q {pid}", "greedy_text": greedy,
            "greedy_finish": "stop", "ordinary_samples": [], "gold": {"authors": gold}}


def write_inputs(root, world=None, greedy=None) -> list:
    """The three input files of ``world`` (default WORLD) under ``root``/data/inputs/; ``greedy``: {paper: greedy text}
    replacing GREEDY_TEXT. Returns their paths in the order of SELECT's papers."""
    world, greedy = world or WORLD, greedy or {}
    out = []
    for part in ("build", "tune", "test"):
        f = root / "data" / "inputs" / FILES[part]
        f.parent.mkdir(parents=True, exist_ok=True)
        rows = [input_row(pid, greedy.get(pid, GREEDY_TEXT)) for pid, v in world.items() if v[0] == part]
        f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        out.append(f)
    return out


def write_pool(model: str, k, world=None, absent=(), tag: str = "pool") -> dict:
    """A complete people run of ``model`` over ``world``'s options, the lists run it names (first_candidates ``k``: 8,
    16 or "all"; None: no first_candidates key, as lists/2026-12-01_qwen3-32b_starts-all-v3, which read every start) and the answer run that lists run read (its card: 32 candidates a paper), every run tagged ``tag``;
    papers in ``absent`` have no option row (a paper with no spelling, counted in run.json). Returns {"people": ref,
    "lists": ref, "answer": ref}."""
    from shared_core.common.config import path
    from shared_core.common.files import sha256_file
    from shared_core.common.runs import COMPLETE, new_run_dir, run_ref, write_run_card
    world = world or WORLD
    answer = new_run_dir("answer", model, f"{tag}-starts-s1of1")
    write_run_card(answer, status=COMPLETE, settings={"model": model, "pool": "starts", "n_candidates": 32},
                   written={"candidates": 0})
    lists = new_run_dir("lists", model, tag)
    write_run_card(lists, status=COMPLETE, written={"options": 0},
                   settings={"model": model, **({} if k is None else {"first_candidates": k}),
                             "answer_tag": f"{tag}-starts", "shards": 1, "answer_runs": [run_ref(answer)], "pool": "starts"})
    people = new_run_dir("people", model, tag)
    rows = [{"paper_id": pid, "option": o, "text": t, "names": [t], "spelling": o - 1, "person": o - 1, "candidates": c,
             "lists": [1]}
            for pid, (_, _, _, opts) in world.items() if pid not in absent for o, t, _, c in opts]
    (people / "options.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    files = [path("data") / "inputs" / f for f in SELECT["papers"]]
    write_run_card(people, status=COMPLETE, settings={"model": model, "lists_run": run_ref(lists), "show": "all"},
                   inputs=[{"file": str(f), "sha256": sha256_file(f)} for f in files],
                   written={"options": len(rows), "papers_with_options": len(world) - len(absent)},
                   options_per_paper={"papers_by_number": {"0": len(absent), "2": len(world) - len(absent)}})
    return {"people": run_ref(people), "lists": run_ref(lists), "answer": run_ref(answer)}


def fake_scores(pool_ref: str, model: str = MODEL, method: str = "binary", k: int = 8, world=None, votes=None,
                change=None, absent=()) -> dict:
    """What ``pipeline.scores_of`` returns for a recognize run over ``world``'s pool: every paper's scores by option
    number (``change``: {paper: {option: score}} overriding WORLD's; a paper of ``absent``, an empty pool, has none),
    votes for the comparative method."""
    from shared_core.common.config import path
    from shared_core.common.files import sha256_file
    world, change = world or WORLD, change or {}
    scores = {pid: {o: change.get(pid, {}).get(o, s) for o, _, s, _ in opts} for pid, (_, _, _, opts) in world.items()
              if pid not in absent}
    return {"runs": [f"recognize/2026-12-17_{model}_{method}-k{k}-v1"], "model": model, "method": method, "k": k,
            "pool_run": pool_ref, "papers_sha256": [sha256_file(path("data") / "inputs" / f) for f in SELECT["papers"]],
            "scores": scores, "votes": votes}




def fake_binding(ref, model, papers_files, paper_ids) -> dict:
    """Stands in for common.pool_binding.bind_people_pool (the recognize step's binding, tested there): the people
    run's options read through people.results.load_options, the model checked, and every paper without an option
    taken as a confirmed empty pool (the real helper also checks run.json's count and the lists run)."""
    from shared_core.common.runs import UpstreamError
    from starts_choice.people.results import load_options
    got = load_options(ref)
    if got["card"]["settings"]["model"] != model:
        raise UpstreamError(f"{ref} is a pool of model {got['card']['settings']['model']}, not {model}")
    return {"people_run": ref, "lists_run": got["card"]["settings"]["lists_run"], "card": got["card"],
            "options": got["options"], "empty": [p for p in paper_ids if p not in got["options"]]}
