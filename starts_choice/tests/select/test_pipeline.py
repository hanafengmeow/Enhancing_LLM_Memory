"""The select step end to end on the made-up world of conftest.py (CPU): recognition scores -> a tau fitted on the tune
part only (out of fold on tune, refitted on all of tune, frozen for build and test) -> per paper the selected options
and their text; the frequency control from the same pool; the greedy answer the budget comes from; what is refused."""

import json

import pytest

from shared_core.common.config import ConfigError
from shared_core.common.runs import RunConfigError, UpstreamError, is_finished, read_run_card

from starts_choice.select import pipeline
from starts_choice.select.pipeline import load_experiment, run_select
from starts_choice.select.results import PREDICTION_COLUMNS, load_predictions

from select_world import MODEL, OTHER, WORLD, fake_binding, fake_scores, write_inputs, write_pool

TUNE = [p for p, v in WORLD.items() if v[0] == "tune"]
REF = f"recognize/2026-12-17_{MODEL}_binary-k8-v1"       # a recognize run (its rows reach select only through scores_of)


def chosen(run) -> dict:
    return load_predictions(run)["predictions"]


def test_the_run_end_to_end(world, use_scores, select_exp):
    """Frozen tau 3.0 (conftest's worked example): every tune paper names its true author alone; the build paper's
    scores (2.0, 2.5) are both below it, so it selects nobody; the test paper selects option 2 (3.5) and not option 1
    (2.9)."""
    use_scores(world["people"])
    run = run_select(select_exp(), scores=REF, shards=2)
    assert is_finished(run) and run.name.endswith(f"_{MODEL}_binary-k8-v1-select-t")
    card = read_run_card(run)
    assert card["calibration"]["tau"] == 3.0
    assert (card["calibration"]["fit"]["m"], card["calibration"]["fit"]["h"], card["calibration"]["fit"]["budget"]) == (6, 0, 6)
    assert [f["tau"] for f in card["calibration"]["folds"]] == [3.0, 3.0]
    s = card["settings"]
    assert (s["model"], s["method"], s["k"], s["pool_run"]) == (MODEL, "binary", 8, world["people"])
    assert (s["folds"], s["fold_seed"], s["h_at_most"], s["policy"], s["greedy_source"]) == (2, 7, "greedy", "threshold", "inputs")
    assert s["score_runs"] == ["recognize/2026-12-17_qwen3-32b_binary-k8-v1"]
    assert s["papers_sha256"] == fake_scores(world["people"])["papers_sha256"]
    got = chosen(run)
    assert sorted(got) == sorted(WORLD)
    for pid in TUNE:
        true = next(o for o, t, sc, _ in WORLD[pid][3] if sc == 3.0)
        assert got[pid]["selected"] == [true] and got[pid]["text"] == WORLD[pid][2][0] == got[pid]["names"][0]
        assert got[pid]["part"] == "tune" and got[pid]["fold"] in (0, 1) and got[pid]["tau"] == 3.0
    assert got["b1"]["selected"] == [] and got["b1"]["text"] == "" and got["b1"]["fold"] is None
    assert got["s1"]["selected"] == [2] and got["s1"]["text"] == "Sue True" and got["s1"]["tau"] == 3.0
    assert got["s1"]["names"] == ["Sue True"] and got["b1"]["names"] == []
    assert got["t1"]["fold"] == got["t2"]["fold"] and got["t5"]["fold"] == got["t6"]["fold"]       # one block, one fold
    assert {got[p]["fold"] for p in TUNE} == {0, 1}
    rows = [json.loads(line) for line in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [list(r) for r in rows] == [list(PREDICTION_COLUMNS)] * len(WORLD)
    assert (run / "README.md").is_file()
    assert run_select(select_exp(), scores=REF, shards=2) == run   # nothing to do
    with pytest.raises(RunConfigError, match="different settings|other settings"):
        run_select(select_exp("select_o.yaml", fold_seed=8), scores=REF, shards=2)


def test_tau_is_fitted_on_tune_only(world, use_scores, select_exp, monkeypatch):
    """Threshold leakage (design section 10): the build and test papers' scores changed every way leave tau and every
    tune prediction unchanged; only their own selections follow the frozen tau. Their true authors are never read."""
    use_scores(world["people"])
    first = run_select(select_exp(), scores=REF, shards=1)
    read = []
    real = pipeline.score_answer
    monkeypatch.setattr(pipeline, "score_answer", lambda authors, *a: read.append(list(authors)) or real(authors, *a))
    use_scores(world["people"], change={"b1": {1: 9.0, 2: 9.0}, "s1": {1: -9.0, 2: -9.0}})
    second = run_select(select_exp("select_2.yaml", tag="select-2"), scores=REF, shards=1)
    a, b = chosen(first), chosen(second)
    assert read_run_card(second)["calibration"] == read_run_card(first)["calibration"]
    assert all(a[p] == b[p] for p in TUNE)
    assert b["b1"]["selected"] == [1, 2] and b["s1"]["selected"] == []
    assert read and all(authors not in (WORLD["b1"][2], WORLD["s1"][2]) for authors in read)


def test_out_of_fold_tune_predictions_use_their_folds_tau(world, use_scores, select_exp):
    """t1 and t2 (block 10, one fold) score their made-up names 5.0 and their true ones 1.0. Held out, their fold gets
    the tau fitted on the other fold's papers, 3.0, under which they select their made-up names (the honest out-of-fold
    number). The other fold is fitted on t1, t2 and their fold-mates: tau 1.0 names every true author for H 2, within
    that fold's greedy budget (one made-up name a paper); the refit on all of tune is 1.0 as well (M 6, H 2 <= 6), and it
    is what build and test get."""
    change = {"t1": {1: 1.0, 2: 5.0}, "t2": {1: 1.0, 2: 5.0}}
    use_scores(world["people"], change=change)
    run = run_select(select_exp(), scores=REF, shards=1)
    cal = read_run_card(run)["calibration"]
    fold_tau = {f["fold"]: f["tau"] for f in cal["folds"]}
    got = chosen(run)
    mine = got["t1"]["fold"]
    assert fold_tau[mine] == 3.0 and fold_tau[1 - mine] == 1.0 and cal["tau"] == 1.0
    assert got["t1"]["selected"] == [2] and got["t1"]["text"] == "Zed Fake"
    for pid in TUNE:
        assert got[pid]["tau"] == fold_tau[got[pid]["fold"]]
        scores = {o: change.get(pid, {}).get(o, sc) for o, _, sc, _ in WORLD[pid][3]}
        tau = got[pid]["tau"]
        assert got[pid]["selected"] == ([] if tau is None else sorted(o for o, sc in scores.items() if sc >= tau))
    for pid in ("b1", "s1"):
        assert got[pid]["tau"] == 1.0 and got[pid]["fold"] is None and got[pid]["selected"] == [1, 2]


def test_selecting_nobody_writes_empty_answers(data_root, use_scores, select_exp):
    """Greedy answers with no made-up name (each the true author): the budget is H 0 and every tau that selects a
    made-up name breaks it; here every made-up name outranks the true one, so the fit selects nobody."""
    write_inputs(data_root, greedy={p: WORLD[p][2][0] for p in WORLD})
    refs = write_pool(MODEL, 8)
    flipped = {p: {o: (5.0 if sc < 0 else 1.0) for o, _, sc, _ in WORLD[p][3]} for p in TUNE}
    use_scores(refs["people"], change=flipped)
    run = run_select(select_exp(), scores=REF, shards=1)
    cal = read_run_card(run)["calibration"]
    assert cal["tau"] is None and cal["fit"]["budget"] == 0
    assert all(r["selected"] == [] and r["text"] == "" and r["tau"] is None for r in chosen(run).values())


def test_the_comparative_method_never_selects_an_option_without_a_vote(world, use_scores, select_exp):
    world_b = {p: (v[0], v[1], v[2], [(o, t, (0.5 if sc == 3.0 else 0.0), c) for o, t, sc, c in v[3]]) for p, v in WORLD.items()}
    votes = {p: {o: (4 if sc == 0.5 else 0) for o, _, sc, _ in v[3]} for p, v in world_b.items()}
    votes["s1"] = {1: 0, 2: 3}
    use_scores(world["people"], method="comparative", world=world_b, votes=votes, change={"s1": {1: 0.6, 2: 0.6}})
    run = run_select(select_exp(), scores="recognize/2026-12-17_qwen3-32b_comparative-k8-v1", shards=1)
    assert read_run_card(run)["calibration"]["tau"] == 0.5                  # tau 0.0 selects the same: the higher wins
    got = chosen(run)
    assert got["s1"]["selected"] == [2]                                      # option 1 scores 0.6 with no vote
    assert all(votes[p][o] > 0 for p in got for o in got[p]["selected"])


def test_the_frequency_control_scores_candidates_over_k(world, select_exp, monkeypatch, binding):
    """The same-pool control: an option's score is the people column ``candidates`` / K, K from the pool's lists run
    (first_candidates 8). t1: "Ann Lee" 5/8, "Zed Fake" 1/8. The pool is bound as for the scores (the model is the
    people run's)."""
    monkeypatch.setattr(pipeline, "scores_of", lambda *a: pytest.fail("the frequency control reads no recognize run"))
    got = pipeline.frequency_scores(world["people"], fake_binding(world["people"], MODEL, [], list(WORLD)))
    assert (got["method"], got["k"], got["pool_run"], got["votes"], got["runs"]) == ("frequency", 8, world["people"], None, [])
    assert got["scores"]["t1"] == {1: 5 / 8, 2: 1 / 8} and got["scores"]["b1"] == {1: 1 / 8, 2: 7 / 8}
    run = run_select(select_exp(), frequency=world["people"])
    assert run.name.endswith(f"_{MODEL}_frequency-k8-select-t")
    assert binding and binding[-1][0] == world["people"] and binding[-1][1] == MODEL and sorted(binding[-1][3]) == sorted(WORLD)
    s = read_run_card(run)["settings"]
    assert (s["method"], s["k"], s["pool_run"], s["score_runs"]) == ("frequency", 8, world["people"], [])
    assert sorted(chosen(run)) == sorted(WORLD)


def test_k_of_a_pool_of_every_start_is_the_answer_runs_count(data_root):
    write_inputs(data_root)
    refs = write_pool(MODEL, "all")
    assert pipeline.frequency_scores(refs["people"], fake_binding(refs["people"], MODEL, [], list(WORLD)))["k"] == 32


def test_a_lists_run_without_first_candidates_read_every_start(data_root, use_scores, select_exp):
    """Review fix: lists/2026-12-01_qwen3-32b_starts-all-v3 (behind Qwen3-32B's 32-start pool) has no first_candidates
    key; it read every start, so K is the answer runs' 32, for the frequency control and for a recognize run's K."""
    write_inputs(data_root)
    refs = write_pool(MODEL, None)
    assert pipeline.frequency_scores(refs["people"], fake_binding(refs["people"], MODEL, [], list(WORLD)))["k"] == 32
    use_scores(refs["people"], k=32)
    run = run_select(select_exp(), scores=f"recognize/2026-12-17_{MODEL}_binary-k32-v1", shards=1)
    assert read_run_card(run)["settings"]["k"] == 32


def test_the_pool_is_read_whole_before_the_fit_and_a_misread_pool_is_recorded(data_root, use_scores, select_exp):
    """Review fix: before the fit every paper's whole pool is joined and read once; a paper whose pool reads as another
    number of names than it has options is recorded in run.json (pool_reading), not refused, so a later refusal of a
    selection is visible up front. b1's third option "et al." is no name: its pool of 3 reads as 2. It scores -9, below
    every tau, so it is never selected and the run completes."""
    world = {**WORLD, "b1": (*WORLD["b1"][:3], [*WORLD["b1"][3], (3, "et al.", -9.0, 1)])}
    write_inputs(data_root, world)
    refs = write_pool(MODEL, 8, world=world)
    use_scores(refs["people"], world=world)
    run = run_select(select_exp(), scores=REF, shards=1)
    reading = read_run_card(run)["pool_reading"]
    assert reading["papers"] == len(world) and reading["differ"] == [{"paper_id": "b1", "options": 3, "names_read": 2}]
    assert chosen(run)["b1"]["selected"] == []


def test_a_confirmed_empty_pool_selects_nobody(data_root, use_scores, select_exp):
    """A paper the binding confirms as an empty pool (no spelling) has no scores and selects nobody; scores for it,
    or a paper with options and no scores, are refused."""
    write_inputs(data_root)
    refs = write_pool(MODEL, 8, absent=("s1",))
    empty = chosen(run_select(select_exp(), frequency=refs["people"]))["s1"]
    assert (empty["selected"], empty["names"], empty["text"]) == ([], [], "")
    use_scores(refs["people"], absent=("s1",))
    got = chosen(run_select(select_exp(), scores=REF, shards=1))
    assert got["s1"]["selected"] == [] and got["s1"]["text"] == ""
    use_scores(refs["people"])                                                # s1 scored although its pool is empty
    with pytest.raises(UpstreamError, match="s1"):
        run_select(select_exp("select_w.yaml", tag="w"), scores=REF, shards=1)


def test_the_inputs_model_uses_the_stored_greedy_answer(world, use_scores, select_exp, monkeypatch):
    from starts_choice.common import greedy
    monkeypatch.setattr(greedy, "load_greedy", lambda *a: pytest.fail("Qwen3-32B's greedy answer is in the input files"))
    use_scores(world["people"])
    run = run_select(select_exp(), scores=REF, shards=1)
    assert read_run_card(run)["settings"]["greedy_source"] == "inputs"
    assert read_run_card(run)["calibration"]["fit"]["budget"] == 6        # "Zed Nobody": one made-up name a tune paper


def test_another_model_uses_candidate_0_of_its_answer_runs(data_root, use_scores, select_exp, monkeypatch):
    """Qwen2.5-72B: its greedy answers are read through answer.results.load_greedy with the answer tag and shards of
    the pool's lists run; here each is the true author (H 0), so the budget is 0, not the stored answers' 6."""
    write_inputs(data_root)
    refs = write_pool(OTHER, 8)
    calls = []

    def fake_greedy(tag, shards, model, ids):
        calls.append((tag, shards, model, list(ids)))
        from shared_core.common.config import path
        from shared_core.common.files import sha256_file
        sha = [sha256_file(path("data") / "inputs" / f) for f in ("papers_build.jsonl", "papers_tune.jsonl", "papers_test.jsonl")]
        return {"runs": [refs["answer"]], "settings": {"papers_sha256": sha},
                "greedy": {p: {"text": WORLD[p][2][0], "finish_reason": "stop"} for p in ids}}
    from starts_choice.common import greedy
    monkeypatch.setattr(greedy, "load_greedy", fake_greedy)
    use_scores(refs["people"], model=OTHER)
    run = run_select(select_exp(), scores=f"recognize/2026-12-17_{OTHER}_binary-k8-v1", shards=1)
    assert calls and calls[0][:3] == ("pool-starts", 1, OTHER) and sorted(calls[0][3]) == sorted(WORLD)
    card = read_run_card(run)
    assert card["settings"]["greedy_source"] == [refs["answer"]] and card["calibration"]["fit"]["budget"] == 0


def test_scores_that_do_not_fit_are_refused_before_anything_is_written(world, use_scores, select_exp, data_root):
    def refused(match, **kw):
        use_scores(world["people"], **kw)
        with pytest.raises(UpstreamError, match=match):
            run_select(select_exp(), scores=REF, shards=1)
        assert not list((data_root / "data" / "runs").glob("select/*"))
    got = use_scores(world["people"])
    got["papers_sha256"] = ["0" * 64] * 3
    with pytest.raises(UpstreamError, match="sha256"):
        run_select(select_exp(), scores=REF, shards=1)
    refused("model", model=OTHER)                                            # scores of another model than the pool's
    refused("16", k=16)                                                     # the pool holds the first 8 starts
    refused("t3", world={p: v for p, v in WORLD.items() if p != "t3"})        # a paper without scores
    got = use_scores(world["people"])
    got["scores"]["t4"][3] = 1.0                                              # an option the pool does not hold
    with pytest.raises(UpstreamError, match="t4"):
        run_select(select_exp(), scores=REF, shards=1)
    assert not list((data_root / "data" / "runs").glob("select/*"))


def test_one_source_of_scores(world, select_exp):
    with pytest.raises(ValueError, match="scores|frequency"):
        run_select(select_exp())
    with pytest.raises(ValueError, match="scores|frequency"):
        run_select(select_exp(), scores=REF, shards=1, frequency=world["people"])


def test_no_tune_paper_is_refused(world, use_scores, select_exp):
    use_scores(world["people"])
    with pytest.raises((ConfigError, RunConfigError), match="tune"):
        run_select(select_exp(papers=["papers_build.jsonl", "papers_test.jsonl"]), scores=REF, shards=1)


@pytest.mark.parametrize("change, drop, match", [
    ({}, ("folds",), "missing"),
    ({"fold": 5}, (), "unknown"),
    ({"step": "evaluate"}, (), "step"),
    ({"folds": 1}, (), "folds"),
    ({"folds": True}, (), "folds"),
    ({"fold_seed": "7"}, (), "fold_seed"),
    ({"policy": "top1"}, (), "policy"),
    ({"h_at_most": "none"}, (), "h_at_most"),
    ({"papers": []}, (), "papers"),
    ({"tag": ""}, (), "tag"),
])
def test_experiment_keys_are_checked(select_exp, change, drop, match):
    with pytest.raises(ConfigError, match=match):
        load_experiment(select_exp(drop=drop, **change))


def test_the_shipped_experiment_file_loads():
    exp = load_experiment("select_v1.yaml")
    assert (exp["step"], exp["policy"], exp["folds"], exp["h_at_most"]) == ("select", "threshold", 5, "greedy")
    assert exp["papers"] == ["papers_build_v3.jsonl", "papers_tune_v3.jsonl", "papers_test_v3.jsonl"]


@pytest.mark.parametrize("method", ["binary", "comparative"])
def test_scores_come_from_the_recognize_runs_loader(world, monkeypatch, method):
    """``scores_of`` reads a recognize run only through recognize.results.load_scores(ref, shards) (its contract:
    the first shard's card, whose settings hold model, method, k, pool_run and papers_sha256; the shard refs; one row
    per candidate of every paper with question_id, candidate_id, score and votes, None for binary) and turns the rows
    into scores and votes by paper and option number."""
    votes = {p: {o: 1 for o, *_ in v[3]} for p, v in WORLD.items()} if method == "comparative" else None
    want = fake_scores(world["people"], method=method, votes=votes)
    rows = [{"question_id": p, "candidate_id": o, "score": s, "votes": None if votes is None else votes[p][o]}
            for p, opts in want["scores"].items() for o, s in opts.items()]
    asked = []

    def fake_load(ref, shards):
        asked.append((ref, shards))
        return {"runs": want["runs"], "rows": rows,
                "card": {"settings": {k: want[k] for k in ("model", "method", "k", "pool_run", "papers_sha256")}}}
    monkeypatch.setattr(pipeline, "load_scores", fake_load)
    got = pipeline.scores_of(want["runs"][0], 2)
    assert asked == [(want["runs"][0], 2)]
    assert {k: got[k] for k in want} == want
    monkeypatch.setattr(pipeline, "load_scores", lambda ref, shards: {**fake_load(ref, shards), "rows": [*rows, rows[0]]})
    with pytest.raises(UpstreamError, match="twice"):
        pipeline.scores_of(want["runs"][0], 2)
