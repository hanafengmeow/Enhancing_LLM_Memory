"""The recognize step (design 2.4, 5, 6, 8, 9) on the tiny model over a hand-made upstream chain, 5 PopQA texts
(--limit 5): inference per distinct text id; the pool bound by its exact run reference (complete, same model, same
input files, K as the pools table says, a row for every text); an explicit empty options list an empty pool (a pool
row, no score row); scheme A one row per option, as the core's readout gives it for this step's prompt; scheme B one
row per window of the balanced schedule, its reply parsed as the core parses it; B's preflight (check_shown) before
the model is touched, a literal "None" option accepted; shards split the texts; a stopped run resumes to the same
rows."""

import pytest

pytest.importorskip("torch")

from shared_core.common.files import iter_jsonl_resume                            # noqa: E402
from shared_core.common.runs import UpstreamError, read_run_card                   # noqa: E402

from popqa.common.pool_candidates import popqa_texts                                 # noqa: E402
from popqa.recognize.pipeline import load_settings, run_recognize                  # noqa: E402
from popqa.recognize.prompts import binary_prompt, load_template, window_prompt    # noqa: E402
from popqa.recognize.results import POOLS_FILE, ROW_COLUMNS, ROWS_FILE, STEP       # noqa: E402

from .conftest import ANSWER, JUDGE, POOLS, Untouchable, merge_row                                # noqa: E402

A, B = "recognize_binary_v1.yaml", "recognize_comparative_v1.yaml"
OPTIONS = (["Paris", "Lyon", "None"], [], ["Banjul"], [f"Option {i}" for i in range(10)], ["red", "blue"])


@pytest.fixture
def five(write_chain):
    """The 5 smoke texts of PopQA with OPTIONS (one literal "None", one explicit empty row, one pool of 10 > 8), the
    merge run of K 8 holding them and one LongTailQA text the step does not read."""
    texts = popqa_texts(5)
    rows = [merge_row(t["text_id"], o) for t, o in zip(texts, OPTIONS)] + [merge_row("entityqa:1", ["x"])]
    write_chain(8, rows)
    return texts


def rows_of(run, name):
    return list(iter_jsonl_resume(run / name))


def run(exp, tiny_model, tokenizer, **kw):
    return run_recognize(exp, "qwen3-32b", 8, limit=5, model=tiny_model, tokenizer=tokenizer, **kw)


def test_the_run_folder_names_method_k_version_and_smoke(five, tiny_model, tokenizer):
    r = run(A, tiny_model, tokenizer)
    assert r.parent.name == STEP and r.name.endswith("_qwen3-32b_binary-k8-v1-smoke5")
    card = read_run_card(r)
    assert card["status"] == "complete" and card["upstream_runs"] == [ANSWER, JUDGE, POOLS[8]]   # the whole chain
    s = card["settings"]
    assert (s["method"], s["k"], s["pool"], s["limit"], s["model"]) == ("binary", 8, POOLS[8], 5, "qwen3-32b")
    assert s["prompt_sha256"] and s["labels"] == {"yes": "Yes", "no": "No"}


def test_every_text_gets_a_pool_row_with_its_qids_and_an_empty_pool_is_explicit(five, tiny_model, tokenizer):
    r = run(A, tiny_model, tokenizer)
    pools = rows_of(r, POOLS_FILE)
    assert [p["text_id"] for p in pools] == [t["text_id"] for t in five]
    assert [p["qids"] for p in pools] == [t["qids"] for t in five]
    assert [[o["text"] for o in p["options"]] for p in pools] == [list(o) for o in OPTIONS]
    assert pools[1]["options"] == []


def test_binary_one_row_per_option_as_the_core_readout_gives_it(five, tiny_model, tokenizer):
    from shared_core.recognition import binary
    from popqa.common.pool_candidates import pool_rows, to_questions
    r = run(A, tiny_model, tokenizer)
    rows = rows_of(r, ROWS_FILE["binary"])
    assert [(x["question_id"], x["candidate_id"]) for x in rows] == \
           [(t["text_id"], i) for t, o in zip(five, OPTIONS) for i in range(len(o))]          # per text id, not per qid
    assert all(set(x) == set(ROW_COLUMNS["binary"]) for x in rows)
    assert set(binary.ROW_COLUMNS) <= set(ROW_COLUMNS["binary"])
    s = load_settings(A, "qwen3-32b", 8)
    t = load_template(s["prompt"], "binary")
    qs = to_questions(pool_rows(five, {x["text_id"]: x for x in [merge_row(t_["text_id"], o) for t_, o in zip(five, OPTIONS)]}))
    items = binary.items(qs)
    text_of = {q.question_id: q.fields["question"] for q in qs}
    prompts = [binary_prompt(tokenizer, t, text_of[it["question_id"]], it["text"]) for it in items]
    direct = binary.score_rows(tiny_model, tokenizer, prompts, items, s["labels"], s["batch_size"], s["top_k"])
    assert len(direct) == len(rows)
    for got, want in zip(rows, direct):
        assert (got["question_id"], got["candidate_id"], got["text"]) == (want["question_id"], want["candidate_id"], want["text"])
        assert got["prompt_sha256"] == want["prompt_sha256"] and got["label_ids"] == want["label_ids"]
        assert got["score"] == pytest.approx(want["score"], abs=1e-4)
    assert any(x["text"] == "None" for x in rows)                      # a literal "None" is a candidate like any other


def test_comparative_one_row_per_window_of_the_balanced_schedule(five, tiny_model, tokenizer):
    from shared_core.recognition import comparative, grouping
    r = run(B, tiny_model, tokenizer)
    rows = rows_of(r, ROWS_FILE["comparative"])
    assert all(set(x) == set(ROW_COLUMNS["comparative"]) for x in rows)
    assert set(comparative.ROW_COLUMNS) <= set(ROW_COLUMNS["comparative"])
    by_text = {}
    for x in rows:
        by_text.setdefault(x["question_id"], []).append(x)
    assert list(by_text) == [t["text_id"] for t, o in zip(five, OPTIONS) if o]           # the empty pool: no window
    for t, opts in zip(five, OPTIONS):
        if not opts:
            continue
        got = by_text[t["text_id"]]
        windows = grouping.schedule(len(opts), 8, 42, t["text_id"], 8)
        assert [x["window"] for x in got] == list(range(len(opts)))                    # n windows for n candidates
        assert [list(x["members"]) for x in got] == [list(w) for w in windows]
        for x in got:
            shown = [opts[p] for p in x["members"]]
            assert x["shown"] == shown and len(shown) == min(len(opts), 8)
            assert x["budget"] == comparative.budget(tokenizer, shown, "single", "NO_MATCH", 16)
            parsed = comparative.parse_reply(x["text"], x["finish_reason"], shown, "single", "NO_MATCH")
            assert (x["status"], x["picked"]) == (parsed["status"], parsed["picked"])
    none_text = five[0]["text_id"]
    assert all("None" in x["shown"] for x in by_text[none_text])        # passed the preflight, shown as written


def test_comparative_prompts_are_the_window_prompts(five, tiny_model, tokenizer, monkeypatch):
    """Every window is asked with the window prompt of its shown candidates in window order, and the turn-end ids of
    the chat template stop it (common/decoding.turn_end_ids)."""
    from shared_core.recognition import comparative
    from popqa.common.decoding import turn_end_ids
    real, seen = comparative.generate_windows, []

    def spy(model, tok, prompts, budgets, batch_size, stop_ids):
        seen.append((list(prompts), set(stop_ids)))
        return real(model, tok, prompts, budgets, batch_size, stop_ids)
    monkeypatch.setattr(comparative, "generate_windows", spy)
    r = run(B, tiny_model, tokenizer)
    t = load_template("recognize_comparative_v1.txt", "comparative")
    question = {x["text_id"]: x["question"] for x in five}
    want = [window_prompt(tokenizer, t, question[x["question_id"]], x["shown"]) for x in rows_of(r, ROWS_FILE["comparative"])]
    assert sorted(p for ps, _ in seen for p in ps) == sorted(want)
    assert all(turn_end_ids(tokenizer) <= stops for _, stops in seen)


@pytest.mark.parametrize("bad", [["Paris", "NO_MATCH"], ["Paris", "Paris"], [" Paris", "Lyon"]])
def test_comparative_preflight_refuses_before_the_model_is_touched(write_chain, inputs, tokenizer, bad):
    """A shown text equal to the reserved reply, a duplicate text, or a text with outer white space refuses the run
    (comparative.check_shown) before any model use and before a row is written."""
    texts = popqa_texts(5)
    write_chain(8, [merge_row(t["text_id"], bad if i == 2 else ["a", "b"]) for i, t in enumerate(texts)])
    with pytest.raises(ValueError):
        run_recognize(B, "qwen3-32b", 8, limit=5, model=Untouchable(), tokenizer=tokenizer)


def test_a_text_without_a_merge_row_is_refused(write_chain, inputs, tokenizer):
    texts = popqa_texts(5)
    write_chain(8, [merge_row(t["text_id"], ["a"]) for t in texts[1:]])
    with pytest.raises(UpstreamError, match=texts[0]["text_id"]):
        run_recognize(A, "qwen3-32b", 8, limit=5, model=Untouchable(), tokenizer=tokenizer)


@pytest.mark.parametrize("change", [{"status": "started"}, {"model": "qwen3-14b"}, {"manifest": "file,source,sha256\n"},
                                    {"first_candidates": 16}, {"first_candidates": None}])
def test_a_pool_that_does_not_fit_is_refused(write_chain, inputs, tokenizer, change):
    """Design 8: the merge run is complete, of the same model, built (through its judge run) from an answer run of
    the same input files, and of the K the table names: first_candidates 8, or, without the key, all of an answer
    run's candidates (32, so not K 8)."""
    texts = popqa_texts(5)
    write_chain(8, [merge_row(t["text_id"], ["a"]) for t in texts], **change)
    with pytest.raises(UpstreamError):
        run_recognize(A, "qwen3-32b", 8, limit=5, model=Untouchable(), tokenizer=tokenizer)


def test_the_32_start_pool_has_no_first_candidates_key(write_chain, inputs, tiny_model, tokenizer):
    texts = popqa_texts(5)
    write_chain(32, [merge_row(t["text_id"], ["a"]) for t in texts], first_candidates=None)
    r = run_recognize(A, "qwen3-32b", 32, limit=5, model=tiny_model, tokenizer=tokenizer)
    assert read_run_card(r)["settings"]["pool"] == POOLS[32]


def test_shards_split_the_texts(five, tiny_model, tokenizer):
    parts = [run_recognize(A, "qwen3-32b", 8, limit=5, shard=(k, 2), model=tiny_model, tokenizer=tokenizer)
             for k in (1, 2)]
    assert [p.name.split("_", 2)[2] for p in parts] == ["binary-k8-v1-smoke5.shard1of2", "binary-k8-v1-smoke5.shard2of2"]
    ids = [[x["text_id"] for x in rows_of(p, POOLS_FILE)] for p in parts]
    assert ids == [[t["text_id"] for t in five[0::2]], [t["text_id"] for t in five[1::2]]]


def test_a_stopped_run_resumes_to_the_same_rows(five, tiny_model, tokenizer, monkeypatch, tmp_path):
    """Rows are written batch by batch (append_batches); a run cut after its first batch answers the rest only."""
    import yaml
    from popqa.common.experiment import EXPERIMENTS_DIR
    f = tmp_path / "recognize_binary_t.yaml"           # YAML, not JSON: the pools table keeps its int keys
    f.write_text(yaml.safe_dump({**yaml.safe_load((EXPERIMENTS_DIR / A).read_text()), "batch_size": 4}), encoding="utf-8")
    whole = rows_of(run_recognize(f, "qwen3-32b", 8, limit=5, model=tiny_model, tokenizer=tokenizer), ROWS_FILE["binary"])
    from shared_core.recognition import binary
    real, calls = binary.score_rows, []

    def cut(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*a, **k)
    monkeypatch.setattr(binary, "score_rows", cut)
    from shared_core.common.runs import RUN_DATE_ENV
    monkeypatch.setenv(RUN_DATE_ENV, "2026-01-02")
    with pytest.raises(KeyboardInterrupt):
        run_recognize(f, "qwen3-32b", 8, limit=5, model=tiny_model, tokenizer=tokenizer)
    monkeypatch.setattr(binary, "score_rows", real)
    resumed = rows_of(run_recognize(f, "qwen3-32b", 8, limit=5, model=tiny_model, tokenizer=tokenizer), ROWS_FILE["binary"])
    key = lambda rows: [(x["question_id"], x["candidate_id"], x["prompt_sha256"], round(x["score"], 4)) for x in rows]
    assert key(resumed) == key(whole)
