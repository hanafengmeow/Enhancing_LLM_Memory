"""The select step (design 7.2; CPU): a recognize run read through recognize.results.load_scores, one pick per text
(policy.pick, top1), restored to every PopQA qid of the text (14,267 qids from 13,068 texts), the zero-vote guesses
marked, an empty pool an empty prediction; the run card names the recognize run, its pool and the policy; the
experiment file select_v1.yaml read with every key checked."""

import pytest
import yaml

from shared_core.common.config import ConfigError
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import UpstreamError, read_run_card, run_ref

from popqa.common.answer_run import inputs_dir
from popqa.common.experiment import EXPERIMENTS_DIR
from popqa.common.questions import POPQA, load_questions
from popqa.common.pool_candidates import popqa_texts
from popqa.select.pipeline import load_settings, run_select
from popqa.select.policy import ALL_ABSTAIN
from popqa.select.results import PREDICTION_COLUMNS, PREDICTIONS_FILE, STEP

from ..recognize.conftest import merge_row, write_chain   # noqa: F401  (write_chain: a fixture)
from .conftest import POOL

OPTS = [["Paris", "Lyon"], [], ["Banjul"], ["a", "b", "c"], ["red", "blue"]]
SCORES = [[-1.0, 2.0], [], [0.5], [0.1, 0.1, -2.0], [3.0, -3.0]]


def test_the_experiment_file():
    e = yaml.safe_load((EXPERIMENTS_DIR / "select_v1.yaml").read_text(encoding="utf-8"))
    assert set(e) == {"description", "step", "tag", "policy", "seed"}
    assert (e["step"], e["policy"], e["seed"], e["tag"]) == ("select", "top1", 42, "v1")
    assert load_settings("select_v1.yaml")["policy"] == "top1"


@pytest.mark.parametrize("change", [{"policy": "threshold"}, {"seed": None}, {"extra": 1}, {"step": "recognize"}])
def test_a_select_file_that_does_not_fit_is_refused(tmp_path, change):
    """PopQA takes one answer per question: top1 is its only policy (design 7.2)."""
    e = {**yaml.safe_load((EXPERIMENTS_DIR / "select_v1.yaml").read_text(encoding="utf-8")), **change}
    e = {k: v for k, v in e.items() if v is not None}
    f = tmp_path / "select_x.yaml"
    f.write_text(yaml.safe_dump(e), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_settings(f)


def popqa_order(qids):
    want = set(qids)
    return [q["qid"] for q in load_questions(inputs_dir())
            if q["source"] == POPQA and q["qid"] in want]


def test_every_qid_of_a_text_gets_its_text_s_pick(fake_recognize):
    ref = fake_recognize("binary", OPTS, scores=SCORES)
    run = run_select("select_v1.yaml", ref, 1)
    assert run.parent.name == STEP and run.name.endswith("_qwen3-32b_binary-k8-v1-smoke5-top1-v1")
    rows = list(iter_jsonl_resume(run / PREDICTIONS_FILE))
    texts = popqa_texts(5)
    qids = [q for t in texts for q in t["qids"]]
    assert [r["qid"] for r in rows] == popqa_order(qids)
    assert all(set(r) == set(PREDICTION_COLUMNS) for r in rows)
    text_of = {q: t["text_id"] for t in texts for q in t["qids"]}
    by_text = {}
    for r in rows:
        assert r["text_id"] == text_of[r["qid"]]
        by_text.setdefault(r["text_id"], []).append({k: v for k, v in r.items() if k != "qid"})
    assert all(all(x == xs[0] for x in xs) for xs in by_text.values())       # one pick per text, restored per qid
    first = {t: xs[0] for t, xs in by_text.items()}
    assert [first[t["text_id"]]["text"] for t in texts] == ["Lyon", None, "Banjul", first[texts[3]["text_id"]]["text"], "red"]
    assert first[texts[1]["text_id"]]["empty_pool"] is True and first[texts[1]["text_id"]]["option"] is None
    assert first[texts[3]["text_id"]]["tie_broken"] is True and first[texts[3]["text_id"]]["text"] in ("a", "b")
    assert all((x["method"], x["k"]) == ("binary", 8) for x in first.values())


def test_the_run_card_names_the_recognize_run_its_pool_and_the_policy(fake_recognize):
    ref = fake_recognize("binary", OPTS, scores=SCORES)
    card = read_run_card(run_select("select_v1.yaml", ref, 1))
    s = card["settings"]
    assert (s["scores"], s["shards"], s["pool"], s["method"], s["k"], s["policy"], s["seed"], s["model"]) == \
           (ref, 1, POOL, "binary", 8, "top1", 42, "qwen3-32b")
    assert card["upstream_runs"] == [ref] and card["status"] == "complete"


def test_a_comparative_run_marks_the_zero_vote_guess(fake_recognize):
    windows = [[("valid", (1,)), ("abstain", ())], [], [("abstain", ())],         # (status, picked pool places)
               [("valid", (0,)), ("valid", (0,)), ("valid", (1,))],
               [("invalid", ()), ("truncated", ())]]
    ref = fake_recognize("comparative", OPTS, windows=windows)
    rows = list(iter_jsonl_resume(run_select("select_v1.yaml", ref, 1) / PREDICTIONS_FILE))
    first = {}
    for r in rows:
        first.setdefault(r["text_id"], r)
    t = [x["text_id"] for x in popqa_texts(5)]
    assert (first[t[0]]["text"], first[t[0]]["guessed"]) == ("Lyon", False)
    assert (first[t[2]]["text"], first[t[2]]["guessed"], first[t[2]]["zero_vote"]) == ("Banjul", True, ALL_ABSTAIN)
    assert (first[t[3]]["text"], first[t[3]]["top_score"]) == ("a", pytest.approx(2 / 3))   # a: windows 0, 1; b: 2
    assert first[t[4]]["guessed"] is True and first[t[4]]["text"] in ("red", "blue")
    assert first[t[1]]["empty_pool"] is True and first[t[1]]["guessed"] is False


def test_all_14267_popqa_qids_are_restored_from_the_13068_texts(fake_recognize):
    texts = popqa_texts(None)
    opts = [["x", "y"] if i % 3 else [] for i in range(len(texts))]
    ref = fake_recognize("binary", opts, scores=[[0.0, 1.0] if o else [] for o in opts], limit=None)
    rows = list(iter_jsonl_resume(run_select("select_v1.yaml", ref, 1) / PREDICTIONS_FILE))
    assert len(rows) == 14_267 and len({r["qid"] for r in rows}) == 14_267
    assert len({r["text_id"] for r in rows}) == 13_068 and all(r["qid"].startswith("popqa:") for r in rows)


def test_a_wrong_shard_count_is_refused(fake_recognize):
    ref = fake_recognize("binary", OPTS, scores=SCORES)
    with pytest.raises(UpstreamError):
        run_select("select_v1.yaml", ref, 2)


def test_the_same_command_on_a_complete_run_does_nothing_and_a_rerun_is_identical(fake_recognize, monkeypatch):
    from shared_core.common.runs import RUN_DATE_ENV
    ref = fake_recognize("binary", OPTS, scores=SCORES)
    one = run_select("select_v1.yaml", ref, 1)
    before = (one / "run.json").read_text()
    assert run_select("select_v1.yaml", ref, 1) == one and (one / "run.json").read_text() == before
    monkeypatch.setenv(RUN_DATE_ENV, "2026-01-02")
    two = run_select("select_v1.yaml", ref, 1)
    assert list(iter_jsonl_resume(two / PREDICTIONS_FILE)) == list(iter_jsonl_resume(one / PREDICTIONS_FILE))


@pytest.mark.parametrize("exp,method", [("recognize_binary_v1.yaml", "binary"),
                                        ("recognize_comparative_v1.yaml", "comparative")])
def test_a_real_recognize_run_on_the_tiny_model_is_selected(write_chain, tiny_model, tokenizer, exp, method):
    """The whole path: recognize (--limit 5, two shards) then select over both shards; every qid of the 5 texts gets a
    pick from its own pool, or none for the empty pool."""
    pytest.importorskip("torch")
    from shared_core.common.shards import plain_name
    from popqa.recognize.pipeline import run_recognize
    texts = popqa_texts(5)
    write_chain(8, [merge_row(t["text_id"], o) for t, o in zip(texts, OPTS)])
    runs = [run_recognize(exp, "qwen3-32b", 8, limit=5, shard=(k, 2), model=tiny_model, tokenizer=tokenizer) for k in (1, 2)]
    ref = run_ref(runs[0].with_name(plain_name(runs[0].name)))
    rows = list(iter_jsonl_resume(run_select("select_v1.yaml", ref, 2) / PREDICTIONS_FILE))
    assert sorted(r["qid"] for r in rows) == sorted(q for t in texts for q in t["qids"])
    pool_of = {t["text_id"]: o for t, o in zip(texts, OPTS)}
    for r in rows:
        assert (r["text"] in pool_of[r["text_id"]]) if pool_of[r["text_id"]] else (r["text"] is None and r["empty_pool"])
        assert r["method"] == method


# ── the same-pool frequency control (design 7.5): a merge run's option frequencies instead of a recognize run ──

def frequency_chain(write_chain, k, first_candidates="k"):
    """A merge run of K ``k`` over every PopQA text: text 0 with options written by 3, 5 and 1 generations, text 1
    empty, text 2 with a tie (2 and 2), every other text one option of one generation."""
    texts = popqa_texts(None)
    rows = [merge_row(t["text_id"], ["only"]) for t in texts]
    rows[0] = merge_row(texts[0]["text_id"], ["Paris", "Lyon", "Nice"])
    for o, c in zip(rows[0]["options"], ([0, 1, 2], [3, 4, 5, 6, 7], [8])):
        o["candidates"] = c
    rows[1] = merge_row(texts[1]["text_id"], [])
    rows[2] = merge_row(texts[2]["text_id"], ["red", "blue"])
    rows[2]["options"][0]["candidates"], rows[2]["options"][1]["candidates"] = [0, 1], [2, 3]
    write_chain(k, rows, first_candidates=first_candidates)
    return texts


def test_the_frequency_control_scores_candidates_over_k_and_picks_by_top1(write_chain):
    from shared_core.recognition.selection import tie_digest
    from ..recognize.conftest import POOLS
    texts = frequency_chain(write_chain, 8)
    run = run_select("select_v1.yaml", frequency=POOLS[8])
    assert run.name.endswith("_qwen3-32b_frequency-k8-top1-v1")
    rows = list(iter_jsonl_resume(run / PREDICTIONS_FILE))
    assert len(rows) == 14_267 and all(set(r) == set(PREDICTION_COLUMNS) for r in rows)
    first = {}
    for r in rows:
        first.setdefault(r["text_id"], r)
    t0, t1, t2 = (first[t["text_id"]] for t in texts[:3])
    assert (t0["text"], t0["top_score"], t0["method"], t0["k"]) == ("Lyon", 5 / 8, "frequency", 8)
    assert (t1["empty_pool"], t1["text"]) == (True, None)
    want = min(("red", "blue"), key=lambda o: tie_digest(42, texts[2]["text_id"], o))
    assert (t2["text"], t2["tie_broken"], t2["top_score"]) == (want, True, 2 / 8)
    assert not any(r["guessed"] for r in rows)
    card = read_run_card(run)
    s = card["settings"]
    assert (s["frequency"], s["scores"], s["pool"], s["method"], s["k"], s["model"]) == \
           (POOLS[8], None, POOLS[8], "frequency", 8, "qwen3-32b")
    assert card["upstream_runs"][-1] == POOLS[8] and len(card["upstream_runs"]) == 3          # answer, judge, merge


def test_the_frequency_control_takes_k_from_the_binding(write_chain):
    """The 32-start pool has no first_candidates: K is the answer run's 32, so 5 generations score 5/32."""
    from ..recognize.conftest import POOLS
    texts = frequency_chain(write_chain, 32, first_candidates=None)
    rows = list(iter_jsonl_resume(run_select("select_v1.yaml", frequency=POOLS[32]) / PREDICTIONS_FILE))
    t0 = next(r for r in rows if r["text_id"] == texts[0]["text_id"])
    assert (t0["text"], t0["top_score"], t0["k"]) == ("Lyon", 5 / 32, 32)


def test_a_select_run_takes_either_a_recognize_run_or_a_frequency_pool(fake_recognize):
    ref = fake_recognize("binary", OPTS, scores=SCORES)
    with pytest.raises(ValueError):
        run_select("select_v1.yaml", ref, 1, frequency="merge/2026-12-14_qwen3-32b_starts-first8")
    with pytest.raises(ValueError):
        run_select("select_v1.yaml")


def test_the_script_takes_scores_with_shards_or_frequency_alone(monkeypatch):
    import importlib.util
    from pathlib import Path
    script = Path(__file__).resolve().parents[2] / "scripts" / "select" / "run.py"
    spec = importlib.util.spec_from_file_location("select_run_script", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    seen = []
    monkeypatch.setattr(module, "run_select", lambda *a, **k: seen.append((a, k)))
    module.main(["--exp", "select_v1.yaml", "--frequency", "merge/x"])
    module.main(["--exp", "select_v1.yaml", "--scores", "recognize/y", "--shards", "2"])
    assert seen == [(("select_v1.yaml",), {"frequency": "merge/x"}), (("select_v1.yaml", "recognize/y", 2), {})]
    for bad in (["--exp", "s", "--scores", "r"], ["--exp", "s", "--frequency", "m", "--scores", "r", "--shards", "1"],
                ["--exp", "s", "--frequency", "m", "--shards", "1"]):
        with pytest.raises(SystemExit):
            module.main(bad)
