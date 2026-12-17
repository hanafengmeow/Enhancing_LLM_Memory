"""The recognize step end to end on the tiny random model (recognize/pipeline.py): scheme A scores every candidate of
the bound pool, scheme B shows every paper's balanced windows (shared_core.recognition.grouping, keyed by paper and
K) and stores the raw replies with their parse; the empty pool's explicit row, the run card, the shards and the
smoke runs, the resume after a cut batch, and what is refused before anything is written."""

import json
import math
import shutil

import pytest

import shared_core.recognition.binary as binary
import shared_core.recognition.comparative as comparative
from shared_core.common.files import iter_jsonl_resume
from shared_core.common.runs import RunConfigError, UpstreamError, is_finished, read_run_card, run_ref
from shared_core.common.shards import shard_card
from shared_core.llm.batching import token_ids
from shared_core.llm.continuation import prompt_sha256
from shared_core.recognition.grouping import schedule
from shared_core.recognition.schema import WINDOW_STATUSES

from shared_core.llm.generation import stop_token_ids
from starts_choice.common.decoding import turn_end_ids
from starts_choice.recognize import prompts
from starts_choice.recognize.pipeline import run_recognize
from starts_choice.recognize.results import (BINARY_COLUMNS, BINARY_FILE, PAPER_COLUMNS, PAPERS_FILE, WINDOW_COLUMNS,
                                             WINDOWS_FILE)

IDS = ["p1", "p2", "p3", "p4", "p5", "p6"]


def read(run, name):
    return list(iter_jsonl_resume(run / name))


def run(exp, tiny_model, tokenizer, **kw):
    kw.setdefault("k", 8)
    return run_recognize(exp, kw.pop("model_key", "qwen3-32b"), model=tiny_model, tokenizer=tokenizer, **kw)


def test_scheme_a_scores_every_candidate_of_the_bound_pool(bound_exp, example, tiny_model, tokenizer):
    """One row per people option, in paper then option order (20 = 4 + 2 + 10 + 1 + 3), with its option number, text
    and place, and the core's raw fields; p4's empty pool is an explicit paper row, never a missing one."""
    exp, people = bound_exp("binary")
    d = run(exp, tiny_model, tokenizer)
    assert is_finished(d) and d.name.endswith("_qwen3-32b_binary-k8-v1")
    assert sorted(f.name for f in d.iterdir()) == ["README.md", f"{BINARY_FILE}.gz", f"{PAPERS_FILE}.gz", "run.json"]
    papers = read(d, PAPERS_FILE)
    assert all(list(p) == list(PAPER_COLUMNS) for p in papers) and [p["paper_id"] for p in papers] == IDS
    p4 = papers[3]
    assert (p4["n_candidates"], p4["candidate_ids"], p4["texts"], p4["empty_pool"]) == (0, [], [], True)
    assert papers[0]["candidate_ids"] == [1, 2, 3, 4] and papers[0]["texts"] == example.POOL["p1"]
    rows = read(d, BINARY_FILE)
    assert set(BINARY_COLUMNS) == (set(binary.ROW_COLUMNS) - {"question_id"}) | {"paper_id", "place", "batch_index"}
    assert all(list(r) == list(BINARY_COLUMNS) for r in rows)
    want = [(pid, i + 1, i, t) for pid in IDS for i, t in enumerate(example.POOL.get(pid, []))]
    assert [(r["paper_id"], r["candidate_id"], r["place"], r["text"]) for r in rows] == want
    assert [r["batch_index"] for r in rows] == [i // 3 for i in range(len(rows))]          # batch_size 3
    assert all(math.isclose(r["score"], r["l_yes"] - r["l_no"], abs_tol=1e-6) for r in rows)
    assert not any(g in json.dumps(rows) + json.dumps(papers) for g in example.GOLD_ONLY)
    card = read_run_card(d)
    s = card["settings"]
    assert (s["method"], s["version"], s["k"], s["pool_run"]) == ("binary", "v1", 8, run_ref(people))
    assert s["lists_run"] == read_run_card(people)["settings"]["lists_run"]
    lists = read_run_card(people.parents[1] / s["lists_run"])["settings"]
    chain = {"people": run_ref(people), "lists": s["lists_run"], "judge": lists["judge_run"], "answer": lists["answer_runs"]}
    assert card["upstream_chain"] == chain                                  # design 8: the whole chain behind the pool
    assert card["upstream_runs"] == [run_ref(people), s["lists_run"], lists["judge_run"], *lists["answer_runs"]]
    assert (s["labels"], s["top_k"], s["batch_size"], s["prompt"]) == ({"yes": "Yes", "no": "No"}, 5, 3, "recognize_binary_v1.txt")
    assert (s["shard"], s["limit"], s["n_papers"]) == (None, None, 6) and len(s["prompt_sha256"]) == 64
    assert not {"seed", "group_size", "empty_reply"} & set(s)
    assert [e["file"].rsplit("/", 1)[-1] for e in card["inputs"]] == ["papers_tune.jsonl", "recognize_binary_v1.txt"]
    assert card["written"] == {"papers": 6, "empty_pools": 1, "candidates": 20}
    readme = (d / "README.md").read_text()
    assert all(f"| `{c}` |" in readme for c in [*PAPER_COLUMNS, *BINARY_COLUMNS])
    before = (d / f"{BINARY_FILE}.gz").read_bytes()
    assert run(exp, tiny_model, tokenizer) == d and (d / f"{BINARY_FILE}.gz").read_bytes() == before   # complete: nothing to do
    with pytest.raises(RunConfigError, match="different settings|other settings"):
        run(_with(exp, batch_size=2), tiny_model, tokenizer)                # the same run folder, other settings


def _with(exp, **change):
    """A copy of the experiment file ``exp`` with ``change``."""
    import yaml
    data = {**yaml.safe_load(exp.read_text()), **change}
    f = exp.with_name(f"changed_{exp.name}")
    f.write_text(yaml.safe_dump(data, sort_keys=False))
    return f


def test_scheme_b_shows_each_paper_s_balanced_windows_and_stores_the_raw_replies(bound_exp, example, monkeypatch,
                                                                                input_rows, tiny_model, tokenizer):
    """n windows a paper of n spellings (p3: 10 windows of 8; p1: 4 of 4; p4: none), window i of the schedule seeded
    by the config seed, the paper id and K; each reply generated greedily within its window's budget, stopped at the
    chat template's turn-end tokens, stored raw beside its parse (exact copies only; no repair)."""
    exp, _ = bound_exp("comparative")
    end_of_text = tokenizer.convert_tokens_to_ids("<|endoftext|>")         # an EOS of the generation config, no turn end
    monkeypatch.setattr(tiny_model.generation_config, "eos_token_id", [tokenizer.eos_token_id, end_of_text])
    want_stops = stop_token_ids(tiny_model, tokenizer) | turn_end_ids(tokenizer)
    assert end_of_text in want_stops and end_of_text not in turn_end_ids(tokenizer)
    stops = []
    real = comparative.generate_windows

    def spy(model, tokenizer, prompts, budgets, batch_size, stop_ids):
        stops.append(stop_ids)
        return real(model, tokenizer, prompts, budgets, batch_size, stop_ids)

    monkeypatch.setattr(comparative, "generate_windows", spy)
    d = run(exp, tiny_model, tokenizer)
    assert d.name.endswith("_qwen3-32b_comparative-k8-v1")
    assert sorted(f.name for f in d.iterdir()) == ["README.md", f"{PAPERS_FILE}.gz", "run.json", f"{WINDOWS_FILE}.gz"]
    rows = read(d, WINDOWS_FILE)
    assert all(list(r) == list(WINDOW_COLUMNS) for r in rows)
    assert set(comparative.ROW_COLUMNS) - {"question_id"} <= set(WINDOW_COLUMNS)
    papers = {p["paper_id"]: p for p in read(d, PAPERS_FILE)}
    fields = {r["paper_id"]: {"title": r["title"], "year": r["year"]} for r in input_rows()}
    template = prompts.template_file("recognize_comparative_v1.txt")
    for pid in IDS:
        mine = [r for r in rows if r["paper_id"] == pid]
        n = len(example.POOL.get(pid, []))
        assert [r["window"] for r in mine] == list(range(n))
        windows = schedule(n, 8, 42, pid, 8)
        for r, w in zip(mine, windows):
            assert r["members"] == list(w) and len(r["members"]) == min(n, 8)
            assert r["candidate_ids"] == [papers[pid]["candidate_ids"][p] for p in w]
            assert r["shown"] == [papers[pid]["texts"][p] for p in w]
            assert r["budget"] == comparative.budget(tokenizer, r["shown"], "multi", "NO_MATCH", 16)
            shown_prompt = prompts.chat_prompt(tokenizer, prompts.comparative_text(template, fields[pid], r["shown"]))
            assert r["prompt_sha256"] == prompt_sha256(token_ids(tokenizer, shown_prompt))
            assert len(r["token_ids"]) == len(r["token_logps"]) <= r["budget"] and r["finish_reason"] in ("stop", "length")
            parsed = comparative.parse_reply(r["text"], r["finish_reason"], r["shown"], "multi", "NO_MATCH")
            assert {k: r[k] for k in ("status", "picked", "unmatched", "repeats")} == {k: parsed[k] for k in ("status", "picked", "unmatched", "repeats")}
            assert r["status"] in WINDOW_STATUSES
    assert papers["p4"]["empty_pool"] and not [r for r in rows if r["paper_id"] == "p4"]
    assert stops and all(set(s) == want_stops for s in stops)            # design 6.1: end of turn or EOS
    card = read_run_card(d)
    assert card["stop_ids"] == sorted(want_stops)
    s, w = card["settings"], card["written"]
    assert (s["group_size"], s["seed"], s["reply_format"], s["empty_reply"], s["reply_margin_tokens"]) == (8, 42, "multi", "NO_MATCH", 16)
    assert not {"labels", "top_k"} & set(s)
    assert (w["papers"], w["empty_pools"], w["windows"]) == (6, 1, 20) and sum(w["statuses"].values()) == 20
    assert set(w["statuses"]) <= set(WINDOW_STATUSES)
    assert not any(g in json.dumps(rows) for g in example.GOLD_ONLY)
    readme = (d / "README.md").read_text()
    assert all(f"| `{c}` |" in readme for c in [*PAPER_COLUMNS, *WINDOW_COLUMNS])


def test_scheme_b_s_schedule_is_keyed_by_k(bound_exp, tiny_model, tokenizer):
    """The same pool bound as K 16: the windows are those of schedule(n, 8, 42, paper, 16)."""
    exp, _ = bound_exp("comparative", k=16, run_kwargs={"first_candidates": 16})
    d = run(exp, tiny_model, tokenizer, k=16, limit=3)
    assert d.name.endswith("_comparative-k16-v1-smoke3")
    rows = read(d, WINDOWS_FILE)
    p3 = [r["members"] for r in rows if r["paper_id"] == "p3"]
    assert p3 == [list(w) for w in schedule(10, 8, 42, "p3", 16)]


@pytest.mark.parametrize("text", ["Ann Lee ", "Ann; Lee"])
def test_scheme_b_refuses_a_spelling_it_could_not_match_before_anything_is_written(bound_exp, example, text,
                                                                                    tiny_model, tokenizer):
    """Preflight (comparative.check_shown): a spelling with outer white space or a ";" (multi replies split on it) is
    refused with its paper named, before a run folder is made."""
    pool = {**example.POOL, "p1": [text, "Bo Park"]}
    exp, people = bound_exp("comparative", run_kwargs={"pool": pool})
    with pytest.raises(RunConfigError, match="p1"):
        run(exp, tiny_model, tokenizer)
    assert not list((people.parents[1] / "recognize").glob("*"))


@pytest.mark.parametrize("method, core", [("binary", "score_rows"), ("comparative", "generate_windows")])
def test_a_run_cut_in_a_batch_resumes_to_the_same_rows(bound_exp, monkeypatch, method, core, tiny_model, tokenizer):
    """A run stopped in its second batch, its file then cut inside the first batch (a torn last line), resumes: the cut
    batch is answered again, the others once, and the rows equal an uninterrupted run's."""
    exp, _ = bound_exp(method)
    whole = run(exp, tiny_model, tokenizer)
    name = BINARY_FILE if method == "binary" else WINDOWS_FILE
    want = read(whole, name)
    shutil.rmtree(whole)
    module = binary if method == "binary" else comparative
    real, calls = getattr(module, core), []

    def stop_in_the_second_batch(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*a, **k)

    monkeypatch.setattr(module, core, stop_in_the_second_batch)
    with pytest.raises(KeyboardInterrupt):
        run(exp, tiny_model, tokenizer)
    lines = (whole / name).read_text(encoding="utf-8").splitlines(keepends=True)
    assert len(lines) == 3 and not is_finished(whole)                       # batch 0 only
    (whole / name).write_text("".join(lines[:2]) + lines[2][: len(lines[2]) // 2], encoding="utf-8")
    monkeypatch.setattr(module, core, real)
    assert run(exp, tiny_model, tokenizer) == whole and is_finished(whole)
    assert read(whole, name) == want


def test_shards_split_the_papers_and_limit_makes_a_smoke_run(bound_exp, tiny_model, tokenizer):
    exp, _ = bound_exp("binary")
    runs = [run(exp, tiny_model, tokenizer, shard=(i, 2)) for i in (1, 2)]
    assert [r.name.split("_", 2)[2] for r in runs] == ["binary-k8-v1-s1of2", "binary-k8-v1-s2of2"]
    assert [[p["paper_id"] for p in read(r, PAPERS_FILE)] for r in runs] == [["p1", "p3", "p5"], ["p2", "p4", "p6"]]
    assert read_run_card(runs[0])["settings"]["shard"] == shard_card((1, 2))
    smoke = run(exp, tiny_model, tokenizer, limit=2)
    assert smoke.name.endswith("_binary-k8-v1-smoke2") and [p["paper_id"] for p in read(smoke, PAPERS_FILE)] == ["p1", "p2"]
    assert read_run_card(smoke)["settings"]["limit"] == 2
    both = run(exp, tiny_model, tokenizer, limit=4, shard=(1, 2))
    assert both.name.endswith("_binary-k8-v1-smoke4-s1of2") and [p["paper_id"] for p in read(both, PAPERS_FILE)] == ["p1", "p3"]


@pytest.mark.parametrize("model_key, k, error, message", [
    ("qwen3-14b", 8, UpstreamError, "model"),          # the table maps qwen3-14b to a people run of qwen3-32b
    ("qwen3-32b", 16, Exception, "16"),                # no pool of K 16 in the table
    ("qwen3-32b", 32, UpstreamError, "first 8"),       # the table's K 32 names a pool of the first 8 starts
    ("llama-3.1-8b", 8, Exception, "llama-3.1-8b")])   # no pool of this model in the table
def test_a_pool_that_does_not_fit_the_command_line_is_refused_before_anything_is_written(
        pool_run, recognize_exp, model_key, k, error, message, tiny_model, tokenizer):
    people = pool_run()
    exp = recognize_exp("binary", pools={"qwen3-32b": {8: run_ref(people), 32: run_ref(people)},
                                         "qwen3-14b": {8: run_ref(people)}})
    with pytest.raises(error, match=message):
        run(exp, tiny_model, tokenizer, model_key=model_key, k=k)
    assert not list((people.parents[1] / "recognize").glob("*"))


def test_a_sparse_people_run_that_does_not_confirm_its_empty_pool_is_refused(bound_exp, tiny_model, tokenizer):
    exp, people = bound_exp("binary", run_kwargs={"zero": 0})
    with pytest.raises(UpstreamError, match="p4|papers_by_number"):
        run(exp, tiny_model, tokenizer)
    assert not list((people.parents[1] / "recognize").glob("*"))


def test_the_v2_prompt_s_runs_land_as_comparative_v2(bound_exp, tiny_model, tokenizer):
    """The experiment's version names the run: the v2 prompt's smoke run is comparative-k8-v2-smoke2, beside v1's."""
    exp, _ = bound_exp("comparative", version="v2", prompt="recognize_comparative_v2.txt")
    d = run(exp, tiny_model, tokenizer, limit=2)
    assert d.name.endswith("_qwen3-32b_comparative-k8-v2-smoke2")
    s = read_run_card(d)["settings"]
    assert (s["version"], s["prompt"]) == ("v2", "recognize_comparative_v2.txt")
