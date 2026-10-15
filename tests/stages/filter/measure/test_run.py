"""The measure path of the filter stage (elm.stages.filter.measure.run) on the tiny random model: every
column of the three files, the four orders with their letter mass, resume after a torn last line, the
noise re-run, the refusals, the options' defaults from base.yaml filter.measure. The team items are
hand-built for the papers (data/prepared/mc_team.jsonl is not needed, see ../conftest.py); the papers come
from data/prepared/papers_9108.csv."""

import copy
import json

import pytest

torch = pytest.importorskip("torch")

from elm.authorship.metrics.panel import PARSE_CLASSES  # noqa: E402
from elm.authorship.names import cap_words, initial_surname  # noqa: E402
from elm.authorship.papers import load_candidate_papers  # noqa: E402
from elm.authorship.questions.mc4 import LETTERS4  # noqa: E402
from elm.common import runs  # noqa: E402
from elm.common.config import ConfigError, load_config, load_experiment, prepared_dir  # noqa: E402
from elm.common.files import read_jsonl  # noqa: E402
from elm.llm.generation import Generated  # noqa: E402
from elm.stages.filter.measure import run as measure  # noqa: E402
from elm.stages.prepare.results import KIND_TEAM, KIND_TEAM_B  # noqa: E402
from elm.stages.filter.results import (  # noqa: E402
    MC_FILE, MEASURE_MC_KEYS, MEASURE_OPEN_KEYS, NOISE_FILE, NOISE_KEYS, OPEN_FILE,
)

N = 3

pytestmark = pytest.mark.skipif(not (prepared_dir() / "papers_9108.csv").exists(),
                                reason="data/prepared is empty: run scripts/prepare/build_questions.py first")


@pytest.fixture()
def items(serve_team_items):
    """The team items of the N papers of --limit N, served instead of data/prepared/mc_team.jsonl."""
    return serve_team_items(load_candidate_papers(N))


def run(tiny_model, tokenizer, out_dir, **kw):
    args = dict(run_dir=out_dir, limit=N, batch_size=2, mc_batch_size=5, noise_rerun=2, noise_batch_size=1, max_new_tokens=6)
    return measure.run_measure(tiny_model, tokenizer, "tiny/random", **{**args, **kw})


def test_measure_writes_every_column_and_four_orders(tiny_model, tokenizer, tmp_dir, items):
    out = run(tiny_model, tokenizer, tmp_dir)
    papers = load_candidate_papers(N)
    opens = read_jsonl(out / OPEN_FILE)
    assert [r["paper_id"] for r in opens] == [p["paper_id"] for p in papers]
    assert all(tuple(r) == MEASURE_OPEN_KEYS for r in opens)
    for r in opens:
        assert r["finish_reason"] in ("stop", "length") and 0 <= r["n_tokens"] <= 6
        assert r["parse_class"] in PARSE_CLASSES and r["m"] + r["u"] >= 1 and 0 <= r["hr2"] <= 1
        assert r["own_first_name"] == (initial_surname(cap_words(r["names"][0])) if r["names"] else None)   # the 6-word cap
        assert r["n_names"] == len(r["names"]) and r["fa1"] in (0, 1) and r["exact"] in (0, 1)
    assert [r["batch_id"] for r in opens] == [0, 0, 1]                      # batches of 2

    mc = read_jsonl(out / MC_FILE)
    assert len(mc) == N * 4 and all(tuple(r) == MEASURE_MC_KEYS for r in mc)
    for p in papers:
        rows = [r for r in mc if r["paper_id"] == p["paper_id"]]
        assert [r["order_index"] for r in rows] == [0, 1, 2, 3]
        assert [r["order"] for r in rows] == items[p["paper_id"]]["orders"]
        assert sorted(r["correct_label"] for r in rows) == list(LETTERS4)   # the true list once in each position
        for r in rows:
            assert r["kind"] == KIND_TEAM and r["correct_label"] == LETTERS4[r["order"].index(0)]
            assert list(r["probs"]) == list(LETTERS4) and r["mass"] == pytest.approx(sum(r["probs"].values()))
            assert 0 < r["mass"] < 1 and r["chosen"] == max(r["probs"], key=r["probs"].get)
            assert r["correct"] == int(r["chosen"] == r["correct_label"])
            # the raw next-token data kept to explain a low mass: each letter token alone, the top 5 tokens
            assert set(r["letter_token_probs"]) == {v for L in LETTERS4 for v in (L, " " + L)}
            for L in LETTERS4:
                assert r["letter_token_probs"][L] + r["letter_token_probs"][" " + L] == pytest.approx(r["probs"][L], rel=1e-4)
            assert len(r["top_tokens"]) == load_config()["filter"]["measure"]["top_tokens"]
            assert all(isinstance(i, int) and isinstance(t, str) and 0 < q < 1 for i, t, q in r["top_tokens"])
            assert [q for _, _, q in r["top_tokens"]] == sorted((q for _, _, q in r["top_tokens"]), reverse=True)

    noise = read_jsonl(out / NOISE_FILE)
    assert len(noise) == 2 and all(tuple(r) == NOISE_KEYS for r in noise)
    first = {r["paper_id"]: r["generated_text"] for r in opens}
    for r in noise:                                   # greedy one at a time gives the same text as the batch
        assert r["generated_text"] == first[r["paper_id"]] and r["changed"] == 0
    card = runs.read_run_card(out)
    assert card["settings"]["mode"] == "measure" and card["settings"]["kinds"] == ["team"] and card["status"] == "started"
    assert card["expected"] == {"open": N, "noise": 2, "mc": {"team": N * 4}}
    assert card["settings"]["model_revision"] is None                      # a model built in memory has no revision
    defaults = load_config()["filter"]["measure"]                          # base.yaml: top_tokens 5, mass_check_orders 256
    assert len(card["settings"]["chat_template_sha256"]) == 64 and card["settings"]["mc_top_tokens"] == defaults["top_tokens"]
    assert card["settings"]["mass_check_orders"] == defaults["mass_check_orders"]
    assert card["settings"]["letter_mass_min"] == 0.0                      # the threshold of the tests (../conftest.py)


def test_resume_survives_a_torn_last_line_and_redoes_only_that_row(tiny_model, tokenizer, tmp_dir, items, capsys):
    out = run(tiny_model, tokenizer, tmp_dir)
    mc_before, open_before = read_jsonl(out / MC_FILE), read_jsonl(out / OPEN_FILE)
    text = (out / MC_FILE).read_text(encoding="utf-8")
    (out / MC_FILE).write_text(text[:-10], encoding="utf-8")              # the last line is cut in the middle
    (out / NOISE_FILE).unlink()
    capsys.readouterr()
    run(tiny_model, tokenizer, tmp_dir)
    printed = capsys.readouterr().out
    assert "torn last line" in printed and "1 questions to ask (11 done)" in printed
    assert "0 papers to answer (3 done)" in printed                        # the open file was complete
    mc_after = read_jsonl(out / MC_FILE)                                   # the file is clean JSON lines again
    assert len(mc_after) == len(mc_before) == N * 4
    assert mc_after[:-1] == mc_before[:-1]
    assert mc_after[-1]["paper_id"] == mc_before[-1]["paper_id"] and mc_after[-1]["order_index"] == 3
    assert mc_after[-1]["probs"] == pytest.approx(mc_before[-1]["probs"])
    assert read_jsonl(out / OPEN_FILE) == open_before
    assert len(read_jsonl(out / NOISE_FILE)) == 2                           # the noise re-run was redone


def test_noise_rerun_marks_changed_answers(tiny_model, tokenizer, tmp_dir, items, monkeypatch):
    from elm.stages.filter.measure import open as open_path
    real = open_path.generate_batch

    def noisy(model, tok, prompts, max_new_tokens=None, steer=None, batch_size=8):
        out = real(model, tok, prompts, max_new_tokens, steer, batch_size)
        if batch_size == 1:                                                 # the noise re-run answers differently
            out = [Generated(g.text + " more", g.token_ids, g.finish_reason) for g in out]
        return out

    monkeypatch.setattr(open_path, "generate_batch", noisy)
    out = run(tiny_model, tokenizer, tmp_dir, noise_rerun=3)
    noise = read_jsonl(out / NOISE_FILE)
    first = {r["paper_id"]: r["generated_text"] for r in read_jsonl(out / OPEN_FILE)}
    assert len(noise) == 3 and all(r["changed"] == 1 and r["generated_text"] != first[r["paper_id"]] for r in noise)


def test_team_b_rows_are_written_for_the_sampled_papers_only_and_resume_per_kind(tiny_model, tokenizer, tmp_dir,
                                                                                   serve_team_items, capsys):
    papers = load_candidate_papers(N)
    serve_team_items(papers, papers_b=papers[:2])                          # two of the three papers have a second draw
    out = run(tiny_model, tokenizer, tmp_dir, kinds=[KIND_TEAM, KIND_TEAM_B], noise_rerun=0)
    mc = read_jsonl(out / MC_FILE)
    team = [r for r in mc if r["kind"] == KIND_TEAM]
    team_b = [r for r in mc if r["kind"] == KIND_TEAM_B]
    assert len(team) == N * 4 and len(team_b) == 2 * 4 and len(mc) == len(team) + len(team_b)
    assert all(tuple(r) == MEASURE_MC_KEYS for r in team_b)
    assert {r["paper_id"] for r in team_b} == {p["paper_id"] for p in papers[:2]}
    for p in papers[:2]:                                                   # the same four orders, the true list once per letter
        rows = [r for r in team_b if r["paper_id"] == p["paper_id"]]
        assert [r["order_index"] for r in rows] == [0, 1, 2, 3] and sorted(r["correct_label"] for r in rows) == list(LETTERS4)
        assert all(0 < r["mass"] < 1 and r["chosen"] == max(r["probs"], key=r["probs"].get) for r in rows)
    card = runs.read_run_card(out)
    assert card["settings"]["kinds"] == ["team", "team_b"] and card["expected"]["mc"] == {"team": N * 4, "team_b": 2 * 4}
    assert set(card["settings"]["items_sha256"]) == {"team", "team_b"}
    # a resume redoes nothing of either kind
    capsys.readouterr()
    run(tiny_model, tokenizer, tmp_dir, kinds=[KIND_TEAM, KIND_TEAM_B], noise_rerun=0)
    printed = capsys.readouterr().out
    assert f"kind team: 0 questions to ask ({N * 4} done)" in printed and "kind team_b: 0 questions to ask (8 done)" in printed
    assert read_jsonl(out / MC_FILE) == mc
    # the sampled papers are not among those asked (a smoke test): team_b is asked for nobody, which is no error
    other = load_candidate_papers()[1]                                     # in file order; not among the N evenly spaced
    assert other["paper_id"] not in {p["paper_id"] for p in papers}
    serve_team_items(papers, papers_b=[other])
    out = run(tiny_model, tokenizer, tmp_dir / "none", kinds=[KIND_TEAM, KIND_TEAM_B], noise_rerun=0)
    assert runs.read_run_card(out)["expected"]["mc"] == {"team": N * 4, "team_b": 0}
    assert not [r for r in read_jsonl(out / MC_FILE) if r["kind"] == KIND_TEAM_B]
    # an empty item file is "not built": refused like a missing team file
    serve_team_items(papers, papers_b=[])
    with pytest.raises(ConfigError, match="no items for kind\\(s\\) \\['team_b'\\]"):
        run(tiny_model, tokenizer, tmp_dir / "empty", kinds=[KIND_TEAM, KIND_TEAM_B], noise_rerun=0)


def test_refusals(tiny_model, tokenizer, tmp_dir, items, monkeypatch):
    with pytest.raises(ConfigError, match="unknown multiple-choice kind"):
        run(tiny_model, tokenizer, tmp_dir, kinds=["no_such_kind"])
    with pytest.raises(ConfigError, match="orders must be between 1 and 4"):
        run(tiny_model, tokenizer, tmp_dir, n_orders=5)
    monkeypatch.setitem(measure.KINDS, KIND_TEAM, (lambda: {}, measure.KINDS[KIND_TEAM][1]))
    with pytest.raises(ConfigError, match="build_team_items"):
        run(tiny_model, tokenizer, tmp_dir)
    assert not (tmp_dir / OPEN_FILE).exists()                              # nothing was written


def test_other_settings_never_share_a_folder(tiny_model, tokenizer, tmp_dir, items):
    run(tiny_model, tokenizer, tmp_dir, noise_rerun=0, n_orders=2)
    assert len(read_jsonl(tmp_dir / MC_FILE)) == N * 2 and not (tmp_dir / NOISE_FILE).exists()
    with pytest.raises(runs.RunConfigError, match="new --tag"):
        run(tiny_model, tokenizer, tmp_dir, noise_rerun=0, n_orders=4)


def test_the_experiment_file():
    exp = load_experiment("config/experiments/filter_v3_measure.yaml", "filter")
    assert exp["backend"] == "local" and exp["model"] == "qwen3-32b" and exp["tag"] == "v3-measure"
    assert exp["papers"]["limit"] is None and exp["grid"]["kinds"] == ["team", "team_b", "coauthor"] and exp["grid"]["orders"] == 4
    assert all(k in measure.KINDS for k in exp["grid"]["kinds"])
    assert exp["grid"]["noise_rerun"] == 400 and exp["grid"]["noise_batch_size"] == 1
    assert {"batch_size", "mc_batch_size"} <= set(exp["grid"])


def test_mc_rows_are_what_the_label_stage_reads(tiny_model, tokenizer, tmp_dir, items):
    """The label stage reads probs (A-D), mass, correct_label, chosen and order (stored option per letter,
    0 = the true list) and computes a = orders won: here from the rows as written."""
    out = run(tiny_model, tokenizer, tmp_dir, noise_rerun=0)
    for line in (out / MC_FILE).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        true = r["correct_label"]
        best_false = max(v for k, v in r["probs"].items() if k != true)
        assert (r["probs"][true] > best_false) == bool(r["correct"]) or r["probs"][true] == best_false
        assert r["order"][LETTERS4.index(true)] == 0


# ── the audited defects of 2026-10-14 ────────────────────────────────────────

def test_no_resume_refuses_a_folder_that_holds_rows(tiny_model, tokenizer, tmp_dir, items):
    """--no-resume used to append: every row twice, a torn last line glued to the next row."""
    out = run(tiny_model, tokenizer, tmp_dir, noise_rerun=0, resume=False)          # an empty folder: fine
    assert len(read_jsonl(out / MC_FILE)) == N * 4 and len(read_jsonl(out / OPEN_FILE)) == N
    before = {f: (out / f).read_bytes() for f in (OPEN_FILE, MC_FILE)}
    with pytest.raises(runs.RunConfigError, match="--no-resume needs a run folder without result rows"):
        run(tiny_model, tokenizer, tmp_dir, noise_rerun=0, resume=False)
    assert {f: (out / f).read_bytes() for f in (OPEN_FILE, MC_FILE)} == before


def test_options_of_zero_are_refused_not_read_as_defaults(items):
    plan = lambda **kw: measure.plan_measure("tiny/random", **{"limit": N, **kw})   # noqa: E731
    for kw, msg in (({"limit": 0}, "--limit must be at least 1"), ({"n_orders": 0}, "between 1 and 4.*got 0"),
                    ({"batch_size": 0}, "batch_size must be at least 1"), ({"mc_batch_size": 0}, "mc_batch_size"),
                    ({"noise_batch_size": 0}, "noise_batch_size"), ({"max_new_tokens": 0}, "max_new_tokens"),
                    ({"noise_rerun": -1}, "noise_rerun must be at least 0"),
                    ({"mass_check_orders": 0}, "mass_check_orders must be at least 1"),
                    ({"top_tokens": 0}, "top_tokens must be at least 1")):
        with pytest.raises(ConfigError, match=msg):
            plan(**kw)
    with pytest.raises(ConfigError, match="--limit must be at least 1"):
        runs.default_tag(0)


def test_the_options_default_to_base_yaml_filter_measure(items, tmp_dir, monkeypatch):
    """The batch sizes, the noise re-run, the letter-mass check and the top tokens come from base.yaml
    filter.measure, never from a second default in code (audit CFG-I7); a value given overrides them, and a
    misspelt or missing key in that section is refused."""
    cfg = copy.deepcopy(load_config())
    cfg["filter"]["measure"] = mine = {"batch_size": 3, "mc_batch_size": 7, "noise_batch_size": 2, "noise_rerun": 1,
                                       "mass_check_orders": 9, "top_tokens": 4}
    monkeypatch.setattr(measure, "load_config", lambda: cfg)
    plan = measure.plan_measure("tiny/random", run_dir=tmp_dir, limit=N)
    assert {k: getattr(plan, k) for k in measure.OPTION_KEYS} == mine
    recorded = {**{k: plan.settings[k] for k in measure.OPTION_KEYS if k != "top_tokens"}, "top_tokens": plan.settings["mc_top_tokens"]}
    assert recorded == mine and plan.expected["noise"] == 1                # every option is a setting of the run
    assert measure.plan_measure("tiny/random", run_dir=tmp_dir / "b", limit=N, mc_batch_size=32).mc_batch_size == 32
    for section, msg in (({**mine, "mc_bach_size": 32}, r"base.yaml filter.measure: unknown keys \['mc_bach_size'\]"),
                         ({k: v for k, v in mine.items() if k != "top_tokens"}, r"lacks \['top_tokens'\]"),
                         ({**mine, "batch_size": 0}, "batch_size must be at least 1")):
        cfg["filter"]["measure"] = section
        with pytest.raises(ConfigError, match=msg):
            measure.plan_measure("tiny/random", run_dir=tmp_dir / "c", limit=N)
    assert not (tmp_dir / "c").exists()                                    # refused before the run folder is made


def test_batch_sizes_may_change_only_while_no_row_is_written(tiny_model, tokenizer, tmp_dir, items, monkeypatch):
    def out_of_memory(*a, **kw):
        raise RuntimeError("CUDA out of memory")
    with monkeypatch.context() as m:
        m.setattr(measure, "answer_open", out_of_memory)
        with pytest.raises(RuntimeError, match="out of memory"):
            run(tiny_model, tokenizer, tmp_dir, noise_rerun=0, batch_size=4)         # crashed before the first row
    assert runs.read_run_card(tmp_dir)["settings"]["batch_size"] == 4
    run(tiny_model, tokenizer, tmp_dir, noise_rerun=0, batch_size=1, mc_batch_size=3)   # smaller batches: allowed
    assert runs.read_run_card(tmp_dir)["settings"]["batch_size"] == 1
    with pytest.raises(runs.RunConfigError, match="batch_size"):
        run(tiny_model, tokenizer, tmp_dir, noise_rerun=0, batch_size=2, mc_batch_size=3)   # rows exist now
    with pytest.raises(runs.RunConfigError, match="max_new_tokens|decoding"):
        with monkeypatch.context() as m:                                             # only the batch sizes
            m.setattr(measure, "written_results", lambda d: {})
            run(tiny_model, tokenizer, tmp_dir, noise_rerun=0, batch_size=1, mc_batch_size=3, max_new_tokens=7)


def test_other_weights_or_another_chat_template_are_refused(tiny_model, tokenizer, tmp_dir, items, monkeypatch):
    run(tiny_model, tokenizer, tmp_dir, noise_rerun=0)
    monkeypatch.setattr(measure, "model_identity", lambda m, t: {"model_revision": None, "chat_template_sha256": "0" * 64})
    with pytest.raises(runs.RunConfigError, match="chat_template_sha256"):
        run(tiny_model, tokenizer, tmp_dir, noise_rerun=0)
    monkeypatch.setattr(measure, "model_identity", lambda m, t: {"model_revision": "abc", "chat_template_sha256": None})
    with pytest.raises(runs.RunConfigError, match="model_revision"):
        run(tiny_model, tokenizer, tmp_dir, noise_rerun=0)
