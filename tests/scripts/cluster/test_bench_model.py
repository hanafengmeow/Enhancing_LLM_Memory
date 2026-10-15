"""The speed test (scripts/cluster/bench_model.py): it reads what Step 1 asks (the v3 measure experiment's kinds and
orders, the prepared items and candidates; a wrong experiment file is refused before any model is loaded), runs
the three paths end to end on the tiny model (every batched path passes against one at a time, the diagnostics
and the estimate are printed), counts the answers that ended at <|im_end|>, adds up the Step 1 hours and names
what failed."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("bench_model", ROOT / "scripts" / "cluster" / "bench_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def inputs(bench):
    """What the bench reads for 3 papers from the real data/prepared/ (skips when it is empty)."""
    from elm.stages.prepare.results import candidates_file, mc_team_file
    if not (mc_team_file().exists() and candidates_file().exists()):
        pytest.skip("data/prepared has no team items or candidates: scripts/prepare/build_team_items.py")
    return bench.read_inputs(bench.DEFAULT_EXP, 3)


def test_the_inputs_are_what_step_1_asks(inputs):
    from elm.authorship.papers import load_candidate_papers
    from elm.stages.prepare.results import load_candidates, load_mc_coauthor, load_mc_team, load_mc_team_b
    assert list(inputs["items"]) == ["team", "team_b", "coauthor"] and inputs["n_orders"] == 4   # filter_v3_measure.yaml
    assert [p["paper_id"] for p in inputs["papers"]] == [p["paper_id"] for p in load_candidate_papers(3)]
    n = len(load_candidate_papers())
    assert inputs["full"] == {"papers": n, "orders": {"team": 4 * len(load_mc_team()), "team_b": 4 * len(load_mc_team_b()),
                                                      "coauthor": 4 * len(load_mc_coauthor())},
                              "candidate_papers": len(load_candidates())}                   # every item is of a paper asked


def test_a_wrong_experiment_file_is_refused_before_loading(bench, tmp_dir):
    from elm.common.config import ConfigError
    for grid in ("{orders: 4}", "{kinds: [team, teem]}"):
        exp = tmp_dir / "filter_x.yaml"
        exp.write_text(f"stage: filter\ngrid: {grid}\n")
        with pytest.raises(ConfigError, match="grid.kinds must name"):
            bench.read_inputs(str(exp), 3)


def test_the_bench_runs_end_to_end_on_the_tiny_model(bench, inputs, tiny_model, tokenizer, capsys):
    out = bench.run_bench(tiny_model, tokenizer, inputs, [2])                     # batch 1, the reference, is added
    assert out["recommended"] == {"letters": 2, "answers": 2, "candidates": 2}
    assert [c.name for c in out["checks"]["letters"][2]] == ["same_letter_min", "letter_prob_max_diff"]
    assert out["checks"]["letters"][1] == [] and len(out["checks"]["candidates"][1]) == 1   # cached vs uncached at batch 1
    assert all(c.passed for by_b in out["checks"].values() for cs in by_b.values() for c in cs)
    log = capsys.readouterr().out
    for line in ("model identity: {'model_revision': None", "stop ids: [151645] ['<|im_end|>']",
                 "generation_config.eos_token_id: 151645", "letters    batch   2:", "same_letter_min 1 (min 0.99) PASS",
                 "answers    batch   1:", "ended at <|im_end|> (151645)", "reference:", "logp_per_token_max_diff",
                 "letter mass at batch 1", "  team: mean", "  coauthor:", "batch sizes to use",
                 f"estimate of Step 1 ({inputs['full']['papers']:,} papers", "noise re-run: 400 x", "gap candidates",
                 "RESULT: PASS"):
        assert line in log, line


def test_answers_that_ended_at_im_end_are_counted(bench, tokenizer):
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    answers = [SimpleNamespace(finish_reason="stop", stop_token_id=im_end, n_tokens=10),
               SimpleNamespace(finish_reason="stop", stop_token_id=tokenizer.pad_token_id, n_tokens=4),
               SimpleNamespace(finish_reason="length", stop_token_id=None, n_tokens=96)]
    assert bench.answer_stops(answers, tokenizer) == ("finish {'length': 1, 'stop': 2}; 1 of 3 ended at <|im_end|> "
                                                      "(151645); 37 new tokens on average")


def test_the_estimate_adds_up_step_1_at_the_batch_sizes_to_use(bench, capsys):
    inputs = {"exp_file": "x.yaml", "grid": {"noise_rerun": 400, "noise_batch_size": None, "batch_size": 16, "mc_batch_size": 32},
              "full": {"papers": 9108, "orders": {"team": 36432, "team_b": 2000}, "candidate_papers": 9108}}
    per_item = {"letters": {1: 0.16, 32: 0.01}, "answers": {1: 2.0, 8: 0.5}, "candidates": {1: 1.0, 8: 0.3}}
    bench.print_estimate(inputs, per_item, {"letters": 32, "answers": 8, "candidates": 8},
                         {"noise_rerun": 0, "noise_batch_size": 1}, None)
    log = capsys.readouterr().out
    assert "letters 32, answers 8, candidates 8 | x.yaml has mc_batch_size 32 (letters), batch_size 16 (answers)" in log
    assert "open answers: 9,108 x 0.5000 s = 1.26 h (batch 8)" in log
    assert "multiple choice (team 36,432, team_b 2,000 orders): 38,432 x 0.0100 s = 0.11 h (batch 32)" in log
    assert "noise re-run: 400 x 2.0000 s = 0.22 h (batch 1)" in log          # noise_batch_size null: base.yaml's 1
    assert "Step 1 in all: 1.59 h" in log and "gap candidates (segment 2's second job): 9,108 papers x 0.3000 s = 0.76 h" in log
    bench.print_estimate(inputs, per_item, {"letters": 32, "answers": None, "candidates": None},
                         {"noise_rerun": 0, "noise_batch_size": 1}, None)
    log = capsys.readouterr().out
    assert "open answers: 9,108 x ? (batch None not measured or did not fit)" in log and "Step 1 in all: nan h" in log
    assert "gap candidates" not in log


def test_the_result_line_names_what_failed(bench, capsys):
    from elm.llm.batching import Check
    ok, bad = Check("same_answer_min", 1.0, 0.9, True, ""), Check("same_answer_min", 0.5, 0.9, False, "")
    bench.print_result({"answers": {1: [], 8: [ok]}, "letters": {1: [], 32: None}})
    assert "RESULT: FAIL: letters batch 32 (does not fit)" in capsys.readouterr().out
    bench.print_result({"answers": {1: [], 8: [bad]}})
    assert "RESULT: FAIL: answers batch 8 (same_answer_min)" in capsys.readouterr().out
    bench.print_result({"answers": {1: [], 8: [ok]}})
    assert "RESULT: PASS" in capsys.readouterr().out
