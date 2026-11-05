"""E4 (stages/analysis/vector_states.py): the tune contrasts projected on stored vectors, split into known papers,
unknown papers that chose the same false team, and the other unknown papers; the worked example of the module (a "what
I pick" direction puts the consistent-wrong unknown paper below 0.5); the skips and the refusal of a tune paper without
a label."""

import json

import numpy as np
import pytest
import torch

from elm.stages.analysis import pipeline, vector_states
from elm.stages.analysis.inputs import SkipEntry
from elm.stages.analysis.results import entry_file
from elm.stages.vectors.results import REAL, SHUFFLED, STATES_FILE, diffs_file, save_vector

N_LAYERS, D = 2, 4


def vectors_run(folder, ids, groups, signs, model="Qwen/Qwen3-32B", status="complete", diffs=None):
    """A vectors run folder: the real mean vector e0 and a shuffled vector e1 at every layer; each tune paper's
    contrast pos - neg = sign * e0; with ``diffs`` ({paper_id: (group, [N_LAYERS, D] difference)}) also the build papers'
    differences file (E7 reads it), the card recording the method c1 and no diffs_run."""
    folder.mkdir(parents=True)
    e0, e1 = torch.zeros(N_LAYERS, D), torch.zeros(N_LAYERS, D)
    e0[:, 0], e1[:, 1] = 1, 1
    save_vector(folder, e0, torch.ones(N_LAYERS), "c1", REAL, "mean", 0, 3)
    save_vector(folder, e1, torch.ones(N_LAYERS), "c1", SHUFFLED, "mean", 1, 3)
    pos = torch.stack([s * e0 for s in signs]).to(torch.bfloat16)
    torch.save({"paper_ids": ids, "groups": groups, "pos": pos, "neg": torch.zeros_like(pos), "position": "letter"},
               folder / STATES_FILE)
    if diffs:
        torch.save({"paper_ids": list(diffs), "groups": [g for g, _ in diffs.values()], "skipped": [], "n_fallback": 0,
                    "position": "letter", "diff": torch.stack([torch.as_tensor(d, dtype=torch.float32) for _, d in diffs.values()]).to(torch.bfloat16)},
                   diffs_file(folder, "c1"))
    (folder / "run.json").write_text(json.dumps({"run_id": folder.name, "model": model, "status": status,
                                                 "settings": {"method": "c1", "diffs_run": None}}))
    return folder


def test_subsets_read_the_stored_flag_as_text_or_bool():
    m = vector_states.subsets(["known", "unknown", "unknown", "recalled"], [False, "True", False, True])
    assert m[vector_states.KNOWN_SUBSET].tolist() == [True, False, False, False]
    assert m[vector_states.UNKNOWN_PICKS_FALSE].tolist() == [False, True, False, False]
    assert m[vector_states.UNKNOWN_OTHER].tolist() == [False, False, True, False]
    assert (vector_states.KNOWN_SUBSET, vector_states.UNKNOWN_PICKS_FALSE, vector_states.UNKNOWN_OTHER) == (
        "known", "unknown_same_false_team", "unknown_other")


def test_bootstrap_interval_of_a_constant_share_is_that_share():
    rng = np.random.default_rng(0)
    assert vector_states.bootstrap_interval(np.array([True] * 5), 100, rng, 0.95) == (1.0, 1.0)
    low, high = vector_states.bootstrap_interval(np.array([], dtype=bool), 100, rng, 0.95)
    assert np.isnan(low) and np.isnan(high)


def test_bootstrap_interval_is_the_one_drawn_before_the_shared_helper():
    """E4's interval through authorship/metrics/nonparametric equals its former code (one draw of all resamples,
    np.percentile at 2.5 and 97.5) bit for bit, and leaves the generator where that code left it, so the finished E4
    run of 2026-10-17 (n_bootstrap 2000, subsets up to 566 papers) rebuilds the same."""
    rng = np.random.default_rng(5)
    for n in (1, 3, 94, 566, 1200):
        positive = rng.random(n) < rng.random()
        old, new = np.random.default_rng(n), np.random.default_rng(n)
        shares = positive[old.integers(0, n, size=(2000, n))].mean(axis=1)
        expected = (float(np.percentile(shares, 2.5)), float(np.percentile(shares, 97.5)))
        assert vector_states.bootstrap_interval(positive, 2000, new, 0.95) == expected
        assert old.integers(0, 10**9) == new.integers(0, 10**9)


def test_e4_a_what_i_pick_direction_puts_the_consistent_wrong_unknown_below_half(toy_inputs, tmp_path):
    """The toy known papers p_near and p_refuse contrast along +e0; the toy unknown paper p_dflt1 (a = 1, the same false
    team chosen in 3 orders: consistent_wrong) along -e0, as a "what I pick" direction predicts. The states file holds
    the groups as a vectors run before 2026-10-18 stored them (target / control): they are read as known / unknown."""
    run = vectors_run(tmp_path / "vec", ["p_near", "p_refuse", "p_dflt1"], ["target", "target", "control"], [1, 1, -1])
    toy_inputs.vectors_runs = [str(run)]
    assert bool(toy_inputs.labels().set_index("paper_id").loc["p_dflt1", "mc_team_consistent_wrong"])
    t = vector_states.e4(toy_inputs).tables[entry_file("E4")]
    real = t[(t["vector"] == "mean") & (t["layer"] == 1)].set_index("subset")
    assert real.loc["known", "separation"] == 1.0 and real.loc["known", "n"] == 2
    assert real.loc["unknown_same_false_team", "separation"] == 0.0
    assert real.loc["unknown_same_false_team", "mean_projection"] == pytest.approx(-1.0)
    assert real.loc["unknown_other", "n"] == 0 and np.isnan(real.loc["unknown_other", "separation"])
    shuffled = t[(t["kind"] == SHUFFLED) & (t["subset"] == "known")]
    assert (shuffled["separation"] == 0.0).all()                 # e1 is orthogonal: projection 0, not positive
    assert len(t) == N_LAYERS * 2 * 3                            # layers x vectors x subsets


def test_e4_skips_without_a_vectors_run_and_refuses_an_unlabelled_tune_paper(toy_inputs, tmp_path):
    with pytest.raises(SkipEntry, match="no vectors run"):
        vector_states.e4(toy_inputs)
    run = vectors_run(tmp_path / "vec", ["p_near", "p_other"], ["known", "unknown"], [1, 1])
    toy_inputs.vectors_runs = [str(run)]
    with pytest.raises(SkipEntry, match="no label"):
        vector_states.e4(toy_inputs)


def test_check_vectors_runs_refuses_an_incomplete_run_and_another_model(tmp_path):
    ok = vectors_run(tmp_path / "ok", ["p_near"], ["known"], [1])
    running = vectors_run(tmp_path / "running", ["p_near"], ["known"], [1], status="running")
    other = vectors_run(tmp_path / "other", ["p_near"], ["known"], [1], model="meta-llama/Llama-3-8B")
    good, problems = pipeline.check_vectors_runs([str(ok), str(running), str(other)], "Qwen/Qwen3-32B")
    assert len(good) == 1 and set(problems) == {str(running), str(other)}
    assert "complete" in problems[str(running)] and "model" in problems[str(other)]


def test_the_interval_ends_are_exact_quantiles_not_two_sided():
    """quantiles(0.95) is exactly (0.025, 0.975); nonparametric.two_sided(0.95) gives 0.025000000000000022, which would
    move E4's interpolated ends in the last digits (review of 2026-10-27, R4)."""
    from elm.authorship.metrics.nonparametric import two_sided

    assert vector_states.quantiles(0.95) == (0.025, 0.975)
    assert two_sided(0.95) != (0.025, 0.975) and vector_states.quantiles(0.9) == (0.05, 0.95)
    # a case where the two give other ends: 14 papers (seed 3), 2000 resamples (seed 1); the interval uses the exact ones
    positive = np.random.default_rng(3).random(14) < 0.4
    low, high = vector_states.bootstrap_interval(positive, 2000, np.random.default_rng(1), 0.95)
    assert (low, high) == (0.21250000000000008, 0.7142857142857143) != (0.21250000000000313, 0.7142857142857143)
