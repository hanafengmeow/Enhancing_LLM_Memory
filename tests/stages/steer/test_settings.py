"""One setting as data and the grid of a run (elm.stages.steer.settings): ids, cells, the alphas per layer,
the full product, the controls per cell, a continued grid, the errors; and the direction and strength of every
setting: random draws, the vectors read by kind from a toy vectors run, the sign and the layer, alpha_abs, and
one push for a batch of settings."""

import pytest

torch = pytest.importorskip("torch")

from elm.common.config import ConfigError  # noqa: E402
from elm.common.runs import UpstreamError  # noqa: E402
from elm.stages.steer import settings as st  # noqa: E402
from elm.stages.steer.results import BASELINE  # noqa: E402
from elm.stages.steer.settings import Setting, expand_grid  # noqa: E402
from elm.stages.vectors.results import load_vectors, natural_norms  # noqa: E402

N_LAYERS, HIDDEN = 3, 32
REFERENCE = {"method": "c1", "aggregation": "mean"}

GRID = {"methods": ["c1", "c2"], "aggregations": ["mean", "wmean", "median", "pca"], "layers": "every_4th",
        "alphas": "multiples", "alpha_multiples": [0.5, 1, 2, 4], "positions": ["p1_and_generated"], "signs": [1],
        "n_random_controls": 10, "n_shuffled_controls": 0}


def test_setting_ids_and_round_trip():
    s = Setting("real", "c1", "mean", 0, 28, 0.08, "p1_and_generated", 1)
    assert s.setting_id == "real-c1-mean-L28-a0.08-p1gen-plus" and s.cell == (28, 0.08, "p1_and_generated") and not s.is_control
    assert Setting("random", "none", "none", 7, 28, 0.08, "p1_and_generated", 1).setting_id == "random-s7-L28-a0.08-p1gen-plus"
    assert Setting("shuffled", "c1", "mean", 3, 28, 0.08, "all", -1).setting_id == "shuffled-c1-s3-L28-a0.08-all-minus"
    assert Setting("real", "c2", "pca", 0, 4, 0.1234567, "generated_only", 1).setting_id == "real-c2-pca-L4-a0.1235-gen-plus"
    assert Setting.from_dict(s.to_dict()) == s and s.to_dict()["setting_id"] == s.setting_id
    assert st.baseline_dict()["setting_id"] == BASELINE and st.baseline_dict()["layer"] == -1
    for bad in (dict(kind="other"), dict(sign=2), dict(position="everywhere"), dict(position="generated")):   # the pre-v3 name is refused
        with pytest.raises(ValueError):
            Setting(**{**dict(kind="real", method="c1", aggregation="mean", seed=0, layer=1, alpha=0.1, position="all", sign=1), **bad})


def test_layers_and_alphas():
    assert st.parse_layers("every_4th", 10) == [0, 4, 8] and st.parse_layers("all", 3) == [0, 1, 2]
    assert st.parse_layers(["0", "2"], 3) == [0, 2] and st.parse_layers("1 2", 3) == [1, 2] and st.parse_layers(2, 3) == [2]
    assert st.parse_layers(["every_4th"], 10) == [0, 4, 8] and st.parse_layers(["all"], 2) == [0, 1]       # as the command line gives it
    with pytest.raises(ConfigError, match="do not exist"):
        st.parse_layers([5], 3)
    rel = {0: 0.1, 4: 0.2}
    assert st.layer_alphas([0, 4], "multiples", [0.5, 1, 2, 4], rel) == {0: [0.05, 0.1, 0.2, 0.4], 4: [0.1, 0.2, 0.4, 0.8]}
    assert st.layer_alphas([0, 4], [0.3], [1], None) == {0: [0.3], 4: [0.3]}                   # explicit alphas need no norm
    with pytest.raises(ConfigError, match="relative norm"):
        st.layer_alphas([0], "multiples", [1], None)


def test_the_grid_of_a_run_is_checked_and_takes_the_flags():
    """Audit CFG-C1 and STR-S8: every key of the experiment's grid is one the stage reads (a misspelt one is refused,
    never replaced by a default); the command-line flags replace their keys (the script holds no logic); base.yaml
    steer holds the defaults and is checked too."""
    g = st.merge_grid({"methods": ["c1"], "layers": "every_4th", "keep": {"metric": "margin_all"}}, layers=["0", "8"], positions=["all"])
    assert g == {"methods": ["c1"], "layers": ["0", "8"], "keep": {"metric": "margin_all"}, "positions": ["all"]}
    assert st.merge_grid(None) == {}
    with pytest.raises(ConfigError, match=r"unknown keys \['n_shuffled_control'\]"):
        st.merge_grid({"n_shuffled_control": 10})
    d = st.steer_defaults()
    assert set(d) == set(st.STEER_KEYS) and d["position"] == "p1_and_generated" and d["alpha_reference"] == REFERENCE
    assert d["rerun_cut_off"] is None and d["signs"] == [1] and d["alphas"] == "multiples"


def test_expand_grid_counts_and_controls():
    rel = {L: 0.1 for L in range(64)}
    grid = expand_grid(GRID, 64, rel)
    real = [s for s in grid if not s.is_control]
    cells = {s.cell for s in real}
    assert len(real) == 2 * 4 * 16 * 4 and len(cells) == 16 * 4                              # plan v3: 512 real settings
    assert len(grid) == len(real) + 10 * len(cells)                                           # 10 random directions per cell
    assert len({s.setting_id for s in grid}) == len(grid)
    assert all(s.kind == "random" and s.sign == 1 and s.seed in range(1, 11) for s in grid if s.is_control)
    assert grid[0].setting_id == "real-c1-mean-L0-a0.05-p1gen-plus"
    with_shuffled = expand_grid({**GRID, "layers": [0], "n_shuffled_controls": 2, "signs": [1, -1]}, 64, rel)
    sh = [s for s in with_shuffled if s.kind == "shuffled"]
    assert len(sh) == 2 * 2 * 4 and {s.method for s in sh} == {"c1", "c2"} and {s.aggregation for s in sh} == {"mean"}
    assert sum(s.sign == -1 for s in with_shuffled) == 2 * 4 * 4                              # -v only for the real vectors
    assert expand_grid({"methods": [], "aggregations": [], "layers": [0]}, 3, {0: 1.0}) == []
    with pytest.raises(ValueError, match="positions must be"):
        expand_grid({**GRID, "layers": [0], "positions": ["everywhere"]}, 64, rel)
    for key in ("methods", "aggregations", "layers"):                                           # no default for what is pushed
        with pytest.raises(ConfigError, match=key):
            expand_grid({k: v for k, v in GRID.items() if k != key}, 64, rel)
    # the test run (docs/experiment_design.md step 7): a fresh grid with ``settings`` is cut to the one real +v setting named
    # plus the controls of its cell (the baseline is run by the pipeline, outside the grid); an unknown id is refused
    one = expand_grid({**GRID, "settings": ["real-c1-mean-L0-a0.05-p1gen-plus"], "n_shuffled_controls": 1, "signs": [1, -1]}, 64, rel)
    assert [s.setting_id for s in one] == ["real-c1-mean-L0-a0.05-p1gen-plus", *[f"random-s{k}-L0-a0.05-p1gen-plus" for k in range(1, 11)],
                                           "shuffled-c1-s1-L0-a0.05-p1gen-plus"]                   # no -v, no c2 shuffled, one cell
    with pytest.raises(ConfigError, match="does not expand to"):
        expand_grid({**GRID, "settings": ["real-c1-mean-L0-a0.05-p1gen-plus", "real-c1-mean-L9-a0.05-p1gen-plus"]}, 64, rel)
    with pytest.raises(ConfigError, match="does not expand to"):                                   # -v is never a real +v setting
        expand_grid({**GRID, "settings": ["real-c1-mean-L0-a0.05-p1gen-minus"], "signs": [1, -1]}, 64, rel)
    defaults = expand_grid({"methods": ["c1"], "aggregations": ["mean"], "layers": [0]}, 64, rel)   # base.yaml's alphas, position, sign, controls
    assert len(defaults) == 4 + 4 * 10 and {s.position for s in defaults} == {"p1_and_generated"} and {s.sign for s in defaults} == {1}


def test_expand_grid_continues_the_kept_settings():
    base = [Setting("real", "c1", "mean", 0, 8, 0.2, "p1_and_generated", 1), Setting("real", "c2", "pca", 0, 12, 0.4, "p1_and_generated", 1),
            Setting("real", "c1", "wmean", 0, 8, 0.2, "p1_and_generated", 1)]
    grid = expand_grid({"positions": ["p1_and_generated", "assistant_turn", "generated_only", "all"], "positions_for_top": 2,
                        "signs": [1, -1], "n_random_controls": 1, "n_shuffled_controls": 1}, 64, None, base)
    real = [s for s in grid if not s.is_control]
    assert len(real) == 2 * 4 * 2 + 1 * 1 * 2                                                 # top 2 get every position
    assert {s.position for s in real if s.aggregation == "wmean"} == {"p1_and_generated"}
    assert {s.sign for s in real} == {1, -1} and {s.layer for s in real} == {8, 12}
    cells = {s.cell for s in real}
    assert sum(s.kind == "random" for s in grid) == len(cells)
    shuffled = [s for s in grid if s.kind == "shuffled"]                                     # one per cell, of the cell's own method
    assert len(shuffled) == len(cells) and {(s.layer, s.method) for s in shuffled} == {(8, "c1"), (12, "c2")}
    only = expand_grid({"settings": [base[1].setting_id], "signs": [1], "n_random_controls": 0}, 64, None, base)
    assert [s.setting_id for s in only] == [base[1].setting_id]
    with pytest.raises(ConfigError, match="does not hold"):                                     # audit STE-F3: no silent empty grid
        expand_grid({"settings": ["real-c1-mean-L9-a0.1-p1gen-plus"]}, 64, None, base)


def test_a_cell_gets_the_shuffled_controls_of_its_own_methods_only():
    """Plan v3 section 1.6 (audit STE-F8, CFG-M1): a cell with only c1 vectors gets c1's shuffled controls, a cell
    with c1 and c2 vectors both methods'; the shuffled aggregation is the vectors stage's."""
    from elm.stages.vectors.results import SHUFFLED_AGGREGATION
    base = [Setting("real", "c1", "mean", 0, 4, 0.1, "all", 1), Setting("real", "c1", "pca", 0, 8, 0.2, "all", 1),
            Setting("real", "c2", "mean", 0, 8, 0.2, "all", 1)]
    grid = expand_grid({"n_random_controls": 2, "n_shuffled_controls": 3}, 64, None, base)
    sh = [s for s in grid if s.kind == "shuffled"]
    assert sorted((s.layer, s.method) for s in sh) == [(4, "c1")] * 3 + [(8, "c1")] * 3 + [(8, "c2")] * 3
    assert {s.aggregation for s in sh} == {SHUFFLED_AGGREGATION} and sum(s.kind == "random" for s in grid) == 2 * 2


def test_a_kept_setting_keeps_its_own_position_unless_the_grid_names_positions():
    """Screen B keeps a setting at position ``all``; the tune run (no positions in its grid, signs [1, -1])
    and the test run (one setting, signs [1, -1]) re-run it at ``all``, not at the default position."""
    at_all = Setting("real", "c1", "wmean", 0, 0, 0.006, "all", 1)
    at_p1 = Setting("real", "c2", "median", 0, 0, 0.0016, "p1_and_generated", 1)
    control = Setting("random", "none", "none", 3, 0, 0.006, "all", 1)                     # a spread-kept control
    tune = expand_grid({"signs": [1, -1], "n_random_controls": 1, "n_shuffled_controls": 1}, 64, None, [at_all, at_p1])
    real = [s for s in tune if not s.is_control]
    assert [(s.position, s.sign) for s in real] == [("all", 1), ("all", -1), ("p1_and_generated", 1), ("p1_and_generated", -1)]
    assert {s.cell for s in tune if s.is_control} == {at_all.cell, at_p1.cell}             # the controls follow the cells
    test = expand_grid({"settings": [at_all.setting_id], "signs": [1, -1], "n_random_controls": 0}, 64, None, [at_all, at_p1])
    assert [(s.setting_id, s.position) for s in test] == [(at_all.setting_id, "all"), (at_all.setting_id.replace("plus", "minus"), "all")]
    own = expand_grid({"n_random_controls": 0}, 64, None, [at_all, control])                 # no signs either: each as kept
    assert [(s.position, s.sign, s.kind) for s in own] == [("all", 1, "real"), ("all", 1, "random")]
    cross = expand_grid({"positions": ["p1_and_generated", "generated_only"], "n_random_controls": 0}, 64, None, [at_all])
    assert [s.position for s in cross] == ["p1_and_generated", "generated_only"]            # positions named: the cross product


# ── the directions and strengths ─────────────────────────────────────────────

def test_random_directions_are_unit_and_seeded():
    r = st.random_direction(7, N_LAYERS, HIDDEN)
    assert r.shape == (N_LAYERS, HIDDEN) and torch.allclose(r.norm(dim=-1), torch.ones(N_LAYERS), atol=1e-5)
    assert torch.equal(r, st.random_direction(7, N_LAYERS, HIDDEN)) and not torch.allclose(r, st.random_direction(8, N_LAYERS, HIDDEN))


def test_load_directions_reads_vectors_by_kind(toy):
    dirs = st.load_directions([str(toy.vectors)], "qwen3-0.6b", True, REFERENCE)
    assert dirs.n_layers == N_LAYERS and dirs.d == HIDDEN and dirs.methods == ["c1"]
    assert dirs.typical == {0: 4.0, 1: 8.0, 2: 16.0}
    nat = natural_norms(toy.vectors, "mean")
    assert dirs.relative_norm == pytest.approx({L: nat[L] / dirs.typical[L] for L in range(N_LAYERS)})
    stored = {v["file"]: v["vector"] for v in load_vectors(toy.vectors)}
    real = Setting("real", "c1", "pca", 0, 1, 0.5, "p1_and_generated", -1)
    assert torch.allclose(dirs.vector(real), -stored["vectors_pca.pt"][1]) and dirs.alpha_abs(real) == pytest.approx(4.0)
    shuffled = Setting("shuffled", "c1", "mean", 2, 2, 0.25, "all", 1)
    assert torch.allclose(dirs.vector(shuffled), stored["vectors_shuffled2.pt"][2]) and dirs.alpha_abs(shuffled) == pytest.approx(4.0)
    random = Setting("random", "none", "none", 3, 0, 1.0, "all", 1)
    assert torch.allclose(dirs.vector(random), st.random_direction(3, N_LAYERS, HIDDEN)[0])
    with pytest.raises(KeyError, match="no stored vector"):
        dirs.vector(Setting("real", "c2", "mean", 0, 0, 1.0, "all", 1))
    wanted = [real, shuffled, random, Setting("shuffled", "c1", "mean", 3, 2, 0.25, "all", 1), Setting("real", "c2", "mean", 0, 0, 1.0, "all", 1)]
    assert dirs.missing(wanted) == [wanted[3].setting_id, wanted[4].setting_id]               # seed 3 > the run's 2 shuffled; no c2 run
    with pytest.raises(UpstreamError, match="made with"):
        st.load_directions([str(toy.vectors)], "qwen3-32b", False, REFERENCE)
    with pytest.raises(UpstreamError, match="at least one"):
        st.load_directions([], "qwen3-0.6b", True, REFERENCE)


def test_one_push_for_a_batch_of_settings(toy):
    dirs = st.load_directions([str(toy.vectors)], "qwen3-0.6b", True, REFERENCE)
    a = Setting("real", "c1", "mean", 0, 1, 0.5, "p1_and_generated", 1)
    b = Setting("random", "none", "none", 1, 1, 2.0, "p1_and_generated", 1)
    steer = dirs.steer([a, b], repeats=3)
    assert steer.layer == 1 and steer.mode == "p1_and_generated" and steer.vectors.shape == (6, HIDDEN)
    assert steer.alpha_abs.tolist() == pytest.approx([4.0] * 3 + [16.0] * 3)
    assert torch.allclose(steer.vectors[0], dirs.vector(a)) and torch.allclose(steer.vectors[5], dirs.vector(b))
    with pytest.raises(ValueError, match="one layer"):
        dirs.steer([a, Setting("real", "c1", "mean", 0, 2, 0.5, "p1_and_generated", 1)])
