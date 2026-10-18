"""The selection of the known build papers in the vectors pipeline (elm.stages.vectors.pipeline.build_selection, tight_known,
the ``papers`` section of an experiment: ``bins`` and ``group_column``, the vector sources of the steering pilot, user
2026-10-15) and the pilot's experiment files."""

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from elm.common import runs  # noqa: E402
from elm.common.config import ConfigError, load_config  # noqa: E402
from elm.stages.vectors import pipeline  # noqa: E402
from elm.stages.vectors.diffs import diffs_file, load_collected  # noqa: E402
from elm.stages.vectors.results import (MANIFEST_COLUMNS, load_build_false_lists, load_manifest, load_states,  # noqa: E402
                                        load_vectors)

from .conftest import POOL_N_BUILD  # noqa: E402
from .test_pipeline import POOL_GRID, patched_pool  # noqa: E402, F401


def test_build_selection_reads_the_papers_section():
    """papers.bins and papers.group_column (the pilot's vector sources): all bins = None, a list in prepare.bins order,
    the default column ``group``; an unknown, repeated or empty bins list and another column are refused."""
    bins = list(load_config()["prepare"]["bins"])
    assert pipeline.build_selection(None, bins) == ("group", None)
    assert pipeline.build_selection({"bins": "all"}, bins) == ("group", None)
    assert pipeline.build_selection({"bins": ["3-4", "0-2"], "group_column": "group_tight"}, bins) == ("group_tight", ["0-2", "3-4"])
    for bad in ({"bins": ["0-2", "0-3"]}, {"bins": ["0-2", "0-2"]}, {"bins": []}, {"bins": "0-2"}):
        with pytest.raises(ConfigError, match="papers.bins"):
            pipeline.build_selection(bad, bins)
    with pytest.raises(ConfigError, match="papers.group_column"):
        pipeline.build_selection({"group_column": "group_loose"}, bins)
    with pytest.raises(ConfigError, match=r"unknown keys \['parts'\]"):
        pipeline.build_selection({"parts": ["build"]}, bins)


def test_known_build_papers_are_selected_by_the_tightened_column_and_by_bins(patched_pool, tmp_dir, pool_papers, monkeypatch, capsys):
    """The pilot's sources b and c (user, 2026-10-15): with ``papers.group_column: group_tight`` only the known build papers
    that are known in the label run's ``group_tight`` column build the vector (the pool split: 4 of its 6 known build
    papers, two are ``notsure`` under the tightened rule); with ``papers.bins`` only those bins. The pool of false
    lists stays every build paper (the notsure two may still be sources), the tune states and the held-out papers
    do not change; run.json, manifest.csv and the README record the selection; another selection in the same folder,
    an unknown bin, an empty selection and a label run without the column are refused before the model loads."""
    from .conftest import POOL_MARGINS, POOL_OUTCOMES, POOL_PARTS, _runs
    tight = ["known"] * 4 + ["notsure"] * 2 + ["known", "unknown"]
    r = _runs(tmp_dir, monkeypatch, pool_papers, name="tight", parts=POOL_PARTS, margins=POOL_MARGINS, outcomes=POOL_OUTCOMES,
              tight=tight)
    out = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(r.dir / "tight_b"), split_tag="tight", grid=POOL_GRID,
                               papers={"limit": None, "group_column": "group_tight", "bins": "all"})
    card = runs.read_run_card(out)
    kept, build_ids = [p["paper_id"] for p in pool_papers[:4]], {p["paper_id"] for p in pool_papers[:POOL_N_BUILD]}
    assert card["n_papers"] == 4 and card["settings"]["group_column"] == "group_tight" and card["settings"]["bins"] == "all"
    recs = load_build_false_lists(out)
    assert list(recs) == kept and load_collected(diffs_file(out, "c1"))["paper_ids"] == kept
    assert all(set(rec["sources"]) <= build_ids - {pid} for pid, rec in recs.items())      # the pool: every build paper
    m = load_manifest(out)
    assert tuple(m.columns) == MANIFEST_COLUMNS and (m["group_column"] == "group_tight").all() and (m["bins"] == "all").all()
    assert (m["n_papers"] == 4).all() and all(v["n_papers"] == 4 for v in load_vectors(out))
    assert card["n_held_out_papers"] == 2 and load_states(out)["groups"] == ["known", "unknown"]   # tune: the split's own groups
    text = (out / "README.md").read_text(encoding="utf-8")
    assert "Build papers: 4 (known papers under `group_tight` in bins all of the build part)" in text and "whole build part" in text
    assert "known papers under `group_tight` in bins all" in card["one_line_result"]
    printed = capsys.readouterr().out
    assert "4 known build papers (column group_tight, bins all; 4 with false lists from a pool of 6 build papers" in printed
    # source c: one bin group; the pool papers fall in real bins, so the count follows the bins chosen
    bins = list(load_config()["prepare"]["bins"])
    chosen = [b for b in bins if b in {p["citation_bin"] for p in pool_papers[:4]}][:1]
    want = [p["paper_id"] for p in pool_papers[:4] if p["citation_bin"] in chosen]
    out_c = pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(r.dir / "tight_c"), split_tag="tight", grid=POOL_GRID,
                                 papers={"group_column": "group_tight", "bins": chosen})
    card_c = runs.read_run_card(out_c)
    assert card_c["n_papers"] == len(want) and card_c["settings"]["bins"] == chosen
    assert load_collected(diffs_file(out_c, "c1"))["paper_ids"] == want and (load_manifest(out_c)["bins"] == chosen[0]).all()
    assert f"bins {chosen[0]}" in card_c["one_line_result"]
    # another selection in the same folder is another run; the other refusals; all before the model loads
    import elm.llm.loading
    monkeypatch.setattr(elm.llm.loading, "load_model", lambda hf_id: pytest.fail("the model must not be loaded"))
    with pytest.raises(runs.RunConfigError, match="group_column"):
        pipeline.run_vectors("c1", model="qwen3-0.6b", run_dir=str(r.dir / "tight_b"), split_tag="tight", grid=POOL_GRID)
    with pytest.raises(runs.UpstreamError, match="no known build paper under column 'group_tight' in bins 4097\\+"):
        pipeline.run_vectors("c1", model="qwen3-0.6b", split_tag="tight", grid=POOL_GRID,
                             papers={"group_column": "group_tight", "bins": ["4097+"]})
    with pytest.raises(ConfigError, match="papers.bins holds unknown"):
        pipeline.run_vectors("c1", model="qwen3-0.6b", split_tag="tight", grid=POOL_GRID, papers={"bins": ["0-1"]})
    labels = pd.read_csv(r.label / "paper_labels.csv")                       # a label run without the column
    labels.drop(columns=["group_tight"]).to_csv(r.label / "paper_labels.csv", index=False)
    with pytest.raises(runs.UpstreamError, match="has no column 'group_tight'"):
        pipeline.run_vectors("c1", model="qwen3-0.6b", split_tag="tight", grid=POOL_GRID, papers={"group_column": "group_tight"})


def test_the_pilot_experiment_files_pass_the_checks():
    """The five vector sources of the pilot (a, b, c_low, c_mid, c_high) and the one steer file run once per source."""
    from elm.common.config import load_experiment
    from elm.stages.steer import pipeline as steer
    bins = list(load_config()["prepare"]["bins"])
    want = {"a": ("group", None), "b": ("group_tight", None), "c_low": ("group_tight", bins[:5]),
            "c_mid": ("group_tight", bins[5:9]), "c_high": ("group_tight", bins[9:])}
    for source, selection in want.items():
        f = f"config/experiments/vectors_v3_pilot_{source}.yaml"
        pipeline.check_experiment(f)
        exp = load_experiment(f, "vectors")
        assert exp["tag"] == f"v3_pilot_{source}" and exp["split"] == "v2-pilot" and exp["grid"]["method"] == "c1"
        assert exp["label_run"] == "label/2026-10-15_qwen3-32b_v3_pilot" and exp["grid"]["aggregations"] == ["mean", "median", "pca"]
        assert pipeline.build_selection({k: v for k, v in exp["papers"].items() if k != "limit"}, bins) == selection
    steer.check_experiment("config/experiments/steer_v3_pilot.yaml")
    assert load_experiment("config/experiments/steer_v3_pilot.yaml", "steer")["split"] == "v2-pilot"


def test_a_grid_with_the_old_key_name_still_loads(tmp_dir):
    """vectors.n_states_controls was renamed n_states_unknown on 2026-10-18 (the groups' new names): an experiment file
    of a finished run that still names the old key passes the checks and gives the same setting; naming both is
    refused, and so is a misspelt key."""
    old = tmp_dir / "vectors_old.yaml"
    old.write_text("stage: vectors\ngrid:\n  n_states_controls: 7\n", encoding="utf-8")
    pipeline.check_experiment(old)
    assert pipeline.run_settings_of({"n_states_controls": 7})["n_states_unknown"] == 7
    assert pipeline.run_settings_of({"n_states_unknown": 7})["n_states_unknown"] == 7
    with pytest.raises(ConfigError, match="names one setting twice"):
        pipeline.run_settings_of({"n_states_controls": 7, "n_states_unknown": 5})
    # a run continued after the rename: its stored settings are compared under today's key (runs.check_settings)
    assert pipeline.recorded_settings({"step": "vectors", "n_states_controls": 200}) == {"step": "vectors", "n_states_unknown": 200}
    bad = tmp_dir / "vectors_bad.yaml"
    bad.write_text("stage: vectors\ngrid:\n  n_states_control_papers: 7\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="n_states_control_papers"):
        pipeline.check_experiment(bad)


def test_tune_states_with_the_old_group_names_are_read_with_the_new_ones(tmp_dir):
    """states_tune.pt of a vectors run before 2026-10-18 stores the groups target / control (the file is never
    rewritten): results.load_states and diffs.load_collected return known / unknown, so the separation check and the
    analysis stage find their subsets."""
    from elm.stages.vectors.diffs import load_collected
    from elm.stages.vectors.results import STATES_FILE, load_states
    torch.save({"paper_ids": ["a", "b"], "groups": ["target", "control"], "pos": torch.zeros(2, 1, 2)}, tmp_dir / STATES_FILE)
    assert load_states(tmp_dir)["groups"] == ["known", "unknown"]
    assert load_collected(tmp_dir / STATES_FILE)["groups"] == ["known", "unknown"]
