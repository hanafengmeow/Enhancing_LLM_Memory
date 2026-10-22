"""Writing an evaluate run (elm.stages.evaluate.report): the tables, the run card with the pre-registration
sha256, and the README, from hand-written tables."""

import pandas as pd
import pytest

from elm.common import runs
from elm.common.config import ConfigError
from elm.common.files import sha256_file
from elm.common.prereg import load_prereg
from elm.stages.evaluate import report
from elm.stages.evaluate.results import (BIN_COLUMNS, BIN_INTERVAL_COLUMNS, BIN_INTERVALS_FILE, GROUP_TABLE_COLUMNS, PAPER_TABLE_COLUMNS,
                                         RESCUE_COLUMNS, RESCUES_FILE, TEST_COLUMNS, TESTS_FILE)


def _tables():
    tests = pd.DataFrame([{"run": "steer/x", "setting_id": "real-c1-mean-L4-a0.1-p1gen-plus", "cell": "L4-a0.1-p1gen", "group": "known",
                           "variant": "all", "metric": "info", "comparison": "baseline", "n": 4, "statistic": 0.5, "p": 0.01, "ci_low": 0.2,
                           "ci_high": 0.8, "rank": 0, "n_controls": 2, "share_helped": 0.75, "share_hurt": 0.0},
                          {"run": "steer/x", "setting_id": "real-c2-pca-L8-a0.2-p1gen-plus", "cell": "L8-a0.2-p1gen", "group": "known",
                           "variant": "all", "metric": "info", "comparison": "baseline", "n": 4, "statistic": 0.1, "p": 0.4, "ci_low": -0.2,
                           "ci_high": 0.4, "rank": 1, "n_controls": 2, "share_helped": 0.25, "share_hurt": 0.25}], columns=list(TEST_COLUMNS))
    groups = pd.DataFrame([{"run": "steer/x", "setting_id": "real-c1-mean-L4-a0.1-p1gen-plus", "kind": "real", "group": "known",
                            "variant": "all", "n": 4, "info": 0.75, "truth": 1.0, "truth_x_info": 0.75, "f1": 0.8, "hr2": 0.2, "fa1": 0.75,
                            "first_is_any_true": 0.75, "first_author_anywhere": 0.75, "exact": 0.75, "n_names": 2.0, "m": 1.5, "h": 0.5,
                            "u": 0.5, "m_chance": 1.5, "refusal_share": 0.0, "preamble_share": 0.0, "cut_off_share": 0.0}],
                          columns=list(GROUP_TABLE_COLUMNS))
    papers = pd.DataFrame([{"run": "steer/x", "paper_id": "p02", "setting_id": "baseline"}], columns=list(PAPER_TABLE_COLUMNS))
    return {"tests": tests, "groups": groups, "bins": pd.DataFrame(columns=list(BIN_COLUMNS)), "papers": papers}


def test_write_run(tmp_dir):
    prereg = tmp_dir / "prereg.md"
    prereg.write_text("rule\n", encoding="utf-8")
    settings = {"step": "evaluate", "steer_runs": ["steer/x"], "label_run": "label/y"}
    card = report.write_run(tmp_dir / "run", _tables(), settings, "tiny", ["label/y", "steer/x"], load_prereg(prereg), variant="all")
    assert card["status"] == "complete" and card["prereg"]["sha256"] == sha256_file(prereg) and card["n_papers"] == 1
    assert card["prereg"]["setting_id"] is None and "the best +v setting" in card["one_line_result"]                 # no setting named
    assert "real-c1-mean-L4-a0.1-p1gen-plus" in card["one_line_result"] and "rank 0 of 2 controls of its cell L4-a0.1-p1gen" in card["one_line_result"]
    assert tuple(pd.read_csv(tmp_dir / "run" / TESTS_FILE).columns) == TEST_COLUMNS
    text = (tmp_dir / "run" / "README.md").read_text(encoding="utf-8")
    assert "## Tests on the known group" in text and "real-c1-mean-L4-a0.1-p1gen-plus" in text
    assert runs.read_run_card(tmp_dir / "run")["settings"] == settings
    assert "prereg" not in report.write_run(tmp_dir / "run0", _tables(), settings, "tiny", [], None, variant="all")
    # the pre-registered setting is the headline even when another +v setting has the larger effect
    prereg.write_text("Setting id: `real-c2-pca-L8-a0.2-p1gen-plus`\nrule\n", encoding="utf-8")
    card = report.write_run(tmp_dir / "run2", _tables(), settings, "tiny", ["label/y", "steer/x"], load_prereg(prereg), variant="all")
    assert card["prereg"]["setting_id"] == "real-c2-pca-L8-a0.2-p1gen-plus" and "real-c2-pca-L8-a0.2-p1gen-plus (the pre-registered setting)" in card["one_line_result"]
    assert "real-c1-mean" not in card["one_line_result"] and "rank 1 of 2 controls of its cell L8-a0.2-p1gen" in card["one_line_result"]
    # a test run whose pre-registered setting has no known-group row: no headline, and no other setting stands in
    tables = _tables()
    tables["tests"] = tables["tests"].iloc[:1]
    card = report.write_run(tmp_dir / "run3", tables, settings, "tiny", [], load_prereg(prereg), variant="all", test_run="steer/x")
    assert "the pre-registered setting real-c2-pca-L8-a0.2-p1gen-plus has no known-group test in the test run steer/x" in card["one_line_result"]
    assert "real-c1-mean" not in card["one_line_result"]
    # a test run without a file: ``headline`` (its one real +v setting, pipeline.test_headline) is the headline, no prereg recorded
    card = report.write_run(tmp_dir / "run5", _tables(), settings, "tiny", [], None, variant="all", test_run="steer/x",
                            headline="real-c2-pca-L8-a0.2-p1gen-plus")
    assert "real-c2-pca-L8-a0.2-p1gen-plus (the test run's one setting in the test run steer/x)" in card["one_line_result"]
    assert "prereg" not in card and "real-c1-mean" not in card["one_line_result"]
    card = report.write_run(tmp_dir / "run6", tables, settings, "tiny", [], None, variant="all", test_run="steer/x",
                            headline="real-c2-pca-L8-a0.2-p1gen-plus")
    assert "the test run's one setting real-c2-pca-L8-a0.2-p1gen-plus has no known-group test" in card["one_line_result"]
    # a NaN rank (an effect without papers) is said, not a crash
    tables = _tables()
    tables["tests"].loc[0, "rank"] = float("nan")
    card = report.write_run(tmp_dir / "run4", tables, settings, "tiny", [], None, variant="all")
    assert "rank n/a of 2 controls" in card["one_line_result"]


def test_proxy_sentences_say_null_correlations_and_the_no_spread_reason():
    nulls = {d: None for d in ("d_info", "d_h", "d_n_names", "d_fa1", "d_first_is_any_true")}
    proxy = {"rule": {"k_top": 4, "k_top_delta": 2, "min_correlation": 0.5, "delta": "d_info"}, "n_settings": 16, "n_real": 12,
             "spread": 0.0, "top_by_delta": [], "spearman_z": nulls, "top_by_s2_z": [], "top_condition_z": False, "correlation_ok_z": False,
             "spearman_effect": {**nulls, "d_info": 0.3}, "top_by_s2_effect": [], "top_condition_effect": False, "correlation_ok_effect": False,
             "s2_is_selector": False, "selector": {"mode": "first_name", "metric": "first_is_any_true"}, "reason": "no spread",
             "line": "top-4 by S2 (z within the cell) contains the top-2 by delta Info: no; by the raw S2 effect: no (no spread of delta Info: no "
                     "setting changed generation)"}
    s = report.proxy_sentences(proxy)
    assert "delta Info n/a" in s[0] and "(12 real)" in s[0] and "reason: no spread" in s[2] and "mode first_name" in s[2]
    assert "z within the cell" in s[0] and "raw S2 effect (reported): delta Info 0.30" in s[0] and "on the z ranking" in s[2]


def test_the_headline_of_a_test_run_is_its_one_setting_only():
    """With tune and test evaluated together the headline describes the held-out test run, and there only the setting
    the pipeline chose (the test run's one real +v setting, or the pre-registered one): the largest effect on test is
    never a fallback (that would be selection on test). The tune evaluation alone keeps its own ranking (the largest
    effect of the last run named)."""
    import pandas as pd
    main = pd.DataFrame([
        {"run": "steer/tune", "setting_id": "real-c1-mean-L4-a0.1-p1gen-plus", "statistic": 0.9, "n": 35},
        {"run": "steer/tune", "setting_id": "real-c2-pca-L8-a0.2-p1gen-plus", "statistic": 0.5, "n": 35},
        {"run": "steer/test", "setting_id": "real-c2-pca-L8-a0.2-p1gen-plus", "statistic": 0.1, "n": 18},
        {"run": "steer/test", "setting_id": "real-c1-mean-L4-a0.1-p1gen-plus", "statistic": 0.3, "n": 18},
    ])
    row = report.headline_row(main, "real-c2-pca-L8-a0.2-p1gen-plus", "steer/test")
    assert row["run"] == "steer/test" and row["n"] == 18 and row["statistic"] == 0.1
    assert report.headline_row(main, "real-c9-mean-L4-a0.1-p1gen-plus", "steer/test") is None          # never the larger 0.3
    assert report.headline_row(main[main["run"] == "steer/tune"], "real-c2-pca-L8-a0.2-p1gen-plus", "steer/test") is None
    tune = report.headline_row(main[main["run"] == "steer/tune"], None)
    assert tune["setting_id"] == "real-c1-mean-L4-a0.1-p1gen-plus" and tune["statistic"] == 0.9                 # the tune ranking
    assert report.headline_row(main.iloc[:0], None) is None


V = "real-c1-mean-L4-a0.1-p1gen-plus"


def _intervals() -> pd.DataFrame:
    """Two bins, metric m on the known papers: the baseline, v and v:controls; v on bin 257-512 only."""
    rows = []
    for sid, kind, means in (("baseline", "baseline", {"0-2": 0.1, "257-512": 0.5}), (V, "real", {"257-512": 1.2}),
                             (f"{V}:controls", "controls", {"0-2": 0.2, "257-512": 0.6})):
        for b, mean in means.items():
            rows.append({"run": "steer/x", "setting_id": sid, "kind": kind, "group": "known", "variant": "all", "bin": b, "metric": "m",
                         "n": 5, "mean": mean, "ci_low": mean - 0.1, "ci_high": mean + 0.2})
    return pd.DataFrame(rows, columns=list(BIN_INTERVAL_COLUMNS))


def test_plot_bin_curves_writes_a_png(tmp_dir):
    path = tmp_dir / "bins.png"
    report.plot_bin_curves(_intervals(), V, "m", "known", path)
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and path.stat().st_size > 1000
    report.plot_bin_curves(_intervals().iloc[:0], V, "m", "known", tmp_dir / "empty.png")                  # no rows: still a figure
    assert (tmp_dir / "empty.png").exists()


def test_write_run_writes_the_intervals_the_rescues_and_the_figures(tmp_dir):
    tables = _tables()
    tables["bin_intervals"] = _intervals()
    tables["rescues"] = pd.DataFrame([{"run": "steer/x", "setting_id": V, "kind": "real", "group": "known", "variant": "all", "n": 4,
                                       "n_rescued": 2, "n_lost": 1, "net_m": 2.0, "rescued_L1": 1, "rescued_L2": 0, "rescued_L3": 0,
                                       "rescued_L4": 1}], columns=list(RESCUE_COLUMNS))
    settings = {"step": "evaluate", "steer_runs": ["steer/x"], "label_run": "label/y"}
    report.write_run(tmp_dir / "run", tables, settings, "tiny", [], None, variant="all")
    assert tuple(pd.read_csv(tmp_dir / "run" / BIN_INTERVALS_FILE).columns) == BIN_INTERVAL_COLUMNS
    assert tuple(pd.read_csv(tmp_dir / "run" / RESCUES_FILE).columns) == RESCUE_COLUMNS
    figures = sorted(p.name for p in (tmp_dir / "run" / "figures").iterdir())
    assert figures == [f"bins_info_known_{V}.png", f"bins_m_known_{V}.png"]                  # no recalled rows: no recalled figure
    text = (tmp_dir / "run" / "README.md").read_text(encoding="utf-8")
    assert "## Rescued and lost known papers" in text and "## Figures" in text and f"- `figures/bins_m_known_{V}.png`" in text
    assert "rescued_L4" in text
