"""What an evaluate run leaves (elm.stages.evaluate.results): the constants and the loaders."""

import json

import pandas as pd
import pytest

from elm.common import runs
from elm.common.config import ROOT, ConfigError
from elm.common.files import sha256_file
from elm.common.runs import UpstreamError
from elm.stages.evaluate import results


def test_constants():
    assert results.VARIANTS == ("all", "no_leak") and results.BASELINE_COMPARISON == "baseline" and results.GROUP_ALL == "all"
    assert results.METRIC_COLUMNS[-1] == "m_chance" and results.EFFECT_COLUMNS == tuple(f"d_{m}" for m in results.METRIC_COLUMNS)
    assert set(results.WRITTEN_COLUMNS) == {"tests.csv", "groups.csv", "bins.csv", "papers.csv", "target_minus_control.csv", "proxy.csv",
                                            "proxy_rule.json"}
    assert "leaks" in results.PAPER_TABLE_COLUMNS and "rank" in results.TEST_COLUMNS and "bin" in results.BIN_COLUMNS
    assert results.PROXY_COLUMNS[-5:] == results.PROXY_DELTAS and "s2_effect" in results.PROXY_COLUMNS and "selector" in results.PROXY_RULE_KEYS
    assert {"n_real", "spread", "reason"} <= set(results.PROXY_RULE_KEYS) and results.TEST_COLUMNS[2] == "cell"


def test_loaders(tmp_dir):
    for name, cols in results.WRITTEN_COLUMNS.items():
        if name.endswith(".csv"):
            pd.DataFrame([{c: ("p01" if c == "paper_id" else 1) for c in cols}]).to_csv(tmp_dir / name, index=False)
    (tmp_dir / results.PROXY_RULE_FILE).write_text(json.dumps({k: 1 for k in results.PROXY_RULE_KEYS}), encoding="utf-8")
    assert tuple(results.load_tests(tmp_dir).columns) == results.TEST_COLUMNS
    assert tuple(results.load_groups(tmp_dir).columns) == results.GROUP_TABLE_COLUMNS
    assert tuple(results.load_bins(tmp_dir).columns) == results.BIN_COLUMNS
    assert results.load_papers(tmp_dir)["paper_id"].tolist() == ["p01"]
    assert tuple(results.load_proxy(tmp_dir).columns) == results.PROXY_COLUMNS
    assert tuple(results.load_differences(tmp_dir).columns) == results.DIFFERENCE_COLUMNS
    assert tuple(results.load_proxy_rule(tmp_dir)) == results.PROXY_RULE_KEYS


# ── the pre-registration file (load_prereg) ─────────────────────────────────

TEMPLATE = ROOT / "docs" / "discussions" / "caa" / "prereg.md"



def test_the_committed_template_is_refused_while_a_todo_remains():
    text = TEMPLATE.read_text(encoding="utf-8")
    assert text.count(results.PREREG_TODO) > 5 and "Setting id: `TODO`" in text
    for section in ("## 1. Setting id", "## 2. Selector result", "## 3. Test rule", "## 4. Guards and tolerances", "## 5. Analysis order"):
        assert section in text
    with pytest.raises(ConfigError, match="TODO placeholder"):
        results.load_prereg(TEMPLATE)
    with pytest.raises(ConfigError, match="placeholders"):
        results.load_prereg("docs/discussions/caa/prereg.md")                 # relative to the project root too


def test_a_filled_file_gives_its_hash_and_setting_id(tmp_dir):
    f = tmp_dir / "prereg.md"
    f.write_text("# Pre-registration\n\n- Setting id: `real-c1-mean-L28-a0.08-p1gen-plus` (from the tune run)\n- Metric: info\n", encoding="utf-8")
    entry = results.load_prereg(f)
    assert entry == {**runs.file_entry(f), "setting_id": "real-c1-mean-L28-a0.08-p1gen-plus"} and entry["sha256"] == sha256_file(f)
    assert results.setting_id_of("setting id: real-c2-pca-L4-a0.1235-gen-plus\n") == "real-c2-pca-L4-a0.1235-gen-plus"
    assert results.setting_id_of("no id here\n") is None
    f.write_text("rule only\n", encoding="utf-8")
    assert results.load_prereg(f)["setting_id"] is None                        # a file without the line: no headline setting
    with pytest.raises(UpstreamError, match="does not exist"):
        results.load_prereg(tmp_dir / "none.md")


def test_only_placeholders_count_and_the_test_needs_a_setting(tmp_dir):
    """The template's own sentence "Every `TODO` below is a placeholder" is not a placeholder (a filled file used to
    be refused for it); the test (``require_setting``) refuses a file without a Setting id line."""
    f = tmp_dir / "prereg.md"
    f.write_text("Every `TODO` below is a placeholder.\n- Setting id: `real-c1-mean-L28-a0.08-p1gen-plus`\n- Metric: info\n",
                 encoding="utf-8")
    assert results.load_prereg(f, require_setting=True)["setting_id"] == "real-c1-mean-L28-a0.08-p1gen-plus"
    f.write_text("Every `TODO` below is a placeholder.\n- Metric: TODO\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="1 TODO placeholder"):
        results.load_prereg(f)
    f.write_text("- Metric: info\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="names no setting"):
        results.load_prereg(f, require_setting=True)
