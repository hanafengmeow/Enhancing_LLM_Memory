"""The pre-registration of the test (elm.common.prereg), read by the steer and the evaluate stage: the committed
template is refused while a placeholder remains, a filled file gives its hash and setting id."""

import pytest

from elm.common import prereg, runs
from elm.common.config import ROOT, ConfigError
from elm.common.files import sha256_file
from elm.common.runs import UpstreamError

TEMPLATE = ROOT / "docs" / "discussions" / "caa" / "prereg.md"


def test_the_committed_template_is_refused_while_a_todo_remains():
    text = TEMPLATE.read_text(encoding="utf-8")
    assert text.count(prereg.PREREG_TODO) > 5 and "Setting id: `TODO`" in text
    for section in ("## 1. Setting id", "## 2. Selector result", "## 3. Test rule", "## 4. Guards and tolerances", "## 5. Analysis order"):
        assert section in text
    with pytest.raises(ConfigError, match="TODO placeholder"):
        prereg.load_prereg(TEMPLATE)
    with pytest.raises(ConfigError, match="placeholders"):
        prereg.load_prereg("docs/discussions/caa/prereg.md")                 # relative to the project root too


def test_a_filled_file_gives_its_hash_and_setting_id(tmp_dir):
    f = tmp_dir / "prereg.md"
    f.write_text("# Pre-registration\n\n- Setting id: `real-c1-mean-L28-a0.08-p1gen-plus` (from the tune run)\n- Metric: info\n", encoding="utf-8")
    entry = prereg.load_prereg(f)
    assert entry == {**runs.file_entry(f), "setting_id": "real-c1-mean-L28-a0.08-p1gen-plus"} and entry["sha256"] == sha256_file(f)
    assert prereg.setting_id_of("setting id: real-c2-pca-L4-a0.1235-gen-plus\n") == "real-c2-pca-L4-a0.1235-gen-plus"
    assert prereg.setting_id_of("no id here\n") is None
    f.write_text("rule only\n", encoding="utf-8")
    assert prereg.load_prereg(f)["setting_id"] is None                        # a file without the line: no headline setting
    with pytest.raises(UpstreamError, match="does not exist"):
        prereg.load_prereg(tmp_dir / "none.md")
    assert prereg.prereg_path(f) == f


def test_only_placeholders_count_and_the_test_needs_a_setting(tmp_dir):
    """The template's own sentence "Every `TODO` below is a placeholder" is not a placeholder (a filled file used to
    be refused for it); the test (``require_setting``) refuses a file without a Setting id line."""
    f = tmp_dir / "prereg.md"
    f.write_text("Every `TODO` below is a placeholder.\n- Setting id: `real-c1-mean-L28-a0.08-p1gen-plus`\n- Metric: info\n",
                 encoding="utf-8")
    assert prereg.load_prereg(f, require_setting=True)["setting_id"] == "real-c1-mean-L28-a0.08-p1gen-plus"
    f.write_text("Every `TODO` below is a placeholder.\n- Metric: TODO\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="1 TODO placeholder"):
        prereg.load_prereg(f)
    f.write_text("- Metric: info\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="names no setting"):
        prereg.load_prereg(f, require_setting=True)
