"""The pre-registration file (elm.stages.evaluate.prereg): the committed template is refused while a TODO
remains, a filled file gives its sha256 and setting id, a missing one is an upstream error."""

import pytest

from elm.common.config import ConfigError, ROOT
from elm.common.files import sha256_file
from elm.common import runs
from elm.common.runs import UpstreamError
from elm.stages.evaluate import prereg

TEMPLATE = ROOT / "docs" / "discussions" / "caa" / "prereg.md"


def test_the_committed_template_is_refused_while_a_todo_remains():
    text = TEMPLATE.read_text(encoding="utf-8")
    assert text.count(prereg.TODO) > 5 and "Setting id: `TODO`" in text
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
