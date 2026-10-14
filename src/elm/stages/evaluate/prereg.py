"""The pre-registration file of the test (docs/discussions/caa/prereg.md; plan v3 section 7): written
with the user after the tune results are read and before the test runs. The evaluate stage records its
sha256 and reads the setting it names (a line ``Setting id: `real-...-plus` ``), so the headline of the
test's evaluation is that setting. While the file still holds a TODO placeholder (the template as
committed), an evaluation that names it is refused: the test must not be evaluated before the rule is
fixed.
"""

from __future__ import annotations

import re
from pathlib import Path

from ...common import runs
from ...common.config import ConfigError

TODO = "TODO"                                                     # the placeholder mark of the template
SETTING_LINE = re.compile(r"setting id:\s*`?([A-Za-z][\w.+-]*)`?", re.IGNORECASE)   # "Setting id: `real-c1-mean-L28-a0.08-p1gen-plus`"


def prereg_path(prereg: str | Path) -> Path:
    """The file, relative to the project root unless absolute or existing; it must exist (UpstreamError)."""
    p = Path(prereg)
    p = p if p.is_absolute() or p.exists() else runs.ROOT / p
    if not p.exists():
        raise runs.UpstreamError(f"the pre-registration file {prereg} does not exist")
    return p


def setting_id_of(text: str) -> str | None:
    """The setting id the file names (the first ``Setting id:`` line), or None."""
    m = SETTING_LINE.search(text)
    return m.group(1) if m else None


def load_prereg(prereg: str | Path) -> dict:
    """``{"file", "sha256", "setting_id"}`` of the pre-registration file. A file that still holds a TODO
    placeholder is refused (ConfigError): fill it with the user before the test is evaluated."""
    p = prereg_path(prereg)
    text = p.read_text(encoding="utf-8")
    n = text.count(TODO)
    if n:
        raise ConfigError(f"{p} still holds {n} {TODO} placeholder{'s' if n > 1 else ''}: the pre-registration is not written, "
                          "so the test is not evaluated (fill docs/discussions/caa/prereg.md with the user first)")
    return {**runs.file_entry(p), "setting_id": setting_id_of(text)}
