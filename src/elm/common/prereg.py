"""The pre-registration of the test (docs/discussions/caa/prereg.md; plan v3 section 7), written with the user after the
tune results are read and before the test runs. Two stages read it, so it lives here and not in either (code.md: a step
never imports a later stage): the steer stage refuses the test part unless the file names the one setting it runs, and
the evaluate stage records the file's sha256 and makes that setting the headline.

Worked example: a file with the line ``- Setting id: `real-c1-mean-L28-a0.08-p1gen-plus` `` and no ``TODO`` left gives
``{"file": "docs/discussions/caa/prereg.md", "sha256": ..., "setting_id": "real-c1-mean-L28-a0.08-p1gen-plus"}``; the
committed template, which still holds ``Setting id: `TODO` ``, is refused.
"""

from __future__ import annotations

import re
from pathlib import Path

from .config import ConfigError
from .runs import ROOT, UpstreamError, file_entry

PREREG_TODO = "TODO"                                              # the placeholder mark of the template
# A placeholder is a TODO given as a value ("- Metric: TODO", "Setting id: `TODO`"); the template's own sentence
# "Every `TODO` below is a placeholder" is not one, so a fully written file is never refused for it.
PLACEHOLDER = re.compile(r":\s*`?TODO\b")
SETTING_LINE = re.compile(r"setting id:\s*`?([A-Za-z][\w.+-]*)`?", re.IGNORECASE)   # "Setting id: `real-c1-mean-L28-a0.08-p1gen-plus`"


def prereg_path(prereg: str | Path) -> Path:
    """The file, relative to the project root unless absolute or existing; it must exist (UpstreamError)."""
    p = Path(prereg)
    p = p if p.is_absolute() or p.exists() else ROOT / p
    if not p.exists():
        raise UpstreamError(f"the pre-registration file {prereg} does not exist")
    return p


def setting_id_of(text: str) -> str | None:
    """The setting id the file names (the first ``Setting id:`` line), or None."""
    m = SETTING_LINE.search(text)
    return m.group(1) if m else None


def load_prereg(prereg: str | Path, require_setting: bool = False) -> dict:
    """``{"file", "sha256", "setting_id"}`` of the pre-registration file. A file that still holds a placeholder is
    refused (ConfigError): fill it with the user before the test runs or is evaluated. With ``require_setting``
    (the test), a file without a ``Setting id:`` line is refused too."""
    p = prereg_path(prereg)
    text = p.read_text(encoding="utf-8")
    n = len(PLACEHOLDER.findall(text))
    if n:
        raise ConfigError(f"{p} still holds {n} {PREREG_TODO} placeholder{'s' if n > 1 else ''}: the pre-registration is not "
                          "written, so the test is neither run nor evaluated (fill docs/discussions/caa/prereg.md with the user first)")
    setting = setting_id_of(text)
    if require_setting and setting is None:
        raise ConfigError(f"{p} names no setting (a line 'Setting id: `<id>`'): the test runs exactly one pre-registered setting")
    return {**file_entry(p), "setting_id": setting}
