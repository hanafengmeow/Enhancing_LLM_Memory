"""setup_env.sh's check for packages cut off in the middle (damaged(), the Python between <<'EOF' and EOF): a package
whose RECORD names a missing file is listed for a reinstall; an editable project never is, neither its dist-info nor the
setuptools <name>.egg-info (no RECORD) in its source tree, which the editable install puts on sys.path (the script
installs the project, core/ and every experiment again after the check; 2026-11-13, job 11847935: gen_select and
shared_core were listed and pip looked for them on PyPI)."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def damaged_check() -> str:
    text = (ROOT / "scripts" / "cluster" / "setup_env.sh").read_text(encoding="utf-8")
    (body,) = re.findall(r"damaged\(\) \{\n  \"\$PY\" - <<'EOF'\n(.*?)\nEOF\n", text, re.S)
    return body


def dist(site: Path, name: str, files: list[str], editable: bool = False) -> None:
    info = site / f"{name}-0.1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.1.0\n", encoding="utf-8")
    (info / "RECORD").write_text("".join(f"{f},,\n" for f in files + [f"{info.name}/RECORD"]), encoding="utf-8")
    if editable:
        (info / "direct_url.json").write_text('{"dir_info": {"editable": true}, "url": "file:///x"}', encoding="utf-8")


def test_a_cut_off_package_is_listed_and_an_editable_install_is_not(tmp_path):
    site = tmp_path / "site"
    (site / "whole").mkdir(parents=True)
    (site / "whole" / "__init__.py").write_text("", encoding="utf-8")
    dist(site, "whole", ["whole/__init__.py"])                                   # every file there
    dist(site, "cutoff", ["cutoff/__init__.py"])                                 # its file is missing
    dist(site, "gen_select", ["__editable___gen_select_0_1_0_finder.py"], editable=True)   # missing, but editable
    src = tmp_path / "gen_select" / "src"                                     # its source tree, as the .pth adds it
    egg = src / "gen_select.egg-info"
    egg.mkdir(parents=True)
    (egg / "PKG-INFO").write_text("Metadata-Version: 2.1\nName: gen_select\nVersion: 0.1.0\n", encoding="utf-8")
    keep = "[p for p in sys.path if 'site-packages' not in p and 'Enhancing_LLM_Memory' not in p]"
    script = f"import sys; sys.path[:] = [{str(site)!r}, {str(src)!r}] + {keep}\n"
    p = subprocess.run([sys.executable, "-I", "-c", script + damaged_check()], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert p.stdout.split() == ["cutoff==0.1.0"]
