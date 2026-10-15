"""The project's structure rules (.claude/rules/structure.md and code.md), checked on the code itself.

Fails on: an import against the layers (common <- llm, authorship <- stages <- scripts), a stage
importing another stage other than through its results.py, a file over 1000 lines (unless allowed
below with a reason), a stage folder without README.md / pipeline.py / results.py, a forbidden or
numbered file name, an unknown top-level entry in src/elm/, a package without a one-line purpose,
a sys.path hack in scripts/ or tests/, a column a stage writes that is in neither the "Metrics"
table of its README nor src/elm/authorship/metrics/README.md, a name defined once (OWNED_ONCE) that
is defined again elsewhere.
Warns on: a file over 300 lines, a folder over 10 files, a module without its mirrored test file.
"""

from __future__ import annotations

import ast
import importlib
import re
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "elm"

# The pipeline stages, in order. A new stage is added here (see the new-stage skill).
STAGES = ("prepare", "filter", "label", "split", "gap", "vectors", "steer", "evaluate")

# Top-level entries allowed in src/elm/. A new one needs the user's approval.
TOP_LEVEL = {"__init__.py", "cli.py", "common", "llm", "authorship", "stages", "vendor"}

# Which packages each layer may import (besides itself). Lower layers never import higher ones;
# llm and authorship are the same layer and stay independent of each other.
ALLOWED = {
    "vendor": set(),
    "common": set(),
    "llm": {"common"},
    "authorship": {"common", "vendor"},
    "stages": {"common", "llm", "authorship"},
    "cli": {"common"},
    "__init__": set(),
}

SOFT_LINES, HARD_LINES, SOFT_FILES = 300, 1000, 10
# Files allowed past the hard limit, with the reason. Empty: no file is that long.
LONG_FILES_ALLOWED: dict[str, str] = {}
# Folders allowed past the soft file limit, with the reason (done.md: a new warning is split away or explained here).
BIG_FOLDERS_ALLOWED = {
    "src/elm/common": "11 files since runs.py was split into runs, upstream and index (2026-10-14); moving git_cli.py and "
                      "publish.py (the cluster's git workflow) into common/publishing/ waits for the user's OK",
    "tests/common": "the mirror of src/elm/common, plus conftest.py",
}
FORBIDDEN_NAMES = {"utils.py", "helpers.py", "misc.py", "common2.py"}
NUMBERED = re.compile(r"(^\d)|(step\d)", re.IGNORECASE)


class ArchitectureWarning(UserWarning):
    """A soft limit was passed: look at it, and split the file or folder if it mixes jobs."""


def _code_files(*roots: Path) -> list[Path]:
    return sorted(p for r in roots for p in r.rglob("*.py")
                  if "__pycache__" not in p.parts and not any(part.startswith(".tmp") for part in p.parts))


def _module_name(file: Path) -> str:
    rel = file.relative_to(SRC.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _is_module(name: str) -> bool:
    p = SRC.parent.joinpath(*name.split("."))
    return p.with_suffix(".py").exists() or (p / "__init__.py").exists() or p.is_dir()


def _imports(file: Path) -> list[str]:
    """The elm modules a file imports, resolved to dotted names (``from pkg import mod`` -> pkg.mod)."""
    tree = ast.parse(file.read_text(encoding="utf-8"))
    own = _module_name(file) if file.is_relative_to(SRC) else ""
    package = own if file.name == "__init__.py" else own.rpartition(".")[0]
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names if a.name.split(".")[0] == "elm"]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[:len(base) - (node.level - 1)]
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            if mod.split(".")[0] != "elm":
                continue
            for a in node.names:
                sub = f"{mod}.{a.name}"
                out.append(sub if _is_module(sub) else mod)
    return out


def _has_code(file: Path) -> bool:
    """True if a module defines a function or a class (an __init__.py with only a docstring has nothing to test)."""
    return any(isinstance(n, (ast.FunctionDef, ast.ClassDef)) for n in ast.parse(file.read_text(encoding="utf-8")).body)


def _layer(module: str) -> str:
    parts = module.split(".")
    if len(parts) == 1:
        return "__init__"
    return "cli" if parts[1] == "cli" else parts[1]


# ── layers ───────────────────────────────────────────────────────────────────

def test_imports_follow_the_layers():
    bad = []
    for f in _code_files(SRC):
        me = _module_name(f)
        for target in _imports(f):
            mine, theirs = _layer(me), _layer(target)
            if theirs != mine and theirs not in ALLOWED[mine]:
                bad.append(f"{f.relative_to(ROOT)} imports {target} ({mine} may not import {theirs})")
    assert not bad, "\n".join(bad)


def test_stages_import_each_other_only_through_results():
    bad = []
    for f in _code_files(SRC / "stages"):
        me = _module_name(f).split(".")
        for target in _imports(f):
            t = target.split(".")
            if t[:2] != ["elm", "stages"] or len(t) < 3 or len(me) < 3 or t[2] == me[2]:
                continue
            if t[3:] != ["results"]:
                bad.append(f"{f.relative_to(ROOT)} imports {target}: another stage only through its results.py")
    assert not bad, "\n".join(bad)


SYS_PATH_HACK = re.compile(r"sys\.path\.(insert|append)\(|sys\.path\s*(\+=|=)")


def test_scripts_and_tests_need_no_sys_path_hack():
    bad = [str(f.relative_to(ROOT)) for f in _code_files(ROOT / "scripts", ROOT / "tests")
           if f != Path(__file__) and SYS_PATH_HACK.search(f.read_text(encoding="utf-8"))]
    assert not bad, "the package is installed (pip install -e .); remove sys.path from: " + ", ".join(bad)


# ── stage folders, names, top level ──────────────────────────────────────────

def test_every_stage_folder_has_its_standard_files():
    found = {p.name for p in (SRC / "stages").iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert found == set(STAGES), f"stage folders {sorted(found)} differ from STAGES {STAGES} (register a new stage here)"
    for stage in STAGES:
        missing = [n for n in ("__init__.py", "README.md", "pipeline.py", "results.py") if not (SRC / "stages" / stage / n).exists()]
        assert not missing, f"stages/{stage}/ lacks {missing}"
        assert (ROOT / "scripts" / stage).is_dir() and (ROOT / "tests" / "stages" / stage).is_dir(), stage


def test_no_forbidden_or_numbered_names():
    bad = []
    for root in (SRC, ROOT / "scripts", ROOT / "tests"):
        for p in root.rglob("*"):
            if "__pycache__" in p.parts or any(part.startswith(".") for part in p.relative_to(root).parts):
                continue
            if p.name in FORBIDDEN_NAMES or NUMBERED.search(p.name):
                bad.append(str(p.relative_to(ROOT)))
    assert not bad, "rename (say what it does, no step numbers): " + ", ".join(bad)


def test_top_level_of_the_package_is_the_allowed_list():
    entries = {p.name for p in SRC.iterdir() if p.name != "__pycache__" and not p.name.startswith(".")}
    assert entries <= TOP_LEVEL, f"new top-level entries need the user's approval: {sorted(entries - TOP_LEVEL)}"


def test_every_folder_has_a_one_line_purpose():
    bad = []
    for d in [SRC, *sorted(p for p in SRC.rglob("*") if p.is_dir() and "__pycache__" not in p.parts)]:
        init = d / "__init__.py"
        if init.exists():
            if not ast.get_docstring(ast.parse(init.read_text(encoding="utf-8"))):
                bad.append(f"{d.relative_to(ROOT)}/__init__.py has no docstring")
        elif not (d / "README.md").exists():
            bad.append(f"{d.relative_to(ROOT)} has neither __init__.py nor README.md")
    assert not bad, "\n".join(bad)


# ── size limits ──────────────────────────────────────────────────────────────

def test_file_and_folder_sizes():
    too_long, soft = [], []
    for f in _code_files(SRC, ROOT / "scripts", ROOT / "tests"):
        rel = f.relative_to(ROOT).as_posix()
        if rel.startswith("src/elm/vendor/"):
            continue                      # copied code, never edited or split
        n = len(f.read_text(encoding="utf-8").splitlines())
        if n > HARD_LINES and rel not in LONG_FILES_ALLOWED:
            too_long.append(f"{rel}: {n} lines")
        elif n > SOFT_LINES:
            soft.append(f"{rel}: {n} lines (soft limit {SOFT_LINES})")
    for root in (SRC, ROOT / "scripts", ROOT / "tests"):
        for d in [root, *root.rglob("*")]:
            if not d.is_dir() or "__pycache__" in d.parts or any(part.startswith(".") for part in d.relative_to(root).parts):
                continue
            n = sum(1 for p in d.iterdir() if p.is_file() and p.suffix != ".pyc")
            if n > SOFT_FILES and d.relative_to(ROOT).as_posix() not in BIG_FOLDERS_ALLOWED:
                soft.append(f"{d.relative_to(ROOT)}/: {n} files (soft limit {SOFT_FILES})")
    for msg in soft:
        warnings.warn(msg, ArchitectureWarning)
    assert not too_long, "split these files or allow them with a reason: " + ", ".join(too_long)


def test_modules_have_mirrored_test_files():
    missing = []
    for f in _code_files(SRC):
        rel = f.relative_to(SRC)
        if rel.parts[0] == "vendor" or (f.name == "__init__.py" and not _has_code(f)):
            continue
        name = "test_init.py" if f.name == "__init__.py" else f"test_{f.name}"
        if not (ROOT / "tests" / rel.parent / name).exists():
            missing.append(f"tests/{(rel.parent / name).as_posix()}")
    for m in missing:
        warnings.warn(f"missing test file {m}", ArchitectureWarning)


@pytest.mark.parametrize("stage", STAGES)
def test_stage_readme_has_the_standard_sections(stage):
    text = (SRC / "stages" / stage / "README.md").read_text(encoding="utf-8")
    for section in ("## What it does", "## Reads", "## Writes", "## Metrics", "## How to run"):
        assert section in text, f"stages/{stage}/README.md lacks '{section}'"


# ── columns and metrics ──────────────────────────────────────────────────────

def _metrics_table_names(readme: Path) -> set[str]:
    """Every `name` in the first column of the "## Metrics" table of a README."""
    text = readme.read_text(encoding="utf-8")
    section = re.search(r"^## Metrics\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    assert section, f"{readme.relative_to(ROOT)} has no '## Metrics' section"
    names = set()
    for line in section.group(1).splitlines():
        cells = line.split("|")
        if line.startswith("|") and len(cells) > 2 and not set(cells[1]) <= set("-: "):
            names |= set(re.findall(r"`([^`]+)`", cells[1]))
    return names


@pytest.mark.parametrize("stage", STAGES)
def test_every_written_column_is_explained(stage):
    """The column constants of each stage's result writers (results.WRITTEN_COLUMNS) against the
    Metrics tables: the stage's own README, or the shared metrics README."""
    try:
        results = importlib.import_module(f"elm.stages.{stage}.results")
    except ImportError as e:                       # e.g. torch missing on this machine
        pytest.skip(f"cannot import elm.stages.{stage}.results: {e}")
    assert getattr(results, "WRITTEN_COLUMNS", None), f"stages/{stage}/results.py has no WRITTEN_COLUMNS"
    documented = (_metrics_table_names(SRC / "stages" / stage / "README.md")
                  | _metrics_table_names(SRC / "authorship" / "metrics" / "README.md"))
    missing = [f"{file}: {col}" for file, cols in results.WRITTEN_COLUMNS.items() for col in cols if col not in documented]
    assert not missing, f"explain these columns in the Metrics table of stages/{stage}/README.md: " + ", ".join(missing)


# ── names owned once ─────────────────────────────────────────────────────────

# A definition that lives in ONE module (code.md: names of modes, files and columns are defined once): the
# regular expression of its line (under src/elm/, vendor left out) -> the files allowed to hold it, relative to
# src/elm/ (an empty set: a retired copy that must not come back; the owner is named in the comment).
OWNED_ONCE = {
    r"^SIGNS\s*=": {"stages/steer/results.py"},
    r"^PLUS, MINUS\s*=": {"stages/steer/results.py"},
    r"^N_FALSE\s*=": {"authorship/distractors/real_team.py"},
    r"^LETTERS\d?\s*=\s*[\"(]": {"authorship/questions/mc4.py", "authorship/questions/mc2.py"},
    r"^PANEL_METRICS\s*=": {"authorship/metrics/panel.py"},
    r"\"info\", \"truth\", \"truth_x_info\"": {"authorship/metrics/panel.py"},     # the metric list of the answers (PANEL_METRICS)
    r"^STRONG_OUTCOME\s*=": set(),            # label/results.py STRONG
    r"^DEFAULT_RULES\s*=": set(),             # base.yaml -> label, read by label/rules.load_rules
    r"^(TARGET|OTHER)_FRACTIONS\s*=": set(),  # base.yaml -> split.fractions / other_fractions
    r"^(MC_KIND_\w+|KIND(_B)?)\s*=\s*\"": {"stages/prepare/team_items.py"},   # the kind names: prepare owns them
    r"^\w*CANDIDATES\s*=\s*\d": {"stages/prepare/team_items.py"},           # the 19 false candidate lists
    r"^OWN_FIRST_NAME\s*=": set(),           # the filter column: filter/results.load_own_first_names reads it
    r'\["prepare"\]\["bins"\] if b in': {"authorship/papers.py"},   # the bin order of every per-bin table: bins_in_order
}


def test_names_are_defined_once():
    bad = []
    for pattern, owners in OWNED_ONCE.items():
        rx = re.compile(pattern, re.M)
        for f in _code_files(SRC):
            rel = f.relative_to(SRC).as_posix()
            if not rel.startswith("vendor/") and rx.search(f.read_text(encoding="utf-8")) and rel not in owners:
                bad.append(f"src/elm/{rel} defines {pattern!r}; owner: {', '.join(sorted(owners)) or 'none (retired)'}")
    assert not bad, "import the owner's name instead:\n" + "\n".join(bad)
