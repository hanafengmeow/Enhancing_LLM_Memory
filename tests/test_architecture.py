"""The project's structure rules (.claude/rules/structure.md and code.md), checked on the code itself.

Fails on: an import against the layers (common <- llm, authorship <- stages <- scripts), a stage
importing another stage other than through its results.py, a file over 1000 lines (unless allowed
below with a reason), a stage folder without README.md / pipeline.py / results.py, a forbidden or
numbered file name, an unknown top-level entry in src/elm/, a package without a one-line purpose,
a sys.path hack in scripts/ or tests/, a column a stage writes that is in neither the "Metrics"
table of its README nor src/elm/authorship/metrics/README.md (a name defined twice: tests/test_ownership.py).
Warns on: a file over 300 lines, a folder over 10 files, a module without its mirrored test file.
"""

from __future__ import annotations

import ast
import importlib
import re
import warnings
from pathlib import Path

import pytest

pytestmark = pytest.mark.real_data          # checks the project as it is (code, READMEs); writes nothing

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "elm"

# The pipeline stages, in order, then the side stages (not steps: analysis reads any finished run). A new stage is
# added here (see the new-stage skill).
STAGES = ("prepare", "filter", "label", "split", "gap", "vectors", "steer", "evaluate", "analysis")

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
BIG_FOLDERS_ALLOWED: dict[str, str] = {
    "tests/scripts/cluster": "one test file per script of scripts/cluster/ plus the stand-in cluster (conftest.py), with "
                             "submit.sh's split by job: its options (test_submit.py), the platform, job specs and "
                             "experiments' jobs (test_submit_spec.py, 2026-10-28) and the sync before a submission "
                             "(test_submit_sync.py); the 10th file is env.sh's own test (test_env.py), the 11th "
                             "test_submit_spec.py (both 2026-10-28)",
    "src/elm/stages/steer": "one file per job (settings, score, generate, keep, the score shards, the merge of paper shards, "
                            "report, results, pipeline), none mixing two; the 11th, merge.py, came with sharding (2026-10-15)",
    "tests/stages/steer": "mirrors src/elm/stages/steer file for file",
    "src/elm/stages/evaluate": "one file per job (chance, proxy, stats, tables, report, results, pipeline), none mixing two; the "
                               "10th and 11th, intervals.py (the per-bin means with their bootstrap intervals and the controls "
                               "condition behind the curves) and rescues.py (the rescued and lost papers by match level, which "
                               "re-scores the stored answers), came with figure A (2026-10-22); the 12th, figures.py, draws the "
                               "figures from the written tables, out of report.py (2026-10-22)",
    "tests/stages/evaluate": "mirrors src/elm/stages/evaluate file for file (its 10 modules but __init__.py) plus conftest.py; 11 files (2026-10-22; count corrected 2026-10-27)",
    "src/elm/stages/vectors": "one file per job (negatives, diffs, aggregation, norms, checks, report, results, pipeline), none "
                              "mixing two; the 11th, assemble.py, is the CPU part after the model, which also runs as a job of "
                              "its own (2026-10-15: the checks left the GPU job); selection.py (which build papers) and "
                              "reuse.py (another run's differences) left pipeline.py with the paper combinations (2026-10-18)",
    "tests/stages/vectors": "mirrors src/elm/stages/vectors file for file (11 modules), plus conftest.py and pipeline.py's "
                            "tests split by job: test_pipeline_resume.py (continuing a run) and test_pipeline_selection.py "
                            "(which build papers) next to test_pipeline.py; 14 files (2026-10-18)",
    "tests/common": "mirrors src/elm/common file for file (12 modules, test_shard_merge.py since 2026-10-18, test_prereg.py "
                    "since 2026-10-21, test_plots.py since 2026-10-22), plus conftest.py and test_runs_code_commit.py, the "
                    "code-commit check of runs.py (continuation across commits, --accept-code-change), split from test_runs.py "
                    "by job (2026-10-15); 14 files",
    "src/elm/stages/analysis": "one file per job (inputs, open_answers, mc, vector_states, report, results, pipeline), none mixing "
                               "two; E5 is three files by job since the intervals and the second run (2026-10-22): steer_partial.py "
                               "reads the shards, steer_effects.py holds the per-paper effects (intervals, the controls condition), "
                               "steer_tables.py writes the tables; figures.py draws from the written tables (data.md); steer_runs.py reads several runs as one look, out of steer_partial.py when it grew to two jobs (2026-10-27); direction_cosines.py, E7 (2026-11-05); 15 files",
    "tests/stages/analysis": "mirrors src/elm/stages/analysis file for file (13 modules) plus conftest.py; 14 files (2026-10-22; test_steer_runs.py 2026-10-27; test_direction_cosines.py 2026-11-05)",
    "src/elm/common": "one file per job (claims, config, files, index, polite_http, provenance, runs, upstream, shards); the "
                      "11th, shard_merge.py, split from shards.py when the merge of shard folders began to stream (2026-10-18): "
                      "naming and taking a shard is one job, merging the folders another; the 12th, prereg.py, the "
                      "pre-registration file the steer and the evaluate stage both read (2026-10-21: a step never imports a "
                      "later stage); the 13th, plots.py, the figure plumbing every stage's figures.py shares (2026-10-22)",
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

