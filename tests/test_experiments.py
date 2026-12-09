"""The core and the experiment folders (.claude/rules/structure.md section 6), checked on the repo itself: every new
method's experiment is one folder at the repo root, registered in experiments.txt, laid out by step like src/elm; it
imports the core (core/, package shared_core, a copy of src/elm's core) and itself, never src/elm (analysis/, the
cross-method analysis folder, also imports the experiments' <name>.<step>.results modules); the core imports
neither; src/elm, scripts/ and tests/ import neither.

Fails on: a missing or malformed experiments.txt; a repo-root entry that is neither one of ROOT_ENTRIES nor the core nor a
registered experiment; a folder
without its required parts or with an entry outside its allowed ones; a package folder without an __init__.py
docstring; in an experiment, a file directly in src/<package>/ other than __init__.py, a step folder without
__init__.py / README.md / pipeline.py / results.py (common/, the code several steps share, is no step: it needs none
of them and has no scripts or experiment files), a script that is not scripts/<step>/<verb>.py, a test outside
tests/<step>/, an experiment file not named config/experiments/<step>_<what>.yaml; a numbered or forbidden name; a file
over 1000 lines; a copied input missing from its manifest.csv, listed without its source, or with another sha256; an
import across those lines. experimental/ (exploratory studies) is exempt from the by-step layout, the design doc, the
tests folder and the mirrored-test warning; each of its studies needs a README.md.
Warns on: a file over 300 lines, a folder over 10 files, a module of the core or an experiment without its mirrored
test file.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

pytestmark = pytest.mark.real_data          # checks the project as it is (folders, code); writes nothing

ROOT = Path(__file__).resolve().parents[1]

# The repo root's own entries (version 3, CAA, and the project files); hidden ones (.git, .venv, .claude, .env, the
# caches) are not checked. A new top-level folder is an experiment: registered below, or the test fails.
ROOT_ENTRIES = {"CLAUDE.md", "HANDOFF.md", "README.md", "SESSIONS.md", "config", "data", "docs", "experiments.txt",
                "pyproject.toml", "requirements.txt", "requirements-gpu.txt", "scripts", "src", "tests",
                "observations",           # observations/: the Markdown-only log of objective observations (user, 2026-11-01)
                "CRITICAL_NOTES.md"}      # issues put aside so the main runs go first, at the root (user, 2026-12-09)
CORE, CORE_PACKAGE = "core", "shared_core"  # the copied core (user, 2026-10-27): core/src/shared_core/
ANALYSIS = "analysis"                       # cross-method analysis (user, 2026-11-04): registered like an experiment, reads the others' results modules
EXPERIMENTAL = "experimental"               # exploratory method studies (user, 2026-11-13): registered, one sub-folder per study, exempt from the by-step layout
# The one registry of experiment folders (also read by scripts/cluster/env.sh and shared_core.common.config): one line
# per folder, "<name> <reason>", "#" comments; folder name = package name (<name>/src/<name>/). A line is added with the
# user's approval in the commit that creates the folder.
REGISTRY = ROOT / "experiments.txt"
NAME = re.compile(r"^[a-z][a-z0-9_]*$")


def _registry() -> dict[str, str]:
    lines = REGISTRY.read_text(encoding="utf-8").splitlines() if REGISTRY.exists() else []
    return dict(line.split("#", 1)[0].strip().partition(" ")[::2] for line in lines if line.split("#", 1)[0].strip())


EXPERIMENTS = {name: reason.strip() for name, reason in _registry().items()}

CORE_REQUIRED = ("README.md", "pyproject.toml", "config", "tests", f"src/{CORE_PACKAGE}/__init__.py")
CORE_ALLOWED = {"README.md", "pyproject.toml", "config", "src", "tests", "scripts", "data"}
EXPERIMENT_REQUIRED = ("README.md", "pyproject.toml", "docs/designdoc.md", "tests")     # + src/<name>/__init__.py
EXPERIMENTAL_REQUIRED = ("README.md", "pyproject.toml")   # experimental/: no docs/designdoc.md, no tests/ required
EXPERIMENT_ALLOWED = {"README.md", "pyproject.toml", "docs", "src", "scripts", "tests", "config", "jobs", "data"}
DATA_ALLOWED = {"inputs", "runs", "cache", "offsite.csv"}        # cache/: git-ignored claims and scratch files
STEP_FILES = ("__init__.py", "README.md", "pipeline.py", "results.py")   # structure.md section 3, per step
SHARED = "common"            # <name>/src/<name>/common/: code several steps of the experiment share; no step (user, 2026-10-28)
TEST_TOP_FILES = {"conftest.py"}
MANIFEST = "manifest.csv"                  # <folder>/data/inputs/manifest.csv: file, source, sha256 of each copied input
SOFT_LINES, HARD_LINES, SOFT_FILES = 300, 1000, 10                # as tests/test_architecture.py
FORBIDDEN_NAMES = {"utils.py", "helpers.py", "misc.py", "common2.py"}
NUMBERED = re.compile(r"(^\d)|(step\d)", re.IGNORECASE)


class ExperimentLayoutWarning(UserWarning):
    """A soft limit was passed or a mirrored test is missing: look at it, split or add the test."""


def _visible(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if not p.name.startswith(".") and p.name != "__pycache__") if folder.is_dir() else []


def _tree(root: Path) -> list[Path]:
    """Every folder and file under ``root`` (root itself left out), never entering a hidden folder or __pycache__:
    another process's live .tmp_* test folders (run ids, .git objects) are neither read nor named, and one that
    vanishes during the walk is not an error (os.walk ignores it) (review of 2026-10-28: a cross-process race)."""
    out = []
    for here, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
        out += [Path(here) / d for d in dirs] + [Path(here) / f for f in sorted(files) if not f.startswith(".")]
    return sorted(out)


def _py_files(*roots: Path) -> list[Path]:
    return sorted(p for r in roots for p in _tree(r) if p.suffix == ".py" and p.is_file())


def _tops(file: Path) -> set[str]:
    """The top-level packages a file's absolute imports name (a relative import stays inside its own package)."""
    out = set()
    for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            out.add(node.module.split(".")[0])
    return out


def _bad_imports(roots, refused: set[str]) -> list[str]:
    return [f"{f.relative_to(ROOT)} imports {t}" for f in _py_files(*roots) for t in sorted(_tops(f) & refused)]


def _not_results_imports(root: Path, experiments: set[str]) -> list[str]:
    """Imports from ``experiments`` that are not a step's results module (<name>.<step>.results): analysis/ reads
    another folder's run only through its results loader (structure.md section 6, code.md)."""
    out = []
    for f in _py_files(root):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module] if isinstance(node, ast.ImportFrom) and not node.level and node.module else [])
            out += [f"{f.relative_to(ROOT)} imports {m}: analysis reads an experiment through <name>.<step>.results only"
                    for m in names if m.split(".")[0] in experiments and not (len(m.split(".")) == 3 and m.endswith(".results"))]
    return out


def _has_code(file: Path) -> bool:
    return any(isinstance(n, (ast.FunctionDef, ast.ClassDef)) for n in ast.parse(file.read_text(encoding="utf-8")).body)


def _folders() -> list[tuple[str, tuple[str, ...], set[str]]]:
    """(name, required parts, allowed entries) of the core (always required) and every registered experiment."""
    return [(CORE, CORE_REQUIRED, CORE_ALLOWED)] + [
        (n, (*(EXPERIMENTAL_REQUIRED if n == EXPERIMENTAL else EXPERIMENT_REQUIRED), f"src/{n}/__init__.py"), EXPERIMENT_ALLOWED)
        for n in EXPERIMENTS]


# ── where folders are ────────────────────────────────────────────────────────

def test_the_registry_exists_and_every_line_names_a_folder_and_a_reason():
    assert REGISTRY.exists(), f"{REGISTRY.name} is missing: the registry of experiment folders (structure.md section 6)"
    def why(name, reason):
        if name == CORE:
            return "the core, not an experiment: it is never listed"
        return "not a lower_case package name" if not NAME.match(name) else "no reason" if not reason else None
    bad = [f"{name!r}: {why(name, reason)}" for name, reason in EXPERIMENTS.items() if why(name, reason)]
    assert not bad, f"{REGISTRY.name}: " + "; ".join(bad)


def test_root_holds_only_its_entries_the_core_and_the_registered_experiments():
    unknown = sorted({p.name for p in _visible(ROOT)} - ROOT_ENTRIES - {CORE} - set(EXPERIMENTS))
    assert not unknown, f"a new top-level folder is an experiment: register it in {REGISTRY.name} (user's approval): {unknown}"


def test_folders_have_their_required_parts_and_nothing_else():
    bad = []
    for name, required, allowed in _folders():
        folder = ROOT / name
        if not folder.is_dir():
            bad.append(f"{name}/ is missing" if name == CORE else f"{name}/ is registered but missing")
            continue
        bad += [f"{name}/ lacks {p}" for p in required if not (folder / p).exists()]
        bad += [f"{name}/{p.name} is not one of {sorted(allowed)}" for p in _visible(folder) if p.name not in allowed]
        bad += [f"{name}/data/{p.name} is not one of {sorted(DATA_ALLOWED)}" for p in _visible(folder / "data")
                if p.name not in DATA_ALLOWED]
        pkg = folder / "src" / (CORE_PACKAGE if name == CORE else name)
        for d in [pkg, *(p for p in _tree(pkg) if p.is_dir())] if pkg.is_dir() else []:
            init = d / "__init__.py"
            if not init.exists() or not ast.get_docstring(ast.parse(init.read_text(encoding="utf-8"))):
                bad.append(f"{d.relative_to(ROOT)}/ needs an __init__.py with a docstring (its one-line purpose)")
    assert not bad, "\n".join(bad)


def test_experiments_are_laid_out_by_step():
    bad = []
    for name in EXPERIMENTS:
        if name == EXPERIMENTAL:      # studies, not steps: each study has a README.md (test_experimental_studies_have_a_readme)
            continue
        pkg, folder = ROOT / name / "src" / name, ROOT / name
        steps = {p.name for p in _visible(pkg) if p.is_dir()} - {SHARED}   # common/: no step files, scripts or configs
        bad += [f"{p.relative_to(ROOT)}: only __init__.py lies directly in src/{name}/; code goes into a step folder"
                for p in _visible(pkg) if p.is_file() and p.name != "__init__.py"]
        for step in sorted(steps):
            bad += [f"{name}/src/{name}/{step}/ lacks {f}" for f in STEP_FILES if not (pkg / step / f).exists()]
        bad += [f"{p.relative_to(ROOT)}: a script is scripts/<step>/<verb>.py, <step> one of {sorted(steps)}"
                for p in _tree(folder / "scripts") if p.is_file()
                and not (p.suffix == ".py" and len(p.relative_to(folder / "scripts").parts) == 2 and p.parent.name in steps)]
        bad += [f"{p.relative_to(ROOT)}: a test is tests/<step>/test_<file>.py" for p in _py_files(folder / "tests")
                if len(p.relative_to(folder / "tests").parts) == 1 and p.name not in TEST_TOP_FILES]
        exp_dir = folder / "config" / "experiments"   # one level of sub-folder groups a sub-experiment's files (bipo
        subs = [p for p in _visible(exp_dir) if p.is_dir()]   # all_build/: user, 2026-11-17), with its README.md
        bad += [f"{p.relative_to(ROOT)}: an experiment file is config/experiments/[<sub-folder>/]<step>_<what>.yaml"
                for p in [q for q in _visible(exp_dir) if not q.is_dir()] + [q for d in subs for q in _visible(d) if q.name != "README.md"]
                if p.suffix != ".yaml" or not any(p.name.startswith(s + "_") for s in steps)]
        bad += [f"{d.relative_to(ROOT)}: a sub-folder of config/experiments/ has a README.md" for d in subs if not (d / "README.md").is_file()]
    assert not bad, "\n".join(bad)


def test_names_and_sizes():
    bad, soft = [], []
    for name, _, _ in _folders():
        roots = [ROOT / name / part for part in ("src", "scripts", "tests") if (ROOT / name / part).is_dir()]
        for root in roots:
            for p in _tree(root):
                if p.name in FORBIDDEN_NAMES or NUMBERED.search(p.name):
                    bad.append(f"{p.relative_to(ROOT)}: say what it does, no step numbers")
            for d in [root, *(p for p in _tree(root) if p.is_dir())]:
                n = sum(1 for p in d.iterdir() if p.is_file() and p.suffix != ".pyc" and not p.name.startswith("."))
                soft += [f"{d.relative_to(ROOT)}/: {n} files (soft limit {SOFT_FILES})"] if n > SOFT_FILES else []
        for f in _py_files(*roots):
            if "vendor" in f.relative_to(ROOT).parts:
                continue                                   # the old team's code, copied and never split
            n = len(f.read_text(encoding="utf-8").splitlines())
            (bad if n > HARD_LINES else soft).extend([f"{f.relative_to(ROOT)}: {n} lines"] if n > SOFT_LINES else [])
    for msg in soft:
        warnings.warn(msg, ExperimentLayoutWarning)
    assert not bad, "\n".join(bad)


def test_modules_have_mirrored_test_files():
    for name in [CORE, *(n for n in EXPERIMENTS if n != EXPERIMENTAL)]:
        pkg = ROOT / name / "src" / (CORE_PACKAGE if name == CORE else name)
        for f in _py_files(pkg):
            rel = f.relative_to(pkg)
            if (f.name == "__init__.py" and not _has_code(f)) or rel.parts[0] == "vendor":
                continue
            test = ROOT / name / "tests" / rel.parent / ("test_init.py" if f.name == "__init__.py" else f"test_{f.name}")
            if not test.exists():
                warnings.warn(f"missing test file {test.relative_to(ROOT)}", ExperimentLayoutWarning)


def test_experimental_studies_have_a_readme():
    """experimental/ (structure.md section 6): one sub-folder per study under src/experimental/, each with a README.md
    (its question, inputs, how to run, its runs, its state); nothing else of the by-step layout is asked of it."""
    pkg = ROOT / EXPERIMENTAL / "src" / EXPERIMENTAL
    if EXPERIMENTAL not in EXPERIMENTS:
        return
    bad = [f"{d.relative_to(ROOT)}/ lacks README.md" for d in _visible(pkg) if d.is_dir() and not (d / "README.md").exists()]
    assert not bad, "\n".join(bad)


# ── data and imports ─────────────────────────────────────────────────────────

def test_every_copied_input_is_in_the_manifest_with_its_sha256():
    """<folder>/data/inputs/manifest.csv (file, source, sha256) lists every copied file of inputs/: the repo path it
    was copied from and the copy's sha256."""
    bad = []
    for name in (CORE, *EXPERIMENTS):
        inputs = ROOT / name / "data" / "inputs"
        files = {p.relative_to(inputs).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in inputs.rglob("*") if p.is_file() and p.name != MANIFEST} if inputs.is_dir() else {}
        text = (inputs / MANIFEST).read_text(encoding="utf-8") if (inputs / MANIFEST).exists() else ""
        rows = list(csv.DictReader(text.splitlines()))
        listed = {r["file"]: r["sha256"] for r in rows if r.get("source")}
        bad += [f"{name}/data/inputs/{f}: not in {MANIFEST} with its source and this sha256" for f in sorted(files)
                if listed.get(f) != files[f]]
        bad += [f"{name}/data/inputs/{MANIFEST} lists {f}, which is missing" for f in sorted(set(listed) - set(files))]
    assert not bad, "\n".join(bad)


def test_imports_stay_on_their_side():
    """An experiment imports the core and itself; the core imports neither elm nor an experiment; neither imports the
    root's tests package (whose helpers import elm: a copied test once did) nor src (``from src.elm...`` would run, a
    namespace package); src/elm, scripts/ (the shared launcher and backup included: they act on paths) and tests/
    import neither the core (also not as ``core.src.shared_core``) nor an experiment."""
    bad = []
    for name in EXPERIMENTS:
        others = {"elm", "tests", "src", *EXPERIMENTS} - {name}
        if name == ANALYSIS:            # analysis/ reads the experiments' runs through their results modules only
            others -= set(EXPERIMENTS)
            bad += _not_results_imports(ROOT / name, set(EXPERIMENTS) - {name})
        bad += _bad_imports([ROOT / name], others)
    bad += _bad_imports([ROOT / CORE], {"elm", "tests", "src", *EXPERIMENTS})
    bad += _bad_imports([ROOT / "src", ROOT / "scripts", ROOT / "tests"], {CORE_PACKAGE, CORE, *EXPERIMENTS})
    assert not bad, "\n".join(bad)


def _claim_file(package: str, env: dict) -> str:
    """The backup claim path ``<package>.common.offsite.transfer.claim_file()`` gives in a fresh interpreter (so
    nothing here imports elm or shared_core), run from the repository root with ``env`` added and every data-root
    variable of the tests removed."""
    clean = {k: v for k, v in os.environ.items() if k not in ("ELM_DATA_ROOT", "CORE_DATA_ROOT", "CORE_EXPERIMENT")}
    code = f"from {package}.common.offsite.transfer import claim_file; print(claim_file().resolve())"
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, env={**clean, **env},
                       timeout=120)
    assert p.returncode == 0, p.stderr
    return p.stdout.strip()


def test_the_core_s_backup_claim_is_caa_s():
    """One backup at a time, CAA's or an experiment's: core's transfer.claim_file() names the same file as elm's
    (<repo>/data/cache/claims/offsite-backup.claim.json), built there from its own copies of the names (review of
    2026-10-28, C5). The core's is asked as a cluster job would: $CORE_DATA_ROOT = <repo>/<experiment>."""
    caa = _claim_file("elm", {})
    core = _claim_file("shared_core", {"CORE_DATA_ROOT": str(ROOT / "core_test_experiment"),
                                       "CORE_EXPERIMENT": "core_test_experiment"})
    assert caa == core == str((ROOT / "data" / "cache" / "claims" / "offsite-backup.claim.json").resolve())

