"""The runs a stage reads: ``check_upstream`` finds an earlier run by its reference and checks it before it is used
(it exists, it is complete, it is not one shard of a sharded run, its files too big for git came with it, it used
the same model), and a run's not_in_git.txt (the files GitHub refuses, written by common/git/publish.py) is kept
here, where it is read."""

from __future__ import annotations

from pathlib import Path

from .files import write_text_atomic
from .runs import COMPLETE, UpstreamError, model_slug, read_run_card, resolve_run
from .shards import shard_of_card

SPLIT_SHA_SETTING = "split_sha256"   # every run made on a split records the sha256 of its split.csv under this setting
NOT_IN_GIT_FILE = "not_in_git.txt"   # a run's files too big for git (common/git/publish.py writes it, check_upstream reads it)
NOT_IN_GIT_HEADER = ("# Files of this run that are not in git (GitHub refuses files over 100 MB). They are in the\n"
                     "# cluster's clone; upstream.check_upstream refuses this run wherever one of them is missing.\n")


def check_upstream(ref: str | Path, model: str | None, smoke: bool = False) -> Path:
    """The folder of an earlier run this run reads, after checking that it exists, is complete
    (``status: complete`` in its run.json), is not one shard of a sharded run (common/shards.py: the shards
    are merged first) and was made with the same model (``model``: a models.yaml
    key; compared by model name, e.g. ``qwen/qwen3-32b`` and ``Qwen/Qwen3-32B`` are both qwen3-32b;
    None: any model). A smoke test (``smoke=True``) only warns about another model. Raises
    UpstreamError otherwise."""
    run_dir = resolve_run(ref)
    card = read_run_card(run_dir)
    problem = None
    if not run_dir.is_dir() or card is None:
        problem = f"upstream run {ref} does not exist ({run_dir})"
    elif card.get("status") != COMPLETE:
        problem = f"upstream run {ref} is not complete (status: {card.get('status')!r})"
    elif shard := shard_of_card(card):
        problem = (f"upstream run {ref} is shard {shard[0]} of {shard[1]} of a sharded run: merge the shards first "
                   f"(the stage's script with --merge-shards {shard[1]}) and name the merged run")
    elif missing := [f for f in files_not_in_git(run_dir) if not (run_dir / f).exists()]:
        problem = (f"upstream run {ref} has files that are not in git (too big for GitHub) and are missing here: "
                   f"{', '.join(missing)}; fetch them from the Hugging Face backup: python core/scripts/fetch.py --experiment <name> --runs {ref} "
                   "(docs/offsite_data.md)")
    elif model is not None and model_slug(str(card.get("model", ""))) != model_slug(model):
        msg = f"upstream run {ref} was made with {card.get('model')!r}, this run uses {model!r}"
        if not smoke:
            problem = msg
        else:
            print(f"WARNING: {msg} (smoke test: continuing)")
    if problem:
        print(f"WARNING: {problem}. Stopping.")
        raise UpstreamError(problem)
    if card.get("backend") == "openrouter":
        print(f"WARNING: upstream run {ref} comes from OpenRouter, not the original weights (see experiments.md)")
    return run_dir


def files_not_in_git(run_dir: str | Path) -> dict[str, str]:
    """``{file relative to the run folder: bytes}`` of the run's not_in_git.txt (empty without one)."""
    f = Path(run_dir) / NOT_IN_GIT_FILE
    lines = f.read_text(encoding="utf-8").splitlines() if f.exists() else []
    return dict((ln.split("\t") + [""])[:2] for ln in lines if ln.strip() and not ln.startswith("#"))


def write_not_in_git(run_dir: str | Path, entries: list[tuple[str, int]]) -> Path:
    """Add (file relative to the run folder, bytes) entries to the run's not_in_git.txt; returns the file."""
    f = Path(run_dir) / NOT_IN_GIT_FILE
    known = {**files_not_in_git(run_dir), **{name: str(n) for name, n in entries}}
    write_text_atomic(f, NOT_IN_GIT_HEADER + "".join(f"{k}\t{v}\n" for k, v in sorted(known.items())))
    return f


def split_sha256_of(run: str | Path) -> str | None:
    """The sha256 of the split.csv a run took its papers from (its run.json settings), or None: the one reader behind
    every stage's refusal of an upstream run made on another split (data.md: upstream runs agree with each other)."""
    return ((read_run_card(resolve_run(run)) or {}).get("settings") or {}).get(SPLIT_SHA_SETTING)
