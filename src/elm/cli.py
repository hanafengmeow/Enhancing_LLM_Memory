"""Command-line pieces shared by the scripts in scripts/: the parser, the options of the GPU scripts,
the experiment file (--exp) merged with the flags, and a clean exit on a refused run. No logic."""

from __future__ import annotations

import argparse
from contextlib import contextmanager

from .common.config import ConfigError, load_experiment
from .common.runs import FinishedRunError, RunConfigError, UpstreamError
from .common.shards import parse_shard


def parser(doc: str | None) -> argparse.ArgumentParser:
    """A parser whose --help prints the script's docstring as written."""
    return argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)


def add_exp_option(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--exp", default=None, metavar="FILE",
                    help="an experiment file, config/experiments/<stage>_<what>.yaml; flags given here override it")


def add_code_change_option(ap: argparse.ArgumentParser) -> None:
    """--accept-code-change REASON: continue a run across a code change that could change its rows in general
    (common/runs.check_code_commit refuses it otherwise); the reason is recorded in run.json and the README."""
    ap.add_argument("--accept-code-change", default=None, metavar="REASON",
                    help="continue the run although files that can change a run's rows differ from the code commit "
                         "run.json records, because they cannot change the rows this run holds (e.g. its GPU tensors are "
                         "complete and only the CPU tail is recomputed); REASON says why; recorded in run.json "
                         "code_changes_accepted and in the README. No other check is bypassed.")


def add_gpu_options(ap: argparse.ArgumentParser, tag_help: str, split: bool = True) -> None:
    """--exp, --model, --tag, --run-dir, --split-tag (``split``: a stage that reads a split), --limit,
    --accept-code-change (the options every GPU script has).
    Their defaults are None, so ``options`` can tell a flag that was given from one that was not."""
    add_exp_option(ap)
    add_code_change_option(ap)
    ap.add_argument("--model", default=None,
                    help="a model name from config/models.yaml, e.g. qwen3-32b (default: base.yaml model.default, qwen3-32b, also for smoke tests)")
    ap.add_argument("--tag", default=None, help=f"run name; the folder is <today>_<model>_<tag> ({tag_help})")
    ap.add_argument("--run-dir", default=None, help="continue this existing run folder")
    if split:
        ap.add_argument("--split-tag", default=None, help="which split to use: data/splits/<name>/ (no default: --split-tag or split: in the experiment file, e.g. v3)")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: only the first N papers of each split group")


def _shard(text: str) -> tuple[int, int]:
    try:
        return parse_shard(text)
    except ConfigError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def add_shard_options(ap: argparse.ArgumentParser) -> None:
    """--shard K/N and --merge-shards N (common/shards.py), for a GPU stage whose papers are independent."""
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--shard", type=_shard, default=None, metavar="K/N",
                       help="run shard K of N (1-based, N >= 2): papers K, K+N, K+2N, ... of the paper list, into the run "
                            "folder <date>_<model>_<tag>.shard<K>of<N>; a shard run is merged before any stage reads it")
    group.add_argument("--merge-shards", type=int, default=None, metavar="N",
                       help="no GPU work: merge the N complete shard folders of this run into <date>_<model>_<tag> "
                            "(every setting but the shard must agree) and summarise the merged run")


def options(args: argparse.Namespace, stage: str, keys: dict[str, str], defaults: dict | None = None,
            backend: str | None = None) -> dict:
    """The options of this run, for the stage's pipeline function: a flag given on the command line,
    else the experiment file's value (``keys``: option -> its key in the file, dotted for nested keys
    such as ``papers.limit``), else ``defaults``. Adds ``experiment`` (the file, or None). With
    ``backend``, an experiment file for another backend is refused. A smoke test (``--limit`` on
    the command line without ``--tag``) does not take the experiment's tag, so it gets smoke<N>."""
    exp = load_experiment(args.exp, stage) if getattr(args, "exp", None) else {}
    if backend and exp.get("backend") not in (None, backend):
        raise ConfigError(f"{args.exp} is for the {exp['backend']!r} backend; this script runs {backend!r}")
    if getattr(args, "limit", None) is not None and getattr(args, "tag", None) is None:
        exp = {k: v for k, v in exp.items() if k != "tag"}    # a smoke test gets its own tag (smoke<N>)
    out = {}
    for opt, key in keys.items():
        value = getattr(args, opt, None)
        if value is None:
            value = exp
            for part in key.split("."):
                value = value.get(part) if isinstance(value, dict) else None
        out[opt] = (defaults or {}).get(opt) if value is None else value
    out["experiment"] = getattr(args, "exp", None)
    return out


@contextmanager
def clean_exit():
    """Turn a refused run (other settings in the folder, a finished run, a missing or unfit upstream
    run, an unknown model or a wrong experiment file) into a short message and exit code 1."""
    try:
        yield
    except (RunConfigError, FinishedRunError, UpstreamError, ConfigError) as e:
        raise SystemExit(str(e)) from None
