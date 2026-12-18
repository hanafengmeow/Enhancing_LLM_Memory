"""The V2 source (carbon-selector at 03b71c73, not in main) run as it is, read-only, to compare the pinned copy with it.

The source's modules are named ``experimental.learned_revision*``, the name of this package, so they are never imported
here: ``run`` starts another Python with the source tree first on its path, writes no bytecode there, and reads back
what the source computes for the given bundle rows: its unlocked top-ten pairs, its historical zip pairs and its
58-column matrix. ``state`` says whether the source is on this machine and is the pinned bytes (settings
v2.source_sha256); a missing or changed source is reported, never replaced by the copy.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from shared_core.common.files import sha256_file

from .. import sources

PROBE = r"""
import json, sys
from experimental.learned_revision import proposals
from experimental.learned_revision_gen import features, matching
spec = json.load(sys.stdin)
recs = [proposals.build_paper_record(r["paper_id"], r["greedy_text"], r["greedy_finish"], r["options"], r["k"])
        for r in spec["rows"]]
pairs = [matching.build_expanded_pairs(r, max_challengers=spec["max_challengers"],
                                       strict_freq=not spec["allow_equal_frequency"]) for r in recs]
out = {"pairs": [[[r["paper_id"], p["slot"], p["old_opt"], p["new_opt"]] for p in ps] for r, ps in zip(recs, pairs)],
       "zip_pairs": [[[p["slot"], p["old_opt"], p["new_opt"]] for p in proposals.all_zip_pairs(r)] for r in recs],
       "matrices": {}}
for fset in spec["feature_sets"]:
    X, names = features.pair_gen_feature_matrix(recs, pairs, feature_set=fset)
    out["matrices"][fset] = {"names": list(names), "X": X.tolist()}
json.dump(out, sys.stdout)
"""


def source_dir() -> Path:
    cfg = sources.load_config()["v2"]
    return sources.root(cfg["source_root"]) / cfg["source_dir"]


def state() -> tuple[bool, str]:
    """``(usable, reason)``: usable when every pinned source file is there with its pinned sha256."""
    cfg = sources.load_config()["v2"]
    try:
        folder = source_dir()
    except sources.SourceError as e:
        return False, str(e)
    for rel, sha in cfg["source_sha256"].items():
        file = folder / rel
        if not file.is_file():
            return False, f"V2 source file {rel} is not on this machine"
        if sha256_file(file) != sha:
            return False, f"V2 source file {rel} is not the pinned bytes of {cfg['source_commit']}"
    return True, f"V2 source at {cfg['source_commit']}"


def run(rows: list[dict]) -> dict:
    """What the V2 source computes for ``rows`` (V2 bundle rows): ``{"pairs": per row [[paper, slot, old option, new
    option]], "zip_pairs": per row [[slot, old option, new option]], "matrices": {feature set: {"names", "X"}}}`` with
    the settings' pair membership. RuntimeError when the source is not usable or its run fails."""
    usable, reason = state()
    if not usable:
        raise RuntimeError(reason)
    cfg = sources.load_config()["v2"]
    tree = source_dir().parents[2]                               # <worktree>: experimental/src and core/src below it
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": os.pathsep.join([str(tree / "experimental" / "src"), str(tree / "core" / "src")])}
    spec = {"rows": rows, "max_challengers": cfg["max_challengers"],
            "allow_equal_frequency": cfg["allow_equal_frequency"], "feature_sets": list(cfg["feature_sets"])}
    with tempfile.TemporaryDirectory() as cwd:                   # never the source tree as working directory
        done = subprocess.run([sys.executable, "-c", PROBE], input=json.dumps(spec), capture_output=True, text=True,
                              env=env, cwd=cwd)
    if done.returncode != 0:
        raise RuntimeError(f"the V2 source failed: {done.stderr[-2000:]}")
    return json.loads(done.stdout)
