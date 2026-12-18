"""V3-A's export at the pinned commit (settings a_interface), read through git and never from A's working tree.

    state   whether the commit is in this repository and each pinned file has its pinned sha256 there
    read    one pinned file's content at the commit
    run     A's own code at the commit, in another Python, producing what A exports for its five fixture items: the
            items (contract.generate_b_fixtures), its candidate records (contract.build_candidate_records), and its
            pair records (proposals.build_expanded_pairs with the V2 membership, then contract.build_pair_records),
            each list passed through A's own validators first

A's modules are written to a temporary package and imported there (their package name, experimental.selector_v3a,
does not exist on this branch); nothing is written to A's worktree or to this one. A missing commit or a changed file
is reported by ``state``, never replaced by a stored copy.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .. import sources

REPO = sources.FOLDER.parent
PACKAGE = "experimental/src/experimental/selector_v3a/"
PROBE = r"""
import json, sys
from a_export import contract, proposals
spec = json.load(sys.stdin)
items = contract.generate_b_fixtures()
candidates, pairs = [], []
for fx in items:
    meta = {k: fx[k] for k in ("task", "split_version", "model", "model_revision", "prompt_sha256", "pool_run",
                               "greedy_origin", "source_sha256", "block_id", "part")}
    candidates += contract.build_candidate_records({**fx, "paper_id": fx["item_id"]}, meta)
    rec = proposals.build_paper_record(fx["item_id"], fx["greedy_text"], fx["greedy_finish"], fx["options"], fx["k"])
    made = proposals.build_expanded_pairs(rec, max_challengers=spec["max_challengers"],
                                          strict_freq=not spec["allow_equal_frequency"])
    pairs += contract.build_pair_records(rec, made, meta)
contract.validate_candidate_records(candidates)
contract.validate_pair_records(pairs)
json.dump({"items": items, "candidate_records": candidates, "pair_records": pairs,
           "schema": contract.schema_spec_dict()}, sys.stdout)
"""


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True)


def read(path: str) -> bytes:
    """The content of ``path`` at the pinned commit; RuntimeError when git cannot give it."""
    done = _git("show", f"{sources.load_config()['a_interface']['commit']}:{path}")
    if done.returncode != 0:
        raise RuntimeError(f"A's {path} at the pinned commit is not in this repository")
    return done.stdout


def state() -> tuple[bool, str]:
    """``(usable, reason)``: usable when the commit is here and every pinned file has its pinned sha256."""
    cfg = sources.load_config()["a_interface"]
    if _git("cat-file", "-e", f"{cfg['commit']}^{{commit}}").returncode != 0:
        return False, f"A's commit {cfg['commit']} is not in this repository (fetch origin codex/selector-v3a)"
    for path, sha in cfg["files"].items():
        if hashlib.sha256(read(path)).hexdigest() != sha:
            return False, f"A's {path} at {cfg['commit']} is not the pinned bytes"
    return True, f"A's export at {cfg['commit']}"


def run() -> dict:
    """``{"items", "candidate_records", "pair_records", "schema"}`` as A's code at the pinned commit produces them
    (module docstring), with the settings' V2 pair membership. RuntimeError when the export is not usable."""
    usable, reason = state()
    if not usable:
        raise RuntimeError(reason)
    cfg = sources.load_config()
    spec = {"max_challengers": cfg["v2"]["max_challengers"], "allow_equal_frequency": cfg["v2"]["allow_equal_frequency"]}
    with tempfile.TemporaryDirectory() as tmp:
        package = Path(tmp) / "a_export"
        package.mkdir()
        for path in cfg["a_interface"]["files"]:
            if path.startswith(PACKAGE):
                (package / Path(path).name).write_bytes(read(path))
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
               "PYTHONPATH": os.pathsep.join([tmp, str(REPO / "core" / "src")])}
        done = subprocess.run([sys.executable, "-c", PROBE], input=json.dumps(spec), capture_output=True, text=True,
                              env=env, cwd=tmp)
    if done.returncode != 0:
        raise RuntimeError(f"A's code failed: {done.stderr[-2000:]}")
    return json.loads(done.stdout)
