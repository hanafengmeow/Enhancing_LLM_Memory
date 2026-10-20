"""The backup of runs' data that is not in git to the Hugging Face repository, and the fetch back
(docs/offsite_data.md; scripts/offsite/backup.py and fetch.py call ``run_backup`` and ``run_fetch``).

backup: every object of the named runs (local.objects_of_run) is checked before anything is uploaded; each one is
uploaded once, then listed in data/offsite.csv at once (a backup killed half-way keeps the rows of what it sent); an
object already listed with the same sha256 is skipped, one on Hugging Face but not listed is refused (manifest.add
refuses another sha256 at a listed path). Then the manifest is committed and pushed like a job's results.

fetch: the listed objects of the named runs come back to their repository paths, each checked against its sha256 in
a scratch folder (data/cache/offsite/) before it is moved into place. A file or folder already here is never
replaced: one that matches is reported as here, one that differs is reported and left as it is. Of several snapshots
of one unfinished run folder, the newest is fetched.
"""

from __future__ import annotations

import datetime as dt
import shutil
from collections.abc import Iterable
from pathlib import Path

from ..config import cache_dir, data_root, path
from ..files import sha256_file
from ..git.git_cli import check_clone_state, commit, git, push, repo_lock
from ..runs import resolve_run, runs_root
from . import manifest as mf
from .hf_store import default_store, settings
from .local import LocalObject, objects_of_run, pack, repo_path, unpack

SCRATCH = "offsite"          # data/cache/offsite/: packed snapshots before upload, downloads before the check


def manifest_file() -> Path:
    return path("offsite_manifest")


def run_folders() -> list[Path]:
    """Every run folder under data/runs/ (a folder with a run.json), shard folders included."""
    return sorted({f.parent for f in runs_root().rglob("run.json")})


def candidates(refs: Iterable[str] | None = None) -> list[LocalObject]:
    """What only this clone holds, for the named runs (None: every run folder)."""
    refs = list(refs) if refs is not None else [repo_path(d)[len("data/runs/"):] for d in run_folders()]
    return [o for ref in refs for o in objects_of_run(ref)]


def size_of(o: LocalObject) -> int:
    return o.local.stat().st_size if o.kind == mf.FILE else sum(f.stat().st_size for f in o.local.rglob("*") if f.is_file())


def backup(refs: list[str], store, today: str, manifest: Path, scratch: Path, log=print) -> dict:
    """Upload the objects of ``refs`` not uploaded yet; returns {"uploaded": [hf paths], "skipped": [hf paths]}."""
    snapshots = settings()["snapshots"]
    objects = candidates(refs)                       # every run is checked before anything is sent
    entries = mf.read(manifest)
    out = {"uploaded": [], "skipped": []}
    for o in objects:
        local = o.local if o.kind == mf.FILE else pack(o.local, scratch / f"{o.local.name}.tar.gz")
        try:
            hf = mf.hf_path_of(o.path, o.kind, today, snapshots)
            entry = mf.Entry(o.path, o.kind, local.stat().st_size, sha256_file(local), hf, today)
            entries, new = mf.add(entries, entry)     # refuses another sha256 at a listed path
            if not new:
                out["skipped"].append(hf)
                log(f"already backed up: {hf}")
                continue
            if store.exists(hf):
                raise mf.ManifestError(f"{hf} is on Hugging Face but not in {manifest}: look at it before backing up again")
            log(f"uploading {hf} ({entry.bytes / 1e6:.1f} MB)")
            store.upload(local, hf, f"{o.kind}: {o.path}")
            mf.write(manifest, entries)
            out["uploaded"].append(hf)
        finally:
            if o.kind == mf.SNAPSHOT:
                local.unlink(missing_ok=True)
    return out


def selected(entries: list[mf.Entry], refs: list[str] | None) -> list[mf.Entry]:
    """The rows of the named runs (None: all), the newest snapshot of each run folder only."""
    if refs is None:
        rows = entries
    else:
        rows = []
        for ref in refs:
            mine = mf.of_run(entries, repo_path(resolve_run(ref)))
            if not mine:
                raise ValueError(f"{ref}: nothing of this run is in {manifest_file()}")
            rows += mine
    newest: dict[str, mf.Entry] = {}
    for e in rows:
        if e.kind == mf.FILE or e.path not in newest or e.uploaded > newest[e.path].uploaded:
            newest[e.hf_path if e.kind == mf.FILE else e.path] = e
    return sorted(newest.values(), key=lambda e: e.hf_path)


def fetch(refs: list[str] | None, store, manifest: Path, scratch: Path, log=print) -> dict:
    """Bring the listed objects back; returns {"fetched": [...], "here": [...], "differs": [...]} (repository paths)."""
    out = {"fetched": [], "here": [], "differs": []}
    root = data_root()
    for e in selected(mf.read(manifest), refs):
        dest = root / e.path
        if dest.exists():
            same = e.kind == mf.SNAPSHOT or sha256_file(dest) == e.sha256
            out["here" if same else "differs"].append(e.path)
            log(f"{'already here' if same else 'HERE BUT DIFFERENT, left as it is'}: {e.path}")
            continue
        got = store.download(e.hf_path, scratch)
        if got.stat().st_size != e.bytes or sha256_file(got) != e.sha256:
            got.unlink(missing_ok=True)
            raise mf.ManifestError(f"{e.hf_path}: the download does not match its sha256 in {manifest}; nothing was placed")
        if e.kind == mf.FILE:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(got), dest)
        else:
            unpack(got, root)
            got.unlink()
        out["fetched"].append(e.path)
        log(f"fetched {e.path}")
    return out


def commit_manifest(manifest: Path, refs: list[str]) -> tuple[bool, bool]:
    """Commit data/offsite.csv in this clone and push it if that is a fast-forward: (committed, pushed)."""
    repo = data_root()
    with repo_lock(repo):
        check_clone_state(repo)
        git(repo, "add", "--", repo_path(manifest))
        committed = commit(repo, f"Offsite backup: {', '.join(refs)} (data/offsite.csv)", [repo_path(manifest)])
        pushed = push(repo)[0] if committed else False
    return committed, pushed


def run_backup(refs: list[str] | None, list_only: bool, no_commit: bool, log=print) -> int:
    """scripts/offsite/backup.py: --list prints what only this clone holds; else back up ``refs`` and commit."""
    if list_only or not refs:
        for o in candidates(refs):
            log(f"{o.kind:8s} {size_of(o) / 1e6:10.1f} MB  {o.path}")
        return 0
    m = manifest_file()
    out = backup(refs, default_store(), dt.date.today().isoformat(), m, cache_dir(SCRATCH), log)
    log(f"uploaded {len(out['uploaded'])}, already there {len(out['skipped'])}")
    if out["uploaded"] and not no_commit:
        committed, pushed = commit_manifest(m, refs)
        log(f"{repo_path(m)}: {'committed' if committed else 'unchanged'}, {'pushed' if pushed else 'not pushed'}")
    return 0


def run_fetch(refs: list[str] | None, log=print) -> int:
    """scripts/offsite/fetch.py: fetch the named runs (None: everything listed)."""
    out = fetch(refs, default_store(), manifest_file(), cache_dir(SCRATCH), log)
    log(f"fetched {len(out['fetched'])}, already here {len(out['here'])}, different here {len(out['differs'])}")
    return 1 if out["differs"] else 0
