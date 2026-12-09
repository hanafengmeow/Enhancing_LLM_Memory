"""The backup of an experiment's run folders and of the rest of its data/ that git holds to the Hugging Face
repository, and the fetch back (docs/offsite_data.md; core/scripts/backup.py and fetch.py call ``run_backup`` and
``run_fetch``).

backup: every object of the named targets (local.objects_of: files of what never changes, a snapshot of what may) is
checked before anything is uploaded, and the list of targets and that check (complete or not, files or a snapshot) are
made under the clone's publish lock (git_cli.repo_lock, the lock push_results and sync hold while they commit and
rebase), so a rebase that briefly removes a run's tracked run.json never turns a complete run into a snapshot
(2026-12-09: shard17of20 of a popqa answer run was uploaded as a snapshot that way); each target's new objects go up
in one Hugging Face commit and are listed in
data/offsite.csv at once (a backup killed half-way keeps the rows of what it sent). An object already listed with the
same sha256 is skipped; another sha256 at a listed path is refused (manifest.add). An object on Hugging Face but not
listed (a backup killed between its upload and its manifest write) is adopted, listed with today's date, when the
sha256 Hugging Face holds equals the local one (hf_store.sha256), and refused otherwise: nothing on Hugging Face is
ever written over, nothing here is ever replaced. One backup runs at a time: it holds the claim ``offsite-backup``
(common/claims.py) from the first upload to the end, and a second backup waits for it (CLAIM_WAIT_S, then exits BUSY
with nothing done). The manifest is written after every target, merged with what is on disk then under the clone's
lock (git_cli.repo_lock; manifest.merge), so rows another writer added meanwhile are never dropped. Then the manifest
is committed and pushed like a job's results.

fetch: the listed objects of the named runs come back to their repository paths, each checked against its sha256 in
a scratch folder (data/cache/offsite/) before it is moved into place. A file already here is never replaced: one
that matches is reported as here, one that differs is reported and left as it is; a snapshot whose run folder is
here is skipped, and of any other only its missing files are extracted. Of several snapshots of one target, the
newest is fetched.
"""

from __future__ import annotations

import datetime as dt
import fnmatch
import shutil
from collections.abc import Callable, Iterable
from pathlib import Path

from .. import claims
from ..config import cache_dir, data_root
from ..files import sha256_file
from ..git.git_cli import check_clone_state, commit, git, push, repo_lock
from ..git.publish import job_refs
from ..runs import CLAIMS_FOLDER, is_finished, resolve_run, runs_root
from . import manifest as mf
from .hf_store import default_store, settings
from .local import LocalObject, data_dir, data_targets, objects_of, pack, repo, repo_path, target_path, unpack

SCRATCH = "offsite"          # data/cache/offsite/: packed snapshots before upload, downloads before the check
CLAIM = "offsite-backup"     # data/cache/claims/offsite-backup.claim.json: the one backup that writes the manifest now
CLAIM_WAIT_S, CLAIM_STEP_S = 1800.0, 30.0   # how long a second backup waits for the first (submit.sh queues one backup
                                            # job per submission; two may start together), and how often it looks
BUSY = 2                     # exit status of backup.py when another backup still held the claim after CLAIM_WAIT_S


def manifest_file() -> Path:
    return data_root() / "data" / "offsite.csv"          # <experiment>/data/offsite.csv: this experiment's rows only


def claim_file() -> Path:
    """The SAME claim file as CAA's backup (elm.common.offsite.transfer.claim_file: the repository's
    data/cache/claims/offsite-backup.claim.json), so a CAA backup and an experiment's never upload at once."""
    return repo().joinpath("data", *CLAIMS_FOLDER, CLAIM + claims.SUFFIX)


def run_folders() -> list[Path]:
    """Every run folder under data/runs/ (a folder with a run.json), shard folders included."""
    return sorted({f.parent for f in runs_root().rglob("run.json")})


def complete_runs(refs: Iterable[str]) -> list[str]:
    """The references of ``refs`` whose run is complete (an unfinished run is backed up only when named: user,
    2026-10-20: no snapshots while a run is written, one backup when it is complete)."""
    return [r for r in refs if is_finished(resolve_run(r))]


def refs_of(refs: Iterable[str] | None, exclude: Iterable[str] = ()) -> list[str]:
    """The targets to back up: ``refs``, or every complete run and every part of data/ that git holds when None;
    minus those matching a glob of ``exclude`` (fnmatch on the reference, e.g. ``vectors/caa/*_v3_pilot_*``)."""
    if refs is None:
        refs = complete_runs(repo_path(d)[len(data_dir() + "/runs/"):] for d in run_folders()) + data_targets()
    return [r for r in refs if not any(fnmatch.fnmatch(r, g) for g in exclude)]


def size_of(o: LocalObject) -> int:
    return sum(f.stat().st_size for f in o.files)


def write_manifest(manifest: Path, entries: list[mf.Entry], lock: Callable = repo_lock) -> list[mf.Entry]:
    """Write ``entries`` merged with the rows on disk now (manifest.merge: another backup may have added rows since
    this one read the file), under the lock of the clone that holds the manifest (the lock a publish holds too);
    returns the merged rows, which the backup goes on with."""
    with lock(manifest.parent):
        merged = mf.merge(entries, mf.read(manifest))
        mf.write(manifest, merged)
    return merged


def backup(refs: list[str], store, today: str, manifest: Path, scratch: Path, log=print, lock: Callable = repo_lock) -> dict:
    """Upload what of ``refs`` is not uploaded yet, one Hugging Face commit per target; returns
    {"uploaded": [hf paths], "adopted": [hf paths already there with the same sha256, listed now], "skipped": [hf paths]}."""
    snapshots = settings()["snapshots"]
    with lock(repo()):                                        # no rebase of the clone while the targets are checked
        plan = [(ref, objects_of(ref)) for ref in refs]      # every target is checked before anything is sent
    entries, there = mf.read(manifest), store.paths()
    out = {"uploaded": [], "adopted": [], "skipped": []}
    for ref, objects in plan:
        packed, new, adopted = [], [], []
        try:
            for o in objects:
                local = o.files[0]
                if o.kind == mf.SNAPSHOT:
                    local = pack(o.files, scratch / f"{Path(o.path).name}.tar.gz")
                    packed.append(local)
                hf = mf.hf_path_of(o.path, o.kind, today, snapshots)
                entry = mf.Entry(o.path, o.kind, local.stat().st_size, sha256_file(local), hf, today)
                try:
                    entries, is_new = mf.add(entries, entry)  # refuses another sha256 at a listed path
                except mf.ManifestError as e:
                    if o.kind != mf.SNAPSHOT:
                        raise                                 # a finished file that changed: stop
                    log(f"not backed up today: {e}")          # today's snapshot exists: the next one is tomorrow's
                    out["skipped"].append(hf)
                    continue
                if not is_new:
                    out["skipped"].append(hf)
                elif hf in there:
                    remote = store.sha256(hf, scratch)        # uploaded by a backup killed before its manifest write?
                    if remote != entry.sha256:
                        raise mf.ManifestError(f"{hf} is on Hugging Face (sha256 {remote[:12]}) but not in {manifest}, and "
                                               f"the copy here differs ({entry.sha256[:12]}): look at both before backing "
                                               "up again; nothing was uploaded or replaced")
                    adopted.append(entry)
                else:
                    new.append((local, entry))
            if new:
                log(f"uploading {ref}: {len(new)} file(s), {sum(e.bytes for _, e in new) / 1e6:.1f} MB")
                store.upload([(local, e.hf_path) for local, e in new], f"{ref}: {len(new)} file(s)")
            if adopted:
                log(f"adopted {ref}: {len(adopted)} file(s) already on Hugging Face with the same sha256 but not listed "
                    "(a backup killed before it wrote the manifest), listed now")
            if new or adopted:
                entries = write_manifest(manifest, entries, lock)
                out["uploaded"] += [e.hf_path for _, e in new]
                out["adopted"] += [e.hf_path for e in adopted]
            else:
                log(f"already backed up: {ref}")
        finally:
            for p in packed:
                p.unlink(missing_ok=True)
    return out


def selected(entries: list[mf.Entry], refs: list[str] | None) -> list[mf.Entry]:
    """The rows of the named targets (None: all), the newest snapshot of each target only."""
    if refs is None:
        rows = entries
    else:
        rows = []
        for ref in refs:
            mine = mf.of_run(entries, target_path(ref))
            if not mine:
                raise ValueError(f"{ref}: nothing of it is in {manifest_file()}")
            rows += mine
    newest: dict[str, mf.Entry] = {}
    for e in rows:
        if e.kind == mf.FILE or e.path not in newest or e.uploaded > newest[e.path].uploaded:
            newest[e.hf_path if e.kind == mf.FILE else e.path] = e
    return sorted(newest.values(), key=lambda e: e.hf_path)


def fetch(refs: list[str] | None, store, manifest: Path, scratch: Path, log=print) -> dict:
    """Bring the listed objects back; returns {"fetched": [...], "here": [...], "differs": [...]} (repository paths)."""
    out = {"fetched": [], "here": [], "differs": []}
    root = repo()
    for e in selected(mf.read(manifest), refs):
        dest = root / e.path
        if dest.exists():          # a file of a complete run, or the folder of a snapshot (data/_top is no folder)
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
            extracted, _ = unpack(got, root)       # never replaces a file that is here
            got.unlink()
            if not extracted:
                out["here"].append(e.path)
                log(f"already here: {e.path}")
                continue
        out["fetched"].append(e.path)
        log(f"fetched {e.path}")
    return out


def commit_manifest(manifest: Path, refs: list[str]) -> tuple[bool, bool]:
    """Commit data/offsite.csv in this clone and push it if that is a fast-forward: (committed, pushed)."""
    clone = repo()
    with repo_lock(clone):
        check_clone_state(clone)
        git(clone, "add", "--", repo_path(manifest))
        committed = commit(clone, f"Offsite backup: {', '.join(refs)} ({repo_path(manifest)})", [repo_path(manifest)])
        pushed = push(clone)[0] if committed else False
    return committed, pushed


def run_backup(refs: list[str] | None, exclude: list[str], list_only: bool, no_commit: bool,
               runs_file: str | None = None, log=print) -> int:
    """core/scripts/backup.py: the targets ``refs`` (None: every complete run and every part of <experiment>/data/ in git), or
    the complete runs a job listed in ``runs_file`` (its $ELM_JOB_RUNS: the backup job submit.sh queues after a GPU
    job), minus ``exclude``; --list prints what would be backed up, else back them up and commit <experiment>/data/offsite.csv.
    Returns the exit status: 0, or BUSY when another backup held the claim for CLAIM_WAIT_S (nothing done)."""
    with repo_lock(repo()):                                  # the list of targets, as the plan (backup): no rebase meanwhile
        if runs_file is not None:
            listed = job_refs(runs_file)
            refs = complete_runs(listed)
            log(f"{runs_file}: {len(listed)} run(s) listed, {len(refs)} complete: {', '.join(refs) or 'nothing to back up'}")
            if not refs:
                return 0
        chosen = refs_of(refs, exclude)
    if list_only:
        for ref in chosen:
            for o in objects_of(ref):
                log(f"{o.kind:8s} {size_of(o) / 1e6:10.1f} MB  {o.path}")
        return 0
    try:
        claims.claim_wait(claim_file(), CLAIM, CLAIM_WAIT_S, CLAIM_STEP_S, log=log)
    except claims.ClaimError as e:
        log(f"another backup is running and this one gave up (nothing was uploaded or written): {e}")
        return BUSY
    try:
        m = manifest_file()
        out = backup(chosen, default_store(), dt.date.today().isoformat(), m, cache_dir(SCRATCH), log)
        log(f"uploaded {len(out['uploaded'])} file(s), adopted {len(out['adopted'])}, already there {len(out['skipped'])}")
        if (out["uploaded"] or out["adopted"]) and not no_commit:
            committed, pushed = commit_manifest(m, chosen if refs is not None else ["every run and the rest of data/"])
            log(f"{repo_path(m)}: {'committed' if committed else 'unchanged'}, {'pushed' if pushed else 'not pushed'}")
    finally:
        claims.release(claim_file())
    return 0


def run_fetch(refs: list[str] | None, log=print) -> int:
    """core/scripts/fetch.py: fetch the named targets (None: everything listed)."""
    out = fetch(refs, default_store(), manifest_file(), cache_dir(SCRATCH), log)
    log(f"fetched {len(out['fetched'])}, already here {len(out['here'])}, different here {len(out['differs'])}")
    return 1 if out["differs"] else 0
