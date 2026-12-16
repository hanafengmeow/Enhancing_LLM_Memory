# Data on Hugging Face: the backup of every run folder and of the rest of data/

Some results are not in git: GitHub refuses files over 100 MB, some tensors are git-ignored, and a run that is not
complete is never committed. They live in the cluster's clone, which is gone with the account. So every run folder is
backed up whole to Hugging Face, its files in git included, and so is everything else of data/ that git holds: the
copy there holds every result without git, and the data of later runs goes there too (user, 2026-10-20; the
cluster's copies are kept, and since 2026-12-09 a file may be deleted there only after a check confirms a
byte-identical copy on Hugging Face and the user approves; the first such deletion: docs/runs/gpu_log.md, 12-09). This file says
where the copy is, how it gets there, and how to get it back so the code can run on another machine.

## Where
| | |
|---|---|
| Repository | private Hugging Face dataset `hanafeng/elm-data` (https://huggingface.co/datasets/hanafeng/elm-data); base.yaml `offsite` |
| A file of a complete run (every file, in git or not) | at the same path as in this repository: `data/runs/vectors/caa/2026-10-18_qwen3-32b_full_knr/diffs_c1.pt` on Hugging Face is that file here |
| A run folder that is not complete (an unfinished steer run's shard, an old partial run) | not backed up while it is written (user, 2026-10-20: one backup when the run is complete, no growing copies); only when named with `--runs`, as one `.tar.gz`: `snapshots/<date>/data/runs/steer/<run>.shard1of4.tar.gz` (so were the A100 run full2_knr's 4 shards, which stopped at 12 layers and will never be complete) |
| A split (`data/splits/<name>`), `data/external` | file by file at their repository paths (they never change) |
| `data/prepared` (rebuilt only on purpose), the files directly in data/ (INDEX.md, README.md, offsite.csv; the target `data/_top`) | one `.tar.gz` per backup: `snapshots/<date>/data/prepared.tar.gz`, `snapshots/<date>/data/_top.tar.gz`; only what git tracks (the unpacked co-author caches are git-ignored copies of the parts in git) |
| What was uploaded | `data/offsite.csv`, one row per object, written by the code (never by hand), in git |

Each run's new objects go up in one Hugging Face commit. Nothing on Hugging Face is replaced: an object already
listed with the same sha256 is skipped, another sha256 at a listed path is refused. A snapshot is a new object each day; the old ones stay; one that changed since today's
snapshot is skipped with a message and taken the next day. Hugging Face keeps a history too.
An object that is on Hugging Face but not in `data/offsite.csv` (a backup killed between its upload and its
manifest write) is adopted: when the sha256 Hugging Face holds equals the local file's, the row is written with the
day's date and nothing is uploaded; when the two differ the backup refuses and names both. One backup runs at a
time: it holds the claim `offsite-backup` (`data/cache/claims/`, common/claims.py) from its first upload to its
commit, a second backup waits up to 30 minutes for it and then exits with status 2 having done nothing, and every
write of `data/offsite.csv` first merges with what is on disk, under the clone's git lock, so no row is ever dropped.

## data/offsite.csv
| Column | Meaning | Example |
|---|---|---|
| path | the file, or the run folder or data/ part of a snapshot, in this repository | `data/runs/gap/2026-10-18_qwen3-32b_v3-candidates/candidate_logp.jsonl` |
| kind | `file` (of a complete run) or `snapshot` (a whole run folder that is not complete) | `file` |
| bytes | size of the uploaded object | `167501919` |
| sha256 | of the uploaded object; a fetch is checked against it | |
| hf_path | where it is on Hugging Face | same as path for a file; `snapshots/2026-10-20/<path>.tar.gz` for a snapshot |
| uploaded | the date of the upload | `2026-10-20` |

## Get it back (any machine)
```
python scripts/offsite/fetch.py --runs vectors/caa/2026-10-18_qwen3-32b_full_knr
python scripts/offsite/fetch.py --all
```
Each object lands at its `path`, so the code finds it where it always reads it; a file is checked against its sha256
before it is moved into place, and a file already here is never replaced (one that differs is named and left alone;
of a snapshot only the missing files are extracted, and a run folder that is here is skipped).
A stage that misses such a file says so and prints this command (common/upstream.check_upstream,
stages/vectors/reuse.py). Reading the private repository needs a Hugging Face login on that machine
(`hf auth login`, or the token file below).

## Automatic backup after every GPU job
`scripts/cluster/submit.sh` queues, with every GPU submission, one CPU job on partition short that starts when the
submission's last job ends, whatever the outcome (the merge of a sharded run, the checks job, or the job or chain
itself): `scripts/offsite/backup.py --runs-file ~/elm_logs/runs_<jobid>.txt` backs up the complete runs that job
listed and commits data/offsite.csv. Its log is `<name>_backup_<jobid>.log`; `--no-backup` leaves it out; a CPU
submission (`--gpu none`) queues none. A backup that fails changes nothing of the experiment: run the backup by hand.

## Back it up by hand (the cluster)
A CPU job, since a login node never runs our Python:
```
scripts/cluster/submit.sh --gpu none --hours 1 --mem 8G --name offsite-backup scripts/offsite/backup.py --runs <REF> [<REF> ...]
```
A target is a run reference (below data/runs/) or a part of data/: `data/prepared`, `data/external`,
`data/splits/<name>`, `data/_top`. Every complete run and part of data/ instead of named ones: `--all`, with `--exclude` globs to leave out (2026-10-20, user: the
pilot's vectors runs are not backed up: `--exclude 'vectors/caa/*_v3_pilot_*'`). `--list` (same job form) prints
what would go up, per run, with sizes, and uploads nothing. The job uploads, writes the rows into data/offsite.csv and
commits and pushes it. A complete run whose not_in_git.txt names a file this clone lacks is refused (back it up where
it was made).

## Copies in the public dataset `hanafeng/llm-hidden-states-dec2026` (2026-12-16)
Why: the private storage of the account was at 95.6 of 100 GB (the user, 2026-12-16); the largest object, the hidden
states of experimental/candidate_state (50.6 GB), is not needed by any later step, so the user approved a copy to a
new PUBLIC dataset (its name carries no project words: the paper is under double-blind review) and asked that the
migration be recorded here. The originals were then deleted from `hanafeng/elm-data` (the user, 2026-12-16: "delete
the originals in elm-data, do not squash the history yet"): commit a4c89604df1a31434225101289955d33513710a2 removed the
43 files (head before 4abd9c857b753961c93c00ed240aacf46f98b1f5); the read run `..._build-tune-starts-read` stays there.
The public copy was checked again (43 of 43, size and sha256) right before the deletion. Then the history was squashed
(the user, 2026-12-16: "squash it", after being told that elm-data's past versions are then gone; the record of what was
backed up stays in git: each offsite.csv, the commits, this file): head 1afc488c1348976e26beff54e5e6442e5979e089 (1,196
commits) became 83ff48cb414159362e1af77d5c335c89308e0e90 (1 commit); the 4,395 current files are identical before and
after (path, size, sha256: checked). elm-data has no older versions from here on.
The squash freed nothing (checked with HfApi.list_lfs_files): deleting files and squashing the history leave the large
(LFS) objects in the repository; still 1,805 objects, 95.63 GB, 46 of them used by no current file (the 42 candidate_state
objects, 50.57 GB, and 4 gen_select group/sample files deleted earlier, 0.14 GB). With the user's yes the 42
candidate_state objects were permanently deleted (HfApi.permanently_delete_lfs_files, 2026-12-16), after checking that
each of them is in the public dataset with the same sha256, size and path; the 4 other unused objects were left. After:
elm-data 1,763 objects, 45.06 GB; the storage page shows 45.1 of 100 GB private; the public dataset still lists its 42
objects (50.57 GB), and after the deletion an anonymous download of one file from it (states_005.pt, Explorer CPU job 12657214) gave the size and sha256 of offsite.csv: the public copy does not depend on elm-data. Explorer's clone keeps the folder (48 GiB) as a fallback. Lesson: on Hugging Face only a permanent
deletion of the LFS objects frees private storage.
The 43 rows stay in experimental/data/offsite.csv on purpose: the backup skips a listed object, so Explorer's clone,
which still holds the folder (48 GiB), never uploads it to elm-data again.

| | |
|---|---|
| What | the 43 files of `experimental/data/runs/candidate_state/2026-12-09_qwen3-32b_build-tune-starts/` (rows.jsonl.gz, run.json, states_*.pt; 50,570,592,519 bytes), the rows of experimental/data/offsite.csv under that folder |
| Where | `datasets/hanafeng/llm-hidden-states-dec2026`, public, the same relative paths; head 12b03c319f16ea767c66a531d319b2238bb17113 after 11 commits |
| How | an Explorer CPU job (12657068, gpu-jobs, the user's yes in that session): each local file's size and sha256 checked against offsite.csv before upload (any mismatch: nothing uploaded), uploaded in commits of about 5 GB, then every remote file's size and LFS sha256 checked |
| Checked | 43 of 43 equal to offsite.csv (the job's report); checked again from the laptop by method-v4 (read-only file listing of the public repo: 0 files differ, none missing, no extra file but `.gitattributes`) |
| Record | `experimental/data/offsite_public_copies.tsv`: per file the path, bytes, sha256, remote size and sha256, the commit that wrote it, verified |
| Token | write access to the new dataset was added to the cluster token `elm-cluster-backup` (repository permissions, the same as for elm-data), in the user's browser on 2026-12-16 |
| Get it back | `core/scripts/fetch.py` reads only `hanafeng/elm-data`, so for these 43 files it now fails (not on Hugging Face at elm-data's head). Instead: `hf download hanafeng/llm-hidden-states-dec2026 --repo-type dataset --include "experimental/data/runs/candidate_state/2026-12-09_qwen3-32b_build-tune-starts/*" --local-dir <clone>` on a cluster (never the laptop: CLAUDE.md), then check each file against offsite_public_copies.tsv |

## The token
A fine-grained Hugging Face token with write access to `hanafeng/elm-data` only, in `~/.config/elm/hf_token` on the
cluster (folder mode 700, file mode 600), typed in by the user (never in git, never shown to Claude). It is the one
exception to "no key goes to the cluster" (docs/cluster_explorer.md), allowed because it can reach nothing but this
repository (user, 2026-10-20).

## Code
common/offsite/ (manifest.py: the CSV; local.py: what of a run is only here, packing snapshots; hf_store.py:
Hugging Face; transfer.py: backup and fetch), scripts/offsite/backup.py and fetch.py; tests in tests/common/offsite/.
