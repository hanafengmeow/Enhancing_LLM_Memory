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

## The token
A fine-grained Hugging Face token with write access to `hanafeng/elm-data` only, in `~/.config/elm/hf_token` on the
cluster (folder mode 700, file mode 600), typed in by the user (never in git, never shown to Claude). It is the one
exception to "no key goes to the cluster" (docs/cluster_explorer.md), allowed because it can reach nothing but this
repository (user, 2026-10-20).

## Code
common/offsite/ (manifest.py: the CSV; local.py: what of a run is only here, packing snapshots; hf_store.py:
Hugging Face; transfer.py: backup and fetch), scripts/offsite/backup.py and fetch.py; tests in tests/common/offsite/.
