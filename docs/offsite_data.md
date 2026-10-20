# Data not in git: the Hugging Face backup

Some results are not in git: GitHub refuses files over 100 MB, some tensors are git-ignored, and a run that is not
complete is never committed. They live in the cluster's clone, which is gone with the account. This file says where
their copy is, how it gets there, and how to get it back so the code can run on another machine (user, 2026-10-20).

## Where
| | |
|---|---|
| Repository | private Hugging Face dataset `hanafeng/elm-data` (https://huggingface.co/datasets/hanafeng/elm-data); base.yaml `offsite` |
| A file of a complete run | at the same path as in this repository: `data/runs/vectors/caa/2026-10-18_qwen3-32b_full_knr/diffs_c1.pt` on Hugging Face is that file here |
| A run folder that is not complete (an unfinished steer run's shard) | one `.tar.gz` per backup: `snapshots/<date>/data/runs/steer/<run>.shard1of4.tar.gz` |
| What was uploaded | `data/offsite.csv`, one row per object, written by the code (never by hand), in git |

Nothing on Hugging Face is replaced: an object already listed with the same sha256 is skipped, another sha256 at a
listed path is refused. A snapshot is a new object each day; the old ones stay. Hugging Face keeps a history too.

## data/offsite.csv
| Column | Meaning | Example |
|---|---|---|
| path | the file, or the run folder of a snapshot, in this repository | `data/runs/gap/2026-10-18_qwen3-32b_v3-candidates/candidate_logp.jsonl` |
| kind | `file` (of a complete run) or `snapshot` (a whole unfinished run folder) | `file` |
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
before it is moved into place, and a file already here is never replaced (one that differs is named and left alone).
A stage that misses such a file says so and prints this command (common/upstream.check_upstream,
stages/vectors/reuse.py). Reading the private repository needs a Hugging Face login on that machine
(`hf auth login`, or the token file below).

## Back it up (the cluster)
A CPU job, since a login node never runs our Python:
```
scripts/cluster/submit.sh --gpu none --hours 1 --mem 8G --name offsite-backup scripts/offsite/backup.py --runs <REF> [<REF> ...]
```
`backup.py --list` (same job form) prints what only that clone holds, per run, with sizes. The job uploads, writes
the rows into data/offsite.csv and commits and pushes it. The runs are chosen by name: what to keep is the user's
decision (2026-10-20: the pilot runs are not backed up).

## The token
A fine-grained Hugging Face token with write access to `hanafeng/elm-data` only, in `~/.config/elm/hf_token` on the
cluster (folder mode 700, file mode 600), typed in by the user (never in git, never shown to Claude). It is the one
exception to "no key goes to the cluster" (docs/cluster.md), allowed because it can reach nothing but this
repository (user, 2026-10-20).

## Code
common/offsite/ (manifest.py: the CSV; local.py: what of a run is only here, packing snapshots; hf_store.py:
Hugging Face; transfer.py: backup and fetch), scripts/offsite/backup.py and fetch.py; tests in tests/common/offsite/.
