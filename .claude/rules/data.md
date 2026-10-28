---
paths:
  - "data/**"
  - "*/data/**"
---
# Data and runs

## Folders and their rules
| Folder | Holds | Rule |
|---|---|---|
| data/external/ | the old team's release files | read only |
| data/prepared/ | Step 0 output: papers and MC questions | rebuilt only on purpose |
| data/prepared/collaborators_cache/, data/prepared/coauthors_cache_1of4..4of4.tar.gz | the raw Semantic Scholar fetches (collaborators: 2026-10-05, 279 files; co-authors: the keyless fetch of plan_v3 section 10, in git only as the four tar.gz parts; the unpacked coauthors_cache/ and coauthors.jsonl are git-ignored) | raw data, the only copy: never deleted or rewritten; not a cache although the folders are named so |
| data/splits/<name>/ | split.csv + card.json (source run, bins, fractions, seed) | frozen once a run used it; a new split gets a new name |
| data/runs/<stage>/<run_id>/ | every result | written once, never edited; new settings → new run. figures/ is the one part of a finished run that may be redrawn: it is derived from the run's own tables by the stage's figures.py; figures/README.md records the commit that drew them (user, 2026-10-22) |
| data/runs/vectors/<method>/<run_id>/ | vector runs, grouped by method | same |
| data/cache/ | resume caches | deletable; never a result |
| data/offsite.csv | what of the data not in git is in the Hugging Face backup, one row per object (docs/offsite_data.md) | written by common/offsite/ only, never by hand |
| data/INDEX.md | one line per run | rebuilt in full from the run.json files by common/index.py; never edited by hand |
| <folder>/data/inputs/ (core/ or an experiment) | copies of the data files the folder needs + manifest.csv (file, source = the repo path copied from, sha256) | copied once, never edited; checked by tests/test_experiments.py |
| <name>/data/runs/<step>/<run_id>/ | an experiment's results, written through shared_core.common.runs | the rules of data/runs/; no index (data/INDEX.md is CAA's only) |
| <name>/data/offsite.csv | what of the experiment's data/ is in the Hugging Face backup | written by shared_core.common.offsite only; the same dataset as CAA's, paths <name>/data/..., so they never meet CAA's |

## Run folders
- run_id = <date>_<model>_<tag>, e.g. 2026-10-12_qwen3-32b_cluster-open. A comparison run: <date>_compare-<name>.
- Every run folder has run.json (settings, upstream run ids, input sha256, the git commit of the code, torch and transformers versions), a generated README.md (every file and column explained) and its own figures/.
- A run is continued only by code that writes the same rows: common/runs.check_code_commit refuses when a file that can change them (provenance.output_changes: Python under src/ and scripts/ except scripts/cluster/, base.yaml, models.yaml, the prompts, the run's own experiment file) differs from a code commit run.json records; any other commit continues the run as a new segment. When the differing files cannot change the rows the run holds (its GPU tensors are complete and only the CPU tail is recomputed from them), the same command with `--accept-code-change REASON` continues it: the decision is recorded in run.json `code_changes_accepted` (from, to, files, reason, date; one entry per acceptance) and stated in the run's README, and no other check (claims, settings, upstream runs) is bypassed. (2026-10-15: user: the vectors runs a and c_mid, OOM-killed in the checks at commit 51da00d, finished at 96c820d)
- Upstream results are referenced by run id, never by path. Before running, the code checks that each one exists, is complete, used the same model identity, and agrees with the other upstream runs (the same split, the same label run, the same input sha256); otherwise the run is refused. (2026-10-14: audit: vectors accepted a label run other than the split's, steer did not compare its vectors runs' split, the gap run had no input hashes)
- Splits are created only by scripts/split/make.py. No stage creates a split by itself.
- core/ and an experiment folder never read the root's data/: each file they need is copied into <folder>/data/inputs/ and listed in its manifest.csv, and a run card names the copies. Wrong: reading ../data/splits/v3/split.csv. Right: gen_select/data/inputs/split.csv with the row `split.csv,data/splits/v3/split.csv,81c448e0…`. The one file of the root's data/ they write is the backup claim data/cache/claims/offsite-backup.claim.json (git-ignored), shared with CAA's backup so two backups never upload at once. (2026-10-27/28: user)
- When files move, update the paths inside run.json in place and add nothing else.
- A GPU stage writes every raw measurement it computes (per paper, per setting, per candidate, per token: probabilities, log p, hidden-state differences, answers), never only summaries, so a later change of a rule or a metric is recomputed from the stored data without a new GPU run. (2026-10-14: user, "All the complete data of the earlier steps must be kept safe") Generated text counts: a sampling or generation step also writes each token and its log p. Wrong (2026-10-28, gen-select Step 1): sampled answers stored as text only, so ranking them by probability needed a new GPU run. Right: rows carry token_ids, token_logp and the end token's log p. (2026-10-28: user, "design doc 不是写了要存概率")

## Columns and metrics
- Every column a stage writes is explained in the "Metrics" table of that stage's README.md or, for shared metrics, in src/elm/authorship/metrics/README.md. The architecture test fails otherwise.

## Cluster runs
- Run folders made on the cluster are written in the cluster's git clone (home folder, never purged) and reach GitHub through git: the job commits and pushes them, or the next submit.sh (plain git) or scripts/cluster/sync.sh (a CPU job) does (docs/cluster_explorer.md e). Files over 95 MB and the git-ignored tensors stay in that clone; every run folder, whole, is also backed up to Hugging Face (docs/offsite_data.md: scripts/offsite/backup.py on the cluster, fetch.py anywhere); the clone's copies are never deleted (user, 2026-10-20). An experiment's runs reach GitHub through core/scripts/push_results.py --experiment <name> and Hugging Face through core/scripts/backup.py --experiment <name>; the shared launcher calls them for an experiment's jobs, and sync.sh commits each experiment's runs before the root's sync rebases and pushes once. A file over 95 MB is listed in its run's not_in_git.txt (written by common/git/publish.py), and check_upstream refuses that run wherever the file is missing.
- After every cluster job: before any later job is submitted, check that the run is the same in three places: the clone on the cluster (run.json status complete), the commit on GitHub, and the laptop after push_results.py --sync (the same files, the same sha256 in run.json's inputs and the same file count; files over 95 MB by not_in_git.txt). A mismatch stops the chain: report it to the user, submit nothing until it is explained. (2026-10-15: user)
