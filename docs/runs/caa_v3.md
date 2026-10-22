# Run sheet: CAA plan v3 on the Explorer cluster

**Superseded on 2026-10-18 by docs/runs/full_design.md** (the full design of docs/experiment_design.md: no speed test,
no proxy check, no screens). Kept for the record of segments 1-3 (Step 1, the pilot); not a plan any more. The
segments that never ran (3b the proxy check, 4 the screens, 5 the tune run, 6 the test) were cut from this file and
their configs removed from config/experiments/ on 2026-10-21 (user; git keeps both: the commit before that date).

**Status (2026-10-14):** written before any job ran. Segments 1-6 are GPU jobs on the cluster, each submitted only
after the user has seen its config file (experiments.md). The CPU steps between them run on the laptop. Plan:
docs/discussions/caa/plan_v3.md; cluster procedure, and where the clone, the environment, the model and the logs
live: docs/cluster_explorer.md and the cluster skill. Code and results move only through git: the laptop pushes code and
its CPU results, `submit.sh` pulls them into the cluster's clone before every submission, and every job commits
and pushes the runs it wrote (docs/cluster_explorer.md e).

## Before the first job (laptop, CPU)

| # | Do | Command | Writes | Check |
|---|---|---|---|---|
| A | build the real-team questions, the second draw for 500 papers and the candidate lists; then the coauthor questions | `.venv/bin/python scripts/prepare/build_team_items.py`; `gunzip -k data/prepared/coauthors.jsonl.gz` and `.venv/bin/python scripts/prepare/build_coauthor_items.py` | data/prepared/mc_team.jsonl, mc_team_b.jsonl, candidates.jsonl, mc_coauthor.jsonl | done 2026-10-14; rebuilt 0f4efdf with the shown-form author key (mc_team, mc_team_b, candidates unchanged; 141 coauthor items changed); `--rebuild-check` of both scripts gives byte-identical files and the build card team_items_card.json records them |
| B | the cluster's clone, its deploy key and identity, once | docs/cluster_explorer.md section a (the user adds the key on GitHub) | ~/Enhancing_LLM_Memory, ~/.ssh/elm_deploy | `git -C ~/Enhancing_LLM_Memory log -1` on the cluster shows the laptop's last commit |
| C | the environment and Qwen3-32B in the course folder, once | docs/cluster_explorer.md section b (`setup_env.sh`; the copy from scratch before 2026-11-03, else `download_models.sh`) | /courses/CS7980.202710/students/feng.yi3/envs/elm, hf_cache | the env log ends with "the installed versions are those of .../elm.lock.txt" and "done"; the model adds up to 65.5 GB |

Every GPU segment below starts with the user's yes and the smoke test: the same script and config on the real
model, Qwen3-32B, with 5 papers (steer: 3) and its own tag, about 15 GPU minutes (the 0.6B model is no longer kept,
user 2026-10-14):

```bash
scripts/cluster/submit.sh --hours 1 --name smoke-<segment> <script> --exp <config> --limit 5 --tag smoke-<segment>
```

## Segment 1: speed test (about 0.5 h)

| | |
|---|---|
| Purpose | what Step 1 and the gap stage will ask, on 50 papers evenly spaced through the bins, at batch 1 / 8 / 32: the multiple choice of config/experiments/filter_v3_measure.yaml (kinds team, team_b, coauthor, 4 orders, built by measure/mc.py), the open question, and the candidate texts of the gap stage (the 20 lists, the model's own first name from its answer, each true author alone); every batched result checked against the one-at-a-time result; GPU memory; the checks only a GPU job can answer |
| Command | `scripts/cluster/submit.sh --hours 1 --name bench scripts/cluster/bench_model.py --model qwen3-32b` (`--exp`, `--papers`, `--batch-sizes` change what is timed) |
| Output | the log ~/elm_logs/bench_<jobid>.log only (no run folder): the GPU, the versions and where `elm` was imported from; the load time and the read speed of the weights; `model identity` (`model_revision` = the commit of the cache snapshot every run.json records, `chat_template_sha256`); the attention implementation; the stop ids, `generation_config.eos_token_id`, the tokenizer's eos and pad ids; per path and batch size the seconds per item and per paper and the peak GPU memory, and each batched run's checks (PASS or FAIL, the measured number next to the threshold); per batch size the finish reasons of the answers and how many ended at `<|im_end|>` (151645); per kind the mean letter mass and the most frequent next tokens; the batch sizes to use (per path the largest that fitted and passed); the hours of Step 1 (open answers, multiple choice of every kind and order, the 400-paper noise re-run at batch 1) and of the gap candidates at those sizes; last `RESULT: PASS`, or `FAIL:` with each failing path, batch size and check. The speed table is copied into docs/cluster_explorer.md. Whether a GPU node reaches GitHub is not answered by this script (a job that writes no run pushes nothing; audit INF-I2, job.sh) |
| Checks (base.yaml `batching`, fixed before the test, user 2026-10-14) | letters, against batch 1: `same_letter_min` 0.99 = the share of orders whose most probable letter is the same (199 of 200 = 0.995 passes, 197 of 200 fails), `letter_prob_max_diff` 0.01 = the largest difference of one letter's probability; answers, against batch 1: `same_answer_min` 0.90 = the share of answers identical word for word (45 of 50 passes); candidates, against the path without the prompt cache and one text per pass (so batch 1 is the cached = uncached check): `logp_per_token_max_diff` 0.05 = the largest difference of a candidate's log p divided by its number of tokens (a 5-token list whose log p differs by 0.2 gives 0.04 and passes) |
| Decides | the batch sizes of every later config (filter_v3_measure.yaml `mc_batch_size` and `batch_size`, gap_v3_candidates.yaml, the steer files); whether the screen runs as one pass (fits in about 3 jobs; its cost is settings x papers x candidate texts x the seconds per text) or two rounds; chain lengths (the hours / 8, rounded up, plus one) |
| Stop if | `RESULT: FAIL`: a failing path runs only at the batch size the log gives it, and if that is 1 (or none) llm/ is fixed before any batched run of that path; a kind's mean letter mass below `label.letter_mass_min` (Step 1 would stop on it: check the prompt and the chat template first); most answers not ending at `<|im_end|>` (finish reason `length`: the stop ids are wrong) |

## Segment 2: measure + candidate probabilities (about 4-6 h, chain of 2)

| | |
|---|---|
| Purpose | the open question (baseline recall) and the multiple choice (4 orders, letter probabilities): team kind for all 9,108 papers, team_b for 500, coauthor for the 7,060 papers with an item (about 28,000 more letter questions than the team kind alone; the speed test says how long); then the unsteered log p of the 20 candidate lists per paper |
| Configs | config/experiments/filter_v3_measure.yaml (stage filter, backend local, kinds [team, team_b, coauthor], orders 4, noise_rerun 400, papers all); config/experiments/gap_v3_candidates.yaml (stage gap, filter_run = the measure run id) |
| Commands | Sharded (the papers are independent; experiments.md): `scripts/cluster/submit.sh --shards 3 --mail --name v3-measure scripts/filter/run_local.py --exp config/experiments/filter_v3_measure.yaml` (3 GPU jobs of about 1 h each with `--shard K/3`, then the CPU merge job with `--merge-shards 3`; the A100 run of 2026-10-15 took about 3 h on one card); when the merged run is complete: `scripts/cluster/submit.sh --shards 3 --mail --name v3-candidates scripts/gap/run.py --exp config/experiments/gap_v3_candidates.yaml` (the gap estimate is 2-3 h on one card). One job instead: the same commands without `--shards` (`--chain 2` for Step 1) |
| Outputs | data/runs/filter/<date>_qwen3-32b_v3-measure/ (open_results.jsonl, mc_results.jsonl, open_results_noise.jsonl; the merged run, `shards` in its run.json) next to the three shard folders <date>_qwen3-32b_v3-measure.shard<K>of3/ (raw data, never an upstream); data/runs/gap/<date>_qwen3-32b_v3-candidates/ (candidate_logp.jsonl) next to its three shard folders |
| Bring back | each job commits and pushes its run folder; on the laptop `.venv/bin/python scripts/cluster/push_results.py --sync` (a plain `git pull` can refuse because runs rewrite data/INDEX.md; docs/cluster_explorer.md e) |
| Then on the laptop | `push_results.py --sync` (docs/cluster_explorer.md e); if the gap run's `not_in_git.txt` lists `candidate_logp.jsonl` (likely: about 160 MB by an estimate from its row format, not measured), copy it from the cluster first, or the label stage stops; `scripts/label/make.py --filter-run filter/<id> --gap-run gap/<id>` -> data/runs/label/<id>/; look at bin_table.csv with the user (counts per bin and group, the 0-2 floor check, the share of R2 papers that pass, letter mass); `scripts/split/make.py --label-run label/<id> --name v2` -> data/splits/v2/ (with `--group-column group_tight` when the floor check failed and the other two checks passed, plan_v3.md 1.4; the card records `group_column`); commit and push (the next submit.sh pulls them) |
| Check | the measure run's run.json settings hold `letter_mass_min`, `mass_check_orders` and `mc_top_tokens` (a later task of the chain with other values is refused); a misspelt key in the experiment file stops the job before the model loads |
| Stop if | fewer than 90% of R2 papers pass (the question or the letter reading is broken); the 0-2 pass rate is far above 10% even after tightening; too few known papers for the test (plan_v3.md 1.5) |

## Segment 3: vectors (about 1-2 h each, two jobs one after the other: C2 is compared with the finished C1 run)

| | |
|---|---|
| Purpose | C1 (CAA) and C2 (open-answer) differences on the known papers of the build part; four aggregations; label-shuffled controls; states of the known and unknown tune papers for the checks; the typical hidden-state norm per layer |
| Configs | vectors_v3_caa (split v2, method c1) and vectors_v3_open_answer (method c2, `vectors_runs` = the C1 run, which must be complete: the run checks it before it starts), both naming the label run (wmean weights). Never run: the pilot below ran instead, then the full design's vectors_full*.yaml on split v3; the two files were removed on 2026-10-21 (git keeps them) |
| Commands | `scripts/cluster/submit.sh --hours 4 --checks-job --name v3-caa scripts/vectors/build.py --exp <the c1 config>` (two jobs: the GPU job with `--no-checks`, then the CPU checks job with `--checks-only`, docs/cluster_explorer.md d); when the checks job is complete, write the run id into `vectors_runs` of the c2 config on the laptop, commit and push, then the same command with `--name v3-open-answer` and that config |
| Memory | the GPU job keeps job.sh's default `--mem` (48 GB): after 2026-10-15 the CPU part reads the tensors one layer at a time, and its need is the stored tensors plus under 1 GB -- 2,840 build papers: diffs 1.86 GB + states 1 GB, measured peak 3.3 GB on the laptop (6.4 GB before the change); 5,000 build papers: diffs 3.3 GB + states 1 GB, about 5 GB (estimated from the same arithmetic, not run); the GPU part's RAM need is the model load (32 GB in the 2026-10-08 benchmark) plus the per-paper tensors (one stacked copy at each checkpoint, 2 x 3.3 GB for 5,000 papers), under 48 GB. The checks job asks for 16 GB. Raise `--mem` only if a log says the job was killed for memory; every checks log prints the process's peak |
| Outputs | data/runs/vectors/caa/<id>/ and data/runs/vectors/open_answer/<id>/: vectors_<aggregation>.pt, vectors_shuffled<k>.pt, manifest.csv, typical_norm.csv, checks.csv, diffs_<method>.pt (bf16, kept) |
| Then on the laptop | read checks.csv with the user: split-half cosine vs the shuffled null, separation rate on known vs unknown papers (subsets `tune_known`, `tune_unknown`), C1-C2 cosine; the alpha grid per layer is derived from manifest.csv (multiples of the C1-mean natural norm) |
| Stop if | no method is stable and specific (plan_v3.md 6.3): discuss before spending the screen's GPU hours |

### The steering pilot before segment 3 (user, 2026-10-15; exploratory, no later step reads it)

Five C1 vectors runs on split v2-pilot (from the label run without a gap run, label/2026-10-15_qwen3-32b_v3_pilot),
one per vector source, each `scripts/vectors/build.py --exp config/experiments/vectors_v3_pilot_<source>.yaml` on an
A100 80GB (submitted with `--checks-job` since 2026-10-15: the GPU job stops before the checks, a CPU job finishes
the run; a pilot run killed in the checks is finished by the same command, which loads no model): `a` every known paper of the split's own column `group` (all bins), `b` every known paper under `group_tight` (a = 4
and p_true >= 0.5; all bins), `c_low`, `c_mid`, `c_high` the known papers of `group_tight` in the bins 0-2 to 17-32, 33-64 to
257-512, 513-1024 to 4097+ (`papers.group_column`, `papers.bins`; the pool of false lists stays the whole build
part). Then one steer run per vectors run with the one file steer_v3_pilot.yaml (the same 70 tune papers, layers 16 /
24 / 32, strengths 1 and 2): `scripts/steer/run.py --exp config/experiments/steer_v3_pilot.yaml --vectors-runs
vectors/caa/<id> --tag v3_pilot_<source>`; read on the laptop by the analysis stage (docs/discussions/analysis/README.md
E1-E3), not by an evaluate run. Each command is shown to the user before it is submitted.

## Segments 3b-6: the proxy check, the screens, the tune run, the test (never run; cut 2026-10-21)

Dropped on 2026-10-18 with the full design (docs/experiment_design.md: no screening, every layer and strength on every tune
paper, the tune choice written to prereg.md before the test); their rows and configs (steer_v3_proxy_score, steer_v3_proxy_answers,
evaluate_v3_proxy, steer_v3_screen_a, steer_v3_screen_b, steer_v3_screen_b_names, steer_v3_tune, evaluate_v3_tune, steer_v3_test,
evaluate_v3_test) are in git before 2026-10-21. The code paths they used (the score and first-name modes, the keep rules
`spread` and `top_cells`, the proxy check of the evaluate stage) stay in the code; the evaluate README marks the proxy check
as not in the design.

## Rules that apply to every segment

- The config file is shown to the user before `submit.sh` (experiments.md); never cancel a running job.
- Every run folder is written in the cluster's clone (home, never purged); the job commits and pushes it, or the
  next submit.sh does with plain git, or scripts/cluster/sync.sh as a CPU job (docs/cluster_explorer.md e; a login node never
  runs our Python). GitHub refuses files over 100 MB: push_results.py leaves files over
  95 MB out of the commit and lists them (they stay in the clone).
- Each job runs its own snapshot of the commit it was submitted from (docs/cluster_explorer.md d), so a job can be submitted
  next to one that is queued or running, and pulling new code never changes a waiting job; `--gpu a100` asks for
  the 80 GB A100 instead of the H200.
- Nothing lives on /scratch any more, so the monthly purge does not stop a chain; the course folder is deleted only
  when the course closes.
- Each segment's results are read with the user before the next config is written (the full design keeps this rule:
  docs/runs/full_design.md).
