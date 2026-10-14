# Handoff (updated 2026-10-13)

## Waiting for the user (2026-10-14)
- Plan v3 revision 3: the three open points in docs/discussions/caa/plan_v3.md section 12 (build set, screen
  design, the code design with its ten changes). No experiment code is written before the OK; the co-author fetch
  code is the exception (approved).
- Co-author fetch: code ready and pushed (scripts/prepare/fetch_coauthors.py, keyless Semantic Scholar, resumable;
  `--help` shows the cloud command). The user runs it in Claude's cloud environment on this repo; nothing runs on
  the laptop. Afterwards: commit data/prepared/coauthors.jsonl and coauthors_cache/ (both in git, user).
- After the OK: archive plan v2 and the audit sources under docs/discussions/caa/archive/.
- Done or dropped on 2026-10-14: D3 submitted (user); the two research plugins are not wanted.

## Now
- The reorganisation is done (batch 1 and batch 2, 2026-10-08): the code, scripts, tests and data
  follow .claude/rules/. Batch 1 changed no outputs: the Qwen3-32B filter summaries and split v1 were
  rebuilt byte for byte by the new code.
- Batch 2 added: model names = keys of config/models.yaml; `--exp config/experiments/<file>.yaml` on
  every GPU script (flags override it); upstream checks before a run (exists, complete, same model;
  a smoke test only warns); splits only from scripts/split/make.py; run.json records torch,
  transformers and the GPU; data/INDEX.md rebuilt in full from the run cards; the metrics check in
  tests/test_architecture.py; split groups renamed in v1 (already_right, unknown; same papers).
- Since then: CAA (one_swap, all_swap) is the only default vector method; open_names ("contrast B") is
  built only in a run of its own and steer leaves it out unless named; steer has `--score-only` (layer
  screen). `.venv/bin/python -m pytest -q`: 202 passed.
- The package is installed with `.venv/bin/python -m pip install -e . --no-deps` (no sys.path hacks).
- 2026-10-13: private GitHub repo hanafengmeow/Enhancing_LLM_Memory (first commit = the state above).
  The 10/8 cluster runs were only a cluster test (user): not copied back, not used. The first CAA
  experiment is being redesigned (Next 1). New always-loaded rules: research.md, working.md.

## Stages
| Stage | State | Where |
|---|---|---|
| prepare (Step 0) | done; collaborator_swap only 286 items (Semantic Scholar key rejected) | data/prepared/ |
| filter (Step 1) | done via OpenRouter, Qwen3-32B, all 9,108 papers. Cluster: a 100-paper trial (11% of open answers match OpenRouter word for word, 91% same strict group) | data/runs/filter/2026-10-05_qwen3-32b_full/; the trial stays on scratch, not copied back (user, 10/13), so it is gone after 11/03 |
| split | v1 from the OpenRouter run: build 472 / tune 94 / test 377 / already_right 148 / unknown 300 | data/splits/v1/ |
| gap (Step 1.5) | code tested on a tiny model (CPU); never run on a GPU | -- |
| vectors (Step 2) | only a cluster test on 2026-10-08 (CAA on v1, unfair controls); discarded by the user on 2026-10-13; redesign in docs/discussions/caa/ | -- (left on /scratch, not used) |
| steer (Step 3) | only a cluster test on 2026-10-08 (firstlook, two layer screens); discarded by the user on 2026-10-13. Lessons kept in docs/discussions/caa/ (speeds; one random vector and norm mismatches made the comparisons unfair) | -- (left on /scratch, not used) |
| evaluate (Step 4) | not started | -- |

## Next
1. CAA redesign (user, 2026-10-13): the first CAA experiment is redone from scratch; the 10/8 cluster runs
   were only a cluster test, not used. Plan v2 drifted toward measuring recognition (user, 10/13) and is
   withdrawn; plan v3 revision 2 (docs/discussions/caa/plan_v3.md + plan_v3_code.md, steering only) waits for
   the user's OK on six points. Nothing has run and no new code exists. Every GPU job is shown to the user first.
   References mapped to steps: docs/references/README.md. New always-loaded rule: communication.md; new skill:
   feedback.
2. Steps 1-2 of plan v3 (open question and the improved multiple choice on the cluster, all 9,108 papers) replace
   the plain Step 1 run (config/experiments/filter_cluster_full.yaml) if the user approves plan v3.

## Later (not CAA)
Parked topics, one folder each, with what was decided and what is open: docs/discussions/README.md
(ITI, retrieve-vs-fabricate, BiPO, literature, writing incl. D3 due Wed 10/14 23:59, research skills, admin).

## Open points
- The generated README.md of the three finished filter runs still names the old scripts
  (`scripts/01b_summarize_filter.py`, `elm.step1_filter`); finished runs are never edited, so they were left as they are.
- `check_gpu.py` takes a Hugging Face id (default Qwen/Qwen3-0.6B), not a models.yaml name (a cluster diagnostic).
- gap has not met a real model yet; expect small fixes at its first run.

## Cluster (Explorer)
- /scratch/feng.yi3 holds the environment, the models (Qwen3-0.6B, Qwen3-32B), the setup scripts and the logs; see its README.md.
- 2026-10-08: the environment works on an H200 and python exits normally in a batch job. squeue shows every
  job under the account cs7980.202710.
- 2026-10-08 speed, Qwen3-32B on one H200: 61 GB GPU memory, 0.16 s per MC question; the 100-paper trial
  (4 CPUs) took about 3 s per paper → the full Step 1 ≈ 7.5 h one question at a time, so no batching.
  Loading the model took 152 s in the benchmark, 7 min in the trial and 11 min in the first screen.
- ALL of /scratch is deleted on the first Tuesday of every month: rebuild with setup_env.sh and
  download_models.sh; results leave scratch as soon as a job ends (.claude/rules/cluster.md).

## Links
- Team plan from before the proposal (Lark): https://tjpyoyumev26.jp.larksuite.com/wiki/N0zAwURaCiA3JekDV9wjYEkOp8g
- Team tracker for the advisor (Google Doc, tab "Team Tracker"; copied from the Lark tracker page on 2026-10-08 without its Plan/Gantt section): https://docs.google.com/document/d/156954reCTw6X8a25PasUAsXsRt2u_hEwzIOIczck8eI/edit?tab=t.0
- Earlier conversation (48 MB, search it, do not read it whole): ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/c133bf88-397b-416c-b7ad-bc67e1a37be5.jsonl
- Course milestones: Intro + Related Work PDF 10/14 (Canvas; earlier than the syllabus suggests), Update 1 10/26 (steering vs baseline), Update 2 11/9, Update 3 11/16, draft 11/30, final report/video/GitHub 12/8, final talk 12/14.
