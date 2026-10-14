# Handoff (updated 2026-10-14)

## Waiting for the user
- Nothing blocks the first GPU job except the user's yes on each config (docs/runs/caa_v3.md). Plan v3 revision 4
  is approved and coded; two rounds of isolated cross-checks (an end-to-end run on a tiny model, a logic
  re-check, a model-path check) found 30 defects, all fixed and committed; `.venv/bin/python -m pytest -q`: 492 passed.
- After the OK: archive plan v2 and the audit sources under docs/discussions/caa/archive/.

## Now
- 2026-10-14, co-author fetch done (Claude's cloud, keyless, 9 h 15 min in three runs; commit 98ee0f2): all 9,108 papers
  answered; 8,874 of the 8,878 distinct first authors fetched, so 8,935 papers have a co-author list (169 papers have
  no Semantic Scholar id for their first author). Git holds only compressed copies (coauthors.jsonl is 179 MB, over
  GitHub's 100 MB): coauthors.jsonl.gz and coauthors_cache_1of4..4of4.tar.gz in data/prepared/. Unpack there before
  use: `gunzip -k coauthors.jsonl.gz` (load_coauthors reads the unpacked file) and, only to resume the fetch,
  `for f in coauthors_cache_*of4.tar.gz; do tar -xzf "$f"; done`.
- 2026-10-14, round-2 logic re-check, fixed with tests (committed 0ca6bbf, d4b7d91): split `--group-column group|group_tight` (card
  `group_column`); the proxy check keeps by plain spread 4/4/4/4 (the bar is screen B's alone; empty bands noted); the
  first-name run has its own config, steer_v3_screen_b_names.yaml (`grid.top_cells: 8` = the 8 best cells of the screen B
  score run, 7 random + 3 shuffled per method and cell, tune targets, about 3-4 GPU h); names owned once (no default
  dicts for base.yaml); directions.py merged into steer/settings.py; plan v3 docs aligned with the code. pytest: 491 passed.

## Stages
| Stage | State | Where |
|---|---|---|
| prepare (Step 0) | done; collaborator_swap only 286 items (Semantic Scholar key rejected); co-authors fetched without a key on 2026-10-14 (see Now) | data/prepared/ |
| filter (Step 1) | done via OpenRouter, Qwen3-32B, all 9,108 papers. Cluster: a 100-paper trial (11% of open answers match OpenRouter word for word, 91% same strict group) | data/runs/filter/2026-10-05_qwen3-32b_full/; the trial stays on scratch, not copied back (user, 10/13), so it is gone after 11/03 |
| split | v1 from the OpenRouter run: build 472 / tune 94 / test 377 / already_right 148 / unknown 300 | data/splits/v1/ |
| gap (Step 1.5) | code tested on a tiny model (CPU); never run on a GPU | -- |
| vectors (Step 2) | only a cluster test on 2026-10-08 (CAA on v1, unfair controls); discarded by the user on 2026-10-13; redesign in docs/discussions/caa/ | -- (left on /scratch, not used) |
| steer (Step 3) | only a cluster test on 2026-10-08 (firstlook, two layer screens); discarded by the user on 2026-10-13. Lessons kept in docs/discussions/caa/ (speeds; one random vector and norm mismatches made the comparisons unfair) | -- (left on /scratch, not used) |
| evaluate (Step 4) | not started | -- |

## Next
1. CAA redesign (user, 2026-10-13): the first CAA experiment is redone from scratch; the 10/8 cluster runs were only
   a cluster test, not used. Plan v2 (recognition drift) is withdrawn; plan v3 revision 4 (docs/discussions/caa/
   plan_v3.md + plan_v3_code.md, steering only) is approved and coded, nothing run on a GPU; every GPU job is shown to
   the user first (docs/runs/caa_v3.md). References mapped to steps: docs/references/README.md.
2. Steps 1-2 of plan v3 (open question and the improved multiple choice on the cluster, all 9,108 papers) replace
   the plain Step 1 run (config/experiments/filter_cluster_full.yaml) if the user approves plan v3.

## Later (not CAA)
Parked topics, one folder each, with what was decided and what is open: docs/discussions/README.md
(ITI, retrieve-vs-fabricate, BiPO, literature, writing incl. D3 due Wed 10/14 23:59, research skills, admin).

## Open points
- The generated README.md of the three finished filter runs still names the old scripts (`elm.step1_filter`); finished runs are never edited.
- gap has not met a real model yet; expect small fixes at its first run.
- Co-authors: 4 first authors (big physics collaborations, e.g. Semantic Scholar id 10303357) are not fetched: a page
  of 1,000 papers gives HTTP 500, a page of 100 works (checked 2026-10-14); a smaller-page fallback is not written yet.
  Semantic Scholar seems to list at most 500 authors per paper, so 309 first authors have incomplete co-author lists.
- Moving data between laptop and cluster (checked 2026-10-14): scripts/cluster/job.sh neither pulls nor pushes, although
  docs/runs/caa_v3.md (step B, "Bring back") says it does; today both directions are rsync (docs/cluster.md a, e).
  diffs_*.pt and states_tune.pt are git-ignored: the laptop copy is their only copy after the purge.
- Doubts left by the first cross-check (2026-10-14), not settled by the second:
  - C1 mirrored pairs: in a small build pool, paper X's true list can be a false list of paper Y while Y's true
    list is a false list of X; their C1 differences then partly cancel. Nothing in vectors/negatives.py prevents
    it; count how often it happens in the first real vectors run.
  - `checks_passed` when a label check cannot run (e.g. no guard papers): the code counts it as not passed, so
    the split refuses the label run unless `allow_failed_checks` (label/report.py, split/pipeline.py). Whether
    that is the right rule is still open.
  - Stop tokens: generation stops at the ids of the model's generation_config plus the tokenizer's end-of-text
    id (llm/generation.py, `stop_token_ids`); the tiny model cannot show that Qwen3-32B's config holds
    `<|im_end|>`. Check it in the first GPU job (the speed test).

## Cluster (Explorer)
- /scratch/feng.yi3 holds the environment, the models (Qwen3-0.6B, Qwen3-32B), the setup scripts and the logs; see its README.md.
- 2026-10-14: old project copy renamed old_Enhancing_LLM_Memory_2026-10-08 (user deletes it); GitHub reachable from login and CPU nodes (GPU untested), no key yet.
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
