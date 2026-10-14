# Handoff (updated 2026-10-14)

## Waiting for the user
- Cluster (2026-10-14): the deploy key works and the clone is at ~/Enhancing_LLM_Memory. Running (user's yes): job
  11086112 builds envs/elm in the course folder; job 11086158 copies Qwen3-32B from scratch with rsync -aL (the
  first copy, without -L, copied only links). Then check: env log "the installed versions are those of", the model
  = 65.5 GB, `import torch, transformers, elm`. Next GPU jobs need the user's yes: speed test, Step 1 smoke test.
- After the OK: archive plan v2 and the audit sources under docs/discussions/caa/archive/.

## Now
- 2026-10-14, Step 0 complete for plan v3 (all on the laptop): mc_team.jsonl (every paper), mc_team_b.jsonl (500),
  candidates.jsonl (47 papers with fewer than 20 lists) and the new coauthor kind, mc_coauthor.jsonl (7,061 papers;
  distractors/coauthor.py, stages/prepare/coauthor_items.py, label/coauthor.py: the knows_full_list mark).
  filter_v3_measure.yaml now asks team, team_b and coauthor. pytest: 527 passed.
- 2026-10-14, co-author fetch done (98ee0f2): 8,935 papers; git holds only coauthors.jsonl.gz (`gunzip -k` it).
- 2026-10-14, cluster layout and git workflow (user): clone, key and logs in home; envs/elm and Qwen3-32B in the
  course folder; nothing on scratch; no 0.6B, smoke tests on 32B with --limit 5 and their own tag. submit.sh syncs
  and pins the job's code (ELM_COMMIT); job.sh checks it, then commits and pushes the job's finished runs
  (common/publish.py, git_cli.py, scripts/cluster/push_results.py); env versions in elm.lock.txt. An isolated
  review found 8 points, all fixed. Tested on throwaway repositories only; no job has run on the cluster yet.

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
- Big files vs GitHub (estimates from the row formats, not measured): the gap run's candidate_logp.jsonl about
  160 MB; a one-pass screen about 230 MB per layer shard, 3.7 GB in all (GitHub: 100 MB per file, 2 GB per push).
  Files over 95 MB stay in the cluster clone and are listed in not_in_git.txt (copy them by rsync). Decide before
  segment 4: compress the shards, cap their size, or keep scores out of git.
- The push from a GPU node is untested (CPU node: GitHub reachable); the first job's log shows it.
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
- Layout (docs/cluster.md): ~/Enhancing_LLM_Memory (clone), ~/.ssh/elm_deploy, ~/elm_logs; the course folder
  /courses/CS7980.202710/students/feng.yi3 (envs/elm 7.1 GB, hf_cache: Qwen3-32B 65.5 GB). Home holds 75 GB.
- 2026-10-14: the old scratch copy is renamed old_Enhancing_LLM_Memory_2026-10-08 (the user deletes it); the old
  environment and models stay on scratch until the 11/03 purge (the model is copied from there).
- 2026-10-08 speed, Qwen3-32B on one H200: 61 GB GPU memory, 0.16 s per MC question; the 100-paper trial
  (4 CPUs) took about 3 s per paper → the full Step 1 ≈ 7.5 h one question at a time, so no batching.
  Loading the model took 152 s in the benchmark, 7 min in the trial and 11 min in the first screen.

## Links
- Team plan from before the proposal (Lark): https://tjpyoyumev26.jp.larksuite.com/wiki/N0zAwURaCiA3JekDV9wjYEkOp8g
- Team tracker for the advisor (Google Doc, tab "Team Tracker"; copied from the Lark tracker page on 2026-10-08 without its Plan/Gantt section): https://docs.google.com/document/d/156954reCTw6X8a25PasUAsXsRt2u_hEwzIOIczck8eI/edit?tab=t.0
- Earlier conversation (48 MB, search it, do not read it whole): ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/c133bf88-397b-416c-b7ad-bc67e1a37be5.jsonl
- Course milestones: Intro + Related Work PDF 10/14 (Canvas; earlier than the syllabus suggests), Update 1 10/26 (steering vs baseline), Update 2 11/9, Update 3 11/16, draft 11/30, final report/video/GitHub 12/8, final talk 12/14.
