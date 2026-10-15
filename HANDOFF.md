# Handoff (updated 2026-10-15)

## Waiting for the user
- 2026-10-15: the speed test (segment 1) is job 11097181 (bench, code cc275a7, log ~/elm_logs/bench_11097181.log);
  read its RESULT line with the user. Step 1 is job 11097586 (chain of 2; team + team_b, no coauthor, no noise
  re-run, no smoke test: user); every GPU job is logged in docs/runs/gpu_log.md.
  The same Step 1 also queues on an A100 80GB (11097988, tag v3-measure-a100, with the noise re-run): the first to finish
  is used. Job snapshots and `--gpu h200|a100` are coded (2026-10-15, not yet on the cluster): deploy them by a pull
  only after 11097988 has ended (its job.sh is the old one: a pull of code stops its waiting task). Before it ran,
  a third isolated end-to-end run on the tiny model at cc275a7 (after the audit's merges) passed every stage, Step 0
  rebuilt byte for byte, and every refusal met was a check doing its job. One doubt for the speed test: base.yaml
  `batching.logp_per_token_max_diff` 0.05 may trip on 4-token candidates from bf16 rounding alone (one ULP of a
  logit near 64 is 0.03-0.06 per token): if the candidates path FAILs at batch 1, read the max difference and the
  texts before touching llm/.
- The duplicate model blobs: the user deletes hf_cache/hub/models--Qwen--Qwen3-32B/blobs (62 GB; snapshots/ holds
  the real files).
- The audit's last questions were decided on 2026-10-15 (decisions.md): the bar counts own controls only; the
  excluded papers get no test part; the ";" before "et al." stays; git_cli.py and publish.py are in common/git/.
- After the OK: archive plan v2 and the audit sources under docs/discussions/caa/archive/.

## Now
- 2026-10-15, a login node never runs our Python (user): push_results.py --sync was killed there three times (exit 137
  within 40 s). On the laptop the sync is light (the Python process 25 MB; the whole sync peaks at 149 MB inside
  git's push of a 216 MB + 81 MB run, 5 s; nothing to push: 0.45 s, 85 MB), so the kill is the login node's limit on
  git's work over big result blobs, not an import. submit.sh now syncs with plain git only (fetch, refuse on
  uncommitted code or complete runs nobody committed, push the clone's commits, fast-forward; refuse when both sides
  have new commits); the Python publish runs in job.sh, on the laptop, or as a CPU job: scripts/cluster/sync.sh. The
  publish lock names its holder (pid, host) and a dead holder's lock on the same host is taken over at once.
- 2026-10-15, the steering pilot's vector sources are coded (not committed yet): the vectors stage takes
  `papers.group_column` (group = every build target of the split; group_tight = only those that are targets under
  the tightened rule in the split's own label run, a subset) and `papers.bins` (all, or a list of prepare.bins);
  the split file is unchanged. Five configs vectors_v3_pilot_a / _b / _c_low / _c_mid / _c_high.yaml replace
  vectors_v3_pilot.yaml; steer_v3_pilot.yaml is run once per vectors run with `--vectors-runs` and `--tag
  v3_pilot_<source>` (docs/runs/caa_v3.md, the pilot paragraph after segment 3).
- 2026-10-15, the whole-codebase audit is fixed, merged and pushed (docs/discussions/caa/code_audit_2026-10-14.md,
  section Status: every part with its commits, what is not done and why). Rules changed the same day (code.md,
  done.md, working.md, structure.md, data.md, experiments.md); the user's decisions are in decisions.md. pytest:
  742 passed, 0 failed, no architecture warning; names owned once are checked by tests/test_ownership.py.
- What changed for the runs: Step 1's measure path is the default (the old path only with --old-path, in
  stages/filter/old/); every experiment key at every level is checked (config.check_experiment); runs are claimed
  against a second writer; job.sh cancels a chain on a Python error or once its runs are complete; a run continues
  across commits that cannot change its rows; pushes go in parts of 1.5 GB; the model revision is recorded;
  mc_team, mc_team_b and candidates unchanged byte for byte, 141 coauthor items rebuilt (author identity on the
  shown "initial. surname" form, names.author_keys); shuffled controls without the real direction; the split refuses
  a failed floor check unless overridden; evaluate flips signs per author block and ranks the proxy by z.
- 2026-10-14, Step 0 complete for plan v3: mc_team.jsonl (every paper), mc_team_b.jsonl (500), candidates.jsonl,
  mc_coauthor.jsonl (7,060), the build card team_items_card.json; `--rebuild-check` of both build scripts compares
  byte for byte. Co-authors (98ee0f2): git holds coauthors.jsonl.gz (`gunzip -k` it).
- 2026-10-14, cluster (user): clone, key, logs in home; envs/elm (job 11088059: versions = elm.lock.txt) and
  Qwen3-32B in the course folder; no 0.6B. No job of ours has pushed yet.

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
1. CAA plan v3 revision 4 (docs/discussions/caa/plan_v3.md + plan_v3_code.md, steering only; plan v2 withdrawn; the
   10/8 cluster runs were only a test, user 2026-10-13) is approved and coded; nothing has run on a GPU. Its Step 1
   (filter_v3_measure.yaml, all 9,108 papers) replaces filter_cluster_full.yaml; every GPU job is shown to the user
   first (docs/runs/caa_v3.md). References mapped to steps: docs/references/README.md.

## Later (not CAA)
Parked topics, one folder each, with what was decided and what is open: docs/discussions/README.md
(ITI, retrieve-vs-fabricate, BiPO, literature, writing incl. D3 due Wed 10/14 23:59, research skills, admin).

## Open points
- The generated README.md of the three finished filter runs still names the old scripts (`elm.step1_filter`); finished runs are never edited.
- gap has not met a real model yet; expect small fixes at its first run.
- Co-authors: 4 first authors (big physics collaborations, e.g. Semantic Scholar id 10303357) are not fetched: a page
  of 1,000 papers gives HTTP 500, a page of 100 works (checked 2026-10-14); a smaller-page fallback is not written yet.
  Semantic Scholar seems to list at most 500 authors per paper, so 309 first authors have incomplete co-author lists.
- Big files (estimates, not measured): candidate_logp.jsonl about 160 MB; screen shards about 230 MB each, 3.7 GB
  in all. Pushes now go in parts of 1.5 GB; files over 95 MB stay in the clone (not_in_git.txt). Decide before
  segment 4: compress the shards, cap their size, or keep scores out of git.
- The push from a GPU node is untested: every job log now ends with "GitHub: reachable" or "NOT reachable".
- Doubts left by the first cross-check (2026-10-14), not settled by the second:
  - C1 mirrored pairs (X's true list a false list of Y and back) partly cancel: count them in the first vectors run.
  - `checks_passed` when a label check cannot run (e.g. no guard papers) counts as not passed, so the split refuses
    the label run unless `allow_failed_checks` (label/report.py, split/pipeline.py): still open.
  - Stop tokens: generate now gets the stop ids itself; the speed test prints them and how answers end.

## Cluster (Explorer)
- Layout (docs/cluster.md): ~/Enhancing_LLM_Memory (clone), ~/.ssh/elm_deploy, ~/elm_logs; the course folder
  /courses/CS7980.202710/students/feng.yi3 (envs/elm 7.1 GB, hf_cache: Qwen3-32B 65.5 GB). Home holds 75 GB.
- 2026-10-14: the old scratch copy is renamed old_Enhancing_LLM_Memory_2026-10-08 (the user deletes it); the old
  environment and models stay on scratch until the 11/03 purge (the model is copied from there).
- 2026-10-08 speed, one question at a time: 61 GB, 0.16 s per MC question, loading 152 s to 11 min (segment 1 redoes it).

## Links
- Team plan from before the proposal (Lark): https://tjpyoyumev26.jp.larksuite.com/wiki/N0zAwURaCiA3JekDV9wjYEkOp8g
- Team tracker for the advisor (Google Doc, tab "Team Tracker"; copied from the Lark tracker page on 2026-10-08 without its Plan/Gantt section): https://docs.google.com/document/d/156954reCTw6X8a25PasUAsXsRt2u_hEwzIOIczck8eI/edit?tab=t.0
- Earlier conversation (48 MB, search it, do not read it whole): ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/c133bf88-397b-416c-b7ad-bc67e1a37be5.jsonl
- Course milestones: Intro + Related Work PDF 10/14 (Canvas; earlier than the syllabus suggests), Update 1 10/26 (steering vs baseline), Update 2 11/9, Update 3 11/16, draft 11/30, final report/video/GitHub 12/8, final talk 12/14.
