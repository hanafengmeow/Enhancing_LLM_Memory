# Handoff (updated 2026-10-14)

## Waiting for the user
- Nothing blocks the first GPU job except the user's yes on each config (docs/runs/caa_v3.md). Plan v3 revision 4
  is approved and coded; two rounds of isolated cross-checks (an end-to-end run on a tiny model, a logic
  re-check, a model-path check) found 30 defects, all fixed and committed; `.venv/bin/python -m pytest -q`: 492 passed.
- Co-author fetch: scripts/prepare/fetch_coauthors.py is in the repo; the user runs it in Claude's cloud environment
  (prompt given in chat 2026-10-14); afterwards coauthors.jsonl and coauthors_cache/ are committed (both in git).
- After the OK: archive plan v2 and the audit sources under docs/discussions/caa/archive/.

## Now
- 2026-10-14, round-2 logic re-check, fixed with tests (committed 0ca6bbf, d4b7d91): split `--group-column group|group_tight` (card
  `group_column`); the proxy check keeps by plain spread 4/4/4/4 (the bar is screen B's alone; empty bands noted); the
  first-name run has its own config, steer_v3_screen_b_names.yaml (`grid.top_cells: 8` = the 8 best cells of the screen B
  score run, 7 random + 3 shuffled per method and cell, tune targets, about 3-4 GPU h); names owned once (no default
  dicts for base.yaml); directions.py merged into steer/settings.py; plan v3 docs aligned with the code. pytest: 491 passed.
- 2026-10-14, cross-check A (plan v3 end to end on a tiny model) found 17 defects, all fixed with tests, uncommitted:
  one scored-names rule (first 8 names: gap = label = steer), own name capped at 6 words, dev-pool false lists, split
  quotas by largest remainder, continued settings keep their position, `require_above_bar` (screen B), keep-metric
  fallback + 0-kept WARNING, ranks within the cell, proxy no-spread rule, prereg.md template (a TODO is refused),
  evaluate_v3_tune.yaml, CPU load without accelerate.
- 2026-10-14, the external review of plan v3 was fact-checked (all data claims held): revision 4, review_2026-10-14.md.
- 2026-10-14, code for plan v3 (nothing run on a GPU yet; stream 3 = filter/measure + gap/candidates, stream 5 =
  vectors, steer, evaluate also committed):
  - authorship: names.py (initial. surname format, author key), distractors/real_team.py (3 false lists or 19
    candidates by one rule), metrics/panel.py (Info, Truth, F1, Truth x Info, FA@1, parse classes), stages/prepare/
    team_items.py + scripts/prepare/build_team_items.py (mc_team.jsonl, candidates.jsonl; not yet run on the data).
  - llm: local.py split into loading, batching, generation (batched greedy, finish reason), scoring (batched letter
    probabilities; candidate log p with a prompt cache), states (layer outputs by hooks); hooks.py: four position modes.
  - label stage (new, CPU): rules of plan v3 1.3-1.5 -> paper_labels.csv, bin_table.csv, rules.yaml; split v2 path
    from a label run with author blocks (surname + initial + field) and parts for every group; v1 rebuilds byte for byte.
  - clean-up: the old-style vector is gone; finished runs under data/runs/ cannot be rewritten (summarize.py
    --rebuild-check compares instead); base.yaml default model qwen3-32b; the Colab notebook is gone.
- Earlier (2026-10-08): the reorganisation; model names = keys of config/models.yaml; `--exp` on every GPU script;
  upstream checks; splits only from scripts/split/make.py; run.json records torch, transformers, the GPU and the git
  commit; data/INDEX.md from the run cards; installed with `.venv/bin/python -m pip install -e . --no-deps`.
- 2026-10-13: private GitHub repo hanafengmeow/Enhancing_LLM_Memory; the 10/8 cluster runs were only a cluster test (user): not used; always-loaded rules research.md, working.md, communication.md.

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
