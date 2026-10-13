# Handoff (updated 2026-10-08)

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
- First GPU runs on the cluster (2026-10-08, Qwen3-32B): a quick look on split v1 (OpenRouter answers),
  not yet the planned pipeline (cluster Step 1 → split v2); see Stages. They exist only on /scratch:
  copy them to the laptop before the purge on Tuesday 2026-11-03.

## Stages
| Stage | State | Where |
|---|---|---|
| prepare (Step 0) | done; collaborator_swap only 286 items (Semantic Scholar key rejected) | data/prepared/ |
| filter (Step 1) | done via OpenRouter, Qwen3-32B, all 9,108 papers. Cluster: a 100-paper trial (11% of open answers match OpenRouter word for word, 91% same strict group) | data/runs/filter/2026-10-05_qwen3-32b_full/; cluster: data/runs/filter/2026-10-08_qwen3-32b_smoke100/ |
| split | v1 from the OpenRouter run: build 472 / tune 94 / test 377 / already_right 148 / unknown 300 | data/splits/v1/ |
| gap (Step 1.5) | code tested on a tiny model (CPU); never run on a GPU | -- |
| vectors (Step 2) | cluster: CAA + controls from the 472 build papers of v1 (no gap run, so wmean = mean); open_names in a run of its own | cluster: data/runs/vectors/contrast/2026-10-08_qwen3-32b_full/ (to become vectors/caa/), data/runs/vectors/open_names/2026-10-08_qwen3-32b_full/ |
| steer (Step 3) | cluster, 94 tune papers. firstlook (one_swap_mean vs random0, layers 24/40, alpha 2/8): no effect beyond random. Layer screen (all 64 layers, score only, alpha 1/4/8/32; one_swap_mean, all_swap_mean, random0): only layers 24–29 show CAA above random0 (+0.2 to +1.0 at alpha 1–4; baseline −52.3); layers 0–23 no effect; layers 43–62 collapse from alpha 4; random0 alone reaches +2.0 at layer 39, alpha 8 | cluster: data/runs/steer/2026-10-08_qwen3-32b_{firstlook,screen,screen_a8_32}/ |
| evaluate (Step 4) | not started | -- |

## Next
1. CAA redesign (user, 2026-10-13): the first CAA experiment is redone from scratch; the 10/8 cluster runs
   (vectors, firstlook, screens) were only a cluster test, not copied back, not used. A staged design was proposed
   to the user on 2026-10-13 (re-measure on the cluster, contrasts and checks, score-only screen, answers, test);
   waiting for the user's decisions. The proposal (~/Downloads/Project_Proposal.pdf) and the code differ in ~30
   places; the list was given to the user the same day.
2. When the user says go: Step 1 on the cluster for all 9,108 papers (config/experiments/filter_cluster_full.yaml,
   `submit.sh --chain 2`; about 7.5 h at the trial's speed), then split v2, and the CAA stages on it.

## Later (not CAA; discuss after the CAA design)
- D3 Intro + Related Work PDF due Wed 10/14 23:59 local (user postponed it; reminder set); Overleaf or Google Doc?
- docs/decisions.md conflicts: line 24 vs 27 (vector folders); line 16 "ITI deprioritised" vs the proposal's ITI.
- ITI and BiPO are promised in the proposal and have no code.
- Google Doc Oct8 update presents log p as the main score, lacks firstlook, links a file:// figure; Team Tracker:
  Working Agreement removed on purpose?, an empty bullet and header.
- Overleaf leftovers: Zhiqi to confirm her Gantt rows, \authornote, city, citations for weighted mean and median.
- Session 31484938 (research skills): the "research-method advisor" idea and its 3 questions are unanswered.
- Four literature reports (subagents of session 16e4e147, 2026-10-08) are not in the repo; keep them in docs/?
- Git and a private GitHub repo (approved, postponed).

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
- Plan (Lark): https://tjpyoyumev26.jp.larksuite.com/wiki/N0zAwURaCiA3JekDV9wjYEkOp8g
- Team tracker for the advisor (Google Doc, tab "Team Tracker"; copied from the Lark tracker page on 2026-10-08 without its Plan/Gantt section): https://docs.google.com/document/d/156954reCTw6X8a25PasUAsXsRt2u_hEwzIOIczck8eI/edit?tab=t.0
- Earlier conversation (48 MB, search it, do not read it whole): ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/c133bf88-397b-416c-b7ad-bc67e1a37be5.jsonl
- Course milestones: Intro + Related Work PDF 10/14 (Canvas; earlier than the syllabus suggests), Update 1 10/26 (steering vs baseline), Update 2 11/9, Update 3 11/16, draft 11/30, final report/video/GitHub 12/8, final talk 12/14.
