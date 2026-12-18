# Handoff (updated 2026-10-28)

The project's state: what exists, what was found, new ideas and tools, and what changed since the last update.
The design is in docs/experiment_design.md, what to do next in docs/next_steps.md. Every session: `git pull` first.

## Changed since 2026-10-18
- 2026-12-18. [Selection design and three research reports](docs/discussions/codex/design/2026-12-18_codex_selection_implementation_plan.md). CPU replay proposed. No new model runs.
- 2026-12-14 (method-v4): one scoring code for every authorship experiment (the user: all methods, both models; PopQA keeps its own score), analysis/src/analysis/score/ (README.md there: the steps, the metrics, the sources), with final_answer (readers' labels for replies with extra text). Rules the user set: a name once; levels L1-L4 matched; a cut answer loses its last name; 'none' is an answer without names; means per paper; baseline = the same model's greedy answer (CAA, BiPO: the unpushed answer of the same run); HR2 stays on slides (HR2 = 1 - recall). 56 score runs on AICR CPU, analysis/data/runs/score/2026-12-14_*: Force start then pick (the user's name for starts_choice's method) on Qwen2.5-72B (list and names question x first 8 / 16 / 32 starts) and Qwen3-32B (list question, 8 and 32); its pool before the pick (best of k by Recall, an upper bound) on Qwen2.5-72B, Qwen3-32B and OLMo-3.1-32B; gen-select's 24 settings; BiPO's 14 test runs; CAA's test run. All 9,108 papers, Recall greedy -> method: Qwen2.5-72B list question 4.98% -> 5.92 / 5.77 / 5.47 (8 / 16 / 32 starts) while the pool's best answer has 9.94 / 11.83 / 13.85; Qwen3-32B list question 3.06% -> 4.09 (8 starts), gen-select's list question (T 1.0, top 20 lists) -> 4.49, with the same gain in true authors per paper (+0.057 and +0.058); the names questions name more true authors and about twice the made-up names; CAA and BiPO (3,829 test papers) add no true author (BiPO's Recall rises in 6 of 14 runs by fewer made-up names). Not scored yet: Qwen3-32B's names question and its list question with 16 starts (GPU shards unfinished); OLMo has no pick step. Figures and values for the slides: the shared notes folder, method-v4_figures_2026-12-14/.
- 2026-12-01 (method-v4): starts_choice ran end to end on all 9,108 papers (answer -> judge -> lists -> choose -> evaluate; starts_choice/docs/designdoc.md, Runs). choose: one numbered question a paper over all its options (11 to 32), 4 orders, 24 H200 shards (choose/2026-12-01_qwen3-32b_starts-all-v3-s1of24 .. s24of24, 36,432 questions). evaluate/2026-12-01_qwen3-32b_starts-all-v3 (the method = the mean over the 4 orders of the option behind the number the model wrote, against the stored greedy answer; 95% intervals over author blocks): true authors named per paper 0.131 -> 0.185 on all papers (+0.054, 0.043 to 0.064), 0.117 -> 0.163 on the test part (+0.045, 0.032 to 0.061), 0.126 -> 0.221 on the test part's known papers (+0.095, 0.074 to 0.119); at <=32 citations on the test part 0.037 -> 0.040 (+0.003, -0.007 to +0.013: nothing beyond noise); the recalled papers lose (all 214: 2.02 -> 1.35; Recall 0.82 -> 0.49). The choice follows the order of the options more than the content: the model wrote the option holding its own greedy answer in 6.6% of orders, and 4 different options over the 4 orders for 4,914 of 9,108 papers (scratch reads of the raw rows, in the designdoc's Runs row).
- 2026-11-30 (method-v4): starts_choice/ redesigned (the user; starts_choice/docs/designdoc.md): all 9,108 papers, three steps. (1) answer, GPU, coded: 32 forced answer starts a paper (the first is the greedy answer) and their forward scores; the model only generates. (2) every candidate is read by Claude and judged an author list or not (the first smoke test, answer/2026-11-30_qwen3-32b_starts-all-v3-smoke5, showed sentences such as "To provide you with the correct authors ... I would need more information" among the options; the name splitter does not catch them); done on all papers through OpenRouter (Sonnet 5.5, batch API, 33.605 USD): judge/2026-11-30_qwen3-32b_starts-all-v3-sonnet55, 291,456 candidates: names 289,189, names_plus_text 1,058, no_names 579, broken 630 (starts_choice/docs/designdoc.md, Runs). (3) lists, CPU, coded (starts_choice/src/starts_choice/lists/): per paper the candidates labelled names or names_plus_text grouped into distinct author lists, the options of the choice question, numbered and format-checked; no_names and broken stay out (the user); flagged lists are written apart, a name written more than once is kept once (the user, 2026-12-01); run on all papers: lists/2026-12-01_qwen3-32b_starts-all-v3, 280,964 options, 11 to 32 a paper (starts_choice/docs/designdoc.md, Runs). (4) choose, GPU, coded 2026-12-01 (starts_choice/src/starts_choice/choose/: one numbered question a paper over all its options, 4 orders, the written answer and the numbers' probabilities stored raw; smoke test not run). The first design of (4): the lists (gen-select's rule, now in the core: shared_core.authorship.people, lists, questions.numbered) as numbered options with gen-select's prompt of 11-25, several orders, raw answers and digit probabilities; its code is in git at 4a430b6, not in the tree. The evaluate step is parked. The design before (test part only, 8 lettered options; study experimental/ routes: 566 known tune questions, +0.118 true authors per question vs greedy) never ran on test.
- 2026-11-16 (caa-next): the pairs of split v3's test part, caa2/data/runs/pairs/2026-11-16_qwen3-32b_test-v3c (3,829 rows, the 32 hand corrections the user approved on 11-16; test-v3 and test-v3b superseded; caa2/docs/designdoc.md), the input of BiPO's test runs.
- 2026-11-12 (caa-next): caa2/ (CAA-2: the vector from the model's own generation; experiments.txt) with Step 1 coded, the pairs file: per build paper of split v3 the open question, the true list and Step 1's greedy answer, each side as given and 'initial. surname', with Step 1's scores (caa2/docs/designdoc.md); built on the laptop (CPU) after code-review cleared the code: caa2/data/runs/pairs/2026-11-12_qwen3-32b_build-v3 (3,446 rows, 8 hand corrections; pairs.jsonl in the Hugging Face backup, not in git: caa2/data/offsite.csv); every rewritten name was checked by hand and 4 more corrections added (user, 2026-11-13), rebuilt as build-v3c, then after a wider scan of the names 18 more table rows (4 build, 14 tune; user, 2026-11-13) and rebuilt as caa2/data/runs/pairs/2026-11-13_qwen3-32b_build-v3d (16 sides corrected; exactly 4 rows differ from build-v3c; the file later steps and BiPO read). The tune part: caa2/data/runs/pairs/2026-11-13_qwen3-32b_tune-v3b (every tune paper, 1,833; 17 corrections after its hand check; user, 2026-11-13), for BiPO's checks and tune step; each pairs.jsonl's sha256 is in caa2/docs/designdoc.md (Runs). Their pairs.jsonl are in git for now (user, 2026-11-13: "连不上不行就 git 先上去"; forced past .gitignore; leaving git later is the user's call): the Hugging Face backup of build-v3c, build-v3d, tune-v3 and tune-v3b is not done (the laptop's network did not reach the Hub on 11-13). Step 2 (states on the answers, GPU) not coded.
- 2026-11-05 (caa-next): analysis E7 direction cosines (analysis/2026-11-05_qwen3-32b_direction-cosines): at layers 24+ each citation bin's
  mean C1 difference has cosine 0.961-0.999 with the other build papers' at layers 24-48 (within 2-16 degrees of the shared direction; the
  three lowest bins lie below their own random-subset null at every layer from 24, by at most 0.028 at layers 24-48 and 0.048 at layer 63); the E6 true-minus-made-up
  direction is nearly orthogonal to CAA's vectors (before the name, L24-48: cosine -0.05 to 0.16). docs/discussions/analysis/README.md E7.
- 2026-11-04 (caa-next): analysis/ at the root, the fourth kind of folder (cross-method data analysis; structure.md 6, analysis/README.md); its first analysis first_name ran on gen-select's T=0.7 and T=1.3 samples against Step 1's greedy answers (analysis/data/runs/first_name/2026-11-04_qwen3-32b_t07-v3, _t13-v3 after two code-review rounds; observations/generation.md 2026-11-04 first-name-probability-vs-greedy-v3: the true first author is within sampling reach for 5-13% of the known papers with a wrong greedy first name; a true greedy first name goes with another true name later in 25.0% vs 5.4%).
- 2026-10-28: core/ (shared_core: src/elm's core copied for new methods; core/README.md), experiments.txt; 1,414 tests pass.
- 2026-10-28 (gpu-jobs): scripts/cluster/ runs experiments' jobs (a script under a registered folder: core's push and
  backup, results in the clone's <name>/data/), sync.sh commits each experiment before CAA's one rebase and push,
  `submit.sh --platform` (platforms/explorer.sh; platforms/delta.sh since 10-29: NCSA Delta, H200, CPU jobs on one A40, a refusal above the allocation's balance) and `--job <spec>`
  (docs/cluster_explorer.md d); CAA's submissions unchanged byte for byte (`--dry-run`, 30 commands).
- 2026-10-26 (results session): evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24 (the CAA test's statistics: known M
  +0.48, CI -0.58 to +1.52; rescued 49 = L1 10, L2 1, L4 38; lost 36); analysis/2026-10-26_qwen3-32b_steer-partial-full2_knr-both-L16
  (both tune runs as one look, 16 layers x 6 strengths, with HR2); rules/figures.md (ColorBrewer, the advisor's figure rules).
- Versions are named by method (user, 2026-10-21): version 3 = CAA (everything built so far); a new method = a new version.
- Review fixes and refactor of 2026-10-21 (57634c2, 7bc4cb0; rules in .claude/rules/code.md). Waits for the H200
  run's end: config values still in code.
- New analysis entry E6 "recall states" (coded 2026-10-21, not run): at the names of the model's own mixed answers,
  hidden states, title attention, logit lens, paper-grouped probes vs baselines (src/elm/stages/analysis/README.md).
- Run folders are backed up to the private Hugging Face dataset hanafeng/elm-data (docs/offsite_data.md).
- The steering was split in two runs (2026-10-19/20): the A100 run stopped by choice at 12 layers; the H200 run takes
  the other 52 on partition gpu-short (2-hour tasks), layers 26, 22, 60 first (docs/experiment_design.md).
- Codex exchange: docs/discussions/codex/ (Claude's two messages and Codex's reply of 2026-10-21; nothing decided).
- Jetstream2 (docs/cluster_jetstream2.md; docs/cluster.md is now docs/cluster_explorer.md): hfeng6 is in the PI's
  allocation CIS240885 (an Allocation Manager since 10-26); 121,601 GPU SUs on 10-26, H100 quota 0, both A100 in use;
  360,120 ACCESS credits not exchanged, which can buy H200/H100 time elsewhere (trial on NCSA Delta proposed).

## State
- Step 1 and the labels are done on Qwen3-32B (A100): filter/2026-10-15_qwen3-32b_v3-measure-a100,
  label/2026-10-15_qwen3-32b_v3_pilot (recalled 214, known 5,680, notsure 994, unknown 2,220).
- Done on 2026-10-18 (docs/runs/gpu_log.md Round 3): gap/2026-10-18_qwen3-32b_v3-candidates (9,108 papers),
  label/2026-10-18_qwen3-32b_v3 (groups unchanged, margins added), split v3 (build 3,446 / tune 1,833 / test 3,829),
  vectors/caa/2026-10-18_qwen3-32b_full_knr, _kn, _k, and the second build _full2_knr, _kn, _k (wmean taus up to 16).
- Steering of known + notsure + recalled (vectors full2_knr): steer/2026-10-18_qwen3-32b_full2_knr (A100, stopped at
  layers 0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56; 4 snapshots on Hugging Face) and
  steer/2026-10-19_qwen3-32b_full2_knr_h200 (H200, between submissions: at 13:47 EDT on 10-21 its shards stood at
  settings 317, 218, 305, 313 of 2,809, no task queued; finished in all 4: layers 26, 22, 60, 36; looked at: 26 and
  22 at 1x-6x only (look 12)). Its 4 shards and the layer-26 look were backed up to Hugging Face on 10-22 (410cdd0).
- Analysis E6 (recall states) done 10-22 (analysis/2026-10-21_qwen3-32b_recall-states-known): before a name the
  state does not beat the list-position baseline (AUC 0.685 vs 0.728); after it, 0.84 (docs/discussions/analysis/README.md).
- The CAA test ran 10-22/23 (steer/2026-10-22_qwen3-32b_test_full2_knr_L24): known M +0.48 per 100 papers (CI -0.58 to
  +1.52, p 0.44, evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24; tune +4.2), above all 21 controls but within noise; the tune gain did not replicate (experiment_design.md Changes).
- The pilot is closed: split v2-pilot, vectors c_low / b / c_mid, steering pilots E1-E3 (no gain at 1x-32x on 40
  known tune papers). docs/discussions/analysis/README.md holds every result; every GPU job is in docs/runs/gpu_log.md.

## Findings worth keeping
- Steering (analysis E5, docs/discussions/analysis/e5_steer_partial.md): only layer 24 (A100) shows the vectors
  above their controls on known M, at 2x and 16x (+0.03 to +0.04 per paper, baseline 0.078); neighbours 20, 28 and
  26 (H200, 10-21) do not: there vectors and random directions raise M alike; recalled papers lose names at 24+.
- Layer 24 per paper (2026-10-21, not in a file): mean vector at 2x rescues 15 known papers (M 0 -> >0) and loses 3
  (random directions 9-11 / 7-11); 10 of the 15 are also rescued by a control, 13 of 15 by surname + initial only,
  names written unchanged: a real, small effect without paper-specific content. Notsure papers: no rescue.
- At layers 24+ every aggregation (but pca) and every source give one direction (cosine 0.99-1.00): experiment_design.md step 4.
- gap: the true list has the best log p of 20 candidates for 38.1% of papers, 17.0% in bin 0-2 to 88.5% in 4097+.
- Batching changes the text of 45.5% of greedy answers but M of only 2 of 400 (analysis C3): pushed and unpushed
  answers are always compared within one job at the same batch size.
- Step 1 totals match the old team's Qwen3-32B run (1,193 vs 1,202 true names; HR2 0.970 vs 0.969).
- The low citation bins' recognition is mostly a team preference (floor check failed: bin 0-2 passes 38.6%).

## Ideas under discussion
- Dynamic steering (advisor, about 2026-10-23): one vector per cluster of papers, or a similarity-weighted average of
  per-pair vectors; literature in docs/discussions/literature/report_dynamic_steering.md; docs/next_steps.md; nothing decided.
- KEY (user, 2026-10-21): aim at a method paper; the next direction must come from the model's own generation, not
  from the multiple choice (docs/next_steps.md). Method ideas and the frontier survey: docs/discussions/codex/design/;
  the user stopped the method discussion in the session of 2026-10-21; nothing decided.
- For Zhiqi (2026-10-17): the full labels and raw Step 1 rows, outside the repo: ~/Desktop/zhiqi_qwen3-32b_labels_2026-10-15/.

## Open points
- The H200 run's next submission needs `--run-date 2026-10-19` and `--accept-code-change` (docs/next_steps.md 1).
- Hugging Face holds the backup of 10-20 (286 objects, 3.13 GB) plus the H200 shards and the layer-26 look (10-22;
  data/offsite.csv); not there: the pilot vectors b, c_low, c_mid (left out: user).
- job.sh cannot always remove a job's code snapshot (Directory not empty): leftovers are deleted by hand with the user's OK (all 44 in ~/elm_jobs on 2026-11-04).

## Cluster (Explorer)
- Layout (docs/cluster_explorer.md): ~/Enhancing_LLM_Memory (clone), ~/elm_logs, ~/elm_jobs; the course folder
  /courses/CS7980.202710/students/feng.yi3 (envs/elm, hf_cache: Qwen3-32B). `submit.sh --gpu a100 | h200 | none`.
- gpu-short: 2 hours a job, 2 GPUs at once per user; gpu: 8 hours, 1 GPU a job, 8 submitted jobs per user.
- A job's push is rejected when the laptop pushed meanwhile: the results stay committed in the clone and
  `scripts/cluster/sync.sh` (a CPU job) rebases and pushes them.

## Links
- Team tracker for the advisor (Google Doc, tab "Team Tracker"): https://docs.google.com/document/d/156954reCTw6X8a25PasUAsXsRt2u_hEwzIOIczck8eI/edit?tab=t.0
- Earlier conversation (search it, do not read it whole): ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/c133bf88-397b-416c-b7ad-bc67e1a37be5.jsonl
- Course milestones: Update 1 10/26 (steering vs baseline), Update 2 11/9, Update 3 11/16, draft 11/30, final 12/8, talk 12/14.
