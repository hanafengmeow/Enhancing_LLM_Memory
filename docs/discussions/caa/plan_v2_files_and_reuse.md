# CAA plan v2: files, reuse, parallel work, risks, departures from the proposal

**Withdrawn (2026-10-13):** replaced by [plan_v3.md](plan_v3.md) (proposed). Kept until plan v3 is approved, then archived.

**Status: Proposed (assistant, 2026-10-13), not decided.** Overview, terms and decisions: [plan_v2.md](plan_v2.md).

## 1. What each stage writes, and who reads it

| Stage | Folder | Main files | Read by |
|---|---|---|---|
| Split v2 | data/splits/v2/ | split.csv, card.json, README.md | every later stage |
| Measure, OpenAlex fetch (CPU) | data/prepared/ | post_cutoff_titles.csv (decision 4); the new questions and candidate lists | measure jobs |
| Measure, jobs A and B | data/runs/filter/<date>_qwen3-32b_v2-measure/ | open and record-style answers (parse class, finish reason, M, H, U); multiple-choice letter probabilities per order and title; noise re-run; run.json, README.md | label; vectors (own answers for C3); confirm (baseline); teammates |
| Measure, job C | data/runs/gap/<date>_qwen3-32b_v2-candidates/ | per paper, candidate and title: per-token log p with name offsets; the decision-point record | label; screen (baseline margins) |
| Label | data/runs/label/<date>_qwen3-32b_v2/ | paper_labels.csv, bin_table.csv, mde_table.csv, figures/ | every later stage; teammates; Update 1 |
| Vectors | data/runs/vectors/caa/<date>_qwen3-32b_v2/ | unit vectors and natural lengths per contrast and layer; checks.csv; figures/. Per-paper differences: scratch and laptop only, never git | screen, confirm, test |
| Screen | data/runs/steer/<date>_qwen3-32b_screen-a/ and _screen-b/ | margins, KL and entropy per paper and setting; summaries | pre-register |
| Pre-register | docs/discussions/caa/prereg.md | primary setting, endpoints, margins, analysis | confirm, test |
| Confirm | data/runs/steer/<date>_qwen3-32b_confirm/ | answers per condition, parse classes, metrics, per-paper effects | Update 1 |
| Test | data/runs/steer/<date>_qwen3-32b_test/; data/runs/evaluate/<date>_test/ | answers; final statistics (CPU) | final report |

Large files are .jsonl.gz. run.json also records the model revision, the chat-template and lock-file hashes, the
item-file hashes and, from the confirm stage on, the sha256 of prereg.md.

## 2. Code to write, in five streams

| Stream | Files (new or changed) | GPU? |
|---|---|---|
| 1 Measure items | src/elm/authorship/distractors/real_team.py (+ registry line); title conditions and the record-style question in src/elm/authorship/questions/; the shared name format in src/elm/authorship/; prompts in config/prompts/ (record-style, few-shot, empty thinking); src/elm/stages/prepare/ (items, the 20 candidate lists, similar titles, the OpenAlex post-cutoff fetch) | no |
| 2 Measure runners | src/elm/llm/local.py (batched letter probabilities, batched greedy generation, per-token arrays with offsets, top-20 at the last prompt position); src/elm/stages/filter/ (title conditions, Williams orders, record-style prompt, noise re-run); src/elm/stages/gap/ (20 candidates x titles, all-papers mode); resume after a torn last line; clean stop at the time limit | smoke test on qwen3-0.6b |
| 3 Split and labels | src/elm/stages/split/ (full-name blocks, dev/test, folds, leakage keys, balance table); src/elm/stages/label/, a new step made with the new-stage skill (scores, calibrated null, q-values, ceiling, validity checks, groups, closeness, smallest detectable effect, Q0 figure) | no |
| 4 Vectors and steering | src/elm/llm/hooks.py (per-row vectors and start offsets, relative strength, the two position modes, forward-hook reader); src/elm/stages/vectors/methods/ (mc_contrast.py: C1 on real teams; gen_contrast.py: C2 at separators; open_names.py: C3; aggregation.py: mean and one vote; a positive-control contrast; the oracle); src/elm/stages/vectors/diagnostics.py; src/elm/stages/steer/ (score-only screen with nulls batched per paper, KL adjustment, generation conditions, several vectors runs, seeded random and sign-flip directions) | smoke test |
| 5 Metrics and evaluation | src/elm/authorship/metrics/ (answer classes, FA@1, R-precision, chance correction, retention; README); src/elm/stages/evaluate/, a new CPU-only step (paired tests, block bootstrap, the endpoint sequence, the Q4 model) | no |

Settings: config/models.yaml pins the model revision; config/experiments/ gets filter_v2_measure.yaml,
gap_v2_candidates.yaml, vectors_caa_v2.yaml, steer_screen_a.yaml, steer_screen_b.yaml, steer_confirm.yaml and
steer_test.yaml. If plan v2 is approved, filter_cluster_full.yaml (the plain Step 1 rerun) is no longer needed.

## 3. Reuse and re-runs

| Earlier result | Use in plan v2 | Why |
|---|---|---|
| 10/5 OpenRouter run (all 9,108 papers) | reference only: the cue analysis, old-test numbers, label stability; the fallback for Update 1 | another backend: 11% of answers identical to a local run |
| random-list and title-hidden items in data/prepared | the old-style arm on the ~150-per-bin sample, re-asked locally in 4 orders | comparison with the old team |
| one-swap and co-author items | not used | centre-option shortcut in 88% and 63% of multi-author items |
| 10/8 cluster runs (vectors, screens) | not used (user, 10/13); only the speeds are kept | unfair comparisons; labels from OpenRouter |
| split v1 | frozen record; its build and tune papers go to dev | its tune results were seen |
| existing code | extended: filter runner, gap teacher forcing, C1 builder, hooks, score-only steer, the vendored scorer | -- |

| If this changes later | Only this re-runs |
|---|---|
| false lists, similar or post-cutoff titles | measure jobs B and C (~3-4 h) |
| scores, null, thresholds | the label stage (CPU, minutes) |
| the split | nothing upstream; vectors onwards |
| a new contrast | the vectors stage for that contrast |
| strengths or positions | the screen only |
| a new prompting baseline | one generation job |

## 4. Parallel work

- **After the user's OK, CPU only:** streams 1, 3 and 5 run as background agents, each on its own files, with the
  rule files named in their instructions (working.md). Streams 2 and 4 follow. Each stream ends with its tests and,
  for model code, a smoke test on qwen3-0.6b with --limit 5.
- **GPU path, every job shown first and waiting for a yes:** speed test -> measure jobs A, B, C in parallel -> label
  (CPU) -> vectors -> screen A -> screen B -> confirm. A run sheet lists all planned jobs so each approval is quick;
  jobs whose settings depend on earlier results are shown with the concrete settings when they are ready.
- **While the measure jobs run:** streams 4 and 5 are finished and smoke-tested.
- **Teammates:** the measure stage's answers and the labels are what J-Lens (Zhiqi) and the failure profiles
  (Minyan) need.

## 5. Storage and the 11/03 wipe

Per-paper differences take 5-17 GB (bf16 shards, checked for non-finite values): scratch plus a laptop copy, never
git. Every run is copied back as soon as its job ends (cluster skill, step 6). Scratch is wiped Tue 11/03: the test
stage runs before it, or the environment and models are rebuilt after it. Before planning parallel jobs, check how
many GPUs the partition allows per user.

## 6. Pre-mortem: in December the CAA result turned out useless. Likeliest reasons, and the guard here

| Likely reason | Guard in plan v2 |
|---|---|
| the labels still carry cues, and steering only amplifies them | similar-title null with the post-cutoff shift; unknown group; title-hidden margin |
| the target is tiny | the label gate and its fallback headline |
| there is no shared direction | the vectors gate; the oracle check |
| any perturbation "helps" papers chosen for being wrong | endpoints against the nulls; KL adjustment; best-null bar; -v |
| margins move but names do not | the first-token position mode; translation analysis; one extra round only |
| lucky matches of common names | chance correction; rare-name sensitivity |
| batched code steers the wrong positions | batched = unbatched test before any batched result |
| time runs out (D3, queue, debugging) | the run sheet; the dated plan; the fallback Update 1 |
| scratch wiped before the test | copy back after each job; the test stage before 11/03 |
| two recognition definitions in the team | one shared label file (decision 8) |
| graders compare with the proposal | section 7 |

## 7. Where plan v2 departs from the submitted proposal on purpose

| Proposal | Plan v2 | Reason |
|---|---|---|
| recognition: random same-field lists, 2 orders, title-hidden control (3.2) | real teams, 4 orders, similar-title and post-cutoff nulls, a likelihood test: the proposal's own ladder levels L1-L2 and its "title replaced" control (3.3) | the random-list test passes 48.5% of 0-2 papers |
| groups target / sanity / negative by the strict rule | target / multiple choice only / ceiling / unknown / guard | the strict rule errs at both ends |
| bins 257-4,096 first | all 13 bins from the start | user, 10/13 |
| target split 50/10/40 | dev 60 / test 40 of all papers, 4 folds in dev | labels may change; honest selection |
| four vectors (one-swap, all-swap; mean, median, weighted mean, PCA) | C1 on real teams, C2 on teacher-forced lists; mean or one vote | the one-swap shortcut; aggregations that were not comparable |
| 3 random vectors | 40 nulls per setting in the screen, 20 in confirm and test; best-null bar | one random draw is not a null |
| 3 position modes | 2 modes that reach the first token | "generated only" cannot change the first token |
| HR2 and fully correct lists decide | FA@1 against the nulls, net of chance; HR2 reported | HR2 is blind when M = 0 |
| no prompting baselines for steering | record-style, few-shot, empty thinking | prompting often beats steering (AxBench) |

Where the code differs from the proposal: [proposal_vs_code_2026-10-13.md](proposal_vs_code_2026-10-13.md).

## 8. Coordination with the teammates (decision 8)

- One label file, one split (v2) and one metric module for all three directions.
- Test split: every method selects on dev only and runs once on test with a setting written down beforehand; no
  "best method" is chosen on test.
- The proposal gives recognition measurement to Minyan. The measure stage runs their ladder levels L1-L2, the
  title-replaced control (with a similar title) and likelihood scoring; levels L3-L5, catch trials, yes/no questions
  and sampling can be added later on the same code. To agree with Minyan before the measure stage is submitted.
