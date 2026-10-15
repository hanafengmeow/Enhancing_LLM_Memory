# Whole-codebase audit, 2026-10-14 (after the Step 1 audit)

Six read-only auditors (user's request, 2026-10-14: "the whole codebase, structure, files with two jobs, what belongs
in config"): structure (STR), config (CFG), duplicated logic (DUP), label/split/gap (LAB), vectors/steer/evaluate
(STE), infrastructure (INF). Each finding was checked against plan_v3.md, plan_v3_code.md and decisions.md before it
was classed.

## Status (2026-10-15)

The user approved on 2026-10-14: every A fix, the five B moves, the recommendations for C1-C4 and C7-C9 (the
numbering of the chat: shuffled controls without the real direction, the proxy on the z ranking, block-level sign
flips, the build pool's bin distances reported, the batching tolerances, cancel a chain on a Python error, a narrower
resume rule), group_both symmetric, fewer than 350 test targets printed only, and the rule changes. Done, merged and
pushed (pytest 742 passed, no architecture warning):

| Part | Commits |
|---|---|
| shared groundwork (base.yaml keys, check_keys, papers_of, margins, candidate_texts, bins_in_order, rank_among_controls, iter_jsonl_resume/jsonl_line, load_prereg) | c63816c, 0e71fb9, 373559e, 98f76d8, 8ddfbb1, 5e26551, 69a56b8 |
| before the next GPU jobs: stream A (prepare, author keys, rebuild check), B (identity, eos, speed test, tolerances), C (cluster jobs, claims, pushes, resume rule), D (filter measure default, old path in filter/old/) | merges 4ebe112, d1ce157, bdda68f, 1ce5a75; bc6ba0d |
| runs.py split (upstream.py, index.py), llm/local.py removed, fetchers to stages/prepare/fetch/ | adce57f, 0cd6561, 71b58a8 |
| round 2: R2a (label, split, gap), R2b (vectors, steer), R2c (evaluate) | merges 7807ccc, e0215b1, 5157f53; 70f815f |
| one owner for the experiment check, identity keys, split reader; group names; ownership patterns (tests/test_ownership.py) | a82032c, 9520bb3, d6a2638 |
| rules, decisions, plan and run-sheet text | 28e38f9, b6b63f5, d89e210, 2883407, a061b55, d0f253f, 6b2e71e |

Not done, and why:
- LAB-M10 (the ";" before "et al." at position 8 of 29 papers): the fix decides what the last scored name holds (its
  separator or the end-of-turn token), which changes every margin; a question for the user (plan_v3.md section 12).
- STE-F15 (the pooled result lacks the excluded papers): they have no part in the split, so no steer run pushes them;
  plan 1.5 says they are not used; a question for the user (plan section 12); evaluate records the gap in `pooled`.
- Screen B's bar now counts only a setting's own controls (plan 1.6), section 7 says "any control": to be confirmed.
- STE-F9 (DIFF_SCALE 2), STE-F11 (the PCA sign), STE-F16 (Truth for refusals): not decided by the user, unchanged.
- CFG-I2 (default split name): "not now" (user, plan_v3_code 12 #3).
- The move of git_cli.py and publish.py into common/publishing/ (src/elm/common has 11 files): proposed, waits for
  the user's OK; the architecture test records the reason meanwhile.

Classes: **A** = fix (a bug, or the code does not do what the plan already decided; no file moved);
**B** = needs the user's OK (deletes or moves files); **C** = needs the user's decision (changes the design);
**R** = rejected (contradicts a decision).

## Before the next GPU jobs (speed test, Step 1)

| Id | Class | What is wrong | What would go wrong |
|---|---|---|---|
| STR-S1 | A | scripts/cluster/bench_model.py times the old random-name questions (`mc_question_text`), not the team items of measure/mc.py (plan_v3_code 12 #10, approved, not done) | the speed test sets the batch sizes and previews the letter mass on prompts Step 1 never asks |
| INF-I2 | A | the bench prints no stop ids, no generation_config eos list, no finish-reason counts; a job that writes no run never contacts GitHub | the two open checks of the speed test (stop tokens, push from a GPU node) are not answered |
| INF-I1 | A | `model_identity` gives `model_revision: None` under transformers 5.18 (no `config._commit_hash`); the test mocks it | a run could continue on re-downloaded weights of another revision and nothing refuses it |
| INF-I3 | A | generation.py does not pass `eos_token_id` to `generate` | if generation_config lacks `<|im_end|>`, every answer runs to 96 tokens (text still cut right; time wasted) |
| INF-I9 | A | env.sh does not unset PYTHONPATH, HF_HUB_CACHE, TRANSFORMERS_CACHE carried by `--export=ALL` | a job can import another `elm` or read another model cache while the git check passes |
| INF-I6 | A | no claim on a run folder | the same command submitted twice: two nodes append to one jsonl (lines lost or garbled; a complete run modified) |
| INF-I7 | A | any sync failure blocks every submission; one push over GitHub's 2 GB limit fails for ever | a screen run with many shards blocks all later jobs until fixed by hand |
| INF-I11 | A | steer, vectors and gap load the model before `check_not_finished` and `check_code_commit` | each refusal costs a 7-11 min model load |
| INF-I10, I12-I16 | A | setup_env re-run checks (RECORD files, `pip check`, exit 1 on a version mismatch, `--no-compile`); temp-file names; unfinished rebase or index.lock; `--hours` over 8 only warns; git failure lets a job continue; chain cancelled although the run is partial | small traps at the cluster |
| CFG-I5 | A | `label.letter_mass_min` and `MASS_CHECK_ORDERS` decide when Step 1 stops but are not in its run.json settings | a later segment of the chain could run with another threshold unnoticed |
| CFG-I7 | A | Step 1 batch sizes, noise re-runs, MASS_CHECK_ORDERS, TOP_TOKENS live only in code (gap and steer keep theirs in base.yaml) | research settings that are changed by editing code |
| CFG-C1 | A | keys inside `grid`, `keep`, `proxy`, `papers` are never validated (top level only) | a typo such as `n_shuffled_control` runs screen B with 0 shuffled controls, silently |
| DUP-C2 | A | author keys are taken from raw names in some places and from "initial. surname" in others; 5 of 33,811 authors get two keys ("Sanghyun (Hugh) Kim": hugh_s raw, kim_s shown) | a false list can show the same "S. Kim" as the true list; leakage shares miss them. Fixing the team rule means rebuilding the prepared items before Step 1 |
| STR-S6, DUP-I10 | A | the team draw (draw order, per-paper random generator, list format) is copied in team_items.py and negatives.py; no byte-for-byte rebuild check of the plan-v3 prepared files | renaming the method silently changes every item file; a refactor cannot be checked |
| LAB-M4 | A | bf16 letter ties: `a` counts a tie as lost, `chosen` takes the first letter | a letter-order bias enters consistent_wrong; record ties per paper |
| DUP-C1 | A | label, split and the old filter path parse papers_9108.csv by hand | same output today; drifts on the next change |

## Before the later stages (label, split, vectors, steer, evaluate)

| Id | Class | What is wrong | What would go wrong |
|---|---|---|---|
| LAB-I1 | A | the split never reads the floor check (plan 1.4: floor far above 10% and both checks pass -> split by `group_tight`) | the build part keeps a = 3 targets the decided rule excludes, with no warning and nothing in card.json |
| LAB-I2 | A | gap run.json has no sha256 of candidates.jsonl or papers_9108.csv (data.md) | a resume after a rebuild mixes two candidate files and is marked complete |
| LAB-I3, STE-F4 | A | vectors accept a label run other than the split's; steer does not compare its vectors runs' split; `from_run` and evaluate do not check the chain | build papers of another split become tune or test papers; one setting id means another vector |
| STE-F3 | A | "confirm once on test" is enforced only after the test: no guard on `parts: [test]`, unknown setting ids give an empty grid, evaluate falls back to the best +v on test, prereg refuses any file because its own guard sentence contains TODO | the test can be run twice or selected on |
| STE-F5 | A | plan 8 "a target gain must exceed the control gain" is never tested (no target-minus-control statistic, no bin-matched version) | "fame" and "names more people" are only visible by eye |
| STE-F8, CFG-M1 | A | each cell gets the shuffled controls of both methods (plan 1.6: a setting counts only against its own controls) | 10 instead of 5 shuffled controls; c2 settings judged against c1 controls |
| STE-F10, F12-F15 | A | planned outputs not computed (cut-off share by team size, score of the 160-token re-run, cross-layer cosines, number of settings tried); ".;" separator; keep metric checked after the model load; `no_leak` ignores dev-pool lists; excluded papers left out of the pooled result | gaps in the report |
| LAB-M1-M3, M6, M7, M9-M11 | A | duplicate order rows treated differently by filter and label; NaN letter mass counts as enough; missing HR2 gives R2; floor rate includes recalled papers and a misspelt floor bin disables it; columns computed but not written; position-8 name includes ";" before "et al." in 29 papers | rare wrong labels; lost information |
| CFG-I1, I3, I4, I6, I8, I9, M2-M6 | A | keep defaults in code and base.yaml; dead keys (`filter.knows_rule`, `gap_run`, `vectors_run`); `recall_failure_threshold` three times; prepare constants (reuse cap, bin windows, 19 candidates, list cap 8, own-name 6 words) in code although plan_v3_code 6 named their keys; other thresholds in code; the base.yaml `split` section is v1-only | a base.yaml edit changes nothing, or changes one of two copies |
| DUP-I1-I16, M1-M5 | A | margin formula, candidate texts, metric names, position names, run status, group/level/kind literals, part names, separator, bin order, rank among controls, JSONL plumbing each written two to five times; re-exports and dead code | the copies drift; two already disagree on edge inputs (NaN rank: NaN vs 2; unknown bin dropped vs kept) |
| STR-S5 | A | vectors, steer and evaluate each select papers from split.csv by hand (plan_v3_code 12 #6: one loader, approved, not done) | three definitions of "the papers of a part" |
| STR-S8, S9, S11, S12, S13 | A | scripts with logic; re-exports hiding the owner; evaluate needs torch through vectors/results.py; label/rules.py and evaluate/pipeline.py mix two jobs; dead code | maintenance traps |

## Needs the user's OK (B: files deleted or moved)

| Id | Change | Why |
|---|---|---|
| STR-S7 | authorship/distractors/coauthors_s2.py and collaborators.py -> stages/prepare/fetch/ (tests mirrored) | fetchers are not wrong-option methods; only prepare uses them |
| STR-S3 | the old filter path (runner.py, backends.py, groups.py, report.py, compare.py) -> stages/filter/old/; measure becomes the default; the old path only with an explicit flag | today `run_local.py` without `--exp` runs the old 7.5 h path whose output no later stage accepts; kept for the 10/5 run's byte-for-byte check |
| STR-S2 | delete the old gap path (logprobs.jsonl, `load_margins`, its flags, `papers_for`, `limit_per_split`) | nothing reads it; it would run 32B on split v1 |
| STR-S4 | delete llm/local.py (compatibility shim); import loading/generation/scoring directly | tests patch the shim, so code that follows the docstring escapes the patches |
| STR-S10 | delete vectors/methods/open_names.py (parked, cannot run); move methods/aggregation.py to vectors/ | breaks the method registry; not a method |

## Needs the user's decision (C: design)

| Id | Question | Options |
|---|---|---|
| STE-F1 | label-shuffled controls, pushed at unit length, keep part of the real direction (simulated: cosine with v up to +0.38 at a per-paper cosine of 0.45) and feed screen B's stop bar | record the cosines only; push them at their natural-length ratio; remove the real direction; leave them out of the bar |
| STE-F2 | the proxy check validates the ranking by effect, the screens keep cells by z | also validate z; or select by effect above a z threshold |
| STE-F6 | the p-value flips signs per paper, the interval resamples author blocks | flip per block; or let the prereg rule use the interval |
| STE-F7 | the build pool holds only pass targets, so every false list in a build text is a recognised paper's team, from wider citation bins | report it; or add a source-only pool |
| STE-F9, F11, F16 | strengths start at CAA x 1 (DIFF_SCALE 2); PCA sign nearly arbitrary; Truth = 1 for refusals | keep, or change |
| LAB-M5 | `group_both` treats fail-then-uncertain and uncertain-then-fail differently | symmetric rule or keep |
| LAB-M8 | the split freezes without the "fewer than about 350 test targets" check (plan 9b) | warn or refuse |
| INF-I4 | "batched = unbatched" has no tolerance; bf16 is not batch-invariant | thresholds fixed before the speed test (proposed: same letter for 99%, letter probabilities within 0.01, 90% identical answers, log p within 0.05 per token) |
| INF-I5 | a Python error in a chain task does not cancel the waiting tasks (each reloads the model and fails) | cancel waiting tasks on an error (changes experiments.md "never cancel") or keep |
| INF-I8 | any commit under src, scripts or config (a README, another experiment file) stops an unfinished run from being continued | narrow the paths for resuming (Python code, base.yaml, models.yaml, prompts, the run's own experiment file) or keep |
| CFG-I2 | default split name "v1" in gap, "v2" in vectors, steer, evaluate | the user said "not now" (plan_v3_code 12 #3); only the plan's contradiction (section 6 vs 12 #3) is fixed |

## Rejected (R)

- STR-S12 "split steer/settings.py into directions.py": plan_v3_code section 2 puts the directions in settings.py (merged on purpose in the round-2 cross-check).
- Deleting the old option builders (random_field, same_field_swap, prepare/items.py): kept for the record of the 10/5 run (plan_v3_code 12 #7, user).

## Why the rules did not prevent these (proposed rule changes; written only after the user agrees)

| Kind of problem | Rule that existed | Why it failed | Proposed change |
|---|---|---|---|
| approved changes left undone (12 #6, #10, the local.py shim, prepare keys) | none | nobody ticked the change list | done.md: before a plan is called coded, every item of its change list is marked with its commit or a reason |
| helpers copied by parallel writers | code.md "reuse, never copy"; working.md "parallel agents never write the same files" | the second rule made each agent write its own copy | working.md: a helper two streams need is written first by one stream and named in every brief; code.md: OWNED_ONCE patterns in the architecture test are the check |
| settings in code, dead keys, sub-keys unchecked | code.md "settings come from config, never hard-coded" | "setting" was not defined | code.md: a value a plan or decision fixes (threshold, count, cap, sample size, seed, batch size) is a setting: in base.yaml or an experiment file, recorded in run.json, no second default in code; every key at every level is read and validated |
| old paths kept next to new ones | plan_v3_code section 0 only | not in the always-read rules | code.md: a replaced path is deleted in the same change; if a finished run's rebuild check needs it, it goes to old/ and is never the default |
| fetchers in distractors/ | structure.md table | no row for outside services | structure.md: a row "talks to an outside data service -> stages/<stage>/fetch/<service>.py" |
| runs of one chain not checked against each other | data.md: upstream exists, complete, same model | "same model" only | data.md: each stage checks that its upstream runs agree with each other (split, label run, model identity, input sha256) |
| tests that only show the code runs | code.md "tests need no GPU" | nothing on what a test must show | code.md: each decided rule has a test with the plan's worked example; each reader of model output or files has tests for NaN, empty, duplicate rows, re-runs |
| research rules only in documents (test once) | research.md | a document cannot refuse a run | code.md: a rule a run could break is a refusal in code |
| soft-limit warnings ignored | structure.md "look, and split if it mixes jobs" | a warning does not fail | done.md: no new architecture warning |
