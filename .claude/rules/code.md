---
paths:
  - "src/**"
  - "scripts/**"
  - "tests/**"
  - "notebooks/**"
  - "core/**"
  - "*/src/**"
  - "*/scripts/**"
  - "*/tests/**"
---
# Writing code

## Layers of src/elm (checked by tests/test_architecture.py; the core and the experiment folders: structure.md 6, tests/test_experiments.py)
- common ← llm, authorship ← stages ← scripts. A lower layer never imports a higher one. A step never imports a later stage; an input two stages share (prereg.md) lives in common/. (2026-10-21: review: steer imported evaluate.results.load_prereg)
- A stage reads another stage's output only through that stage's results.py (its load_* functions). Never import its other modules; never parse its files by hand.
- Scripts and notebooks parse arguments and call one pipeline function. No logic there.

## Reuse
- Before writing a helper, look in common/, llm/ and authorship/ and grep for its job, not only its name. Reuse it, or move it there; never copy it. (2026-10-21: review: the open-question prompt was written 7 times, atomic torch.save 3, pid_alive, average_ranks, the bootstrap interval and _num twice each)
- Names of modes, files, columns and shared rules are defined once, in the module that owns them; tests/test_architecture.py (OWNED_ONCE) is the check, and a new shared name or rule gets a pattern there. (2026-10-14: audit: the margin formula, the paper selection from a split and the team draw were each written two or three times)
- A replaced code path is deleted in the same change (git keeps every version, plan_v3_code.md section 0); if a finished run's byte-for-byte rebuild still needs it, it moves to an old/ sub-folder of its stage and is never the default. (2026-10-14: audit: run_local.py without --exp ran the old 7.5 h path; the old gap path wrote a file nobody reads)
- The core was copied from src/elm once (2026-10-27/28); after that each copy changes on its own and neither imports the other. Across core/ and the experiment folders the reuse rule holds: a helper two experiments need goes into core/, never into each experiment. Wrong: gen_select/src/gen_select/select/bootstrap.py and bipo/src/bipo/test/bootstrap.py. Right: both import shared_core.stats.paired. (2026-10-27: user)
- Variants (question types, distractors, vector methods) are one file each plus one registry line. Adding a variant never edits the others.
- Change a variant's behaviour with an option inside its file (BiPO's negative = own_answer | one_swap, one file in bipo/), not with a copy (no bipo2.py).

## Settings and runs
- Settings come from config/ (the core: core/config/; an experiment: <name>/config/) (base.yaml, models.yaml, experiments/*.yaml), never hard-coded. A setting is any value a plan or a decision fixes (a threshold, a count, a cap, a sample size, a seed, a batch size): it lives in config, run.json records it, and the code holds no second default. Every key at every level is read by code and checked (common/config.check_keys), so a misspelt key is refused. Seeds are fixed. (2026-10-14: audit: a misspelt grid key would have run screen B without shuffled controls; the prepare rules and the Step 1 defaults lived in code)
- A research rule that a run could break (select on tune; confirm once on test with the setting fixed in prereg.md) is a refusal in code, not only a sentence in a document. (2026-10-14: audit: the test part could be run twice, and evaluate fell back to the best setting on test)
- Model names on the command line are keys of config/models.yaml (qwen3-32b), not Hugging Face ids.
- Every CAA run goes through elm.common.runs; an experiment's run goes through shared_core.common.runs, which writes the same run.json under <name>/data/runs/ (data.md).
- A tensor read from the model is stored in the model's dtype (bf16 -> torch.bfloat16), never float16, and a saver refuses non-finite values. (2026-10-21: review: Qwen's delimiter activations pass float16's 65,504; a NaN AUC would have cost the GPU run)
- No silent fallback: when a rule cannot be met (no wmean tau keeps half; a name not found verbatim) the code refuses, or bounds the fallback and records which path a row took. (2026-10-21: review: wmean took the largest tau and recorded the rule as met; a chunk span could cover the whole answer)
- A check against an expected count computes the expectation itself; an empty expectation is a bug, not a pass. (2026-10-21: review: the steer merge's row check was vacuous)
- Every resumable script takes --accept-code-change; a resume recomputes the counts it needs instead of reading a card a crash may have skipped; a file whose presence gates a resume is written atomically. (2026-10-21: review of E6)
- A shared record (the offsite manifest) is written after each unit, merged with the disk copy under the lock, and adopts an object already in the store when its hash matches. (2026-10-21: review: a killed backup job would have stopped every later backup)
- A maximum over many candidates (heads, layers, cells) is reported next to the same maximum under shuffled labels. (2026-10-21: review: the top of 12,288 head AUCs had no null)

## Tests
- Every module has a test file at the mirrored path under tests/ (the core: core/tests/, which holds CAA's tests of the copied modules, copied; an experiment: <name>/tests/<step>/). Tests need no GPU: use the tiny random Qwen3 model fixture (tests/conftest.py; core/tests/conftest.py and each experiment's conftest have their own).
- A refactor must not change outputs: keep a test that rebuilds a real run's summary and compares it byte for byte.
- A test shows the design, not only that the code runs: each decided rule has a test with the plan's worked example, and each reader of model output or of files is tested with NaN, empty values, duplicate rows, a re-run and an upstream run that does not fit. (2026-10-14: audit: letter ties, NaN letter mass, duplicate orders and a label run other than the split's were untested)
- A change that deletes, skips, deselects or loosens a test or a check, edits an expected value to match new output, or adds an allowance to tests/test_architecture.py (LONG_FILES_ALLOWED, BIG_FOLDERS_ALLOWED) or an ownership exception says so and why in its commit message; otherwise the review refuses it. (2026-10-27: user; agents with editable tests gut them, HackTrace arXiv 2610.03055, "testwashing")
- core/tests/test_measurement.py stays passing (the Step 1 prompt byte for byte; the 9,108 Step 1 answers scored to their stored panel); a core change that breaks it says so and why in its commit message, as for any loosened test. (2026-10-28: user)
- A test added for a fix fails on the parent commit: run it there once (the revert check); a test that passes without the fix does not test it. (2026-10-27: user; Willison, red/green TDD; GitHub Blog 2026-05-07)
