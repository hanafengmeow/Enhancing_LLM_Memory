---
paths:
  - "src/**"
  - "scripts/**"
  - "tests/**"
  - "notebooks/**"
---
# Writing code

## Layers (checked by tests/test_architecture.py)
- common ← llm, authorship ← stages ← scripts. A lower layer never imports a higher one.
- A stage reads another stage's output only through that stage's results.py (its load_* functions). Never import its other modules; never parse its files by hand.
- Scripts and notebooks parse arguments and call one pipeline function. No logic there.

## Reuse
- Before writing a helper, look in common/, llm/ and authorship/. Reuse it, or move it there; never copy it.
- Names of modes, files, columns and shared rules are defined once, in the module that owns them; tests/test_architecture.py (OWNED_ONCE) is the check, and a new shared name or rule gets a pattern there. (2026-10-14: audit: the margin formula, the paper selection from a split and the team draw were each written two or three times)
- A replaced code path is deleted in the same change (git keeps every version, plan_v3_code.md section 0); if a finished run's byte-for-byte rebuild still needs it, it moves to an old/ sub-folder of its stage and is never the default. (2026-10-14: audit: run_local.py without --exp ran the old 7.5 h path; the old gap path wrote a file nobody reads)
- Variants (question types, distractors, vector methods) are one file each plus one registry line. Adding a variant never edits the others.
- Change a variant's behaviour with an option inside its file (bipo.py, negative = own_answer | one_swap), not with a copy (no bipo2.py).

## Settings and runs
- Settings come from config/ (base.yaml, models.yaml, experiments/*.yaml), never hard-coded. A setting is any value a plan or a decision fixes (a threshold, a count, a cap, a sample size, a seed, a batch size): it lives in config, run.json records it, and the code holds no second default. Every key at every level is read by code and checked (common/config.check_keys), so a misspelt key is refused. Seeds are fixed. (2026-10-14: audit: a misspelt grid key would have run screen B without shuffled controls; the prepare rules and the Step 1 defaults lived in code)
- A research rule that a run could break (select on tune; confirm once on test with the setting fixed in prereg.md) is a refusal in code, not only a sentence in a document. (2026-10-14: audit: the test part could be run twice, and evaluate fell back to the best setting on test)
- Model names on the command line are keys of config/models.yaml (qwen3-32b), not Hugging Face ids.
- Every run goes through common/runs.py, which writes run.json (see data.md).

## Tests
- Every module has a test file at the mirrored path under tests/. Tests need no GPU: use the tiny random Qwen3 model fixture.
- A refactor must not change outputs: keep a test that rebuilds a real run's summary and compares it byte for byte.
- A test shows the design, not only that the code runs: each decided rule has a test with the plan's worked example, and each reader of model output or of files is tested with NaN, empty values, duplicate rows, a re-run and an upstream run that does not fit. (2026-10-14: audit: letter ties, NaN letter mass, duplicate orders and a label run other than the split's were untested)
