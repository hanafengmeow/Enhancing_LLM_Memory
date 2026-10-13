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
- Names of modes, files and columns are defined once, in the module that owns them.
- Variants (question types, distractors, vector methods) are one file each plus one registry line. Adding a variant never edits the others.
- Change a variant's behaviour with an option inside its file (bipo.py, negative = own_answer | one_swap), not with a copy (no bipo2.py).

## Settings and runs
- Settings come from config/ (base.yaml, models.yaml, experiments/*.yaml), never hard-coded. Seeds are fixed.
- Model names on the command line are keys of config/models.yaml (qwen3-32b), not Hugging Face ids.
- Every run goes through common/runs.py, which writes run.json (see data.md).

## Tests
- Every module has a test file at the mirrored path under tests/. Tests need no GPU: use the tiny random Qwen3 model fixture.
- A refactor must not change outputs: keep a test that rebuilds a real run's summary and compares it byte for byte.
