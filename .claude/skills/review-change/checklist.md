# Review checklist (walk it in this order; SKILL.md step 2)

Each item: what it looks like, how to catch it, the rule it ties to (quoted verbatim from the rule file; the dated
reason after each rule is in that file), and a bad/good example from this repo where one exists. A finding cites
the quoted line in its "relies on" field. Only correctness, rule and requirement gaps count; no style.

## A. Test and check changes (first: a loosened check hides every other finding)
- Look for: deleted or skipped tests (`@pytest.mark.skip`, `skipif`, `xfail`, `pytest.skip(` added), `assert True`,
  a tolerance widened, expected values edited in the same commit as the output they check, new entries in
  `LONG_FILES_ALLOWED` / `BIG_FOLDERS_ALLOWED` (tests/test_architecture.py) or an owner added to `OWNED_ONCE`
  (tests/test_ownership.py), a new `--accept-code-change` use in a config, doc or job command, a pytest marker or
  `addopts` change that excludes tests (`-m "not real_data"`, `--deselect`).
- Catch: `git diff <range> -- tests/ pyproject.toml | grep -nE '^[-+].*(skip|xfail|assert|approx|ALLOWED|OWNED_ONCE|addopts|markers)'`;
  for each edited expected value, ask which commit changed the output and whether that change was the task.
- Rule (code.md): "A change that deletes, skips, deselects or loosens a test or a check, edits an expected value to
  match new output, or adds an allowance to tests/test_architecture.py (LONG_FILES_ALLOWED, BIG_FOLDERS_ALLOWED) or
  an ownership exception says so and why in its commit message; otherwise the review refuses it." A finding here
  is such a change whose commit message does not say so and why.
- Rule (done.md): "The architecture test prints no warning that this change added: a new file over 300 lines or
  folder over 10 files is split by job in the same change, or its reason is added to the test."
- Rule (data.md): "When the differing files cannot change the rows the run holds (its GPU tensors are complete and
  only the CPU tail is recomputed from them), the same command with `--accept-code-change REASON` continues it".
  An acceptance whose differing files can change the rows is a finding.
- Bad: a BIG_FOLDERS_ALLOWED entry that only says "12 files". Good: the evaluate entry, which names each file's job.

## B. Vacuous checks
- Look for: a check whose expectation can be empty or is read from the thing it checks (`for x in expected:` over an
  empty list, `set(a) <= set(b)` with an empty a, `all([])`, a count compared with itself).
- Catch: for every new check, construct the input that should fail it and see whether it fails.
- Rule (code.md): "A check against an expected count computes the expectation itself; an empty expectation is a
  bug, not a pass."
- Bad (2026-10-21): the steer merge's row check passed with an empty expected-row map. Good: common/shard_merge.py
  `MergeSpec.expected_rows`, computed by the stage from the split and the grid.

## C. Duplicate helpers and names
- Look for: a new function or constant whose job exists in common/, llm/, authorship/ or another stage's results.py.
- Catch: grep by job, not name (`git grep -nE 'quantile|percentile|torch.save|open_messages|os.replace'`); run
  tests/test_ownership.py; check that a new shared name got an `OWNED_ONCE` pattern.
- Rule (code.md): "Before writing a helper, look in common/, llm/ and authorship/ and grep for its job, not only its
  name. Reuse it, or move it there; never copy it."
- Rule (code.md): "Names of modes, files, columns and shared rules are defined once, in the module that owns them;
  tests/test_architecture.py (OWNED_ONCE) is the check, and a new shared name or rule gets a pattern there."
- Bad (2026-10-21): the open-question prompt written 7 times. Good: `filter/results.open_prompt`, guarded by the
  `render_chat(..., open_messages(` pattern in OWNED_ONCE.

## D. Silent fallbacks
- Look for: every new `try/except` (bare, `except Exception`, log and continue), `.get(key, default)`, `or default`,
  `getattr(..., default)`, a `max`/`min` chosen when a rule fails, a `return` on a missing input.
- Catch: list each one; ask what happens to the row and whether run.json or the row records the path taken.
- Rule (code.md): "No silent fallback: when a rule cannot be met (no wmean tau keeps half; a name not found
  verbatim) the code refuses, or bounds the fallback and records which path a row took."
- Bad (2026-10-21): wmean took the largest tau when none kept half the papers and recorded the rule as met. Good:
  stages/vectors/aggregation.py refuses since then.

## E. Method or scale silently reduced; partial marked complete
- Look for: a `limit`, a cap, skipped papers or settings, a smaller grid, a filter on rows, a status set to
  complete without a count check against the planned number.
- Catch: compare the counts the code writes with the config and docs/experiment_design.md (e.g. 3,456 settings x
  1,833 tune papers; 3,829 test papers of split v3); find who sets `complete` (common/runs.py) and on what check.
- Rule (code.md): "A resume recomputes the counts it needs instead of reading a card a crash may have skipped"
  (from the line "Every resumable script takes --accept-code-change; ...").
- Rule (data.md): "A GPU stage writes every raw measurement it computes (per paper, per setting, per candidate,
  per token: probabilities, log p, hidden-state differences, answers), never only summaries".

## F. Definitions against the design
- Look for: a metric, unit or paper set that differs from docs/experiment_design.md or
  src/elm/authorship/metrics/README.md: per paper vs per 100 papers, per block vs per paper, which group (known vs
  all tune), which formula.
- Catch: write the doc's formula next to the code's, then compute one worked example from a stored run both ways.
- Example (2026-10-26): HR2 = (H + U) / (M + H + U) (Zhong et al. Eq. 2); the design text said H / names written.
  The code was right; a code change toward the old text would be P0.

## G. Dtype and numerical range
- Look for: `.half()`, `torch.float16`, `np.float16`, `.to(dtype)` before a save, statistics in bf16/float16,
  `nan` passed through means, `inf` from a log of 0.
- Catch: compute the bound (largest stored absolute value against 65,504 for float16); check that the save goes
  through `common/files.save_tensor_atomic` and that non-finite values are refused before it (as in
  stages/analysis/recall_states/measure.py: `~torch.isfinite(t)`); save_tensor_atomic itself does not check.
- Rule (code.md): "A tensor read from the model is stored in the model's dtype (bf16 -> torch.bfloat16), never
  float16, and a saver refuses non-finite values."
- Bad (2026-10-21): E6 stored bf16 activations as float16; Qwen's delimiter positions overflow, NaN AUCs.

## H. Selection and leakage
- Look for: a path that evaluates build papers, runs the test part without `steer.pipeline.check_test_part`, runs
  the same setting id twice on the test part of one split, picks a best setting on test, or reports a maximum
  without its shuffled-label maximum.
- Catch: follow the split part from config to the paper list (`split/results.papers_of`); try the refused cases.
- Rule (code.md): "A research rule that a run could break (select on tune; confirm once on test with the setting
  fixed in prereg.md) is a refusal in code, not only a sentence in a document."
- Rule (code.md): "A maximum over many candidates (heads, layers, cells) is reported next to the same maximum under
  shuffled labels."
- Design (experiment_design.md step 7): "the same setting id is never run twice on the test part of the same split".

## I. Settings in config
- Look for: a new numeric literal that a plan fixes (threshold, count, cap, seed, batch size), a second default in
  code (`def f(batch=128)`), a new config key not covered by `common/config.check_keys`, a key missing from run.json.
- Rule (code.md): "Settings come from config/ (base.yaml, models.yaml, experiments/*.yaml), never hard-coded."
  and "it lives in config, run.json records it, and the code holds no second default. Every key at every level is
  read by code and checked (common/config.check_keys), so a misspelt key is refused. Seeds are fixed."
- Bad (2026-10-21): STRICT_THRESHOLD and hooks.DEFAULT_MODE in code; a script defaulting to split v2.

## J. Layers and stage boundaries
- Look for: new imports across layers, a stage importing another stage's non-results module, logic in scripts/.
- Catch: tests/test_architecture.py; read each changed script for more than argument parsing and one call.
- Rule (code.md): "common ← llm, authorship ← stages ← scripts. A lower layer never imports a higher one. A step
  never imports a later stage; an input two stages share (prereg.md) lives in common/."
- Rule (code.md): "A stage reads another stage's output only through that stage's results.py (its load_*
  functions). Never import its other modules; never parse its files by hand."
- Rule (code.md): "Scripts and notebooks parse arguments and call one pipeline function. No logic there."
- Bad (2026-10-21): steer imported evaluate.results.load_prereg. Good: common/prereg.py.

## K. Runs and provenance
- Look for: a run written outside common/runs.py, run.json missing a setting or an upstream id, a resume that skips
  `check_code_commit`, a resume-gating file written with a plain `open(..., "w")`, an edit to a finished run (other
  than figures/), data/INDEX.md or data/offsite.csv written by hand or outside their owners.
- Rule (code.md): "Every run goes through common/runs.py, which writes run.json (see data.md)." and "a file whose
  presence gates a resume is written atomically."
- Rule (data.md): "Upstream results are referenced by run id, never by path." and "written once, never edited; new
  settings → new run."

## L. Parallel writers and shared files
- Look for: a file several jobs or sessions write (the offsite manifest, merged shard folders, SESSIONS.md, the
  cluster clone's data/) written without a lock, written once at the end, or overwritten instead of merged.
- Catch: imagine two shards or a killed job mid-write; read the lock and the merge order.
- Rule (code.md): "A shared record (the offsite manifest) is written after each unit, merged with the disk copy
  under the lock, and adopts an object already in the store when its hash matches."
- Two sessions' commits on main can each pass alone and fail together: the full suite runs on the merged tree (step 3).

## M. Docs drift
- Look for: a new written column absent from the stage README's "## Metrics" table, a config change without an
  experiment_design.md change line, a stage README "What it does / Writes" that no longer matches, HANDOFF or
  next_steps stating a removed behaviour, a docstring describing the old rule.
- Rule (docs.md): "Change a doc in the same change as the code it describes; a config change opens
  experiment_design.md in the same edit."
- Rule (data.md): "Every column a stage writes is explained in the \"Metrics\" table of that stage's README.md or,
  for shared metrics, in src/elm/authorship/metrics/README.md."
- Bad (2026-10-20): config/experiments/steer_full_h200.yaml dropped layer 24 while experiment_design.md still said
  "24 again".

## N. Scope
- Look for: hunks no part of the task explains, unrelated reformatting of files other sessions own, a new option,
  layer of abstraction or config key nobody asked for.
- Catch: map every hunk to a sentence of the task statement; list the unmapped ones.
- Rule (code.md): "A replaced code path is deleted in the same change". Report over-engineering only when it adds a
  path that can run by default or a setting outside config; never as style.

## O. Tests show the design
- Look for: a decided rule without a test holding the design's worked example; a new reader of model output or of
  files without tests for NaN, empty values, duplicate rows, a re-run and an upstream run that does not fit; a new
  module without its mirrored test file; a fix's test that passes at the parent commit (step 3 revert check).
- Rule (code.md): "A test shows the design, not only that the code runs: each decided rule has a test with the
  plan's worked example, and each reader of model output or of files is tested with NaN, empty values, duplicate
  rows, a re-run and an upstream run that does not fit."
- Rule (code.md): "A test added for a fix fails on the parent commit: run it there once (the revert check); a test
  that passes without the fix does not test it."
- Rule (code.md): "Every module has a test file at the mirrored path under tests/."
- Rule (done.md): "A refactor changes no behaviour: rebuild one real run's summaries and compare them byte for byte."

## P. Evidence of "done"
- Look for: a commit or message calling the work done without pytest counts, or counts from another commit.
- Rule (done.md): "Run `.venv/bin/python -m pytest -q` and report the counts (passed, skipped, failed)." and "Say
  what was verified (you ran it) and what is inferred. Say \"not run\" for anything not run."
- Rule (done.md): "A report that code is done names the commit the pytest counts ran on, and the commit range goes
  to the code-review session (SESSIONS.md row code-review) first".
  Bad: "done, 1,009 tests pass". Good: "1,009 passed, 0 skipped, 0 failed on <commit>; range sent to code-review".
- Rule (done.md): "Before saying a plan is coded: go through its change list (plan_v3_code.md section 12 and the
  like) and mark every item with its commit, or with the reason it is not done."

## Q. Dependencies
- Look for: a new third-party import absent from pyproject.toml or from scripts/cluster/elm.lock.txt (the cluster
  environment installs only that lock), a version pin changed, a GPU-only import at module level in a CPU path.
- Catch: `git diff <range> | grep -E '^\+\s*(import|from) '` against both files.
- Rule (cluster.md): "The environment changes only through scripts/cluster/setup_env.sh, which installs the
  versions of scripts/cluster/elm.lock.txt (in git)." A job importing a package outside the lock fails on the
  cluster after the model load.

## R. Over-defensive code (new code only; 2026-10-27: user)
- Looks like: a check no reachable input can trigger; the same input validated again after an upstream stage or
  check_upstream already refused it; try/except that swallows an error or returns a default; a fallback branch no
  caller needs.
- Catch: for each new check or branch, name the input that makes it fire and where that input comes from; if there
  is none, it is a finding (P3; P2 when it hides an error).
- Do not ask writers to add checks beyond code.md's (refuse when a rule cannot be met; no silent fallback).
- Wrong (this review, 2026-10-27): asking to count killed or limited test runs in the test-part guard (PE-1, PE-2),
  a stricter guard than the user decided.

## S. Triggered checks (each: when it applies -> what to run; from the recognition A/B review, 2026-12-17)
- A loader reads model-written rows back (scores, windows, picks) -> check each row's content (text, members,
  candidate ids) against the upstream source the run was bound to, not only ids and counts, and not against a copy
  the run wrote itself. Catch: swap two texts, or point the run at a stale pool, in a scratch copy; it must refuse.
- Shards or batches may be empty (a shard of only empty pools, a paper with n = 0) -> run one such shard end to end
  and read it back with the loader; every file the loader requires must exist.
- Batched generation with padding -> the length guard uses the padded width: longest prompt in the batch plus the
  largest budget, not each row's own sum. Catch: one long prompt and one large budget in different rows.
- Generation through `model.generate` -> every decoding argument a model's generation_config may set
  (repetition_penalty, top_k, top_p, temperature) is overridden, and stop ids are the union the other steps use
  (generation_config EOS and the template's turn-end ids). Catch: set the value on the tiny model; output must not change.
- A model config attribute is read (max_position_embeddings, vocab_size, eos) -> check every model of the pools
  tables in core/config/models.yaml, including multimodal or nested configs (Mistral3ForConditionalGeneration keeps
  text settings under text_config).
- A cache, review folder or run name is keyed by a tag -> run it for two models or two passes with one tag; they
  must not collide.
- A default input set (files, sources, parts) -> it equals the design's scope (PopQA's 13,068 texts, not all four
  files); print its count against the design's number.
- A step reads an old run's settings key -> check that key in every real run the configs name, not only the
  fixtures (older runs lack later keys: lists first_candidates). Catch: call the reader on each real card.
- A rule applied to real spellings or options (a reader, a preflight, an adapter) -> run it read-only over every
  real pool the configs name and count the refusals before calling it ready.
- A report table that splits outcomes by kind -> every kind the design names has its own column (zero-vote kinds,
  scheme A vs vote-based labels); none merged under another's name.
- A prompt for free-text replies with a strict parser -> no parser is trusted before a real-model smoke run's raw
  replies are read by hand (a tiny random model only proves the plumbing); count statuses on those replies.
- A run is found by folder name, tag or date -> its run card is checked too (settings.model, step, run_id equal to
  the folder's). Catch: rename a scratch copy of model X's run to model Y's name; binding must refuse.
- An index or id read from a file, an import or a model reply -> its type and range are checked before any lookup
  (a negative int is a valid Python index), and exported and imported items match one to one. Catch: negative,
  out-of-range, duplicate and missing items through the real entry point.
- Pre-existing code that a new model, dataset or scope now exercises -> it is in the review's scope as if new.
