# core-builder: what it made and is doing

## Made
- 86748cd (2026-10-28): core/ (package shared_core), experiments.txt, tests/test_experiments.py,
  docs/runs/core_copy_check.py, the rule texts (structure.md 6, code.md, data.md, docs.md, README.md, CLAUDE.md,
  pyproject.toml, .gitignore `*/data/cache/`), HANDOFF.md. The hand-over's change list, item by item:

| Hand-over item | State |
|---|---|
| s.4 core/ file list | 86748cd (docstrings and two messages corrected beyond the build: commit message) |
| s.5 CAA's tests copied, 53 adapted | 86748cd; test_files back on the experiment folders in 4826cc1 |
| s.6 generate_sampled, mc_n | not here: gen-select's own folder until a second experiment needs them (user, 2026-10-28) |
| s.7 experiments.txt | 86748cd |
| s.8 tests/test_experiments.py | 86748cd (plus: the manifest file closed; `tests` refused for core and experiments) |
| s.9 rule texts | 86748cd; the two ASK edits in 4826cc1 (user's yes, 2026-10-28) |
| s.10 core/README.md, docs/runs/core_copy_check.py | 86748cd |
| s.11 scripts/cluster | gpu-jobs', not here |
| s.12 checks | see below |

## Checks
- Full pytest at 4826cc1 (main checkout): 1,414 passed, 1 skipped (test_runs.py's per-experiment empty-folder check:
  no experiment registered yet), 0 failed. The architecture test prints no ArchitectureWarning (its 14 warnings are
  matplotlib's pyparsing deprecations, as before).
- Copy check: equal to copy_check_result.json (one key renamed in the record script, values the same).
- Layout scenarios: the 36 of scenarios4.sh equal its result file; an added 37th (a core test importing the root
  tests package) fails as meant.
- Targeted mutations (scratch copy): is_results, the sync's other-folder branch, code_paths' data exclusions, the
  registry's comment stripping, the shared claim file, unpack's member check: each makes its test fail.
- pyflakes core/: only the two inherited lines (publish.py's re-export of `unfinished`, vendor matcher.py:88).

- 4826cc1: the ASK edits (.gitignore `*/data/**/.*.tmp`; CLAUDE.md core's vendor folder and the rules-table paths);
  revert check: with 86748cd's .gitignore the experiment's .tmp is not ignored, so test_files fails there.
- 3265cb6: generation.decode_rows (the greedy decoding tail, public for gen-select's sampling; user, 2026-10-28);
  greedy unchanged (tests; one-off 144/144 equal to elm); full pytest 1,437 passed, 0 skipped, 0 failed; sent to code-review.

## Open
- Noticed, not changed (the spec's wording): staging.is_results counts any `<x>/data/...` path as results, e.g.
  `docs/data/...` (no such folder exists today).
- 27edbd7, 04add3b, and the questions docstring: structure.md 6 (experiment-only code stays in its folder; the core
  row's example is the metric panel), per the user's correction of 2026-10-28.
- Review of fa7bad2..e3d61e5 (2026-10-28): no P0-P2; the P3 findings C1, C2, C5, C2-1, C2-2, C3-02, C3-04, C3-05 fixed
  in fa9ac6b (full pytest on that tree 1,434 passed, 0 skipped, 0 failed; revert checks in its message); sent for
  re-verification. Not mine yet: C4 (a .gitignore line for core/tests' .tmp_ folders) and two questions, with the user.
- Waiting for the user (2026-10-28, decisions.md a033e49): GPU run data go to Hugging Face, never into git; core's
  push_results.py and backup.py still commit experiment run folders; gpu-jobs proposes the new path, no code change
  before the user's choice.
- 2026-12-16, Mistral Small 3.2 24B (for method-v4): per-model loading rules and a chat template in core (dcd548d9;
  review fixes 316884af); a rule model's tokenizer read from its cached snapshot so tekken.json is found offline
  (45285016; Explorer smoke hq 649 had failed); the template checked against mistral_common on 203 papers in seven
  forms and on the choose step's 480 questions, 0 differing ids (docs/runs/mistral_template_check.py, cfb0437b);
  run.json's gpu field names every card (e7a0d886). All cleared by code-review.
