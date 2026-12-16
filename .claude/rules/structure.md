---
paths:
  - "src/**"
  - "scripts/**"
  - "tests/**"
  - "config/**"
  - "core/**"
  - "*/src/**"
  - "*/scripts/**"
  - "*/tests/**"
  - "*/config/**"
---
# Where new things go

## 1. Find the home first
Ask "what is it?", then use this table. If nothing fits, stop and ask the user; never invent a new top-level folder (the four kinds of top-level folder are the core, a method's experiment, the observations log and the cross-method analysis folder: section 6).

| New thing | Home | Example |
|---|---|---|
| Talks to a model (load, generate, read states, hooks, a new backend) | src/elm/llm/ | vLLM generation → llm/vllm.py |
| A question type: how to build it, how to read the answer | src/elm/authorship/questions/<type>.py | 2-option MC → questions/mc2.py |
| A way to build wrong MC options | src/elm/authorship/distractors/<method>.py + one registry line | real team of another paper → distractors/other_team.py |
| A metric used by several stages | src/elm/authorship/metrics/ + its README.md | HR2, perfect |
| A metric used by one stage | that stage's code + the "Metrics" table in its README.md | gap margin → stages/gap/ |
| Plumbing that knows nothing about models or the task | src/elm/common/ | read or write a new file format |
| Talks to an outside data service (Semantic Scholar, any API) | src/elm/stages/<stage>/fetch/<service>.py, in the stage that uses the data | coauthors_s2.py → stages/prepare/fetch/ (2026-10-14: the fetchers sat among the wrong-option methods in distractors/) |
| Logic used by one stage only | src/elm/stages/<stage>/ | |
| A new pipeline stage | src/elm/stages/<name>/ + scripts/<name>/ + tests/stages/<name>/ (use the new-stage skill) | |
| A new contrast for CAA's vectors (version 3) | src/elm/stages/vectors/methods/<method>.py + one registry line | the open-answer contrast → methods/open_answer.py |
| A new method's experiment (gen-select, BiPO, ITI) | <name>/ at the repo root, one line in experiments.txt (section 6) | BiPO → bipo/ |
| Code several experiments need (model, scoring, run records, push and backup, statistics) | core/src/shared_core/ (section 6) | the metric panel → shared_core/authorship/metrics/ |
| Comparing several runs of one stage | src/elm/stages/<stage>/compare.py; its output is a run of that stage | |
| A figure | drawn by the stage's figures.py from the run's own csv into that run's figures/ (never inside report.py; shared plumbing in common/plots.py; `scripts/figures.py <run>` redraws; user, 2026-10-22) | the layer curves of an E5 run → stages/analysis/figures.py |
| A command-line entry | scripts/<stage>/<verb>.py | scripts/steer/run.py |
| A test | same path under tests/, named test_<file>.py | |
| One experiment's settings | config/experiments/<stage>_<what>.yaml | config/experiments/steer_first_look.yaml |
| A model | one entry in config/models.yaml | |
| A prompt text | config/prompts/, one file per question type | |
| Results | written by code only: CAA's under data/, an experiment's under <name>/data/runs/ (see data.md) | |

## 2. File or folder?
- Same job as an existing file → add it to that file. A new job → a new file.
- Split by job, never by date or by person.
- A folder that holds two different kinds of things gets one sub-folder per kind.
- Soft limits (the architecture test prints a warning): a file over 300 lines, a folder over 10 files. Look, and split if it mixes jobs.
- Hard limit (the test fails): a file over 1000 lines, unless it is listed with a reason in tests/test_architecture.py.

## 3. Stage folder layout
Every src/elm/stages/<stage>/ has README.md, pipeline.py and results.py; report.py when it writes tables or figures; compare.py when it compares runs; other files only for its own logic.

## 4. Names
- lower_case_with_underscores and says what it does: contrast.py, not utils2.py. No step numbers.
- Never utils.py, helpers.py, misc.py, common2.py.

## 5. When you add a folder
- Give it a one-line purpose: the docstring of its __init__.py (code) or a README.md (other folders).
- Add it to the folder map in README.md and add the matching tests/ folder.
- A new top-level folder under src/elm/ needs the user's approval and an entry in the architecture test's allow-list.

## 6. The core and the method experiments (folders at the root)
- src/elm is version 3 (CAA) and stays as it is: no new method's code goes there, no experiment imports it, and its push and backup serve the root's data/ only. (2026-10-27/28: user)
- core/ (package shared_core) is the one-time copy of src/elm's core that every experiment uses: model loading and generation, the scoring (the vendored splitter and matcher, the metric panel, names), the question types, the letter readout, the prompts, the run records, the push and the Hugging Face backup of an experiment's data/, the random control directions and the paired author-block tests; the last two so that every method's test uses the same 20 random directions and the same interval method as CAA's test. Layout: README.md (what was copied from which elm file, what was left out, the copy check), pyproject.toml, config/ (base.yaml, models.yaml, prompts/), src/shared_core/ (common/, llm/, authorship/, vendor/, stats/; every folder an __init__.py with its purpose), scripts/ (push_results.py, backup.py, fetch.py: what the shared launcher calls), tests/ (CAA's tests of the copied modules, copied, mirroring src/shared_core), data/inputs/. It imports nothing from elm or an experiment. (2026-10-27/28: user)
- Every new method's experiment is one folder at the root, <name>/ (lower_case, also its package's name), laid out by step like src/elm: README.md; pyproject.toml; docs/designdoc.md (its design and change log); src/<name>/ holding only __init__.py, one sub-folder per step, each with __init__.py, README.md, pipeline.py, results.py (section 3), and, when steps share code, common/ (next line); scripts/<step>/<verb>.py; tests/<step>/test_<file>.py mirroring src, and tests/conftest.py, which checks that `import <name>` comes from <name>/src/<name>/ (from the repo root an uninstalled package would be the folder itself, an empty namespace package); config/experiments/<step>_<what>.yaml; jobs/ (its job specs); data/inputs/ and data/runs/ (data.md). Nothing else, no flat pile of files; the limits of section 2 apply. Example: gen_select/src/gen_select/select/pipeline.py, scripts/select/run.py, tests/select/test_pipeline.py, config/experiments/select_small.yaml. Checked by tests/test_experiments.py. (2026-10-28: user)
- Code several steps of one experiment share goes one level up, into <name>/src/<name>/common/ (a package with an __init__.py docstring; no README.md, pipeline.py or results.py, no scripts/common/ or common_*.yaml; tests in tests/common/); the experiment's steps import it; it imports only shared_core and its own experiment, and the size limits apply. Wrong: answer_run.py copied into greedy/, sample/ and choose/, or the steps merged into one answer/ step. Right: gen_select/src/gen_select/common/answer_run.py (the run folder, the shard merge wrapper), used by greedy/, sample/ and choose/. (2026-10-28: user; example updated 2026-11-13, user: batches.py moved into core, the example's file was gone)
- observations/ at the root: Markdown only, objective observations from runs (what the data showed, with run paths; not conclusions), one file per category; see observations/README.md. It is neither the core nor an experiment and is not listed in experiments.txt. (2026-11-01: user)
- analysis/ at the root, the fourth kind: cross-method data analysis, one sub-folder per analysis (src/analysis/<analysis>/, laid out and registered in experiments.txt like an experiment, so tests/test_experiments.py checks it), not a method. It reads CAA's data through copies in analysis/data/inputs/ (manifest.csv: source and sha256) and an experiment's run through that experiment's results.py loader inside analysis.common.experiment.reading(<folder>); it imports shared_core, itself and the experiments' results modules only; its runs go to analysis/data/runs/<analysis>/ and their small csv tables stay in git. New code one analysis needs lives in its sub-folder. (2026-11-04: user, "make an analysis folder at the top level and say it is for cross-method data analysis")
- experimental/ at the root, the fifth kind: exploratory method studies before a method is fixed, one sub-folder per study (src/experimental/<study>/, scripts/<study>/, data/runs/<study>/; each study has a README.md: its question, inputs, how to run, its runs, its state), registered in experiments.txt so the shared launcher, core's push and the Hugging Face backup serve it. Exempt from the by-step layout: no README.md / pipeline.py / results.py per step, no fixed script or experiment-file names, no mirrored test files, no docs/designdoc.md, and its code goes to code-review only when a study graduates. Kept: it imports shared_core and itself only; copied inputs lie in data/inputs/ with manifest.csv (build and tune rows only, never test rows); every run is made through shared_core.common.runs (run.json) and never edited; a number is quoted only from such a run, never from a scratch script; GPU jobs go through gpu-jobs after the user's yes; run data goes to Hugging Face; each writer works in its own worktree and commits its own paths. Codex may write code here (outside docs/discussions/codex/, only here). A study that becomes a method moves into its own experiment folder with the full layout and a review. tests/test_experiments.py (EXPERIMENTAL) is the check. (2026-11-13: user, "in this repo, but ... not bound by the whole framework's tests", "there may be more experimental ones in the future")
- A new experiment folder gets its line in experiments.txt (the one registry: "<name> <reason>", read by tests/test_experiments.py, scripts/cluster/env.sh and shared_core) in the commit that creates it, after the user's yes. Wrong: bipo/ created first, its line added later. Right: "bipo/: OK?", then the folder and its line in one commit. (2026-10-28: user)
- New code that one experiment needs (gen-select's sampling, its n-option question) lives in that experiment's folder; it moves into core/ only when a second experiment needs it, in the commit that makes the second one use it, and src/elm's original stays as it was. Wrong: generate_sampled written into core/ for gen-select alone. Right: gen_select/src/gen_select/<step>/ holds it; core/ gets it when bipo also samples. (2026-10-28: user)
- An experiment imports shared_core and itself only; src/elm, scripts/ and tests/ import neither shared_core nor an experiment; the shared launcher (scripts/cluster/) calls core/scripts/*.py as commands and never imports them. (2026-10-28: user)
