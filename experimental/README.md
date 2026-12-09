# experimental: exploratory method studies

Studies for a method that is not fixed yet: making the frozen model name long-tail facts it cannot recall, tested on
paper authorship. One sub-folder per study. Written by Claude (session method-v4) and Codex. The rule that sets what is
asked of this folder and what is not: `.claude/rules/structure.md` section 6 (the `experimental/` line).

## What holds here

| Kept | Not asked |
|---|---|
| imports `shared_core` and `experimental` only | a README.md / pipeline.py / results.py per step |
| inputs are copies in `data/inputs/`, listed in `manifest.csv` with source and sha256; build and tune rows only, never test rows | fixed script and experiment-file names |
| every run goes through `shared_core.common.runs` (run.json), is written once and never edited | a mirrored test file per module |
| a number is quoted only from such a run, never from a scratch script | docs/designdoc.md |
| GPU jobs go on the shared list through the gpu-jobs session | a code review before each change (a study is reviewed when it graduates) |
| run data goes to Hugging Face (`core/scripts/backup.py --experiment experimental`) | |
| each writer in its own worktree, committing its own paths | |

A test placed under `tests/` runs with the whole repository's tests, so it must pass.

## Layout

    src/experimental/<study>/     the study's code and its README.md (question, inputs, how to run, runs, state)
    scripts/<study>/              its commands
    config/<study>.yaml           its settings (recorded in run.json)
    data/inputs/<study>/          its copied inputs (data/inputs/manifest.csv lists them)
    data/runs/<study>/<run id>/   its runs

## Studies

| Study | Question | State |
|---|---|---|
| [reverse_score](src/experimental/reverse_score/README.md) | Does the reverse likelihood of a known title, given a candidate author list, carry evidence specific to that title? | run on 2026-11-13: reverse and forward passes and their read (observations/selection.md, reverse-and-forward-title-specific-known-tune) |
| [first_step](src/experimental/first_step/README.md) | When an intervention rescues an answer, does it change the answer's first name (the early-commitment hypothesis, prediction 1)? Stored outputs only. | code complete and tested (2026-11-17); CPU run next |
| [conditioned](src/experimental/conditioned/README.md) | Does a push computed from the question's own state return more true answers than one trained constant push (same objective, block, positions, cap)? | code complete and tested on a tiny model (2026-11-17); two trainings, then generation and read |
| [routes](src/experimental/routes/README.md) | Do answer-free routes (forced answer starts, self-generated cues) reach true answers that ordinary sampling misses on cold facts, and can the model's own choice pick them out? | code complete and tested on a tiny model (2026-11-17); smoke and full run next |
| [name_state](src/experimental/name_state/README.md) | After the model has written a name, does its hidden state there tell a true author from a made-up one, also for rarely cited papers? | run on 2026-11-13: the state pass and its read (observations/internals.md, post-name-state-by-citation-band) |
| [candidate_state](src/experimental/candidate_state/README.md) | Among the model's own forced-start candidates, does a probe on the state after each name pick one naming more true authors than its log p or its own choice? | run on 2026-12-09: the state pass and its read (src/experimental/candidate_state/README.md, Runs) |

## Code changed after the runs

- 2026-11-30 (Gemini audit SC-1; the user: "好，一起改了"): `routes/endpoints.py` (`matched`, used by the routes read, the
  value read, entity voting and the prefix read), `first_step/recurrence.py` (`recovered`) and
  `scripts/conditioned/read.py` (`score`) kept the matched true authors as a set of author strings, so a true list that
  holds the same string twice (8 of split v3's 1,833 tune papers: 3 known, 5 unknown) counted both copies as one when an
  answer named both. They now keep (true author, copy) pairs from `shared_core.authorship.metrics.panel.copies`. No run
  was read again (the user: "先不用重做任何统计类的 单纯把代码改了"): the stored runs of these studies hold the old count,
  and whether any of their numbers moves is not known.

## Install and test

    .venv/bin/python -m pip install -e core --no-deps
    .venv/bin/python -m pip install -e experimental --no-deps
    .venv/bin/python -m pytest -q experimental/tests
