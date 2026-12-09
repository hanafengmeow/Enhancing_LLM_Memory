# code-review: what was made, what is in progress

## Made
| Date | What | Where | State |
|---|---|---|---|
| 2026-10-27 | the session's row, its notes and this track | SESSIONS.md; docs/sessions/code-review/notes.md, track.md | written |
| 2026-10-27 | the review procedure and checklist | .claude/skills/review-change/ | written |
| 2026-10-27 | new rules for the writing sessions (from the failure modes of AI-written code) | .claude/rules/code.md, .claude/rules/done.md | written |
| 2026-10-27 | the topic doc: the decided process, 14 failure modes of AI-written code, the sources read on 2026-10-26 | docs/discussions/code_review/README.md (row in docs/discussions/README.md) | written |

## Coverage
- Reviewed: 7bc4cb0..329a8d3 (first review, 2026-10-27; code at 135e577; full pytest at 135e577: 1,044 passed,
  0 skipped, 0 failed, 1 new architecture warning) and the session ranges listed below.

### Not yet reviewed (code commits on main)
Code commits (src/, scripts/, tests/, config/, core/, gen_select/, pyproject.toml, experiments.txt) on origin/main
after 329a8d3 that are in no reviewed range of this track (checked at 947497c, 2026-10-28):

| Commit | Session | Subject |
|---|---|---|
| b807f69 | gpu-jobs (stand-in; code-review's P3 on 173c060) | cluster tests' stand-in python: the venv's editable paths taken out (elm from the clone, no shared_core) |
| 17861d2 | results-present (R8) | vector_states.quantiles docstring names the case compared; in no range, but re-verified 2026-10-27 (R8 above) |

## Findings of the first review
Priorities as defined in .claude/skills/review-change/SKILL.md (no P0 found); ids are the review's own.

| Id | Priority | Where | Introduced by | Sent to | State |
|---|---|---|---|---|---|
| PE-3 | P1 | steer/pipeline.py:137-147 + settings.py:172-182: the test-part guard checks grid.settings before expansion; from_run + positions/signs runs another or a second real setting on test | 6e027de (expansion cea8cc7) | caa-next (coordinator, 2026-10-27) | open, reframed: executed settings must equal the named ones; caa-next told 2026-10-27 |
| AC-1 | P1 | steer/results.py:63-69, evaluate/tables.py:212-218, evaluate/stats.py:176, analysis/steer_tables.py:76-87: ranks and helped/hurt reversed for lower-is-better metrics (hr2, h, u); in finished tables of the CAA test evaluate run and E5 look 13; no reported result uses them | dc84ff6 (evaluate), f93a444 (E5 hr2) | caa-next (coordinator, 2026-10-27) | sent 2026-10-27, open |
| CL-1 | P1 | scripts/cluster/elm.lock.txt, setup_env.sh:39: no matplotlib, so analysis and evaluate jobs on the cluster fail at import | 23ef562, 76ff3a8 | caa-next (coordinator, 2026-10-27): the lock-file line only | open; the cluster environment rebuild is the user's call |
| PE-1 | P2 | steer/pipeline.py:120-121: a test run with any limit is never counted | cea8cc7 (pre-existing) | caa-next | withdrawn 2026-10-27 (user kept the rule; only stricter than decided) |
| AC-2 | P2 | evaluate/figures.py:66-74: figure names lack the run; two runs sharing a setting id overwrite each other | 76ff3a8 | results-present (coordinator, 2026-10-27; was caa-next) | fixed in 997979c and 78cb4a0 (range 0be2de6..1ba906d, results-present), re-verified 2026-10-27 |
| SE-3 | P2 | evaluate/figures.py:36-38: the controls curve is orange, not grey | 614ab3a | results-present (coordinator, 2026-10-27; was caa-next) | fixed in 997979c and 78cb4a0 (range 0be2de6..1ba906d, results-present), re-verified 2026-10-27 |
| AC-3 | P2 | analysis/steer_partial.py:104-116: a multi-run look checks only the model | 76ff3a8 | results-present | fixed in 974c10c (range 21c7f52..936d68e), re-verified 2026-10-27 |
| AC-5 | P2 | analysis/steer_effects.py:31: LEVEL 0.95 hard-coded | 76ff3a8 | results-present | fixed in 974c10c (range 21c7f52..936d68e), re-verified 2026-10-27 |
| AC-6a | P2 | analysis/figures.py:35-38: fonts under 11 pt at the shown size | 8d61d45 | results-present | fixed in 974c10c (range 21c7f52..936d68e), re-verified 2026-10-27 |
| SE-4, SE-6 | P3 | 2 minor findings (the review's report) | various | caa-next (coordinator, 2026-10-27) | open |
| AC-11, AC-6b | P3 | 2 minor findings (the review's report) | various | results-present (coordinator, 2026-10-27; was caa-next) | fixed in 997979c and 78cb4a0 (range 0be2de6..1ba906d, results-present), re-verified 2026-10-27 |
| DOC-1 | P3 | HANDOFF.md:36, docs/experiment_design.md:26: the CAA test's intervals (-0.66 to +1.58, strict -0.22 to +0.70) were an ad hoc paper bootstrap in no run file; tests.csv of evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24 has -0.58 to +1.52 and -0.11 to +0.59 (author blocks) | the 10-23 doc lines | coordinator (was caa-next) | fixed by the coordinator in b986e37, re-verified 2026-10-27 (below); its leftovers fixed in 0be2de6 (coordinator), re-verified |
| SE-1, PE-2, PE-5 | P3 | 3 test-part guard findings (the review's report) | various | caa-next | withdrawn 2026-10-27 (user kept the rule; only stricter than decided) |
| CL-4/AC-9, AC-7, AC-8, AC-10, CL-2, CL-3, CL-5, CL-6, AC-4 | P3 | 9 minor findings (the review's report) | various | results-present | fixed in 974c10c (range 21c7f52..936d68e), re-verified 2026-10-27 |

Pre-existing, noticed, not validated:
- common/files.py:193 save_tensor_atomic does not refuse non-finite values, although code.md says "a saver refuses
  non-finite values" (only recall_states/measure.py checks before saving).
- E4's interval level is hard-coded (analysis/vector_states.py:42).

Not done in this review:
- revert checks of the new tests (not run);
- mutation testing with mutmut (cancelled 2026-10-27, user; re-verification includes targeted manual mutations
  of the changed check instead);
- the live cluster environment (no access);
- byte-for-byte rebuilds of the finished runs.

## Re-verification of 21c7f52..936d68e (2026-10-27)
- results-present's 12 findings (AC-3, AC-5, AC-6a and the 9 P3) are all fixed in 974c10c.
- 936d68e only redraws look 13's figures; a redraw at 936d68e is byte-identical.
- Look 13's two steer runs agree on the 7 compared keys.
- Full pytest at 936d68e in a clean worktree: 1,050 passed, 1 skipped (coauthors.jsonl is not unpacked in a
  worktree), 0 failed; no architecture warning.
- New P3 findings, sent to results-present, all fixed in de25fcb (range cf7df5c..de25fcb), re-verified 2026-10-27:
  - R1: the BIG_FOLDERS_ALLOWED counts are stale for src/elm/stages/analysis (14 files) and tests/stages/analysis (13);
  - R2: the AC-3 test covers 4 of the 7 keys;
  - R3: the AC-8 test is refused by another check;
  - R4: vector_states.quantiles has no test that can fail;
  - R5: the font test checks constants only;
  - R6: plots.stamp labels every git warning as uncommitted changes;
  - R7: the analysis README's hr2 row is ambiguous; line 49 says "95%".

## Re-verification of cf7df5c..de25fcb (2026-10-27)
- All 7 (R1-R7) are fixed in de25fcb.
- Each mutation, re-run, is killed by its test: R2 per key; R3's toy is no longer caught by another refusal; R4 with
  two_sided; R5 with four font mutations; R6 with the always/never mapping.
- Full pytest at de25fcb in a clean worktree: 1,051 passed, 1 skipped (coauthors.jsonl is not unpacked in a
  worktree), 0 failed; no architecture warning.
- The commit message's claim that the R4, R5 and R6 tests fail on the parent is wrong (the session was told): only
  R6's test fails on cf7df5c; the R4 and R5 tests only strengthen the tests and rest on the mutation checks.
- New P3, sent to results-present, open:
  - R8: analysis/vector_states.py:43-45, the docstring "(one of the 48 intervals of the test run changes)" has no
    source (the 48 was the reviewer's scratch comparison, not a run). Fixed in 17861d2, re-verified 2026-10-27:
    docstring only; it names the case in test_vector_states.py (14 papers, seed 3), and two_sided recomputed
    there gives 0.21250000000000313 against 0.21250000000000008; that file and the architecture test: 34 passed.

## Assignment by the coordinator (2026-10-27)
- The coordinator says the 10-22 commits 23ef562, 6e027de and 76ff3a8 were written by the coordinator session itself
  (then titled "Hugging Face backup list and handoff files"), not by caa-next.
- caa-next: PE-3, AC-1, SE-4, SE-6 and CL-1's lock-file line (the cluster environment rebuild is the user's call).
- results-present: AC-2, SE-3, AC-11, AC-6b.
- DOC-1: fixed by the coordinator in b986e37.

## Re-verification of DOC-1 (b986e37, 2026-10-27): fixed
- tests.csv of evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24, rows known / all / baseline, x100: m 0.48, p 0.44,
  CI -0.58 to +1.52 (1,520 author blocks); m_strict 0.26, CI -0.11 to +0.59. HANDOFF.md and the new 2026-10-27 line
  of experiment_design.md quote exactly these.
- The 2026-10-23 line of experiment_design.md keeps its numbers and is marked "Intervals superseded by the
  2026-10-27 line"; HANDOFF.md's two mentions (lines 8 and 36) now agree.
- Left: docs/discussions/literature/report_dynamic_steering.md:198 still quotes "CI -0.66 to +1.58" (citing
  experiment_design.md); docs/discussions/codex/design/2026-10-26_codex_three_research_directions.md:27 too
  (codex/ is written only when the user asks: noted only).
- Not covered by the fix: the "+0.75 above the mean of its 21 controls" and its interval -0.08 to +1.59 are marked
  superseded but get no replacement: tests.csv has no mean-of-controls comparison (only baseline, random-s1..s20,
  shuffled-c1-s1), so no run file holds a number for it.

## Re-verification of 0be2de6..1ba906d (2026-10-27)
- AC-2, SE-3, AC-11 and AC-6b are fixed in 997979c and 78cb4a0: the figure-name collision of two runs sharing a
  setting id, reproduced before the fix, is gone; the targeted mutations are killed by their tests.
- The redraw commits 3bd01aa and 0725c94 touch only the figures/ of the evaluate test run, and a redraw is
  byte-identical; look 13 is unchanged.
- DOC-1's leftovers are fixed in 0be2de6 (coordinator), re-verified.
- Full pytest at 1ba906d in a clean worktree: 1,055 passed, 1 skipped (coauthors.jsonl is not unpacked in a
  worktree), 0 failed; no architecture warning. The merge 1ba906d altered nothing of the range.
- New findings, open:

| Id | Priority | Where | Sent to | State |
|---|---|---|---|---|
| N1 | P2 | evaluate/figures.setting_words labels the push as a share of the hidden-state norm; .claude/rules/figures.md wants the multiple of the natural norm (recoverable from the vectors run's results, natural_norms / typical_norms: 0.154444 / 0.077222 = 2.0) | results-present | fixed in 3d1b65d (range e8a6d99..9fd521d, results-present), re-verified 2026-10-27 |
| N2 | P3 | two paths of setting_words have no test | results-present | fixed in 3d1b65d (range e8a6d99..9fd521d, results-present), re-verified 2026-10-27 |
| N3 | P3 | setting_words: the (-v) branch is unreachable | results-present | fixed in 3d1b65d (range e8a6d99..9fd521d, results-present), re-verified 2026-10-27 |
| N5 | P3 | the figures of two runs have identical titles | results-present | fixed in 3d1b65d (range e8a6d99..9fd521d, results-present), re-verified 2026-10-27 |
| N4 | P3 | docs/experiment_design.md:27: the +0.75 point estimate is the mean of tests.csv's 21 paired differences; only its interval is in no run file | coordinator | fixed in a8ec92b (coordinator), re-verified 2026-10-27 |

## Re-verification of e8a6d99..9fd521d and a8ec92b (2026-10-27)
- N1: setting_words now labels the setting "mean vector, layer 24, 2x natural norm"; the multiple is computed as
  steer computes it (natural / typical norm, exactly 2.0 for the test run), and the share of the hidden-state norm
  is given in the run's figures/README.md.
- N2, N3, N5 fixed in 3d1b65d as well; the targeted mutations of the changed checks are killed by their tests.
- Revert check: on the parent e8a6d99 only the N1 and N5 tests fail; the N2 test is a coverage test (passes on the
  parent). 3d1b65d's message says otherwise; the session corrected it outside git.
- 9fd521d only redraws the evaluate test run's figures; a redraw is byte-identical.
- Full pytest at 9fd521d in a clean worktree: 1,057 passed, 1 skipped (coauthors.jsonl is not unpacked in a
  worktree), 0 failed.
- N4 (a8ec92b, coordinator): the +0.75 recomputed as the mean of the 21 paired statistics of tests.csv (0.0074967
  per paper); the line now says only its interval is in no run file.
- New P3, sent to results-present, open (to fold into its next commit touching evaluate/figures.py):

| Id | Priority | Where | Sent to | State |
|---|---|---|---|---|
| NEW-1 | P3 | evaluate/figures.natural_multiple: the fallback when the vectors run is absent has no test; the README line about it is circular | results-present | fixed in bcca8d5 (range e691097..15a804c, results-present), re-verified 2026-10-27 |
| NEW-2 | P3 | evaluate/figures.natural_multiple re-reads the steer run.json by hand and recomputes steer's natural/typical ratio instead of reusing the steer/results loaders; the method match is untested | results-present | fixed in bcca8d5 (range e691097..15a804c, results-present), re-verified 2026-10-27 |

## Re-verification of e691097..15a804c (2026-10-27)
- NEW-1 and NEW-2 are fixed in bcca8d5. The fix also changed steer/settings.load_directions to use
  vectors/results.relative_norms.
- Relative norms, every alpha and the setting-id lists are bit-identical at e691097 and bcca8d5 for
  steer_full_h200.yaml (2,808 settings), steer_test_full2_knr_L24.yaml (22) and steer_full.yaml (3,456); the CAA
  test run's 22 recorded alphas match. So the H200 run's next --accept-code-change reason can say no setting changed.
- The targeted mutations are killed by their tests; the revert check confirmed.
- 15a804c changes the evaluate test run's figures/README.md only; a redraw is byte-identical.
- Full pytest at 15a804c in a clean worktree: 1,058 passed, 1 skipped (coauthors.jsonl is not unpacked in a
  worktree), 0 failed.
- Noticed, P3, not tracked as open (only if those files are touched again): no OWNED_ONCE pattern for the
  natural/typical ratio; evaluate/README.md:18 does not mention the "multiple not known" line.
  Both done in 03596f5, checked 2026-10-27: FIXED (the pattern matches steer/settings.py:299 at e691097 and the owner
  vectors/results.py:167, nothing else under src/; an added `x = nat[L] / typical[L]` in analysis/steer_effects.py
  fails test_ownership; README:18 now names the line figures.py:139 writes; test_ownership + test_architecture 28
  passed at 03596f5). Limit: the test only forbids copies, it does not require the owner to match, and a copy
  spelled with other names (e.g. `n[L] / t[L]`) passes.
- All results-present findings are closed.

## Review of core/ (core-builder), fa7bad2..e3d61e5 (2026-10-28)
No P0-P2 in the range; a P2 found afterwards (env leak).

| Id | Priority | Where | State |
|---|---|---|---|
| C1 | P3 | run.json paths | fixed in fa9ac6b, re-verified |
| C2 | P3 | the registry re-check's error swallowed | fixed in fa9ac6b, re-verified |
| C5 | P3 | docstrings | fixed in fa9ac6b, re-verified |
| C2-1 | P3 | metrics README | fixed in fa9ac6b, re-verified |
| C2-2 | P3 | cut text | fixed in fa9ac6b, re-verified |
| C3-02 | P3 | core/ optional in the test | fixed in fa9ac6b, re-verified |
| C3-04 | P3 | the src./core. import bypass | fixed in fa9ac6b, re-verified |
| C3-05 | P3 | a message | fixed in fa9ac6b, re-verified |
| N1 | P3 | metrics README: margins | fixed in 1bbeef3 |
| N3 | P3 | comments | fixed in 1bbeef3 |
| race | P3 | test_names_and_sizes: a cross-process race | fixed in 1bbeef3 |
| env leak | P2 | core/tests/conftest.py: a session autouse fixture wrote CORE_* into os.environ; a leaked root made core's push act on the checkout the tests ran from | fixed in a27f8d1; re-verification running |
| 3265cb6 | - | decode_rows: a pure move | verified (optional P3: skip_special_tokens unpinned) |
| C4 | question | .gitignore line `**/tests/**/.tmp_*/` | with the user |
| C3 | question | refuse when CORE_DATA_ROOT and CORE_EXPERIMENT name different experiments | with the user |
| C3-03 | question | check tests/conftest.py in experiment folders | with the user |

## Review of gen_select Step 1 (gen-select), a773a2f..2d1f49d (2026-10-28)
Cleared for the GPU run (2026-10-28).

| Id | Priority | Where | State |
|---|---|---|---|
| G1 | P1 | compress ran before status complete: a stop in the finishing writes made the next resume redraw the whole sampled pass (about 7.6 H200 hours) | fixed in 8905144, verified at 7 stop points |
| G2 | P2 | README lacked the accepted code change | fixed in 8905144 |
| G4, G6 | P3 | minor | fixed |
| G2-01 | P2 | the per-batch seed rule untested (4 mutations survived) | fixed in 9d273a8, mutations killed |
| G2-03, G2-05, G2-06 | P3 | minor | fixed |
| resume (a), (b) | P3 | resume-test gaps | fixed in ce42da6 |
| N2 | P3 | relative experiment path | fixed in 44c8e16 |
| env leak | P2 | gen_select/tests/conftest.py | fixed in 5273e8c, 2d1f49d |
| sharding | - | the sharding decision | recorded in 88a42e2 |
| optional | P3 | no test of a relative experiment path | noted only |
| question | - | test_results.py (layout warning) vs "no filler tests" | with the user |

## Review of the launcher (gpu-jobs): 8f0245b, 125cc4a, d21aaf7, 45b373e, 173c060, e70305a (2026-10-28)
No P0/P1.

| Id | Priority | Where | State |
|---|---|---|---|
| J1 | P2 | sync.sh would fail at import on the cluster env and skip CAA's sync | fixed in 173c060 |
| J2 | P2 | a ./ path gave a silent CAA job | fixed in d21aaf7 |
| J3 | P3 | minor | fixed in d21aaf7 |
| J4 | P3 | minor | fixed in e70305a |
| J5 | P3 | the spec check: cross-line bypass | PARTLY fixed; the bypass open |
| J6 | P3 | minor | fixed |
| J7 | - | the review's finding was WRONG: the post-pull registry re-read refused early; e70305a removed it | gpu-jobs asked to restore it with a test; open |
| tests (a)(b)(c) | P3 | test notes | fixed |
| flaky sync test | - | cause: the core conftest env leak | fixed in 45b373e on the stand-in side |
| stand-in | P3 | the stand-in python resolves shared_core to the main checkout through the venv's editable installs | open |
| test_sync | P3 | lost its order check (d21aaf7) | open |
| question | - | where CAA job specs live (no structure rule) | with the user |

## Review of gen_select after Step 1 (gen-select), 108fac2, 08a1b77, 68a9196, fd4b576, a29f557, 3c89abf (2026-10-28)

**108fac2 + 08a1b77** (per-token log p in the sample step via ChosenTokenLogp): verified correct.
- The draw is unchanged over 120 cases; the teacher-forced match has max error 5.95e-6.
- Memory rises by about 0.16 GB and time by under 0.1%; the estimate of 7.6 H200 h (3 x 8 h) is unchanged.
- The gz file may exceed 95 MB; not_in_git.txt handles it.

| Id | Priority | Where | State |
|---|---|---|---|
| LP-1 | P2 | rounding the log p to 7 digits loses precision (88.9% of values do not round-trip) | fixed in 68a9196 (`_short` writes the shortest float32 round-trip form), re-verified |

- 68a9196 verified: 11,005 values round-trip with 0 mismatches; a tiny pipeline run passed; 3 of 3 mutations killed
  (end_logp always None; back to 7 digits; the processor consuming RNG); gen_select tests 52 passed, test_experiments
  9 passed.

**fd4b576**: reverts a7108fc's data.md sentence (the user withdrew it). Docstring-only change in sampling.py: the AST
is identical to 68a9196's. Verified.

**a29f557** (removes sample_t07_nocut.yaml): no code, config, input or launcher changes compared with fd4b576; no
dangling references (the 2 remaining mentions are designdoc changelog lines); tests 52 passed, 9 skipped, 0 failed.
This is the snapshot of the cluster job: gen-select Step 1 array 11439657 (1x H200, partition gpu, 8 h x chain 3)
plus backup 11439658, submitted by gpu-jobs after code-review's OK and the user's yes on 2026-10-28, logged in
docs/runs/gpu_log.md (9994420).

**3c89abf** (Step 2 "group", CPU): full suite 1,299 passed, 188 skipped, 0 failed; mutations: 7 of 15 killed.
Findings sent to gen-select on 2026-10-28; round 1 (F1-F6) fixed in e8c2a4a and 93e3a66, verified (review A below):

| Id | Priority | Where | State |
|---|---|---|---|
| F1 | P2 | no test for "name order is ignored" (grouping.py:47) | fixed in e8c2a4a/93e3a66, verified |
| F2 | P2 | mean_logp is not pinned by any test; surviving mutations: end_logp dropped; mean over all tokens instead of the mean of per-answer means | fixed in e8c2a4a/93e3a66, verified |
| F4 | P3 | three untested checks in group/pipeline.py: model :63, papers-written :82, per-paper len<k :78. The :78 check is unreachable for pipeline-written runs (append_batches guarantees n_samples rows per paper); it fires only on a hand-edited file (checklist R). The test docstring claims an other-model case that does not exist; the tests share tag "g" | per-paper check deleted; fixed in e8c2a4a/93e3a66, verified |
| F5 | P3 | run.json lacks the merge rule, the tie rule and the samples sha256 that the designdoc promises | fixed in e8c2a4a/93e3a66, verified |
| F6 | P3 | group/README.md has no Columns table | fixed in e8c2a4a/93e3a66, verified |
| F3 | P3 | "same person" in the designdoc and notes = matcher L1-L4, but the code uses shown_key equality. On Step 1 greedy, 20 of 1,193 matches (1.7%) are swapped or biblio rescues; "Sanghyun (Hugh) Kim" and "S. Kim" share a key but the matcher rejects them; the matcher is asymmetric. Recommended: reword the designdoc | decided by the user in round 3: rule A, matcher L1-L4 either way (review E) |
| F7 | P3 (debatable) | the probability aggregation lives in grouping.py, not rankings/probability.py | decided by the user in round 3: moved to probability.py (review E) |
| Q1 | question | shown text of answers cut at 96 tokens (743 of 9,108 greedy answers) | decided in round 3: shown_text (review E) |
| Q2 | question | the rankings key vs "every rule in every run" | decided in round 3 |
| Q3 | question | mean of per-answer means vs one mean over the list's tokens | decided in round 3 |
| Q4 | question | the missing-log-p path, unreachable today | decided in round 3 |

- Validator note: the F4a mechanism is append_batches, not finish_run; finish_run checks the total row count only.

## Further reviews of gen_select and its launcher (2026-10-28)

**A. Step 2 group, round 1** (3c89abf; gen-select): F1-F6 above fixed in e8c2a4a and 93e3a66, verified.

| Id | Priority | Where | State |
|---|---|---|---|
| F1 | P2 | name-order test | fixed, verified |
| F2 | P2 | mean_logp test | fixed, verified |
| F4 | P3 | untested checks; the per-paper check deleted | fixed, verified |
| F5 | P3 | run.json rules + samples sha256 | fixed, verified |
| F6 | P3 | Columns table | fixed, verified |
| F3, F7, Q1-Q4 | - | decided by the user later (round 3, review E) | see E |

**B. Test-config red** (gpu-jobs): 9994420 cited gen_select's yaml in gpu_log, so tests/common/test_config.py was red.
Fixed in 27b9bbb (the regex takes an `<exp>/config/experiments/` prefix; bare names are still checked against CAA),
verified.

**C. Sharding** (b624687; gen-select). Seeds hash (paper, sample), so no shared seeds; sharded tokens differ from
unsharded when batches mix papers (accepted by the user).

| Id | Priority | Where | State |
|---|---|---|---|
| F1 | P2 | merged settings equal an unsharded run's and check_settings was skipped; a merge could write into a running unsharded run's folder (run and verified) | fixed in c9ea5a1, verified |
| F2 | P3 | `--merge-shards 0` started a GPU run | fixed in c9ea5a1 |
| F3 | P3 (R) | dead checks | fixed in c9ea5a1 |
| F4 | P3 | docs | fixed in c9ea5a1 |
| F5 | P3 | rerun compress | fixed in c9ea5a1 |
| dead body | P3 | c9ea5a1 left 36 lines of old body after `return`, plus a `.get` fallback and a test gap | fixed in d509a34, verified (AST of the live path equal) |

**D. shards4 job spec** (gpu-jobs, 9d72d69): no blocking finding. P3: recovery command in the comment, stale
`--run-dir` text, the 8-task gpu-short limit; done in d4b5ce9, verified. Submitted by gpu-jobs with the user's yes,
snapshot d509a34: shards 11450141/42/43/46, merge 11450147, backup 11450149 (logged 0a977f3, verified).

**E. 0a977f3..6dacb2d** (gen-select): the user's F3 (rule A, people.py, matcher L1-L4 either way), Q1 shown_text, F7
(probability.py), row schema (common/rows.py). Old Step 1 runs (a29f557/d509a34) pass the new readers; rows are
byte-identical between versions.

| Id | Priority | Where | State |
|---|---|---|---|
| P3s | P3 | an unreachable sample_index check (R); shown_text branch tests; same_person used only by tests; reader-check tests; README column lists; `.get` in probability.py | fixed in af42d24, verified |
| 4e5b771 | - | the user's rule: reads refuse missing fields only | verified; its test gaps fixed in 684646e, verified |

Our P3-3 was wrong: the counts 4/1,022 and 34/9,108 reproduce with people.assign_people; the 4-paper gap was in
gen-select's scratch script, not people.py.

**F. Minyan converter 684646e..f4e8b21** (gen-select): the output reproduces byte for byte; an independent reader
found 0 mismatches in t07 (51,150 rows) and t10 (455,400 rows).

| Id | Priority | Where | State |
|---|---|---|---|
| P2-1 | P2 | refusal tests passed for the wrong reason (shared tag) | fixed in 16d76c5, verified |
| P3s | P3 | `_compare` could not catch mapping bugs (R); duplicate refusals; the card did not say how the answers were generated; the test hard-coded 2 configs and lacked null-column assertions | fixed in 16d76c5, verified |
| 249225c | - | pushed red (done.md lapse) | fixed in 16d76c5 |

**G. f4e8b21..669ffc8** (gen-select)

| Id | Priority | Where | State |
|---|---|---|---|
| P1-1 | P1 | the t10 samples.jsonl.gz was still tracked although the commit and the reply to the user said it was removed | fixed in 31aa004 (only that path), verified |
| P2-1 | P2 | a missing gitignored upstream gave FileNotFoundError and left an empty group folder | fixed in 399b07f (complete_run_dir before new_run_dir; the message names fetch.py), verified |

- Queued jobs: push_results silently leaves ignored files out; the clone's checked-out .gitignore counts. gpu-jobs
  fast-forwarded the Explorer clone to 669ffc8 at about 19:30 EDT before shard 1 ended.
- Open for the user: the .gitignore scope ("all data files" vs "over 95 MB"); data.md and the offsite docs are not
  updated with the policy.

## Reviews of 2026-12-07 to 2026-12-09
Each range was reviewed by read-only subagents in scratch worktrees; the verdict went to the author through the coordinator.
Full-suite counts are passed / skipped / failed on the head named. "Light" = read-only diff check, no tests run.
The track has a gap from 2026-10-28 to 2026-12-06: those reviews are in the session transcript, not here.

| Range or commit | Session | What | Verdict | Tests |
|---|---|---|---|---|
| 003ea92c | method-v4 | starts_choice evaluate | cleared | full 2448/0 failed |
| aa79db13 | method-v4 | first8 lists/choose/evaluate | cleared | full 2465/0 failed |
| ..1bb68508 | method-v4, gpu-jobs | Qwen2.5-72B, Gemma 4 31B, AICR platform | cleared | full 2477/0 failed |
| 8eb4c8b6 | method-v4 | follow-up | cleared | full 2479/0 failed |
| 0ca9bded, 82443666 | gpu-jobs | data/INDEX.md rebuild keeps not-in-git rows | cleared | full 2480/0 failed |
| 1bb68508..832c6efd | method-v4 | OLMo 3.1 32B: every turn-end token stops and scores an answer | cleared | full 2485/1/0 |
| d345b525 | method-v4 | names question over the forced starts (people step) | cleared, 3 P3 | full 2593/1/0 |
| a284a8e1 | gpu-jobs | HyperQueue on AICR | cleared, 2 P3 (platforms/README fixed 71e1c9b3) | full 2593/1/1 (CRITICAL_NOTES root check, fixed c363d3f1) |
| c76721bc | popqa-port | popqa/ folder: reader, resumable runs, greedy/answer/sample | cleared, 3 P3; side finding: choose readout ignored GREEDY (repetition_penalty) | full 2704/1/1 (same root check) |
| 9c2a8211..d70ea4ba (+adc9f3a9) | method-v4 | names redesign (spellings), 20-paper smoke, the repetition-penalty fix | cleared; the penalty fix verified; 72B choice run made before it was redone as v3b | full 2756/1/1 (gpu_log cite, fixed 65d06fb8) |
| a784be5d, f8bf1910, 2f4de536 | popqa-port | smoke job specs, .gitignore, seed rule wording | cleared, 3 P3 | popqa+arch 154/0 failed |
| d8181bf8..65d06fb8 | method-v4 | every member's spellings | NOT cleared: P1 flagged non-shown spellings reached the prompt | full 2773/1/0 |
| 4fad04fa, 74e49fd4 | method-v4 | flags applied per spelling, tag v3c; P3 fixes | cleared | full 2789/1/1 (gpu_log cite) |
| dcdcc5c8, 42ca6f22, 5f575bfa | popqa-port | prompt setting, combined prompt, full-run specs | cleared; P2 EntityQA relation case never left out (recorded, b59bd3fb) | popqa+arch 276/0 failed |
| 040a5d5f, 894840e1, 7a1eec6e, b59bd3fb | popqa-port | judge rules, merge, choose, evaluate | judge/merge/choose cleared; evaluate 3 P2 (upstream checks, LongTailQA set, refusal asymmetry) | full 3011/1/0 |
| 6d7b5938 | popqa-port | evaluate fixes | P2 fixes hold; new P2 "A: none" labelled an answer | full 3031/1/0 |
| 6ea28d73 | popqa-port | rules fix | cleared, 4 P3 | full 3042/1/0 |
| 7308e1b6 | popqa-port | refusal/title rules, article rule | NOT cleared: P2 fold changed the recorded answer (60 strict, 52 main credits lost) | full 3055/1/0 |
| f21c0392 | popqa-port | unfolded answers, unsure titles | judge/merge cleared; P2 strict stop-less gold matched other entities (U.S.S.R./U.S.) | full 3066/1/0 |
| 8d0c63e6 | popqa-port | strict stop-less form only as whole answer | cleared, no findings | full 3071/1/0 |
| 3ba634e4, 0c565248 | method-v4 | names cap 512; evaluate vs the model's own greedy answer; 72B evaluate configs | cleared, 2 P3 | full 3076/1/0 |
| 9726f52e | popqa-port | subagent judge export/import, answer lists, non-Latin filter | P2 occurs_in "x " sentinel let "X" pass the copy check | full 3098/1/0 |
| e0599d65, afeabb87 | popqa-port | wide second pass; sentinel fix, dedup | cleared; P2 direct answer scored on first alias only (user decided, ba142b50) | full 3138/1/0 |
| 04162ad7, f50cabcb | popqa-port | manifest base_run; base_run_checked | cleared | full 3139/1/0; f50cabcb light |
| ed5fded5, c5c28354 | method-v4 | P3 fixes; names prompt v2 | cleared, 4 P3 (v2 example 1 holds 3 true authors of a test paper) | starts_choice+arch 640/0 failed; full not run (disk) |
| 789bdc6d, f01a44b7 | core-builder | backup targets checked under the publish lock; its test | cleared | core+arch 436/0 failed; full at 8d5ec038 3148/1/1 (gpu_log:177 bare cites) |
| f50cabcb..ba142b50 | popqa-port | choose 8 orders and 20 full-run specs, evaluate reading, alias decision | no P0/P1; P2 READMEs said 4 orders; P2 hedge asymmetry (with the user) | full 3188/1/0 |
| 0f7a5bda, 9e8a8c29 | popqa-port | P2/P3 fixes, docs | cleared | full 3190/1/0; 9e8a8c29 light |

Open after these reviews:
- With the user: on main, a direct answer judged as several different answers scores 1 while the method's same hedge scores 0 (popqa evaluate).
- docs/runs/gpu_log.md:177 cites choose_names_all_v3.yaml and choose_names_first16_v3.yaml without their folder, so tests/common/test_config.py fails on main (author of that row).
- CAA's src/elm/common/offsite/transfer.py:93 keeps the backup race 789bdc6d fixed in core (the user's call).
- 2026-12-09 lesson: review scratch worktrees moved to ~/.Trash kept their space; the disk fell to 3.1 GB. Reviewers now remove their own scratch worktree with `git worktree remove` and run pytest with --basetemp inside it.

## Lessons
- 2026-10-28: J7 was a wrong finding (an over-defensive call made from reading, not from running the case in the
  stand-in); a finding that removes a check is validated by running the case before it is sent.
- 2026-10-28: a quoted commit was not the job's snapshot (submit.sh's sync pulled a29f557); verify the snapshot commit
  the job reports, not only the commit sent for review.
- 2026-10-28: a commit's claim ("removed from git") is checked with `git ls-tree`, not the message (G, P1-1).
- 2026-10-28: a test that shares a tag in one data root can pass for the wrong reason; check each refusal case with
  its check removed while the whole file runs (F, P2-1).
- 2026-10-28: our own finding can be wrong (E, P3-3); validate count claims by rerunning the shipped code, not a
  scratch script.

## Now
- core: the re-verification of a27f8d1 + 1bbeef3 is running.
- gpu-jobs: J7 revert (with a test), J5, the stand-in isolation and test_sync's order check open.
- gen-select: Step 1 jobs queued: unsharded 11439657 (+ backup 11439658) on gpu at snapshot a29f557, and shards4
  (shards 11450141/42/43/46, merge 11450147, backup 11450149) on gpu-short at snapshot d509a34. Reviews A-G above are
  closed. Open user questions: the .gitignore scope + the rule text (data.md, offsite docs), and where Minyan's
  source lives.
- caa-next: PE-3 (reframed), AC-1, SE-4, SE-6 and CL-1's lock-file line open; fix range not received (no caa-next
  fix commit on origin/main since 2026-10-27).
- Structure audit of 2026-10-27: three questions wait for the user (briefs to gen-select and bipo; housekeeping by
  the coordinator; a line-length rule); the decisions.md line 33 question is answered (the user changed it, 936c648).
- mutmut cancelled (user, 2026-10-27): re-verification includes targeted manual mutations of the changed check.
- Questions with the user: C4, C3, C3-03 (core/); test_results.py vs "no filler tests" (gen_select); where CAA job
  specs live (launcher).
