# code-review: what was made, what is in progress

## Made
| Date | What | Where | State |
|---|---|---|---|
| 2026-10-27 | the session's row, its notes and this track | SESSIONS.md; docs/sessions/code-review/notes.md, track.md | written |
| 2026-10-27 | the review procedure and checklist | .claude/skills/review-change/ | written |
| 2026-10-27 | new rules for the writing sessions (from the failure modes of AI-written code) | .claude/rules/code.md, .claude/rules/done.md | written |
| 2026-10-27 | the topic doc: the decided process, 14 failure modes of AI-written code, the sources read on 2026-10-26 | docs/discussions/code_review/README.md (row in docs/discussions/README.md) | written |

## Last reviewed commit
- 329a8d3 (first review, 2026-10-27, range 7bc4cb0..329a8d3; code at 135e577; full pytest at 135e577: 1,044 passed,
  0 skipped, 0 failed, 1 new architecture warning).

## Findings of the first review
Priorities as defined in .claude/skills/review-change/SKILL.md (no P0 found); ids are the review's own.

| Id | Priority | Where | Introduced by | Sent to | State |
|---|---|---|---|---|---|
| PE-3 | P1 | steer/pipeline.py:137-147 + settings.py:172-182: the test-part guard checks grid.settings before expansion; from_run + positions/signs runs another or a second real setting on test | 6e027de (expansion cea8cc7) | caa-next | sent 2026-10-27, open |
| AC-1 | P1 | steer/results.py:63-69, evaluate/tables.py:212-218, evaluate/stats.py:176, analysis/steer_tables.py:76-87: ranks and helped/hurt reversed for lower-is-better metrics (hr2, h, u); in finished tables of the CAA test evaluate run and E5 look 13; no reported result uses them | dc84ff6 (evaluate), f93a444 (E5 hr2) | caa-next | sent 2026-10-27, open |
| CL-1 | P1 | scripts/cluster/elm.lock.txt, setup_env.sh:39: no matplotlib, so analysis and evaluate jobs on the cluster fail at import | 23ef562, 76ff3a8 | caa-next | sent 2026-10-27, open |
| PE-1 | P2 | steer/pipeline.py:120-121: a test run with any limit is never counted | cea8cc7 (pre-existing) | caa-next | sent 2026-10-27, open |
| AC-2 | P2 | evaluate/figures.py:66-74: figure names lack the run; two runs sharing a setting id overwrite each other | 76ff3a8 | caa-next | sent 2026-10-27, open |
| SE-3 | P2 | evaluate/figures.py:36-38: the controls curve is orange, not grey | 614ab3a | caa-next | sent 2026-10-27, open |
| AC-3 | P2 | analysis/steer_partial.py:104-116: a multi-run look checks only the model | 76ff3a8 | results-present | sent 2026-10-27, open |
| AC-5 | P2 | analysis/steer_effects.py:31: LEVEL 0.95 hard-coded | 76ff3a8 | results-present | sent 2026-10-27, open |
| AC-6a | P2 | analysis/figures.py:35-38: fonts under 11 pt at the shown size | 8d61d45 | results-present | sent 2026-10-27, open |
| SE-1, PE-2, PE-5, SE-4, SE-6, AC-11, AC-6b, DOC-1 | P3 | 8 minor findings (the review's report) | various | caa-next | sent 2026-10-27, open |
| CL-4/AC-9, AC-7, AC-8, AC-10, CL-2, CL-3, CL-5, CL-6, AC-4 | P3 | 9 minor findings (the review's report) | various | results-present | sent 2026-10-27, open |

Pre-existing, noticed, not validated:
- common/files.py:193 save_tensor_atomic does not refuse non-finite values, although code.md says "a saver refuses
  non-finite values" (only recall_states/measure.py checks before saving).
- E4's interval level is hard-coded (analysis/vector_states.py:42).

Not done in this review:
- revert checks of the new tests (not run);
- mutation testing (mutmut not installed: the install was blocked by the permission classifier, waiting for the user);
- the live cluster environment (no access);
- byte-for-byte rebuilds of the finished runs.

## Now
- Waiting for the fix ranges from caa-next and results-present, then re-verify.
