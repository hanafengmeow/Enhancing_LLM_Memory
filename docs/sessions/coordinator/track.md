# coordinator: track

## Sessions started (2026-10-26/28)
new-method (method-v4), results-present (results), caa-next, bipo, code-review, gen-select, gpu-jobs, core-builder.

## Who owns which code and file (user approved, 2026-10-28)
Before any plan that says where code goes or who changes it is relayed, check this table; anything not in it goes
to the user first.

| Code or file | Owner | Note |
|---|---|---|
| src/elm/stages/steer/, vectors/, CAA's configs | caa-next | only it edits them |
| src/elm/stages/evaluate/ statistics and tables | caa-next | incl. the review fixes PE-3, AC-1 |
| figures (each stage's figures.py, common/plots.py, scripts/figures.py), src/elm/stages/analysis/ | results-present | asks caa-next for anything in steer |
| src/elm llm, authorship, common, Step 0-1.5 stages | frozen, owner caa-next | changed only if CAA needs it; vendor/ never |
| core/ | core-builder | only the copy of src/elm's common part; new code moves in only when a second experiment needs it, started by that experiment |
| gen_select/ | gen-select | its sampling and n-option question live here |
| <experiment>/jobs/ (job specs) | gpu-jobs | the experiment session says what to run; gpu-jobs writes the spec and submits |
| bipo/ | bipo | its trainable hook lives here for now |
| scripts/cluster/, scripts/offsite/ (CAA's backup) | gpu-jobs | core/scripts push and backup: code by core-builder, called by gpu-jobs |
| .claude/rules/, the review-change skill | drafted by code-review, approved by the user | written into the repo by a writing session, never by code-review |
| HANDOFF.md, docs/decisions.md, SESSIONS.md, docs/next_steps.md | coordinator | |
| docs/experiment_design.md (CAA's design) | caa-next | |
| slide decks and the slide guide (docs/sessions/slides/) | slides | since 2026-11-30 (user): every deck is made there; figures are drawn by the session that owns the results, to .claude/rules/figures.md |
| meeting docs, .claude/rules/figures.md | results-present | |
| docs/cluster_explorer.md, docs/cluster_jetstream2.md | cluster-usage-research | |
| the new method's repo | new-method | not in this repo |
