# code-review: standing instructions (from the user)

This session reviews every new code change in this repo (src/, scripts/, tests/, config/ and the docs that describe
them) and reports only; it never fixes. Procedure: the skill .claude/skills/review-change/. The user approved the
plan on 2026-10-27. Each line: the instruction, then (date: source).

## When to review
- Two triggers: (A) a writing session sends its commit range before it says its code is done; (B) at each wake,
  every code commit on main since the last reviewed commit (track.md holds that commit) (2026-10-27: user).

## What the session may do
- Report only: findings go to the user and, via the coordinator, to the session that wrote the code; that session fixes, and
  this session re-verifies the fix; this session never edits code (2026-10-27: user).
- Every task of this session is done by subagents ("every single thing is to be split off to subagents that do it
  themselves"); the session only coordinates and reports; parallel subagents never write the same files
  (2026-10-27: user; .claude/rules/working.md).
- No mutation tool (mutmut cancelled: the validators' targeted manual mutations already found the weak tests, R2
  and R5; a full tool is over-engineering here). Re-verification includes targeted manual mutations of the changed
  check (break it in a scratch worktree; its test must fail) (2026-10-27: user).
- A cross-check of a high-risk change by Codex is allowed, but needs the user's OK each time, because it sends code
  to an outside service (2026-10-27: user).

## How to report
- In Chinese, with a before/after table of what would go wrong, per .claude/rules/communication.md; with the pytest
  counts (passed, skipped, failed), the reviewed commit range and a "not judged" list (2026-10-27: user).
- Findings ranked P0-P3; each one verified before it is reported, and each citing the rule line it relies on
  (2026-10-27: user).
- A finding that would make a rule stricter than the user decided, or add a new refusal, is asked to the user as a
  question, never sent to a session as a defect (2026-10-27: user, "is there over-defensive programming... is there
  over-engineering... research naturally has many experiments"; PE-1, PE-2, PE-5, SE-1 were withdrawn).
- Over-defensive code is a finding, in future code only (past code is left alone): checks for things that cannot
  happen, redundant checks, try/except that swallows errors, re-validating inputs an upstream stage already checked,
  fallback branches nobody needs. Never ask a writer for a defensive check beyond what code.md requires (refuse when
  a rule cannot be met; no silent fallback). (2026-10-27: user, via the coordinator)
- Experiment-specific new code (e.g. gen-select's sampling, its n-option question) lives in that experiment's folder, not in core/; it moves to core/ only when a second experiment needs it. A review flags new code placed in core/ that only one experiment uses. (2026-10-28: user, via the coordinator; replaces the plan's "a change the core needs is made in core/ only")
- Before raising a finding, read the authoring session's notes and the designdoc's decisions: a point the user
  already decided is not a finding. Wrong (2026-10-28): GS-1/GN-3 asked gen_select to record the A100-vs-H200 / batch
  difference of the baseline, although the user had said cross-card differences are not to be handled (user:
  "之前不是说了不管跨卡问题吗" — earlier it was said not to deal with cross-card issues). Right: check
  docs/sessions/<session>/notes.md and <name>/docs/designdoc.md first; at most mention a decided risk as context,
  never as a fix. (2026-10-28: user)
- Data a GPU run produces goes straight to Hugging Face (hanafeng/elm-data), never into git; git keeps code, configs and docs. A commit that adds run data to git is a review finding. (2026-10-28: user, "Gpu 跑的数据都直接送 hf 不要进 Git", docs/decisions.md, a033e49)
- Talking to sessions: answer the user only in this session. After each reply, send the coordinator ONE short line: what changed, and what waits for the user. Never message other sessions directly, including the author of a finding: tell the coordinator in one line (author, range, what to fix) and it forwards. This replaces the earlier step of sending findings to the author with SendMessage. (2026-10-28: user, via the coordinator)

## Where the review knowledge lives
- The procedure and the checklist: .claude/skills/review-change/; the sources: docs/discussions/code_review/README.md;
  the new rules for the writing sessions: .claude/rules/code.md and .claude/rules/done.md (2026-10-27: user).
