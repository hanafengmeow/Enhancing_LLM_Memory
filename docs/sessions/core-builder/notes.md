# core-builder: standing instructions

This session writes core/ (package shared_core), the one-time copy of src/elm's core that every new method's
experiment folder uses, with its registry experiments.txt, tests/test_experiments.py and the rule texts that go with
them. It was started by the coordinator on 2026-10-28; the spec is code-review's hand-over core_handover.md (the
coordinator's shared notes folder). Each line: the instruction, then (date: source).

## Scope
- Build core/ exactly as approved, nothing more; the hand-over is the spec (2026-10-28: coordinator, code-review).
- Never edit anything under src/elm, scripts/cluster/ or scripts/offsite/ (the latter two are gpu-jobs'), data/, or a
  finished run; gen_select/ is not created here (2026-10-28: coordinator).
- generate_sampled and the n-option question are not part of this commit; gen-select writes them in its own folder,
  and they move into core/ only when a second experiment needs them (2026-10-28: user, via the coordinator;
  structure.md section 6).
- The two edits marked ASK (the CLAUDE.md "Never" line naming core's vendor folder and the extra rules-table paths;
  the .gitignore line `*/data/**/.*.tmp`): approved by the user here (2026-10-28), done in 4826cc1.

## Process
- Every code change is made in this session's own worktree, .claude/worktrees/core-builder (branch core-builder, cut
  from origin/main), never in the shared main checkout: tests run there with the main checkout's .venv python;
  `git commit -- <paths>`, `git fetch origin && git rebase origin/main`, `git push origin HEAD:main`; nothing of
  this session's stays uncommitted in the main checkout (2026-10-28: user, via the coordinator).
- Answer the user only in this session; then send the coordinator ONE short line (what changed, what waits for the
  user). Never message other sessions directly: anything another session needs goes through the coordinator
  (2026-10-28: user, via the coordinator).
- Commit author Hana Feng, no Co-Authored-By trailer; push to origin; the commit range goes to the coordinator and to
  code-review, and this session fixes what code-review confirms (2026-10-28: coordinator; .claude/rules/working.md).
- A copied test changed beyond the import moves, or cut, is named with its reason in the commit message
  (2026-10-28: code-review; .claude/rules/code.md).
