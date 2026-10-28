# Sessions: who works on what

Every Claude Code and Codex session working on this project registers itself here when it starts and updates its
own row when its job or state changes, so any session can see what the others do and where their notes are.
The table lives on main only; every edit is one commit that changes only this file, pushed straight to main.

## Read it
`git fetch origin && git show origin/main:SESSIONS.md` (the copy in a checkout can be older than main).

## Edit it
- A session working in the main checkout (branch main): `git fetch origin && git merge --ff-only origin/main`; edit
  your row; `git add SESSIONS.md && git commit -m "SESSIONS: <name> <what changed>" -- SESSIONS.md` (only this
  file: the main checkout may hold other sessions' uncommitted work); `git push origin main`.
- A session in a worktree (Claude Code's .claude/worktrees/, which may not write in the main checkout): when its branch
  has nothing unpushed, `git fetch origin && git rebase origin/main`, edit, commit only this file, then
  `git push origin HEAD:main`. When its branch holds commits not meant for main yet:
  `git worktree add --detach <scratch dir> origin/main`, edit and commit there, `git push origin HEAD:main`, then
  `git worktree remove <scratch dir>`.
- Push refused (someone pushed meanwhile): `git fetch origin && git rebase origin/main` (keep both rows on a
  conflict), push again.

## Columns
Tool (Claude Code, Codex); Name (short, as the app shows it); Session id; Where (checkout or worktree, and branch);
Transcript (the conversation file); Memory (the memory folder it reads and writes); Notes (its folder in docs/sessions/: notes.md and track.md); Job (what it is responsible
for, with its main files); Started; State (active, paused or done, with the date).

| Tool | Name | Session id | Where | Transcript | Memory | Notes | Job | Started | State |
|---|---|---|---|---|---|---|---|---|---|
| Claude Code | cluster-usage-research | 02e158f1-45e0-4ae2-b3ea-e49672884a67 | worktree .claude/worktrees/cluster-usage-research-b6f5b1, branch claude/cluster-usage-research-b6f5b1 | ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory--claude-worktrees-cluster-usage-research-b6f5b1/02e158f1-45e0-4ae2-b3ea-e49672884a67.jsonl | ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/memory/ | docs/sessions/cluster-usage-research/ | how to use the clusters (Explorer, Jetstream2, other ACCESS resources: the NCSA Delta trial): docs/cluster_jetstream2.md, docs/cluster_explorer.md; this table | 2026-10-22 | active (2026-10-26) |
| Claude Code | code-review | d4e136da-bc44-4151-9c8f-0792fbc38b8e | main checkout, branch main (read-only reviewer; scratch worktrees only under its scratchpad) | ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/d4e136da-bc44-4151-9c8f-0792fbc38b8e.jsonl | ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/memory/ | docs/sessions/code-review/ | reviews every new code change in this repo (not the version-4 repo): every commit range a writing session sends before it calls code done, and every code commit on main since the last reviewed one; reports findings to the user and the authoring session, fixes nothing; procedure in .claude/skills/review-change/ | 2026-10-26 | active (2026-10-27) |
| Claude Code | doc-slides | 68fc9ed7-85b2-4585-b3a3-aa71067700a2 | main checkout, branch main | ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/68fc9ed7-85b2-4585-b3a3-aa71067700a2.jsonl | ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/memory/ | docs/sessions/doc-slides/ | meeting docs and slides only, no code or cluster work (user, 2026-10-22): the team Google Doc's meeting tabs (Team Tracker doc, tab per meeting), slides, docs/meetings/ | 2026-10-15 | active (2026-10-22) |
| Claude Code | method-v4 | a14df4ba-5c85-4656-afbd-c81f4d9d8fe0 | main checkout, branch main (read only here; the new method will live in its own new repo, not yet created) | ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/a14df4ba-5c85-4656-afbd-c81f4d9d8fe0.jsonl | ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/memory/ | -- (created once the user approves the new repo plan) | version 4 (the new method), run with Codex as automated preliminary validation in a separate new repo; started from session local_c7474e71; now: listing the rules the user must decide before any automation | 2026-10-26 | active (2026-10-26) |
| Claude Code | results | dfbcec4a-49b6-4bc3-ae7c-e8a2cb0e5964 | main checkout, branch main | ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/dfbcec4a-49b6-4bc3-ae7c-e8a2cb0e5964.jsonl | ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/memory/ | docs/sessions/results/ | results presentation (user, 2026-10-26): reads the runs, runs the CPU analyses and figures, writes the meeting docs and slides (takes over from doc-slides); now: the slides of the 10/26 course presentation (Update 1) | 2026-10-26 | active (2026-10-26) |
| Claude Code | coordinator | 35a6318f-8388-4b1a-9a02-7250b2a6da61 | main checkout, branch main | ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/35a6318f-8388-4b1a-9a02-7250b2a6da61.jsonl | ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/memory/ | docs/sessions/coordinator/ | coordinates the other sessions (starts them, assigns work and review findings, relays results), HANDOFF.md; writes no experiment code | 2026-10-21 | active (2026-10-27) |
| Claude Code | core-builder | 57868d48-e74f-41ec-ab1d-280dbd06d71a | worktree .claude/worktrees/core-builder, branch core-builder (pushed to main) | ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/57868d48-e74f-41ec-ab1d-280dbd06d71a.jsonl | ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/memory/ | docs/sessions/core-builder/ | writes core/ (package shared_core: the one-time copy of src/elm's core for new methods), experiments.txt, tests/test_experiments.py and their rule texts; fixes what code-review finds in it (started by the coordinator) | 2026-10-28 | active (2026-10-28: core/ on main; review fixes a27f8d1 and decode_rows 3265cb6 in review) |
| Claude Code | gen-select | f24ed2bb-ae19-41d1-a77f-a7c2fa9ef234 | main checkout, branch main | ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/f24ed2bb-ae19-41d1-a77f-a7c2fa9ef234.jsonl | ~/.claude/projects/-Users-hanafeng-Desktop-NEU-Capstone-Enhancing-LLM-Memory/memory/ | docs/sessions/gen-select/ | the advisor's generate-then-select experiment (the teammate's direction, done by Hana: user, 2026-10-27): gen_select/ (Step 1 sampling and the greedy baseline first), its design in the team Google Doc's Design Doc tab and gen_select/docs/designdoc.md; started by the coordinator | 2026-10-26 | active (2026-10-28: Step 1 coded, 2851ca8 + review fixes 8905144 and the next commit; waits for code-review, then gpu-jobs and the user's yes) |
