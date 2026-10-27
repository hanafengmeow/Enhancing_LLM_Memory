---
name: review-change
description: Use whenever a commit range or branch of the Enhancing_LLM_Memory repo is to be reviewed - a writing session sends its range before it calls code done, or the code-review session reviews every code commit on main since the last reviewed commit (recorded in docs/sessions/code-review/track.md) - and whenever the user says "review", "审查" or "code review" for this project. The reviewing session only coordinates; read-only subagents scope, find, run the tests and mutation checks, and try to refute every finding; only verified findings reach the user (in Chinese) and the authoring session, which fixes them. The reviewer never fixes code.
---

# Reviewing a code change (approved by the user, 2026-10-27)

The checklist the reviewers walk is checklist.md in this folder. The reviewing session coordinates only: every
step below is done by subagents (user, 2026-10-27). The session never edits code, never fixes a finding, and
never commits anything but its own track.md (step 7).

## 0. Ground rules for every subagent
- Read-only. No edits, no commits, no `git checkout`, `switch`, `stash`, `reset`, `clean` or `pull` in the shared
  checkout: other sessions work there with uncommitted files. To read another revision use
  `git show <rev>:<path>`; to run code at another revision use a temporary worktree in the scratchpad,
  `git worktree add --detach <scratchpad>/rev-<sha> <rev>`, and `git worktree remove --force` it at the end.
- Subagents do not load the rules by themselves. Every brief names the files to read first: CLAUDE.md,
  .claude/rules/code.md, structure.md, data.md, docs.md, done.md, research.md (plus experiments.md for config/,
  cluster.md for scripts/cluster/, figures.md for figures.py), this SKILL.md, checklist.md,
  tests/test_architecture.py and tests/test_ownership.py, and the design docs the range touches
  (docs/experiment_design.md, the stage README, src/elm/authorship/metrics/README.md).
- Independence: a brief gives the commit range and the task statement (what the change was meant to do, from the
  commit messages, the sending session's message or docs/next_steps.md), never the author's session transcript.
- Parallel subagents never review or write the same files; give each its own list of paths.
- Never: commit or push code; post to GitHub; send code to an outside service or a paid API (a Codex cross-check
  of a high-risk change only after the user's OK, each time); install anything without the user's OK (mutmut
  into .venv is approved, 2026-10-27); report a finding that was not verified; report style nits; push a fix
  toward over-engineering (report correctness, rule and requirement gaps only); report a pre-existing problem as
  new (list it under "pre-existing, noticed").

## 1. Scope (one subagent)
- `git fetch origin`. The range: what the writing session sent, or `<last reviewed>..origin/main` with the last
  reviewed commit from docs/sessions/code-review/track.md (none recorded: ask the user where to start).
- List the commits (`git log --format='%h %an %ad %s' <range>`) and the changed files
  (`git diff --stat <range> -- src scripts tests config pyproject.toml`), plus the docs that describe code
  (stage READMEs, src/elm/authorship/metrics/README.md, docs/experiment_design.md, docs/runs/*.md).
- Note which session wrote each commit (SESSIONS.md on origin/main: `git show origin/main:SESSIONS.md`; the
  commit messages; `mcp__ccd_session_mgmt__list_sessions {"linked": true}`).
- Classify every changed file by risk:

| Risk | What |
|---|---|
| highest | metrics, statistics, scoring, storage dtype, seeds, split and test-part guards, run.json and provenance, resume and merge, shared files written by parallel jobs (manifests, SESSIONS.md, data/INDEX.md, data/offsite.csv) |
| high | pipeline logic of a stage, config keys and their checks, readers of model output or files |
| medium | reports, tables, figures, scripts/cluster/ |
| lowest | docs only |

- Output: the range, the commit list with author session, the file list with risk, and a proposed split into
  2-4 reviewer areas (by stage or layer, no file in two areas; highest risk spread so each area has a share).
- A docs-only range skips steps 3 and the mutation part; it still gets item M of checklist.md.

## 2. Find (2-4 parallel reviewer subagents, one per area)
- Each reviewer walks checklist.md in its order over its own files only: A test and check changes first, then
  the rule items B-L (quoting the exact rule line), then research integrity (F, H), then docs drift (M), then
  N-Q. It reads the diff (`git diff <range> -- <its files>`) and the whole changed functions at the range's end
  commit, and greps the rest of the repo only to answer a checklist question (duplicates, callers).
- It returns candidate findings only, in this schema, one block each:

```
id:        <area>-<n>                     (e.g. steer-2)
level:     P0 | P1 | P2 | P3              (P0 wrong numbers or lost GPU work; P1 a rule broken that can
                                           produce them; P2 a rule broken without a near failure; P3 docs drift)
where:     file:line at <end commit>
relies on: the quoted rule line (file), or the design line, or the source
scenario:  the concrete failing case with our data (which run, papers, settings, values)
verify:    how to confirm it (a command, a test to write in a temp worktree, a bound to compute)
new?:      new in this range | pre-existing (git blame shows <sha> before the range)
```
- No fixes, no patches, no style comments.

## 3. Run (one subagent, parallel to step 2)
- Full suite on the merged tree: in a temporary worktree at the range's end commit (or origin/main when the
  range is merged), `.venv/bin/python -m pytest -q` with the checkout's .venv. Report passed / skipped / failed,
  the commit it ran on, and every ArchitectureWarning that the range added (compare with the warnings at the
  range's start commit, same command).
- Revert check: for every new or changed test that claims to cover a fix (commit message or docstring says so),
  make a temporary worktree at the fix commit's parent, copy the new test file in, run only that test. It must
  fail there; report a test that passes there as a finding candidate (item O: the test does not show the fix).
- Mutation testing only on changed metric or statistics modules (src/elm/authorship/metrics/,
  stages/evaluate/stats.py, intervals.py, stages/steer/score.py and the like): in its own temporary worktree,
  `.venv/bin/mutmut run` limited to that module and its mirrored tests (check `.venv/bin/mutmut --version`
  first; if missing, install it into .venv only: approved. mutmut 2 takes `--paths-to-mutate <module>
  --tests-dir tests/<mirrored path>`; mutmut 3 reads `[tool.mutmut]` from the worktree's own pyproject.toml,
  edited there only), then `mutmut results`. Report each surviving mutant (file:line, the mutation) as a finding candidate. Nothing is
  written in the shared checkout; remove the worktrees at the end.

## 4. Verify (one validator subagent per finding, or per small group in one file)
- The validator gets the candidate's block, the range and the rule files, and tries to refute it: re-read the
  code at the reviewed commit, run the check in a temporary worktree, write a throwaway test there, or compute
  the bound (e.g. the largest activation norm in a stored run against float16's 65,504).
- Verdict: CONFIRMED (with the evidence: command and output, or the arithmetic), REFUTED (why), DOWNGRADED (new
  level and why). Refuted findings are dropped and reported only as a count.
- A pre-existing finding is verified the same way and goes to its own list.

## 5. Report to the user (the reviewing session writes it; communication.md applies: Chinese, every term explained)
1. 审查范围: the range, the commits and their sessions, what was skipped as docs only.
2. pytest: passed / skipped / failed, the commit it ran on, new architecture warnings.
3. One before/after table per confirmed finding:

| 级别 | 问题 (file:line) | 不改会怎样 (with our data) | 改后 | 依据 (rule line) | 核实方式 |
|---|---|---|---|---|---|

4. 未判断: what was not checked and why (no GPU, a module mutmut cannot run, a doc outside the range).
5. Pre-existing, noticed: verified problems older than the range, apart from the new ones.
6. Each line labelled verified (ran or read, with the path) or inferred. "No findings" is a valid result; say
   how many candidates were refuted.

## 6. Hand the findings to the author
- Send each confirmed finding (its table row plus the validator's evidence) to the session that wrote the code:
  look up its id with `mcp__ccd_session_mgmt__list_sessions {"linked": true}` or SESSIONS.md, and send with
  SendMessage (or `mcp__ccd_session_mgmt__send_message`). The authoring session fixes; the reviewer does not.
- When the fix commit arrives, run step 4 again on it (the same validator brief, the fix commit as the range)
  plus step 3's revert check for the fix's test; report CONFIRMED FIXED or still open.

## 7. Record (one subagent, committed alone)
- Update docs/sessions/code-review/track.md: the last reviewed commit, the range, the date, each finding (id,
  level, file, state: open / sent to <session> / fixed in <sha> / refuted count), the pre-existing list.
- The subagent commits only that file (`git commit -m "code-review track: <range>" -- docs/sessions/code-review/track.md`)
  and pushes; the commit message says what was reviewed; author = the repo's git identity, no Co-Authored-By
  trailer (working.md). Nothing else is committed by this skill.
