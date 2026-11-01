---
paths:
  - "**/*.md"
---
# Where information lives (each kind in exactly one place)

| Kind | Place |
|---|---|
| The project's state: what exists, new findings, new ideas and tools, what changed since the last update (each with the file it points to), open questions | HANDOFF.md (under 80 lines, loaded every session; update it at the end of each work session) (2026-10-18: user) |
| What to do next, in order, and ideas not in the design yet | docs/next_steps.md (loaded every session; a done item is deleted) (2026-10-18: user) |
| The current experiment design of version 3 (CAA): what each step builds, from what, what it computed, who uses it, decided or open | docs/experiment_design.md (loaded every session; its own rules and change log at the top; updated in the same change as the step, split, vector or run it describes) (2026-10-18: user) |
| Research decisions that are current, with date and reason | docs/decisions.md (current decisions only: edit or delete a line when it changes, git keeps the old versions; mark tentative ones) (2026-10-13: user) |
| Objective observations from the data (what a run or a teammate's file showed, with its numbers and source; never what it means or what to do), one file per kind of thing observed | observations/ (README.md: format, who writes where, the newest entries) (2026-11-01: user) |
| Topics under discussion, now or later (plans, ideas, open questions per topic) | docs/discussions/<topic>/, README.md first, each item marked decided or proposed with its source (2026-10-13: user) |
| References the plan builds on, mapped to our steps (what we take, what differs) | docs/references/README.md (2026-10-13: user) |
| A method experiment's design (what each step builds, from what, decided or open), its change log, overview and how to run | <name>/docs/designdoc.md; <name>/README.md; each step's src/<name>/<step>/README.md (2026-10-28: user) |
| What the core copied from which src/elm file, what it left out, and the copy check (command and results) | core/README.md (2026-10-28: user) |
| Which experiment folders exist and why | experiments.txt at the root, one line per folder (2026-10-28: user) |
| Rules for Claude | .claude/rules/<topic>.md, added with the add-rule skill |
| What a stage does, reads, writes and records | src/elm/stages/<stage>/README.md |
| Shared metric definitions | src/elm/authorship/metrics/README.md |
| What one run contains | that run's generated README.md |
| Project overview, how to run, folder map (folders only, not files; one line for core/ and each experiment folder) | README.md |
| Who works on what: every Claude Code and Codex session, its paths and its job | SESSIONS.md (on main only; each session edits its own row; 2026-10-22: user) |
| Explorer cluster layout (where the clone, the environment, the models and the logs live) | docs/cluster_explorer.md |
| Jetstream2 (the PI's ACCESS allocation): flavors, charges, our quota and balance, how a run would differ | docs/cluster_jetstream2.md |
| How one experiment runs on the cluster, segment by segment (configs, commands, outputs, what to check before the next segment) | docs/runs/<experiment>.md (2026-10-14: user) |
| A session's own standing instructions (notes.md) and what it made and is doing (track.md) | docs/sessions/<session name>/ (2026-10-22: user) |
| Data not in git: where its copy is (the Hugging Face backup), how it is made and fetched | docs/offsite_data.md; the list of objects in data/offsite.csv (2026-10-20: user) |
| Every GPU job: what ran (script, config, overrides, commit), what was left out and why, its state and result | docs/runs/gpu_log.md, one row per job, written when it is submitted and updated when it ends (2026-10-15: user) |

- Change a doc in the same change as the code it describes; a config change opens experiment_design.md in the same edit. (2026-10-20: the H200 config dropped layer 24 while experiment_design.md kept "24 again": the config was edited without opening the design file)
- Never copy the same information into two places; link instead.
- Docs for the user: simple English, tables, one worked example.
