---
paths:
  - "**/*.md"
---
# Where information lives (each kind in exactly one place)

| Kind | Place |
|---|---|
| Current state, next steps, open questions | HANDOFF.md (under 80 lines, loaded every session; update it at the end of each work session) |
| Research decisions that are current, with date and reason | docs/decisions.md (current decisions only: edit or delete a line when it changes, git keeps the old versions; mark tentative ones) (2026-10-13: user) |
| Topics under discussion, now or later (plans, ideas, open questions per topic) | docs/discussions/<topic>/, README.md first, each item marked decided or proposed with its source (2026-10-13: user) |
| References the plan builds on, mapped to our steps (what we take, what differs) | docs/references/README.md (2026-10-13: user) |
| Rules for Claude | .claude/rules/<topic>.md, added with the add-rule skill |
| What a stage does, reads, writes and records | src/elm/stages/<stage>/README.md |
| Shared metric definitions | src/elm/authorship/metrics/README.md |
| What one run contains | that run's generated README.md |
| Project overview, how to run, folder map (folders only, not files) | README.md |
| Cluster layout (where the clone, the environment, the models and the logs live) | docs/cluster.md |
| How one experiment runs on the cluster, segment by segment (configs, commands, outputs, what to check before the next segment) | docs/runs/<experiment>.md (2026-10-14: user) |
| Every GPU job: what ran (script, config, overrides, commit), what was left out and why, its state and result | docs/runs/gpu_log.md, one row per job, written when it is submitted and updated when it ends (2026-10-15: user) |

- Change a doc in the same change as the code it describes.
- Never copy the same information into two places; link instead.
- Docs for the user: simple English, tables, one worked example.
