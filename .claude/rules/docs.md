---
paths:
  - "**/*.md"
---
# Where information lives (each kind in exactly one place)

| Kind | Place |
|---|---|
| Current state, next steps, open questions | HANDOFF.md (under 80 lines, loaded every session; update it at the end of each work session) |
| Research decisions with date and reason | docs/decisions.md (append only; mark tentative ones) |
| Rules for Claude | .claude/rules/<topic>.md, added with the add-rule skill |
| What a stage does, reads, writes and records | src/elm/stages/<stage>/README.md |
| Shared metric definitions | src/elm/authorship/metrics/README.md |
| What one run contains | that run's generated README.md |
| Project overview, how to run, folder map (folders only, not files) | README.md |
| Cluster layout | /scratch/feng.yi3/README.md and docs/cluster.md |

- Change a doc in the same change as the code it describes.
- Never copy the same information into two places; link instead.
- Docs for the user: simple English, tables, one worked example.
