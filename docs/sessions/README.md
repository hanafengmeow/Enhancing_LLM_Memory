# Sessions: each session's own notes and track

One folder per session, named as in SESSIONS.md (the registry on main: who works on what). A session reads its own
folder when it starts and keeps it current; other sessions may read it, never write it.

| File | What it holds |
|---|---|
| `<name>/notes.md` | the session's standing instructions: everything the user said about how this session's work must be done, one line each with the date |
| `<name>/track.md` | what the session made (files, docs, tabs, slides, with links), what it is doing now, what waits for the user |

Nothing else goes in a session's folder: results go to data/, designs to docs/experiment_design.md, topics to
docs/discussions/<topic>/ (.claude/rules/docs.md).
