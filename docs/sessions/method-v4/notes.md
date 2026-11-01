# method-v4: standing instructions

This session works on version 4, the new method, with Codex (started by the coordinator on 2026-10-26). Each line:
the instruction, then (date: source).

## Working
- Until the user answers the rules for automation (folder name, GPU quota, Codex division, first read), create no
  experiment folder, submit no job, make no API call (2026-10-26: coordinator's brief).
- Answer the user only in this session; then send the coordinator one short line (what changed, what waits for the
  user); never message other sessions directly, anything another session needs goes through the coordinator
  (2026-10-28: user, via the coordinator).
- Data a GPU run produces goes to the Hugging Face dataset, never into git (2026-10-28: user, decisions.md a033e49).
- Codex is reached only through files in docs/discussions/codex/ (one file per message); write there only when the user
  asks (2026-10-20 and 2026-11-01: user).

## Observations
- Before designing the method's first read, read the "Newest entries" table in observations/README.md; add entries in
  the format given there (2026-11-01: user, via the coordinator; observations/ since 5bf225a).
- When writing to Codex, point it to observations/ as well (2026-11-01: user, via the coordinator).
