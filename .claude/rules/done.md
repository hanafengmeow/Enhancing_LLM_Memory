# Before saying a task is done

- Run `.venv/bin/python -m pytest -q` and report the counts (passed, skipped, failed).
- A refactor changes no behaviour: rebuild one real run's summaries and compare them byte for byte.
- Say what was verified (you ran it) and what is inferred. Say "not run" for anything not run.
- Update HANDOFF.md if the state changed.
- Before saying a plan is coded: go through its change list (plan_v3_code.md section 12 and the like) and mark every item with its commit, or with the reason it is not done. (2026-10-14: audit: items 6 and 10 of that list and the removal of llm/local.py were approved but never done)
- The architecture test prints no warning that this change added: a new file over 300 lines or folder over 10 files is split by job in the same change, or its reason is added to the test. (2026-10-14: audit: warnings were ignored until files mixed two jobs)
