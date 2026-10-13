# Before saying a task is done

- Run `.venv/bin/python -m pytest -q` and report the counts (passed, skipped, failed).
- A refactor changes no behaviour: rebuild one real run's summaries and compare them byte for byte.
- Say what was verified (you ran it) and what is inferred. Say "not run" for anything not run.
- Update HANDOFF.md if the state changed.
