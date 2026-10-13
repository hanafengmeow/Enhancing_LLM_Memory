---
name: new-stage
description: Use whenever a new pipeline stage is added to the Enhancing_LLM_Memory project (a new step between or after the existing ones, e.g. "add a recheck step", "/new-stage recheck"). Creates the standard folders and files for the stage, registers it in the pipeline line and README, and runs the architecture test.
---

# Adding a pipeline stage

1. Agree with the user on the name (lower_case, says what the stage does, no number), where it sits in the pipeline, and which upstream runs it reads.
2. Create these, copying the layout of an existing stage such as stages/gap/:
   - src/elm/stages/<name>/: `__init__.py` (one-line purpose), README.md, pipeline.py, results.py, and report.py if it writes tables or figures
   - scripts/<name>/run.py: parse arguments, call the stage's pipeline function
   - tests/stages/<name>/test_pipeline.py: a CPU or tiny-model test
3. README.md has these sections: What it does · Reads (upstream runs, by run id) · Writes (every file and column) · Metrics (its own; shared ones by name) · How to run.
4. Register the stage in the pipeline line of CLAUDE.md, in the pipeline table and folder map of README.md, and in the stage list of tests/test_architecture.py.
5. Run `.venv/bin/python -m pytest -q tests/test_architecture.py` and report the result.
6. Show the user the created files before writing any stage logic.
