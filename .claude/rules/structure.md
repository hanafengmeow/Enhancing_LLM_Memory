---
paths:
  - "src/**"
  - "scripts/**"
  - "tests/**"
  - "config/**"
---
# Where new things go

## 1. Find the home first
Ask "what is it?", then use this table. If nothing fits, stop and ask the user; never invent a new top-level folder.

| New thing | Home | Example |
|---|---|---|
| Talks to a model (load, generate, read states, hooks, a new backend) | src/elm/llm/ | vLLM generation → llm/vllm.py |
| A question type: how to build it, how to read the answer | src/elm/authorship/questions/<type>.py | 2-option MC → questions/mc2.py |
| A way to build wrong MC options | src/elm/authorship/distractors/<method>.py + one registry line | real team of another paper → distractors/other_team.py |
| A metric used by several stages | src/elm/authorship/metrics/ + its README.md | HR2, perfect |
| A metric used by one stage | that stage's code + the "Metrics" table in its README.md | gap margin → stages/gap/ |
| Plumbing that knows nothing about models or the task | src/elm/common/ | read or write a new file format |
| Talks to an outside data service (Semantic Scholar, any API) | src/elm/stages/<stage>/fetch/<service>.py, in the stage that uses the data | coauthors_s2.py → stages/prepare/fetch/ (2026-10-14: the fetchers sat among the wrong-option methods in distractors/) |
| Logic used by one stage only | src/elm/stages/<stage>/ | |
| A new pipeline stage | src/elm/stages/<name>/ + scripts/<name>/ + tests/stages/<name>/ (use the new-stage skill) | |
| A way to build a steering vector | src/elm/stages/vectors/methods/<method>.py + one registry line | BiPO → methods/bipo.py |
| Comparing several runs of one stage | src/elm/stages/<stage>/compare.py; its output is a run of that stage | |
| A figure | drawn by the stage's figures.py from the run's own csv into that run's figures/ (never inside report.py; shared plumbing in common/plots.py; `scripts/figures.py <run>` redraws; user, 2026-10-22) | the layer curves of an E5 run → stages/analysis/figures.py |
| A command-line entry | scripts/<stage>/<verb>.py | scripts/steer/run.py |
| A test | same path under tests/, named test_<file>.py | |
| One experiment's settings | config/experiments/<stage>_<what>.yaml | config/experiments/steer_first_look.yaml |
| A model | one entry in config/models.yaml | |
| A prompt text | config/prompts/, one file per question type | |
| Results | written by code only, under data/ (see data.md) | |

## 2. File or folder?
- Same job as an existing file → add it to that file. A new job → a new file.
- Split by job, never by date or by person.
- A folder that holds two different kinds of things gets one sub-folder per kind.
- Soft limits (the architecture test prints a warning): a file over 300 lines, a folder over 10 files. Look, and split if it mixes jobs.
- Hard limit (the test fails): a file over 1000 lines, unless it is listed with a reason in tests/test_architecture.py.

## 3. Stage folder layout
Every src/elm/stages/<stage>/ has README.md, pipeline.py and results.py; report.py when it writes tables or figures; compare.py when it compares runs; other files only for its own logic.

## 4. Names
- lower_case_with_underscores and says what it does: contrast.py, not utils2.py. No step numbers.
- Never utils.py, helpers.py, misc.py, common2.py.

## 5. When you add a folder
- Give it a one-line purpose: the docstring of its __init__.py (code) or a README.md (other folders).
- Add it to the folder map in README.md and add the matching tests/ folder.
- A new top-level folder under src/elm/ needs the user's approval and an entry in the architecture test's allow-list.
