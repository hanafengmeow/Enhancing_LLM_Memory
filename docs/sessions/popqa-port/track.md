# popqa-port: track

## Made
- 2026-12-07: SESSIONS.md row; this folder.

## Made (2026-12-08)
- docs/discussions/popqa/README.md and dataset_facts.md (checked by an independent agent; 12 corrections applied). The two downloaded files are in this session's scratchpad (sha256 in dataset_facts.md), not in the repo.

## Made (2026-12-09)
- popqa/ (registered in experiments.txt): docs/designdoc.md (three rounds of two independent reviews), the four data
  files with manifest.csv, the question reader, the open question, the model code copied from starts_choice and
  gen_select, the steps greedy, answer, sample with their configs and tests (not run). dataset_facts.md sections 10-12
  (DisambEntityQA, DisambWITQA, prior work's scoring code; checked by an independent agent).

## Doing
- 2026-12-07: phase 1 analysis done (read-only: subagents read src/elm, core/, caa2/, bipo/, gen_select/, starts_choice/, analysis/, experimental/; PopQA read from its Hugging Face card and statistics API, nothing downloaded). The plan was shown to the user in the session window.

## Waiting for the user
- 2026-12-09: the Open list of popqa/docs/designdoc.md (the smoke runs and max_new_tokens; the proposed prompts and
  rules that shape a GPU or paid run; gen_select's options; how many options a question shows); a .gitignore line for
  popqa/data/runs row files (as the other experiments) before the first run; code-review of the commit range.
