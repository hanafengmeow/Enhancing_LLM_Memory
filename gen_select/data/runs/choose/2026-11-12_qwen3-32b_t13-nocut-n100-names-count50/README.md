# 2026-11-12_qwen3-32b_t13-nocut-n100-names-count50

gen-select Step 3b (gen_select/docs/designdoc.md): the model's own distinct candidates of each paper (question names), all of them numbered in a seeded random order (seed 42), asked in 3 rotations of it; the greedy answer recorded as written. Nothing is parsed, picked or scored here.

- status: complete; Step 2 run group/2026-11-11_qwen3-32b_t13-nocut-n100-first100; options 50; rule answer_count; papers 9108; rows expected {'choose': 27324}, written {'choose': 27324}
- prompt gen_select/config/prompts/mc_choose_names.txt (sha256 145ad70c741fa72c097980c06700c0e9c0bba1724b438e7006d568d1469a7c78); max_new_tokens 256; batch_size 16; model qwen3-32b (revision 9216db5781bf21249d130ec9da846c4624c16137)
- experiment file: gen_select/config/experiments/choose_names_t13_nocut_n100_count50.yaml; code commit: b57423f95c22385c0c68326115ac2df6fb8b322e

## `choices.jsonl` (.gz once complete), one row per (paper, order)

| Column | Meaning |
|---|---|
| paper_id | the paper |
| order | which order of the paper's options (0, 1, ...: one per distinct shift, numbered.shifts) |
| shift | the order's rotation of the paper's seeded base order: number i (1..n) shows base option (i - 1 + shift) mod n; the row with shift 0 shows the base order itself |
| batch_index | which batch asked it (batch_size rows each; the planned rows sorted by prompt length, longest first, so a batch holds prompts of about one length) |
| shown | the option ids (list ids or person numbers) at numbers 1..n, in that order: number x of the answer is option shown[x - 1] |
| n_options | the number of options the prompt showed (n = len(shown)) |
| generated_text | the greedy answer (temperature 0, at most max_new_tokens tokens), cut at the first end token, as written: not parsed here |
| finish_reason | stop (the model ended the answer) or length (cut at max_new_tokens) |
| n_tokens | the tokens generated, the end token left out |

## Code changes accepted

This run was continued across code commits whose differing files can change a run's rows in general; the user accepted each one with `--accept-code-change` (run.json `code_changes_accepted`, the same order):

- 2026-11-13T11:28:49: commit `20de21bd2` -> `b57423f95`, files `core/src/shared_core/common/answer_runs/__init__.py`, `core/src/shared_core/common/answer_runs/batches.py`, `core/src/shared_core/common/answer_runs/rows.py`, `core/src/shared_core/common/answer_runs/shard_merge.py`, `core/src/shared_core/common/files.py`, `gen_select/src/gen_select/choose/pipeline.py`, `gen_select/src/gen_select/choose/results.py`, `gen_select/src/gen_select/common/__init__.py`, `gen_select/src/gen_select/common/answer_run.py`, `gen_select/src/gen_select/common/batches.py`, `gen_select/src/gen_select/common/rows.py`, `gen_select/src/gen_select/common/shards.py`, `gen_select/src/gen_select/greedy/pipeline.py`, `gen_select/src/gen_select/greedy/results.py`, `gen_select/src/gen_select/group/grouping.py`, `gen_select/src/gen_select/group/pipeline.py`, `gen_select/src/gen_select/group/results.py`, `gen_select/src/gen_select/sample/combine.py`, `gen_select/src/gen_select/sample/convert.py`, `gen_select/src/gen_select/sample/pipeline.py`, `gen_select/src/gen_select/sample/results.py`, `gen_select/src/gen_select/select/pipeline.py`, `gen_select/src/gen_select/select/results.py`; reason: d62cd6c: batches, rows and the shard merge moved to shared_core.common.answer_runs, imports only on the choose path; core's compress_jsonl header change; rows unchanged (gen-select, 2026-11-13)
