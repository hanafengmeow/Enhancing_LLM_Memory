# 2026-11-25_qwen3-32b_t10-nocut-first50-lists-frac05-prompt2

gen-select Step 3b (gen_select/docs/designdoc.md): the model's own distinct candidates of each paper (question lists), all of them numbered in a seeded random order (seed 42), asked in 3 rotations of it; the greedy answer recorded as written. Nothing is parsed, picked or scored here.

- status: complete; Step 2 run group/2026-10-28_qwen3-32b_t10-nocut-first50; options all; rule None; papers 455; rows expected {'choose': 1365}, written {'choose': 1365}
- prompt gen_select/config/prompts/mc_choose_lists_v2.txt (sha256 06878ce573ff677d8884ce8342406efc0a47a8ba760ec5fc565a9061e87bd1c1); max_new_tokens 16; batch_size 16; model qwen3-32b (revision 9216db5781bf21249d130ec9da846c4624c16137)
- experiment file: gen_select/config/experiments/choose_lists_t10_nocut_first50_frac05_prompt2.yaml; code commit: fa52bae98365099211688eeefd0052ecf78767d6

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
