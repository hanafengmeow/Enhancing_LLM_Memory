# 2026-11-12_qwen3-32b_t07-nocut-n100-names-totalprob30-frac10

gen-select Step 3b (gen_select/docs/designdoc.md): the model's own distinct candidates of each paper (question names), all of them numbered in a seeded random order (seed 42), asked in 3 rotations of it; the greedy answer recorded as written. Nothing is parsed, picked or scored here.

- status: complete; Step 2 run group/2026-11-11_qwen3-32b_t07-nocut-n100-first100; options 30; rule total_probability; papers 912; rows expected {'choose': 2732}, written {'choose': 2732}
- prompt gen_select/config/prompts/mc_choose_names.txt (sha256 145ad70c741fa72c097980c06700c0e9c0bba1724b438e7006d568d1469a7c78); max_new_tokens 160; batch_size 16; model qwen3-32b (revision 9216db5781bf21249d130ec9da846c4624c16137)
- experiment file: gen_select/config/experiments/choose_names_t07_nocut_n100_totalprob30_frac10.yaml; code commit: 20de21bd211ab8354eea40e9564a7da4e98d943f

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
