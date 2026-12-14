# 2026-12-14_qwen3-32b_starts-first16

popqa (popqa/docs/designdoc.md): per distinct question text the options of the choice question. Nothing is judged or scored here.

- status: complete; distinct question texts: None (limit None, shard None); rows expected None, written {'merge': 18647}
- max_new_tokens None; batch_size None
- model: qwen3-32b (revision None); prompt None sha256 None
- experiment file: popqa/config/experiments/merge_starts_first16.yaml; code commit: d216db6dcf50ffeeedb796f43cfb023599a00a13

## Columns

`options.jsonl` (.gz once complete), one row per distinct question text:

| Column | Meaning |
|---|---|
| text_id | the distinct question text (the qid of its first question) |
| n_candidates | the candidates of the answer run that entered for this text (all, or the first first_candidates) |
| n_unsure | candidates the judge left unsure (they give no option) |
| n_non_english | answers left out because they hold a letter of a script other than Latin (merge/options.non_english) |
| options | the distinct answers, most candidates first (ties: the first candidate first); each {option, text, normal, candidates, spellings} |
| options[].option | its number, 0 = the answer the most candidates gave |
| options[].text | how it is shown: the spelling most of its candidates wrote (a tie: the first), white space collapsed, a '; ' inside it written ', ' |
| options[].normal | its normal form (common/normal.py): the key that groups the candidates |
| options[].candidates | the candidates that give it (their places in the answer run, 0 = the greedy start) |
| options[].spellings | every spelling its candidates wrote, with how many wrote it |
