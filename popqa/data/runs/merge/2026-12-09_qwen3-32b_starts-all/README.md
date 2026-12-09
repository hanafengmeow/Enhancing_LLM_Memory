# 2026-12-09_qwen3-32b_starts-all

popqa (popqa/docs/designdoc.md): per distinct question text the options of the choice question. Nothing is judged or scored here.

- status: complete; distinct question texts: None (limit None, shard None); rows expected None, written {'merge': 18647}
- max_new_tokens None; batch_size None
- model: qwen3-32b (revision None); prompt None sha256 None
- experiment file: popqa/config/experiments/merge_starts_all.yaml; code commit: 8d0c63e649339ca32c3f6081e3ddd458de7d1b02

## Columns

`options.jsonl` (.gz once complete), one row per distinct question text:

| Column | Meaning |
|---|---|
| text_id | the distinct question text (the qid of its first question) |
| n_candidates | the candidates of the answer run for this text |
| n_unsure | candidates the judge left unsure (they give no option until a model resolves them) |
| options | the distinct answers, most candidates first (ties: the first candidate first); each {option, text, normal, candidates, spellings} |
| options[].option | its number, 0 = the answer the most candidates gave |
| options[].text | how it is shown: the spelling most of its candidates wrote (a tie: the first), white space collapsed, a '; ' inside it written ', ' |
| options[].normal | its normal form (common/normal.py): the key that groups the candidates |
| options[].candidates | the candidates that give it (their places in the answer run, 0 = the greedy start) |
| options[].spellings | every spelling its candidates wrote, with how many wrote it |
