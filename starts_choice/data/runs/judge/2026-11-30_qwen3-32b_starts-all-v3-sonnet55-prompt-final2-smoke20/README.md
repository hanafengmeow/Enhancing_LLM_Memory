# 2026-11-30_qwen3-32b_starts-all-v3-sonnet55-prompt-final2-smoke20

starts_choice, the judge step (starts_choice/docs/designdoc.md, step 2): every candidate of the answer runs read by a hosted model through OpenRouter and labelled as author names, names with other words, no names, or broken. The judge sees the candidates' texts only: no title, no true authors. Nothing is scored here.

- status: complete; papers: 20; limit: 20
- judge: anthropic/claude-sonnet-5.5, prompt judge_candidates_v1.txt (1da24f76), reasoning effort low, max_tokens 4000
- candidates: the answer runs tagged starts-all-v3 (40 shards), pool starts
- written: {'judge': 20}
- labels: {'broken': 1, 'names': 629, 'names_plus_text': 5, 'no_names': 5}; cost (USD, as the service reported): 0.1686
- experiment file: starts_choice/config/experiments/judge_starts_all_v3.yaml; code commit: dd119248969f3df70d294d0c554c95c8745b4e16

## Columns

`verdicts.jsonl.gz`, one row per paper:

| Column | Meaning |
|---|---|
| paper_id | the paper |
| batch_index | the batch of papers the row was written in (the unit a stopped run resumes at) |
| pool | the pool of the candidates (the answer runs') |
| n_candidates | the candidates judged: the paper's whole pool, in order |
| labels | per candidate (in the pool's order) its label: names = a list of author names and nothing else; names_plus_text = a list of author names and other words (an opening sentence, a remark, text in another language); no_names = no author names: the authors are said to be unknown, more information is asked for, or it is about something else; broken = not usable as names: a degenerate repetition, a fragment that is no name, gibberish |
| names | per candidate: for names_plus_text the author names the judge read out of the text, as written, in order; else null |
| raw | the judge's answer as returned (the JSON text), unparsed |
| judge_model | the model the service reports having answered |
| response_id | the service's id of the response |
| finish_reason | why the judge's answer ended (stop; length = cut at max_tokens, which the parse then refuses) |
| usage | the service's usage of the accepted call: prompt and completion tokens, reasoning tokens and cost in USD where it reports them |
| attempts | calls made for this paper: 1, or more when an answer did not parse or did not cover every candidate once |
