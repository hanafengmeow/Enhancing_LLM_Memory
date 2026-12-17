# 2026-12-16_mistral-small-3.2-24b_starts-all-v3-readers

starts_choice, the judge step (designdoc.md, step 2), READ BY CLAUDE SUBAGENTS, not by the paid judge (judge/readers.py, 2026-12-16): a candidate the rule judge/screen.py clears as a clean list of names is labelled names; every other was read by a reader (texts only: no title, no true authors) and given one of the paid judge's four labels, same definitions. The paid judge's verdict columns: the lists step reads this run like a paid one.

- status: complete; papers: 9108; limit: None
- rule: screen_v1; readers: claude-haiku-5-5, instructions judge_readers_v1.txt (f0ca0283); batches of at least 300 candidates, whole papers
- candidates: the answer runs tagged starts-all-v3 (40 shards), pool starts
- written: {'judge': 9108}; batches: 63
- labels: {'broken': 125, 'names': 290922, 'names_plus_text': 300, 'no_names': 109}
- sources: {'rule': 272515, 'reader': 18941}; labels by source: {'reader:broken': 125, 'reader:names': 18407, 'reader:names_plus_text': 300, 'reader:no_names': 109, 'rule:names': 272515}
- experiment file: starts_choice/config/experiments/judge_readers_starts_all_v3_mistral24b.yaml; code commit: d66fcc03982ad269d1f834174e32054883f5dcb6

## Columns

`verdicts.jsonl.gz`, one row per paper:

| Column | Meaning |
|---|---|
| paper_id | the paper |
| pool | the pool of the candidates (the answer runs') |
| n_candidates | the candidates judged: the paper's whole pool, in order |
| labels | per candidate (in the pool's order) its label: names = a list of author names and nothing else; names_plus_text = a list of author names and other words (an opening sentence, a remark, text in another language); no_names = no author names: the authors are said to be unknown, more information is asked for, or it is about something else; broken = not usable as names: a degenerate repetition, a fragment that is no name, gibberish |
| names | per candidate: for names_plus_text the author names the judge read out of the text, as written, in order; else null |
| raw | the judge's answer as returned (the JSON text), unparsed |
| judge_model | the model the service reports having answered |
| response_id | the service's id of the response |
| finish_reason | why the judge's answer ended (stop; length = cut at max_tokens, which the parse then refuses) |
| usage | the service's usage of the accepted call: prompt and completion tokens, reasoning tokens and cost in USD where it reports them |
| attempts | answers received for this paper up to the accepted one: 1, or more when an answer did not parse or did not cover every candidate once |
| source | how the accepted answer was asked: sync (one call), or the id of the batch it came back in |
| label_sources | per candidate: rule (cleared by screen.py as a clean list of names, labelled names) or reader |
| n_names | candidates labelled names |
| n_names_plus_text | candidates labelled names_plus_text |
| n_no_names | candidates labelled no_names (the model said it does not know, asked for more, or wrote no name) |
| n_broken | candidates labelled broken |
| n_cleared | candidates cleared by the rule |
| n_read | candidates read by a reader |

`readers.jsonl.gz`, one row per candidate a reader read:

| Column | Meaning |
|---|---|
| paper_id | the paper |
| candidate | the candidate's place in the paper's pool, from 0 |
| batch | the batch it was read in |
| item | its item number in the batch |
| text_sha256 | the sha256 of the text the reader was given |
| label | the label the reader wrote |
| names | the names read out of a names_plus_text text; else null |
| raw | the reader's line |
