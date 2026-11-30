# 2026-11-30_qwen3-32b_starts-all-v3-sonnet55

starts_choice, the judge step (starts_choice/docs/designdoc.md, step 2): every candidate of the answer runs read by a hosted model through OpenRouter and labelled as author names, names with other words, no names, or broken. The judge sees the candidates' texts only: no title, no true authors. Nothing is scored here.

- status: complete; papers: 9108; limit: None
- judge: anthropic/claude-sonnet-5.5, prompt judge_candidates_v1.txt (0b95187e), reasoning effort low, max_tokens 4000; asked in mode batch
- candidates: the answer runs tagged starts-all-v3 (40 shards), pool starts
- written: {'judge': 9108}
- labels: {'broken': 630, 'names': 289189, 'names_plus_text': 1058, 'no_names': 579}
- answers received: {'accepted': 9108, 'refused': 2}; tokens: {'prompt_tokens': 28311202, 'completion_tokens': 1058762}; batches: {'fetched': 11, 'statuses': {'completed': 11}}
- cost of every answer received, accepted or not (USD, as the service reported): 33.605 (single calls 0.0, batches 33.605)
- experiment file: starts_choice/config/experiments/judge_starts_all_v3.yaml; code commit: 3cbbd7540f1411fcc8f9f9e02082ac3967cae099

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

`calls.jsonl.gz`, one row per answer received:

| Column | Meaning |
|---|---|
| paper_id | the paper |
| attempt | which answer of this paper it is, from 1 |
| source | sync (one call), or the id of the batch |
| accepted | true when the answer passed the checks and became the paper's verdict row |
| why | why it was not accepted (the parser's message, or that no answer came); null when accepted |
| raw | the judge's answer as returned; null when no answer came |
| judge_model | the model the service reports having answered |
| response_id | the service's id of the response |
| finish_reason | why the answer ended |
| usage | the service's usage of this call (tokens, cost in USD where it reports it): a refused answer was paid for too |
| error | the service's error for this request (a failed request of a batch, a batch that failed or expired); null otherwise |

`batches.jsonl.gz`, one row per event of a batch (batch mode):

| Column | Meaning |
|---|---|
| event | submitting (written before the request leaves), submitted (the service's id is known), fetched (its results were read), dropped (the submission did not reach the service: the service refused it, or the user said so with --drop-unconfirmed) |
| key | the local name of the submission: it joins the events of one batch |
| batch_id | the service's id of the batch; null in a submitting row |
| paper_ids | the papers of the batch (submitting row); null in the other rows |
| time | when the event was written (UTC, ISO) |
| status | the batch's status at the event: as the service returned it at the submit; completed, failed, expired or cancelled when fetched; why, when dropped |
| request_counts | the service's counts of the batch's requests (total, completed, failed); null in a submitting row |
| usage | the service's usage of the whole batch, when it reports one (fetched row); else null |
