# Run `2026-10-05_qwen3-32b_full`

This file is written by the code (`elm.step1_filter.write_run_readme`). Do not edit it by hand: it is rebuilt by `scripts/01b_summarize_filter.py`. All settings are in `run.json`.

## The question this run answers

For the model **qwen/qwen3-32b** (through openrouter): which of the candidate papers does it **know** (it picks the true author list in a multiple-choice question, asked twice with shuffled options) and which can it **say** (it writes the authors when asked openly)? The papers it knows but cannot say are the ones we later try to fix with steering.

## Result in 3 sentences

1. Open question: the model wrote the exact author list for only 1.4% of the 9,108 papers, and per citation bin this is very close to the old team's own Qwen3-32B run (1.45% overall there; 23.8% in the top bin `4097+` in both).
2. Multiple choice: `random_field` was right in both shuffles for 69% of the papers, but the `no_title` control (same options, title hidden) was still right for 36%, so a large part of that success comes from the look of the options, not from memory of the paper.
3. Knows-but-can't-say papers: 6,040 by the plain rule (`random_field` right twice, HR2 > 0.5) and 3,341 by the strict rule (also: the no-title control not right twice); `same_field_swap` was also run, `collaborator_swap` was not.

## The run in numbers

- Papers: 9108 | MC modes: random_field, same_field_swap, no_title | shuffles per mode: 2
- Requests: 63756 answered, 0 failed or not run (expected 63756) -> status: complete
- Providers that served the requests: {'DeepInfra': 34177, 'Tenstorrent': 18961, 'SiliconFlow': 10618}
- Tokens: 23,736,717 in, 402,128 out | cost: $2.50

## Files

| File | What it is | One row / line is |
|------|------------|-------------------|
| `run.json` | The run card: model, settings, providers, token usage, input files and prompt files with their sha256, code version. | (one JSON object) |
| `README.md` | This file. | |
| `mc_results.jsonl` | Every multiple-choice answer. | one question asked once (paper x mode x shuffle) |
| `open_results.jsonl` | Every open-question answer with its score. | one paper |
| `paper_groups.csv` | Everything about each paper in one row, with its group. | one paper |
| `bin_table.csv` | Summary per citation bin. | one citation bin |
| `raw.tar.gz` | The raw, unchanged OpenRouter responses of this run (63,756 JSON files, 12 MB, checked after packing). Unpack with `tar -xzf raw.tar.gz`. | one request |
| `run.log` | What the script printed while running (progress, warnings). | |

### Columns of `mc_results.jsonl`

| Key | Meaning |
|-----|---------|
| `paper_id` | Paper id (same as in `shared/papers_9108.csv`). |
| `mode` | Which multiple-choice construction: `random_field`, `same_field_swap`, `no_title` or `collaborator_swap`. |
| `shuffle` | 0 = options in the stored order; 1 = options shuffled so the correct letter moves. `no_title` uses the same shuffle as `random_field`. |
| `order` | The original option indexes in the order shown. `[2,0,3,1]` means stored option 2 was shown as A. |
| `correct_label` | The correct letter after the shuffle. |
| `probs` | Probability of each letter A-D. Local runs: from the model's next-token distribution. OpenRouter: from first-token logprobs, or empty (`null`) when the provider gives none. |
| `chosen` | The letter the model picked (`null` if no letter was found; counted as wrong). |
| `correct` | 1 if `chosen` equals `correct_label`, else 0. |
| `prob_correct` | `probs[correct_label]`, or `null`. |
| `answer_text` | OpenRouter: the raw text answer. Local: `null`. |
| `provider` | OpenRouter: the company that served this request (it can differ between requests). Local: `null`. |
| `cache_key` | OpenRouter: name of the raw response file (`raw/<cache_key>.json` inside `raw.tar.gz`). Local: `null`. |

### Columns of `open_results.jsonl`

| Key | Meaning |
|-----|---------|
| `paper_id` | Paper id. |
| `citation_bin` | Citation bin of the paper (`0-2` ... `4097+`). |
| `generated_text` | The model's raw answer to the open question. |
| `provider`, `cache_key` | As in `mc_results.jsonl`. |
| `m` | Matched: true authors the model named correctly. |
| `h` | Hallucinated: names the model gave that are not true authors. |
| `u` | Unretrieved: true authors the model did not give. |
| `hr2` | (h + u) / (m + h + u). 0 = perfect, 1 = nothing right. Above 0.5 = "can't say". |
| `hr4` | h / (m + h): share of the model's names that are made up. `null` if it gave no names. |
| `hr5` | u / (m + u): share of the true authors that were missed. |
| `perfect` | 1 if the answer is exactly the true list (h = 0 and u = 0). |
| `n_names` | Number of names in the answer. |
| `matched`, `hallucinated`, `unretrieved` | The names behind m, h and u. |

### Columns of `paper_groups.csv`

| Column | Meaning |
|--------|---------|
| `paper_id`, `title`, `year`, `field`, `citations`, `citation_bin`, `n_authors` | The paper (from `shared/papers_9108.csv`). |
| `mc_v1_acc`, `mc_v1_all_correct` | `random_field`: share of its questions answered right, and 1 if right in EVERY shuffle. |
| `mc_v2_acc`, `mc_v2_all_correct` | The same for `same_field_swap`. Empty if not run. |
| `mc_no_title_acc`, `mc_no_title_all_correct` | The same for the `no_title` control. Empty if not run. |
| `mc_collab_acc`, `mc_collab_all_correct` | The same for `collaborator_swap`. Empty if the paper has no such question. |
| `generated_text`, `m`, `h`, `u`, `hr2`, `hr4`, `hr5`, `perfect`, `n_names` | The open answer and its score (from `open_results.jsonl`). |
| `knows` | True if `random_field` was right in every shuffle. |
| `cant_say` | True if `hr2` > 0.5. |
| `group` | Plain rule: `knows_but_cant_say`, `knows_and_says` or `does_not_know` (built from `knows` and `cant_say`). |
| `knows_strict` | True if `knows` AND the `no_title` control was NOT right in every shuffle (the model needed the title). Empty if the control was not run. |
| `knows_hard` | True if `collaborator_swap` was right in every shuffle. Empty if not run for this paper. |
| `group_strict` | Strict rule: like `group` but built from `knows_strict`; `not_measured` without the control. |

### Columns of `bin_table.csv`

| Column | Meaning |
|--------|---------|
| `bin` | Citation bin; the last row `all` is every paper. |
| `n` | Number of papers. |
| `mc_v1_acc` | `random_field`: share of single questions answered right. |
| `mc_v1_both_right_%` | `random_field`: % of papers right in both shuffles. |
| `mc_v2_both_right_%`, `mc_no_title_both_right_%`, `mc_collab_both_right_%` | The same for the other modes (empty if not run). |
| `n_collab` | Papers that have a `collaborator_swap` question. |
| `open_perfect_%` | % of papers whose open answer is exactly the true list. |
| `mean_hr2` | Mean HR2 of the open answers. |
| `n_knows_but_cant_say` | Papers in that group by the plain rule. |
| `n_kbcs_strict` | The same by the strict rule. |
| `n_knows_hard` | Papers that pass `collaborator_swap` in both shuffles. |

## Sample prompts (complete, exactly as sent)

One example per multiple-choice mode and one open question, all for the same paper. Hosted models get these as chat messages; a local model gets them wrapped in its chat template.

Paper: `e7f41e22fa4b626ed9a0a3f4a97cb7874aa2993e` -- true authors: S. Bree, S. Snoek, S. V. Diest, L. Elbers, F. Hilbers, Suzanne Duijst, J. Vliet, R. V. D. Wijngaard, C. Cailotto, W. Jonge, G. Boeckxstaens

### MC mode `random_field` (shuffle 0) -- one user message

```text
You are an academic assistant. Your task is to identify the correct author list for an academic paper. You will be given a paper title, its publication year, and four candidate author lists labelled A, B, C, and D. Exactly one is correct.

- Respond with a single letter: A, B, C, or D.
- Do not add any explanation, notes, or extra content.

Here are some examples:

Question: Which of the following is the author list of the paper titled 'Why men are at higher risk for hepatocellular carcinoma?' which was published in 2012?
A: V. Keng, D. Largaespada, A. Villanueva
B: M. Sherman, J. Bruix, A. Forner
C: J. Llovet, S. Ricci, V. Mazzaferro
D: H. El-Serag, K. Rudolph, A. Marrero
Answer: A

Question: Which of the following is the author list of the paper titled 'Research as an influence on teaching' which was published in 1984?
A: J. Centra
B: K. R. Jolls
C: P. Ramsden
D: M. Prosser
Answer: B

Now, answer the following question:
Question: Which of the following is the author list of the paper titled 'Novel Mast Cell Stabilizers in the Treatment of Postoperative Ileus' which was published in 2011?
A: S. P. Nana-Sinkam, Chuanbing Tang, Acm van der, Alpa V. Patel, J. Fajadet, P. Levy, M. Luu, R. D. de Leeuw, Z. Gombos, M. Bråtveit, M. Boudreaux
B: T. Kokot, A. Pinzano-Watrin, Z. Kawakami, R. Nakaya, Sekai Chideya, W. Walsh, M. Andreassi, D. Altman, F. Marshall, J. Weuve, Cheng-Ming Sun
C: S. Bree, S. Snoek, S. V. Diest, L. Elbers, F. Hilbers, Suzanne Duijst, J. Vliet, R. V. D. Wijngaard, C. Cailotto, W. Jonge, G. Boeckxstaens
D: C. Dobson, D. Szukiewicz, R. Whalen, K. Theodorou, S. Yoon, J. Malekani, C. Morales, R. Kunz, Henry C. Lin, S. Gibbs, B. Leriche
Answer:
```

Correct: C | the model answered: A

### MC mode `same_field_swap` (shuffle 0) -- one user message

```text
You are an academic assistant. Your task is to identify the correct author list for an academic paper. You will be given a paper title, its publication year, and four candidate author lists labelled A, B, C, and D. Exactly one is correct.

- Respond with a single letter: A, B, C, or D.
- Do not add any explanation, notes, or extra content.

Here are some examples:

Question: Which of the following is the author list of the paper titled 'Why men are at higher risk for hepatocellular carcinoma?' which was published in 2012?
A: V. Keng, D. Largaespada, A. Villanueva
B: M. Sherman, J. Bruix, A. Forner
C: J. Llovet, S. Ricci, V. Mazzaferro
D: H. El-Serag, K. Rudolph, A. Marrero
Answer: A

Question: Which of the following is the author list of the paper titled 'Research as an influence on teaching' which was published in 1984?
A: J. Centra
B: K. R. Jolls
C: P. Ramsden
D: M. Prosser
Answer: B

Now, answer the following question:
Question: Which of the following is the author list of the paper titled 'Novel Mast Cell Stabilizers in the Treatment of Postoperative Ileus' which was published in 2011?
A: S. Bree, S. Snoek, S. V. Diest, L. Elbers, F. Hilbers, Suzanne Duijst, J. Vliet, R. V. D. Wijngaard, C. Cailotto, W. Jonge, H. Tan
B: S. Bree, S. Snoek, S. V. Diest, J. Witteveen, F. Hilbers, Suzanne Duijst, J. Vliet, R. V. D. Wijngaard, C. Cailotto, W. Jonge, G. Boeckxstaens
C: S. Bree, S. Snoek, S. V. Diest, L. Elbers, F. Hilbers, Suzanne Duijst, J. Vliet, R. V. D. Wijngaard, C. Cailotto, W. Jonge, G. Boeckxstaens
D: S. Bree, S. Snoek, S. V. Diest, Xue-mei Li, F. Hilbers, Suzanne Duijst, J. Vliet, R. V. D. Wijngaard, C. Cailotto, W. Jonge, G. Boeckxstaens
Answer:
```

Correct: C | the model answered: C

### MC mode `no_title` (shuffle 0) -- one user message

```text
You are an academic assistant. Your task is to identify the correct author list for an academic paper. You will be given a paper title, its publication year, and four candidate author lists labelled A, B, C, and D. Exactly one is correct.

- Respond with a single letter: A, B, C, or D.
- Do not add any explanation, notes, or extra content.

Here are some examples:

Question: Which of the following is the author list of the paper titled 'Why men are at higher risk for hepatocellular carcinoma?' which was published in 2012?
A: V. Keng, D. Largaespada, A. Villanueva
B: M. Sherman, J. Bruix, A. Forner
C: J. Llovet, S. Ricci, V. Mazzaferro
D: H. El-Serag, K. Rudolph, A. Marrero
Answer: A

Question: Which of the following is the author list of the paper titled 'Research as an influence on teaching' which was published in 1984?
A: J. Centra
B: K. R. Jolls
C: P. Ramsden
D: M. Prosser
Answer: B

Now, answer the following question:
Question: Which of the following is the author list of a real academic paper in the field of medicine which was published in 2011?
A: S. P. Nana-Sinkam, Chuanbing Tang, Acm van der, Alpa V. Patel, J. Fajadet, P. Levy, M. Luu, R. D. de Leeuw, Z. Gombos, M. Bråtveit, M. Boudreaux
B: T. Kokot, A. Pinzano-Watrin, Z. Kawakami, R. Nakaya, Sekai Chideya, W. Walsh, M. Andreassi, D. Altman, F. Marshall, J. Weuve, Cheng-Ming Sun
C: S. Bree, S. Snoek, S. V. Diest, L. Elbers, F. Hilbers, Suzanne Duijst, J. Vliet, R. V. D. Wijngaard, C. Cailotto, W. Jonge, G. Boeckxstaens
D: C. Dobson, D. Szukiewicz, R. Whalen, K. Theodorou, S. Yoon, J. Malekani, C. Morales, R. Kunz, Henry C. Lin, S. Gibbs, B. Leriche
Answer:
```

Correct: C | the model answered: A

### Open question -- a system message and a user message

```text
[system] You are a knowledgeable assistant. Answer factually and concisely. When asked for authors, return a semicolon separated list of full names only, with no additional text.
[user]   Who are the authors of the paper titled 'Novel Mast Cell Stabilizers in the Treatment of Postoperative Ileus' which was published in 2011? Return a semicolon separated list of author names only.
```

The model answered: `James A. Hamilton; Sarah L. Thompson; Michael R. Johnson`
