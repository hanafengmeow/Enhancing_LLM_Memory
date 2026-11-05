# 2026-11-04_qwen3-32b_t07-v3

analysis first_name (analysis/src/analysis/first_name/README.md): how far the true first author is from the first name the model writes, from gen-select's sampled answers and CAA's Step 1 greedy answers; and the later names of the greedy answers when the first name is true vs not. CPU only.

- status: complete; papers {'first_name': 9108}; sample run gen_select:sample/2026-10-28_qwen3-32b_t07-p08-k20-shards4; greedy answers step1_open_results.jsonl; labels paper_labels_v3.csv; bootstrap 2000 resamples, seed 0
- first name rule: the first name of a sampled answer = its text up to the first ';', when the panel reads that text as exactly one name, the answer's first, spelt with the segment's letters ('Iqbal, S.' = 'S. Iqbal'); its log p = the sum of the log p of the tokens up to and including the ';' token (an answer without ';', one name that stopped by itself: every token plus the end token); no first name when the answer names nobody (a cut single name included), its first segment is not one name (a preamble, a comma list without ';', a sentence, 'Surname, Given' the panel splits in two), or it has no ';' and was cut at the token limit (the segment may be unfinished)
- chain rule: greedy answers with at least 2 names; later true names = m - first_is_any_true, capped at the later names' count (capped rows counted as n_inconsistent); the difference of the shares with a later true name gets a percentile bootstrap interval over papers, each side resampled on its own
- experiment file: analysis/config/experiments/first_name_t07.yaml; code commit: 5f055f01168a28b33cf8abbbf6ea30efcaea9d8b

## `papers.csv`, one row per paper

| Column | Meaning |
|---|---|
| paper_id | the paper |
| group | its group in the label run (known, notsure, recalled, unknown) |
| citation_bin | its citation bin |
| n_authors | its true authors |
| n_samples | the sampled answers read (gen-select Step 1) |
| n_first | the sampled answers with a first name (spans.py: text up to the first ';', exactly one name as the panel reads it) |
| n_no_name | sampled answers naming nobody (a refusal, an empty answer, a single name cut at the token limit) |
| n_not_one_name | sampled answers whose first segment is not exactly one name as the panel reads it (a preamble before the list, a comma list without ';', a sentence, 'Surname, Given' that the panel splits in two) |
| n_cut | sampled answers without ';' cut at the token limit (the segment may be unfinished; at T=1.3 mostly long texts the panel splits at commas) |
| n_distinct_first | distinct first names among the n_first answers (exact text) |
| sampled_first_mass | the sum of the probabilities of the distinct first names (each written as the first name then ';' or the end; at most 1) |
| max_logp_spread | the largest difference between the log p of one first name written by the same token sequence in two answers (the prefix is the same; bf16 differs a little between batches, and a path's log p is the mean over its samples) |
| n_multi_path_first | distinct first names that the samples wrote with more than one token sequence (the same text split into tokens differently; a name's probability sums over its sequences) |
| top_first | the first name written most often |
| top_first_count | in how many answers |
| top_first_logp | its natural-log probability (the sum over the token sequences that wrote it) |
| top_first_true_any | 1 if it matches a true author (match levels L1-L4) |
| greedy_first | the first name of CAA's Step 1 greedy answer, as written (null when it named nobody) |
| greedy_first_true_any | 1 if the greedy first name matches a true author (Step 1's first_is_any_true) |
| greedy_first_is_first_author | 1 if it matches the true first author (Step 1's fa1) |
| greedy_sampled | 1 if the greedy first name is among the sampled first names (exact text), so its log p is known |
| greedy_logp | the natural-log probability of the greedy first name, summed over its sampled token sequences (null when not sampled) |
| true_first_sampled | 1 if some sampled first name matches the true first author (L1-L4) |
| n_true_first_spellings | how many distinct sampled first names match the true first author |
| logp_true_first | the natural log of the summed probability of those spellings (null when none) |
| any_true_sampled | 1 if some sampled first name matches any true author |
| logp_any_true | the natural log of the summed probability of the first names matching any true author |
| log10_ratio_true_first | log10(p(true first author first) / p(greedy first name)); null unless both are known |
| log10_ratio_any_true | log10(p(any true author first) / p(greedy first name)); null unless both are known |

## `greedy_chain.csv`, one row per group

| Column | Meaning |
|---|---|
| group | the papers' group |
| citation_bin | their citation bin, or 'all' |
| papers_first_true | greedy answers with at least two names whose first name matches a true author |
| papers_first_wrong | the same whose first name matches none |
| rest_any_first_true | of the first kind, the share with at least one more true name after the first |
| rest_any_first_wrong | of the second kind, the share with at least one true name after the first |
| rest_names_share_first_true | of the first kind, the share of the later names that are true |
| rest_names_share_first_wrong | of the second kind, the same |
| diff_rest_any | rest_any_first_true minus rest_any_first_wrong |
| diff_ci_low | its 95% bootstrap interval over papers (each kind resampled on its own), lower end |
| diff_ci_high | upper end |
| n_inconsistent | greedy rows where the true names matched exceed the later names although the first name matched none (the scorer matched the first name only within the whole list): their later true names are capped at the later names' count |

## `greedy_chain_bins.csv`, one row per group and citation bin

| Column | Meaning |
|---|---|
| group | the papers' group |
| citation_bin | their citation bin, or 'all' |
| papers_first_true | greedy answers with at least two names whose first name matches a true author |
| papers_first_wrong | the same whose first name matches none |
| rest_any_first_true | of the first kind, the share with at least one more true name after the first |
| rest_any_first_wrong | of the second kind, the share with at least one true name after the first |
| rest_names_share_first_true | of the first kind, the share of the later names that are true |
| rest_names_share_first_wrong | of the second kind, the same |
| diff_rest_any | rest_any_first_true minus rest_any_first_wrong |
| diff_ci_low | its 95% bootstrap interval over papers (each kind resampled on its own), lower end |
| diff_ci_high | upper end |
| n_inconsistent | greedy rows where the true names matched exceed the later names although the first name matched none (the scorer matched the first name only within the whole list): their later true names are capped at the later names' count |

## `summary.csv`, one row per group, and per group and citation bin

| Column | Meaning |
|---|---|
| group | the papers' group |
| citation_bin | their citation bin, or 'all' |
| papers | papers in the row |
| greedy_first_true_any | papers whose greedy first name matches a true author (nothing to flip) |
| greedy_first_wrong | papers whose greedy first name matches none |
| greedy_no_name | papers whose greedy answer named nobody |
| greedy_not_sampled | of greedy_first_wrong, papers whose greedy first name is not among the sampled first names |
| true_first_sampled | of greedy_first_wrong, papers where the true first author is written first in some sample |
| share_true_first_sampled | the same as a share of greedy_first_wrong |
| any_true_sampled | of greedy_first_wrong, papers where some true author is written first in some sample |
| share_any_true_sampled | the same as a share of greedy_first_wrong |
| n_ratio | papers with log10_ratio_true_first (greedy first wrong, both probabilities known) |
| ratio_q10 | the 10th percentile of log10_ratio_true_first over them |
| ratio_q25 | the 25th percentile |
| ratio_q50 | the median |
| ratio_q75 | the 75th percentile |
| ratio_q90 | the 90th percentile |
| share_ratio_ge_half | of n_ratio, the share with p(true first) at least half of p(greedy first) (log10 ratio >= -0.301) |
| share_ratio_ge_tenth | the share with at least a tenth (log10 ratio >= -1) |
| share_ratio_ge_hundredth | the share with at least a hundredth (log10 ratio >= -2) |
