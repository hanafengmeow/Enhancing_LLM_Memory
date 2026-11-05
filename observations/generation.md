# Generation: the model's own open answers

Greedy and sampled answers, number of names, invented names, temperature, coverage across samples, tool use. Format
and rules: [README.md](README.md).

### 2026-11-04 first-name-probability-vs-greedy-v3
- What was seen: the read of first-name-probability-vs-greedy-corrected on the runs made with 5f055f0 (a first segment counts only when the panel reads it as exactly one name, 'Iqbal, S.' = 'S. Iqbal' included; a segment the panel splits into several names no longer counts). For the 5,409 known papers with a wrong greedy first name: the true first author first in some sample for 302 (5.6%, 30 at T=0.7) and 740 (13.7%, 100 at T=1.3 no cut); any true author first: 690 (12.8%) and 1,357 (25.1%). T=0.7: 272 papers with both probabilities, median log10 ratio -0.21, quartiles -0.57 and +0.30, 105 above 0, 153 at or above log10(0.5); medians of p(greedy first) 0.022 (4,770 papers) and 0.020 (4,522 wrong-first), of the sampled true first author 0.037. T=1.3: 423 with both, median -1.01, quartiles -1.91 and -0.35, 47 above 0, 94 at or above log10(0.5); p(greedy first) 0.099 (2,128) and 0.086 (1,912); the sampled true first author 0.0091, 10th percentile 0.00007. First-name probability covered by the distinct first names: median 10.4% (17 names) and 7.5% (93 names). Per bin (T=1.3): 5.1% in 0-2, 4.3-8.0% in 3-4 to 65-128, 12.6% in 129-256, 15.6% in 257-512, 21.2% in 513-1024, 27.5% in 1025-2048, 34.3% in 2049-4096, 52.2% in 4097+. Samples without a first name (known, T=0.7 / T=1.3): naming nobody 0.3% / 0.6%, not one name 0.6% / 3.5%, cut before any ';' 0.02% / 0.4%.
- Data: analysis/data/runs/first_name/2026-11-04_qwen3-32b_t07-v3/ and _t13-v3/ (summary.csv, papers.csv); the sources of the two entries below.
- Reproduce: analysis/scripts/first_name/run.py --exp first_name_t07.yaml --tag t07-v3; --exp first_name_t13.yaml --tag t13-v3.
- Checked: recomputed by caa-next (2026-11-04); the review of fbeac6f..fe5a4c2 predicted 294 -> 302 and 726 -> 742 for the reorder fix (742 before the several-names exclusion).
- Not measured: as the entries below; a 'Surname, Given' name the panel splits in two ('Falagas, M. E.') is not one name and is left out.
- Tags: first name, sampling, T=0.7, T=1.3, known, citation bins, log p
- See also: generation.md 2026-11-04 first-name-probability-vs-greedy-corrected (superseded by this entry; the differences are within 16 papers); generation.md 2026-11-04 greedy-first-name-chain

### 2026-11-04 first-name-probability-vs-greedy-corrected
- What was seen: the entry first-name-probability-vs-greedy below, recomputed on the runs made with the code-review fixes (d57b8e4, which the rebase before the push renamed 0680846, the same content: a 'Surname, Given' first name is one segment, no longer dropped as a preamble; the paper sets of the medians named exactly). For the 5,409 known papers whose Step 1 greedy first name matches no true author, the true first author is written first in at least one of the 30 T=0.7 samples for 294 (5.4%) and of the 100 T=1.3 no-cut samples for 726 (13.4%); any true author first: 676 (12.5%) and 1,336 (24.7%). T=0.7: the greedy first name is among the sampled first names for 4,770 of the 5,660 known papers with a greedy first name (median probability 0.022; over the 4,522 of them with a wrong greedy first name, 0.020); where the true first author and the greedy first name are both sampled (267 papers), the median log10 of p(true first author) / p(greedy first name) is -0.22, quartiles -0.60 and +0.30, 103 above 0, 150 at or above log10(0.5); the sampled true first author's probability has median 0.037. T=1.3: the greedy first name is sampled for 2,128 of 5,660 (median 0.099; over the 1,912 wrong-first ones 0.086); 418 papers with both, median log10 ratio -1.02, quartiles -1.91 and -0.34, 46 above 0, 93 at or above log10(0.5); the sampled true first author's probability has median 0.0092 and 10th percentile 0.00008. The distinct first names of a known paper cover a median 10.3% (T=0.7, median 17 names) and 7.5% (T=1.3, median 93 names) of the first-name probability. Per bin (T=1.3, true first author first at least once, of the wrong-first papers): 4.7% in bin 0-2, 4.3-8.1% in bins 3-4 to 65-128, 12.2% in 129-256, 15.3% in 257-512, 21.0% in 513-1024, 27.3% in 1025-2048, 33.1% in 2049-4096, 49.3% in 4097+. Samples without a first name (known): naming nobody 0.3% / 0.6%, a preamble 1.4% / 3.7%, cut before any ';' 0.02% / 0.4% (T=0.7 / T=1.3).
- Data: analysis/data/runs/first_name/2026-11-04_qwen3-32b_t07-v2/ and _t13-v2/ (summary.csv, papers.csv); the sources of the entry below.
- Reproduce: analysis/scripts/first_name/run.py --exp first_name_t07.yaml --tag t07-v2; --exp first_name_t13.yaml --tag t13-v2.
- Checked: recomputed by caa-next (2026-11-04); the review of 89e30a7..fbeac6f recomputed the first version's counts and found the three paper-set errors corrected here.
- Not measured: as below; a 'Surname, Given' first name is scored as the panel scores it (two names, so the true first author written that way matches at L5 only and is not counted).
- Tags: first name, sampling, T=0.7, T=1.3, known, citation bins, log p
- See also: generation.md 2026-11-04 first-name-probability-vs-greedy-v3 (supersedes this entry); generation.md 2026-11-04 first-name-probability-vs-greedy (superseded: 4,522 was the wrong-first count, the median 0.022 is over 4,770; 0.099 is over 2,128, the wrong-first median is 0.086; bins 3-128 are 4-8%, not 6-8%); generation.md 2026-11-04 greedy-first-name-chain

### 2026-11-04 first-name-probability-vs-greedy
- What was seen: for the 5,409 known papers whose Step 1 greedy first name matches no true author, the true first author is written first in at least one of gen-select's 30 T=0.7 (top-p 0.8, top-k 20) samples for 294 papers (5.4%) and in at least one of the 100 T=1.3 no-cut samples for 724 (13.4%); any true author first: 676 (12.5%) and 1,334 (24.7%). The probability of a first name (its tokens' log p summed, the ';' or end token included, summed over its token sequences) is the same quantity in both runs. T=0.7: where both are sampled (267 papers) the median log10 of p(true first author) / p(greedy first name) is -0.22, quartiles -0.60 and +0.30; 103 of 267 above 0; the greedy first name's probability has median 0.022 (quartiles 0.006, 0.083) over the known papers where it was sampled (4,522 of 5,660); the true first author's, median 0.037. T=1.3: 416 papers with both, median log10 ratio -1.01, quartiles -1.90 and -0.34, 46 above 0; the greedy first name is among the sampled first names for 1,912 of 5,409 (median probability 0.099); the sampled true first authors' probability has median 0.0094 and 10th percentile 0.00008. The distinct first names of a known paper cover a median 10.2% (T=0.7, median 17 names) and 7.4% (T=1.3, median 92 names) of the first-name probability. Per bin (T=1.3, true first author seen first at least once, greedy wrong): 4.7% in bin 0-2, 6-8% in bins 3-128, 12-15% in 129-512, 21-27% in 513-2048, 33% in 2049-4096, 49% in 4097+. The log p of one first name written by the same tokens in two batches differs by up to 0.12 nats at the 90th percentile of papers (0.68 at most).
- Data: analysis/data/runs/first_name/2026-11-04_qwen3-32b_t07/ and _t13/ (summary.csv, papers.csv); gen_select sample runs 2026-10-28_qwen3-32b_t07-p08-k20-shards4 and 2026-10-29_qwen3-32b_t13-nocut-n100 (Qwen3-32B, the Step 1 prompt); greedy answers of filter/2026-10-15_qwen3-32b_v3-measure-a100; groups of label/2026-10-18_qwen3-32b_v3; matches at L1-L4 by the panel.
- Reproduce: analysis/scripts/first_name/run.py --exp first_name_t07.yaml and first_name_t13.yaml.
- Checked: recomputed by caa-next (2026-11-04).
- Not measured: the probability of a true first author that no sample wrote first (below the sampled ones); the ratio where the greedy first name was not sampled.
- Tags: first name, sampling, T=0.7, T=1.3, known, citation bins, log p
- See also: generation.md 2026-11-04 first-name-probability-vs-greedy-corrected (corrects this entry's paper sets); generation.md 2026-11-04 greedy-first-name-chain; internals.md 2026-10-22 e6-pre-post-name

### 2026-11-04 greedy-first-name-chain
- What was seen: among the 5,622 known papers whose Step 1 greedy answer has two or more names, the first name matches a true author in 248; of those 248, 25.0% have at least one more true name after the first and 8.1% of their later names are true; of the other 5,374, 5.4% and 1.5% (difference of the shares 0.196, 95% bootstrap over papers 0.142 to 0.251). Within citation bins with at least 20 papers of the first kind: 1025-2048 26.4% vs 10.9% (53 papers), 2049-4096 44.1% vs 11.5% (34), 257-512 27.6% vs 6.2% (29), 513-1024 16.7% vs 8.3% (48), 129-256 4.5% vs 4.6% (22). Unknown papers: 11 with a true first name, 18.2% vs 1.1% (interval -0.012 to 0.443).
- Data: analysis/data/runs/first_name/2026-11-04_qwen3-32b_t07/greedy_chain.csv and greedy_chain_bins.csv; Step 1 greedy answers of filter/2026-10-15_qwen3-32b_v3-measure-a100 (open question, Qwen3-32B), groups of label/2026-10-18_qwen3-32b_v3; a later name counts as true through m minus first_is_any_true.
- Reproduce: analysis/scripts/first_name/run.py --exp first_name_t07.yaml (chain.py).
- Checked: recomputed by caa-next (2026-11-04).
- Not measured: whether a true first name raises the later names' truth on the same paper (this compares different papers; Zhiqi's teacher-forced chain is the within-paper version, internals.md 2026-11-01 jlens-author-chain).
- Tags: Step 1, greedy, first name, known, citation bins
- See also: internals.md 2026-11-01 jlens-author-chain; internals.md 2026-10-22 e6-pre-post-name

### 2026-11-01 neighbour-search-tool-use
- What was seen: given an optional external search tool, the model always uses it on our authorship questions; on other knowledge, such as physics, it sometimes does not.
- Data: a neighbouring group's result, relayed by the bipo session on 2026-11-01; model and question set not stated.
- Reproduce: unknown.
- Checked: their claim (neighbouring group); source document not named.
- Not measured: anything on our runs.
- Tags: tool use
- See also: recognition.md 2026-11-01 neighbour-self-confidence

### 2026-11-01 coverage-greedy-miss
- What was seen: the share of papers whose greedy answer names no true author but at least one of the first k sampled answers does: 23.6% (T=0.7, k=30), 29.8% (T=0.7, k=70), 26.5% (T=1.0, k=30), 32.2% (T=1.0, k=50).
- Data: gen_select/data/runs/sample/2026-10-28_qwen3-32b_t07-p08-k20-shards4 (T=0.7, top-p 0.8, top-k 20) and gen_select/data/runs/sample/2026-10-28_qwen3-32b_t10-nocut (Minyan's answers, T=1.0, no cut); all 9,108 papers; matcher L1-L4.
- Reproduce: gen-select's scratch script quick_k2.py (outside the repo; the Google Doc Result tab, Table 1).
- Checked: recomputed by gen-select (2026-11-01).
- Not measured: the chance rate (the same best-of-k against another paper's authors); known papers alone.
- Tags: sampling, temperature, coverage
- See also: generation.md 2026-10-26 minyan-sample-coverage; selection.md 2026-11-01 top-list-per-100

### 2026-10-26 minyan-sample-coverage
- What was seen: 50, 100 and 200 samples reach 24%, 30% and 36% of true authors; the topic baseline 2%, 3%, 4%. On known papers, 42% (2,625 of 6,179) have a true author that some of 50 samples names and the default answer misses.
- Data: Minyan's slide 15 in the deck "Capstone-Research result"; 1,023-paper subset for the sample sweep; her labels.
- Reproduce: her runs, not in our repo.
- Checked: their claim (Minyan).
- Not measured: on split v3 with our labels.
- Tags: sampling, coverage
- See also: generation.md 2026-11-01 coverage-greedy-miss

### 2026-10-15 step1-matches-prior
- What was seen: Step 1 names 1,193 true authors over 9,108 papers against 1,202 in the old team's Qwen3-32B run; mean HR2 0.970 against 0.969.
- Data: data/runs/filter/2026-10-15_qwen3-32b_v3-measure-a100; Qwen3-32B bf16, A100; open question, greedy, 96 tokens.
- Reproduce: sum of M and mean of HR2 over the run's open answers.
- Checked: read in HANDOFF.md, not recomputed.
- Not measured: -
- Tags: Step 1, baseline
- See also: -
