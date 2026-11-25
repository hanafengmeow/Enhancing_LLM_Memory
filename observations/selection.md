# Selection: choosing among candidates

Counting, token probability, multiple choice over own lists or names, ties. Format and rules: [README.md](README.md).

### 2026-11-25 choose-lists-prompt2
- What was seen: the first try of the lists question (455 papers, 5% of every citation bin; every distinct list of the 50 T=1.0 answers as an option, at most 50; seed 42; 3 orders; 1,365 questions) asked again with only the prompt changed (mc_choose_lists_v2.txt: the two examples' true list at 3 and 4 instead of 1 and 2, "a single number from 1 to {n}", the order said to be random). Answers "1": 459 -> 315 (33.6% -> 23.1%; chance about 2.2%); "2": 126 -> 73 (9.2% -> 5.3%); "3": 48 -> 56; "4": 13 -> 16. Same answer under both prompts in 762 of 1,365 questions; "1" -> another number in 187, another -> "1" in 43. Questions whose chosen list names at least one true author: 129 -> 123 (100 in both). Per paper (mean over the 3 orders), HR2 chosen 0.970 -> 0.971; recall (1 - HR2) new - old -0.03 points [-0.37, +0.31] (95% bootstrap over papers); M +0.004 [-0.013, +0.021]; H +0.08 [-0.05, +0.20]. Greedy HR2 on these papers 0.973, the most probable list 0.968, best of the options 0.902.
  Raw case read: the 1998 HIV DNA-vaccine trial (651 citations, 13 true authors), order 1 of 50 options: old prompt "1" (no true author, 15 made-up names), new prompt "2" (D. Weiner matched, 10 made-up). Of the 187 questions moved off "1", the new pick names more true authors in 10 and fewer in 6.
- Data: gen_select/data/runs/choose/2026-11-25_qwen3-32b_t10-nocut-first50-lists-frac05-prompt2 (code fa52bae, H200, hq 103) against choose/2026-11-04_qwen3-32b_t10-nocut-first50-lists-frac05; both read with the round reader (scratch, the same as 2026-11-14 choose-lists-names-all-papers).
- Reproduce: gen_select/scripts/choose/run.py --exp choose_lists_t10_nocut_first50_frac05_prompt2.yaml.
- Checked: both runs' answers read and scored by gen-select (2026-11-25).
- Not measured: the new prompt on the short menus (top 20 / 30 lists) or on the names question; where in the 50 options the true lists sat.
- Tags: position bias, prompt, lists question, first try
- See also: 2026-11-14 choose-lists-names-all-papers

### 2026-11-18 prefix-screening-round
- What was seen: on the 566 known tune questions, starting from the stored 32 forced-start answers (eligible starts 1-32), the next 24 eligible starts (33-56) were continued to 16-token prefixes cut at the first ";", scored by the prefix's forward mean; three policies continued 8 each (score: top forward mean; novelty: first names unseen in the pool first; random); ordinary stored samples from index 32 were taken until their tokens reached the score arm's. Audit: ordinary short of the budget on 0 of 566, median gap -70 tokens, mean overshoot 69 (mean budget about 6,180); the novelty rule changed 1.6 of 8 choices on average and something on 78% of questions; 20.3 of 24 first names unseen in the pool on average; bank actions 13,371 delimiter, 121 cap, 92 eos, 269 split. Results (new: true identities in the arm's additions absent from the pool; final: the answer with the highest forward sum among pool + additions):

  | Arm | new | questions gaining one | final M | final H | new identities delivered |
  |---|---|---|---|---|---|
  | pool alone | 0 | 0 | 86 | 1,519 | 0 |
  | score | 24 | 22 | 88 | 1,521 | 0 |
  | novelty | 27 | 24 | 85 | 1,508 | 0 |
  | random | 22 | 21 | 87 | 1,518 | 0 |
  | ordinary (equal tokens) | 84 | 67 | 93 | 1,452 | 5 |

  Paired per question, 95% author-block intervals: new identities score - random +0.004 [-0.014, +0.021]; novelty - score +0.005 [-0.007, +0.018]; score - ordinary -0.106 [-0.145, -0.069]; novelty - ordinary -0.101 [-0.139, -0.062]; random - ordinary -0.110 [-0.147, -0.072]; final M score - ordinary -0.009 [-0.032, +0.012]; final H score - ordinary +0.122 [+0.051, +0.205]. First name a true author among chosen prefixes: score 46 of 4,528, random 43 of 4,528, novelty 13 of 4,528; whole bank 114 of 13,584. Final-selector scoring tokens: ordinary 3.26 million, score 0.60 million.
  Raw cases read (method-v4, checked against the initial pool's matches after Codex's correction of 2026-11-18): hepatitis C epidemiology, Holmberg absent from the pool, new under score and under ordinary; YMnO3 film growth, Blamire new under score only, not delivered (a pool answer kept); HIV test and treat, the pool already names Pillay, Orne-Gliemann, Newell and Bärnighausen, score adds none, ordinary adds Tanser and de Oliveira, neither delivered; pain perception genetics, the pool already names Diatchenko, Nackley, Slade, Belfer and Maixner, score adds none, ordinary adds M. Max, not delivered.
- Data: experimental/data/runs/prefix/2026-11-18_qwen3-32b_known-tune-prefix (bank, additions, ordinary, scores, costs; code c163294; hq 102) and prefix/2026-11-18_qwen3-32b_known-tune-prefix-read (summary.csv, questions.csv, prefixes.csv; Slurm 11969633); upstream routes/2026-11-17_qwen3-32b_known-tune-all-bins; input prefix/papers.jsonl.
- Reproduce: experimental/scripts/prefix/run.py --exp prefix.yaml; experimental/scripts/prefix/read.py --run prefix/2026-11-18_qwen3-32b_known-tune-prefix.
- Checked: both runs' tables and the bank, additions and ordinary files read by method-v4 (2026-11-18).
- Not measured: other bank sizes or prefix lengths; a choice selector over the additions; wall time per arm (only per phase).
- Tags: feedback, prefix screening, forced starts, ordinary sampling, equal compute, novelty, delivery
- See also: 2026-11-18 routes-all-bins-known-tune; 2026-11-18 forced-start-value-read

### 2026-11-18 entity-vote-stored-pools
- What was seen: on the 566 known tune questions (greedy: 49 true authors, 2,524 unmatched names), the names pooled over a stored pool's branches (key surname + first initial, once per branch; per distinct text as a sensitivity), returned by a fixed rule, against whole-answer selectors on the same pool. True authors M and unmatched names H summed over the questions; paired differences per question with 95% author-block intervals:

  | Pool | Method | M | H | empty | M vs choice | H per question vs choice |
  |---|---|---|---|---|---|---|
  | ordinary@8 | choice | 96 | 2,706 | 0 | -- | -- |
  | ordinary@8 | names in >= 25% of branches | 93 | 1,407 | 15.4% | -0.005 [-0.037, +0.025] | -2.30 [-2.59, -2.02] |
  | ordinary@8 | top 3 names | 83 | 1,611 | 0 | -0.023 [-0.055, +0.007] | -1.94 [-2.23, -1.64] |
  | starts@8 | choice | 116 | 2,516 | 0 | -- | -- |
  | starts@8 | names in >= 25% of branches | 100 | 1,984 | 9.9% | -0.028 [-0.062, +0.007] | -0.94 [-1.19, -0.70] |
  | starts@8 | top 3 names | 80 | 1,618 | 0 | -0.064 [-0.103, -0.026] | -1.59 [-1.87, -1.32] |
  | starts@8 | forward sum (whole answer) | 90 | 1,682 | 0 | -0.046 [-0.081, -0.011] | -1.47 [-1.70, -1.24] |

  Names in >= 50% of branches: empty on 68-86% of questions, M 17-40. Pools of 32: best vote top 3, M 92 (ordinary) and 97 (starts) against forward sum 75 and 86. Name level, questions with matched and unmatched names (126-238 per pool): votes rank matched names above unmatched ones at AUC 0.67-0.75; the best forward mean of a branch naming them, on the same names, 0.69-0.76; votes minus forward -0.011 to -0.026, intervals covering 0; every pooled name carried a forward score.
  Raw cases read (method-v4, ordinary@8, >= 25% against choice): Hsp104 chaperones, Lindquist 5 and Glover 3 votes, both returned (choice 1); spiral waves in cardiac muscle, Keener 4, Fox 3, Winfree 3 above Davidenko and Jalife 2 each (vote 2 true of 5, choice 3 of 5); shoulder kinematics, every name once in 8 branches, vote empty (choice had Ludewig); HIV test and treat, the top-voted Bekker 8, Boulle 5, Wood 5 all unmatched.
- Data: experimental/data/runs/routes/2026-11-17_qwen3-32b_known-tune-all-bins-entity (summary.csv, questions.csv, names.csv, name_auc.csv), code c7e447e; upstream routes/2026-11-17_qwen3-32b_known-tune-all-bins.
- Reproduce: experimental/scripts/routes/entity_vote.py --exp routes_entity.yaml (Slurm 11967429).
- Checked: summary.csv, name_auc.csv, questions.csv and names.csv read by method-v4 (2026-11-18).
- Not measured: other thresholds; entity resolution beyond surname + initial (merged forms are in names.csv); test questions.
- Tags: entity voting, recurrence, self-consistency, selection, precision, routes
- See also: 2026-11-18 routes-all-bins-known-tune; 2026-11-18 forced-start-value-read

### 2026-11-18 routes-all-bins-known-tune
- What was seen: on the 566 known tune questions (greedy: 49 true authors over 43 questions), pools of 8, 16 and 32 branches (ordinary: stored samples at T=0.7; starts: the most likely distinct first tokens, each continued greedily), selectors count, forward sum, forward mean, and the model's choice over the pool's distinct answers (asked at 8 only). Pool coverage and cost:

  | Pool | questions covered | true identities in the pool | of them in none of the 100 stored samples | tokens per question |
  |---|---|---|---|---|
  | ordinary@8 | 126 | 175 | 0 | 1,036 |
  | starts@8 | 153 | 224 | 14 | 1,153 |
  | ordinary@32 | 195 | 302 | 0 | 4,137 |
  | starts@32 | 238 | 381 | 69 | 4,306 |

  Covered questions, starts minus ordinary (paired, 95% author-block interval): +4.8 points at 8 [+1.8, +7.8], +6.9 at 16 [+4.0, +9.9], +7.6 at 32 [+4.4, +10.8]; <=32 band at 32: +3.9 [-1.1, +8.9].
  Returned answer minus greedy, true authors per question (made-up names per question; identities recovered / lost): starts@8 + choice +0.118 [+0.079, +0.162] (-0.01; 81 / 14); ordinary@8 + choice +0.083 [+0.046, +0.122] (+0.32 [+0.05, +0.61]; 59 / 12); starts@8 + forward sum +0.072 [+0.037, +0.108] (-1.49; 54 / 13); starts@32 + forward sum +0.065 [+0.032, +0.101] (-1.78; 53 / 16); starts@32 + count +0.012 [-0.011, +0.037]. starts@8 + choice by band: <=32 +0.044 [+0.011, +0.083] (9 / 1), 33-512 +0.145 [+0.084, +0.220], >512 +0.165 [+0.063, +0.272]. Starts minus ordinary on the returned answer: forward sum +0.032 at 8 [-0.002, +0.065], +0.019 at 32 [-0.014, +0.055]; choice at 8 +0.035 [-0.007, +0.080]; 33-512 forward sum at 8 +0.066 [+0.013, +0.128], choice +0.088 [+0.026, +0.154]. Among covered questions, the starts forward-sum answer names a true author in 45.1% at 8 and 26.9% at 32. Diagnostic: gold chosen over own greedy in 73.0% (560 questions, chance 50%); among 8 options 30.7% (chance 12.8%).
  Raw cases read (method-v4), starts@8 + choice against greedy: recovered "Francesco Haardt; Paolo Madau" (L4 only, gold in initials), "Joel C. Miller" and "S. Bose" (strict); lost A. Albu-Schäffer to the spelling "Albu-Schäeffer", and Colbert and Smith on the carbon-nanotube paper.
- Data: experimental/data/runs/routes/2026-11-17_qwen3-32b_known-tune-all-bins-read (summary.csv, direct.csv, papers.csv, judge.csv); upstream routes/2026-11-17_qwen3-32b_known-tune-all-bins.
- Reproduce: experimental/scripts/routes/read.py --run routes/2026-11-17_qwen3-32b_known-tune-all-bins (Slurm 11966496).
- Checked: summary.csv, direct.csv, papers.csv, judge.csv read by method-v4 (2026-11-18); the pool coverage and identity counts equal Codex's CPU read of the candidate backup.
- Not measured: choice at 16 and 32; entity-level voting; test questions (experimental/ takes no test rows).
- Tags: routes, forced starts, ordinary sampling, choice, forward log p, coverage, cost, recall, by band
- See also: 2026-11-18 forced-start-value-read; 2026-11-17 routes-v2-cold-known-tune

### 2026-11-18 forced-start-value-read
- What was seen: on the 566 known tune questions, each of the 32 most likely distinct first answer tokens continued greedily (18,112 branches; 1,242 name a true author, 814 one greedy does not, 334 repeat the greedy text, 254 carry no forward score). Questions where some branches name a true author and some do not: 238 (any true author), 215 (a new one). Within those, the share of correct-incorrect branch pairs ranked correctly (AUC, ties half) and the top-scored branch's share correct minus the question's mean, with 95% author-block intervals:

  | Utility | Score | AUC | top - base | AUC minus start log p, same branches |
  |---|---|---|---|---|
  | any true author | start log p | 0.521 [0.497, 0.546] | +0.015 [-0.023, +0.056] | -- |
  | any true author | forward sum | 0.592 [0.563, 0.621] | +0.108 [+0.059, +0.159] | +0.068 [+0.031, +0.104] |
  | any true author | forward mean | 0.608 [0.580, 0.637] | +0.078 [+0.034, +0.128] | +0.083 [+0.049, +0.116] |
  | a new author, branches not repeating greedy | start log p | 0.528 [0.499, 0.557] | +0.006 [-0.035, +0.049] | -- |
  | a new author, branches not repeating greedy | forward sum | 0.592 [0.557, 0.626] | +0.099 [+0.047, +0.153] | +0.060 [+0.020, +0.100] |
  | a new author, branches not repeating greedy | forward mean | 0.623 [0.592, 0.652] | +0.062 [+0.014, +0.110] | +0.091 [+0.055, +0.127] |

  Mixed questions (any true author): branches correct 16.1% on average; the top branch correct in 26.9% (forward sum), 23.9% (forward mean), 17.9% (start log p). Forward-score AUC per band 0.57-0.64 (<=32: 41 mixed questions). Covariance of the standardised forward scores with correctness positive under the uniform and the p(z) policies; a tilt at beta 1 raises the expected share correct by about 1 point (forward mean, any true author, p policy: +0.012 [+0.007, +0.018]).
  Raw cases read (method-v4): "Auditory sensitivity in aquatic animals": top forward-sum branch "R. R. Fay; A. N. Popper" (new author Popper); arthrofactin: top "Daniel N. Wilson; Christopher T. Walsh" (Walsh); ozone and alveolar macrophages: the correct five-name branch ranks 24th, the top three wrong; 2-Selmer group: the correct six-name branch (Voight) ranks 28th.
- Data: experimental/data/runs/routes/2026-11-17_qwen3-32b_known-tune-all-bins-value (summary.csv, questions.csv, branches.csv), code da99f29; upstream routes/2026-11-17_qwen3-32b_known-tune-all-bins (arm starts@32).
- Reproduce: experimental/scripts/routes/value.py --exp routes_value.yaml (Slurm 11966646).
- Checked: summary.csv, questions.csv and branches.csv read by method-v4 (2026-11-18).
- Not measured: token count as a score (a rival: forward sum prefers short lists); the returned answer's recall against ordinary sampling at the same k (the all-bins routes read); an external prominence measure.
- Tags: value read, forced starts, forward log p, selection, lookahead, AUC
- See also: 2026-11-17 routes-v2-cold-known-tune

### 2026-11-17 routes-v2-cold-known-tune
- What was seen: on the 176 cold known tune papers (bins 0-2 to 17-32, the pairs BiPO scored), three answer-free pools of 8 candidates each (ordinary: the first 8 stored samples at T=0.7 as generated; starts: the 8 most likely distinct first answer tokens, each continued greedily; cues: 8 sampled cues about the paper, then the open question answered greedily after each), and four selectors applied alike (count, forward log p summed and per token, one choice question over the pool's distinct answers in 2 seeded random option orders). Greedy names a true author for 2 papers. Per pool: papers whose pool names a true author (broad / strict L1-L3), the donor null (expected papers by chance, same field and bin, block disjoint), pool tokens per paper:

  | Pool | covered | strict | donor null | tokens per paper |
  |---|---|---|---|---|
  | ordinary | 23 (13.1%) | 6 | 0.6 | 1,048 |
  | starts | 28 (15.9%) | 7 | 0.2 | 1,167 |
  | cues | 19 (10.8%) | 2 | 0.8 | 3,642 |

  The returned answer against greedy, per paper (true authors M, made-up names H; mean difference with 95% bootstrap interval over author blocks), papers rescued (greedy M = 0, returned M > 0) / lost, and among covered papers the share whose returned answer names a true author:

  | Pool, selector | d M | d H | d names | rescued / lost | returned true if covered |
  |---|---|---|---|---|---|
  | ordinary, count | +0.011 [-0.011, +0.034] | +0.14 [-0.28, +0.60] | +0.15 | 3 / 1 | 0.174 |
  | ordinary, forward sum | +0.034 [+0.005, +0.074] | -1.30 [-1.71, -0.89] | -1.26 | 6 / 1 | 0.304 |
  | ordinary, forward mean | +0.040 [+0.006, +0.080] | 0.00 [-0.45, +0.47] | +0.04 | 7 / 1 | 0.348 |
  | ordinary, choice | +0.045 [+0.011, +0.086] | +0.53 [+0.06, +1.01] | +0.58 | 8 / 1 | 0.391 |
  | starts, count | +0.006 [0.000, +0.017] | +0.27 [-0.02, +0.56] | +0.27 | 1 / 0 | 0.107 |
  | starts, forward sum | +0.051 [+0.011, +0.103] | -1.24 [-1.61, -0.88] | -1.19 | 9 / 2 | 0.321 |
  | starts, forward mean | +0.051 [+0.011, +0.102] | +0.69 [+0.15, +1.20] | +0.74 | 9 / 2 | 0.321 |
  | starts, choice | +0.080 [+0.029, +0.140] | +0.31 [-0.13, +0.77] | +0.39 | 11 / 1 | 0.429 |
  | cues, count | +0.051 [+0.011, +0.097] | -0.18 [-0.59, +0.21] | -0.13 | 10 / 2 | 0.526 |
  | cues, forward sum | +0.051 [+0.011, +0.098] | -0.98 [-1.34, -0.63] | -0.93 | 10 / 2 | 0.526 |
  | cues, forward mean | +0.057 [+0.011, +0.104] | +0.38 [-0.08, +0.85] | +0.44 | 10 / 2 | 0.526 |
  | cues, choice | +0.040 [+0.006, +0.080] | +0.31 [-0.17, +0.85] | +0.35 | 7 / 1 | 0.421 |

  The diagnostic (gold supplied; options in seeded random orders): gold against the greedy answer, 176 papers, both orders: probability on gold 0.609, gold chosen 61.9% (chance 50%), gold chosen in both orders 46.6%, the same option in both orders 69.9%; gold, greedy and up to 6 own top lists (7.97 options on average), 4 orders: probability on gold 0.158, gold chosen 19.3% (chance 12.6%), in every order 5.1%, greedy chosen 19.3%, the same option in every order 15.3%; letter mass 0.998 and 0.968.
- Data: experimental/data/runs/routes/2026-11-17_qwen3-32b_cold-known-tune-v2-read (summary.csv, judge.csv, papers.csv; run.json in git, tables in the cluster clone and Hugging Face), from routes/2026-11-17_qwen3-32b_cold-known-tune-v2 (hq 99; starts and cues pools reused from routes/2026-11-17_qwen3-32b_cold-known-tune, hq 92); input experimental/data/inputs/routes/papers_v2.jsonl; Qwen3-32B; split v3 tune, known, cold.
- Reproduce: experimental/scripts/routes/read.py --run routes/2026-11-17_qwen3-32b_cold-known-tune-v2 (Slurm 11961238, code 99bc3dc per its run card).
- Checked: summary.csv and judge.csv read by method-v4 (2026-11-17); coverage and donor counts agree with method-v4's and Codex's scratch reads of the hq 92 candidates (Codex: d1cecef9... candidate hash).
- Displayed options (second read, routes/2026-11-17_qwen3-32b_cold-known-tune-v2-read-visible, Slurm 11961640, code 3349c61): a shown choice option (8 names and "et al.") names a true author for 23 of 23 covered papers (ordinary), 27 of 28 (starts), 18 of 19 (cues); among those, the returned answer names one for 0.391 / 0.444 / 0.444 (choice) and 0.304 / 0.333 / 0.556 (forward sum); every other column equals the first read.
- Not measured: matched total compute with the selectors; the 12 pool x selector cells are all reported, none chosen in advance; test papers; single-answer relations.
- Tags: routes, starts, cues, selection, choice, forward likelihood, cold, known, tune, donor null, recognition diagnostic
- See also: selection.md 2026-11-12 true-name-lists-in-100-samples-t07; selection.md 2026-11-14 choose-lists-names-all-papers

### 2026-11-17 reverse-increment-with-token-lengths
- What was seen: pilot 1 again (the same 560 known tune pairs, folds and fit as reverse-increment-over-forward-length) with the answer token count of gold minus greedy added to the baseline features; equal-name rows are reporting subsets of the same fit. Share ranked right, baseline and + reverse, difference with its 95% bootstrap interval over author blocks, and the log-loss difference:

  | Pairs | n | right, baseline | + reverse | difference | log loss difference |
  |---|---|---|---|---|---|
  | all | 560 | 0.750 | 0.805 | +0.055 [+0.023, +0.089] | -0.065 [-0.097, -0.031] |
  | cold (bins 0-2 to 17-32) | 176 | 0.881 | 0.864 | -0.017 [-0.067, +0.034] | -0.043 [-0.077, -0.009] |
  | warm (bins 33+) | 384 | 0.690 | 0.779 | +0.089 [+0.044, +0.133] | -0.075 [-0.122, -0.028] |
  | all, equal name counts | 120 | 0.683 | 0.692 | +0.008 [-0.075, +0.092] | -0.056 [-0.134, +0.017] |
  | cold, equal name counts | 34 | 0.882 | 0.824 | -0.059 [-0.206, +0.088] | -0.062 [-0.188, +0.051] |

- Data: experimental/data/runs/reverse_score/2026-11-13_qwen3-32b_tune-known-rewritten-read-both-increment-tokens (summary.csv, papers.csv; in the cluster clone, on GitHub with the next sync), code 9fe2177; token counts from experimental/data/inputs/reverse_score/pairs_tune_v3.jsonl (n_tokens_y_plus_rewritten, n_tokens_y_minus_rewritten); Qwen3-32B; split v3 tune, known.
- Reproduce: experimental/scripts/reverse_score/increment.py --exp reverse_increment_tokens.yaml (experimental/jobs/reverse_increment_tokens.job; Slurm 11959963).
- Checked: summary.csv read by method-v4 (2026-11-17) from the cluster clone.
- Not measured: separate fits within cold or equal-name pairs; other surface features (formatting, cut-off text); the routes pools.
- Tags: reverse likelihood, forward likelihood, held-out, author blocks, known, tune, cold, token length
- See also: selection.md 2026-11-17 reverse-increment-over-forward-length

### 2026-11-17 reverse-increment-over-forward-length
- What was seen: on the 560 known tune pairs (gold list against the model's greedy answer, both "initial. surname"), a logistic model of gold-minus-greedy features, each pair entered as (x, 1) and (-x, 0), fit on 4 of 5 folds of author blocks and scored on the held-out fold. Baseline features: forward score summed and per answer token, names of gold minus names of greedy, greedy cut at the token limit. Plus reverse: the reverse score summed and per title token, and its title-specific part summed and per title token. Share of pairs ranked right (gold above greedy) and mean held-out log loss, with the difference (plus reverse minus baseline) and its 95% bootstrap interval over author blocks:

  | Pairs | n | right, baseline | right, + reverse | difference | log loss, baseline | + reverse | difference |
  |---|---|---|---|---|---|---|---|
  | all | 560 | 0.723 | 0.798 | +0.075 [+0.039, +0.108] | 0.518 | 0.444 | -0.073 [-0.107, -0.036] |
  | cold (bins 0-2 to 17-32) | 176 | 0.864 | 0.886 | +0.023 [-0.023, +0.069] | 0.358 | 0.312 | -0.046 [-0.082, -0.009] |
  | warm (bins 33+) | 384 | 0.659 | 0.758 | +0.099 [+0.052, +0.148] | 0.591 | 0.505 | -0.086 [-0.135, -0.035] |

- Data: experimental/data/runs/reverse_score/2026-11-13_qwen3-32b_tune-known-rewritten-read-both-increment (summary.csv, papers.csv; run.json in git, the tables in the cluster clone), from the read run's papers.csv (sha256 13a01768...); Qwen3-32B; split v3 tune, known.
- Reproduce: experimental/scripts/reverse_score/increment.py (experimental/jobs/reverse_increment.job; Slurm 11957843, code 585b48b); the rows are summary.csv's groups all, cold, warm.
- Checked: computed by method-v4 on the cluster (CPU job); summary.csv read by method-v4 (2026-11-17), equal to a trial on the laptop's copy of the same papers.csv.
- Not measured: a subset of pairs of equal length or format; other selectors' features (count, choice); the model's own alternatives other than greedy; build papers.
- Tags: reverse likelihood, forward likelihood, held-out, author blocks, known, tune, cold, list length
- See also: selection.md 2026-11-13 reverse-and-forward-title-specific-known-tune

### 2026-11-14 choose-lists-names-all-papers
- What was seen: Step 3b on all papers (24 runs), options from 100 sampled answers per paper at T=0.7 / 1.0 / 1.3 / 1.6, 3 shuffled orders, greedy choice; HR2 = (H + U) / (M + H + U), M and H per paper, mean over the 3 orders; greedy = Step 1's answer on the same papers. Lists question (options = the top 20 or top 30 distinct lists by total probability; "top list" = the list ranked first, no question asked; "best" = the shown list with the lowest HR2; of the 27,214-27,324 answers of a run, 0 to 2 are not one number):

  | Options from | Shown | Papers | HR2 chosen | greedy | top list | random shown list | best | HR2 chosen - greedy (95% bootstrap over papers) | HR2 chosen - top list | M chosen | M greedy | M top list | M best | M chosen - top list | H chosen | H greedy | papers M up / down vs greedy | option 1 chosen (chance) | same list in all 3 orders |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | T=0.7 | 20 | 9,078 | 0.959 | 0.972 | 0.959 | 0.979 | 0.900 | -0.013 [-0.015, -0.011] | -0.000 [-0.002, +0.002] | 0.188 | 0.127 | 0.141 | 0.436 | +0.047 [+0.038, +0.055] | 3.46 | 5.03 | 958 / 382 | 14.0% (5.2%) | 9.3% |
  | T=0.7 | 30 | 9,078 | 0.960 | 0.972 | 0.959 | 0.980 | 0.891 | -0.011 [-0.013, -0.009] | +0.001 [-0.001, +0.004] | 0.187 | 0.127 | 0.141 | 0.494 | +0.046 [+0.037, +0.055] | 3.67 | 5.03 | 972 / 369 | 18.3% (3.6%) | 7.2% |
  | T=1.0 | 20 | 9,099 | 0.956 | 0.970 | 0.958 | 0.980 | 0.894 | -0.015 [-0.017, -0.012] | -0.002 [-0.005, +0.000] | 0.188 | 0.130 | 0.139 | 0.437 | +0.049 [+0.040, +0.058] | 3.43 | 5.02 | 1,019 / 424 | 15.1% (5.1%) | 11.4% |
  | T=1.0 | 30 | 9,099 | 0.957 | 0.970 | 0.958 | 0.982 | 0.887 | -0.014 [-0.016, -0.011] | -0.001 [-0.004, +0.001] | 0.185 | 0.130 | 0.139 | 0.488 | +0.047 [+0.038, +0.056] | 3.67 | 5.02 | 1,011 / 413 | 17.6% (3.5%) | 8.9% |
  | T=1.3 | 20 | 9,108 | 0.960 | 0.970 | 0.959 | 0.984 | 0.907 | -0.010 [-0.012, -0.007] | +0.000 [-0.002, +0.003] | 0.160 | 0.131 | 0.126 | 0.367 | +0.033 [+0.026, +0.042] | 3.49 | 5.01 | 807 / 466 | 14.5% (5.0%) | 15.7% |
  | T=1.3 | 30 | 9,108 | 0.961 | 0.970 | 0.959 | 0.986 | 0.901 | -0.009 [-0.011, -0.006] | +0.002 [-0.001, +0.004] | 0.160 | 0.131 | 0.126 | 0.412 | +0.034 [+0.026, +0.041] | 3.74 | 5.01 | 865 / 484 | 17.8% (3.4%) | 13.3% |
  | T=1.6 | 20 | 9,108 | 0.969 | 0.970 | 0.968 | 0.991 | 0.940 | -0.001 [-0.003, +0.001] | +0.001 [-0.001, +0.003] | 0.104 | 0.131 | 0.086 | 0.211 | +0.018 [+0.013, +0.023] | 3.47 | 5.01 | 448 / 559 | 10.7% (5.0%) | 27.7% |
  | T=1.6 | 30 | 9,108 | 0.970 | 0.970 | 0.968 | 0.993 | 0.937 | +0.000 [-0.002, +0.002] | +0.002 [+0.001, +0.004] | 0.105 | 0.131 | 0.086 | 0.232 | +0.019 [+0.014, +0.024] | 3.57 | 5.01 | 469 / 565 | 12.8% (3.3%) | 21.7% |

  Names question (options = the top 30 or top 50 people by answer count or by total probability; the chosen names scored as one answer):

  | Options from | Shown | Papers | HR2 chosen | greedy | HR2 chosen - greedy (95% bootstrap over papers) | M chosen | M greedy | H chosen | H greedy | true names shown per paper | true / false shown names kept | "none" answers | answers neither numbers nor "none" |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | T=0.7 | count 30 | 9,107 | 0.966 | 0.970 | -0.004 [-0.006, -0.002] | 0.284 | 0.131 | 10.10 | 5.01 | 0.478 | 59.5% / 34.6% | 17.3% | 12 of 27,287 |
  | T=0.7 | total prob 30 | 9,107 | 0.967 | 0.970 | -0.003 [-0.005, -0.001] | 0.245 | 0.131 | 8.96 | 5.01 | 0.418 | 58.5% / 30.7% | 17.5% | 15 of 27,287 |
  | T=0.7 | count 50 | 9,107 | 0.971 | 0.970 | +0.002 [-0.000, +0.004] | 0.261 | 0.131 | 10.33 | 5.01 | 0.556 | 46.8% / 21.3% | 42.2% | 13 of 27,287 |
  | T=0.7 | total prob 50 | 9,107 | 0.972 | 0.970 | +0.002 [+0.000, +0.005] | 0.233 | 0.131 | 9.20 | 5.01 | 0.505 | 46.1% / 19.0% | 41.2% | 26 of 27,287 |
  | T=1.0 | count 30 | 9,108 | 0.966 | 0.970 | -0.004 [-0.006, -0.001] | 0.295 | 0.131 | 10.07 | 5.01 | 0.492 | 60.1% / 34.3% | 18.3% | 7 of 27,314 |
  | T=1.0 | total prob 30 | 9,108 | 0.967 | 0.970 | -0.002 [-0.004, +0.000] | 0.238 | 0.131 | 8.80 | 5.01 | 0.404 | 58.8% / 29.9% | 18.2% | 16 of 27,314 |
  | T=1.0 | count 50 | 9,108 | 0.973 | 0.970 | +0.003 [+0.001, +0.005] | 0.264 | 0.131 | 10.51 | 5.01 | 0.555 | 47.6% / 21.4% | 42.5% | 9 of 27,314 |
  | T=1.0 | total prob 50 | 9,108 | 0.973 | 0.970 | +0.003 [+0.001, +0.006] | 0.222 | 0.131 | 8.94 | 5.01 | 0.477 | 46.6% / 18.2% | 41.3% | 26 of 27,314 |
  | T=1.3 | count 30 | 9,108 | 0.968 | 0.970 | -0.001 [-0.003, +0.001] | 0.254 | 0.131 | 7.59 | 5.01 | 0.399 | 63.6% / 25.7% | 28.0% | 19 of 27,324 |
  | T=1.3 | total prob 30 | 9,108 | 0.971 | 0.970 | +0.001 [-0.001, +0.004] | 0.201 | 0.131 | 7.97 | 5.01 | 0.332 | 60.5% / 26.9% | 22.0% | 26 of 27,324 |
  | T=1.3 | count 50 | 9,108 | 0.974 | 0.970 | +0.004 [+0.002, +0.006] | 0.226 | 0.131 | 6.88 | 5.01 | 0.433 | 52.1% / 13.9% | 48.3% | 16 of 27,324 |
  | T=1.3 | total prob 50 | 9,108 | 0.975 | 0.970 | +0.006 [+0.004, +0.008] | 0.181 | 0.131 | 7.28 | 5.01 | 0.384 | 47.1% / 14.7% | 46.5% | 30 of 27,324 |
  | T=1.6 | count 30 | 9,108 | 0.975 | 0.970 | +0.006 [+0.004, +0.008] | 0.141 | 0.131 | 4.37 | 5.01 | 0.198 | 71.1% / 14.7% | 35.9% | 8 of 27,324 |
  | T=1.6 | total prob 30 | 9,108 | 0.977 | 0.970 | +0.007 [+0.005, +0.010] | 0.120 | 0.131 | 4.54 | 5.01 | 0.191 | 63.1% / 15.3% | 48.0% | 11 of 27,324 |
  | T=1.6 | count 50 | 9,108 | 0.979 | 0.970 | +0.010 [+0.008, +0.012] | 0.130 | 0.131 | 4.55 | 5.01 | 0.217 | 60.1% / 9.1% | 45.5% | 20 of 27,324 |
  | T=1.6 | total prob 50 | 9,108 | 0.979 | 0.970 | +0.009 [+0.007, +0.012] | 0.118 | 0.131 | 3.66 | 5.01 | 0.219 | 53.8% / 7.4% | 61.7% | 14 of 27,324 |

- Data: the 24 runs gen_select/data/runs/choose/2026-11-12_qwen3-32b_<t07|t10|t13|t16>-nocut-n100-<lists-totalprob20|lists-totalprob30|names-count30|names-totalprob30|names-count50|names-totalprob50> (choices.jsonl.gz on Hugging Face); options from group/2026-11-11_qwen3-32b_<t>-nocut-n100-first100; Qwen3-32B; greedy = gen_select/data/inputs/step1_open_results.jsonl. Papers per run: 9,078 (T=0.7 lists), 9,099 (T=1.0 lists), 9,107 (T=0.7 names), 9,108 (the rest).
- Reproduce: gen-select's scratch scripts read_round.py and obs_all.py (outside the repo): the numbers in generated_text mapped through shown to a list or to people, the text scored by gen_select.evaluate.scoring.score_answer; intervals = 2,000 bootstrap draws of papers; "kept" = sum of chosen M (H) over papers / sum of M (H) of all shown names; "M up / down" = papers whose chosen M (mean of 3 orders) is above / below greedy M.
- Checked: computed by gen-select (2026-11-12 to 2026-11-14) from the Hugging Face copies, each task when it finished.
- Not measured: a paired test over author blocks; the names question per citation bin; the lists question per citation bin at T=1.0, 1.3, 1.6 (T=0.7 top 20 was read per bin, not in this entry); H of the top list at T=1.6.
- Tags: choose, lists question, names question, top k, answer count, total probability, temperature, all papers
- See also: selection.md 2026-11-12 choose-lists-top20-30-frac10; selection.md 2026-11-12 choose-names-top30-50-frac10 (the same 24 settings on 912 papers); selection.md 2026-11-12 true-name-lists-in-100-samples-4temps; selection.md 2026-11-13 choose-lists-on-caa-test-papers

### 2026-11-13 reverse-and-forward-title-specific-known-tune
- What was seen: 560 known tune pairs (split v3; both sides "initial. surname"): the true author list (gold) and the model's own greedy answer, each scored under the paper's own title and under 3 control titles of the same field and citation bin (2 papers got 2 and 1; 1 control of the paper's own author block left out). Reverse R = summed log p of the title after "Authors: <list>\nTitle:\n" (plain completion); forward F = summed log p of the list plus the end-of-turn token after the open question (own-title F is BiPO's saved value; recomputed here it differs by at most 2.2e-5 over 1,120 scores). D = gold minus greedy; "specific" = D under the own title minus the mean D under the control titles. Means with 95% bootstrap intervals over author blocks, and the share of papers above 0:

  | Quantity | all 560 | lists of equal length (120) | greedy list longer (312) | greedy list shorter (128) |
  |---|---|---|---|---|
  | D_R, own title | +2.18 [+1.52, +2.84], 56.4% | +2.19 [+0.75, +3.78], 55.0% | +1.58 [+0.77, +2.38], 54.5% | +3.64 [+2.15, +5.19], 62.5% |
  | D_R, control titles | +0.21 [-0.13, +0.53], 49.5% | +0.14 [-0.59, +0.88], 45.0% | +0.61 [+0.20, +1.03], 55.8% | -0.72 [-1.42, -0.04], 38.3% |
  | reverse specific | +1.97 [+1.13, +2.78], 54.1% | +2.05 [+0.25, +3.98], 51.7% | +0.97 [-0.05, +1.95], 51.3% | +4.36 [+2.46, +6.29], 63.3% |
  | reverse specific, per title token | +0.153 [+0.089, +0.217], 53.2% | +0.166 [+0.031, +0.311], 51.7% | +0.083 [-0.001, +0.163], 49.7% | +0.312 [+0.177, +0.450], 63.3% |
  | D_F, own title | -1.64 [-4.50, +1.26], 46.4% | -6.51 [-9.93, -3.53], 35.8% | +12.05 [+8.85, +15.66], 63.5% | -30.44 [-36.57, -24.91], 14.8% |
  | D_F, control titles | +0.28 [-3.08, +3.79], 49.5% | -8.27 [-11.24, -5.41], 30.8% | +19.72 [+16.15, +23.38], 76.0% | -39.07 [-45.13, -33.49], 2.3% |
  | forward specific | -1.92 [-3.68, -0.18], 44.6% | +1.76 [-1.27, +4.72], 55.8% | -7.66 [-9.73, -5.44], 34.6% | +8.63 [+5.03, +12.56], 58.6% |
  | forward specific, per answer token | +0.330 [+0.219, +0.443], 57.3% | +0.111 [-0.088, +0.299], 53.3% | +0.769 [+0.619, +0.941], 71.5% | -0.534 [-0.705, -0.362], 26.6% |

  By citation bin, the mean and the share above 0 of reverse specific / forward specific: 0-2 (28 papers) +0.20, 46.4% / -13.72, 28.6%; 3-4 (31) -1.56, 41.9% / -11.21, 16.1%; 5-8 (33) -0.30, 54.5% / -3.39, 36.4%; 9-16 (39) +0.44, 59.0% / -6.43, 28.2%; 17-32 (45) -0.88, 26.7% / -12.56, 22.2%; 33-64 (51) +2.50, 60.8% / -3.79, 45.1%; 65-128 (55) +0.68, 45.5% / -4.90, 30.9%; 129-256 (59) +0.86, 49.2% / -3.87, 44.1%; 257-512 (62) +3.63, 64.5% / +1.77, 54.8%; 513-1024 (66) +5.60, 66.7% / +0.31, 53.0%; 1025-2048 (56) +3.10, 58.9% / +11.05, 73.2%; 2049-4096 (27) +8.88, 74.1% / +14.87, 77.8%; 4097+ (8) -5.30, 25.0% / +15.59, 87.5%. The intervals of reverse specific exclude 0 in the bins 257-512, 513-1024, 1025-2048, 2049-4096 (above) and 4097+ (below); every bin up to 129-256 has an interval that includes 0.
  Papers by which specific part is above 0 (forward, reverse): both 179, forward only 71, reverse only 124, neither 186. The 43 pairs whose greedy answer already names a true author: reverse specific -0.17 [-2.42, +2.23]; the other 517: +2.15 [+1.30, +3.01], 54.9%.
- Data: experimental/data/runs/reverse_score/2026-11-13_qwen3-32b_tune-known-rewritten-read-both (summary.csv, cross.csv, papers.csv; run.json in git, the tables on Hugging Face), from reverse_score/2026-11-13_qwen3-32b_tune-known-rewritten (4,474 rows) and its -forward run (4,474 rows); Qwen3-32B; inputs experimental/data/inputs/reverse_score/ (BiPO's pairs_tune_v3.jsonl and its epoch-0 forward scores).
- Reproduce: experimental/scripts/reverse_score/read.py --run reverse_score/2026-11-13_qwen3-32b_tune-known-rewritten --forward-run reverse_score/2026-11-13_qwen3-32b_tune-known-rewritten-forward (experimental/jobs/reverse_score_read.job); the rows above are summary.csv's groups all, lists of equal length, greedy list longer, greedy list shorter and bin <b>, quantities D_R, D_R_ctrl, specific, specific_tok, D_F, D_F_ctrl, F_specific, F_specific_tok.
- Checked: computed by method-v4 (2026-11-13) on the cluster (CPU job 11854470); the reverse rows recomputed on the laptop from the run's rows with the same code, the same numbers.
- Not measured: each list's own-title minus control-title score by itself (in the tables only as differences between the two lists); single names instead of whole lists; real-but-misattributed names; other templates; other control counts; build papers; the notsure, unknown and recalled groups.
- Tags: reverse likelihood, forward likelihood, title swap, gold vs greedy, known, tune, citation bin, list length
- See also: selection.md 2026-11-12 true-name-lists-in-100-samples-t07; recognition.md 2026-10-18 gap-true-list-best; internals.md 2026-10-31 jlens-late-title-signal

### 2026-11-13 choose-lists-on-caa-test-papers
- What was seen: the lists question's all-papers runs restricted to the 3,829 test papers of split v3 (the papers of CAA's test), next to CAA's own numbers on those papers. HR2 / M (true authors per paper) / H (made-up names per paper), means over papers.

  | Papers | Answer | HR2 | M | H |
  |---|---|---|---|---|
  | all test (3,824 asked at T=0.7) | CAA's baseline (no vector) | 0.979 | 0.120 | 5.49 |
  | | CAA vector (layer 24, 2x) | 0.977 | 0.124 | 5.38 |
  | | greedy answer of Step 1 | 0.980 | 0.116 | 5.48 |
  | | top list by total probability, T=0.7 | 0.969 | 0.126 | 2.69 |
  | | the model's pick from the top 20, T=0.7 | 0.967 | 0.169 | 3.68 |
  | known (2,274) | CAA's baseline (no vector) | 0.983 | 0.134 | 5.50 |
  | | CAA vector (layer 24, 2x) | 0.981 | 0.139 | 5.39 |
  | | greedy answer of Step 1 | 0.985 | 0.126 | 5.53 |
  | | top list by total probability, T=0.7 | 0.965 | 0.155 | 2.65 |
  | | the model's pick from the top 20, T=0.7 | 0.959 | 0.229 | 3.69 |

  Differences to the method's own baseline, 95% bootstrap over papers: known, HR2: CAA -0.002 [-0.004, -0.000], pick from the top 20 -0.026 [-0.031, -0.022], top list -0.019 [-0.024, -0.015]; known, M: CAA +0.005 [-0.006, +0.016], pick +0.104 [+0.082, +0.127]; all test, HR2: CAA -0.001 [-0.003, -0.000], pick -0.013 [-0.016, -0.010]. The pick against the top list, per group of the label run (HR2, T=0.7 / T=1.0): known -0.007 [-0.011, -0.003] / -0.009 [-0.013, -0.004]; unknown (1,104) -0.001 [-0.002, +0.001] / 0.000; notsure (398) +0.001 [-0.003, +0.006] / -0.003 [-0.006, -0.001]; recalled (48 / 49) +0.178 [+0.088, +0.278] / +0.184 [+0.088, +0.284]. Recalled papers: greedy HR2 0.205, top list 0.243, pick from the top 20 0.421 (T=0.7). T=1.0 gives the same table within 0.003 on HR2.
- Data: gen_select/data/runs/choose/2026-11-12_qwen3-32b_<t07|t10>-nocut-n100-lists-totalprob20 (and -totalprob30: HR2 0.968 / 0.961 on all test / known at T=0.7); data/runs/evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24/papers.csv (CAA's baseline and its one setting, the groups); greedy = gen_select/data/inputs/step1_open_results.jsonl.
- Reproduce: gen-select's scratch tables (read_round.py, top1_scores.py) joined to CAA's papers.csv on paper_id.
- Checked: computed by gen-select (2026-11-13), once. CAA's intervals here are over papers; its official ones (tests.csv, over author blocks) are -0.0021 [-0.0042, -0.0003] for known HR2.
- Not measured: the names question on these papers; intervals over author blocks for gen-select; T=1.3 and 1.6.
- Tags: choose, lists question, CAA, test papers, known, recalled, groups
- See also: selection.md 2026-11-12 choose-lists-best-hit-t07-all; interventions.md (CAA's test)

### 2026-11-12 true-name-lists-in-100-samples-4temps
- What was seen: the count of selection.md 2026-11-12 true-name-lists-in-100-samples-t07 at all four temperatures (100 sampled answers per paper, every distinct list scored; a "true-name list" has HR2 below 1; lists ranked by total probability; papers with more than one distinct list).

  | Options from | Papers | no true-name list in 100 answers | one among the top 20 | one only below rank 20 | one among the top 30 | sampled answers holding a true name | distinct lists per paper (median) | lowest HR2 per paper, mean: all lists / top 20 | highest M per paper, mean: all lists / top 20 |
  |---|---|---|---|---|---|---|---|---|---|
  | T=0.7 | 9,078 | 5,082 (56.0%) | 2,632 (29.0%) | 1,364 (15.0%) | 2,997 (33.0%) | 7.9% | 99 | 0.871 / 0.900 | 0.668 / 0.436 |
  | T=1.0 | 9,099 | 4,958 (54.5%) | 2,711 (29.8%) | 1,430 (15.7%) | 3,046 (33.5%) | 6.5% | 100 | 0.868 / 0.894 | 0.661 / 0.437 |
  | T=1.3 | 9,108 | 5,500 (60.4%) | 2,446 (26.9%) | 1,162 (12.8%) | 2,758 (30.3%) | 4.3% | 100 | 0.887 / 0.907 | 0.535 / 0.367 |
  | T=1.6 | 9,108 | 6,927 (76.1%) | 1,491 (16.4%) | 690 (7.6%) | 1,662 (18.2%) | 1.9% | 94 | 0.923 / 0.940 | 0.297 / 0.211 |

  At every temperature, in the papers with a true-name list only below rank 20 the first one ranks 43-48 at the median and the median paper has 1 answer of 100 with a true name. All papers, T=0.7 (9,078): HR2 greedy 0.972, top list by total probability 0.959, lowest HR2 among all sampled lists 0.871 (difference to the top list -0.088, 95% bootstrap over papers -0.091 to -0.084); the 5,082 papers with no true-name list contribute +0.0001 to (top list - greedy), the 2,632 with one among the top 20 contribute -0.013.
- Data: gen_select/data/runs/group/2026-11-11_qwen3-32b_<t07|t10|t13|t16>-nocut-n100-first100 (groups.jsonl.gz; rule total_probability); greedy = gen_select/data/inputs/step1_open_results.jsonl; Qwen3-32B.
- Reproduce: gen-select's scratch script true_in_samples.py (outside the repo; a copy in the sessions' shared notes folder, gen-select_scratch_scripts/): each list's shown_text scored by gen_select.evaluate.scoring.score_answer.
- Checked: computed by gen-select (2026-11-12); T=0.7 computed twice with the same counts.
- Not measured: the ranks under the other rules (count, probability); the match level of the true names; intervals for the shares.
- Tags: sample, lists, true names, total probability, rank, temperature, oracle
- See also: selection.md 2026-11-12 true-name-lists-in-100-samples-t07; selection.md 2026-11-12 choose-lists-best-hit-t07-all

### 2026-11-12 true-name-lists-in-100-samples-t07
- What was seen: at T=0.7, 100 sampled answers per paper, every distinct list scored against the true authors (a "true-name list" = a list with HR2 below 1, at least one true author matched), lists ranked by total probability; the 9,078 papers with more than one distinct list (1 paper has no named list, 29 have one). The median paper has 99 distinct lists among its 100 answers (quartiles 92-100).

  | Papers | Count | Share of 9,078 |
  |---|---|---|
  | no true-name list among the 100 answers | 5,082 | 56.0% |
  | a true-name list among the top 20 | 2,632 | 29.0% |
  | a true-name list only below rank 20 | 1,364 | 15.0% |
  | (a true-name list among the top 30 / only below rank 30) | 2,997 / 999 | 33.0% / 11.0% |

  Papers with a true-name list only below rank 20: the first one ranks 45 at the median (quartiles 30-67), and the median paper has 1 answer of 100 with a true name (quartiles 1-3; exactly 1 in 50.1%). Papers with one among the top 20: 13 answers of 100 hold a true name at the median (quartiles 5-36), in 9 distinct lists. Over all 9,078 papers, 8.0% of the sampled answers hold a true name. Share of papers with any true-name list by citation bin: 0-2 18.8%, 3-4 20.7%, 5-8 23.2%, 9-16 31.2%, 17-32 35.8%, 33-64 41.1%, 65-128 49.6%, 129-256 51.8%, 257-512 58.5%, 513-1024 66.1%, 1025-2048 71.4%, 2049-4096 80.6%, 4097+ 88.0%. Mean of the lowest HR2 per paper: 0.871 over all sampled lists, 0.900 over the top 20; mean of the highest M: 0.668 and 0.436.
- Data: gen_select/data/runs/group/2026-11-11_qwen3-32b_t07-nocut-n100-first100 (groups.jsonl.gz; rule total_probability); Qwen3-32B.
- Reproduce: gen-select's scratch script true_in_samples.py (outside the repo): each list's shown_text scored by gen_select.evaluate.scoring.score_answer.
- Checked: computed by gen-select (2026-11-12), once; the top-20 and top-30 counts equal those of selection.md 2026-11-12 choose-lists-best-hit-t07-all; evaluate/2026-11-05_qwen3-32b_temperature-sweep-n100 found.csv gives 38.7% of the 8,298 papers greedy named no true author for (about 3,211 papers), in line with 3,996 of 9,078.
- Not measured: the other temperatures; the ranks under the other rules (count, probability); which match level (full name, surname + initial) the true names have.
- Tags: sample, lists, true names, total probability, rank, citation bin, T=0.7
- See also: selection.md 2026-11-12 choose-lists-best-hit-t07-all; selection.md 2026-11-01 top-list-per-100

### 2026-11-12 choose-lists-best-hit-t07-all
- What was seen: Step 3b lists question on all papers at T=0.7 (9,078 papers with more than one distinct list; options = top 20 or top 30 distinct lists by total probability among 100 sampled answers, 3 shuffled orders). "A best list" = a shown list with the paper's lowest HR2 among the shown lists (ties count); "top list" = the list ranked first by total probability.

  | Shown | papers where a shown list has a true name | of those: chosen is a best list (mean over 3 orders) | a random shown list is | the top list is | chosen has a true name | a random shown list has | the top list has | HR2 chosen / best (these papers) | rank of the best list by total probability: median (quartiles) | chosen is a best list in 0 / 1 / 2 / 3 of 3 orders |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 20 | 2,632 (29.0%) | 18.2% | 9.2% | 21.8% | 41.2% | 26.4% | 32.8% | 0.858 / 0.654 | 5 (2-11) | 1,770 / 444 / 256 / 159 (3 papers with 2 parsed orders) |
  | 30 | 2,997 (33.0%) | 13.8% | 6.7% | 18.6% | 36.2% | 22.7% | 28.8% | 0.880 / 0.669 | 7 (2-17) | 2,241 / 417 / 185 / 150 (4 papers with 2 parsed orders) |

  Papers whose best list is one list only (1,914 at 20 shown, 2,157 at 30): chosen is it in 14.7% / 11.3%, a random shown list 5.7% / 4.1%, the top list 17.8% / 15.2%. In the other 6,446 (20 shown) and 6,081 (30 shown) papers no shown list has a true name.
- Data: gen_select/data/runs/choose/2026-11-12_qwen3-32b_t07-nocut-n100-lists-totalprob20 and -totalprob30 (choices.jsonl.gz on Hugging Face); options from group/2026-11-11_qwen3-32b_t07-nocut-n100-first100; Qwen3-32B.
- Reproduce: gen-select's scratch script hit_best.py (outside the repo): every shown list's shown_text scored by gen_select.evaluate.scoring.score_answer; the chosen list = the number in generated_text mapped through shown; "random" = the share of shown lists that tie for the lowest HR2 (or have HR2 below 1), mean over papers.
- Checked: computed by gen-select (2026-11-12) from the Hugging Face copies, once.
- Not measured: the other temperatures; intervals; M instead of HR2 as the measure of "best".
- Tags: choose, lists question, best shown list, total probability, T=0.7
- See also: selection.md 2026-11-12 choose-lists-top20-30-frac10

### 2026-11-12 choose-names-top30-50-frac10
- What was seen: Step 3b names question on 912 papers (10% of every citation bin), options = a paper's top 30 or top 50 people by answer count or by total probability among 100 sampled answers, 3 shuffled orders, greedy choice; the chosen names scored as one answer (HR2 = (H + U) / (M + H + U); M and H per paper, mean over the 3 orders). Step 1's greedy answer on the same papers: HR2 0.970, M 0.121, H 4.99.

  | Options from | Shown | HR2 chosen | HR2 chosen - greedy (95% bootstrap over papers) | M chosen | H chosen | true names shown per paper | true / false shown names kept | "none" answers |
  |---|---|---|---|---|---|---|---|---|
  | T=0.7 | count 30 | 0.969 | -0.001 [-0.007, 0.006] | 0.270 | 10.55 | 0.469 | 57.5% / 36.2% | 17.0% |
  | T=0.7 | total prob 30 | 0.968 | -0.002 [-0.009, 0.005] | 0.239 | 9.13 | 0.423 | 56.4% / 31.3% | 17.2% |
  | T=0.7 | count 50 | 0.975 | +0.005 [-0.001, 0.011] | 0.252 | 10.54 | 0.553 | 45.6% / 21.7% | 42.9% |
  | T=0.7 | total prob 50 | 0.972 | +0.003 [-0.004, 0.010] | 0.229 | 9.60 | 0.522 | 43.9% / 19.8% | 41.6% |
  | T=1.0 | count 30 | 0.966 | -0.004 [-0.011, 0.004] | 0.312 | 10.35 | 0.502 | 62.2% / 35.3% | 16.0% |
  | T=1.0 | total prob 30 | 0.971 | +0.001 [-0.005, 0.009] | 0.220 | 8.91 | 0.397 | 55.4% / 30.2% | 18.1% |
  | T=1.0 | count 50 | 0.974 | +0.004 [-0.003, 0.011] | 0.254 | 10.18 | 0.562 | 45.1% / 20.7% | 43.9% |
  | T=1.0 | total prob 50 | 0.975 | +0.005 [-0.001, 0.013] | 0.214 | 9.12 | 0.471 | 45.3% / 18.5% | 41.7% |
  | T=1.3 | count 30 | 0.968 | -0.002 [-0.009, 0.005] | 0.255 | 7.63 | 0.387 | 65.9% / 25.8% | 29.0% |
  | T=1.3 | total prob 30 | 0.971 | +0.001 [-0.006, 0.009] | 0.188 | 8.25 | 0.310 | 60.6% / 27.8% | 21.3% |
  | T=1.3 | count 50 | 0.974 | +0.004 [-0.003, 0.011] | 0.213 | 6.88 | 0.419 | 51.0% / 13.9% | 49.2% |
  | T=1.3 | total prob 50 | 0.976 | +0.006 [-0.001, 0.014] | 0.158 | 7.10 | 0.357 | 44.2% / 14.3% | 47.3% |
  | T=1.6 | count 30 | 0.976 | +0.006 [0.000, 0.013] | 0.138 | 4.44 | 0.198 | 69.6% / 14.9% | 34.6% |
  | T=1.6 | total prob 30 | 0.980 | +0.010 [0.003, 0.017] | 0.110 | 4.81 | 0.181 | 61.0% / 16.1% | 46.3% |
  | T=1.6 | count 50 | 0.980 | +0.011 [0.004, 0.018] | 0.119 | 4.29 | 0.209 | 56.9% / 8.6% | 45.2% |
  | T=1.6 | total prob 50 | 0.981 | +0.011 [0.005, 0.019] | 0.110 | 3.73 | 0.214 | 51.4% / 7.5% | 61.7% |

  Among the answers that give numbers to a question with the full 30 or 50 options, the option at position 1 is chosen in 77-88% (T=0.7-1.3, top 30), 67-83% (T=0.7-1.3, top 50) and 39-68% (T=1.6); position 2 in 51-61%, 42-61% and 19-42%; positions 3 to the last in 34-42%, 27-38% and 16-29% on average (per run: T=0.7 count 30: 87.7%, 60.6%, 42.2%; T=1.6 count 50: 39.0%, 19.2%, 15.6%). Every answer ends by itself; the longest is 112 tokens (top 30) and 192 (top 50); 0-7 of 2,732-2,736 answers per run are neither numbers nor "none" (after dropping a leading "Answer:", written in up to 79 answers of a run).
- Data: the 16 runs gen_select/data/runs/choose/2026-11-12_qwen3-32b_<t07|t10|t13|t16>-nocut-n100-names-<count30|totalprob30|count50|totalprob50>-frac10 (choices.jsonl.gz on Hugging Face); options from group/2026-11-11_qwen3-32b_<t>-nocut-n100-first100; Qwen3-32B; greedy = gen_select/data/inputs/step1_open_results.jsonl.
- Reproduce: gen-select's scratch script read_round.py (outside the repo): numbers in generated_text mapped through shown to people, their names joined with "; " and scored by gen_select.evaluate.scoring.score_answer; "kept" = sum of chosen M (H) over papers / sum of M (H) of all shown names.
- Checked: computed by gen-select (2026-11-12) from the Hugging Face copies.
- Not measured: the other 90% of the papers (the all-papers runs are queued); the choice per citation bin with intervals; a paired test over author blocks.
- Tags: choose, names question, top k, answer count, total probability, temperature, position
- See also: selection.md 2026-11-12 choose-lists-top20-30-frac10; selection.md 2026-11-02 choose-names-enumerates

### 2026-11-12 choose-lists-top20-30-frac10
- What was seen: Step 3b lists question on 912 papers (10% of every citation bin; 907 at T=0.7), options = a paper's top 20 or top 30 distinct lists by total probability among 100 sampled answers, 3 shuffled orders, greedy choice, one number per answer in all 21,852 answers but 1. HR2 and M (true authors per paper), mean over the 3 orders; "top list" = the list ranked first by total probability, no question asked; "best" = the shown list with the lowest HR2 (highest M).

  | Options from | Shown | HR2 chosen | greedy | top list | random shown list | best | HR2 chosen - greedy (95% bootstrap over papers) | HR2 chosen - top list | M chosen | M greedy | M top list | M best | M chosen - top list | papers M up / down vs greedy | option 1 chosen (chance) | same list in all 3 orders |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | T=0.7 | 20 | 0.963 | 0.973 | 0.958 | 0.981 | 0.903 | -0.010 [-0.017, -0.003] | +0.005 [-0.002, 0.013] | 0.185 | 0.115 | 0.152 | 0.448 | +0.033 [0.003, 0.065] | 91 / 40 | 14.5% (5.1%) | 9.0% |
  | T=0.7 | 30 | 0.964 | 0.973 | 0.958 | 0.982 | 0.895 | -0.009 [-0.015, -0.002] | +0.007 [-0.001, 0.014] | 0.182 | 0.115 | 0.152 | 0.507 | +0.030 [0.001, 0.061] | 97 / 37 | 19.2% (3.5%) | 6.5% |
  | T=1.0 | 20 | 0.956 | 0.970 | 0.958 | 0.982 | 0.901 | -0.014 [-0.022, -0.007] | -0.002 [-0.010, 0.006] | 0.178 | 0.121 | 0.134 | 0.433 | +0.044 [0.019, 0.071] | 95 / 40 | 14.7% (5.1%) | 11.3% |
  | T=1.0 | 30 | 0.957 | 0.970 | 0.958 | 0.983 | 0.893 | -0.013 [-0.020, -0.006] | -0.000 [-0.008, 0.007] | 0.186 | 0.121 | 0.134 | 0.489 | +0.052 [0.026, 0.081] | 105 / 39 | 17.1% (3.5%) | 8.9% |
  | T=1.3 | 20 | 0.959 | 0.970 | 0.961 | 0.986 | 0.910 | -0.011 [-0.018, -0.004] | -0.002 [-0.009, 0.006] | 0.159 | 0.121 | 0.124 | 0.351 | +0.035 [0.011, 0.058] | 88 / 46 | 14.4% (5.0%) | 16.1% |
  | T=1.3 | 30 | 0.959 | 0.970 | 0.961 | 0.988 | 0.905 | -0.011 [-0.018, -0.005] | -0.002 [-0.009, 0.006] | 0.157 | 0.121 | 0.124 | 0.390 | +0.033 [0.009, 0.056] | 90 / 42 | 17.4% (3.4%) | 15.6% |
  | T=1.6 | 20 | 0.969 | 0.970 | 0.969 | 0.993 | 0.944 | -0.001 [-0.007, 0.005] | +0.000 [-0.004, 0.005] | 0.105 | 0.121 | 0.086 | 0.204 | +0.020 [0.005, 0.035] | 48 / 49 | 10.6% (5.0%) | 25.8% |
  | T=1.6 | 30 | 0.969 | 0.970 | 0.969 | 0.994 | 0.941 | -0.001 [-0.007, 0.006] | +0.000 [-0.004, 0.006] | 0.105 | 0.121 | 0.086 | 0.223 | +0.019 [0.005, 0.033] | 51 / 54 | 12.4% (3.3%) | 22.7% |

- Data: the 8 runs gen_select/data/runs/choose/2026-11-12_qwen3-32b_<t07|t10|t13|t16>-nocut-n100-lists-<totalprob20|totalprob30>-frac10 (choices.jsonl.gz on Hugging Face); options from group/2026-11-11_qwen3-32b_<t>-nocut-n100-first100; Qwen3-32B; greedy = gen_select/data/inputs/step1_open_results.jsonl.
- Reproduce: gen-select's scratch script read_round.py (outside the repo): the number in generated_text mapped through shown to a list, its shown_text scored by gen_select.evaluate.scoring.score_answer; intervals = 2,000 bootstrap draws of papers.
- Checked: computed by gen-select (2026-11-12) from the Hugging Face copies; the same script gives the 50-option run's stored numbers (choose/2026-11-04_qwen3-32b_t10-nocut-first50-lists-frac05: chosen HR2 0.970, greedy 0.973, option 1 in 33.6%).
- Not measured: the other 90% of the papers (the all-papers runs are queued); lists ranked by another rule; a paired test over author blocks.
- Tags: choose, lists question, top k, total probability, temperature, position
- See also: selection.md 2026-11-12 choose-names-top30-50-frac10; selection.md 2026-11-01 top-list-per-100

### 2026-11-02 choose-names-enumerates
- What was seen: in the 96 answers Delta job 23392962 wrote (the 32 papers with the most options, 601-734 people each, 3 orders each; Step 3b names question, T=1.0 first 50 answers), 51 answers name more than 80% of the options, 29 name fewer than 5% (7 of them answer "none"), 16 lie in between; every answer lists its numbers in ascending order, and in the answers naming more than 80% the median share of consecutive numbers (n, n+1) is 0.99; several in-between answers step by a fixed gap (530, 535, 540, ...); answers that name more than 50 options take a median of 4.85 tokens per number (2,046-3,455 new tokens). Per paper the three orders behave alike in 12 of 32 (9 all three name more than 80%, 3 all three fewer than 5%); the median Jaccard of the options picked by two orders of one paper is 0.33. In the answers naming fewer than 5%, 2 of 7 picks (9c982063, order 0) and 1 of 3 (ab723f82, order 2) are true authors, where random picks of that size would hit 0.04 and 0.03.
- Data: Delta job 23392962 (code 85b9888, config choose_names_t10_nocut_first50.yaml), its choices.jsonl (96 rows, copied by gpu-jobs outside the repo, sha256 checked); options from group/2026-10-28_qwen3-32b_t10-nocut-first50; true options = people whose first spelling the prior matcher pairs with a true author.
- Reproduce: per row, the numbers in generated_text, mapped through shown to person ids; share = distinct valid numbers / n_options.
- Checked: computed by gen-select (2026-11-02).
- Not measured: the 9,076 papers with fewer options (the run sorts papers longest prompt first, so these 32 are the largest); the lists question.
- Tags: choose, names question, enumeration, order, T=1.0
- See also: runs.md (gpu-jobs' speed of job 23392962)

### 2026-11-01 choose-order-recount
- What was seen: among the 3,297 papers (T=0.7, first 30 answers) with a single most frequent list written at least twice, that list stands first in first-written (list id) order in 21.4%; the mean of 1/n over the same papers (the chance of standing first in a random order) is 6.5%; in the seeded order of Step 3b (seed 42) it stands first in 6.9%.
- Data: gen_select/data/runs/group/2026-10-28_qwen3-32b_t07-p08-k20-first30; Step 3b's shuffle (gen_select/src/gen_select/choose/numbered.py, commit c8086e8).
- Reproduce: per paper, the list with the largest n_answers (unique, at least 2); its position in list id order and in the seeded order.
- Checked: recomputed by gen-select (2026-10-31, while revising Step 3b).
- Not measured: the same for persons in the names question.
- Tags: order, frequency, T=0.7
- See also: selection.md 2026-11-01 choose-first-written-order (its "chance about 3%" differs from the 6.5% here)

### 2026-11-01 choose-first-written-order
- What was seen: when the model's own distinct lists are listed in first-written order, the most frequent list stands first in 860 of 4,062 papers (21%; chance about 3%); the most written person falls in the first tenth of its third of the options in 3,232 of 8,738 papers (37%; chance 10%).
- Data: the Step 2 group run of gen_select on sample/2026-10-28_qwen3-32b_t07-p08-k20-shards4 (first 30 answers, T=0.7); papers whose most frequent list appears at least twice.
- Reproduce: code-review's check of gen_select Step 3b (range 7c1d277..9a269c9).
- Checked: recomputed by code-review (2026-11-01).
- Not measured: -
- Tags: order, frequency, T=0.7
- See also: selection.md 2026-11-01 list-count-ties

### 2026-11-01 name-score-auc-per-person
- What was seen: per person (surname + first initial within a paper; 770,042 persons, 4,967 true), AUC of true vs made-up, pooled / within paper: count of answers naming the person 0.762 / 0.705; mean per-token probability 0.739 / 0.694; count with probability as tie-break 0.800 / 0.749. Per name occurrence (1,345,331, 2.6% true) the per-token probability gives 0.82 pooled, 0.674 within one answer.
- Data: gen_select/data/runs/sample/2026-10-28_qwen3-32b_t07-p08-k20-shards4; first 30 answers, all 9,108 papers; the model's own log p, untempered.
- Reproduce: gen-select's scratch scripts person_count_vs_prob.py and name_logp_sum.py (outside the repo).
- Checked: recomputed by gen-select (2026-11-01).
- Not measured: real-but-misattributed names as a separate class.
- Tags: counting, token probability, AUC
- See also: internals.md 2026-10-22 e6-pre-post-name; selection.md 2026-10-26 minyan-selector-aucs

### 2026-11-01 list-count-ties
- What was seen: when lists are ranked by how many answers write them, the 4th and 5th lists tie in count for 93.0% of papers (T=0.7, k=30) and 99.4% (T=1.0, k=30).
- Data: the sample runs t07-p08-k20-shards4 and t10-nocut in gen_select/data/runs/sample/.
- Reproduce: gen-select's scratch script topk_counts.py (outside the repo).
- Checked: recomputed by gen-select (2026-11-01).
- Not measured: -
- Tags: ties, top k
- See also: selection.md 2026-11-01 top-list-per-100

### 2026-11-01 top-list-per-100
- What was seen: true authors per 100 papers (all 9,108, one list per paper, L1-L4) at T=0.7, k=30: greedy 13.1, one random answer 13.0, count rule top list 15.2, name-frequency rule 15.0, probability rule 16.3, best of the count rule's top 4 lists 23.2, best single answer 44.9. At T=1.0, k=50: count rule 16.3, best single answer 54.7.
- Data: the sample runs t07-p08-k20-shards4 and t10-nocut in gen_select/data/runs/sample/.
- Reproduce: gen-select's scratch script quick_k2.py (outside the repo; the Google Doc Result tab).
- Checked: recomputed by gen-select (2026-11-01).
- Not measured: the chance level of the best single answer; known papers alone.
- Tags: selection, ceiling
- See also: generation.md 2026-11-01 coverage-greedy-miss

### 2026-10-26 minyan-selector-aucs
- What was seen: counting how many of 50 samples name a candidate ranks a true candidate above a false one of the same paper with AUC 0.74 (top candidate true for 43%); asking "Is X an author?" (P(True)) 0.61 (31%); choosing among the top 4 + "none of these" picks a true author 58.9% vs 55.9% for the most frequent, saying "none" 30% of the time when none is true. Names in >= 3 of 20 samples: +8.0 true authors per 100 known test papers over the default answer, invented names 529 -> 167.
- Data: Minyan's slides 16-18 in the deck "Capstone-Research result"; her test split (6,374 papers; 4,271 known) and labels.
- Reproduce: her runs, not in our repo.
- Checked: their claim (Minyan).
- Not measured: on split v3 with our labels.
- Tags: counting, P(True), equal compute
- See also: selection.md 2026-11-01 name-score-auc-per-person
