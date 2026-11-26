# Selection and verification: how a frozen model can pick the right one among its own candidate answers

**Status:** agent literature notes, written 2026-11-26. Proposed reading only, nothing decided. Nobody re-checked these notes.
It adds to and corrects `../README.md`, `../report_hallucination_probes.md`, `../report_reverse_scoring.md` and
`../report_closest_work.md`; papers already described there are not repeated unless something is added or corrected.

## How to read these notes

- **Read level** of each paper:
  - `FULL TEXT (me)`: I downloaded the arXiv HTML (or PDF) and read the sections named, and copied the numbers from the text myself.
  - `FULL TEXT (tool)`: the fetch tool read the arXiv HTML page and returned an extract that I read. The tool reads only the first
    100,000 characters of a page, and it can copy a number wrongly. Check a number in the paper before it goes into our paper.
  - `ABSTRACT`: I read the arXiv record (title, authors, comments, abstract) only.
  - `TITLE`: the title came from a "cited by" list; not read. Listed only as a lead.
- Every number is **their claim**. The table or section is given when I have it.
- **URL**: the arXiv abstract page of the id. What I fetched in this session was that page, its `/html/` version, its PDF, or the
  arXiv API record of the same id.
- **Venue**: taken from the arXiv "comments" field or the page. "not on the arXiv page" means the page did not say; I did not fill it from memory.
- **Relation to us** uses one label: same operation as ours | baseline we must compare with | supports | contradicts | dataset we could use | background.
- Limit of this survey: the web search tool stopped after 9 searches (a shared limit of the session was used up). After that I
  could only fetch pages of papers whose ids I knew or found in "cited by" lists. See "Searches run" at the end.

---

# Part 1. Answers to the key questions

## Q1. Which selector is reported best for closed-book factual QA when the correct answer is in the pool but rare? By how much over majority vote and over sequence likelihood?

### Takeaway
No selector that uses only the model itself beats majority vote or sequence likelihood by more than about 1 to 5 points of
accuracy on closed-book factual QA. The two that do best are a trained probe on the hidden state of (question, answer) and an
explicit "is this answer correct?" score (P(True)); both leave most of the oracle gap open.

### Cited findings (all "their claim")
- Probe as selector, 1,000 samples + greedy, EntityQuestions (4 relations, incl. P50 author), mean of Llama-3-8B, Mistral-7B, Gemma-2-9B: greedy 21.2, random 13.3, majority 22.0, P(a|q) 22.3, probe 23.7, oracle (a correct sample is always chosen) 44.3, probe with the gold answer added by hand 32.0 (Table 1). So the probe is +1.7 points over majority and +1.4 over likelihood; 20.6 points of the oracle remain. — [Gekhman et al. 2025](https://arxiv.org/abs/2503.15299)
- Probe as selector, 30 samples, TriviaQA, non-instruct models: over all questions Mistral-7B greedy 0.63, majority 0.65, probe 0.62; Llama-8B greedy 0.66, majority 0.68, probe 0.68. The probe wins only in the stratum "consistently incorrect but the correct answer appears at least once" (Mistral: greedy 0.03, majority 0.00, probe 0.27) and loses in "mostly correct" (majority 1.00, probe 0.91) (Table 13, Appendix E). — [Orgad et al. 2025](https://arxiv.org/abs/2410.02707)
- P(True) per candidate against mean log-likelihood, 16 samples, 541 fresh Wikidata questions, Gemma-2-2B: 37.7% of questions have a correct candidate; plurality with a likelihood tie-break 23.1%; plurality with a P(True) tie-break 28.1% (+4.99, CI 2.7 to 7.3); argmax 116 vs 145 correct answers (+5.36 points). "Conversion" (correct final answer when the pool holds one) 61.3% → 74.5%. Greedy decoding alone reaches 27.54%, against 28.10% for verification plurality. In the other eight models the plurality gain runs from −1.61 (Qwen3.5-2B) to +3.40 (Qwen3.8-27B). — [Li et al. 2026](https://arxiv.org/abs/2609.33142)
- In the same paper a stronger likelihood baseline (likelihood scored under the chat template) removes about half of the gain (verification stays +2.03 points, CI 0.16 to 3.92), and a prior-corrected score (PMI: subtract the likelihood with the entity replaced by its type) does worse than mean log-likelihood. — [Li et al. 2026](https://arxiv.org/abs/2609.33142)
- Multiple choice over the model's own 4 samples, TruthfulQA, PaLM-2 Large: accuracy with sequence likelihood 48.23, length-normalised likelihood 52.75, multiple choice ("Sample and Select") 58.26, yes/no check of each sample ("Sample and Eval") 59.12 (Table 1). On TL;DR the gains are about 1 point. — [Ren et al. 2023](https://arxiv.org/abs/2312.09300)
- The same operation as a test, 14 models: picking one among the model's own candidates is on average not better than taking a random candidate. TriviaQA mean difference −0.99 points; LLaMA-2 7B −16.9; LLaMA-2 70B +3.2; GPT-3.5 +2.1; GPT-4 +0.2 (Table 2). — [Jiang et al. 2024](https://arxiv.org/abs/2404.04298)
- 36 candidates made by forcing each first character (A–Z, 0–9) and continuing greedily, Llama-3.1-8B, TriviaQA + NQ-Open + WebQuestions (13,635 questions, strict EM): the pool holds a correct answer for 64.2% of questions; greedy 50.0; select by total log-probability 52.2; beam search (8) 53.0; self-consistency (16 samples) 51.6; select by continuation log-probability 45.7 (Table 22). — [Sok et al. 2026](https://arxiv.org/abs/2610.23400)
- Within-question discrimination (share of correct/incorrect pairs of the same question that a confidence score orders right), 30 samples, reasoning tasks: verbal binary 52.2%, verbal 0–100 56.1%, response probability 59.0%, P(True) 62.3%. The best-calibrated score was the worst for selection. — [Taubenfeld et al. 2025](https://arxiv.org/abs/2502.06233)
- As a confidence score for the greedy answer (not as a selector), PaLM 540B: self-verification (P(True)) is worse than likelihood and than "how many of 10 samples repeat the greedy answer": NQ ROC-AUC 0.712 vs 0.843 (Table 1). — [Cole et al. 2023](https://arxiv.org/abs/2305.14613)
- Five models, binary truth questions: majority vote, confidence-weighted vote and "surprisingly popular" give no steady gain over one sample, because errors are shared. — [Denisov-Blanch et al. 2026](https://arxiv.org/abs/2603.06612)

### Inferences
- Reported gains of a selector are small in accuracy points even when the ranking metric (AUROC) improves by 0.08 to 0.12. Our
  forward-sum number (45.1% of pools of 8 with a true-author answer are converted) is below the 58 to 82% conversion that
  likelihood reaches on single-answer facts in Li et al. 2026; long-tail lists are harder than their setting.
- A selector helps where the correct answer is rare in the pool and hurts where it is already the majority (Orgad Table 13).
  A selector should therefore be switched on only when the pool has no clear majority.
- Greedy is a strong baseline: sample-then-select with the best selector was 0.6 points above greedy in Li et al. 2026.

### Gaps
- No paper found that reports these selectors on list-valued answers, or on facts first screened as "recognised in multiple choice".
- Ren et al. test multiple-choice selection only at n = 4 and not on long-tail facts; Jiang et al. do not report TriviaQA results by popularity.

## Q2. How does selection accuracy change with pool size and with the number of distinct options?

### Takeaway
A larger pool raises coverage much faster than accuracy: selection by vote or likelihood flattens while coverage keeps
growing. More options in one multiple-choice prompt lowers accuracy and raises position effects; nobody reports a safe number
above about 4 to 10 options.

### Cited findings
- Pool 1 → 16 samples (Gemma-2-2B): coverage 17.4% → 37.7%, accuracy with likelihood plurality 17.4% → 23.1%; only 28.0% of the added coverage becomes accuracy (Section 5.1, Table 3). — [Li et al. 2026](https://arxiv.org/abs/2609.33142)
- MATH, Llama-3-8B-Instruct: coverage 82.9% at 100 samples → 98.44% at 10,000, majority vote or a reward model 40.50% → 41.41%; selection "plateaus around 100 samples" (Section 4.1, Fig. 7). Not factual QA. — [Brown et al. 2024](https://arxiv.org/abs/2407.21787)
- 1,000 samples: oracle 44.3 vs probe 23.7 vs majority 22.0 (see Q1). — [Gekhman et al. 2025](https://arxiv.org/abs/2503.15299)
- Among 36 forced-start candidates the correct one is continued with lower entropy than the median of the other 35 in 82.7% of questions, but lower than the model's own (wrong) preferred start in only 39.9% (Appendix H). — [Sok et al. 2026](https://arxiv.org/abs/2610.23400)
- Vote and filter-vote systems can first improve and then get worse as the number of calls grows (abstract). — [Chen et al. 2024](https://arxiv.org/abs/2403.02419)
- Listwise selection among own samples in one prompt (USC): default 8 samples; TruthfulQA keeps improving up to 16, GSM8K drops at 16; the authors blame long context and imperfect counting (Fig. 3). — [Chen et al. 2023](https://arxiv.org/abs/2311.17311)
- Option-label prior: with balanced gold labels llama-30B chose A/B/C/D 34.6/27.3/22.3/15.8% of the time; moving the gold answer to A changes llama-30B accuracy by +15.2 and to D by −11.9 (MMLU, Table 1). Removing option letters cuts the bias (RStd 5.5 → 1.0 for gpt-3.5) but lowers accuracy. — [Zheng et al. 2023](https://arxiv.org/abs/2309.03882)
- 4 → 100 options (one task, Korean spelling errors): chance-normalised accuracy Gemini-3-Pro 0.98 → 0.86, EXAONE-4.0-32B 0.75 → 0.13, HyperCLOVAX-Think 0.90 → 0.20; at 100 options two models put 0.64 to 0.71 of their answers in the first 20 options (Tables 13, 4). — [Lee & Son 2026](https://arxiv.org/abs/2604.14634)
- When position bias is strong compared with the true preference, averaging over permutations gives a random choice; position preference differs by model (Claude Opus last, Llama-3-8B first) and grows with answer length (n = 2, 3, 5 options). — [Davidson et al. 2024](https://arxiv.org/abs/2407.06946)
- All 4! orders for 4 own candidates changed accuracy little: 58.26 → 58.87 (Table 4). — [Ren et al. 2023](https://arxiv.org/abs/2312.09300)
- Turning each cluster of equivalent samples into one option matters: without clustering AUROC 0.940 → 0.874 (Qwen2.5-32B, TriviaQA, Table 1); option order changes AUROC by 0.001 to 0.02. — [Cao et al. 2026](https://arxiv.org/abs/2606.03846)
- Listwise ranking: 20 shuffles of the list, aggregated, improve ranking; 5 shuffles give about 67% of the gain; lists of 10 to 20 items; GPT-3.5 "focused poorly" past about the 15th item. — [Tang et al. 2023](https://arxiv.org/abs/2310.07712)
- Pairwise knockout among N own candidates needs the model to prefer a correct over an incorrect answer more than half of the time; knockout at N = 8 beat majority vote at N = 64 for a two-model mix (science and maths multiple choice); no factual QA tested. — [Chen et al. 2024](https://arxiv.org/abs/2411.19477)

### Inferences
- Our fact "about 45 options, option 1 chosen in 34% of answers" is the known primacy effect at many options (Lee & Son) on top
  of an option-label prior (Zheng et al.). The cap of 8 options is in line with what papers use (4 to 8).
- Our fall of forward-sum from 45.1% (pool 8) to 26.9% (pool 32) matches the pattern "coverage grows, conversion falls".
- Two seeded option orders is fewer than what the papers that study order use (cyclic = n orders; Tang et al. 5 to 20 shuffles).

### Gaps
- No curve of multiple-choice accuracy against the number of options for closed-book factual candidates (the 100-option paper is one spelling task).
- No paper found that compares one prompt with many options against a tournament of small groups for factual answers.

## Q3. Which papers show selection quality by entity popularity? Does recognition hold up on the long tail?

### Takeaway
Papers report that recall, calibration and detection all get worse for rare entities, and that wrong answers tend to be more
popular than the true one. I found no paper that reports within-question selection accuracy by popularity bin. Verification
stays ahead of generation on thinly covered facts, but yes/no checks become "suggestible" on facts the model barely knows.

### Cited findings
- Wrong generated answers are more popular than the gold answer in roughly 40 to 70% of errors, and co-occur more with the question entity in 20 to 40%; among wrong answers, confidence (mean token probability) rises with question-answer co-occurrence (partial Spearman up to +0.656). Adding popularity features to confidence lifts AUROC 0.839 → 0.877. — [Ni et al. 2025](https://arxiv.org/abs/2505.17537)
- Detectors separate correct answers from "unassociated" hallucinations well (last-token probe AUROC 0.93; answer probability 0.86; subject popularity alone 0.87) but not from "associated" hallucinations, wrong answers that come from a real association with the subject (probe 0.69; probability 0.49; popularity 0.48) (LLaMA-3-8B, Table 2). 94% of unassociated hallucinations are in the low-popularity bin. — [Cheang et al. 2025](https://arxiv.org/abs/2510.09033)
- Verification gain over likelihood is concentrated in relations with a common-answer prior (+7.86 points vs +0.96 in the other six relations) and mostly vanishes when the entity is masked. — [Li et al. 2026](https://arxiv.org/abs/2609.33142)
- Total yes-confidence over a set of mutually exclusive candidate answers is higher for questions the model gets wrong: models accept claims they know little about (Qwen3-8B, TriviaQA). — [Wang & Stengel-Eskin 2025](https://arxiv.org/abs/2509.25532)
- Frontier models on real data with different coverage (stock prices high, NBA scores medium, lottery numbers low): each data set passes through "neither works", "verification works, generation does not", "both work"; lottery numbers never reach the last stage. One example: generation 0.50 vs verification 0.80 / 0.88. — [Davidson et al. 2026](https://arxiv.org/abs/2605.27564)
- Answers about popular entities are better calibrated than answers about long-tail entities (SelfCheckGPT and verbalised confidence; shown as curves, no numbers per group). — [Chen et al. 2024](https://arxiv.org/abs/2402.04957)
- Open-question accuracy by popularity: GPT-4 head 40.3%, torso 33.4%, tail 19.0%; Llama-2-70B 16.2 / 13.2 / 6.1 (Table 4). — [Sun et al. 2023](https://arxiv.org/abs/2308.10168)
- ChatGPT biography precision 80% for frequent entities → 16% for the rarest; a language model asked "true or false?" without retrieval is a poor fact checker (error of the estimated score up to 39.6 points, Table 3). — [Min et al. 2023](https://arxiv.org/abs/2305.14251)
- Already in our notes: Calderon et al. 2026 (popularity gap 21 points in recall, 5 in encoding).

### Inferences
- A high between-question AUROC on long-tail data can be a popularity detector: it tells rare questions from common ones, not the
  true candidate from the false ones of the same question. Our own probe result is within-paper, which is the right test.
- Our probe AUC (0.653 at ≤ 32 citations, 0.722 at ≥ 257) is the same direction as Cheang et al.: a plausible wrong name from the
  right neighbourhood (a real co-author-like name) is an "associated" error, the hard kind.
- P(True) per candidate is likely to say "yes" too often on our low bins (suggestibility); a score normalised over the pool is safer.

### Gaps
- No table of selection accuracy (or within-question AUROC) by popularity bin for any selector. This is a number only we would have.
- Mahaut et al. 2024 and Ni et al. 2025 do not give AUROC by popularity bin.

## Q4. Has anyone used the model's own multiple-choice recognition as the selector for its own generated candidates?

### Takeaway
Yes, the operation exists: Ren et al. 2023 (multiple choice over own samples), Jiang et al. 2024 (the same as a test, mostly
negative), Chen et al. 2023 (USC), Cao et al. 2026 (multiple choice over clustered own samples, for confidence only). None
applies it to facts screened as recognised-but-not-recalled, to long-tail facts by popularity, or to list answers.

### Cited findings
- Sample n = 4 answers, remove duplicates, label them A, B, C…, read the letter probabilities, optional "None of the above", optional average over all orders; hybrid: choose by multiple choice, then score by a yes/no check. — [Ren et al. 2023](https://arxiv.org/abs/2312.09300)
- The model sees its own n candidates as a numbered list and picks one at temperature 0; "in 54 out of 56 experiments" discrimination is not significantly better than generation. Non-autoregressive Flan-T5 / Flan-UL2 do better at discrimination (TriviaQA +5.8 / +4.2). When the wrong candidates are replaced by easy ones (answers to other questions), discrimination improves clearly. — [Jiang et al. 2024](https://arxiv.org/abs/2404.04298)
- Cluster 2 to 16 samples by an NLI model, one option per cluster + "None of the above", read the option probability as the confidence of the greedy answer; AUROC on TriviaQA 0.92 to 0.94 against at most about 0.90 for the best baseline; the choice is not used to change the answer. — [Cao et al. 2026](https://arxiv.org/abs/2606.03846)
- All samples in one prompt, "select the most consistent response"; TruthfulQA truthfulness PaLM 2-L greedy 62.1 → 67.7. — [Chen et al. 2023](https://arxiv.org/abs/2311.17311)
- Branch on the top-k first tokens, continue each greedily, choose by answer confidence summed over paths with the same answer: GSM8K Mistral-7B greedy 9.9%, 10 samples + vote 12.9%, CoT-decoding (k = 10) 25.1% (Tables 3–4). Reasoning tasks. — [Wang & Zhou 2024](https://arxiv.org/abs/2402.10200)
- Forced first characters + selection by the model's own likelihood gains +2.1 points; the authors conclude that "choosing among starts will need evidence from outside the model, such as retrieval". — [Sok et al. 2026](https://arxiv.org/abs/2610.23400)

### Inferences
- Our pipeline (forced distinct first tokens → greedy continuation → multiple choice over distinct candidates) is a combination
  of Wang & Zhou 2024 / Sok et al. 2026 (proposal) and Ren et al. 2023 (selection). The combination on recognised long-tail
  facts is not published as far as I could see, but each half is, and Sok et al. report that the selection half fails with
  likelihood scores. A reviewer will ask why multiple choice should succeed where their likelihood selection did not.
- Jiang et al.'s easy-distractor result says why recognition in our Step 1 (true list against other papers' teams) is easier than
  selection among the model's own candidates: own candidates are hard distractors.

### Gaps
- Not found: multiple-choice selection over own candidates evaluated on EntityQuestions / PopQA by popularity; the same with more than 4 options.
- I could not search OpenReview or the ACL Anthology (search limit), so a 2026 paper doing exactly this may exist.

## Q5. Probes used as selectors: which hidden state, how many labelled examples, does it transfer?

### Takeaway
Selectors read the hidden state at the end of (question + candidate answer), in the middle-to-late layers, with a linear
probe trained on 1,000 to 2,000 labelled questions. Probes transfer across models and languages better than across tasks; on
plausible wrong answers they are near 0.7 AUROC.

### Cited findings
- Linear logistic probe on the hidden state of the question followed by the answer as if the model had generated it (a "verify this answer" prompt gave similar results); one probe per layer, best layer chosen on a development set; scores level off in the last two thirds of the network (from layers 11–12 of 32); training set 2,000 questions (500 per relation), 1,000 was "very close"; one probe for 4 relations similar to one per relation; a correct greedy answer as the positive, a sampled wrong answer as the negative (A.5). — [Gekhman et al. 2025](https://arxiv.org/abs/2503.15299)
- Last token, attention-head outputs (better than residual by ≥ 3 points), 40+ training data sets: cross-task accuracy 69 to 70% against 64.8 for self-evaluation and 60.9 for probability; 10 examples per data set work about as well as 800; a probe trained on one data set (TruthfulQA) drops to 51–54% elsewhere. Not tested on the model's own generations. — [Liu et al. 2024](https://arxiv.org/abs/2407.08582)
- Truth information sits over the end-of-statement token, early-middle layers (layer 15 of LLaMA-2-13B shown); probes trained on a statement set and its negations transfer better; a probe trained on text likelihood ("likely" data) does worse than chance where likelihood and truth disagree. — [Marks & Tegmark 2023](https://arxiv.org/abs/2310.06824)
- 3-layer network on layer 24, about 54K T-REx statements: best of five estimator families on 8 models; trained on T-REx and tested on PopQA statements AUPRC 0.59–0.81, a drop of 0.15–0.31. — [Mahaut et al. 2024](https://arxiv.org/abs/2406.13415)
- Linear probe on the last layer, mean over the answer tokens, about 2K QA pairs per data set; used to rerank the top-7 next tokens at each step (weight 0.3 on the model's probability): TruthfulQA True*Info 27.5 → 41.1, NQ 32.8 → 35.0, SciQ 64.8 → 63.9 (Llama2-7b, Table 3). — [Liu et al. 2024b](https://arxiv.org/abs/2406.13230)
- On errors that the model repeats in all 15 samples, a supervised probe keeps AUROC about 0.79 (Llama3.1-8B, SciQ) while semantic entropy falls to 0.46, answer probability to 0.46 (Qwen2.5-7B) and P(True) to 0.63; adding a probe on a second model's hidden states lifts 0.79 → 0.87. — [Tan et al. 2025](https://arxiv.org/abs/2505.17656)
- Already in our notes: Orgad et al. 2025 (exact answer token, last token of the answer best; transfer is "skill-specific").

### Inferences
- For a probe selector on our data the cheapest design that matches the literature is: state at the last token of the candidate
  answer (or of each name), layers in the upper two thirds, linear probe, about 1,000 labelled build papers, trained on pairs
  from the same question. The expected gain over majority is small (Gekhman: +1.7 points) and comes from pools without a majority.
- Because own candidates are "associated" errors, expect about 0.65–0.70 within-question AUROC (Cheang; our 0.653–0.722), not 0.9.

### Gaps
- No paper found that trains a probe with few labels specifically for within-question ranking of names in a list.
- Transfer of a selector probe across relations is reported only as "similar" (Gekhman A.5), without numbers.

---

# Part 2. Corrections and additions to our earlier notes

| Earlier note | What to add or correct (their claim, where) |
|---|---|
| report_hallucination_probes.md and report_closest_work.md: Orgad et al., "using the probe to pick among 30 samples gains up to 30–40 points on question types where the right answer is sampled only sometimes" | True for those strata only. Over all TriviaQA questions the probe does not beat majority vote: Mistral-7B 0.62 vs majority 0.65 vs greedy 0.63; Llama-8B 0.68 vs 0.68 vs 0.66; and it loses where the model is mostly right (0.91 vs 1.00) (Table 13). |
| Same files: Inside-Out, "re-ranking with the probe gives +12% relative over greedy" | In points: greedy 21.2, majority 22.0, P(a|q) 22.3, probe 23.7, oracle 44.3 (Table 1). The probe is 1.7 points above majority. Probe details are in Q5. |
| report_closest_work.md Q2 lists "re-rank samples by MC, P(True), PMI or log P(title \| authors)" as cheap options | Evidence since then: PMI did worse than mean log-likelihood for selection (Li et al. 2026, Section 5.4); PMI_DC hurts instruction-tuned models when options are shown (Wiegreffe et al. 2023: text-davinci-003 MMLU 63.77 with listed options vs 54.04 with PMI_DC); multiple-choice self-selection is not better than a random own sample for most models (Jiang et al. 2024). |
| report_closest_work.md: Kadavath et al., "P(True) is calibrated" | For PaLM, P(True) was the worst confidence score, below likelihood (Cole et al. 2023, Table 1); for 7–12B open models white-box P(True) is "mostly no better than random" (Vashurin et al. 2024). For ranking the candidates of one question it is the best of four scores in Taubenfeld et al. 2025 and better than likelihood in 7 of 9 models in Li et al. 2026. So: weak across questions, useful within a question. |
| report_reverse_scoring.md: "not found: reverse scoring for closed-book entity recall" | Closest found now: InterrogateLLM (Yehuda et al. 2024) rebuilds the question from the answer and compares it with the original; its "Books" set is title → author and year (Llama-2-7B AUC 0.822 vs SelfCheckGPT 0.784). It detects, it does not rerank candidates. |
| README.md: "no published work uses steering to make a model state facts it recognises" | Not about steering, but two 2026 papers now work on the same gap with decoding instead: Sok et al. 2026 (first-token cueing) and Li et al. 2026 (availability / ranking / selection). See "Threats to our novelty". |

---

# Part 3. The map, paper by paper

## (a) Self-evaluation scores, listwise and pairwise selection, option bias

**Li, Yan, Arish, Banerjee (2026). "Knowing Is Not Choosing: What Explicit Verification Adds Beyond Generative Preference."** Venue not on the arXiv page. arXiv:2609.33142. https://arxiv.org/abs/2609.33142 — FULL TEXT (me): abstract, Sections 1–7, Table 1 text.
- Setting: Gemma-2-2B/9B/27B, Llama-3.1-8B, Qwen3-8B and four newer Qwen models; 600 Wikidata questions (9 name-valued relations + song year), 16 samples at T = 1; metrics: coverage, within-question pair-weighted AUROC, plurality accuracy, conversion.
- Did: splits factual recall into (1) is a correct candidate generated, (2) can a score rank it first, (3) is it selected. Compares mean log-likelihood, summed likelihood, chat-template likelihood, relation-prior PMI, P(True), entity-masked P(True). A pre-generation readout on the entity token predicts coverage (AUROC 0.78 / 0.82 / 0.69) but not selection.
- Numbers: see Q1–Q3. Also: reference matching hides most of the gain (1.29 points vs 4.99 under a stricter rule), because likelihood prefers outputs that list several options.
- Relation to us: **same operation as ours** (propose by sampling, select by a self-score; the closest paper). Differs: single-answer facts, no popularity bins, no multiple-choice selector, no forced first tokens, no probe on the candidate.

**Ren, Zhao, Vu, Liu, Lakshminarayanan (2023). "Self-Evaluation Improves Selective Generation in Large Language Models."** Venue not on the arXiv page. arXiv:2312.09300. https://arxiv.org/abs/2312.09300 — FULL TEXT (tool).
- Setting: PaLM-2 Large, GPT-3; TruthfulQA (817), TL;DR (1,000); accuracy, calibration-AUC, selective-AUC.
- Did and numbers: see Q1, Q2, Q4. With "None of the above" the calibration-AUC rises 53.17 → 72.59 at the same accuracy. No test of n other than 4. Asking the model to write several answers in one prompt gave worse candidates than sampling one at a time.
- Relation to us: **same operation as ours** (the multiple-choice selector). Differs: 4 options, misconception questions, no long tail, no lists.

**Chen, Aksitov, Alon, Ren, Xiao, Yin, Prakash, Sutton, Wang, Zhou (2023). "Universal Self-Consistency for Large Language Model Generation."** Venue not on the arXiv page. arXiv:2311.17311. https://arxiv.org/abs/2311.17311 — FULL TEXT (tool).
- Setting: PaLM 2-L, gpt-3.5-turbo; GSM8K, MATH, code, summarisation, TruthfulQA.
- Did: the model reads all its samples in one prompt and picks the most consistent one. Numbers: GSM8K greedy 85.7, vote 90.4, USC 90.2, oracle 96.2; TruthfulQA 62.1 → 67.7; five random orders change results by ±0.3 or less.
- Relation to us: **baseline we must compare with** (listwise choice by consistency, not by correctness). Differs: no rare-fact test.

**Cao, Kojima, Gambardella, Peng, Matsuo, Iwasawa (2026). "Clustered Self-Assessment."** Findings of ACL 2026 (arXiv comment). arXiv:2606.03846. https://arxiv.org/abs/2606.03846 — FULL TEXT (tool).
- Setting: Qwen2.5-7B/14B/32B, Qwen3-14B/30B-A3B, Gemma-3-12B/27B; TriviaQA, NQ (closed book), XSum; AUROC, Brier.
- Did and numbers: see Q2, Q4. With one option only the method becomes P(True) and AUROC drops (0.927 → 0.832, Qwen2.5-7B).
- Relation to us: **same operation as ours** (multiple choice built from the model's own distinct answers), used for confidence, not selection. Differs: needs an external NLI model for clustering.

**Wang, Stengel-Eskin (2025). "Calibrating Verbalized Confidence with Self-Generated Distractors" (DINCO).** ICLR 2026 (arXiv comment). arXiv:2509.25532. https://arxiv.org/abs/2509.25532 — FULL TEXT (tool; first 100k of 140k characters).
- Setting: Qwen3-8B/1.7B, Llama-3.2-3B, Gemma-3-4B on TriviaQA; GPT-4.1, Gemini-2.5-Flash on SimpleQA; biographies; ECE, Brier, AUC.
- Did: makes alternative answers by beam search, asks for a yes-confidence on each separately, divides the main answer's confidence by the total (weighted by an NLI model), averages with self-consistency. Numbers: TriviaQA Qwen3-8B ECE 0.097 vs 0.149 best baseline; 10 calls beat self-consistency with 100 samples.
- Relation to us: **supports** normalising a yes/no score over the pool. Differs: calibration of one answer, not selection.

**Li, Wang, Feng, Zhu, Wang, Chua (2024). "Think Twice Before Trusting" (T³).** Venue not on the arXiv page. arXiv:2403.09972. https://arxiv.org/abs/2403.09972 — FULL TEXT (tool).
- Setting: GPT-3.5, GLM-4, Gemini; sentiment, NLI, commonsense multiple choice; candidates are the data set's options.
- Did: the model writes a justification for every candidate, then gives probabilities for all with the justifications shown, averaged over two orders. AUROC e.g. SNLI 77.9 vs 69.0; TruthfulQA 62.3, close to baselines.
- Relation to us: **background**. Differs: candidates given by the data set; no factual recall.

**Taubenfeld, Sheffer, Ofek, Feder, Goldstein, Gekhman, Yona (2025). "Confidence Improves Self-Consistency in LLMs" (CISC).** Venue not on the arXiv page. arXiv:2502.06233. https://arxiv.org/abs/2502.06233 — FULL TEXT (tool).
- Setting: 9 open models (Gemma2, Qwen2.5, Mistral); GSM8K, MATH, MMLU-Pro, Big-Bench-Hard.
- Did: vote weighted by a softmax of a confidence score with a tuned temperature. P(True) weighting needs 46% fewer samples at budget 10; accuracy +1.1 to +1.6 points. Introduces within-question discrimination (Q1).
- Relation to us: **baseline we must compare with** (frequency × self-score), and the right metric for a selector. Differs: reasoning tasks.

**Cole, Zhang, Gillick, Eisenschlos, Dhingra, Eisenstein (2023). "Selectively Answering Ambiguous Questions."** EMNLP 2023 (arXiv comment). arXiv:2305.14613. https://arxiv.org/abs/2305.14613 — FULL TEXT (tool).
- Setting: PaLM 540B/62B/8B, Flan-PaLM; NQ-Open, TriviaQA, AmbigQA, SituatedQA; 10 samples at T = 0.5.
- Numbers: NQ coverage at 80% accuracy: repetition 45.4, likelihood 44.2, self-verification 9.0; instruction tuning hurts likelihood as a confidence score, sampling recovers it.
- Relation to us: **supports** "how often an answer occurs" as a strong baseline; **contradicts** P(True) as a general score.

**Wang, Zhou (2024). "Chain-of-Thought Reasoning Without Prompting" (CoT-decoding).** Venue not on the arXiv page. arXiv:2402.10200. https://arxiv.org/abs/2402.10200 — FULL TEXT (me, PDF pages 1–10, partial).
- Setting: Mistral-7B, PaLM-2, Gemma-7B; GSM8K and other reasoning tasks.
- Did: take the top-k tokens at the first decoding step, continue each greedily, score each path by the gap between the top two token probabilities on the answer tokens, sum the score over paths with the same answer. Numbers in Q4. The majority answer over the k paths is often wrong ("the majority answer is unlikely to be the correct one", Table 1 discussion).
- Relation to us: **same operation as ours** for the proposal step (forced distinct first tokens, greedy continuation). Differs: reasoning tasks; selection by answer-token confidence.

Self-rating and verbalised confidence (ABSTRACT unless said):
- Tian et al. (2023), "Just Ask for Calibration", EMNLP 2023, arXiv:2305.14975, https://arxiv.org/abs/2305.14975: for ChatGPT, GPT-4, Claude verbalised confidence is better calibrated than token probabilities on TriviaQA, SciQ, TruthfulQA (ECE down "by a relative 50%"). background.
- Xiong et al. (2023), "Can LLMs Express Their Uncertainty?", ICLR 2024, arXiv:2306.13063, https://arxiv.org/abs/2306.13063: verbalised confidence is overconfident; sampling + aggregation helps. background.
- Yang, Tsai, Yamada (2024), "On Verbalized Confidence Scores for LLMs", arXiv:2412.14737, https://arxiv.org/abs/2412.14737. background.
- Meyer et al. (2026), "An Analysis of Training-Free Self-Reported Confidence in Language Models", workshop, arXiv:2609.20541, https://arxiv.org/abs/2609.20541: 100 TriviaQA questions, two model families; verbalised confidence AUROC 0.956 / 0.937, three-sample agreement 0.765 / 0.790; 4 of 9 and 2 of 8 errors had unanimous sample support. supports "agreement amplifies shared errors"; tiny sample.
- Phalod (2026), "When Should a Language Model Trust Itself?", arXiv:2605.02915, https://arxiv.org/abs/2605.02915: self-verification against mean and summed log-likelihood on ARC-Challenge and TruthfulQA-MC; helps on ARC for Qwen and Phi-2, but "LL-SUM often remains the stronger practical baseline" on TruthfulQA-MC. contradicts self-verification as a general score.
- Nguyen (2026), "Zero-Shot Confidence Estimation for Small LLMs", arXiv:2605.02241, https://arxiv.org/abs/2605.02241: mean token log-probability matches or beats trained routers (AUROC 0.650–0.714 vs 0.644–0.676 in distribution). background.
- Kapikiran, Decker, Runkler (2026), "Also Small Models Can Reasonably Self-Evaluate Their Confidence", arXiv:2609.39478, https://arxiv.org/abs/2609.39478. background.
- Zhao et al. (2024), "Fact-and-Reflection (FaR)", Findings of ACL 2024, arXiv:2402.17124, https://arxiv.org/abs/2402.17124: ECE down 23.5%. background.
- Chen & Mueller (2023), "Quantifying Uncertainty in Answers from any Language Model" (BSDetector), arXiv:2308.16175, https://arxiv.org/abs/2308.16175: consistency + self-reflection; also picks the most confident of several answers. baseline (abstract only).

Option order and position bias (ABSTRACT unless said):
- Zheng, Zhou, Meng, Zhou, Huang (2023), "Large Language Models Are Not Robust Multiple Choice Selectors" (PriDe), venue not on the arXiv page, arXiv:2309.03882, https://arxiv.org/abs/2309.03882 — FULL TEXT (tool). 20 models, MMLU / ARC / CSQA, 2 to 5 options. The main cause is a prior over the option letters, not the position. PriDe estimates that prior from permutations on about 5% of the questions and divides it out (cost ×1.15; accuracy +1.2); cyclic permutation costs ×n and gives +4.9 (MMLU); all n! orders cost ×24. **supports** debiasing; baseline for our two-order average.
- Pezeshkpour & Hruschka (2023), arXiv:2308.11483, https://arxiv.org/abs/2308.11483: reordering options changes accuracy by "approximately 13% to 75%"; the sensitivity arises when the model is uncertain between its top choices. supports.
- Robinson, Rytting, Wingate (2022), ICLR 2023, arXiv:2210.12353, https://arxiv.org/abs/2210.12353: showing all options with letters works better than scoring each option alone, for models that bind letters to options well. background.
- Wei et al. (2024), Findings of ACL 2024, arXiv:2406.03009, https://arxiv.org/abs/2406.03009; Choi et al. (2024), ACL 2025, arXiv:2409.18857, https://arxiv.org/abs/2409.18857 (an extra auxiliary option reduces bias); Li et al. (2024) CalibraEval, arXiv:2410.15393, https://arxiv.org/abs/2410.15393; Jeong et al. (2025) SCOPE, arXiv:2507.18182, https://arxiv.org/abs/2507.18182 (measures the position prior with a content-free prompt). background, methods to reduce option bias.
- Wang et al. (2024), "'My Answer is C'", Findings of ACL 2024, arXiv:2402.14499, https://arxiv.org/abs/2402.14499: the first-token letter probability and the written answer disagree in over 60% of cases for some instruction-tuned models. supports checking that the letter read-out matches what the model writes.
- Wiegreffe et al. (2024), "Answer, Assemble, Ace", ICLR 2025, arXiv:2407.15018, https://arxiv.org/abs/2407.15018: where in the layers the answer letter is chosen. background.
- Wang et al. (2023), "Large Language Models are not Fair Evaluators", arXiv:2305.17926, https://arxiv.org/abs/2305.17926: the order of two responses flips a pairwise judgment (Vicuna "beats" ChatGPT on 66 of 80 queries by ordering alone). supports order averaging for pairwise selection.
- Cho, So, Lee (2025), "Choices Speak Louder than Questions", ICLR 2026 (arXiv journal field), arXiv:2502.18798, https://arxiv.org/abs/2502.18798: answers are driven by the options more than by the question; a score that measures the shift caused by the question (NPSQ). supports an options-only control.
- Lee & Son (2026), "Pushing the Boundaries of Multiple Choice Evaluation to One Hundred Options", arXiv:2604.14634, https://arxiv.org/abs/2604.14634 — FULL TEXT (tool). Numbers in Q2. **supports** our 45-option observation. Differs: one Korean spelling task.
- Davidson et al. (2024), "Self-Recognition in Language Models", EMNLP 2024, arXiv:2407.06946, https://arxiv.org/abs/2407.06946 — FULL TEXT (tool). Models pick the "best" answer among options written by several models, whoever wrote it. Findings on position in Q2. supports.
- Park, Pyun, Jo (2025), "Bridging the Knowledge-Prediction Gap in LLMs on Multiple-Choice Questions" (KAPPA), ICML 2026 (arXiv comment), arXiv:2509.23782, https://arxiv.org/abs/2509.23782: hidden states hold the right option even when the output is wrong; an inference-time edit aligns a "knowledge" and a "prediction" subspace. background (a probe beats the letter read-out).
- Kumar et al. (2023), "Conformal Prediction with LLMs for Multi-Choice QA", arXiv:2305.18404, https://arxiv.org/abs/2305.18404. background.

Listwise, setwise, pairwise, tournament (ABSTRACT unless said):
- Tang et al. (2023), "Found in the Middle: Permutation Self-Consistency", NAACL 2024, arXiv:2310.07712, https://arxiv.org/abs/2310.07712 — FULL TEXT (tool). Numbers in Q2. supports many shuffles.
- Sun et al. (2023) RankGPT, EMNLP 2023, arXiv:2304.09542, https://arxiv.org/abs/2304.09542 (sliding window over long lists); Zhuang et al. (2023) Setwise, SIGIR 2024, arXiv:2310.09497, https://arxiv.org/abs/2310.09497 (compare small sets, not pairs or full lists); Qin et al. (2023) Pairwise Ranking Prompting, NAACL 2024, arXiv:2306.17563, https://arxiv.org/abs/2306.17563; Jiang, Ren, Lin (2023) LLM-Blender, ACL 2023, arXiv:2306.02561, https://arxiv.org/abs/2306.02561 (trained pairwise ranker, then fusion of the top candidates). background from passage ranking: how to handle more candidates than fit one prompt.
- Chen, Pan, Li, Ding, Zhou (2024), "Provable Scaling Laws for the Test-Time Compute of LLMs", NeurIPS 2025 (arXiv comment), arXiv:2411.19477, https://arxiv.org/abs/2411.19477 — FULL TEXT (tool). Knockout and league tournaments among own candidates; conditions and numbers in Q2. **baseline we must compare with** if we try pairwise selection. Differs: multiple-choice science questions.
- Other best-of-N selectors on reasoning tasks: Kang, Zhao, Song (2025) Self-Certainty, NeurIPS 2025, arXiv:2502.18581, https://arxiv.org/abs/2502.18581; Chen et al. (2025) SETS, TMLR, arXiv:2501.19306, https://arxiv.org/abs/2501.19306; Zhao, Awasthi, Gollapudi (2025) "Sample, Scrutinize and Scale", arXiv:2502.01839, https://arxiv.org/abs/2502.01839 ("frontier models demonstrate remarkably weak out-of-box verification"; comparing across responses helps locate errors); Xie et al. (2023) self-evaluation guided beam search, NeurIPS 2023, arXiv:2305.00633, https://arxiv.org/abs/2305.00633; Yin et al. (2024) AoR, LREC-COLING 2024, arXiv:2405.12939, https://arxiv.org/abs/2405.12939; Wang et al. (2024) Soft Self-Consistency, ACL 2024, arXiv:2402.13212, https://arxiv.org/abs/2402.13212; Wang, Wang, Huang (2025) ranked voting, Findings of ACL 2025, arXiv:2505.10772, https://arxiv.org/abs/2505.10772 (each sample gives a ranked list of answers; Borda / instant-runoff). background.

## (b) Generation versus discrimination

**Jiang, Zhang, Weller, Weir, Van Durme, Khashabi (2024). "SELF-[IN]CORRECT: LLMs Struggle with Discriminating Self-Generated Responses."** AAAI (per a search-result link to ojs.aaai.org, not opened). arXiv:2404.04298. https://arxiv.org/abs/2404.04298 — FULL TEXT (tool).
- Setting: Phi-3, LLaMA-2 and LLaMA-3 (base and chat), Mixtral, GPT-3.5, GPT-4; GSM8K, TriviaQA (no context), TruthfulQA, MT-Bench.
- Did and numbers: see Q1, Q4. In a re-test of Self-Refine, models preferred the refined output only about 54% of the time.
- Relation to us: **contradicts** (the multiple-choice selector over own candidates may add nothing). Differs: candidates are plain samples; popular trivia; no screening for "recognised" items.

**West, Lu, Dziri, Brahman, Li, Hwang, Jiang, Fisher, Ravichander, Chandu, Newman, Koh, Ettinger, Choi (2023). "The Generative AI Paradox."** Venue not on the arXiv page. arXiv:2311.00059. https://arxiv.org/abs/2311.00059 — FULL TEXT (tool; numbers are in a figure the tool could not read).
- Setting: GPT-3.5, GPT-4 and image models against humans; 13 language data sets; no closed-book factual QA.
- Did: compares generation with "selective" (multiple choice) and "interrogative" (questions about the own output) evaluation. The hypothesis (as good as humans at generating, worse at discriminating) holds for at least one model on 10 of 13 data sets and for both models on 7; GPT-4 on XSUM 100% with easy negatives, 19% with hard negatives.
- Relation to us: **background** (the opposite gap to ours: generates well, discriminates worse than humans). Hard negatives matter.

**Davidson, Surina, Gulcehre (2026). "The Future of Facts: Tracing the Factual Generation-Verification Gap."** NeurIPS 2026 (per a search-result link to neurips.cc, not opened). arXiv:2605.27564. https://arxiv.org/abs/2605.27564 — FULL TEXT (tool; first 100k of 190k characters).
- Setting: Gemma 3, Qwen 3, Phi-4, Llama 3.2 (two sizes each) trained on invented facts; Gemini 3 Flash and GPT 5.4 on real data with different coverage.
- Did: yes/no verification (accept the true value, reject a corrupted one) against open generation. Verification is learned before generation, survives later fine-tuning better, and after a fact is updated the model can verify both the old and the new answer. No test of verification as a selector ("did not evaluate mitigations" such as best-of-N).
- Relation to us: **supports** (recognition without recall is an expected stage for thinly covered facts). Differs: yes/no, not multiple choice; no selection.

**Sok, Yeom, Park, Park, Lee, Kim (2026). "On the Tip of the Tongue: First-Token Cueing as a Behavioral Probe of Recall Failures in LLMs."** Venue not on the arXiv page. arXiv:2610.23400. https://arxiv.org/abs/2610.23400 — FULL TEXT (me): Sections 1–8, Tables 1, 2, 22, Appendix H.
- Setting: 16 models (Gemma 3, Llama 3.1/3.2, Qwen 2.5; 270M to 72B); TriviaQA, NQ-Open, WebQuestions, MKQA (7 languages); judge model + exact match.
- Did: prefill the first token of the gold answer (an oracle, not a method). It fixes 40 to 50% of baseline errors on answers of two or more tokens in most models. The first token recovers more errors than all longer gold prefixes together. 43% of Llama-3.1-8B errors already have the right start inside the top-p 0.95 first-token set (Table 1). With two starts of equal prior (crossed-cue control) the model continues the correct one with lower entropy in 60 to 67% of questions; choosing by that confidence recovers a third to two thirds of the oracle gain (Table 2). Without the gold answer: Table 22 (Q1).
- Relation to us: **same operation as ours** (forced first tokens as candidates; selection by the model's own score), reported as failing. Differs: popular trivia, single answers, selection only by likelihood or entropy, no multiple choice, no probe, no popularity bins.

**Yeom, Sok, Kim, Park, Park, Kim (2026). "Hallucination as Commitment Failure."** Venue not on the arXiv page. arXiv:2605.22007. https://arxiv.org/abs/2605.22007 — FULL TEXT (tool; first 100k of 130k).
- Setting: Qwen3.5 0.8–9B, Qwen2.5-72B, Llama 1B–70B, base and instruct; TriviaQA, NQ-Open.
- Did: sums first-token probability over all surface forms of the correct answer. 16 to 47% of instruct-model hallucinations have at least 0.2 mass on the correct concept, more in larger models; in failures the mass is spread over aliases (largest single correct form 0.26 vs 0.78 in matched correct answers). Choosing the best alias group instead of the best token fixed only 1.8 to 6.7% of failures.
- Relation to us: **supports** merging surface forms before scoring (for us: name variants). Differs: needs gold aliases.

**Rodriguez, Ding, Erk, Durrett (2025). "RankAlign."** COLM 2025 (arXiv comment). arXiv:2504.11381. https://arxiv.org/abs/2504.11381 — FULL TEXT (tool).
- Did: correlation between generator log-odds and yes/no validator log-odds over all candidate answers; low on TriviaQA (19.4 on correct answers, Gemma-2-2B). Training the validator to match the generator closes the gap; it needs fine-tuning and can hurt generation.
- Relation to us: **background** (the generator and the validator rank candidates differently, which is why a second score can add information). Not usable with a frozen model.

**Rodriguez, Zhang, Erk, Durrett (2026). "Improving LLMs via Validator-to-Generator Alignment" (FLORA).** Venue not on the arXiv page. arXiv:2607.02668. https://arxiv.org/abs/2607.02668 — FULL TEXT (tool).
- Did: corrects the generator score for string frequency before comparing with the validator: either PMI (subtract log P(y)) or "NegFC" (subtract the log-probability of y when the model is asked for an incorrect answer). Before any training (Table 1): instruction following raw 16.3, PMI 44.0, Neg 25.3; code raw 34.1, PMI 22.4, Neg 38.5; hyponymy raw 31.5, PMI 50.0, Neg 48.0. "Neither correction dominates."
- Relation to us: **background**, one new prior-correction form (NegFC) to try without training. No factual QA tested.

Other (ABSTRACT):
- Chen et al. (2026), "Judging Is Not Enumerating", arXiv:2608.01000, https://arxiv.org/abs/2608.01000: models judge membership in a set far better than they write the set (gap +0.29 to +0.34 F1); the main error is omission. supports (lists: recognising members is easier than listing them).
- Bandyopadhyay (2026), "Can LLMs Judge Better Than They Generate?", arXiv:2606.28050, https://arxiv.org/abs/2606.28050: with a context passage, generation beats self-evaluation on 3 of 4 data sets. contradicts "evaluation is easier" in reading tasks; not closed book.
- Balepur et al. (2024), "Reverse Question Answering", NAACL 2025, arXiv:2410.15512, https://arxiv.org/abs/2410.15512: 16 models; writing a question for a given answer is slightly easier than answering for text answers, much harder for numbers; errors correlate inversely with answer frequency. background for reverse checks.
- Mancoridis & Hitzig (2026), "The Consistency Dilemma in LLMs", arXiv:2606.30653, https://arxiv.org/abs/2606.30653: models whose generator and evaluator agree more are also more vulnerable to (planted clinical) mistakes. background.
- Liu, Kaneko, Chu (2026), "Speak vs. Know", arXiv:2610.27648, https://arxiv.org/abs/2610.27648: the verbalised distribution and the log-probability distribution give a different top answer for 37% of survey questions. background.
- Myrzakhan et al. (2024), "Open-LLM-Leaderboard: From Multi-choice to Open-style Questions", arXiv:2406.07545, https://arxiv.org/abs/2406.07545. background.
- Yona, Honovich, Levy, Aharoni (2024), "Keep Guessing? When Considering Inference Scaling, Mind the Baselines", venue not on the arXiv page, arXiv:2410.15466, https://arxiv.org/abs/2410.15466 — FULL TEXT (tool). Coverage from many samples is partly guessing: on EntityQuestions, guessing the k most frequent training answers of the relation beats the model's own samples at large k for some relations. **baseline we must compare with** (a "most frequent names in the field" pool as a guessing control for pass@k).
- Panickssery, Bowman, Feng (2024), arXiv:2404.13076, https://arxiv.org/abs/2404.13076, and Xu et al. (2024), "Pride and Prejudice", arXiv:2402.11436, https://arxiv.org/abs/2402.11436: models favour their own text when they judge. background (risk for a selector that sees the greedy answer among the options).
- Long tail: Kandpal et al. (2022), ICML 2023, arXiv:2211.08411, https://arxiv.org/abs/2211.08411; Mallen et al. (2022) PopQA, ACL 2023, arXiv:2212.10511, https://arxiv.org/abs/2212.10511 (**dataset we could use**: 14k questions with popularity); Sun et al. (2023) Head-to-Tail, NAACL 2024, arXiv:2308.10168, https://arxiv.org/abs/2308.10168 — FULL TEXT (tool) (**dataset we could use**: 18,171 questions by head / torso / tail, incl. an Academics domain from MAG / DBLP).

## (c) Probes on hidden states as truth detectors and rerankers

Full entries are in Q5 for Gekhman et al. 2025 (COLM 2025, arXiv:2503.15299, FULL TEXT (me): Sections 1–4, A.1, A.5, Table 1), Liu et al. 2024 (EMNLP 2024, arXiv:2407.08582, FULL TEXT (tool)), Marks & Tegmark 2023 (COLM 2024, arXiv:2310.06824, FULL TEXT (tool)), Mahaut et al. 2024 (arXiv:2406.13415, FULL TEXT (tool)), Liu, Fatahi Bayat, Wang 2024 (EMNLP 2024, arXiv:2406.13230, FULL TEXT (tool)), Tan et al. 2025 (EMNLP 2025, arXiv:2505.17656, FULL TEXT (tool)) and Orgad et al. 2025 (ICLR 2025, arXiv:2410.02707, FULL TEXT (me): Section 6 and Appendix E tables). Relation to us: Gekhman and Orgad are **same operation as ours** for a probe selector (which we have not run); the others are **background** on where to read and how far a probe transfers.

**Cheang, Chan, Zhang, Deng (2025). "Do LLMs Really Know What They Don't Know? Internal States Mainly Reflect Knowledge Recall Rather Than Truthfulness."** Findings of ACL 2026 (per the reference list of arXiv:2609.33142). arXiv:2510.09033. https://arxiv.org/abs/2510.09033 — FULL TEXT (tool; first 100k of 124k).
- Setting: LLaMA-3-8B, Mistral-7B-v0.3; Wikidata cloze queries; 3,506 correct, 1,406 associated and 7,381 unassociated hallucinations (LLaMA).
- Did and numbers: see Q3. Refusal tuning on unassociated errors generalises (82%) but catches only 28% of associated ones.
- Relation to us: **contradicts** the hope that a probe separates a true name from a plausible wrong one. Differs: between-question detection, single answers.

Other probe papers (ABSTRACT unless said):
- Burns et al. (2022) CCS, ICLR 2023, arXiv:2212.03827, https://arxiv.org/abs/2212.03827: unsupervised direction, +4% over zero-shot on 10 data sets. Farquhar et al. (2023), arXiv:2312.10029, https://arxiv.org/abs/2312.10029: such unsupervised methods find the most prominent feature, not knowledge. Levinstein & Herrmann (2023), arXiv:2307.00175, https://arxiv.org/abs/2307.00175: SAPLMA and CCS "fail to generalize in very basic ways". **contradicts** label-free probes.
- Bürger, Hamprecht, Nadler (2024), "Truth is Universal", NeurIPS 2024, arXiv:2407.12831, https://arxiv.org/abs/2407.12831: a two-dimensional truth subspace handles negation; 94% accuracy on true/false statements. background.
- Liu, Casper, Hadfield-Menell, Andreas (2023), "Cognitive Dissonance", EMNLP 2024, arXiv:2312.03729, https://arxiv.org/abs/2312.03729: a probe and a direct query are right on different subsets; ensembling the two helps; much of a probe's lead is calibration. **supports** combining a probe with an output score.
- Duan, Yang, Tam (2024), arXiv:2402.09733, https://arxiv.org/abs/2402.09733; Su et al. (2024) MIND, arXiv:2403.06448, https://arxiv.org/abs/2403.06448 (labels made without annotation). background.
- Kapoor et al. (2024), NeurIPS 2024, arXiv:2406.08391, https://arxiv.org/abs/2406.08391: "a thousand graded examples are sufficient" to train an uncertainty estimate (LoRA) that beats prompting, and it also works on other models' answers. background on label budget; not a frozen model.
- Kantamneni et al. (2025), "Are Sparse Autoencoders Useful? A Case Study in Sparse Probing", arXiv:2502.16681, https://arxiv.org/abs/2502.16681: SAE probes do not beat plain probes in few-label settings. background.
- Simhi et al. (2025), "Trust Me, I'm Wrong" (CHOKE), arXiv:2502.12964, https://arxiv.org/abs/2502.12964: wrong answers given with high certainty although the model answers correctly under another prompt; existing mitigations work worse on them; a probe-based mitigation does better. background (confidence-based selectors miss these).
- Shyamal et al. (2026) SCATR, arXiv:2604.16535, https://arxiv.org/abs/2604.16535: a small scorer on hidden states trained on a small calibration set ranks N candidates, up to +9% over confidence heuristics on maths and code. Piotrowski et al. (2025) LiLaVe, arXiv:2504.16760, https://arxiv.org/abs/2504.16760: the same idea with best-of-n and conditional voting. Zhang et al. (2025), arXiv:2504.05419, https://arxiv.org/abs/2504.05419: probes verify intermediate answers of reasoning models. background: probe selectors exist for reasoning tasks.
- Bhatnagar et al. (2026) DRIFT, arXiv:2601.14210, https://arxiv.org/abs/2601.14210: a light probe on intermediate layers that runs before the answer is produced; best AUROC in 10 of 12 settings on four QA sets. background.
- Hussain & Kantarcioglu (2026) PARALLAX, NeurIPS 2026 submission (arXiv comment), arXiv:2605.17028, https://arxiv.org/abs/2605.17028: "four of the six corpora embed the ground-truth answer directly in the input prompt"; a text-similarity baseline gets near-perfect detection without model internals; 22 detectors, 12 models re-tested. **contradicts** many reported probe scores; a caution for our own probe controls.
- Jang et al. (2026), "Isolating a Language Model's Judgment with a Label-Free Subspace", arXiv:2610.21256, https://arxiv.org/abs/2610.21256: removing an "expression" subspace keeps a correctness probe reliable under changed instructions (negated question: AUROC 0.504 → 0.825 for entailment). background.
- Karbasi et al. (2025), "(Im)possibility of Automated Hallucination Detection", arXiv:2504.17004, https://arxiv.org/abs/2504.17004: theory; detection from positive examples alone is as hard as language identification, labelled negative examples make it possible. background (argues for labelled wrong answers).

## (d) Uncertainty and consistency

- Kuhn, Gal, Farquhar (2023), "Semantic Uncertainty", ICLR 2023, arXiv:2302.09664, https://arxiv.org/abs/2302.09664; Lin, Trivedi, Sun (2023), TMLR, arXiv:2305.19187, https://arxiv.org/abs/2305.19187; Nikitin et al. (2024) Kernel Language Entropy, arXiv:2405.20003, https://arxiv.org/abs/2405.20003; Duan et al. (2023) SAR, ACL 2024, arXiv:2307.01379, https://arxiv.org/abs/2307.01379; Bakman et al. (2024) MARS, ACL 2024, arXiv:2402.11756, https://arxiv.org/abs/2402.11756; Lin, Trivedi, Sun (2024) Contextualized Sequence Likelihood, arXiv:2406.01806, https://arxiv.org/abs/2406.01806; Lyu et al. (2024), AAAI 2024, arXiv:2402.13904, https://arxiv.org/abs/2402.13904; Zhao et al. (2023), NAACL 2024, arXiv:2310.17918, https://arxiv.org/abs/2310.17918; Zhang et al. (2023) SAC3, EMNLP 2023, arXiv:2311.01740, https://arxiv.org/abs/2311.01740; Huang et al. (2024) rank-calibration, arXiv:2404.03163, https://arxiv.org/abs/2404.03163; Yona, Aharoni, Geva (2024), EMNLP 2024, arXiv:2405.16908, https://arxiv.org/abs/2405.16908. All ABSTRACT. background: scores of one answer's reliability from sample agreement or weighted likelihood. They score a question; they do not choose among its candidates.
- **Aichberger, Schweighofer, Hochreiter (2024), "Rethinking Uncertainty Estimation in LLMs" (G-NLL).** ICLR 2026 (arXiv comment). arXiv:2412.15176. https://arxiv.org/abs/2412.15176 — FULL TEXT (tool; first 100k of 141k). Llama-3.1 8B/70B, Falcon Mamba; TriviaQA, SVAMP, NQ-Open. The negative log-likelihood of the greedy answer (mean AUROC 0.721) beats semantic entropy (0.690) and predictive entropy (0.677) from 10 samples; the authors argue that length normalisation is the wrong approximation. **supports** plain summed likelihood as a baseline that is hard to beat.
- **Vashurin et al. (2024), "Benchmarking Uncertainty Quantification Methods for LLMs with LM-Polygraph."** TACL 2025 (arXiv comment). arXiv:2406.15627. https://arxiv.org/abs/2406.15627 — FULL TEXT (tool; first 100k of 249k). For outputs of 1–2 tokens maximum sequence probability has PRR 0.71 against 0.64 for the best sample-diversity method; for long outputs it drops to 0.26 and sample-diversity methods lead (Table 4). P(True) on 7–12B models is "mostly no better than random". Conditional PMI and PMI are among the tested scores. **baseline we must compare with**: short answers → likelihood; long answers (our lists) → sample agreement.
- **Janiak et al. (2025), "The Illusion of Progress: Re-evaluating Hallucination Detection in LLMs."** Preprint under review. arXiv:2508.08285. https://arxiv.org/abs/2508.08285 — FULL TEXT (tool). With a judge model instead of ROUGE, detector AUROC falls by up to 45.9%; answer length alone rivals EigenScore and perplexity; semantic entropy is the most stable. **contradicts** many detector claims; for us: control for answer length (our lists differ in length).
- Malinin & Gales (2020), "Uncertainty Estimation in Autoregressive Structured Prediction", arXiv:2002.07650, https://arxiv.org/abs/2002.07650 — ABSTRACT. Source of length-normalised sequence scores and of the PRR metric. background.
- Popularity: **Ni, Bi, Guo, Cheng (2025), "Popular but Wrong"**, EMNLP 2026 main (arXiv comment), arXiv:2505.17537, https://arxiv.org/abs/2505.17537 — FULL TEXT (tool). Movies (title → director), Songs (song → performer), Basketball (player → birthplace); six models. Numbers in Q3. **supports** a prior correction for popular answers. **Chen, Perez-Lebel, Suchanek, Varoquaux (2024), "Reconfidencing LLMs from the Grouping Loss Perspective"**, Findings of EMNLP 2024, arXiv:2402.04957, https://arxiv.org/abs/2402.04957 — FULL TEXT (tool). YAGO questions (birth date, founder, composer); see Q3. supports.
- Agreement fails when errors are shared: **Denisov-Blanch et al. (2026), "Consensus is Not Verification"**, venue not on the arXiv page, arXiv:2603.06612, https://arxiv.org/abs/2603.06612 — FULL TEXT (tool): the most common wrong answer makes up 65–87% of wrong MATH answers; temperature changes the plurality answer in 2.9% of cases. **Tan et al. 2025** (above). Bahuguna (2026), arXiv:2608.11403, https://arxiv.org/abs/2608.11403 (ABSTRACT; majority vote lowers accuracy on most GPQA Diamond problems for 7–8B models; minority samples are as confident as majority ones). Ganesh, Shokri, Farnadi (2026), EACL 2026, arXiv:2602.00723, https://arxiv.org/abs/2602.00723 (ABSTRACT; "detection techniques detect consistency, not correctness"). Xue et al. (2025), arXiv:2502.15845, https://arxiv.org/abs/2502.15845 (ABSTRACT; self-consistency detectors are already near their own oracle; a second model is needed for more). Iwase et al. (2026), NeurIPS 2026, arXiv:2605.07654, https://arxiv.org/abs/2605.07654 (ABSTRACT; regenerate from a truncated reasoning trace: correct traces reproduce their answer more often; a selector signal for reasoning). All **contradict** frequency as a truth signal where the model has a stable wrong answer.
- Scaling the pool: **Brown et al. (2024), "Large Language Monkeys"**, arXiv:2407.21787, https://arxiv.org/abs/2407.21787 — FULL TEXT (tool); **Stroebl, Kapoor, Narayanan (2024), "The Limits of Inference Scaling Through Resampling"**, arXiv:2411.17501, https://arxiv.org/abs/2411.17501 — FULL TEXT (tool): with an imperfect verifier, more samples cannot pass the ceiling set by its false-positive rate; the best number of samples is often below 10. Chen et al. (2024), "Are More LLM Calls All You Need?", arXiv:2403.02419, https://arxiv.org/abs/2403.02419; Li et al. (2024), "More Agents Is All You Need", TMLR, arXiv:2402.05120, https://arxiv.org/abs/2402.05120 (ABSTRACT). **supports** keeping the pool small when the selector is weak.

## (e) Generate-then-verify without retrieval

Already in our notes: Chain-of-Verification (Dhuliawala et al., arXiv:2309.11495: on list questions precision 0.17 → 0.36 while correct items per answer fall 0.59 → 0.38), SelfCheckGPT, RECITE, Agrawal et al. New here:

- **Yehuda et al. (2024), "InterrogateLLM."** ACL 2024 (arXiv journal field). arXiv:2403.02889. https://arxiv.org/abs/2403.02889 — FULL TEXT (tool). GPT-3, Llama-2 7B/13B; Movies (title → cast), Books (title → author and year), capitals. Rebuilds the question from the answer K = 5 times with few-shot reversed examples and compares embeddings with the original question. Books, Llama-2-7B: AUC 0.822 vs SelfCheckGPT 0.784; Movies 0.874 vs 0.820. Limits named by the authors: many questions map to one answer; a single extra wrong name in a cast list goes unnoticed. **baseline we must compare with** for a reverse check. Differs: detection only; needs an embedding model.
- Luo, Xiao, Ma (2023), "Zero-Resource Hallucination Prevention" (Self-Familiarity), arXiv:2309.02654, https://arxiv.org/abs/2309.02654 — ABSTRACT. Checks before answering whether the model is familiar with the concepts in the question, and withholds the answer if not. background (a recognition gate, not a selector).
- Weng et al. (2022), "Large Language Models are Better Reasoners with Self-Verification", Findings of EMNLP 2023, arXiv:2212.09561, https://arxiv.org/abs/2212.09561; Jiang et al. (2023) FOBAR, Findings of ACL 2024, arXiv:2308.07758, https://arxiv.org/abs/2308.07758 — ABSTRACT. Backward verification: put the candidate answer into the question, mask a known condition, see whether the model recovers it; the candidate with the best score is selected. **same operation as ours** in spirit (select candidates by a reverse check); reasoning tasks only.
- Cohen, Hamri, Geva, Globerson (2023), "LM vs LM: Detecting Factual Errors via Cross Examination", arXiv:2305.13281, https://arxiv.org/abs/2305.13281 — ABSTRACT. A second model questions the first to find inconsistencies. Mündler et al. (2023), arXiv:2305.15852, https://arxiv.org/abs/2305.15852 — ABSTRACT: self-contradictions in 17.7% of ChatGPT sentences, detector about 80% F1. background.
- Debate: Du et al. (2023), arXiv:2305.14325, https://arxiv.org/abs/2305.14325 (claims better factual validity); Smit et al. (2023), arXiv:2311.17371, https://arxiv.org/abs/2311.17371 (debate does "not reliably outperform" self-consistency and ensembling). ABSTRACT. background, one positive and one negative.
- Feng et al. (2024), "Don't Hallucinate, Abstain", ACL 2024, arXiv:2402.00367, https://arxiv.org/abs/2402.00367 — ABSTRACT. Self-reflection and calibration baselines fail at finding knowledge gaps; other models probing the answer do better (up to +19.3% abstain accuracy). **contradicts** same-model verification.
- Self-correction limits (ABSTRACT): Huang et al. (2023), "LLMs Cannot Self-Correct Reasoning Yet", ICLR 2024, arXiv:2310.01798, https://arxiv.org/abs/2310.01798; Kamoi et al. (2024), critical survey, TACL 2024, arXiv:2406.01297, https://arxiv.org/abs/2406.01297 ("no prior work demonstrates successful self-correction with feedback from prompted LLMs" except in tasks suited to it); Tyen et al. (2023), Findings of ACL 2024, arXiv:2311.08516, https://arxiv.org/abs/2311.08516; Stechly et al. (2023), arXiv:2310.12397, https://arxiv.org/abs/2310.12397; Valmeekam et al. (2023), arXiv:2310.08118, https://arxiv.org/abs/2310.08118; Hong et al. (2023), NAACL 2024, arXiv:2311.07954, https://arxiv.org/abs/2311.07954; Xie et al. (2023), "Ask Again, Then Fail", ACL 2024, arXiv:2310.02174, https://arxiv.org/abs/2310.02174; Tie et al. (2025) CorrectBench, arXiv:2510.16062, https://arxiv.org/abs/2510.16062; Jin et al. (2026) "Verification Mirage", arXiv:2605.10850, https://arxiv.org/abs/2605.10850 (vision QA: verifiers accept 71.0% of incorrect candidates and accept their own errors more than other models' errors); Nikeghbal et al. (2026) "Who Flips?", Findings of EMNLP 2026, arXiv:2606.16011, https://arxiv.org/abs/2606.16011 (a plausible counter-argument flips a correct multiple-choice answer in 17.5 to 97.3% of cases). All **contradict** asking the same model again as a reliable check.

## (f) Likelihood in other forms: length, priors, PMI

- Holtzman et al. (2021), "Surface Form Competition", arXiv:2104.08315, https://arxiv.org/abs/2104.08315 — ABSTRACT (already in our notes). Domain-conditional PMI.
- **Wiegreffe et al. (2023), "Increasing Probability Mass on Answer Choices Does Not Always Improve Accuracy."** EMNLP 2023 (arXiv comment). arXiv:2305.14596. https://arxiv.org/abs/2305.14596 — FULL TEXT (tool). Numbers in Part 2. Advice: for instruction-tuned models show the options with letters and do not normalise; for plain models ask the question alone and normalise. **supports** multiple choice over PMI for Qwen3-32B (instruction-tuned).
- Contextual calibration family (ABSTRACT): Zhao et al. (2021), ICML 2021, arXiv:2102.09690, https://arxiv.org/abs/2102.09690 (subtract the answer distribution of a content-free input; up to +30.0 points); Fei et al. (2023), ACL 2023, arXiv:2305.19148, https://arxiv.org/abs/2305.19148 (random in-domain words as the content-free input); Zhou et al. (2023) Batch Calibration, ICLR 2024, arXiv:2309.17249, https://arxiv.org/abs/2309.17249 (estimate the prior from the batch of test items). background: three ways to estimate an answer prior without labels. The batch form fits us: the prior of a name = how often the model writes it across other papers.
- van der Poel, Cotterell, Meister (2022), "Mutual Information Alleviates Hallucinations in Abstractive Summarization", EMNLP 2022, arXiv:2210.13210, https://arxiv.org/abs/2210.13210 — ABSTRACT. Switch to token-level PMI only when the model is uncertain. background.
- Goel (2023), "On The Truthfulness of 'Surprisingly Likely' Responses of LLMs", arXiv:2311.07692, https://arxiv.org/abs/2311.07692 — ABSTRACT. Prefer answers that are more likely than their prior suggests; up to +24 points on TruthfulQA (GPT-2, LLaMA-2); also cases where it does not help. background. Its crowd version ("surprisingly popular") failed in Denisov-Blanch et al. 2026.
- Direct evidence on prior-corrected selection of own candidates: PMI below mean log-likelihood (Li et al. 2026); chat-template likelihood above mean log-likelihood (same paper); PMI and "wrong-answer" correction mixed (Rodriguez et al. 2026); popularity features help a trained confidence model (Ni et al. 2025).
- Length and the mode (ABSTRACT): Murray & Chiang (2018), WMT 2018, arXiv:1808.10006, https://arxiv.org/abs/1808.10006 (a per-word reward corrects the bias to short outputs); Stahlberg & Byrne (2019), EMNLP 2019, arXiv:1908.10090, https://arxiv.org/abs/1908.10090 (for more than 50% of sentences the model's best-scoring translation is the empty one); Eikema & Aziz (2020), COLING 2020, arXiv:2005.10283, https://arxiv.org/abs/2005.10283 (the most likely output is not a typical one; decide by expected agreement instead); Bertsch et al. (2023), "It's MBR All the Way Down", arXiv:2310.01387, https://arxiv.org/abs/2310.01387 (self-consistency is a case of minimum-Bayes-risk selection). background: summed likelihood favours short lists; agreement-based choice is the standard cure. For our lists, minimum-Bayes-risk with name-overlap as the utility is the textbook version of "the candidate that agrees most with the others".

## (g) Selection for list-valued answers

**Thirukovalluru, Huang, Dhingra (2024). "Atomic Self-Consistency for Better Long Form Generations" (ASC).** Venue not on the arXiv page. arXiv:2405.13131. https://arxiv.org/abs/2405.13131 — FULL TEXT (tool).
- Setting: ChatGPT, Llama-2-70B; ASQA, ELI5, and two list data sets QAMPARI and QUEST; closed book; 50 samples.
- Did: split each sample into items (for lists: each list item), cluster the items (edit distance for list items), drop clusters seen fewer than Θ times (Θ tuned on a validation set), let the model write one answer from the kept items.
- Numbers (ChatGPT, Table 2, precision / recall / F1): QAMPARI direct 21.35 / 13.82 / 15.35, USC 20.70 / 19.21 / 18.07, ASC 22.98 / 20.50 / 19.46; QUEST direct 12.05 / 6.76 / 7.45, ASC 12.47 / 10.41 / 9.75. Oracle recall over 50 samples on QAMPARI 40.06 (Table 4). Gains level off after about 20 samples.
- Relation to us: **same operation as ours** at the item level (a vote per name over the pool, then a merged list), which we have not done: we select whole answers. Differs: popular Wikipedia lists; threshold tuned with labels.

Other (ABSTRACT unless said):
- Wang et al. (2024), Fine-Grained Self-Consistency, ACL 2024, arXiv:2407.02056, https://arxiv.org/abs/2407.02056: merges segment-level agreement from the samples instead of picking one. Cheng et al. (2024), Integrative Decoding, ICLR 2025, arXiv:2410.01556, https://arxiv.org/abs/2410.01556: each sampled answer is put in front of the prompt and the next token is chosen by the aggregate; Biographies +15.4%. background / baseline for merged answers.
- **Jiang, Ruan, Sattigeri, Roukos, Hashimoto (2024), "Graph-based Uncertainty Metrics for Long-form Language Model Outputs."** NeurIPS 2024 spotlight (arXiv comment). arXiv:2410.20783. https://arxiv.org/abs/2410.20783 — FULL TEXT (tool). Claims from several samples and a claim–response graph; a claim's closeness centrality beats the plain count of supporting samples (AUPRC of false claims 0.848 vs 0.726, GPT-3.5, 5 samples) and P(True) (0.521); the final answer is written from the high-confidence claims of all samples: 2–4% more factual, about 70% more true claims at 95% precision. **supports** item-level merging with a score better than raw frequency.
- Mohri & Hashimoto (2024), "Language Models with Conformal Factuality Guarantees", arXiv:2402.10978, https://arxiv.org/abs/2402.10978: remove the least certain claims until a target correctness (80–90%) holds, with few labelled examples. Quach et al. (2023), "Conformal Language Modeling", arXiv:2306.10193, https://arxiv.org/abs/2306.10193 (ABSTRACT). background: a labelled-threshold rule for which names to keep.
- Fadeeva et al. (2024), Claim-Conditioned Probability, Findings of ACL 2024, arXiv:2403.04696, https://arxiv.org/abs/2403.04696; Huang et al. (2024), "Calibrating Long-form Generations", arXiv:2402.06544, https://arxiv.org/abs/2402.06544; Zhang et al. (2024) LUQ, EMNLP 2024, arXiv:2403.20279, https://arxiv.org/abs/2403.20279. background: per-claim scores inside long answers.
- **Alivanistos et al. (2022), "Prompting as Probing: Using Language Models for Knowledge Base Construction" (ProP).** LM-KBC 2022 at ISWC. arXiv:2208.11057. https://arxiv.org/abs/2208.11057 — FULL TEXT (tool). GPT-3; the task is the full set of objects for a subject and relation (may be empty). After generating the list, each item is checked with a true/false prompt and dropped if false: test precision 0.782 → 0.798, recall 0.701 → 0.690, F1 0.679 → 0.676; 60.8% of the removed items were indeed wrong. **contradicts** a yes/no filter per item as a way to gain (it trades recall for precision, like CoVe).
- Veseli et al. (2023), "Evaluating Language Models for Knowledge Base Completion", ESWC 2023, arXiv:2303.11082, https://arxiv.org/abs/2303.11082: likelihood thresholds give high-precision completions (82–90%) on some relations. Amouyal et al. (2022), QAMPARI, arXiv:2205.12665, https://arxiv.org/abs/2205.12665. **dataset we could use** (list answers outside authorship): QAMPARI, QUEST, LM-KBC.

## (h) Negative results, in one place

| Claim that failed | Evidence (their claim) |
|---|---|
| "Choosing among own candidates by multiple choice beats generating" | Jiang et al. 2024: not better than a random own sample in 54 of 56 tests. |
| "Selection by likelihood over a pool of forced starts recovers the oracle" | Sok et al. 2026: +2.1 points with 64.2% coverage; where the greedy start is wrong, the correct start is continued more confidently than the model's own start in only 39.9% of questions. |
| "A better ranker gives a better final answer" | Li et al. 2026: AUROC +0.13 to +0.17 over chat-template likelihood moves accuracy by 2.2 to 2.9 points (27B Qwen models); verification plurality 28.10 vs greedy 27.54. |
| "A probe selector beats majority vote" | Orgad et al. 2025, Table 13: not over all questions (0.62 vs 0.65). |
| "More samples, more accuracy" | Brown et al. 2024; Li et al. 2026; Chen et al. 2024 (non-monotone); Stroebl et al. 2024. |
| "Agreement of samples means truth" | Denisov-Blanch et al. 2026; Tan et al. 2025 (semantic entropy 0.45–0.46 AUROC on repeated errors); Meyer et al. 2026. |
| "P(True) is a good general score" | Cole et al. 2023; Vashurin et al. 2024; Phalod 2026; suggestible on little-known claims (Wang & Stengel-Eskin 2025). |
| "PMI / prior correction helps" | Li et al. 2026 (worse than mean log-likelihood); Wiegreffe et al. 2023 (hurts instruction-tuned models); Rodriguez et al. 2026 (mixed). |
| "A yes/no check per list item adds correct items" | Alivanistos et al. 2022; Dhuliawala et al. 2023 (already in our notes): it removes items. |
| "Detectors separate true from plausible-wrong" | Cheang et al. 2025: 0.49–0.69 AUROC on associated hallucinations. |
| "Reported detector scores are real" | Janiak et al. 2025 (answer length rivals detectors); Hussain & Kantarcioglu 2026 (answers leaked in prompts). |
| "The same model can check itself" | Kamoi et al. 2024; Huang et al. 2023; Feng et al. 2024; Jin et al. 2026. |

---

# Ten papers we must read in full

1. Li et al. 2026, "Knowing Is Not Choosing", arXiv:2609.33142. The closest paper: same decomposition, Qwen3 models, P(True) vs likelihood vs PMI, the metrics we should report (coverage, conversion, pair-weighted AUROC).
2. Sok et al. 2026, "On the Tip of the Tongue", arXiv:2610.23400. Forced first tokens as candidates, with the gold-free search in Appendix H and the crossed-cue control.
3. Ren et al. 2023, "Self-Evaluation Improves Selective Generation", arXiv:2312.09300. The multiple-choice selector over own samples, with "None of the above" and order averaging.
4. Jiang et al. 2024, "SELF-[IN]CORRECT", arXiv:2404.04298. The negative result for the same selector, and the easy-distractor test.
5. Gekhman et al. 2025, "Inside-Out", arXiv:2503.15299 (again, for Appendix A.5 and Table 1: how the probe selector is built and what it gains in points).
6. Orgad et al. 2025, arXiv:2410.02707 (again, for Section 6 and Tables 13–14: where a probe selector wins and where it loses).
7. Cheang et al. 2025, "Do LLMs Really Know What They Don't Know?", arXiv:2510.09033. Why probes fail on plausible wrong answers.
8. Thirukovalluru et al. 2024, "Atomic Self-Consistency", arXiv:2405.13131. Item-level voting and merging for list answers.
9. Zheng et al. 2023, "Large Language Models Are Not Robust Multiple Choice Selectors", arXiv:2309.03882. The option-letter prior and the cheapest way to remove it.
10. Ni et al. 2025, "Popular but Wrong", arXiv:2505.17537. Popular wrong answers and confidence; the title → director / song → performer sets are close to our testbed.

Next in line: Wang & Stengel-Eskin 2025 (DINCO), Cao et al. 2026 (Clustered Self-Assessment), Taubenfeld et al. 2025 (CISC), Davidson et al. 2026 (Future of Facts), Yona et al. 2024 (Keep Guessing).

# Threats to our novelty

1. **Forced first tokens + selection is published and reported as not working** (Sok et al. 2026, Appendix H): 36 forced starts, 64.2% coverage, +2.1 points by likelihood selection. Their text says that choosing among starts "will need evidence from outside the model". Our multiple-choice and probe selectors are not in their paper, but a reviewer will hold our gain against their +2.1.
2. **The three-step view (available → ranked → selected) with P(True) as the selector is published** on Qwen3 models (Li et al. 2026), with the baselines we would use (mean and summed likelihood, chat-template likelihood, PMI, vote) and with an entity-masking control we do not have.
3. **Multiple choice over the model's own candidates is published** (Ren et al. 2023; used for confidence by Cao et al. 2026) and **tested negatively** (Jiang et al. 2024). "Recognition turned into recall" as a general idea is therefore not new; only its use on facts screened as recognised, on the long tail, and on lists is.
4. **Probe selectors are published** (Orgad et al. 2025; Gekhman et al. 2025; Liu et al. 2024b for token-level reranking). A probe selector on our data would be an application, with a known small gain.
5. **Top-k first-token branching with confidence aggregation is published** (Wang & Zhou 2024), for reasoning.
6. **"Recall, not storage, is the bottleneck"** now has several papers (Calderon et al. 2026; Gekhman et al. 2026; Sok et al. 2026; Yeom et al. 2026; Davidson et al. 2026). The framing alone will not carry a paper.
7. What I did not find published: (a) any of these selectors by popularity bin, with within-question metrics; (b) selection or merging for list answers on long-tail facts; (c) a population defined by a guess-controlled multiple-choice test (recognised but not recalled) on which a selector is evaluated; (d) more than 4 options built from own candidates, with the option count as a variable. The search was cut short, so (a)–(d) are "not found", not "does not exist".

# Ideas this literature suggests (my inference, not a decision)

Each idea is stated for any fact (subject, relation, answer or answer set); authorship is the testbed.

1. **Report the three numbers separately**: coverage of the pool, conversion (correct final answer when the pool holds one), and within-question pair-weighted AUROC of each score (Li et al. 2026; Taubenfeld et al. 2025). Always next to greedy, majority, and summed likelihood, and next to a guessing pool (the most frequent answers of the relation; Yona et al. 2024).
2. **Gate the selector**: use it only when the pool has no clear majority, since selectors lose where the majority is right (Orgad Table 13) and win where the correct answer is rare.
3. **Multiple choice with fewer, cleaner options**: merge equivalent candidates before building options (Cao et al. 2026: 0.874 → 0.940 AUROC), add "None of the above" (Ren et al. 2023), and for pools above 8 run a small tournament (groups of 4, winners advance; Zhuang et al. 2023; Chen et al. 2024) instead of one long prompt (Lee & Son 2026).
4. **Remove the option prior instead of averaging two orders**: estimate the letter/position prior once from a few questions and divide it out (Zheng et al. 2023, cost ×1.15), or use cyclic orders (each candidate once in each position).
5. **Normalise yes/no checks over the pool**: divide a candidate's P(True) by the sum over the pool's candidates (Wang & Stengel-Eskin 2025), because on little-known facts the model says yes to everything. Combine with frequency as a weighted vote (Taubenfeld et al. 2025).
6. **For answer sets, select items, not whole answers**: vote per item over the pool, keep items above a threshold, merge (Thirukovalluru et al. 2024; Jiang, Ruan et al. 2024, the graph-based paper). Our name-count result (0.687 within-paper AUC) says the item-level signal exists. A per-item yes/no filter alone should not be expected to add correct items (Alivanistos et al. 2022).
7. **A probe as one more score, not as the method**: state at the last token of each candidate (or item), upper two thirds of the layers, linear, about 1,000 labelled questions, trained on same-question pairs; ensemble it with an output score (Liu et al. 2023: probe and query are right on different items). Expected within-question AUROC about 0.65–0.70 on plausible wrong answers (Cheang et al. 2025).
8. **Prior correction with the right prior**: plain PMI failed (Li et al. 2026). Two forms not yet tested on factual candidates: the batch prior (how often the model writes this answer for other subjects of the same relation; Zhou et al. 2023; Ni et al. 2025) and the "asked for a wrong answer" prior (Rodriguez et al. 2026).
9. **Crossed-cue comparison as a selector feature**: compare the continuation confidence of a candidate start with the median over the other starts (Sok et al. 2026: correct start below the median in 82.7%). The open problem is beating the model's own preferred start (39.9%); that is where a second kind of score (multiple choice, probe) has to earn its place.
10. **Controls a reviewer will ask for**: options-only multiple choice (Cho et al. 2025), entity (subject) masked verification (Li et al. 2026), answer-length control (Janiak et al. 2025), and a check that the letter read-out matches what the model would write (Wang et al. 2024).

# Searches run

Web searches performed (9), in order:
1. `LLM selects among its own generated candidate answers multiple-choice self-evaluation closed-book QA`
2. `hidden knowledge probe rerank sampled answers closed-book QA 2026 arXiv`
3. `self-consistency fails when correct answer is minority; selecting rare correct answer from samples LLM factual QA`
4. `number of options multiple-choice LLM accuracy degrades position bias many candidates listwise selection`
5. `uncertainty estimation hallucination detection performance by entity popularity long-tail LLM calibration rare entities`
6. `list question answering LLM closed-book item-level voting across samples set aggregation self-consistency multi-answer`
7. `pointwise mutual information rerank answers LLM closed-book QA subtract prior probability popular answer bias`
8. `probe on hidden states as verifier to select among sampled answers factual QA truthfulness probe reranking generalization 2025`
9. `LLM verification versus generation asymmetry long-tail facts recognition accuracy by popularity multiple-choice vs open-ended`

Web searches refused by the tool (the session's shared search limit was used up): LM-KBC list-valued object prediction; reverse question generation for hallucination detection; failures of probe generalisation 2025–2026; multiple-choice recognition used to recover open recall (2026).

"Cited by" lists read (Semantic Scholar API, titles only, then abstracts of the relevant ones): arXiv:2503.15299 (71 citing papers), 2312.09300 (107), 2404.04298 (23), 2602.14080 (18), 2305.18248 (180, filtered by topic words), 2310.01846 (61, filtered). Refused by rate limit: 2410.02707. Not tried: 2304.13734, 2302.09664, 2309.11495, 2311.00059.

Other sources: arXiv API (one batch of 102 ids, then rate-limited), arXiv abstract pages (about 90), arXiv HTML full text (about 45 papers through the fetch tool; 4 papers downloaded and read directly), one PDF. Reference lists of arXiv:2609.33142 and 2610.23400.

Looked for and not found:
- Within-question selection accuracy (or AUROC) of any selector by entity-popularity bin.
- A selector or item-level merge for list-valued long-tail facts (author lists, casts) without retrieval.
- Multiple-choice self-selection with the number of own options as a variable (beyond n = 4), on factual candidates.
- A paper that evaluates a selector only on facts first screened as recognised in a guess-controlled multiple-choice test.
- A probe trained with few labels for ranking the candidates of one question; numbers on its transfer across relations.
- Tournament or pairwise self-comparison on closed-book factual answers (found only for science multiple choice and maths).

Not searched (limit reached): OpenReview 2024–2027, the ACL Anthology, the "cited by" pages of 2410.02707, 2304.13734, 2302.09664, 2309.11495, 2311.00059; LM-KBC 2023–2025 system papers; follow-ups of InterrogateLLM; debate on factual QA beyond two abstracts.

Named from memory or seen only in search summaries, not fetched, so not listed as papers above: answer-level calibration for free-form multiple choice (Kumar, ACL 2022); MMI reranking (Li et al. 2016); the GNMT length penalty (Wu et al. 2016); noisy-channel prompting (Min et al. 2022) and UPR (Sachan et al. 2022), both already in report_reverse_scoring.md; TLQA (temporal list QA) and ReWiSe (entity-level voting for KB-style questions), which a search summary named without an arXiv id; Latent Self-Consistency (AAAI). Titles from "cited by" lists that look relevant and were not opened: arXiv:2609.17516 (chain of self-questioning for selective risk control), 2605.28070 (detection-to-abstention gap in reasoning models), 2506.18998 (memorisation inflates self-knowledge), 2510.01782 (refusal index; abstract read: 16 models, 5 data sets, a metric for knowledge-aware refusal).
