# Closest prior work and novelty check for "forced answer starts + the model's own choice" (agent notes, 2026-11-26)

**Status:** literature notes by one research agent, not decisions. Task: act as a sceptical reviewer and find
prior work that already does parts P1-P4 of the method (P1 diagnosis: the gold first token is in the top-k, and
the model completes a correct start; P2 propose: force each of the k most likely distinct first tokens and
continue greedily, against equal-budget sampling; P3 select: the same model picks among the candidates by a
multiple-choice question; P4 framing: recognition is turned into recall).

**How to read these notes**

- Read levels. FULL TEXT = the whole arXiv HTML page (or PDF) was fetched and read; for all papers but two the
  reading was done through the fetch tool, which returns a detailed summary of the page text and not the raw
  text, and which cut some long appendices (the cut-off is stated per paper). Two files I read as raw text
  myself: CoT-decoding (PDF, pages 1-12) and the first page of "Dreaming Up Authors". ABSTRACT = only the arXiv
  abstract page. SNIPPET = only a search-result line. So every number below is "their claim, as the fetch tool
  reported it, with the table or section named"; the numbers of the five closest papers should be checked
  against the PDF by eye before they go into the paper.
- Every listed paper has a URL that was fetched in this session. Nothing is cited from memory alone.
- Limit of this search: the shared web-search budget of the session ran out after 25 queries (5 planned queries
  did not run, listed in "Searches run"). After that I only fetched known URLs and "cited by" lists. An absence
  below means "not found by these searches", never "does not exist".
- Corrections to the first read (the reports of 2026-10-08 and 2026-10-19) are collected in section 6.

## 1. Summary table

| Part of our method | Closest prior work | Overlap | What remains different |
|---|---|---|---|
| P1. The gold first token is usually not rank 1 but is in the top-k; given the correct start the model completes the answer | Sok et al. 2026, "On the Tip of the Tongue: First-Token Cueing" (arXiv 2610.23400, 16 Oct 2026). Also Tao et al. (2412.20846, Hits@k), Wen et al. 2026 (2606.17609, median gold first-token rank), Yeom et al. 2026 (2605.22007), Ruscio and Thompson 2026 (2603.13911) | Near total. Sok et al. prefill the gold first token under the chat template and continue greedily, on 16 models, 3 English QA sets and 7 languages; they give the rank of the gold first token among errors and the fix rate per rank (their Table 24); their title claim is that many closed-book errors are "first-token recall failures" | Their answers are single short entities on TriviaQA, NQ-Open, WebQuestions, MKQA; no popularity or long-tail split; no list-valued answers; no Qwen3-32B. Our P1 on author lists by citation bin is a replication in a new setting, not a finding |
| P2. Force each of the k most likely distinct first tokens, continue greedily; compare with the same number of samples | Wang and Zhou 2024, CoT-decoding (2402.10200); Sok et al. 2026 Section 6.1 and Appendix H; Tao et al. (SkipUnsure) | The mechanism is CoT-decoding: top-k tokens at the first step, greedy after, compared with sampling, beam search and self-consistency at the same number of paths (their Tables 3, 4). Sok et al. apply the same branching to factual answers (all first tokens inside top-p 0.95, selected by the gold answer = an oracle) and, without gold, 36 candidates (one per first character) selected by the model's log probability. Tao et al. skip uninformative first tokens (empty, short, stop words) and force the next one | CoT-decoding tested reasoning tasks only and selects by an answer-confidence margin. Sok et al.'s branches are not compared at equal budget (36 candidates against beam 8 and 16 samples) and are never selected by a recognition question. Our "distinct after strip and lowercase, skip stop and white-space tokens" rule is close to Tao et al.'s filter. What is left: the equal-budget coverage comparison (forced starts against T=0.7 samples) on long-tail factual questions |
| P3. The same model picks among its own candidates by a multiple-choice question (at most 8 options, 2 orders averaged); other selectors: count, sum or mean log probability | Ren et al. 2023, "Sample and Select" (2312.09300); Jiang et al. 2024/2025, Self-[In]Correct (2404.04298, AAAI 2025); Li et al. 2026, "Knowing Is Not Choosing" (2609.33142); Kadavath et al. 2022 P(True); Chen et al. 2023 USC (2311.17311) | Total for the selector itself. Ren et al.: sample n answers, remove duplicates, show them as lettered options, the model picks by letter probability, with shuffle-and-average against position bias and a "none of the above" option. Self-[In]Correct: the same two-phase design on TriviaQA, with a mostly negative result. Li et al.: sampling pool of 16, P(True) against likelihood selectors, on closed-book factual questions with Qwen3 models | None of them builds the pool by first-token branching. Ren et al. tested TruthfulQA and summaries, not long-tail recall. Li et al. use pointwise yes/no, not multiple choice, and find the selected answer only level with greedy. So P3 is a reuse; the only open cell is "multiple choice over first-token branches" |
| P4. Framing: recognition is turned into recall | Sok et al. 2026 (their third contribution: models "recognize" correct starts they do not produce); Self-[In]Correct (the hypothesis that discrimination among own answers is not better than generation); West et al. 2023, Generative AI Paradox (2311.00059); Wen et al. 2026 ("recognition-only errors"); Calderon et al. 2026 (2602.14080); Gekhman et al. 2025 Inside-Out (2503.15299); the generate-recognize theory of recall in psychology | The idea "the model can pick what it cannot produce, so let it pick among its own outputs" is published as a question, as a diagnostic and as a tested hypothesis with mostly negative results (Self-[In]Correct: 54 of 56 cases fail to show discrimination better than generation; Li et al.: gain +0.55 points over greedy, interval includes zero; Sok et al.: the model prefers its own wrong start to the correct one) | A positive result in a setting chosen by recognition (questions where the model passes a multiple choice) with long-tail list answers was not found. But the positive result needs a defence against two published objections (section 5, threats 2 and 3) |
| Combination P1+P2+P3 | Sok et al. 2026 Appendix H (first-character branches + model log-probability selection, gold-free) | The same pipeline shape: enumerate answer starts from the first-position distribution, complete each greedily, let the model's own score pick one, compare with beam search and self-consistency. Their result: +2.1 points EM over greedy (50.0 to 52.2), below beam search width 8 (53.0); their conclusion: choosing among starts probably needs outside evidence such as retrieval | Their selector is likelihood, not an explicit recognition question; their starts are 36 characters, not the top-k tokens; no equal budget; short answers. The cell "top-k first-token branches + multiple-choice self-selection + equal-budget sampling control, on long-tail facts" was not found by these searches |

## 2. Papers, one by one (closest first)

### 2.1 Sok, Yeom, Park, Park, Lee, Kim 2026: "On the Tip of the Tongue: First-Token Cueing as a Behavioral Probe of Recall Failures in LLMs"
- Citation: arXiv 2610.23400 v1, 16 October 2026, preprint, no venue listed. https://arxiv.org/abs/2610.23400 ; full text https://arxiv.org/html/2610.23400
- Read level: FULL TEXT (both halves of the HTML page, characters 0 to 160,898, main text and appendices A-J, through the fetch tool).
- Setting: 16 instruction-tuned open models (Gemma-3 270M to 27B, Qwen-2.5 0.5B to 72B, Llama-3.2 1B and 3B, Llama-3.1 8B and 70B), TriviaQA (no context), NQ-Open, WebQuestions, MKQA in 7 languages; chat template with 5 fixed examples; greedy, 50 tokens; an LLM judge (gpt-oss-120b); main subset: answers of 2 or more tokens.
- What they did: (a) "First-Token Cueing": append the gold answer's first token (in the model's own tokenizer) after the chat-template prompt and continue greedily (their Eq. 1); (b) oracles over the model's own outputs: every first token inside the top-p 0.95 mass is prefilled and completed greedily, and the gold answer picks the branch; (c) a crossed-cue control: the same token is the correct start for one question and a wrong start for a matched question, and the "confidence" (negative mean entropy of the continuation) is compared; (d) Appendix H, a gold-free search: for each of 36 characters (A-Z, 0-9) the most probable token starting with it is prefilled and completed greedily, and the model's total log probability, or the continuation's log probability, picks one of the 36.
- Key numbers (their claims): the cue corrects about one fifth to one half of baseline errors (Section 5.2, Fig. 3). Rank of the gold first token among errors, mean over 16 models (Table 24): rank 1 in 7.4% of errors, rank 2-5 in 21.6% (cue fixes 65.5%), rank 6-50 in 30.0% (50.7%), rank 51-1,000 in 27.4% (37.5%), above 1,000 in 13.6% (30.3%). Branching oracle (Table 1, Llama-3.1 8B): the gold start is inside the top-p set for 43% of errors; there the cue fixes 54.0% and the branch oracle 63.0%. Crossed cue (Table 2): the correct-start continuation has the lower entropy in 60.0-66.7% of pairs (chance 50%). Appendix H, Llama-3.1 8B, 13,635 questions, strict EM: greedy 50.0; beam search width 8 53.0; self-consistency with 16 samples at T=0.7 51.6; 36 starts picked by total log probability 52.2; picked by continuation log probability 45.7; oracle over the 36 candidates 64.2; gold first token 64.9. "The correct-character continuation beats the model's own wrong-character continuation in only 39.9%" of the questions whose greedy first character is wrong. Pass@16 over chain-of-thought samples recovers 77% (8B) and 62% (70B) of the cue-recoverable errors (Section 6.1); not an equal budget (16 samples of up to 1,024 tokens against one 50-token pass).
- Overlap: P1 (all of it: first-token commitment, rank table, completion given the correct start), P2 (branching over likely first tokens with greedy completion on factual questions; a gold-free version), P4 (the wording "models recognize correct starts they do not produce"), and the combination (Appendix H).
- Difference: their "recognition" is continuation confidence, never a multiple-choice or yes/no question; their branch selection is by gold (oracle) or by likelihood, and the likelihood version gains little; no equal-budget comparison with sampling; no long-tail or popularity analysis; single short answers. They state that cueing is a diagnostic, not a method, and leave "supplying the first token without the gold answer" as future work (Section 7 and Limitations).

### 2.2 Li, Yan, Arish, Banerjee 2026: "Knowing Is Not Choosing: What Explicit Verification Adds Beyond Generative Preference"
- Citation: arXiv 2609.33142 v2, 29 September 2026, preprint. https://arxiv.org/html/2609.33142
- Read level: FULL TEXT (characters 0 to 200,000 of 208,667; main text and appendices to V, through the fetch tool).
- Setting: frozen Gemma 2 2B/9B/27B-IT, Qwen3-8B, Llama 3.1 8B, Qwen3.5 2B/4B and two 27B Qwen models; closed-book (entity, relation) questions from Wikidata, 600 questions over 489 entities in the selection cohort; 16 samples per question at T=1.0; two correctness criteria (reference matching and a stricter rule) plus LLM and human labels.
- What they did: split success into coverage (is a correct answer in the pool), ranking and selection ("conversion" = accuracy divided by coverage); compare "generative preference" (mean log likelihood of a candidate) with "explicit verification" (pointwise P(True), yes against no) as the selector, by argmax and by plurality vote.
- Key numbers (their claims, Gemma 2B, stricter criterion): coverage rises from 17.4% (K=1) to 37.7% (K=16) but accuracy only from 17.4% to 23.1% (Table 3); likelihood plurality 23.11%, P(True) plurality 28.10%, greedy 27.54%, pool oracle 37.71% (Table 2); verification plurality against greedy +0.55 points, interval -2.3 to +3.4; likelihood plurality 4.44 points below greedy (Appendix Q). Across 9 models the plurality gain of verification over likelihood is -1.61 to +4.99 points (Table 1; Qwen3-8B +1.17). The gain sits in "high-prior" relations (+10.04 points) and is +1.28 (interval includes zero) in low-prior relations (Table 25). Under plain reference matching the gain falls from 4.99 to 1.29 points because answer lists that contain the reference are credited (Section 5.5).
- Overlap: P3 and P4 (the model's own verification selects among its own candidates; the claim that knowing and choosing are separate bottlenecks), plus the coverage/selection accounting we need.
- Difference: candidates come from sampling only (no beam, no first-token branching: checked in the text and the appendices read); verification is pointwise, not multiple choice; popularity is a covariate, not a long-tail split; no claim of a recall method. Their result is a warning for us: sampled pool + self-verification only matches greedy.

### 2.3 Jiang, Zhang, Weller, Weir, Van Durme, Khashabi: "Self-[In]Correct: LLMs Struggle with Discriminating Self-Generated Responses"
- Citation: arXiv 2404.04298 v3 (6 September 2024); AAAI 2025, Proceedings 39(23), pages 24266-24275 (venue from a search-result line of ojs.aaai.org, SNIPPET). https://arxiv.org/html/2404.04298
- Read level: FULL TEXT (characters 0 to 100,000 of 105,917, through the fetch tool; the end of Appendix G not read).
- Setting: Phi-3-mini, LLaMA-2 7B/13B/70B base and chat, LLaMA-3 8B/70B, Mixtral, GPT-3.5-turbo, GPT-4-turbo; GSM8K, TriviaQA (rc.nocontext, 17,944 questions), MT-Bench, TruthfulQA.
- What they did: phase 1, sample n candidates at T=0.7 (S_gen = the score of one random candidate); phase 2, show all candidates as a numbered few-shot multiple choice in random order and let the same model pick at T=0 (S_disc); DG-Diff = S_disc - S_gen.
- Key numbers (their claims, Table 2): in 54 of 56 model-task cases discrimination is not reliably better than generation; TriviaQA average DG-Diff -0.99; LLaMA-2 7B on TriviaQA 37.1 to 20.2; the two significant positive cases are both TriviaQA (LLaMA-2 70B +3.2, GPT-3.5-turbo +2.1). With easier distractors put in place of the model's own wrong answers, discrimination beats generation by a large margin on TriviaQA (Section 6, Appendix F; no figures in the text read).
- Overlap: P3 (multiple choice over the model's own samples) and P4 (the published test of "recognition among own answers beats generation", mostly negative).
- Difference: the baseline is a random sample, not greedy; candidates by sampling; no first-token branching; no long-tail split; they do not select the questions by a recognition test. Their distractor result matters for us: recognition against random other options (our multiple choice with other teams) is much easier than recognition against the model's own wrong answers.

### 2.4 Wang and Zhou 2024: "Chain-of-Thought Reasoning without Prompting" (CoT-decoding)
- Citation: arXiv 2402.10200 v2 (23 May 2024); NeurIPS 2024 (proceedings link seen in search results, SNIPPET). https://arxiv.org/abs/2402.10200 (PDF v2 fetched and read as text, pages 1-12).
- Read level: FULL TEXT (main text read by me; appendix not read).
- Setting: PaLM-2 (several sizes), Mistral-7B, Gemma-7B, pre-trained and instruction-tuned; plain "Q: ... A:" format, no chat template; GSM8K, MultiArith, "year parity" (was a celebrity born in an even or odd year), Big-Bench-Hard symbolic tasks.
- What they did: take the top-k tokens at the first decoding step (k=10 by default), continue each greedily, pick the path by the answer-confidence margin Delta (mean gap between the top two token probabilities over the answer tokens), or sum Delta over paths with the same answer.
- Key numbers (their claims): Mistral-7B GSM8K: top-k sampling 4.9, nucleus 6.4, beam search (10) 6.7, temperature 0.7 sampling 7.5, greedy 9.9, self-consistency with 10 paths 12.9, CoT-decoding 25.1 (Table 4). Ranking the 10 paths by the model's log probability is worse than greedy (37.0 against 44.0 on GSM8K, Table 2). They say sampling fails because "the first token tends to have less diversity" than explicit top-k branching (Section 2.2).
- Overlap: P2 (exactly the proposal step, and the comparison with sampling and beam search at the same number of paths).
- Difference: reasoning tasks; the gain comes from branches that start a chain of thought, not from recalling a fact (year parity needs the birth year, but the task is the parity); selection by Delta, which they say is "less precise" for open-ended answers (Limitations); no multiple-choice selection; no factual long-tail data.
- Citing papers: Semantic Scholar listed 321 citing papers; by title, only Sok et al. 2026 applies first-step branching to factual recall; GCoT-decoding (Luo et al., Findings of ACL 2026, arXiv 2604.06794, https://aclanthology.org/2026.findings-acl.319/ , ABSTRACT) extends it to free-form QA with two-stage branching and clustering of paths, still for reasoning.

### 2.5 Gekhman et al. 2025: "Inside-Out: Hidden Factual Knowledge in LLMs"
- Citation: arXiv 2503.15299; COLM 2025 (venue from the first read). https://arxiv.org/html/2503.15299
- Read level: FULL TEXT (characters 0 to 100,000 of 145,113: all main sections, part of the appendix; through the fetch tool).
- Setting: Llama-3-8B, Mistral-7B, Gemma-2-9B (and Qwen3-32B with 200 samples); EntityQuestions relations P26, P176, P264, P50 (author); about 1,700 questions; 1 greedy answer + 1,000 samples at T=1 per question.
- Key numbers (their claims, Table 1, selecting the top-scored of 1,000 samples): greedy 21.2; random 13.3; majority 22.0; P(a|q) 22.3 (+5.1% relative); probe 23.7 (+12.1%); oracle 44.3. 56% of questions have all 1,000 samples wrong; the gold answer had to be added by hand in 64% of questions; for 9% the probe ranks the hand-added gold answer above all wrong ones. P(True) is pointwise true/false. The authors write that the gold answer would often be selected "if only it was sampled".
- Overlap: P3 (select among own candidates with the model's own scores), P4 (knows but does not produce), and the coverage limit that P2 attacks.
- Difference: candidates only by sampling; the best selector is a trained hidden-state probe; no first-token branching; no multiple choice. Their sentence above is the open problem our P2 addresses, so they would be cited as motivation, and their oracle gap as the size of the prize.

### 2.6 Ren, Zhao, Vu, Liu, Lakshminarayanan 2023: "Self-Evaluation Improves Selective Generation in Large Language Models"
- Citation: arXiv 2312.09300; NeurIPS 2023 workshop, PMLR v239 (venue from search-result lines, SNIPPET). https://arxiv.org/html/2312.09300v1
- Read level: FULL TEXT (through the fetch tool).
- Setting: PaLM-2 Large, GPT-3 (text-davinci-003); TruthfulQA (817 questions), TL;DR summaries.
- What they did: "Sample and Select": sample n=4 answers at T=1.0, remove duplicates, letter them, the model's letter probabilities pick the answer; "shuffle and average" against position bias (Section 2.1; by default not used because of cost, Section 4.4); a "none of the above" option; "Sample and Eval" = pointwise yes/no; hybrids.
- Key numbers (their claims, Table 1, TruthfulQA, PaLM-2): sequence likelihood 48.23, length-normalised 52.75, Sample and Select 58.26, Sample and Eval 59.12; de-biased order 58.87 against 58.26 (Table 4). Greedy is not reported.
- Overlap: P3, including the two details we use (duplicates removed; option orders averaged).
- Difference: no closed-book long-tail QA, no greedy baseline, pool by sampling.

### 2.7 Tao et al.: "Are LLMs Really Not Knowledgeable? Mining the Submerged Knowledge in LLMs' Memory"
- Citation: arXiv 2412.20846 v2 (January 2026); ICLR 2026 (proceedings link seen in search results, SNIPPET). https://arxiv.org/html/2412.20846v2
- Read level: FULL TEXT (through the fetch tool).
- Setting: 9 open models (LLaMA2/3/3.1, Qwen2 1.5B-72B, Mistral-7B); DBPedia, IMDB, GoodReads questions split into head, torso and tail entities; few-shot prompt that allows "unsure".
- What they did: Hits@k = the share of questions whose correct answer is among the top-k tokens by logit (a token counts if it shares 3 consecutive characters with the truth; the text does not say clearly that only the first position is used). "SkipUnsure": when the answer is "unsure", drop uninformative tokens from the top-k (tokens starting "uns", empty, under 3 characters, stop words), append the best remaining token to the prompt and run the model once more.
- Key numbers (their claims): LLaMA3-8B on DBPedia Hits@1 17.2%, Hits@5 57.9% (text; their Table 3 gives 48.3 for head entities, an inconsistency the reader flagged); Hits@100 for LLaMA3-8B on DBPedia 90.5 / 88.1 / 87.1 for head / torso / tail (Table 1): the tail loses little in Hits@k. SkipUnsure: up to +11.8 points on DBPedia head (LLaMA3-70B, Table 2), under 1 point on IMDB tail.
- Overlap: P1 (correct answer in the top-k but not top-1, with a popularity split) and part of P2 (forcing a filtered alternative first token and continuing; the same kind of token filter as ours).
- Difference: only one alternative token is forced, only after "unsure"; no pool, no selection, no check that the completed answer is right; loose matching rule.

### 2.8 Wen et al. 2026: "The Benchmark Illusion: Pruned LLMs Can Pass Multiple Choice but Fail to Answer"
- Citation: arXiv 2606.17609 v1, 16 June 2026, preprint. https://arxiv.org/html/2606.17609
- Read level: FULL TEXT (complete page, through the fetch tool).
- Setting: Qwen3-8B (also Mistral-7B, Phi-3-mini, Qwen3 0.6B-14B) pruned with Wanda at sparsity 0.5; TyDiQA and XQuAD, 200 items per language.
- What they did and found (their claims): "recognition-only errors" = correct in multiple-choice scoring but wrong in greedy generation after pruning (12% of items in English to 50% in Bengali, Section 3.1); the gold first token's median rank is 3.5 for these items and 17 for items the unpruned model already fails (Fig. 3); the answer comes back in beam search width 5 or in 10 samples (oracle: is it anywhere in the paths; of 560 greedy failures beam-5 recovers 20.2%, 10 samples 30.2%, Section 3.4). No method is proposed and no selection among the paths is tested.
- Overlap: P1 (rank of the gold first token for recognised-but-not-generated answers) and P4 (the same three access levels: generation, recognition, reachability).
- Difference: about compressed models; diagnostic only; reachability is an oracle.

### 2.9 Yeom et al. 2026: "Hallucination as Commitment Failure: Larger LLMs Misfire Despite Knowing the Answer"
- Citation: arXiv 2605.22007 v1, 21 May 2026, preprint (same group as 2.1). https://arxiv.org/html/2605.22007
- Read level: FULL TEXT (characters 0 to 100,000 of 129,725; appendices G-O not read).
- Their claims: on TriviaQA and NQ-Open with 18 Qwen and Llama models, 16-47% of the hallucinations of instruction-tuned models put probability 0.2 or more on first tokens of the correct answer's aliases at the commitment step ("commitment failures", Table 1); the mass is spread over aliases while the wrong token is concentrated. A small decoding test (argmax over alias-clustered top-50 tokens, Appendix E) recovers 1.8-6.7% of first-token selection failures.
- Overlap: P1. Difference: measured with gold aliases; no branching with continuation, no selection method.

### 2.10 Ruscio and Thompson 2026: "On the Tip of the Tongue: Why LLMs Hallucinate Answers They Can Decode"
- Citation: arXiv 2603.13911 v2 (2 October 2026), preprint. https://arxiv.org/html/2603.13911
- Read level: FULL TEXT (characters 0 to 100,000 of 117,292).
- Their claims: PopQA, 8 base and instruct models of 1B-8B (plus Qwen3 0.6B-14B); an edit of the final residual state that raises "answer support" restores the gold first token in 82.7-92.5% of failures, but the full answer is then correct in only 30.5-38.0% (Table 7).
- Overlap: P1, with a caution: on PopQA a right first token does not give a right answer in most cases. Difference: an activation edit that uses the gold token, not a decoding method; no branching.

### 2.11 Papers read at abstract level (each overlaps one part)
- Luo et al. 2026, GCoT-decoding, Findings of ACL 2026, arXiv 2604.06794, https://aclanthology.org/2026.findings-acl.319/ : CoT-decoding for free-form QA (two-stage branching, path clustering). Overlap P2 (mechanism); reasoning, not recall.
- Chen et al. 2023, Universal Self-Consistency, arXiv 2311.17311, https://arxiv.org/abs/2311.17311 : the model itself picks the most consistent of its sampled answers; tasks include open-ended QA. Overlap P3; the criterion is consistency, not truth.
- Kadavath et al. 2022, arXiv 2207.05221, https://arxiv.org/abs/2207.05221 : P(True) on the model's own proposed answers; better when the model first sees several of its own samples. Overlap P3.
- Li et al. 2023, generator-validator consistency, arXiv 2310.01846, https://arxiv.org/abs/2310.01846 : GPT-4 is consistent between generating and validating 76% of the time; fixed by fine-tuning. Overlap P4; training, not inference.
- Rodriguez et al. 2025, RankAlign, COLM 2025, arXiv 2504.11381, https://arxiv.org/abs/2504.11381 ; Rodriguez et al. 2026, validator-to-generator alignment, arXiv 2607.02668, https://arxiv.org/abs/2607.02668 : training methods that close the generator-validator gap. Overlap P4; both train the model.
- West et al. 2023, Generative AI Paradox, arXiv 2311.00059, https://arxiv.org/abs/2311.00059 : models generate better than they discriminate on the same tasks. Against the premise of P4.
- Taubenfeld et al. 2025, CISC, Findings of ACL 2025, arXiv 2502.06233, https://arxiv.org/abs/2502.06233 : self-consistency weighted by the model's own confidence; introduces within-question confidence evaluation. Overlap P3.
- Calderon et al. 2026, "Empty Shelves or Lost Keys?", arXiv 2602.14080, https://arxiv.org/abs/2602.14080 : 13 models, about 4 million answers; 95-98% of facts encoded, recall is the bottleneck, worst on long-tail facts and reverse questions; thinking recovers part. Overlap P4 (problem statement). No selection method.
- Gekhman et al. 2026, "Thinking to Recall", arXiv 2603.09906, https://arxiv.org/html/2603.09906v1 (FULL TEXT of v1 through the fetch tool): pass@k up to k=100 with Qwen3-32B and Gemini; reasoning ON raises pass@k; the only selection is a simulated oracle (answers from traces without wrong facts, +12.2% relative on SimpleQA-Verified, Table 1); nothing on first tokens or answer prefixes.
- Yang et al. 2026, "Beyond Reasoning: RL Unlocks Parametric Knowledge", arXiv 2605.07153, https://arxiv.org/abs/2605.07153 : RL with a right/wrong reward, about 27% relative gain; items whose answer never appears in 128 pre-RL samples are about 18% of the data and about 83% of the gain. Training. Ma and Hewitt 2026, arXiv 2602.22193, https://arxiv.org/html/2602.22193 (FULL TEXT): the same idea for reasoning models (TriviaQA EM 36.5 to 63.6 after RL, their Table 2). Both are baselines of the "training" kind, not prior art for our method.
- Diskind et al. 2026, "Cross-Lingual Exploration for Parametric Knowledge", arXiv 2606.24579, https://arxiv.org/abs/2606.24579 : asking in several languages as an inference-time way to reach hidden facts. A different "propose" step with the same aim.
- Chen et al. 2026, "Knowing but Not Saying", arXiv 2608.20794, https://arxiv.org/abs/2608.20794 : after fine-tuning, models still recognise answers in multiple choice but fail closed-book generation; fixed by distillation. Overlap P4 (wording); training.
- Ji et al. 2026, "Candidate supply and answer selection ...", arXiv 2608.25937, https://arxiv.org/abs/2608.25937 : in multi-agent systems the correct answer is often in the pool but not chosen; frequency + an LLM judge raises accuracy from 63.82% to about 70.9%. The same coverage/selection accounting, another setting.
- Lee et al. 2024, MCS-SQL, arXiv 2405.07467, https://arxiv.org/abs/2405.07467 : candidates from several prompts, the LLM picks by multiple choice (text-to-SQL). Overlap P3 outside QA.
- Abdeen et al. 2026, "Diversion Decoding", arXiv 2607.10476, https://arxiv.org/html/2607.10476v1 (FULL TEXT): forces alternative top-k tokens to produce a second answer, for hallucination detection on TriviaQA (AUROC 74.7 / 78.5); no answer selection. Gabriel and Wang 2026, "The First Token Knows", arXiv 2605.05166, https://arxiv.org/abs/2605.05166 : first-token entropy as a hallucination detector on PopQA and TriviaQA. Both overlap P1 only loosely.
- Cappelletti et al. 2025, arXiv 2505.15323, https://arxiv.org/abs/2505.15323 : a prefilled output prefix makes first-token scoring of multiple-choice answers reliable. Useful for our P3 implementation, not prior art for the method.
- Abdallah et al. 2026, EMNLP 2026, arXiv 2608.29257, https://arxiv.org/abs/2608.29257 : in multiple choice, models pick the more popular wrong option (66% of the time in the hardest setting). A risk for P3 on long-tail answers: the model's own wrong candidates are popular names.
- Tian et al. 2023, EMNLP 2023, arXiv 2305.14975, https://arxiv.org/abs/2305.14975 ; Petroni et al. 2019, EMNLP 2019, arXiv 1909.01066, https://arxiv.org/abs/1909.01066 : background only (verbalised confidence; language models as knowledge bases). The abstracts do not state the details I expected (top-k guesses; precision at k), so I claim nothing from them.
- Zhong et al., "Dreaming Up Authors" (PDF at https://yifanhu.net/PUB/Factual_Prevalence_EMNLP_2026.pdf , fetched; page 1 read by me: it is marked "Anonymous ACL submission"). A keyword scan of its text found no first-token rank analysis, no candidate enumeration and no selection method; interventions are named only as future work. No arXiv record and no citing paper found.

## 3. Key questions

### 3.1 Does any paper force top-k first tokens and continue, for factual recall? With the model's own multiple choice? With equal-budget sampling?
**Takeaway.** Yes for the forcing (Sok et al. 2026, one month old; CoT-decoding for reasoning in 2024). No paper found that then selects by the model's own multiple choice, and none that compares with sampling at equal budget on factual questions.
**Cited findings.**
- Sok et al. prefill every first token inside the top-p 0.95 mass and complete greedily; the gold answer selects (Section 6.1, Table 1). Gold-free: 36 first-character starts picked by log probability give 52.2 EM against greedy 50.0, beam-8 53.0, 16-sample self-consistency 51.6 (Appendix H). [Source](https://arxiv.org/html/2610.23400)
- CoT-decoding compares top-k first-token branching with sampling, beam search and self-consistency at 10 paths, on reasoning tasks only. [Source](https://arxiv.org/abs/2402.10200)
- Tao et al. force one filtered alternative first token after an "unsure" answer. [Source](https://arxiv.org/html/2412.20846v2)
**Inferences.** P2 as a mechanism is prior art twice over. The equal-budget coverage result (153 against 126 questions at 8 candidates in our tune data) has no published counterpart that I found; it matches CoT-decoding's remark that samples have little first-token diversity.
**Gaps.** Sok et al.'s budgets differ per method, so their data do not say whether branching beats sampling at equal cost. I could not search OpenReview directly (search budget).

### 3.2 Is "use recognition to rescue recall" already a published method or a published negative result?
**Takeaway.** Both. As a method: Sample and Select (2023), P(True) selection, USC. As a negative or weak result: Self-[In]Correct (2024/2025), Knowing Is Not Choosing (2026), and Sok et al.'s likelihood selection.
**Cited findings.**
- Self-[In]Correct: discrimination among own samples is not reliably better than generation in 54 of 56 cases; TriviaQA average -0.99; easier distractors reverse it. [Source](https://arxiv.org/html/2404.04298)
- Knowing Is Not Choosing: P(True) plurality 28.10% against likelihood plurality 23.11% and greedy 27.54% (Gemma 2B, K=16); Qwen3-8B gain +1.17 points; gain near zero in low-prior relations. [Source](https://arxiv.org/html/2609.33142)
- Ren et al.: Sample and Select 58.26 against sequence likelihood 48.23 on TruthfulQA (PaLM-2). [Source](https://arxiv.org/html/2312.09300v1)
- Inside-Out: best selector (a probe) +12.1% relative over greedy; oracle 44.3 against 21.2. [Source](https://arxiv.org/html/2503.15299)
- Sok et al.: the model prefers its own wrong start to the correct start in about 60% of cases (Appendix H: the correct one wins in 39.9%). [Source](https://arxiv.org/html/2610.23400)
**Inferences.** Our tune result (116 true authors against 96 for samples with the same choice and 49 for greedy) is larger than the published gains. A reviewer will ask why. One reason they will propose: our 566 questions are the "known" group, which is defined by passing a multiple choice, so the selector is tested where it is known to work. This is my inference from the split definition in docs/experiment_design.md, not a published claim.
**Gaps.** No paper found that tests multiple-choice selection over first-token branches, so there is no direct number to compare with.

### 3.3 Does any paper report P1 for factual answers?
**Takeaway.** Yes, fully: Sok et al. (rank table and completion given the gold first token), with support from Tao et al., Wen et al., Yeom et al.; and a caution from Ruscio and Thompson.
**Cited findings.** Sok et al. Table 24 (59% of errors have the gold first token at rank 50 or better: 7.4 + 21.6 + 30.0); Wen et al. median rank 3.5 and 17; Tao et al. Hits@5 57.9% against Hits@1 17.2%; Ruscio and Thompson: first token restored in 82.7-92.5% of failures, full answer correct in 30.5-38.0%. Sources as in section 2.
**Inferences.** Our "median rank 13" is in line with these. P1 cannot be claimed as a finding. What our data add: the same picture for a list-valued answer (the first author's first token) across citation bins.
**Gaps.** None of these papers has list answers, so "the model completes the list" after a correct first name is not covered by them (the first read's item "first-author cascade" is still open in the literature I saw).

### 3.4 The single most dangerous paper, and what a reviewer would say
**Takeaway.** Sok et al. 2026 (arXiv 2610.23400).
**What a reviewer would say (my wording):** "The diagnosis is Sok et al.'s. The proposal step is CoT-decoding, which Sok et al. already applied to factual answers. A gold-free version (starts enumerated from the first-position distribution, greedy completion, the model's own score picks) is their Appendix H, and it gained 2 points, less than beam search. The selector is Sample and Select (Ren et al. 2023). The paper is a combination of three published parts on one dataset and one model."
**What can be answered.** (a) Their selection used likelihood; ours uses an explicit recognition question, and Li et al. 2026 show the two differ. If our own log-probability selectors (count, sum, mean) are clearly worse than the multiple choice on the same branches, that is the direct answer to Sok et al.'s open question, in our data. (b) Equal budget against sampling. (c) Long-tail list answers. Whether (a) holds must be read from our run files; I did not read them.

### 3.5 Which of our parts are re-discoveries?
P1: re-discovery (Sok et al.; partly Tao et al.). P2: re-use of CoT-decoding, already moved to factual QA by Sok et al.; our token filter is close to Tao et al.'s. P3: re-use of Sample and Select. P4: an existing framing with published negative results. See section 5 for what is left.

## 4. Ten papers we must read in full (in this order)
1. Sok et al. 2026, arXiv 2610.23400 (all of it, with Appendices E, H, I): https://arxiv.org/abs/2610.23400
2. Li et al. 2026, "Knowing Is Not Choosing", arXiv 2609.33142: https://arxiv.org/abs/2609.33142
3. Jiang et al., Self-[In]Correct, arXiv 2404.04298 (AAAI 2025): https://arxiv.org/abs/2404.04298
4. Wang and Zhou 2024, CoT-decoding, arXiv 2402.10200: https://arxiv.org/abs/2402.10200
5. Ren et al. 2023, Sample and Select, arXiv 2312.09300: https://arxiv.org/abs/2312.09300
6. Gekhman et al. 2025, Inside-Out, arXiv 2503.15299: https://arxiv.org/abs/2503.15299
7. Tao et al., arXiv 2412.20846 (ICLR 2026): https://arxiv.org/abs/2412.20846
8. Wen et al. 2026, "The Benchmark Illusion", arXiv 2606.17609: https://arxiv.org/abs/2606.17609
9. Ruscio and Thompson 2026, arXiv 2603.13911: https://arxiv.org/abs/2603.13911
10. Yeom et al. 2026, arXiv 2605.22007: https://arxiv.org/abs/2605.22007
Next in line: Gekhman et al. 2026 "Thinking to Recall" (2603.09906) and Calderon et al. 2026 (2602.14080) for the thinking baseline; Abdallah et al. 2026 (2608.29257) for popularity bias in the choice.

## 5. Threats to our novelty (ranked)
1. **Sok et al. 2026 covers P1, most of P2 and the pipeline shape.** Posted 16 October 2026. It also contains a weak result for the gold-free pipeline (+2.1 EM, below beam search) and the sentence that choosing among starts probably needs outside evidence. Any claim of ours about "first-token recall failure" or "branching on the first token for facts" must cite it as prior or concurrent work; which of the two is the user's call (our own start-forcing code is from November 2026 by the commit history I saw).
2. **The selection is on questions chosen by recognition.** The 566 tune questions are the group that passes the multiple choice. Self-[In]Correct shows that discrimination looks good with easy distractors and fails with the model's own answers as distractors; Li et al. show self-verification only matches greedy on unselected questions. A reviewer will say the gain of the choice is partly built into the question set and ask for the same pipeline on the notsure and unknown groups and on a standard benchmark. (My inference; it changes which runs are needed.)
3. **Published negative results for P4.** Self-[In]Correct (54 of 56), Knowing Is Not Choosing (+0.55 points over greedy), Sok et al. (the model prefers its own wrong start). "Recognition is turned into recall" cannot be written as a new idea, and a positive result must explain why it differs from these.
4. **Missing strong baselines that these papers used and that beat or matched branching:** beam search (Sok et al.: better than their branching), self-consistency, sampling at T=1.0 (Inside-Out and Li et al. sample at 1.0, which raises coverage; our comparator is 0.7), pointwise P(True), thinking ON (Thinking to Recall has Qwen3-32B).
5. **The metric.** Li et al. show the gain of a selector shrinks from 4.99 to 1.29 points when answers that list several options get credit. Author lists are exactly such answers: more names give more matches. Counts of "true authors named" need a length control (the first read said the same about list length).
6. **Popularity bias of the choice** (Abdallah et al. 2026): on long-tail papers the wrong candidates are well-known names; the choice may prefer them.
7. **P2 details are not new either:** top-k after removing uninformative tokens is Tao et al.'s filter; duplicates removed and orders averaged are Ren et al.'s.

## 6. Corrections and additions to the first read
- report_closest_work.md, Zhong et al.: the PDF's first page says "Anonymous ACL submission"; "EMNLP 2026" is only in the file name (as that report already suspected).
- report_closest_work.md and report_steering_for_recall.md, Inside-Out: confirmed "+12.1% relative with the probe" and the 9%; added from their Table 1: majority vote +3.9%, P(a|q) +5.1%, oracle 44.3 against greedy 21.2; 56% of questions have no correct answer in 1,000 samples.
- report_steering_for_recall.md, gap 5 ("Self-verification: keep only sampled names that the model's own MC check accepts") was listed as an open idea. It is not open as an idea: Ren et al. 2023, Self-[In]Correct and Li et al. 2026 did it for single answers. Open only for name lists.
- report_closest_work.md Q6 item 8 and report_steering Q3 item 5 (the rank of the gold first-name token) are now published for single-entity answers (Sok et al. Table 24; Wen et al. Fig. 3).
- Not re-checked: every other item of the first read, including all items marked UNVERIFIED there. "Thinking to Recall" at COLM 2026 and Tao et al. at ICLR 2026 come from search-result lines only (SNIPPET).

## 7. What could honestly be claimed as new (my inference, not a decision)
Strictly, three things, each to be worded as an empirical result and not as a new algorithm:
1. **The combination, with a controlled comparison.** "First-step branching (Wang and Zhou 2024; applied to facts by Sok et al. 2026) plus multiple-choice self-selection (Ren et al. 2023), tested against the same number of ordinary samples with the same selector." The new part is the experiment: equal budget, same selector, coverage and selection reported apart (the accounting of Li et al. 2026). Not found elsewhere by these searches.
2. **An answer to an open question of Sok et al.** They report that likelihood cannot choose among starts and suggest outside evidence is needed. If our data show that the explicit choice beats our own log-probability selectors on the same branches, the claim is: "an explicit recognition question recovers part of the first-token oracle that likelihood does not, without outside evidence". This holds only on the question set tested and must carry the caveat of threat 2.
3. **The setting.** Long-tail facts with a prevalence axis (citation bins), list-valued answers, a population defined by a recognition test, and, in the same paper, steering methods (CAA, BiPO) whose tune gains do not replicate on test. I did not survey the steering part here.

A wording that I think survives review: "We do not propose a new decoding algorithm. We show that, for long-tail facts a frozen model recognises but does not recall, enumerating the most likely first tokens yields a pool that contains the true answer more often than equal-budget sampling, and that the model's own multiple-choice judgement converts more of that pool into correct answers than likelihood-based selection." P1 should be written as "consistent with Sok et al. 2026 and Tao et al.", P4 as a hypothesis with mixed prior evidence (Self-[In]Correct against; our result for, under stated conditions).

**Baselines these papers make necessary** (each on the same questions, same budget where it applies):
- Proposal side: beam search of width 8/16/32; sampling at T=1.0 as well as 0.7; the gold first-token cue and the oracle over the pool as upper bounds (Sok et al.); Tao et al.'s single forced informative token; thinking ON with pass@1 and pass@k (Gekhman et al. 2026).
- Selection side, on both pools: random pick (the S_gen of Self-[In]Correct, to report DG-Diff); majority or per-name vote (self-consistency); mean and total log probability and continuation log probability (Sok et al. Appendix H; Li et al.); CoT-decoding's Delta margin; pointwise P(True) (Kadavath et al.; Li et al.); multiple choice with a "none of the above" option (Ren et al.).
- Reporting: coverage, conversion (accuracy / coverage) and accuracy apart; a strict matching rule and a list-length control; the same pipeline on questions not chosen by recognition (notsure, unknown) and on one public benchmark with single answers (for example the EntityQuestions author relation P50 used by Inside-Out), so the result is not tied to author lists.

## 8. Searches run
Web searches (25 ran; the wording is the query sent; no project names, person names or paths were used):
1. top-k alternative first tokens branching greedy continuation factual question answering decoding
2. "CoT-decoding" top-k first token branching applied to closed-book factual QA long-tail entities
3. "Self-Evaluation Improves Selective Generation" sample and select multiple choice own sampled answers
4. LLM recognizes correct answer in multiple choice but cannot generate it; use recognition to improve recall generate candidates then self-select
5. "Mining the Submerged Knowledge" LLM Hits@k correct answer top-k logits SkipUnsure
6. "first-token cueing" OR "first token cueing" recall failures LLM
7. "recognition" "recall" gap language models generate candidates then recognize own answer closed-book QA method 2026
8. "Self-[In]Correct" LLMs Struggle with Discriminating Self-Generated Responses AAAI
9. open-ended question converted to multiple choice with model's own generated candidates select answer improves accuracy factual QA "self-generated options"
10. "Dreaming Up Authors" factual prevalence LLM hallucinations academic authorship attribution
11. answer in top-k first-token candidates but not top-1 "long-tail" entities LLM beam search recovers closed-book QA "knows but" decoding
12. Cappelletti 2025 prefilling first token multiple-choice LLM "prefilling"
13. "generate-recognize" OR "generate-recognise" theory of recall applied to large language models answer candidates recognition
14. LLM self-select among its own sampled answers multiple-choice closed-book QA TriviaQA accuracy improves over greedy "discrimination" "generation" self-rerank
15. openreview ICLR 2027 submission first answer token top-k candidates recall factual knowledge frozen LLM recognition selection
16. pass@k oracle over samples factual question answering "the correct answer is among" sampled candidates selection gap LLM knowledge "best-of-k"
17. force each top-k first token then greedy decode candidate answers hallucination uncertainty "first token" branching entity questions
18. "tip of the tongue" large language models knowledge recall failure recognition 2026 arXiv
19. "Universal Self-Consistency" LLM selects among its own sampled responses free-form; "generator-validator" consistency; model verifies own candidates
20. LLM author hallucination paper title to authors recall citation count long-tail 2026 method improve without retrieval
21. LLM answers closed-book question by generating candidate answers then choosing among them in multiple-choice format "candidates" "then select" recall improves entity questions PopQA (arxiv.org, openreview.net, aclanthology.org only)
22. first token recall failure LLM "recognition" "candidates" selection among starts submission (openreview.net only)
23. "Generative AI Paradox" "What It Can Create, It May Not Understand" generation vs discrimination selective evaluation
24. Kadavath "Language Models (Mostly) Know What They Know" P(True) brainstormed answers self-evaluation of sampled answers improves
25. "Thinking to Recall" reasoning unlocks parametric knowledge pass@k Qwen3-32B EntityQuestions

Planned but not run (the session's shared search budget was used up): (a) bridging the recognition-recall gap at inference time with P(True) reranking on long-tail questions; (b) self-evaluation or self-verification over beam-search candidates for closed-book entity answers; (c) converting an open question into a multiple choice at inference with self-generated distractors; (d) the exact title of the authorship paper with its author names, to find a public record and citing papers; (e) verbalised top-k guesses followed by self-selection, accuracy at k on long-tail entities. Also not done: direct searches of OpenReview (ICLR 2027, NeurIPS 2026, ACL ARR), GitHub, theses and blogs.

"Cited by" lists (Semantic Scholar citation lists, read by title; the number is how many citing papers were listed): 2402.10200 (321, all titles with decoding, token, sampling, answer or fact words read), 2412.20846 (1), 2503.15299 (71, all read), 2602.14080 (18, all), 2603.09906 (18, all), 2404.04298 (23, all), 2312.09300 (107, all), 2610.23400 (0), 2603.13911 (1), 2606.17609 (4), 2410.02707 (378, filtered by title words), 2311.00059 (144, filtered), 2310.01846 (61, filtered), 2203.11171 (8,413, filtered by narrow title words: long tail, first token, recall, recognition, closed book, multiple choice, hidden knowledge, branch). A first attempt through OpenAlex failed (rate limit). Titles followed up from these lists: 2609.33142, 2608.18581, 2607.02668, 2504.11381, 2509.23782, 2502.06233, 2611.25916, 2606.24579, 2606.28050, 2405.07467. Seen by title only and not opened (could matter, not listed as findings): 2502.12964 "Trust Me, I'm Wrong", 2611.19609 "Before the Word", 2610.15277 "Do correct answers have stable latent knowledge support?", 2502.18581 "Scalable Best-of-N Selection ... via Self-Certainty", 2604.01430 "Improving Latent Generalization Using Test-time Compute", 2511.05933 "Reinforcement Learning Improves Traversal of Parametric Knowledge".

Looked for and not found by these searches:
- A paper that forces the top-k first tokens, completes each, and lets the same model pick by a multiple-choice question, for factual recall.
- A comparison of first-token branching with the same number of ordinary samples on factual questions (CoT-decoding has it for reasoning; Sok et al. compare unequal budgets).
- Any paper that cites "Dreaming Up Authors", any arXiv record of it, or any method paper on title-to-author recall without retrieval (the first read's Chen et al. 2604.18880 came up again; nothing newer).
- A paper that names its method after the recognition-recall gap ("recognition to recall" or similar) or applies the generate-recognize theory of human recall to LLMs by name; the nearest are Sok et al. (tip-of-the-tongue analogy, citing Hart 1965 on the feeling of knowing) and Wen et al. ("recognition-only errors").
- Any of P1-P3 for list-valued answers.
