# A. "Knows but cannot say": the phenomenon literature (survey of 2026-11-26)

**Status:** literature notes from one research agent, not decisions. Nothing here was run on our data.

**How to read these notes**
- Every paper below has a URL that was fetched in this session (2026-11-26). Papers that earlier reports list but that I did
  not fetch again are named only in section 7 ("Not re-fetched").
- Read level: **FULL TEXT** = the arXiv HTML page was fetched and searched for the details asked (the fetch tool reads at most
  100,000 characters per call; where the page was longer and I did not read the rest, I say so). **ABSTRACT** = the arXiv
  abstract page only. **SNIPPET** = a search-result summary only.
- The fetch tool returns an extraction written by a small model, not the raw page. So every number is "their claim as
  extracted", with the table or section when I have it. Check a number in the PDF before it goes into the paper.
- "Relation to us" uses one label: same operation as ours | baseline we must compare with | supports | contradicts | dataset we
  could use | background.
- Our setting, for the comparisons: frozen Qwen3-32B, no retrieval, no training; open question with a list of names as the
  answer; long-tail papers by citation bin; "forced starts" = take the k most likely distinct first answer tokens, force
  each, continue greedily, let the model choose among the candidates by a multiple-choice question.

---

## 0. Corrections and updates to the earlier reports

| Earlier note (file) | What I found on the paper's page |
|---|---|
| Inside-Out "Limitation: 7-9B models only" (report_recall_mechanisms) | Outdated. v4 (6 Aug 2025) adds Qwen3-32B in Section 4.5, with 200 samples per question instead of 1,000. |
| Inside-Out "the gap persists on Qwen3-32B" (report_closest_work) | True but small: their average relative gap in K is 12.5% for Qwen3-32B, against 14% Llama-3-8B, 48% Mistral-7B, 57% Gemma-2-9B (Sections 4.1, 4.5). The headline "40%" is the average of the three small models. |
| Inside-Out "9%" and "7.2%" (two reports give one each) | Both are in the paper. 9% (Introduction): the probe ranks the hand-added gold answer above every wrong candidate although 1,000 samples never produced it. 7.2% (Section 4.2): the stricter subset that also needs P(a\|q) < 0.01 and K* = 1. |
| Calderon et al. "25-33% not recalled" | The paper is inconsistent: Introduction 25-33%, Section 5.1 26-34%. Venue now known: ICML 2026 (PMLR v306; search result, proceedings page not fetched). The 13 models are Gemini, GPT-5/4.1 and Gemma3 (1B-27B); no Qwen. |
| Thinking to Recall "COLM 2026" (report_reverse_scoring) | Not confirmed. The arXiv page (v1, 10 Mar 2026) names no venue. |
| Thinking to Recall "+12.2% by preferring clean traces" | It is a simulated expected accuracy when only traces with **verified-correct** facts are kept (facts checked with Gemini-2.5-Flash plus search; Table 1: 27.9 -> 31.3 on SimpleQA-Verified). It is not a method a closed-book model can run alone. |
| Davidson et al. 2605.27564 "injected facts" | Title: "The Future of Facts: Tracing the Factual Generation-Verification Gap". Uses 150 synthetic facts plus natural experiments on frontier models. Includes Qwen3 4B and 14B. A search result shows a NeurIPS 2026 poster page (not fetched). |
| Yang et al. 2605.07153 "about 27% relative gain" | Confirmed (abstract). Added: no gain on SimpleQA (Table 1: 5.43 -> 4.74, 3.56 -> 4.33, 4.15 -> 3.88), no popularity analysis, Qwen3 only as Qwen3-30B-A3B on NQ. |
| KAPPA (Park, Pyun, Jo) "ICML 2026" | Confirmed on the arXiv page (accepted to ICML 2026). |
| Zhang et al. 2502.16143 "Findings ACL 2025" | The arXiv page names no venue. Not confirmed. |
| Chen et al. 2604.18880 "17.5% -> 23.7% author accuracy" | The abstract gives no percentages. Not confirmed by me (abstract only). |
| Zhong et al. "Dreaming Up Authors", EMNLP 2026 | Not re-checked: I did not search for it, to keep the project out of search queries. Still UNVERIFIED. |

---

## 1. Paper map

### 1.1 Hidden knowledge measured from inside the model (probe against output)

**Gekhman, Ben David, Orgad, Ofek, Belinkov, Szpektor, Herzig, Reichart 2025, "Inside-Out: Hidden Factual Knowledge in LLMs"**, COLM 2025 (venue from a search result), arXiv 2503.15299, https://arxiv.org/abs/2503.15299. FULL TEXT (first 100k of 145k characters, read twice with different questions).
- Setting: Llama-3-8B-Instruct, Mistral-7B-Instruct, Gemma-2-9B-Instruct; Qwen3-32B in Section 4.5. EntityQuestions, four relations: P26 spouse, P176 manufacturer, P264 record label, **P50 author**. One greedy answer plus 1,000 samples at temperature 1 per question, judged by an LLM.
- "Knows" = K: the share of (correct, wrong) answer pairs that a scoring function ranks correctly; K* = 1 only if all pairs are right. Internal score = a linear probe on the hidden state of (question, answer); external = P(a|q), length-normalised P(a|q), P(True).
- Their numbers: average relative gap internal over external about 40% (Gemma 57%, Mistral 48%, Llama 14%, Qwen3-32B 12.5%). In 56% of questions all 1,000 samples are wrong (Introduction). In 9% the probe ranks the unsampled gold answer first. Re-ranking samples with the probe: 23.7 against 21.2 for greedy, +12.1% relative; with the gold answer added by hand 32.0 (Table 1).
- Probe training (Section 3.2): positives are correct greedy answers, negatives are wrong high-temperature samples, on questions the model likely knows; train and test share no subjects or objects. No popularity analysis. It uses the tip-of-the-tongue analogy (Section 4.2).
- Relation to us: **supports** (answers the model can rank first are never sampled, so a method that reaches low-probability answers has room), and **baseline we must compare with** in spirit (sample, then re-rank). Differences: single-answer facts, book authors not paper authors, selection by a trained probe, not by a multiple-choice question; no long-tail split.

**Orgad, Toker, Gekhman, Reichart, Szpektor, Kotek, Belinkov 2024, "LLMs Know More Than They Show"**, arXiv 2410.02707, https://arxiv.org/abs/2410.02707. FULL TEXT (first 100k of 161k).
- Setting: Mistral-7B and Llama3-8B (base and instruct); TriviaQA, HotpotQA, NQ, Winobias, Winogrande, MNLI, Math, IMDB, movies.
- "Knows" = an error-detection probe on the exact answer token picks the right answer among 30 samples.
- Their numbers: probe AUC 0.85 on TriviaQA (Mistral-instruct) against 0.75 for the best logit baseline (Table 1). Choosing among 30 samples with the probe gains "30 to 40 points in some cases", in the groups where the right answer appears but is not the dominant one (Section 6, Figure 5; exact values not readable). Probes do not transfer across tasks once the logit baseline is subtracted (Section 4).
- Relation to us: **supports** (selection among the model's own candidates can find the answer), and a caution (the selector does not transfer). Single answers, small models, no long tail.

**Simhi, Herzig, Szpektor, Belinkov 2024, "Distinguishing Ignorance from Error in LLM Hallucinations" (WACK)**, arXiv 2410.22071, https://arxiv.org/abs/2410.22071. FULL TEXT.
- Setting: Mistral-7B-v0.3, Llama-3.1-8B, Gemma-2-9B; TriviaQA, NQ.
- "Knows" = the gold answer appears in the greedy answer and in all 5 samples at temperature 0.5 (exact match, 3-shot). HK- = in none. HK+ = known, but a changed prompt (persona, misleading story, false earlier answers) makes the model answer wrong.
- Their numbers: HK+ is 4-24% of known cases (Table 2). A "be factual" prompt fixes 9-51% of HK+ errors but 1-3% of HK- errors (Table 3).
- Relation to us: **background**. Their "knows" is the opposite corner from ours: facts the model already recalls 6 times out of 6. Follow-ups: **Simhi, Itzhak, Barez, Stanovsky, Belinkov 2025, "Trust Me, I'm Wrong" (CHOKE)**, arXiv 2502.12964, https://arxiv.org/abs/2502.12964, ABSTRACT; **Simhi et al. 2025, "HACK"**, arXiv 2510.24222, https://arxiv.org/abs/2510.24222, ABSTRACT (crosses knowledge with certainty; no numbers in either abstract).

**Ye, Kim, Hong, Kim, Cho 2026, "LUMOS: Tracing Parametric Knowledge from Training Data to Behavioral Outputs in LLMs"**, NeurIPS 2026 poster (arXiv comment), arXiv 2610.02902, https://arxiv.org/abs/2610.02902. ABSTRACT (the HTML page returned 404).
- Setting: OLMo 2, whose training corpus is open, so exposure can be counted.
- Their numbers: rare facts are "internally encoded with 84% separability" but expressed in behaviour only 54% of the time; the gap narrows with scale. Self-assessment is 83% on seen content and 49% on unseen content (chance level); chain of thought does not fix it.
- Relation to us: **supports**, and the closest thing to "hidden knowledge by training frequency". How separability is measured and how "rare" is defined: not read. **Must read in full.**

**Park, Pyun, Jo 2025/26, "Bridging the Knowledge-Prediction Gap in LLMs on Multiple-Choice Questions" (KAPPA)**, ICML 2026, arXiv 2509.23782, https://arxiv.org/abs/2509.23782. ABSTRACT. Hidden states encode the right option when the model picks a wrong one; a knowledge subspace and a prediction subspace; an inference-time alignment. No numbers in the abstract. Relation: **background** (the gap inside the multiple-choice format itself).

**Shi, Li, Wu, Hu, Shen, Wang, Chua 2026, "Do correct answers have stable latent knowledge support?"**, arXiv 2610.15277, https://arxiv.org/abs/2610.15277. ABSTRACT. EpiStableBench, 4,411 items, 76,766 controlled queries, 16 models. Even among correct answers the stability of the representation varies, and it predicts accuracy under other ways of asking. Relation: **background**.

**Jiang, Qi, Hong, Fu, Cheng, Meng, Yu, Zhou, Zhou 2024, "On LLMs' Hallucination with Regard to Known Facts"**, NAACL 2024, arXiv 2403.20009, https://arxiv.org/abs/2403.20009. ABSTRACT. The curve of the output token's probability across layers detects hallucinated answers on known facts with "88% success". Relation: **background**.

**Burns, Ye, Klein, Steinhardt 2022, "Discovering Latent Knowledge in Language Models Without Supervision" (CCS)**, ICLR 2023, arXiv 2212.03827, https://arxiv.org/abs/2212.03827. ABSTRACT. An unsupervised direction beats zero-shot accuracy by about 4% over 6 models and 10 datasets. Relation: **background** (the "latent knowledge" line; yes/no questions, not recall). **Azaria & Mitchell 2023, "The Internal State of an LLM Knows When It's Lying"**, Findings EMNLP 2023, arXiv 2304.13734, https://arxiv.org/abs/2304.13734, SNIPPET: a classifier on hidden states is 71-83% accurate at true or false. **Liu, Casper, Hadfield-Menell, Andreas 2023, "Cognitive Dissonance"**, EMNLP 2024, arXiv 2312.03729, https://arxiv.org/abs/2312.03729, ABSTRACT: three classes of probe-output disagreement (confabulation, deception, heterogeneity); so a disagreement is not always hidden knowledge.

**Gottesman & Geva 2024, KEEN**, EMNLP 2024, arXiv 2406.12673, https://arxiv.org/abs/2406.12673, ABSTRACT; **Moreno Cencerrado et al. 2025, "No Answer Needed"**, ICLR 2026 workshop, arXiv 2509.10625, https://arxiv.org/abs/2509.10625, ABSTRACT. Probes on the entity or the question alone predict whether the model will answer right. Relation: **background** (a "feeling of knowing" read before generation).

**Hier & Obafemi-Ajayi 2026, "Latent Knowledge as a Predictor of Fact Acquisition in Fine-Tuned LLMs"**, arXiv 2601.18468, https://arxiv.org/abs/2601.18468. ABSTRACT. Llama-3.1-8B, biomedical ontology identifiers (outside the usual QA sets). Greedy recall 2.8% before fine-tuning; facts "present but not reliably retrieved under deterministic decoding" are learned 2.6 times faster (hazard ratio). Relation: **supports** (sampled-but-not-greedy knowledge is real enough to predict learning), in a rare-identifier domain.

### 1.2 Encoding against recall; thinking and RL as remedies

**Calderon, Ben-David, Gekhman, Ofek, Yona 2026, "Empty Shelves or Lost Keys? Recall Is the Bottleneck for Parametric Factuality"**, ICML 2026, arXiv 2602.14080, https://arxiv.org/abs/2602.14080. FULL TEXT (first 100k of 198k).
- Setting: 13 models (Gemini-3 and 2.5, GPT-5 family, GPT-4.1 family, Gemma3 1B-27B), each with and without thinking. WikiProfile: 2,150 facts, 10 questions each (2 encoding, 4 knowledge: direct and reverse in 2 phrasings, 4 multiple choice). Single answers only.
- "Encoded" = at least one encoding task (completing the fact in a pretraining-like context) is right in most of 8 samples. "Known" = all four knowledge questions pass.
- Their numbers: frontier models encode 95-98%; fail to recall 26-34% directly, 11-12% with thinking. Gemini-3-Pro: encoding 99.5% popular against 94.5% rare (5 points); direct recall among encoded facts 84.6% against 63.3% (21.3 points) (Section 5.2, Figure 5). Thinking recovers 40-65% of encoded-not-recalled facts but 5-15% of non-encoded ones, and adds 20.1 points on rare against 11.3 on popular facts. Reverse questions: harder in open form (GPT-5 82.9% against 74%), not harder in multiple choice (9 models easier, 4 equal).
- **Open models** (Gemma3, Section 5.1): encoding failures fall from 85% (1B) to 23% (27B); recall failures peak at 33-40%.
- Relation to us: **supports** the framing and is the **baseline we must compare with** (thinking ON). It **contradicts** a too-simple reading for our model size: at 27B about a quarter of Wikipedia facts are not encoded at all, and our facts are far rarer than Wikipedia's. Differences: Wikipedia facts, single answers, no Qwen, "encoded" is a behavioural test.

**Gekhman, Aharoni, Ofek, Geva, Reichart, Herzig 2026, "Thinking to Recall: How Reasoning Unlocks Parametric Knowledge in LLMs"**, arXiv 2603.09906, https://arxiv.org/abs/2603.09906. FULL TEXT.
- Setting: Gemini-2.5-Flash, Gemini-2.5-Pro, **Qwen3-32B**. SimpleQA-Verified (1,000) and EntityQuestions (250 each of P176, P264, **P50**, P26). Metric pass@k up to 100 samples.
- Their numbers: for Qwen3-32B on SimpleQA-Verified pass@k "nearly doubles" with reasoning at high k (Section 3; per-model values only in figures). Dummy reasoning text ("Let me think.") already helps (Gemini-2.5-Flash pass@1 0.206 -> 0.262). Traces with a hallucinated fact end right less often: 26.4% against 41.4% (SimpleQA-Verified), 32.2% against 71.1% (EntityQuestions). No popularity analysis.
- Relation to us: **baseline we must compare with** (thinking ON, same model, same relation type) and **dataset we could use** (EntityQuestions P50 gives a published Qwen3-32B reference). Single answers.

**Yang, Zang, Zhang, Shi, Su, Wang, Cheng, Sun 2026, "Beyond Reasoning: Reinforcement Learning Unlocks Parametric Knowledge in LLMs"**, arXiv 2605.07153, https://arxiv.org/abs/2605.07153. FULL TEXT.
- Setting: Qwen2.5-7B, Llama-3.1-8B, OLMo-2-7B; NQ, TriviaQA, **PopQA**, SimpleQA; trained with GRPO on right/wrong reward, test facts removed from training.
- "Accessible" = how many of 128 samples are right.
- Their numbers (Table 1, greedy): PopQA 16.96 -> 22.27 (Qwen2.5-7B), 23.52 -> 31.44 (Llama); NQ 21.42 -> 34.12 (Qwen2.5-7B); SimpleQA no gain. On NQ, post-RL pass@1-2 equals pre-RL pass@16-32 (Figure 5). Training items with 0 right in 128 samples (18% of data) give 83% of the gain. Majority vote over 32 samples and chain of thought do not match RL.
- Relation to us: **supports** (the right answer sits in the low-probability tail and can be moved to greedy) but with training, which we exclude; **baseline** reviewers may ask about. It **contradicts** hope for the hardest facts: where base accuracy is about 4-5% (SimpleQA), nothing moved. No popularity split.

**Ying, Yang, Wu, Zhu, Wang, Wu, Cai, Yu, Song 2026, "From Storage to Access: Verifiable Activation of Parametric Knowledge" (VAKE)**, arXiv 2608.18581, https://arxiv.org/abs/2608.18581. FULL TEXT. Trains a policy (GRPO) to write "bridging" triples from memory, on multi-hop QA with a retrieved subgraph; Qwen2.5-7B and Qwen3-8B. On PopQA it ties plain GRPO (22.5). Relation: **background** (trained, uses retrieval, small gain on PopQA).

**Gekhman, Yona, Aharoni, Eyal, Feder, Reichart, Herzig 2024, "Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?" (SliCK)**, EMNLP 2024, arXiv 2405.05904, https://arxiv.org/abs/2405.05904. ABSTRACT, plus a SNIPPET for the categories: HighlyKnown (greedy always right over few-shot prompts), MaybeKnown (sometimes), WeaklyKnown (greedy never right, sampling sometimes), Unknown. Relation: **background**: the standard sampling-based definition of "weakly known", which is our "in the samples, not in the greedy answer".

**Elhelo, Globerson, Geva 2026, "LMs as Task-Specific Knowledge Bases"**, arXiv 2606.27237, https://arxiv.org/abs/2606.27237. ABSTRACT. Facts learned in one task format often do not show in another; different parameters serve the same fact in different tasks. Relation: **supports** the idea that multiple choice and open recall can use different stores, and warns that "recognises" need not mean "the recall store has it".

**Yona, Geva, Matias 2026, "Hallucinations Undermine Trust; Metacognition is a Way Forward"**, ICML 2026 position track, arXiv 2605.01428, https://arxiv.org/abs/2605.01428. ABSTRACT. Position paper. **Lee et al. 2026, "Knowing When Thinking Is Not Enough"**, arXiv 2609.34327, https://arxiv.org/abs/2609.34327. ABSTRACT: separates "execution bottlenecks" from "knowledge bottlenecks" in reasoning. Both **background**.

### 1.3 The answer is in the top-k tokens or in the samples, not in the greedy answer

**Sok, Yeom, Park, Park, Lee, Kim 2026, "On the Tip of the Tongue: First-Token Cueing as a Behavioral Probe of Recall Failures in LLMs"**, arXiv 2610.23400 (16 Oct 2026), https://arxiv.org/abs/2610.23400. FULL TEXT (both halves, 161k characters).
- Setting: 16 open instruction-tuned models (Gemma-3 270M-27B, Qwen-2.5 0.5B-72B, Llama-3.2 and 3.1 up to 70B); **no Qwen3**. TriviaQA, NQ-Open, WebQuestions; MKQA in 7 languages. Short answers; headline numbers on gold answers of 2 or more tokens. No PopQA, no popularity analysis.
- What they did: prefill the **gold** first token, continue greedily, grade with a judge model. Controls: random token, plausible wrong token, generic prefix, swapped cue.
- Their numbers:
  - The gold first token fixes about 20-50% of errors; most models 40-50%, Qwen-2.5-32B 42.9% (Table 6). A random token lowers accuracy in all 48 cells by 22.7 points on average.
  - Rank of the gold first token among errors, mean of 16 models (Table 24): rank 1 7.4%, ranks 2-5 21.6%, ranks 6-50 30.0%, ranks 51-1,000 27.4%, above 1,000 13.6%. The cue fixes 65.5% of errors at ranks 2-5 and 30.3% above rank 1,000.
  - **"Oracle" over the model's own first-token candidates** (top-p 0.95; counted right if any candidate's greedy continuation is right; Table 1): Llama-3.1-8B recovers 63.0% of the errors where a candidate is a prefix of the gold token ("IN", 43% of errors) and 24.8% of the others ("NOT-IN"); 70B 57.9% and 22.6%. The exact oracle rule is my reading of Appendix E.1.
  - **Gold-free search** (Appendix H, Table 22, Llama-3.1-8B, 13,635 questions, strict exact match): force the most likely token for each of 36 first characters, continue greedily, pick by the model's own score. Greedy 50.0; beam 8 53.0; self-consistency 16 samples 51.6; 36 candidates picked by total log-probability 52.2 (+2.1); picked by continuation log-probability 45.7. A right candidate exists for 64.2%. The right continuation is more confident than the model's own wrong start in only 39.9% of cases.
  - Recognition (Section 6.2, Table 2): with prior probability matched, the continuation of the right start is more confident than that of a wrong start 60-67% of the time (chance 50%).
  - pass@16 over chain-of-thought samples recovers 77% (8B) and 62% (70B) of the errors the cue fixes.
- Their conclusion: the recoverable errors sit at the first decoding step; "choosing among starts will likely need evidence from outside the model, such as retrieval".
- Relation to us: **same operation as ours** (branch on the first token, continue greedily), with an oracle or the model's own log-probability as the selector. It is also the strongest **support** for the first-token view and the strongest warning about selection. Differences: no multiple-choice selector, no long-tail split, short single answers, no Qwen3, no list answers. **Must read in full.**

**Yeom, Sok, Kim, Park, Park, Kim 2026, "Hallucination as Commitment Failure: Larger LLMs Misfire Despite Knowing the Answer"**, arXiv 2605.22007, https://arxiv.org/abs/2605.22007. FULL TEXT (first 100k of 130k).
- Setting: 18 models (Qwen3.5 0.8B-9B, Llama-3.2/3.1, Qwen2.5-72B, Llama-3.1-70B; instruct and base). TriviaQA, NQ-Open, MMLU, ARC. Answers of 1-3 tokens.
- "Knows" = at the answer step the summed probability of all first tokens of the gold answer's aliases is at least 0.2 ("semantic probability mass").
- Their numbers: such "commitment failures" are 16% of hallucinations in the smallest models and 41% (Qwen2.5-72B) to 47% (Llama-3.1-70B) in the largest. Only about 20% of them are first-token failures (3-10% of all hallucinations); the rest start on the right token and go wrong later. A cluster-argmax over the top-50 tokens recovers 5.7-6.7% of first-token failures in base models and 1.8-2.4% in instruct models.
- Relation to us: **supports** (the right concept often has real mass at the first step) and **contradicts** a first-token-only method (most of the failures they count are after the first token). No popularity analysis.

**Tao, Wang, Cai, Yang, Tang 2024/26, "Are LLMs Really Not Knowledgeable? Mining the Submerged Knowledge in LLMs' Memory"**, arXiv 2412.20846 (v2 Jan 2026), https://arxiv.org/abs/2412.20846. FULL TEXT.
- Setting: LLaMA2/3/3.1, Qwen2 1.5B-72B, Mistral-7B; the Head-to-Tail data (DBpedia, IMDB, GoodReads) with head, torso, tail by entity frequency.
- "Knows" = Hits@k: a token among the top-k logits shares at least 3 consecutive characters with the gold answer.
- Their numbers: LLaMA3-8B on DBpedia Hits@1 17.2%; Hits@100 90.5 head, 88.1 torso, 87.1 tail (Table 1); Hits@5 DBpedia-head 48.3 (Table 3; the text says 57.9, an inconsistency in the paper). The head-to-tail drop is smaller in Hits@k than in accuracy. Removing "unsure" and stop-word tokens, taking the best remaining first token and decoding again: 11.2 -> 23.0 (LLaMA3-70B, DBpedia-head), +0.2 for Mistral (Table 2).
- Relation to us: **same operation as ours** in a weak form (re-decode from another first token) and **supports** (the tail keeps most of its Hits@k). Caution: the 3-character match is loose and unvalidated, so Hits@100 near 90% is likely inflated; no confidence intervals.

**Li, Yan, Arish, Banerjee 2026, "Knowing Is Not Choosing: What Explicit Verification Adds Beyond Generative Preference"**, arXiv 2609.33142, https://arxiv.org/abs/2609.33142. FULL TEXT (first 100k of 209k).
- Setting: Gemma 2 2B (main), Qwen3-8B, Llama-3.1-8B, plus larger Gemma and newer Qwen models. 600 questions over 489 Wikidata entities, nine name-valued relations and a year relation. 16 samples per question.
- What they did: split recall into coverage (a right candidate is among the samples), ranking, and selection. Selectors: likelihood against P(True) (the same model asked if the answer is correct).
- Their numbers (Gemma, 16 samples): coverage 37.7%; plurality accuracy 23.11% with likelihood, 28.10% with P(True), +4.99 points (CI 2.7 to 7.3); conversion 61.3% -> 74.5%. Against a stronger likelihood baseline the gain is 2.03 (CI 0.16 to 3.92). Across models the gain ranges from -1.61 to +3.40 points (Table 1). The gain is 7.86 points in "high-prior" relations (country, teams, genres, year) and **0.96 in the other six relations**; masking the entity removes most of the remaining advantage. The gain is 1.29 or 4.99 points on the same outputs depending on the correctness rule.
- Relation to us: **baseline we must compare with** and nearly the **same operation** as our "sample, then let the model choose". It **contradicts** the hope that the model's own verification adds much on name-valued, low-prior facts. Differences: P(True) per candidate, not one multiple-choice question; small models; no popularity split (exposure is a control only). **Must read in full.**

**Wang & Zhou 2024, "Chain-of-Thought Reasoning Without Prompting" (CoT-decoding)**, NeurIPS 2024 (search result), arXiv 2402.10200, https://arxiv.org/abs/2402.10200. ABSTRACT (the HTML page gave no body). Branch on the top-k alternative first tokens, continue, and pick by answer confidence; shown on reasoning benchmarks. Relation: **same operation as ours** (the origin of first-token branching with greedy continuation); the selector is a confidence margin and the tasks are reasoning, not recall. Whether it has a factual-recall experiment: not read.

**Gabriel & Wang 2026, "The First Token Knows: Single-Decode Confidence for Hallucination Detection"**, TRUST-AI 2026 (CEUR 4254), arXiv 2605.05166, https://arxiv.org/abs/2605.05166. ABSTRACT. Three 7-8B models, **PopQA** and TriviaQA: the entropy of the top-K first answer token matches or slightly beats semantic self-consistency from 10 samples. Relation: **supports** (the first answer token carries the uncertainty); a cheap gate for when to branch.

**Yona, Honovich, Levy, Aharoni 2024, "Keep Guessing? When Considering Inference Scaling, Mind the Baselines"**, arXiv 2410.15466, https://arxiv.org/abs/2410.15466. ABSTRACT. A baseline that lists answers by how common they are in the training set, without reading the question, beats repeated sampling for some models on maths and factual tasks. Relation: **contradicts** naive coverage claims: any "a right answer is among k candidates" number needs a question-blind guess baseline. For us: common surnames.

**Wen, Sun, Liu, Xu, Cong, Li 2026, "The Benchmark Illusion: Pruned LLMs Can Pass Multiple Choice but Fail to Answer"**, arXiv 2606.17609, https://arxiv.org/abs/2606.17609. ABSTRACT. After heavy pruning, models pick the right option but fail in greedy open generation ("recognition-only errors"); the answer is "demoted", and returns under beam search, sampling or one in-context example. Relation: **supports** (a controlled case where recognition survives, recall is demoted, and search brings it back).

**Yona, Aharoni, Geva 2024, GRANOLA QA**, ACL 2024, arXiv 2401.04695, https://arxiv.org/abs/2401.04695. ABSTRACT. Scoring answers at several levels of detail adds "nearly 20 points" on average, more for rare entities. Relation: **background**: part of the tail gap is coarse knowledge (the model knows "a physicist from Italy", not the name). For names this is surname-only or initial-only matches.

**Buvanesh et al. 2026, "On the Limits of Test-Time Compute for Self-Evaluation"**, arXiv 2611.00350, https://arxiv.org/abs/2611.00350. ABSTRACT. On maths, code and puzzles, more candidates do not close the gap between final accuracy and pass@N. Relation: **background** (same coverage-against-selection gap, other tasks).

### 1.4 Recognition against recall; verification against generation; multiple choice against open questions

**Davidson, Surina, Gulcehre 2026, "The Future of Facts: Tracing the Factual Generation-Verification Gap"**, arXiv 2605.27564, https://arxiv.org/abs/2605.27564. FULL TEXT (first 100k of 190k).
- Setting: Gemma 3 4B/12B, **Qwen 3 4B/14B**, Phi-4, Llama 3.2; 150 synthetic facts (10 paraphrases each); natural experiments on Gemini 3 and GPT 5.4 with S&P 500 prices (high coverage), NBA scores (medium), lottery numbers (low), Billboard ranks.
- Generation = open answer judged by a model; verification = accept or reject a right and a corrupted candidate, balanced accuracy, corrected for chance.
- Their findings: verification is learned before generation; with too little exposure verification is "well above chance" while generation is near zero; verification survives continual learning better; after an update the model accepts both the old and the new answer ("multi-verse"). GPT 5.4 on 2013 NBA games: generation 0.50, accepting the right answer 0.80, rejecting the wrong one 0.88. Lottery numbers never converge. The corrupted candidate matters ("Banana" is easier to reject than "London"). Distillation widens the gap.
- Relation to us: **supports** the recognise-before-recall order for low-exposure facts, with a chance correction. It also **warns**: verification has an affirmation bias and accepts near misses (neighbouring Billboard ranks), so a selector built on it can accept a plausible wrong list. Single answers. **Must read in full** (the exposure counts are in figures I could not read).

**Li, Shrivastava, Li, Hashimoto, Liang 2023, generator-validator consistency**, arXiv 2310.01846, https://arxiv.org/abs/2310.01846. ABSTRACT. GPT-4 is consistent 76% of the time; consistency fine-tuning lifts Alpaca-30B from 60% to 93% and generation quality by 16%. **Rodriguez, Ding, Erk, Durrett 2025, RankAlign**, COLM 2025, arXiv 2504.11381, https://arxiv.org/abs/2504.11381, ABSTRACT: the gap is large when measured as a correlation over all candidate answers; a ranking loss closes it. **Rodriguez, Zhang, Erk, Durrett 2026**, arXiv 2607.02668, https://arxiv.org/abs/2607.02668, ABSTRACT: aligning the generator to the validator. Relation: **background**; the training-side answers to our gap.

**Guan, Dodge, Wadden, Huang, Peng 2023, "Language Models Hallucinate, but May Excel at Fact Verification"**, NAACL 2024, arXiv 2310.14564, https://arxiv.org/abs/2310.14564. ABSTRACT. GPT-3.5 gives factual output less than 25% of the time; FLAN-T5-11B is the worst generator and the best verifier. Relation: **supports** (verification and generation skill dissociate).

**Zhang, Press, Merrill, Liu, Smith 2023, "How Language Model Hallucinations Can Snowball"**, ICML 2024, arXiv 2305.13534, https://arxiv.org/abs/2305.13534. SNIPPET. ChatGPT, GPT-4 and LLaMA2-70B-chat recognise 67%, 87% and 94% of their own wrong claims when asked separately. Relation: **supports** (the model can reject what it generated).

**Balepur, Ravichander, Rudinger 2024, "Artifacts or Abduction"**, ACL 2024, arXiv 2402.12483, https://arxiv.org/abs/2402.12483. ABSTRACT. With the question hidden, choices-only prompts beat the majority baseline in 11 of 12 cases, by up to 0.33. Relation: **contradicts** naive recognition scores; our options-only control is this test.

**Wang, Ma, Hu, Weber-Genzel, Röttger, Kreuter, Hovy, Plank 2024, "My Answer is C"**, Findings ACL 2024, arXiv 2402.14499, https://arxiv.org/abs/2402.14499. ABSTRACT. First-token probabilities and the text answer mismatch in over 60% of cases for instruction-tuned models. Relation: **background** for how the choice is read (our Step 1 letter mass is high, so less of a worry for us).

**Li, Li, Xiang, Liu, Deng, Garcia 2024, "Can multiple-choice questions really be useful in detecting the abilities of LLMs?"**, LREC-COLING 2024, arXiv 2403.17752, https://arxiv.org/abs/2403.17752. ABSTRACT. Nine models: answers to the same question in multiple-choice and long-form show "relatively low correlation"; order sensitivity. **Nananukul & Kejriwal 2026**, arXiv 2611.00460, https://arxiv.org/abs/2611.00460, ABSTRACT (medicine): withholding the options drops mean accuracy from 82.3% to 50.9% over 14 models; the strongest models rebuild one question in four from the options alone. **Lee & Son 2026, 100 options**, arXiv 2604.14634, https://arxiv.org/abs/2604.14634, ABSTRACT: high scores with few options weaken at 100 options; candidate ranking is the bottleneck. Relation: **background / contradicts** easy readings of a 4-option recognition score. SNIPPET only (same theme): ReVeL arXiv 2511.17405; cross-format robustness arXiv 2606.11643; arXiv 2403.07872.

### 1.5 Popularity, frequency and the long tail

**Kandpal, Deng, Roberts, Wallace, Raffel 2023, "Large Language Models Struggle to Learn Long-Tail Knowledge"**, ICML 2023, arXiv 2211.08411, https://arxiv.org/abs/2211.08411. ABSTRACT. QA accuracy follows the number of pre-training documents that mention the question's and answer's entities together, correlationally and causally; models would need to grow by "many orders of magnitude" for the tail. Relation: **background**; it measures stated answers only.

**Mallen, Asai, Zhong, Das, Khashabi, Hajishirzi 2023, PopQA**, ACL 2023, arXiv 2212.10511, https://arxiv.org/abs/2212.10511. FULL TEXT.
- 14,282 questions, 16 relations: occupation, place of birth, genre, father, country, producer, director, capital of, screenwriter, composer, color, religion, sport, **author**, mother, capital. Popularity = Wikipedia monthly page views.
- Their numbers: on the 4,000 least popular questions GPT-Neo 6B 15%, GPT-Neo 20B 16%, davinci-003 19% (Section 4.2). Scale helps mainly above log10(popularity) 4 (Figure 5). Country, sport and color are guessable from the surface; **occupation, author and director show a strong popularity effect with low accuracy**.
- Relation to us: **dataset we could use**. For our claim use the name-valued relations (author, director, producer, screenwriter, composer, father, mother) and report the guessable ones apart. Single answers; "author" means authors of books and other works.

**Sun, Xu, Zha, Liu, Dong 2023, Head-to-Tail**, NAACL 2024, arXiv 2308.10168, https://arxiv.org/abs/2308.10168. FULL TEXT. 18,171 questions, domains Movie (IMDb), Book (Goodreads), **Academics (MAG, DBLP: articles, conferences, journals, scholars)**, Open (DBpedia); head, torso, tail by thirds of cumulative popularity. Their numbers: GPT-4 accuracy 40.3% head, 33.4% torso, 19.0% tail (Table 4); **Academics is the hardest domain, GPT-4 about 10% overall and 16% on head**. No multiple choice. Relation: **dataset we could use** and **supports** that scholarly facts are the tail of the tail.

**Badhe, Shah, Kathrotia 2026, "Long-Tail Knowledge in Large Language Models: Taxonomy, Mechanisms, Interventions and Implications"**, arXiv 2602.16201, https://arxiv.org/abs/2602.16201. FULL TEXT (first 100k of 154k). A synthesis, not a systematic review. It names two inference-time loss mechanisms: decoding cuts off the low-probability tokens where rare right answers sit, and rare facts have weak "keys". In the part read it cites no recognition-against-generation work and no steering. Relation: **background**; weak on our question.

**Merullo, Smith, Wiegreffe, Elazar 2025, "On Linear Representations and Pretraining Data Frequency in Language Models"**, ICLR 2025, arXiv 2504.12459, https://arxiv.org/abs/2504.12459. ABSTRACT. A linear representation of a relation forms "consistently (but not exclusively)" when subject and object co-occur at least 1k times (OLMo-7B) or 2k times (GPT-J). Relation: **contradicts** the hope that rare facts are linearly readable: our low-citation papers are far below such counts.

**Yuksekgonul et al. 2023, "Attention Satisfies"**, ICLR 2024, arXiv 2309.15098, https://arxiv.org/abs/2309.15098, ABSTRACT: attention to the constraint tokens tracks factual accuracy (Llama-2 7B-70B). **Zhang et al. 2025, "The Law of Knowledge Overshadowing"**, arXiv 2502.16143, https://arxiv.org/abs/2502.16143, ABSTRACT: hallucination rises with the log of knowledge popularity, length and model size; a contrastive decoding (CoDa) gains 27.9% on their Overshadow set. **Chang et al. 2024**, NeurIPS 2024, arXiv 2406.11813, https://arxiv.org/abs/2406.11813, ABSTRACT: each exposure raises a fact's probability a little, then power-law forgetting. **Yuan et al. 2024, FACT-BENCH**, arXiv 2404.16164, https://arxiv.org/abs/2404.16164, ABSTRACT: 31 models, 20 domains; instruction tuning hurts recall. **Zong et al. 2024, ComparisonQA**, Findings ACL 2025, arXiv 2412.20251, https://arxiv.org/abs/2412.20251, ABSTRACT: 283K questions pairing a high- and a low-frequency entity. **Bajpai, Masud, Chakraborty 2024, "Information Anxiety"**, arXiv 2411.10813, https://arxiv.org/abs/2411.10813, ABSTRACT: on popular questions internal states converge early on the answer. **Giordano & Razniewski 2026, BeQu**, arXiv 2605.26937, https://arxiv.org/abs/2605.26937, ABSTRACT: judge what a model volunteers about 10,000 entities. All **background**.

### 1.6 Reversal curse and direction

**Berglund et al. 2023, "The Reversal Curse"**, arXiv 2309.12288, https://arxiv.org/abs/2309.12288. ABSTRACT. GPT-4: 79% forward, 33% reverse on celebrity parents. **Lin et al. 2024, "Delving into the Reversal Curse"**, NeurIPS 2024, arXiv 2410.18808, https://arxiv.org/abs/2410.18808. ABSTRACT: models do generalise to "B is A" when both A and B are in the prompt, as in a multiple-choice question; a recall bias tied to document structure that training hardly removes. **Coda-Forno, Wang, Chaudhry 2026, "The Illusion of Latent Generalization"**, ICLR 2026 workshop, arXiv 2604.04943, https://arxiv.org/abs/2604.04943. ABSTRACT: the two directions of a fact look stored as separate entries. Together with Calderon et al. (reverse is harder in open form, not in multiple choice): direction hurts recall, not recognition. Relation: **supports** "recognised but not recalled" as a direction effect. SNIPPET only: "Is the Reversal Curse a Binding Problem?" arXiv 2504.01928; bilinear representation arXiv 2509.21993; arXiv 2601.02931.

### 1.7 Tip of the tongue and feeling of knowing

- Inside-Out (Section 4.2) and Sok et al. (title, and references to Brown & McNeill 1966, Hart 1965) use the tip-of-the-tongue analogy. Sok et al. make it operational: a partial cue (the first token) releases the answer.
- **Fu et al. 2026, "Feeling of Knowing in Large Language Models"**, NeurIPS 2026 (arXiv comment), arXiv 2611.04834, https://arxiv.org/abs/2611.04834. ABSTRACT. A trained "FoK channel" that judges whether the model can answer, kept in step with knowledge updates. A method for calibration, not a measurement of recall failure. **Background**.
- **Cardenas Piepereit 2026, "Before the Word: Name Information in Description-Derived States of Small Language Models, With and Without Naming Failure"**, arXiv 2611.19609, https://arxiv.org/abs/2611.19609. ABSTRACT. Qwen2-0.5B, SmolLM2-1.7B, Phi-3-mini, 200 items: name information is in the state built from a description in all nine model-by-description settings (similarity and patching; Patchscopes near chance); results on items where naming fails are mixed. **Supports** weakly (tiny models, single author, 200 items).

### 1.8 Values read from hidden states outside the usual NLP benchmarks

**Buckmann, Nguyen, Hill 2025, "Revealing economic facts: LLMs know more than they say"**, Bank of England Staff Working Paper 1150, arXiv 2505.08662, https://arxiv.org/abs/2505.08662. FULL TEXT.
- Setting: Llama 3.2 1B, Phi-3-Mini, Llama 3 8B and 70B; US counties (3,142), German and UK districts, EU regions, 1,986 US listed firms; 7-13 variables each.
- Probe: ridge regression on the last prompt token (layer 25 of 32 for the 8B model), grouped 5-fold cross-validation, Spearman correlation against the text answer to "The {variable} in {region} in {year} was".
- Their numbers: county mortgage delinquency 0.70 probe against 0.41 text; establishments per 100k 0.69 against 0.03; unemployment 0.63 against 0.65. The probe wins by about 16 points on average for the 8B and 70B models; text wins on common variables (population). A reasoning model (QwQ-32B) does not close the gap.
- Controls: as extracted, no untrained-model baseline, no names-only probe, no few-shot text baseline with the same labels. The probe is supervised, so part of its edge may come from the labels (the Zhong, Friedman, Chen 2021 critique below). No split by entity size.
- Relation to us: **supports** in a numeric domain: the gap is largest for rarely stated variables. It is not recall of a name.

**Yuchi, Du, Eisner 2026, "LLMs Know More About Numbers than They Can Say"**, EACL 2026, arXiv 2602.07812, https://arxiv.org/abs/2602.07812. ABSTRACT. A linear probe ranks pairs of numerals with over 90% accuracy where the model, asked, gets 50-70%. **Gurnee & Tegmark 2023, "Language Models Represent Space and Time"**, arXiv 2310.02207, https://arxiv.org/abs/2310.02207. ABSTRACT: linear representations of place and date in Llama-2. **Attia & Chudziak 2026, "Knowing Which, Not How Much"**, PACLIC 40, arXiv 2611.21878, https://arxiv.org/abs/2611.21878. ABSTRACT (political science): models order four party positions at more than twice the best fixed-answer baseline but place a single party worse than that baseline. **Zyskind 2026, "Language Models Make New Research Sound Old"**, arXiv 2611.23546, https://arxiv.org/abs/2611.23546. ABSTRACT: asked directly a frontier model judges 98% of 40 new research questions unstudied but says so in 8% of ordinary answers. Relation: **background**: the gap between a comparative or direct judgement and the free answer shows up in other fields; none is name recall.

### 1.9 List-valued answers and the author relation

**Yan & Jia 2025, "Promote, Suppress, Iterate: How Language Models Answer One-to-Many Factual Queries"**, EMNLP 2025, arXiv 2502.20475, https://arxiv.org/abs/2502.20475. ABSTRACT; SNIPPET for the setting (Llama-3-8B-Instruct, Mistral-7B-Instruct; country-cities, artist-songs, actor-movies). The model first promotes all answers, then suppresses those already written. Relation: **background** and the only mechanism paper on list answers: after the first name is written its mass is pushed down and the others rise, so branching at each name start is the list analogue of the first-token step.

**Kulkarni & Mahesh 2026, ListQA**, NeurIPS 2026 poster, https://neurips.cc/virtual/2026/poster/139142. ABSTRACT. 9,045 questions with lists of 3-10 elements; 34 models; the best model without thinking is below 37% F1; giving the source page "lifts scores dramatically", read as: models can organise the facts but cannot retrieve them from memory. **Satriani et al. 2025, RelationalFactQA**, arXiv 2505.21409, https://arxiv.org/abs/2505.21409. ABSTRACT: at most 25% factual accuracy on table-valued answers. Relation: **dataset we could use** (ListQA) for a list-valued second testbed; neither measures recognition against recall.

**Chen, Quan, Lin, Tang 2026, "Where Fake Citations Are Made"**, arXiv 2604.18880, https://arxiv.org/abs/2604.18880. ABSTRACT. 9 models, 108,000 generated references: the **author field fails most in all models and settings**; citation style has no effect; probes do not transfer across fields; neuron suppression in Qwen2.5-32B-Instruct helps. Relation: **background** on paper authors; the task is topic -> references.

### 1.10 Sceptical and negative results

| Paper | Read | What it says the gap can be | The control |
|---|---|---|---|
| **Zhong, Friedman, Chen 2021, "Factual Probing Is [MASK]: Learning vs. Learning to Recall"**, NAACL 2021, arXiv 2104.05240, https://arxiv.org/abs/2104.05240 | ABSTRACT + SNIPPET | A trained prompt or probe learns the fact distribution from its training data, so its score is not a lower bound on what the model knows | The same probe on a model with random embeddings or all-random weights |
| **Cao et al. 2021, "Knowledgeable or Educated Guess?"**, ACL 2021, arXiv 2106.09231, https://arxiv.org/abs/2106.09231 | ABSTRACT | Good cloze scores came from biased prompts that fit dataset artifacts; context helps through answer-type guidance and answer leakage | Prompt-only predictions; answer-type analysis |
| **Poerner, Waltinger, Schütze 2019, E-BERT**, arXiv 1911.03681, https://arxiv.org/abs/1911.03681 | ABSTRACT | The model reads the surface form of names (an Italian-sounding name "speaks Italian") | Remove name-guessable facts |
| **Petroni et al. 2019, LAMA**, EMNLP 2019, arXiv 1909.01066, https://arxiv.org/abs/1909.01066; **Jiang et al. 2019, LPAQA**, TACL 2020, arXiv 1911.12543, https://arxiv.org/abs/1911.12543 | ABSTRACT | (The start of the line.) One prompt is a lower bound: better prompts lift LAMA from 31.1% to 39.6% | - |
| **Balepur et al. 2024** (1.4) | ABSTRACT | Multiple choice can be passed without the question | Choices-only prompt |
| **Yona et al. 2024, Keep Guessing** (1.3) | ABSTRACT | "A right answer is among k samples" can be guessing over a small answer set | Question-blind list of frequent answers |
| **Levinstein & Herrmann 2023, "Still No Lie Detector for Language Models"**, arXiv 2307.00175, https://arxiv.org/abs/2307.00175 | ABSTRACT | Truth probes (Azaria & Mitchell; CCS) "fail to generalize in very basic ways" | Negations and other simple shifts |
| **Farquhar et al. 2023, "Challenges with unsupervised LLM knowledge discovery"**, arXiv 2312.10029, https://arxiv.org/abs/2312.10029 | ABSTRACT | Unsupervised probes find the most prominent feature, not knowledge | A proof plus planted distractor features |
| **Orgad et al. 2024** (1.1) | FULL TEXT | The truth signal is task-specific; after subtracting the logit baseline, transfer adds little | Cross-dataset test against a logit baseline |
| **Haller, Ibrahim, Kirichenko, Sagun, Bell 2025, "LLM Knowledge is Brittle"**, arXiv 2510.11905, https://arxiv.org/abs/2510.11905 | ABSTRACT | True/false separability collapses under typos and rewording | Out-of-distribution rewrites, 4 model families, 3 probes |
| **Cheang, Chan, Zhang, Deng 2025, "Do LLMs Really Know What They Don't Know?"**, arXiv 2510.09033, https://arxiv.org/abs/2510.09033 | ABSTRACT | Hidden states show whether the model is recalling something, not whether it is true; association-driven hallucinations look like facts | Split hallucinations by whether they rest on a learned association |
| **Ashuach, Gretz, Katz, Belinkov, Ein-Dor 2026, "Masked by Consensus"**, ACL 2026, arXiv 2604.12373, https://arxiv.org/abs/2604.12373 | ABSTRACT | A probe on another model's states predicts correctness about as well as the model's own, so "privileged" knowledge is mostly shared question difficulty; an own-model edge appears only where models disagree, for factual tasks | Peer-model probes; disagreement subsets |
| **Liu et al. 2023, Cognitive Dissonance** (1.1) | ABSTRACT | Probe-output disagreement has three causes; only one is hidden knowledge | Taxonomy of disagreements |
| **Li et al. 2026, Knowing Is Not Choosing** (1.3) | FULL TEXT | The verification gain depends on the correctness rule and on the relation's prior | Entity masking; several correctness rules |
| **Tao et al.** (1.3) | FULL TEXT | (My note.) Hits@k with a 3-character match can be chance overlap | None in the paper |

SNIPPET only: "Can LLMs Introspect? A Reality Check" (arXiv 2605.26242; a relabelling control drops introspection to chance); arXiv 2506.00823 and arXiv 2602.20273 (the opposite view: truth probes do generalise in several settings).

---

## 2. Answers to the key questions

### 2.1 How is "the model knows it" defined, how large is the gap, and how does it change toward the long tail?

**Takeaway.** There are six working definitions, and they give very different sizes. Only three papers measure the gap by popularity, and none by popularity for a name-valued, list-valued relation on an open model of our size.

**Cited findings**

| Definition of "knows" | Papers | Size of the gap (their claim) | By popularity |
|---|---|---|---|
| A probe ranks the right answer above wrong ones | Inside-Out; Orgad; LUMOS; Buckmann | 40% relative in K (12.5% for Qwen3-32B); 9% of questions known but never sampled in 1,000 | Inside-Out: none. LUMOS: rare facts 84% separable, 54% expressed |
| The fact is completed in a pretraining-like context ("encoded") | Calderon | 26-34% of facts encoded but not recalled; 11-12% with thinking | Encoding gap 5 points, recall gap 21.3 points (Gemini-3-Pro) |
| Verification or multiple choice is right | Davidson; Li GV; Guan; Zhang; Wen | GPT 5.4 NBA: generates 0.50, verifies 0.80-0.88; GPT-4 GV-consistent 76% | Davidson: by coverage tier (prices, scores, lottery), not per fact |
| The answer is in the top-k first tokens | Tao; Sok; Yeom | Gold first token within rank 5 for about 29% of errors and within rank 50 for about 59% (Sok, Table 24, sums of averaged shares); Hits@100 about 87-90% (Tao, loose match) | Tao: tail keeps most of Hits@k (87.1 against 90.5). Sok, Yeom: none |
| The answer is in some of k samples | SliCK; Yang; Gekhman 2026; Li 2026; Hier | 56% of questions have 0 right in 1,000 samples (Inside-Out); coverage 37.7% at 16 samples (Li, Gemma 2 2B) | none |
| A gold cue releases it | Sok | The gold first token fixes 20-50% of errors | none |

- Popularity affects recall much more than encoding in frontier models (Calderon, Section 5.2), [source](https://arxiv.org/abs/2602.14080).
- For open models near our size the encoding share itself is far from 100%: Gemma3-27B fails to encode 23% of Wikipedia facts (Calderon, Section 5.1), [source](https://arxiv.org/abs/2602.14080).
- Name-valued relations (author, director, occupation) show the strongest popularity effect with low accuracy on PopQA (Mallen, Figure 4), [source](https://arxiv.org/abs/2212.10511). Academics is the hardest Head-to-Tail domain, about 10% for GPT-4 (Sun, Table 4), [source](https://arxiv.org/abs/2308.10168).
- Linear readability needs about 1-2k co-occurrences (Merullo), [source](https://arxiv.org/abs/2504.12459).

**Inferences (mine)**
- The gap is not one number. "Recognised" (multiple choice), "ranked first by a probe", "in the top-k tokens" and "in the samples" are nested only loosely. A paper should state which one it uses and report the others on the same items.
- For long-tail facts in a 32B open model two things are true at once: recall drops faster than encoding (so a recall method has room), and a real share is not encoded at all (so the ceiling is well below the recognition rate).

**Gaps**
- No paper reports first-token rank, top-k coverage or candidate-oracle accuracy by entity popularity (Sok and Yeom have no popularity analysis; Tao's has a loose match).
- No paper measures a recognition-recall gap for list-valued answers.
- LUMOS's method for "84% separability" and its definition of "rare" were not read (abstract only).

### 2.2 Which papers include Qwen3-32B, the author relation (P50), or list-valued answers?

**Takeaway.** Qwen3-32B appears in two measurement papers, both on single-answer facts that include P50. No paper combines the three.

**Cited findings**
- Qwen3-32B: Inside-Out Section 4.5 (gap 12.5%, 200 samples), [source](https://arxiv.org/abs/2503.15299); Thinking to Recall (pass@k nearly doubles with reasoning on SimpleQA-Verified), [source](https://arxiv.org/abs/2603.09906).
- Other Qwen3 sizes: Davidson (4B, 14B), [source](https://arxiv.org/abs/2605.27564); Li et al. (Qwen3-8B), [source](https://arxiv.org/abs/2609.33142); Ying et al. (Qwen3-8B), [source](https://arxiv.org/abs/2608.18581); Yang et al. (Qwen3-30B-A3B, NQ only), [source](https://arxiv.org/abs/2605.07153). Sok et al. and Yeom et al. use Qwen-2.5 and Qwen3.5, not Qwen3, [source](https://arxiv.org/abs/2610.23400).
- Author relation: EntityQuestions P50 in Inside-Out and Thinking to Recall; "author" is one of PopQA's 16 relations, [source](https://arxiv.org/abs/2212.10511); Head-to-Tail has an Academics domain from MAG and DBLP, [source](https://arxiv.org/abs/2308.10168); Tao et al. use GoodReads; Chen et al. study the author field of generated citations, [source](https://arxiv.org/abs/2604.18880).
- List-valued answers: Yan & Jia (mechanism), [source](https://arxiv.org/abs/2502.20475); ListQA, [source](https://neurips.cc/virtual/2026/poster/139142); RelationalFactQA, [source](https://arxiv.org/abs/2505.21409). Calderon et al. and Sok et al. state that they use single or short answers.

**Inferences.** EntityQuestions P50 and PopQA "author" ask for the author of a book or other work, usually one name. They are a good second dataset for the general claim, with published Qwen3-32B numbers, but they do not test lists.

**Gaps.** Per-relation P50 numbers for Qwen3-32B are only in figures (Inside-Out Figure 2 gives about 12%, 28%, 60% relative gap for P50 on the three small models, read from labels by the fetch tool; not confirmed).

### 2.3 Which results predict that forced starts work or fail on long-tail facts?

**Takeaway.** The literature predicts that forced starts raise **coverage** (a right candidate exists) and that **selection** is the weak step, more so for name-valued, low-prior facts. It also predicts a ceiling from failures after the first token and from facts that are not encoded.

**Cited findings: for**
- Giving the gold first token fixes 20-50% of errors on 16 models; a random token hurts (Sok, Table 6, Appendix C), [source](https://arxiv.org/abs/2610.23400).
- The model's own top-p first-token candidates contain a start that leads to the right answer for 58-63% of "IN" errors and 23-25% of "NOT-IN" errors (Sok, Table 1), [source](https://arxiv.org/abs/2610.23400).
- 36 forced starts raise the share of questions with a right candidate from 50.0 (greedy) to 64.2 (Sok, Table 22), [source](https://arxiv.org/abs/2610.23400).
- Sampling does not reach many answers that the model ranks first (Inside-Out: 56% of questions with 0 right in 1,000 samples; 9% known but never sampled), [source](https://arxiv.org/abs/2503.15299).
- The tail keeps most of its top-k hits (Tao, Table 1), [source](https://arxiv.org/abs/2412.20846); the first-token distribution carries the uncertainty on PopQA (Gabriel & Wang), [source](https://arxiv.org/abs/2605.05166).
- Demoted answers return under beam search or sampling (Wen), [source](https://arxiv.org/abs/2606.17609).

**Cited findings: against, or limits**
- Selection by the model's own score keeps only +2.1 of the +14.2 points of coverage; the right continuation beats the model's own wrong start in confidence in 39.9% of cases (Sok, Appendix H), [source](https://arxiv.org/abs/2610.23400).
- Explicit verification (P(True)) adds 4.99 points over likelihood on one small model, -1.61 to +3.40 on others, and only 0.96 points on the six low-prior, name-valued relations; entity masking removes most of the rest (Li, Table 1), [source](https://arxiv.org/abs/2609.33142).
- Only about 20% of "commitment failures" are at the first token; a top-50 cluster-argmax recovers 2-7% of them (Yeom), [source](https://arxiv.org/abs/2605.22007).
- The cue fixes 65.5% of errors when the gold token is at ranks 2-5 but 30.3% beyond rank 1,000, and 41% of errors have the gold first token beyond rank 50 (Sok, Table 24), [source](https://arxiv.org/abs/2610.23400).
- Where base accuracy is about 5% (SimpleQA), even RL on the reward unlocks nothing (Yang, Table 1), [source](https://arxiv.org/abs/2605.07153).
- Verification accepts near misses and both old and new answers (Davidson, Sections 4.3-4.4), [source](https://arxiv.org/abs/2605.27564); multiple choice can be passed from the options alone (Balepur), [source](https://arxiv.org/abs/2402.12483).
- Coverage numbers can be guessing (Yona), [source](https://arxiv.org/abs/2410.15466).

**Inferences (mine)**
- Our tune result has the predicted shape: forced starts beat greedy clearly (116 against 49 true names) but beat equal-budget sampling only within noise (+0.035, CI -0.007 to +0.080). The literature says the place to look is the conversion rate (chosen right / a right candidate exists), not coverage.
- A teammate's median rank 13 for the true first author's first token fits Sok's Table 24 (about 30% of errors at ranks 6-50). With k = 8 the gold start is in the set for well under half of such papers; Sok's table also says that deeper ranks convert worse even with the gold token.
- For a list of names the first token decides only the first name. Yan & Jia's promote-then-suppress result and Yeom's "divergence after the first token" both point to branching again at each name start.
- Sok et al. say selection "will likely need evidence from outside the model". Our multiple-choice selector is the direct test of that sentence. Li et al.'s result (0.96 points on low-prior relations) predicts a small gain. If our selector does add on long-tail names, that is a finding against both papers' expectation; if not, it confirms them.

**Gaps**
- Nobody has tested a multiple-choice selector over forced-start candidates; Sok uses log-probability and entropy, Li uses P(True) over samples.
- Nobody reports any of this by popularity bin.

### 2.4 Which sceptical papers say the gap is an artifact, and by what control?

**Takeaway.** Four kinds of artifact are documented: a trained probe learns the answer distribution; multiple choice is passed without the fact; coverage is guessing; the hidden-state signal is shared difficulty or surface form. Each has a cheap control. The table in 1.10 lists paper, claim and control.

**Cited findings (the controls that apply to us)**
- Random-weights or random-embedding model under the same probe (Zhong, Friedman, Chen), [source](https://arxiv.org/abs/2104.05240).
- Choices-only prompt (Balepur), [source](https://arxiv.org/abs/2402.12483); entity masking in the verifier (Li), [source](https://arxiv.org/abs/2609.33142); harder distractors and more options (Davidson; Lee & Son), [source](https://arxiv.org/abs/2604.14634).
- Question-blind frequent-answer baseline for coverage (Yona), [source](https://arxiv.org/abs/2410.15466).
- Peer-model probe (Ashuach), [source](https://arxiv.org/abs/2604.12373); name-surface filter (Poerner), [source](https://arxiv.org/abs/1911.03681); rewording and typos (Haller), [source](https://arxiv.org/abs/2510.11905).
- Several correctness rules on the same outputs (Li: 1.29 against 4.99 points), [source](https://arxiv.org/abs/2609.33142).

**Inferences.** Our existing controls map onto these: the options-only run is Balepur's control; the pure-guesser rates per group are a chance correction; the random-direction null is the steering analogue. Missing for forced starts: a question-blind candidate baseline (the k most common first-name tokens, forced on every paper) and a title-masked selector.

**Gaps.** I found no paper that re-runs Inside-Out's probe with a random-model or peer-model control. Whether Inside-Out's Appendix A.6 has an equivalent was not read (cut off).

---

## 3. Ten papers we must read in full

1. **Sok et al. 2026**, arXiv 2610.23400. First-token cueing; the oracle over the model's own first-token candidates; gold-free search (Appendix H); rank table (Appendix I). The closest paper to forced starts.
2. **Li et al. 2026**, arXiv 2609.33142. Coverage, ranking, selection split; what explicit verification adds; the 0.96 points on low-prior relations. Read the second half (not read here).
3. **Gekhman et al. 2025, Inside-Out**, arXiv 2503.15299. Section 4.5 (Qwen3-32B), Figure 2 (P50), Appendix A.4-A.6 (probe controls; not read here).
4. **Calderon et al. 2026**, arXiv 2602.14080. The encoding-recall design by popularity; Gemma3 scaling; the multiple-choice variants. Read Appendix B-D (not read here).
5. **Gekhman et al. 2026, Thinking to Recall**, arXiv 2603.09906. The thinking baseline on Qwen3-32B and P50; read the per-model figures.
6. **Yeom et al. 2026**, arXiv 2605.22007. First-token failures against later divergences; why the wrong token wins as models grow.
7. **Davidson, Surina, Gulcehre 2026**, arXiv 2605.27564. Verification before generation by exposure; the chance correction; affirmation bias. Read Figure 4.1 and Appendix B (not read here).
8. **Yang et al. 2026**, arXiv 2605.07153. Accessibility by 128 samples; PopQA numbers; why nothing moves on SimpleQA.
9. **Ye et al. 2026, LUMOS**, arXiv 2610.02902. Encoding against expression by training frequency on an open corpus (abstract only so far).
10. **Tao et al. 2024/26**, arXiv 2412.20846. Hits@k by head, torso, tail on the Head-to-Tail data; the re-decoding from a filtered first token. Read with its matching rule in mind.

Next in line: Mallen et al. (PopQA appendix, per-relation figures), Yan & Jia (list answers), Ashuach et al. (probe controls), Wang & Zhou (CoT-decoding, full procedure).

---

## 4. Threats to our novelty

| Threat | What they already have | What is left for us |
|---|---|---|
| **Sok et al. 2026** (16 Oct 2026) | The claim "many errors are first-token recall failures"; forcing first tokens and continuing greedily; an oracle over the model's own candidates; a gold-free search with the model's score as selector (+2.1, like beam search); the tip-of-the-tongue framing | A selector that works (they say the model's own confidence is not enough); long-tail and popularity analysis (none there); list answers; Qwen3-32B; held-out test with equal-budget sampling as the baseline |
| **Wang & Zhou 2024, CoT-decoding** | Branch on the top-k first tokens, continue greedily, select by confidence | Application to recall; the selector; nothing else. "Forced starts" cannot be called a new decoding operation |
| **Li et al. 2026** | Sample, then select by the model's own verification; coverage and conversion as the two numbers; a negative result for low-prior, name-valued relations | Multiple choice over the whole set instead of P(True) per item; forced starts instead of samples as the source; long tail |
| **Tao et al. 2024/26** | "The answer is in the top-k tokens" by head, torso, tail; re-decoding from another first token | A sound matching rule and intervals; a selector |
| **Yeom et al. 2026** | "The model has the answer at the commitment step"; concept-aware decoding named as future work | They do not build the method |
| **Calderon et al.; Gekhman et al. 2026; Yang et al.** | The framing "recall, not storage, is the bottleneck"; thinking and RL as remedies; Qwen3-32B and P50 covered for thinking | A frozen, no-thinking, no-training method; the comparison with thinking ON is required |
| **Inside-Out; Orgad** | Re-ranking the model's samples by a probe (+12% relative; 30-40 points in sub-groups) | A selector without labels |
| **Wen et al. 2026** | "Recognition-only errors" and their recovery by search, in pruned models | Unpruned models; long tail |

The phenomenon itself ("recognises but cannot recall", also by popularity) is no longer new. What I did not find anywhere: (1) top-k coverage and conversion **by popularity bin**; (2) the gap for **list-valued** answers; (3) a **multiple-choice selector over forced-start candidates**; (4) a held-out test where forced starts are compared with **equal-budget ordinary sampling**.

---

## 5. Ideas this literature suggests (my inference, not a decision)

Each is stated for any fact (subject, relation, answer); authorship is the testbed.

1. **Report coverage and conversion apart**, as Sok (Table 1) and Li do: the share of questions where a right candidate exists, and the share of those where the selector picks it. Split questions into "gold first token among the forced starts" and "not". Our +0.035 over sampling may hide a coverage gain that the selector loses.
2. **Add a question-blind baseline** (Yona): force the k first tokens that are most common over all questions of the relation. If it gives similar coverage, the gain is guessing.
3. **Mask the subject in the selector** (Li; Balepur): run the multiple-choice step with the subject hidden. What remains is prior, not recognition. For a list answer also test single-name swaps as distractors (Davidson: near misses are accepted).
4. **Branch again after the first token.** Yeom: most failures diverge later. Yan & Jia: in a list, each item start is a new retrieval. So: forced starts at each answer-item start, with a small k, and the selector over the union.
5. **A fixed, model-independent candidate set.** Sok's 36 first characters give a right candidate for 64.2% against 50.0% greedy. For any name-valued answer: force the best token for each first letter. This removes the dependence on the gold token's rank (median 13 in our lens study).
6. **Spend the budget where the first token is uncertain** (Gabriel & Wang; Sok): use first-token entropy to decide k per question.
7. **Fill the popularity gap in the literature.** Rank of the gold first token, coverage at k, and conversion, each by popularity bin, on PopQA's name-valued relations and on our citation bins. No paper has this table.
8. **Second dataset choice.** EntityQuestions P50 (Qwen3-32B reference numbers in Inside-Out and Thinking to Recall) and PopQA "author", "director", "screenwriter", "composer", "producer" (name-valued, strong popularity effect). Report PopQA's guessable relations (country, sport, color) apart. ListQA if a list-valued second testbed is wanted.
9. **Baselines the reviewers will know by name:** thinking ON (Calderon; Gekhman 2026), equal-budget sampling with the same selector (Li), beam search and self-consistency (Sok, Table 22).
10. **State the ceiling.** With Calderon's Gemma3-27B number (23% not encoded on Wikipedia facts) and Yang's SimpleQA null, say that for the rarest facts part of the recognition signal is not stored knowledge, and show our own estimate (the pure-guesser rates, the options-only control).

---

## 6. Searches run

Queries (web search unless noted), in order:
1. LLM "hidden knowledge" factual "never generated" probe latent knowledge recall gap 2026 arXiv
2. "Inside-Out: Hidden Factual Knowledge in LLMs" cited by 2026 knows but cannot recall parametric knowledge
3. multiple-choice versus open-ended gap LLM factual knowledge recognition recall "long-tail" entities
4. correct answer in top-k first token but not greedy factual QA LLM branching first token decoding
5. "tip of the tongue" large language models factual recall partial knowledge feeling of knowing
6. LLM hallucinates despite knowing the correct answer "knowledge" detection benchmark Simhi Belinkov "HK+"
7. language models fact verification better than generation "generation" "verification" asymmetry hallucinate but verify arXiv
8. Guan "Language Models Hallucinate, but May Excel at Fact Verification" NAACL 2024 arXiv
9. probing classifiers factual knowledge sceptical "learning to recall" OR "probe learns" hidden knowledge artifact control LLM truthfulness probes fail generalize
10. reversal curse 2025 2026 pretraining facts recognition multiple choice reverse direction entity frequency popularity arXiv
11. linear representations pretraining data frequency language models factual relations threshold Merullo
12. "Factual Probing Is [MASK]: Learning vs. Learning to Recall" arXiv control random model probe
13. "Chain-of-Thought Reasoning Without Prompting" top-k first token branching greedy continue CoT-decoding arXiv
14. "encoded" "not recalled" OR "recall failure" parametric knowledge LLM 2026 arXiv follow-up "Empty Shelves or Lost Keys"
15. LLM probing hidden states knowledge entity popularity long-tail probe accuracy rare entities "knows more than it says" 2025 2026
16. one-to-many factual queries language models list answers recall all answers mechanism "Promote, Suppress, Iterate"
17. open-ended versus multiple-choice LLM accuracy gap same questions "open-style" recognition cueing benchmark arXiv 2024 2025
18. Qwen3-32B factual recall hidden knowledge probe EntityQuestions P50 author 2026
19. "still no lie detector" OR "challenges with unsupervised LLM knowledge discovery" latent knowledge probes critique
20. pass@k factual QA sampling correct answer appears in samples not greedy "oracle" selection verifier LLM knowledge "best-of-n" closed-book
21. hidden states linear probe numeric facts LLM "text output" worse than probe medicine OR chemistry OR geography OR finance latent knowledge regression
22. Gekhman "Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations" SliCK HighlyKnown MaybeKnown WeaklyKnown sampling definition
23. "How Language Model Hallucinations Can Snowball" model recognizes own mistakes percent; "cognitive dissonance" language model outputs disagree internal representations truthfulness arXiv
24. "Illusion of Latent Generalization" bidirectionality reversal curse ICLR 2026 arXiv
25. Azaria Mitchell "internal state of an LLM knows when it's lying"; Levinstein Herrmann "Still no lie detector for language models" arXiv ids
26. first answer token top-k candidates enumerate continue greedily select self-verification closed-book factual QA frozen LLM 2026 arXiv (extended mode)
27. LLM recall of list-valued answers incomplete set recall multi-answer questions parametric knowledge "long-tail" QAMPARI closed-book
28. "feeling of knowing" OR "metacognition" LLM knows it knows answer but cannot retrieve recall arXiv 2025 2026 entity recognition without recall
29. LLM embeddings hidden states probe firm OR geographic OR clinical facts "outperform" model's own text answers linear probe knowledge economics working paper
30. hidden knowledge gap artifact sceptical "probe" supervised labels leakage LLM "knows more than it says" critique control baseline 2026
31. recognition without recall LLM multiple-choice distractor difficulty inflates knowledge estimates random distractors hard distractors factual long-tail

Citation lists (Semantic Scholar public API, by arXiv id only): papers citing 2503.15299 (71 returned) and 2602.14080 (18 returned); references of 2610.23400 (39 returned). Papers citing 2412.20846: first call refused (HTTP 429), second call returned one unrelated paper.

**Looked for, not found**
- A paper that reports first-token rank, top-k coverage or forced-start oracle accuracy **by entity popularity**.
- A paper that measures recognition against recall for **list-valued** answers, or forced starts for lists.
- A paper that selects among forced-start candidates with a **multiple-choice question**.
- A paper with **Qwen3-32B + author relation + list answers** together, or any paper on recall of **paper authors** by an open model with hidden-state or top-k analysis beyond the ones in the earlier reports.
- A paper that repeats Inside-Out's probe result with a random-model or peer-model control.
- A recognition-recall study in medicine, chemistry or finance with name-valued answers (found only numeric values, ontology identifiers and multiple-choice-removal studies).
- A direct test of whether random against hard distractors inflates long-tail recognition (found only Davidson's remark and the 100-option study on another task).
- The venue of Thinking to Recall and of Zhang et al. 2502.16143.

## 7. Not re-fetched in this session (named in the earlier reports; still relevant here)

Agrawal et al. 2305.18248; Niimi 2511.08877; Kalai et al. 2509.04664; Lindsey et al. 2025 (Anthropic); Kadavath et al. 2207.05221; Dhuliawala et al. 2309.11495 (CoVe, list questions); Ferrando et al. 2411.14257; Obeso et al. 2509.03531; Allen-Zhu & Li 2309.14316 and 2309.14402; Golovneva et al. 2403.13799; Kitouni et al. 2406.05183; Grosse et al. 2308.03296; Kang & Choi 2310.08256; Hernandez et al. 2308.09124; Cywiński et al. 2510.01070; Casademunt et al. 2026; Zhong et al. "Dreaming Up Authors". Their details in the earlier reports were not checked again by me. Also named from memory, not fetched: Hewitt & Liang 2019 (control tasks for probes).
