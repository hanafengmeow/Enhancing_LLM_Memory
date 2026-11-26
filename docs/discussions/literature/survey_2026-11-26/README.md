# Prior work covers each part of our method; the controlled comparison stays open

## Status block

| | |
|---|---|
| Date | 2026-11-26 |
| What this is | Nine research agents' notes, one per topic (files `a_` to `i_` in this folder, about 94,000 words in all), and this synthesis of them. |
| Status | **Archived reference, not decisions.** Nothing here is decided. Section 10 lists the agents' ideas; they are inferences, not recommendations. |
| The question | For a method paper that makes a FROZEN language model (no fine-tuning, no retrieval) recall long-tail facts it recognises but cannot recall: what does the related literature say, which prior work overlaps each part of our method and results, what is still unpublished, which baselines, controls and datasets we need, and which earlier notes of ours must be corrected? |
| Our method, as the notes assume it | The model proposes candidates itself: force each of the top-k distinct first answer tokens and continue greedily ("forced starts"). Then the same model chooses among the distinct candidates by a multiple-choice question. Testbed: paper authorship on Qwen3-32B, answers are lists of names, papers binned by citation count. |
| Our numbers, as the notes quote them (tune set, 566 "known" questions) | 116 true authors named with forced starts + choice; 49 with greedy; 96 with 8 ordinary samples + the same choice. Difference to sampling +0.035 per question, 95% CI -0.007 to +0.080. Pool coverage 153 vs 126 questions at 8 candidates, 238 vs 195 at 32. Steering (CAA and a trained vector, BiPO): gains on tune that did not replicate on the held-out test. |

### Limits (read these before using any line below)

1. **The search budget ran out.** The session had 200 web searches for all nine agents. Searches that ran: a 31, b 22, c 9, d 49, e 7, f 25, g 15, h 18, i 25. Agents c, e and h were cut off early (after 9, 7 and 18 searches; 4, 2 and 9 further searches were refused), and agents b and i lost their last planned searches (3 and 5). So **"not found" in this report means "not found by these searches"**, never "does not exist".
2. **No number was read from a PDF by eye, with few exceptions.** Almost every page was read through a fetch tool that passes the page to a small model and returns a summary. It reads at most the first 100,000 characters per call, so long appendices are often missing. **Every number is "their claim as extracted". Check it against the PDF before it goes into the paper.** Exceptions the notes name: agent i read the CoT-decoding PDF (pages 1-12) and the first page of "Dreaming Up Authors" as raw text; agent c read four papers directly; agent f read four PDFs as extracted text. These should still be checked.
3. **Read levels.** FULL TEXT = the paper's HTML or PDF was fetched (through the tool, see 2). ABSTRACT = only the abstract page. SNIPPET = only a search-result line. When the notes give different read levels for one paper, this report shows the highest one. Sections 2, 6 and 8 are overview tables; where a number there carries no read level, the level is given where the paper is treated in sections 1, 4, 5 or 7.
4. **Nobody re-checked the notes.** This synthesis used only the nine notes. It did not open any paper, any run file or the earlier `report_*.md` files. The corrections in section 8 are what the agents wrote.
5. **Not searched at all** (named in the notes): OpenReview (ICLR 2027, NeurIPS 2026, ACL ARR), the ACL Anthology, Google Scholar "cited by" pages, GitHub, theses and blogs. Several "cited by" lists were read by title only.
6. **Pages that could not be read:** the MoSV and REAL PDFs on OpenReview (bot check); most psychology classics (records only); figures (several key numbers, such as Qwen3-32B's pass@k in "Thinking to Recall" and PopQA's per-bin numbers, exist only in figures).
7. **The notes disagree in places.** Each case is marked "Notes disagree" where it is used, and all cases are listed in the appendix at the end.

**Planned searches that did not run** (collected from the notes):

| Agent | Searches that were planned or attempted and did not run |
|---|---|
| b (decoding) | Self-cueing or "tip of the tongue" methods that make their own first-token or first-letter cue. Self-consistency or voting by entity-popularity bin on closed-book QA. Multiple-choice self-selection over top-k first-token candidates (the last check on the novelty question). |
| c (selection) | LM-KBC list-valued object prediction. Reverse question generation for hallucination detection. Failures of probe generalisation 2025-2026. Multiple-choice recognition used to recover open recall (2026). Also not searched: OpenReview 2024-2027, the ACL Anthology, the "cited by" pages of 2410.02707, 2304.13734, 2302.09664, 2309.11495, 2311.00059, LM-KBC 2023-2025 system papers, follow-ups of InterrogateLLM. |
| e (mechanisms) | Recognition vs recall: the same circuit in multiple choice and free generation. Top-k first-token branching for closed-book factual recall. Also not read: the "cited by" pages of ROME, LRE, Patchscopes, "Attention Satisfies"; the second half of the list of papers citing Geva et al. 2023. |
| h (adjacent, human memory) | "Feeling of knowing" in language models. Recognition vs recall gap in language models on the same facts. Human memory effects (testing effect, retrieval-induced forgetting, part-list cueing) tested in language models. Memory-inspired prompting and self-cueing. Whether larger or reasoning models close the long-tail gap (2026). Test-time training for closed-book QA without retrieval. Papers arguing against retrieval. How many exposures a fact needs. TREC tip-of-the-tongue track. A second search for "generate-recognise + language model". |
| i (closest work) | P(True) reranking at inference on long-tail questions. Self-verification over beam-search candidates for closed-book entity answers. Turning an open question into a multiple choice with self-generated distractors. The exact title of the authorship paper with its author names (to find a public record). Verbalised top-k guesses followed by self-selection on long-tail entities. |
| a, d, f, g | All planned searches ran. Agent g did not search specifically for WebQuestionsSP multi-answer sets or cast and member-list benchmarks. |

### Four words used throughout, with one example

| Word | Meaning |
|---|---|
| Forced starts | Our proposal step: force each of the k most likely distinct first answer tokens, continue each greedily. |
| Pool | The distinct candidate answers one question gets (from forced starts, from samples, or from beams). |
| Coverage | The share of questions whose pool holds a correct answer. An "oracle" picks it whenever it is there. |
| Conversion | The share of those questions where the selector really picks the correct candidate. Accuracy = coverage x conversion. |

Example with our tune numbers: with 8 forced starts, a true author is somewhere in the pool for 153 of the 566 questions (coverage); with 8 ordinary samples, for 126. The choice step then has to pick that candidate (conversion). In the end the full method names 116 true authors, greedy decoding 49, and 8 samples with the same choice 96.

### Short answer

Every part of our method is already published as a part. The diagnosis ("the gold first token is in the top-k, and the model completes a correct start") and first-token branching on facts are in Sok et al. (arXiv 2610.23400, 16 October 2026). The branching operation itself is CoT-decoding (2402.10200). The multiple-choice selector over the model's own candidates is "Sample and Select" (2312.09300), and two papers tested the same idea with mostly negative results (2404.04298, 2609.33142). The framings "recall, not storage, is the bottleneck" and "steering reads the signal but does not correct the answer" each have several 2026 papers. What these searches did **not** find: a multiple-choice selector over forced first-token candidates; an equal-budget comparison of forced starts with sampling on facts; any of this by popularity bin, for list-valued answers, or on a population first screened as "recognised but not recalled". The literature also predicts our weak point: coverage rises, selection is the hard step, and a right first token leaves many answers wrong. The most cited required baselines are thinking mode on the same weights, beam search, sampling at equal budget with the same selector, and likelihood selectors on the same pool. One correction matters at once: "Dreaming Up Authors" is now arXiv 2611.23530 (EMNLP 2026), according to note g.

---

## 1. The five things that change our paper

### 1.1 Sok et al. already published the diagnosis, the branching and a gold-free pipeline

**Paper.** Sok, Yeom, Park, Park, Lee, Kim, "On the Tip of the Tongue: First-Token Cueing as a Behavioral Probe of Recall Failures in LLMs", arXiv [2610.23400](https://arxiv.org/abs/2610.23400), 16 October 2026, preprint, no venue. Read level: FULL TEXT (both halves of the HTML, through the fetch tool; note d read only the first 100,000 characters). Eight of the nine notes discuss it (all but g); seven put it first on their reading list, and one second.

**What they did.** 16 instruction-tuned open models (Gemma-3 270M to 27B, Qwen-2.5 0.5B to 72B, Llama-3.x up to 70B; no Qwen3). TriviaQA, NQ-Open, WebQuestions, MKQA in 7 languages. Short single answers. (a) They prefill the **gold** answer's first token and continue greedily. (b) They prefill every first token inside the model's own top-p 0.95 set, continue each greedily, and let the gold answer pick (an oracle). (c) A crossed-cue control: a correct and a wrong start with the same prior probability. (d) Appendix H, without the gold answer: for each of 36 first characters (A-Z, 0-9) force the most likely token, continue greedily, and let the model's own log-probability pick one.

**Their numbers (their claim, as extracted).**

| What | Number |
|---|---|
| Errors fixed by the gold first token (answers of 2+ tokens, Table 6) | 21.6-48.6% across models; most models 40-50%; Qwen-2.5-32B 42.9% of 4,913 errors, while 6.2% of correct answers break |
| Rank of the gold first token among errors, mean of 16 models (Table 24) | rank 1: 7.4%; ranks 2-5: 21.6%; ranks 6-50: 30.0%; ranks 51-1,000: 27.4%; above 1,000: 13.6% |
| Errors fixed by the cue, by rank | 65.5% at ranks 2-5; 50.7% at 6-50; 37.5% at 51-1,000; 30.3% above 1,000 |
| Oracle over the model's own top-p starts (Table 1, Llama-3.1 8B) | the gold start is in the set for 43% of errors; the oracle fixes 63.0% of those and 24.8% of the others |
| Crossed cue (Table 2) | the correct start is continued with more confidence in 60.0-66.7% of pairs (chance 50%) |
| Gold-free search (Appendix H, Llama-3.1 8B, 13,635 questions, strict exact match) | greedy 50.0; 36 starts picked by total log-probability 52.2; picked by continuation log-probability 45.7; beam search width 8: 53.0; self-consistency with 16 samples: 51.6; any of the 36 correct (oracle) 64.2; gold first token 64.9 |
| The model prefers its own wrong start | the correct continuation is more confident than the model's own wrong start in only 39.9% of cases (but more confident than the median other start in 82.7%) |
| Controls | a random first token lowers accuracy by 22.7 points on average; a plausible wrong one by 7-15 points; a generic answer prefix changes accuracy by +0.8, +0.7, -0.7 points |

Their conclusion: choosing among starts "will need evidence from outside the model, such as retrieval". They call cueing a diagnostic, not a method.

**What it means for us.** The first-token diagnosis is theirs. On author lists by citation bin it is a replication in a new setting, not a finding (note i). Branching on first tokens for facts cannot be called a new operation. Their Appendix H has the same pipeline shape as ours, with a likelihood selector, and it gained about 2 points, less than beam search. A reviewer will read our method as "their Appendix H with a multiple-choice selector" (note f). Our selector is the direct test of their closing sentence: if recognition picks better than likelihood on the same pool, that answers their open question from inside the model; if not, their conclusion stands for us too (notes a, b, c, h, i). Whether to cite it as prior or concurrent work is the owner's call (note i: by the commit history it saw, our start-forcing code is from November 2026).

### 1.2 The selector half is published, and it was tested with mostly negative results

**Papers.**

| Paper | What it did | Numbers (their claim) |
|---|---|---|
| Ren et al. 2023, "Self-Evaluation Improves Selective Generation in LLMs" ("Sample and Select"), arXiv [2312.09300](https://arxiv.org/abs/2312.09300). FULL TEXT. | Sample 4 answers, remove duplicates, show them as lettered options, read the letter probabilities. Optional "none of the above". Optional average over option orders. PaLM-2 and GPT-3, TruthfulQA and summaries. | TruthfulQA accuracy: sequence likelihood 48.23, length-normalised 52.75, Sample and Select 58.26, yes/no check per sample 59.12. All 24 orders: 58.87 vs 58.26. Greedy is not reported. |
| Jiang et al., "Self-[In]Correct", arXiv [2404.04298](https://arxiv.org/abs/2404.04298), AAAI 2025 (venue from a search-result line). FULL TEXT. | The same two-phase design as a test: sample candidates at T=0.7, then the model picks one from a numbered list. Baseline: one random candidate. | In 54 of 56 model-task cases, picking is not reliably better than generating. TriviaQA mean difference -0.99 points; LLaMA-2 7B 37.1 to 20.2. With easy distractors in place of the model's own wrong answers, picking wins clearly. |
| Li et al. 2026, "Knowing Is Not Choosing", arXiv [2609.33142](https://arxiv.org/abs/2609.33142), preprint. FULL TEXT. | Splits recall into coverage (a correct candidate is in the pool), ranking, and selection. 16 samples at T=1. Compares likelihood with P(True) per candidate. Gemma 2, Llama-3.1-8B, Qwen3-8B and newer Qwen models. Wikidata questions. | Gemma-2-2B: coverage 17.4% (1 sample) to 37.7% (16 samples), but accuracy only 17.4% to 23.1%. Likelihood plurality 23.11, P(True) plurality 28.10, **greedy 27.54**, pool oracle 37.71. P(True) vs greedy: +0.55 points, interval -2.3 to +3.4. Across the other models the gain of P(True) over likelihood runs from -1.61 to +3.40 points (Qwen3-8B +1.17). |

**What it means for us.** The selector is a reuse, down to the two details we use (duplicates removed, option orders averaged). The idea "recognition is turned into recall" is a published hypothesis with mostly negative evidence, so a positive result of ours must say why it differs. Three reasons a reviewer will raise are in the notes. (1) Our 566 tune questions are the "known" group, which is defined by passing a multiple choice; the selector is tested where it is known to work (note i, its inference from the split definition). (2) Jiang et al. show that recognition against easy distractors is much easier than recognition against the model's own wrong answers; our Step 1 uses other papers' teams, the easy kind (notes c, i). (3) Li et al. show that greedy is a strong baseline: sample-then-select with their best selector only matched it. Li et al. also give the accounting we need: coverage, conversion (accuracy divided by coverage) and accuracy, reported apart.

### 1.3 The proposal step is CoT-decoding; the equal-budget comparison on facts is the open cell, and our current margin does not fill it yet

**Paper.** Wang and Zhou 2024, "Chain-of-Thought Reasoning without Prompting" (CoT-decoding), arXiv [2402.10200](https://arxiv.org/abs/2402.10200), NeurIPS 2024 (venue from search results). FULL TEXT (notes b, c, i; notes a and e read only the abstract).

**What they did.** Take the top-k tokens at the first decoding step (k = 10), continue each greedily, pick the path by an answer-confidence margin (the mean gap between the top two token probabilities over the answer tokens). They compare with sampling, beam search and self-consistency at the same number of paths. Tasks are reasoning tasks; the only fact-like one is "year parity".

**Their numbers.** Mistral-7B on GSM8K: greedy 9.9, beam search (10) 6.7, temperature 0.7 sampling 7.5, self-consistency with 10 paths 12.9, CoT-decoding 25.1. Ranking the 10 paths by the model's log-probability is worse than greedy (37.0 against 44.0). They say sampling fails because "the first token tends to have less diversity" than explicit top-k branching. (Notes disagree on the table numbers; see the appendix.)

**Related numbers on why sampling covers poorly.** Among 10 sampled answers on TriviaQA, 30-50% are duplicates when the answer has 2-4 tokens (Fadeeva et al., arXiv [2512.09538](https://arxiv.org/abs/2512.09538), FULL TEXT). At temperature 2.0 a rank-20 first token still has probability about 1.8e-3, so a group of 8 samples holds it at least once only about 1.4% of the time (Kim and No, arXiv [2605.28295](https://arxiv.org/abs/2605.28295), FULL TEXT; maths and code). Alignment tuning cuts the effective number of next tokens by up to 10 times at early positions (Yang, Li, Holtzman, arXiv [2506.17871](https://arxiv.org/abs/2506.17871), ABSTRACT).

**What it means for us.** No note found an equal-k comparison of forced starts, beam search and sampling for covering the gold answer on closed-book facts. Sok et al. compare unequal budgets (36 starts, beam 8, 16 samples) and give no oracle for beam or samples. So our coverage numbers (153 vs 126 of 566 questions at 8 candidates; 238 vs 195 at 32) are, as far as these searches found, the first of their kind (notes b, i). But two cautions follow. First, our margin after selection over 8 ordinary samples is +0.035 per question with a CI of -0.007 to +0.080; it does not yet separate forced starts from sampling, which is also what Sok et al. found for likelihood selectors (52.2 vs 51.6 vs 53.0) (notes a, b). Second, the missing arms are the ones a reviewer will name: beam search with all beams as the pool, and duplicate-free sampling, because ordinary sampling wastes a third to a half of its budget on duplicates for short answers (note b).

### 1.4 A right first token is not enough: three papers put a ceiling on a first-token method

| Paper | Finding (their claim) | Read level |
|---|---|---|
| Ruscio and Thompson 2026, "On the Tip of the Tongue: Why LLMs Hallucinate Answers They Can Decode", arXiv [2603.13911](https://arxiv.org/abs/2603.13911). PopQA, models up to 14B. | An edit of the hidden state that uses the gold direction restores the gold first token in 82.7-92.5% of failures. The full answer is then correct in only 30.5-38.0%. | FULL TEXT (first 100k) |
| Yeom et al. 2026, "Hallucination as Commitment Failure", arXiv [2605.22007](https://arxiv.org/abs/2605.22007). 18 Qwen and Llama models. | 16-47% of hallucinations are "commitment failures" (the correct concept has probability mass of 0.2 or more at the answer step). Only about 20% of those are first-token failures; about 80% start on a right surface form and go wrong later. Picking the heaviest alias cluster among the top-50 first tokens fixes 1.8-6.7% of first-token failures. | FULL TEXT (first 100k) |
| Sok et al. 2026, arXiv [2610.23400](https://arxiv.org/abs/2610.23400). | 41% of errors have the gold first token beyond rank 50 (27.4% + 13.6%, Table 24). The gold cue fixes 30.3% above rank 1,000 against 65.5% at ranks 2-5. Gains shrink with answer length (+2 to +12 points at 5+ tokens). Short first tokens are weak cues; 20-31% of gold first tokens are one character. | FULL TEXT |

**What it means for us.** The literature predicts a ceiling from failures after the first token and from deep ranks. Notes a and b point out that a teammate's median rank of 13 for the true first author's first token means that with k = 8 the gold start is in the set for well under half of such papers. Note e adds that 76% of our true first tokens are a single initial, and that Sok et al.'s result on short first tokens suggests the token that carries the fact is the first token of the surname. For a list of names, the first token decides only the first name. Note i records one gap that is still ours: none of these papers has list answers, so "the model completes the list after a correct first name" is not covered by them.

### 1.5 Both framings are published: "recall, not storage" (with thinking and RL as remedies) and "readable but not correctable" for steering

**Recall, not storage.**

| Paper | What it shows (their claim) | Read level |
|---|---|---|
| Calderon et al. 2026, "Empty Shelves or Lost Keys?", arXiv [2602.14080](https://arxiv.org/abs/2602.14080), ICML 2026. 13 models (Gemini, GPT, Gemma3; no Qwen), 2,150 Wikipedia facts. | Frontier models "encode" 95-98% of facts but fail to recall 26-34% directly (11-12% with thinking). Gemini-3-Pro, popular vs rare: encoding 99.5% vs 94.5%, recall among encoded facts 84.6% vs 63.3%. Thinking recovers 40-65% of encoded-but-not-recalled facts, and adds 20.1 points on rare vs 11.3 on popular facts. For the open Gemma3 family, facts not encoded fall from 85% (1B) to 23% (27B). | FULL TEXT (first 100k) |
| Gekhman et al. 2026, "Thinking to Recall", arXiv [2603.09906](https://arxiv.org/abs/2603.09906). Gemini-2.5 and **Qwen3-32B**; SimpleQA-Verified and EntityQuestions (including the author relation P50). | Reasoning ON raises pass@k for every model; for Qwen3-32B on SimpleQA-Verified pass@k "nearly doubles" at high k. Numbers per model are only in figures. Even a dummy trace helps (Gemini-2.5-Flash pass@1 0.206 to 0.262). | FULL TEXT |
| Yang et al. 2026, "Beyond Reasoning: RL Unlocks Parametric Knowledge", arXiv [2605.07153](https://arxiv.org/abs/2605.07153). Training with a right/wrong reward. | PopQA greedy: Llama-3.1-8B 23.52 to 31.44, Qwen2.5-7B 16.96 to 22.27. Items whose answer never appears in 128 samples (18% of the data) give 83% of the gain. No gain on SimpleQA (5.43 to 4.74). | FULL TEXT |

**Steering.** Note d found no verified result where a hidden-state intervention on a frozen model raises open-ended recall of long-tail facts above matched random-direction controls on held-out data. At least five 2026 papers report "the signal can be read, but steering along it does not correct the answer": Roy et al. (arXiv [2604.13068](https://arxiv.org/abs/2604.13068), ABSTRACT: fails in 7 of 7 models), Liu (arXiv [2605.05715](https://arxiv.org/abs/2605.05715), FULL TEXT: 29 configurations on MedQA, no positive change survives Holm correction; 10 random directions give +0.3 points), Vankadaru et al. (arXiv [2607.00158](https://arxiv.org/abs/2607.00158), ABSTRACT), Lu et al. (arXiv [2602.14529](https://arxiv.org/abs/2602.14529), FULL TEXT: hallucinated to correct "approaching zero"), SteeringControl (arXiv [2509.13450](https://arxiv.org/abs/2509.13450), FULL TEXT: factual hallucination is the hardest behaviour to steer). On our model, Casademunt et al. (arXiv [2603.05494](https://arxiv.org/abs/2603.05494), FULL TEXT) raise "facts mentioned" on censored topics from 44.9 to 61.8 with steering on Qwen3-32B, but 16-shot prompting reaches 72.3, and no random-vector control is mentioned.

**What it means for us.** The phenomenon and the two framings are not contributions. Thinking ON on Qwen3-32B is a required baseline on our exact weights, and it is the baseline most likely to beat us (note f). A paper whose only message is "steering does not fix factual errors" is no longer new (note d). What stays different in ours, by note d: the existing negative papers are at 8B or below, on popular questions or medical multiple choice; none uses recognition-verified facts, popularity bins, a 32B model, list answers, or 20 random controls on a held-out test; and no steering paper found reports the full path "grid on tune, one setting to test, null on test" for factual recall.

---

## 2. Each part of our method or result against the closest prior work

| Part of our method or result | Closest prior work | What overlaps | What is still different |
|---|---|---|---|
| **The first-token diagnosis** (the gold first token is usually not rank 1 but is in the top-k; given the correct start the model completes the answer) | Sok et al. [2610.23400](https://arxiv.org/abs/2610.23400); Tao et al. [2412.20846](https://arxiv.org/abs/2412.20846) (Hits@k by head, torso, tail); Wen et al. [2606.17609](https://arxiv.org/abs/2606.17609) (median gold first-token rank 3.5 and 17; FULL TEXT); Yeom et al. [2605.22007](https://arxiv.org/abs/2605.22007); Ruscio and Thompson [2603.13911](https://arxiv.org/abs/2603.13911) | Near total. Sok et al. give the rank table and the fix rate per rank on 16 models; their title claim is "first-token recall failures". | Their answers are single short entities on popular QA sets. No popularity split (Tao et al. have one, with a loose 3-character match). No list answers. No Qwen3-32B. Ours is a replication in a new setting. |
| **Forcing top-k starts** (force each of the k most likely distinct first tokens, continue greedily) | Wang and Zhou, CoT-decoding [2402.10200](https://arxiv.org/abs/2402.10200); Sok et al. Section 6.1 and Appendix H; Tao et al. (one forced start after "unsure"); Peng et al., KeyNavi [2410.02284](https://arxiv.org/abs/2410.02284) (decoding each of the top-50 first tokens as a probing baseline on list requests); Luo et al., GCoT-decoding [2604.06794](https://arxiv.org/abs/2604.06794) | The mechanism is CoT-decoding. Sok et al. applied it to factual answers. Our start filter (distinct after strip and lowercase; skip stop and white-space tokens) is close to Tao et al.'s filter. | CoT-decoding tested reasoning tasks. Sok et al. use the top-p set or one token per first character, not top-k distinct tokens. Nobody reports results on long-tail items or lists. |
| **The multiple-choice selector over own candidates** (at most 8 options, 2 orders averaged) | Ren et al. [2312.09300](https://arxiv.org/abs/2312.09300); Jiang et al. [2404.04298](https://arxiv.org/abs/2404.04298); Li et al. [2609.33142](https://arxiv.org/abs/2609.33142); Kadavath et al. [2207.05221](https://arxiv.org/abs/2207.05221) (P(True)); Chen et al., USC [2311.17311](https://arxiv.org/abs/2311.17311); Cao et al., Clustered Self-Assessment [2606.03846](https://arxiv.org/abs/2606.03846) (multiple choice over clustered own samples, used for confidence only) | Total for the selector itself, including duplicates removed, orders averaged and "none of the above". | None builds the pool by first-token branching. Ren et al. tested 4 options on TruthfulQA and summaries, not long-tail recall. Li et al. use pointwise yes/no, not multiple choice. The open cell is "multiple choice over first-token branches". |
| **The framing "recognition turned into recall"** | Sok et al. (models "recognize" correct starts they do not produce); Jiang et al. (the tested hypothesis); West et al., Generative AI Paradox [2311.00059](https://arxiv.org/abs/2311.00059); Wen et al. ("recognition-only errors"); Calderon et al. [2602.14080](https://arxiv.org/abs/2602.14080); Davidson et al. [2605.27564](https://arxiv.org/abs/2605.27564); Gekhman et al., Inside-Out [2503.15299](https://arxiv.org/abs/2503.15299); the generate-recognise theory of human recall | Published as a question, a diagnostic and a tested hypothesis, mostly negative: 54 of 56 (Jiang); +0.55 points over greedy with an interval that includes zero (Li); the model prefers its own wrong start (Sok). The human-memory words (recall vs recognition, tip of the tongue, feeling of knowing) are already used by Calderon, Davidson, Sok and Gekhman. | A positive result on questions screened by recognition, with long-tail list answers, was not found. Generate-recognise theory used by name as the design of a method was not found (one search). |
| **The pipeline as a whole** | Sok et al. Appendix H | Same shape: enumerate starts from the first-position distribution, complete each greedily, let the model's own score pick, compare with beam search and self-consistency. Result +2.1 exact match over greedy (50.0 to 52.2), below beam 8 (53.0). | Their selector is likelihood, their starts are 36 characters, budgets are unequal, answers are short. |
| **The equal-budget comparison with ordinary sampling** | CoT-decoding (same number of paths, reasoning only); Sok et al. (unequal budgets); Fadeeva et al. [2512.09538](https://arxiv.org/abs/2512.09538) (beam vs sampling as a pool, for uncertainty, no accuracy); KeyNavi (4 chains, reasoning: GSM8K 77.56 vs 76.50; FULL TEXT); Entropy-Tree [2601.15296](https://arxiv.org/abs/2601.15296) (pass@20, maths, mixed) | The idea of comparing at equal paths exists for reasoning. Explanations of why sampling covers poorly exist (duplicates; low first-token diversity). | Oracle coverage at equal k for forced starts vs sampling (vs beam) on closed-book facts was not found. Our comparison lacks the beam and duplicate-free sampling arms. |
| **The steering negative results** (CAA and BiPO: tune gains that do not replicate on test) | Roy et al. [2604.13068](https://arxiv.org/abs/2604.13068); Liu [2605.05715](https://arxiv.org/abs/2605.05715); Vankadaru et al. [2607.00158](https://arxiv.org/abs/2607.00158); Lu et al. [2602.14529](https://arxiv.org/abs/2602.14529); SteeringControl [2509.13450](https://arxiv.org/abs/2509.13450); Sun [2606.12160](https://arxiv.org/abs/2606.12160); Casademunt et al. [2603.05494](https://arxiv.org/abs/2603.05494) (Qwen3-32B); BiPO itself [2406.00045](https://arxiv.org/abs/2406.00045) | "Readable but not correctable" is reported several times. Sun and Liu show how small samples, many settings and weak baselines create apparent gains (Sun, FULL TEXT: with N = 200 the smallest detectable effect is 4.8 points). | No paper found reports "selected on tune, null on test" with a random-direction null for factual recall. None uses recognition-verified facts, popularity bins, 32B, or list answers. BiPO was never tested on closed-book recall. |
| **The collapse of contrast vectors to one direction; random directions rescue similar papers** | Yang et al., "Three Domains, One Direction" (NeurIPS 2026 AI4GOOD workshop, no arXiv id in the notes; [page](https://neurips.cc/virtual/2026/165323)); Liu [2605.05715](https://arxiv.org/abs/2605.05715); Cox et al. [2603.01437](https://arxiv.org/abs/2603.01437); Sinii et al. [2509.06608](https://arxiv.org/abs/2509.06608); Aluguvelly (REALM 2026, no arXiv id in the notes; [page](https://aclanthology.org/2026.realm-1.49/)) | 87.0% of the variation of calibration vectors lies on one direction (Yang, ABSTRACT). A random direction flips answers up to chance level (Cox, FULL TEXT). A trained vector can act as a first-token bias: prepending its top token recovers about 75% of its gain (Sinii, FULL TEXT; maths). Beating a random-direction bank "does not by itself establish" an improvement (Aluguvelly, ABSTRACT). | No paper measured whether random-direction rescues and real-vector rescues are the same items. |
| **The long-tail (popularity) split** | Tao et al. (head, torso, tail; decoding); Calderon et al. (top vs bottom 20% by page views; thinking); Mallen et al., PopQA [2212.10511](https://arxiv.org/abs/2212.10511) (GenRead does not help on unpopular entities); Brzezinka [2607.13568](https://arxiv.org/abs/2607.13568) (popularity deciles, for a familiarity probe and refusal) | Popularity hurts recall much more than encoding (Calderon: 21.3 vs 5 points). The tail keeps most of its top-k hits (Tao: Hits@100 87.1 tail vs 90.5 head, loose match). | No paper reports first-token rank, coverage at k, conversion, selector accuracy, a steering gain or a prompt baseline by popularity bin (apart from the two above). |
| **List-valued answers** | Yan and Jia, "Promote, Suppress, Iterate" [2502.20475](https://arxiv.org/abs/2502.20475) (mechanism, correct cases only); Thirukovalluru et al., Atomic Self-Consistency [2405.13131](https://arxiv.org/abs/2405.13131) (per-item vote and merge on QAMPARI, QUEST); El Hamdani et al. [2509.23417](https://arxiv.org/abs/2509.23417) (constrained decoding with an outside entity list); LM-KBC 2026 (frozen models up to 32B, set-valued answers; ACL Anthology [2026.akbc-1.28](https://aclanthology.org/2026.akbc-1.28/), no arXiv id); Chen et al., "Judging Is Not Enumerating" [2608.01000](https://arxiv.org/abs/2608.01000); ListQA (NeurIPS 2026 poster, no arXiv id; [page](https://neurips.cc/virtual/2026/poster/139142)) | Models judge membership of a set far better than they write the set (+0.29 to +0.34 F1; ABSTRACT). Item-level merging exists (ASC, FULL TEXT: QAMPARI F1 15.35 to 19.46). A per-item yes/no filter removes items; it does not add correct ones (Alivanistos et al. [2208.11057](https://arxiv.org/abs/2208.11057); CoVe [2309.11495](https://arxiv.org/abs/2309.11495)). | None of the diagnosis, the forcing or the selection was found for list-valued answers. No recognition-recall gap was measured for lists. |
| **The recognised-but-not-recalled population** (questions screened by a guess-controlled multiple choice) | Calderon et al. (WikiProfile ships a multiple-choice test next to the recall question); Zhong et al., "Dreaming Up Authors" [2611.23530](https://arxiv.org/abs/2611.23530) (chance-corrected recall-recognition gap); Wen et al. (pruned models); Gekhman et al., SliCK [2405.05904](https://arxiv.org/abs/2405.05904) ("WeaklyKnown" by sampling); Simhi et al., WACK [2410.22071](https://arxiv.org/abs/2410.22071) (the opposite corner: facts recalled 6 times of 6) | The gap is measured in several ways (six working definitions; section 5a). | No paper found evaluates a selector, a decoding method or steering only on facts first screened as recognised. It also carries a risk: the screen may build part of the selector's gain into the question set (section 4). |
| **The testbed: title to authors** | Zhong et al. [2611.23530](https://arxiv.org/abs/2611.23530); Chen et al., "Where Fake Citations Are Made" [2604.18880](https://arxiv.org/abs/2604.18880) (topic to references; suppressing 78 "author neurons" in Qwen2.5-32B raises author accuracy 17.5% to 23.7-24.2%, random ablation 15.3%, p = 0.062; FULL TEXT in note e); Head-to-Tail's Academics domain [2308.10168](https://arxiv.org/abs/2308.10168) (GPT-4 about 10%) | Authors are the worst field of generated references in every model. | No paper citing "Dreaming Up Authors" was found (Semantic Scholar and OpenAlex both return zero on 2026-11-26). No method paper on title-to-author recall without retrieval was found. |
| **The model: Qwen3-32B** | Inside-Out (Section 4.5: 200 samples; internal-over-external gap 12.5%; FULL TEXT); Thinking to Recall (pass@k curves); Casademunt et al. (censored facts) | Our exact model appears in two measurement papers on single-answer facts that include P50. | No closed-book PopQA or EntityQuestions accuracy for Qwen3-32B was found as a plain number. No causal tracing of dense Qwen3-32B was found. |

---

## 3. What is still unpublished (as far as these searches found)

Read every line with limit 1 in mind. Several agents could not run their last novelty searches, and OpenReview was not searched.

**On the method.**
1. A multiple-choice (recognition) selector over forced first-token candidates, for factual recall. Not found by notes a, b, c, e, f, g and i.
2. Oracle coverage at equal k for forced starts, beam search and sampling on closed-book facts (TriviaQA, NQ, PopQA or EntityQuestions). Not found by notes b and i. Sok et al. give no coverage-against-k curve.
3. The same pool scored by likelihood selectors and by a recognition question, so that the two can be compared at equal pools. This is the direct answer to Sok et al.'s open question, and nobody has it.
4. Multiple-choice self-selection with the number of own options as a variable (beyond 4) on factual candidates; one prompt with many options against a tournament of small groups (note c).

**On the setting.**
5. First-token rank, top-k coverage, conversion or any selector's within-question accuracy **by popularity bin** (notes a, b, c). Beam search, self-consistency or sampling by popularity bin (note b). Prompt baselines by popularity bin on a frozen 32B model (note f).
6. Any of the diagnosis, the forcing, the selection or item-level merging for **list-valued** long-tail facts; a recognition-recall gap for lists (notes a, c, i).
7. A selector, a decoding method or steering evaluated on a population defined by a guess-controlled multiple-choice test (notes c, d, e).
8. Qwen3-32B + the author relation + list answers together (note a).

**On steering.**
9. A verified positive steering result on open-ended long-tail recall with random controls on held-out data; steering gains by popularity; a "tune to test" report with a random-direction null for factual recall; a check of whether random-direction rescues and real-vector rescues are the same items; an intervention before each name of a list; an RL-trained or test-time-optimised vector on closed-book facts (note d).

**On mechanisms.**
10. A circuit-level study of how a multi-token name is written token by token; a layer-by-layer rank trace of a rare fact's first answer token in failures on a 30B+ model; patching states from a multiple-choice prompt into the open question; a comparison of the components used to verify and to produce the same fact (note e).

**On positioning.**
11. Retrieval and frozen recall measured on the same rare facts and the same 2025-2026 model (note h).
12. A model trained on its own multiple-choice-recognised long-tail answers, with recall by popularity (note h).
13. A multiple-choice knowledge probe with distractors matched on entity type and popularity, with an options-only control (note g). The options-only test itself is published (Balepur et al., arXiv [2402.12483](https://arxiv.org/abs/2402.12483)); note g found no paper that builds its "the model knows it" label with that control.

Note i states what could honestly be claimed, as its inference: (1) the combination with a controlled comparison (equal budget, same selector, coverage and selection apart); (2) an answer to Sok et al.'s open question, if the explicit choice beats our own log-probability selectors on the same branches (note i did not read our run files); (3) the setting (long-tail facts with a prevalence axis, list answers, a recognition-defined population, and steering nulls in the same paper).

---

## 4. Evidence against our story

These are the results that predict our method is weak, or that the first token is not the whole problem. Every number is "their claim as extracted".

### 4.1 Selection, not coverage, is where published pipelines fail

| Evidence | Numbers | Source and read level |
|---|---|---|
| Forced starts raise coverage, but likelihood selection keeps little of it | Coverage 64.2 vs greedy 50.0; selected 52.2; beam 8 gets 53.0. The correct continuation beats the model's own wrong start in 39.9% of cases. | Sok et al. [2610.23400](https://arxiv.org/abs/2610.23400), Appendix H. FULL TEXT |
| Self-verification over a sampled pool only matches greedy | P(True) plurality 28.10 vs greedy 27.54 (+0.55, interval -2.3 to +3.4). Likelihood plurality is 4.44 points below greedy. Only 28.0% of added coverage becomes accuracy. | Li et al. [2609.33142](https://arxiv.org/abs/2609.33142). FULL TEXT |
| The gain of verification is near zero on name-valued, low-prior relations | **Notes disagree.** Notes a and c: +7.86 points in "high-prior" relations, +0.96 in the other six. Note i: +10.04 in high-prior relations, +1.28 (interval includes zero) in low-prior relations (Table 25). Masking the entity removes most of the remaining gain. | Li et al. FULL TEXT |
| Multiple choice over own samples is not better than a random own sample | 54 of 56 cases; TriviaQA mean -0.99. | Jiang et al. [2404.04298](https://arxiv.org/abs/2404.04298). FULL TEXT |
| Even a trained probe leaves most of the oracle gap | 1,000 samples: greedy 21.2, majority 22.0, likelihood 22.3, probe 23.7, oracle 44.3. In 56% of questions all 1,000 samples are wrong. | Gekhman et al. [2503.15299](https://arxiv.org/abs/2503.15299). FULL TEXT |
| A probe selector does not beat majority vote over all questions | Mistral-7B on TriviaQA: greedy 0.63, majority 0.65, probe 0.62. It wins only where the correct answer is rare in the pool, and loses where the model is mostly right (0.91 vs 1.00). | Orgad et al. [2410.02707](https://arxiv.org/abs/2410.02707), Table 13. FULL TEXT |
| In the closest public contest, more verification did not help | Over 30+ configurations with a 31B base model: judge, debate, self-refinement, generate-then-verify gave no consistent gain; a yes/no verification changed no prediction; "facts absent from the sampled outputs were rarely recovered through further prompting". | Lazzaroni et al., LM-KBC 2026, ACL Anthology [2026.akbc-1.45](https://aclanthology.org/2026.akbc-1.45/) (no arXiv id). FULL TEXT (parts) |
| A weak verifier caps what more candidates can give | With an imperfect verifier, more samples cannot pass the ceiling set by its false-positive rate; the best number of samples is often below 10. | Stroebl et al. [2411.17501](https://arxiv.org/abs/2411.17501). FULL TEXT |
| Our own data show the same shape (as note c quotes them) | With our "forward-sum" (likelihood) selector, conversion of pools that hold a true-author answer falls from 45.1% at pool 8 to 26.9% at pool 32. With about 45 options in one multiple-choice prompt, option 1 is chosen in 34% of answers. | Our runs, quoted by note c; not checked here |

### 4.2 Why a recognition question may fail on long-tail candidates

| Evidence | Numbers | Source and read level |
|---|---|---|
| The model's own wrong answers are hard distractors | With easy distractors (answers to other questions) picking beats generating clearly; with own wrong answers it does not. GPT-4 on XSUM: 100% with easy negatives, 19% with hard negatives. | Jiang et al. [2404.04298](https://arxiv.org/abs/2404.04298), FULL TEXT; West et al. [2311.00059](https://arxiv.org/abs/2311.00059), FULL TEXT |
| Wrong answers are popular answers | Wrong generated answers are more popular than the gold answer in roughly 40-70% of errors. In multiple choice, models pick the more popular wrong option 66% of the time in the hardest setting. | Ni et al. [2505.17537](https://arxiv.org/abs/2505.17537), FULL TEXT; Abdallah et al. [2608.29257](https://arxiv.org/abs/2608.29257), ABSTRACT |
| Plausible wrong answers look like true recall inside the model | Detectors separate correct answers from "unassociated" hallucinations (probe AUROC 0.93) but not from "associated" ones (probe 0.69; answer probability 0.49). | Cheang et al. [2510.09033](https://arxiv.org/abs/2510.09033). FULL TEXT |
| Yes/no checks say "yes" too often on little-known facts | Total yes-confidence over mutually exclusive candidates is higher for questions the model gets wrong (Qwen3-8B). Verifiers accept near misses and both the old and the new answer. In vision QA, verifiers accept 71.0% of incorrect candidates. | Wang and Stengel-Eskin [2509.25532](https://arxiv.org/abs/2509.25532), FULL TEXT; Davidson et al. [2605.27564](https://arxiv.org/abs/2605.27564), FULL TEXT; Jin et al. [2605.10850](https://arxiv.org/abs/2605.10850), ABSTRACT |
| More options hurt | 4 to 100 options: chance-normalised accuracy of one 32B model 0.75 to 0.13. With balanced gold labels, one model chose A/B/C/D 34.6/27.3/22.3/15.8% of the time. | Lee and Son [2604.14634](https://arxiv.org/abs/2604.14634), FULL TEXT; Zheng et al. [2309.03882](https://arxiv.org/abs/2309.03882), FULL TEXT |
| Multiple choice can be passed without the fact | Choices-only prompts beat the majority baseline in 11 of 12 cases. | Balepur et al. [2402.12483](https://arxiv.org/abs/2402.12483). ABSTRACT |
| Recognition is not a superset of recall, even in people | People fail to recognise words they then recall with the original cue (Tulving and Thomson 1973; records and later descriptions only). | Note h; SNIPPET |
| The opposite gap also exists | Models generate as well as humans but discriminate worse on 10 of 13 language data sets (no closed-book factual QA). | West et al. [2311.00059](https://arxiv.org/abs/2311.00059). FULL TEXT |

Note i's reading of what this means for our result: our tune gain (116 true authors against 96 and 49) is larger than the published gains, and a reviewer will ask why. One reason they will propose is that the 566 questions are the group that passes a multiple choice, so the selector is tested where it is known to work. A second is the metric: Li et al. show that a selector's gain shrinks from 4.99 to 1.29 points depending on whether answers that list several options get credit, and author lists are exactly such answers (more names give more matches).

### 4.3 The first token is not the whole problem

- A repaired first token leaves about two thirds of PopQA answers wrong: 30.5-38.0% correct (Ruscio and Thompson [2603.13911](https://arxiv.org/abs/2603.13911), FULL TEXT). In their data, failures where the answer was readable were not easier to repair than unreadable ones.
- Only about 20% of "commitment failures" are at the first token (Yeom et al. [2605.22007](https://arxiv.org/abs/2605.22007), FULL TEXT).
- 41% of errors have the gold first token beyond rank 50, where even the gold cue fixes only 30-38% (Sok et al., Table 24).
- A wrong start is costly: a plausible wrong first token lowers accuracy by 7-15 points, a random one by 22.7 (Sok et al.).
- "Present early, then suppressed" is not the usual pattern in Qwen models: 85.9% of correct answers of Qwen2.5-7B never enter the top 10 at any intermediate layer and appear only at the last layers (Gao, MechLens, arXiv [2606.07978](https://arxiv.org/abs/2606.07978), FULL TEXT). So a late rank is not by itself a sign of a blocked answer (notes d, e).

### 4.4 Part of the "recognised" set may not be stored at all

- Gemma3-27B fails to encode 23% of Wikipedia facts, and our facts are far rarer than Wikipedia's (Calderon et al. [2602.14080](https://arxiv.org/abs/2602.14080), FULL TEXT; note a).
- Where base accuracy is about 5% (SimpleQA), even RL on the reward moved nothing (Yang et al. [2605.07153](https://arxiv.org/abs/2605.07153), FULL TEXT).
- Thinking recovers 40-65% of encoded-but-not-recalled facts but only a small share of non-encoded ones. **Notes disagree:** note a says 5-15%, notes e, f and h say 5-20%.
- A linear representation of a relation forms once subject and object co-occur about 1,000 times (OLMo-7B) or 2,000 times (GPT-J); low-citation papers are far below such counts (Merullo et al. [2504.12459](https://arxiv.org/abs/2504.12459), FULL TEXT in note e).
- Coverage can be guessing: on EntityQuestions, guessing the k most frequent training answers of the relation beats the model's own samples at large k for some relations (Yona et al., "Keep Guessing?", arXiv [2410.15466](https://arxiv.org/abs/2410.15466), FULL TEXT in note c). For us this means common surnames.

### 4.5 Other routes may beat a forced-start method

- **Beam search.** It beat Sok et al.'s branching (53.0 vs 52.2), and it was the best single-answer decoder for facts in a decoder comparison (FActScore, Llama2-7B-Chat: beam 47.80, best of all; Shi et al. [2402.06925](https://arxiv.org/abs/2402.06925), FULL TEXT).
- **Thinking.** See 1.5. Sampled chain of thought (pass@16) recovers 77% (8B) and 62% (70B) of the errors the gold cue recovers; cueing recovers about 60% of the failures that thinking recovers (Sok et al.).
- **Completion mode on a base model.** In LM-KBC 2026 an instruction-tuned model in chat scored 0.5681 macro-F1, the base model with text completion 0.6836 (Khalil and Mourad, ACL Anthology [2026.akbc-1.40](https://aclanthology.org/2026.akbc-1.40/), no arXiv id, ABSTRACT).
- **Training.** RL gives +5 to +8 points on PopQA (Yang et al.). It needs gold answers and a training run, but it is the number a reviewer will hold next to ours (note h).
- **Our own margin.** +0.035 per question over equal-budget sampling, with a CI that includes zero.


---

## 5. What each literature says, topic by topic

Each part is a short summary. The details, the full paper lists and the search logs are in the note files.

### 5a. The phenomenon "knows but cannot say"

Details: [a_knows_but_cannot_say.md](a_knows_but_cannot_say.md)

The gap is not one number. Six working definitions of "the model knows it" are in use, and they give very different sizes.

| Definition of "knows" | Papers | Size of the gap (their claim) | Reported by popularity? |
|---|---|---|---|
| A probe ranks the right answer above wrong ones | Inside-Out [2503.15299](https://arxiv.org/abs/2503.15299); Orgad et al. [2410.02707](https://arxiv.org/abs/2410.02707); LUMOS [2610.02902](https://arxiv.org/abs/2610.02902) | 40% relative for three small models, 12.5% for Qwen3-32B; 9% of questions known but never sampled in 1,000 draws | LUMOS (ABSTRACT): rare facts 84% separable, 54% expressed |
| The fact is completed in a pretraining-like context ("encoded") | Calderon et al. [2602.14080](https://arxiv.org/abs/2602.14080) | 26-34% of facts encoded but not recalled | Yes: encoding gap 5 points, recall gap 21.3 |
| Verification or multiple choice is right | Davidson et al. [2605.27564](https://arxiv.org/abs/2605.27564); Li et al. 2023 [2310.01846](https://arxiv.org/abs/2310.01846); Wen et al. [2606.17609](https://arxiv.org/abs/2606.17609) | GPT 5.4 on NBA games: generates 0.50, verifies 0.80-0.88; GPT-4 generator and validator agree 76% of the time | By coverage tier only |
| The answer is in the top-k first tokens | Tao et al. [2412.20846](https://arxiv.org/abs/2412.20846); Sok et al. [2610.23400](https://arxiv.org/abs/2610.23400); Yeom et al. [2605.22007](https://arxiv.org/abs/2605.22007) | Gold first token within rank 50 for about 59% of errors (Sok) | Tao only (loose match) |
| The answer is in some of k samples | SliCK [2405.05904](https://arxiv.org/abs/2405.05904); Yang et al. [2605.07153](https://arxiv.org/abs/2605.07153); Gekhman et al. [2603.09906](https://arxiv.org/abs/2603.09906) | 56% of questions have 0 right in 1,000 samples (Inside-Out) | No |
| A gold cue releases it | Sok et al. | The gold first token fixes 20-50% of errors | No |

Read levels for the table: every paper was read in FULL TEXT by at least one note, except LUMOS (ABSTRACT).

Only three papers measure the gap by popularity, and none does so for a name-valued, list-valued relation on an open model of our size. Name-valued relations show the strongest popularity effect with low accuracy on PopQA (Mallen et al. [2212.10511](https://arxiv.org/abs/2212.10511), FULL TEXT), and academic facts are the hardest Head-to-Tail domain (GPT-4 about 10%; Sun et al. [2308.10168](https://arxiv.org/abs/2308.10168), FULL TEXT). Direction also matters: reverse questions are harder in open form (GPT-5: 82.9% vs 74%) but not in multiple choice (Calderon et al.), so direction hurts recall, not recognition.

The sceptical literature names four kinds of artifact, each with a cheap control: a trained probe learns the answer distribution (control: the same probe on a random-weights model; Zhong, Friedman, Chen [2104.05240](https://arxiv.org/abs/2104.05240)); multiple choice is passed without the fact (control: choices-only prompt; Balepur et al. [2402.12483](https://arxiv.org/abs/2402.12483)); coverage is guessing (control: a question-blind list of frequent answers; Yona et al. [2410.15466](https://arxiv.org/abs/2410.15466)); the hidden-state signal is shared question difficulty or surface form (control: a peer-model probe; Ashuach et al. [2604.12373](https://arxiv.org/abs/2604.12373), ABSTRACT). Note a's inference: the literature predicts that forced starts raise coverage and that selection is the weak step, more so for name-valued, low-prior facts.

### 5b. Decoding-time methods

Details: [b_decoding_methods.md](b_decoding_methods.md)

The operation "branch on first tokens, continue greedily, select" is published: for reasoning by CoT-decoding ([2402.10200](https://arxiv.org/abs/2402.10200)), for factual QA by Sok et al., and as a probing baseline on list requests by KeyNavi ([2410.02284](https://arxiv.org/abs/2410.02284)). GCoT-decoding ([2604.06794](https://arxiv.org/abs/2604.06794), FULL TEXT) extends it to free-form answers with sparse first-token ranks (1, 2, 3, 5, 8, ...), backtracking and answer clustering, on open-book or reasoning data.

Very little is known about equal-budget coverage. Nothing was found at equal k on closed-book facts. Coverage and selection are separate problems in other fields too: coverage grows roughly log-linearly with the number of samples while majority vote stops improving after several hundred (Brown et al. [2407.21787](https://arxiv.org/abs/2407.21787); code and proofs).

Almost no decoding method reports results by popularity. The exception is Tao et al.: their one-start filter gains 11.8, 9.4 and 6.7 points on head, torso and tail (LLaMA3-70B on DBPedia: 11.2 to 23.0, 8.7 to 18.1, 6.0 to 12.7), so the gain shrinks toward the tail while Hits@100 barely drops.

Layer-contrast decoders do not help closed-book recall. In DeCoRe's Table 2 ([2410.18860](https://arxiv.org/abs/2410.18860), FULL TEXT) on PopQA with Llama3-8B-Instruct: greedy 26.64, DoLa 26.58 and 26.49, activation decoding 26.38, DeCoRe 26.86-26.88; inference-time intervention (ITI) 15.63. Constrained decoding to an entity list raises F1 a lot (Llama-3.1-70B on YAGO-QA 32.3 to 46.0; El Hamdani et al. [2509.23417](https://arxiv.org/abs/2509.23417), FULL TEXT), but it uses an outside entity list, so it is an upper bound for us, not a baseline.

### 5c. Selection and verification among the model's own candidates

Details: [c_selection_and_verification.md](c_selection_and_verification.md)

No selector that uses only the model itself beats majority vote or sequence likelihood by more than about 1 to 5 accuracy points on closed-book factual QA. The two best are a trained probe on the hidden state of (question, answer) and an explicit "is this answer correct?" score; both leave most of the oracle gap open. A selector helps where the correct answer is rare in the pool and hurts where it is already the majority.

A larger pool raises coverage much faster than accuracy. More options in one multiple-choice prompt lower accuracy and raise position effects; papers use 4 to 8 options, and nobody reports a safe number above about 4 to 10. Merging equivalent candidates into one option matters (without clustering AUROC falls 0.940 to 0.874; Cao et al. [2606.03846](https://arxiv.org/abs/2606.03846), FULL TEXT).

P(True) is weak across questions and useful within a question. As a general confidence score it was the worst for PaLM (Cole et al. [2305.14613](https://arxiv.org/abs/2305.14613), FULL TEXT) and "mostly no better than random" for 7-12B open models (Vashurin et al. [2406.15627](https://arxiv.org/abs/2406.15627), FULL TEXT, first 100k). For ordering the candidates of one question it was the best of four scores: verbal binary 52.2%, verbal 0-100 56.1%, response probability 59.0%, P(True) 62.3% (Taubenfeld et al. [2502.06233](https://arxiv.org/abs/2502.06233), FULL TEXT; reasoning tasks). Plain prior correction (PMI) did worse than mean log-likelihood for selection (Li et al. [2609.33142](https://arxiv.org/abs/2609.33142)).

Agreement between samples is not truth when the model has a stable wrong answer: the most common wrong answer makes up 65-87% of wrong MATH answers (Denisov-Blanch et al. [2603.06612](https://arxiv.org/abs/2603.06612), FULL TEXT). On errors repeated in all 15 samples, a supervised probe keeps AUROC about 0.79 while semantic entropy falls to 0.46 (Tan et al. [2505.17656](https://arxiv.org/abs/2505.17656), FULL TEXT).

Probes used as selectors read the state at the end of (question + candidate), in the middle-to-late layers, with a linear probe trained on 1,000 to 2,000 labelled questions. They transfer across models better than across tasks. On plausible wrong answers they are near 0.7 AUROC.

For list answers, selection can work per item: split each sample into items, vote per item, merge (Atomic Self-Consistency [2405.13131](https://arxiv.org/abs/2405.13131), FULL TEXT; QAMPARI F1 15.35 to 19.46 with ChatGPT; oracle recall over 50 samples 40.06). A yes/no filter per item trades recall for precision: precision 0.782 to 0.798, recall 0.701 to 0.690 (Alivanistos et al. [2208.11057](https://arxiv.org/abs/2208.11057), FULL TEXT). For long outputs, sample agreement beats likelihood as a score; for 1-2 token outputs it is the reverse (Vashurin et al.).

No paper was found with within-question selection accuracy by popularity bin. Note c's inference: a high between-question AUROC on long-tail data can be a popularity detector, so the within-paper test is the right one.

### 5d. Activation steering and other interventions on hidden states

Details: [d_steering_and_interventions.md](d_steering_and_interventions.md)

No verified positive result exists for our case. Every positive claim fails at least one of four conditions (open-ended recall, long-tail facts, random controls, held-out data).

| Claim | What rose (their claim) | Why it does not answer our question |
|---|---|---|
| WACK, Simhi et al. [2404.09971](https://arxiv.org/abs/2404.09971). FULL TEXT | TriviaQA generation accuracy 49.42 to 62.17 | The errors are made by prepending 20 false question-answer pairs to questions the model already answers. No random vector. |
| MoSV, Srinivas et al. (ICML 2026 workshop, no arXiv id in the notes; [page](https://icml.cc/virtual/2026/79587)). ABSTRACT | Exact match 19.7% to 22.1% on DefAn; single-vector CAA +0.3, not significant | Model unknown; control is random routing, not random directions; no popularity split. |
| Copy-to-Recall, Farahani et al. [2601.12075](https://arxiv.org/abs/2601.12075). FULL TEXT | True answer restored from near 0 to about 66% (PopQA, Gemma2-2B) | A false context in the prompt had overridden the answer. Works only at the false object token. No random control. |
| JUICE, Li et al. [2503.10996](https://arxiv.org/abs/2503.10996). FULL TEXT | Clean prompts: 78.1 to 79.1, 82.5 to 82.2, 78.7 to 84.5 | Popular one-answer facts; mixed sign; no random heads. |
| Entity cells, Yona et al. [2604.01404](https://arxiv.org/abs/2604.01404). FULL TEXT | Injecting one neuron: pass@5 63.3% vs 1.8% for a wrong neuron | Tested only on answers the model already gets right; 200 popular entities. |
| KAPPA, Park et al. [2509.23782](https://arxiv.org/abs/2509.23782). FULL TEXT | Free-form TruthfulQA 41.7 to 44.2 | Mostly multiple choice; "gains on knowledge benchmarks are modest". |

Note d's reading: steering helps only when (1) the answer is blocked by the prompt or by training, or (2) the model has a refusal default that can be switched. Our recognised-but-not-recalled papers are a third case (the model's own generation path does not reach the fact), and no positive result was found for it. Interventions that worked were sensitive to position: the subject's last token in layers 0-5 (entity cells), a context token (Copy-to-Recall), before the answer rather than after it. Every method that makes a low-ranked parametric answer win does so when the answer was out-voted by a context in the prompt.

Results that match ours: gains shrink under stricter evaluation (Sun [2606.12160](https://arxiv.org/abs/2606.12160): with train-test overlap a method gains +7.5 points, without it +1.0; at full scale nothing is significant; FULL TEXT); contrast vectors collapse to one shared direction (87.0% of the variation; cosine 0.981 between pooled and averaged vectors; ABSTRACT); random directions are not neutral (Cox et al. [2603.01437](https://arxiv.org/abs/2603.01437); Korznikov et al. [2509.22067](https://arxiv.org/abs/2509.22067)). Beating random controls is necessary but not sufficient: ablating "entity recognition" features in a 27B Qwen model beat a random null by 4-8 standard deviations, yet the effect was induced confabulation (wrong-answer rate 62% to 77%, correct-answer rate 8% to 0%; Vicentino, ICML 2026 workshop, no arXiv id in the notes, [page](https://icml.cc/virtual/2026/79571), ABSTRACT). Prompting beat steering wherever both were tested on facts.

Note d's inference on our own numbers (CAA tune +4.2 then test +0.48; BiPO tune +6.36 then test -0.09, as note d quotes them): with 16 layers x 6 strengths (CAA) and 15 layers x 3 strengths (BiPO) scanned on 566 papers, a best-cell gain of a few names per 100 papers is what selection alone can give.

### 5e. Mechanisms of factual recall

Details: [e_recall_mechanisms.md](e_recall_mechanisms.md)

"The fact is retrieved, but it loses at the first answer token" is now claimed from behaviour by three 2026 papers (Sok; Yeom; Ruscio and Thompson), on models up to 72B. Older mechanistic work supports a weaker form: in Llama-2-7B, 77.9% of hallucinations are "answer extraction" failures (the true object is retrieved in early and middle MLPs but upper attention does not select it) and 22.1% are "knowledge enrichment" failures (Yu et al. [2403.18167](https://arxiv.org/abs/2403.18167), FULL TEXT). Instruction-tuned models make 10.0-35.4 times more errors at confidence of 0.95 or more than their base models (Huang et al. [2609.32617](https://arxiv.org/abs/2609.32617), FULL TEXT). Most circuit work is on models of 8B or less, single-token answers and popular facts. No paper studies the recall circuit of dense Qwen3-32B.

Why forcing the right first token unlocks the rest has good behavioural evidence and no circuit-level study. The first token alone recovers more errors than all longer gold prefixes together (Sok et al., Section 5.4). Uncertainty collapses after the first token: the first hallucinated token is detectable with AUROC near 0.8, later ones only slightly above 0.5 (Snel and Oh [2507.20836](https://arxiv.org/abs/2507.20836), FULL TEXT). Truth signals are mostly "known after, not before": per-step detection of a coming error is at chance two or more steps before the answer step (Yeom et al.). Note e says this matches our probe result (AUC 0.685 before a name, 0.84 after it, as note e quotes it).

The literature offers six separable tests of "nothing stored" against "stored but not decoded"; none was run on long-tail facts in a 30B+ model.

| Test | Source |
|---|---|
| Gold first-token cue, with random, plausible-wrong and matched-prior controls | Sok et al. [2610.23400](https://arxiv.org/abs/2610.23400) |
| "Read" test: is the gold first token decodable at 0.4-0.9 depth above same-relation decoys, against a shuffled-label probe | Ruscio and Thompson [2603.13911](https://arxiv.org/abs/2603.13911) |
| Within-fact transfer: patch the late state of a prompt variant that succeeds into the failing variant (recovers 55.6-88.9%; another fact's donor 0-12%) | Ruscio and Thompson, FULL TEXT |
| Sampling plus a probe: never sampled in 1,000 draws but ranked first by the probe | Inside-Out [2503.15299](https://arxiv.org/abs/2503.15299) |
| Back-patching a later layer's state to an earlier layer (fixes up to 66% of failed two-hop queries) | Biran et al. [2406.12775](https://arxiv.org/abs/2406.12775), ABSTRACT |
| Known under another prompt | Simhi et al. [2410.22071](https://arxiv.org/abs/2410.22071) |

Two more points matter for us. Multiple choice is answered by a different mechanism from free recall: a few middle-layer heads pick an item of an enumeration in the context (Lieberum et al. [2307.09458](https://arxiv.org/abs/2307.09458); Wiegreffe et al. [2407.15018](https://arxiv.org/abs/2407.15018); Tulchinskii et al. [2410.02343](https://arxiv.org/abs/2410.02343)), so "recognises" need not mean "the recall store has it". And for list answers the only mechanism study is Yan and Jia ([2502.20475](https://arxiv.org/abs/2502.20475), FULL TEXT): the model first promotes all answers and then suppresses the ones already written, from about layer 27-28 of 32; only correct cases were analysed.

### 5f. Prompting and knowledge probing

Details: [f_prompting_and_probing.md](f_prompting_and_probing.md)

Almost no prompt-side method is verified on the tail. Only two papers split a prompt-side gain by popularity: thinking helps rare facts more than popular ones (Calderon et al.), and self-generated context (GenRead) "shows low performance on less popular entities" (Mallen et al.).

There is no single strongest prompting baseline. Note f orders four that a reviewer will expect: (1) thinking mode on, same weights; (2) recite-then-answer with many samples and a vote (RECITE [2210.01296](https://arxiv.org/abs/2210.01296), FULL TEXT: 5-shot NQ exact match PaLM-62B 25.76 to 28.70, with 20 sampled recitations; small for strong models on TriviaQA, 65.38 to 65.84); (3) few-shot direct answering, also without the chat template; (4) paraphrase or multi-format ensembles with a vote. Personas, generic answer prefixes, "think step by step" cues and more thinking budget give about nothing.

Thinking recovers recognised-but-not-recalled facts in part. The gain comes from extra computation (even filler text helps) and from "factual priming" (the trace recalls related facts). Traces with a made-up fact end correct less often: 26.4% vs 41.4% on SimpleQA-Verified (Gekhman et al. [2603.09906](https://arxiv.org/abs/2603.09906), FULL TEXT). Because pass@k uses the gold answer to pick, the fair comparison with our method is thinking-on greedy, or thinking-on samples chosen by the same multiple choice (note f).

The closest public contest to our setting is LM-KBC 2026 (open models up to 32B, no retrieval, no fine-tuning, answers are sets of 0 to many objects; Kalo et al., ACL Anthology [2026.akbc-1.28](https://aclanthology.org/2026.akbc-1.28/), no arXiv id, FULL TEXT). The winner (macro-F1 0.7060; baseline 0.313 on validation) used a base model in completion mode, relation-specific prompts, repeated sampling, a vote and a recitation format. Its stated patterns: separate candidate generation from selection; repeated querying helps most when the queries give "complementary views"; majority voting cuts recall on long lists.

On upper bounds: on LAMA with BERT-base, a manual prompt scores 31.1, an optimised ensemble 39.6, and an oracle over prompts 52.6 (LPAQA [1911.12543](https://arxiv.org/abs/1911.12543), FULL TEXT). But trained prompts partly learn the answer distribution: on a randomly initialised BERT, OptiPrompt still "predicts" 19.9% (Zhong, Friedman, Chen [2104.05240](https://arxiv.org/abs/2104.05240), FULL TEXT). So tuned soft prompts are not a fair frozen-model baseline for a tail claim (note f).

### 5g. Datasets, benchmarks and metrics

Details: [g_datasets_and_metrics.md](g_datasets_and_metrics.md)

PopQA is the field's standard long-tail set, with popularity built in and many baselines (section 7). EntityQuestions restricted to four relations is where the closest papers already report our model. WikiProfile is the only set that ships a ready multiple-choice recognition test next to the recall question. No published set has all four things at once: a popularity field, aliases, ready distractors, and numbers on Qwen3-32B.

There is no standard popularity band. Each paper uses its own measure and cut: log10 bins of page views with "popular" at log10 of 4 or more (Mallen); one cut at fewer than 100 monthly views (Self-RAG, 1,399 questions); head, torso and tail by thirds of cumulative popularity (Head-to-Tail); bottom against top 20% (Calderon); 13 exponential citation bins (Zhong et al.). Most report point estimates per band; Wilson or bootstrap intervals appear in the better ones; paired tests on the same questions are the exception. Note g's inference: our paired bootstrap over author blocks is in line with the best practice here.

On matching: exact match under-counts badly. InstructGPT zero-shot scores 12.6% by exact match and 71.4% by humans on NQ-open (Kamalloo et al. [2305.06984](https://arxiv.org/abs/2305.06984), FULL TEXT); on entity answers exact match has perfect precision but only 18.56-39.58% recall (Inside-Out). Substring match over-counts when the model lists several names. The only explicit name-normalisation scheme found is Zhong et al.'s L1-L4 ladder. Jaccard (our 1 - HR2) was not used by any other list set note g read; list sets use per-question precision, recall and F1, and thresholds such as "recall of 0.8 or more" (QAMPARI [2205.12665](https://arxiv.org/abs/2205.12665), FULL TEXT). Head-to-Tail and SimpleQA report three outcomes (right, wrong, not answered).

On "Dreaming Up Authors": according to note g it is arXiv [2611.23530](https://arxiv.org/abs/2611.23530) (17 November 2026), EMNLP 2026 main conference, and no work cites it yet. Its release supports three distractor constructions, two of them harder than the one we use (section 8).

### 5h. Adjacent approaches (retrieval, training, editing) and human memory science

Details: [h_adjacent_and_human_memory.md](h_adjacent_and_human_memory.md)

**Retrieval against "stored but not recalled".** The retrieval case rests on 2022-2024 work on small and mid-size models: accuracy falls with popularity, scale does not fix the tail, a retrieved passage does (Mistral 7B on PopQA: 21.47% plain, 30.70% fine-tuned, 80.25% with retrieval; Soudani et al. [2403.01432](https://arxiv.org/abs/2403.01432), FULL TEXT). The counter-case is from 2025-2026 (Calderon; Sok; Yang; Gekhman). Both can be true: retrieval adds facts that are absent; recall methods free facts that are present. No paper found measures both on the same model and the same rare facts. Retrieval has its own costs: for 10% of PopQA questions it turns a right answer into a wrong one (Mallen et al., FULL TEXT), and models adopt wrong retrieved content over their own correct answer in over 60% of cases (ClashEval [2404.10198](https://arxiv.org/abs/2404.10198), ABSTRACT). The newest survey of long-tail knowledge (Badhe et al. [2602.16201](https://arxiv.org/abs/2602.16201), FULL TEXT, first 100k) lists data, memory layers, retrieval, editing and human oversight as interventions and has no frozen-model method such as sampling plus selection.

**Training routes.** Several lines turn recognition into recall by training. The only one with strong results on long-tail factual recall is RL (Yang et al.); its whole pipeline took about 80 hours on 8 A100 cards and needs gold answers (FULL TEXT). Label-free consistency fine-tuning moved closed-book QA by about one point (exact match 0.663 to 0.675; Li et al. [2310.01846](https://arxiv.org/abs/2310.01846), FULL TEXT). Fine-tuning on weakly known facts does little and harms: WeaklyKnown test items stay at 8.6-17.2% (Gekhman et al. [2405.05904](https://arxiv.org/abs/2405.05904), FULL TEXT); fine-tuning on lesser-known facts lowers downstream factuality by 5-10% (Ghosal et al. [2406.14785](https://arxiv.org/abs/2406.14785), ABSTRACT). Editing does not scale: real QA success of editors is 38.5% against the 96.8% reported before, because old evaluations leaked the answer by teacher forcing (Yang et al. [2502.11177](https://arxiv.org/abs/2502.11177), ABSTRACT).

**Human memory.** Generate-recognise is a classic two-stage theory of recall (Bahrick 1970; Anderson and Bower 1972; records only), still used, and its descendants in formal models are "sample, then recover or edit, then stop". It was never accepted as the whole story: people fail to recognise words they can recall, and some recall skips the recognition check. In people a first letter alone often does not resolve a tip-of-the-tongue state for ordinary words, the first syllable does (Abrams, White and Eitel 2003, ABSTRACT); for proper names, initials help where more biography does not. Two cautions: the human "word frequency paradox" (rare words recognised better, recalled worse) is about recent word lists and is an analogy, not the same effect; and the human feeling of knowing follows familiarity with the question, not with the answer (Reder and Ritter 1992; Metcalfe et al. 1993; ABSTRACT), which is the human form of "a recognition score that reflects a famous-looking title".

### 5i. Closest work and the novelty check

Details: [i_closest_work_and_novelty.md](i_closest_work_and_novelty.md)

Note i acted as a sceptical reviewer. Its verdict by part: the diagnosis is a re-discovery (Sok et al.; partly Tao et al.); the proposal step is a reuse of CoT-decoding, already moved to factual QA by Sok et al.; the selector is a reuse of Sample and Select; the framing is an existing one with published negative results.

What a reviewer would say (note i's wording): "The diagnosis is Sok et al.'s. The proposal step is CoT-decoding, which Sok et al. already applied to factual answers. A gold-free version is their Appendix H, and it gained 2 points, less than beam search. The selector is Sample and Select. The paper is a combination of three published parts on one dataset and one model."

What can be answered (note i): their selection used likelihood, ours uses an explicit recognition question, and Li et al. show the two differ; equal budget against sampling; long-tail list answers. A wording note i thinks survives review: "We do not propose a new decoding algorithm. We show that, for long-tail facts a frozen model recognises but does not recall, enumerating the most likely first tokens yields a pool that contains the true answer more often than equal-budget sampling, and that the model's own multiple-choice judgement converts more of that pool into correct answers than likelihood-based selection." Whether our data support the second half must be read from our run files; note i did not read them.

Other papers note i lists as touching one part: "Diversion Decoding" ([2607.10476](https://arxiv.org/abs/2607.10476), FULL TEXT) forces alternative top-k tokens to make a second answer, for hallucination detection only; cross-lingual exploration ([2606.24579](https://arxiv.org/abs/2606.24579), ABSTRACT) is another "propose" step with the same aim; "Knowing but Not Saying" ([2608.20794](https://arxiv.org/abs/2608.20794), ABSTRACT) uses our wording for a fine-tuning effect fixed by distillation.

---

## 6. Baselines and controls the literature says we need

One merged table. "Setting" is the setting the cited paper used, where a note read it. Whether a baseline already exists in our runs was not checked by any agent.

| Group | Baseline or control | Which paper used it, and its standard setting | Why a reviewer would ask for it |
|---|---|---|---|
| Proposal | Greedy decoding | Every paper. In Li et al. [2609.33142](https://arxiv.org/abs/2609.33142) greedy (27.54) matched the best selector (28.10). | Jiang et al. compared with a random sample, which flatters selection. Greedy is the honest baseline. |
| Proposal | Beam search: the top beam, and all beams as the pool | Width 8 (Sok et al. [2610.23400](https://arxiv.org/abs/2610.23400)); 10 (CoT-decoding [2402.10200](https://arxiv.org/abs/2402.10200), GCoT, Fadeeva et al. [2512.09538](https://arxiv.org/abs/2512.09538)); 4 and 8 (Shi et al. [2402.06925](https://arxiv.org/abs/2402.06925)). Note i suggests widths 8, 16, 32. | It beat Sok et al.'s branching (53.0 vs 52.2) and was the best deterministic decoder for facts in Shi et al. Named by notes a, b, i. |
| Proposal | Diverse beam search | Vijayakumar et al. [1610.02424](https://arxiv.org/abs/1610.02424); compared in Shi et al. and Fadeeva et al. (plain beam was at least as good). Penalty settings not read. | The standard "more diverse beams" answer. |
| Proposal | Ordinary sampling with the same selector, at T = 0.7 and at T = 1.0 | 16 samples, T 0.7, top-p 0.95 (Sok); T 1.0 (Inside-Out [2503.15299](https://arxiv.org/abs/2503.15299), Li et al.); for Qwen3-32B with thinking off: T 0.7, top-p 0.8, top-k 20 (Gekhman et al. [2603.09906](https://arxiv.org/abs/2603.09906)). | Sampling at 1.0 raises coverage; our comparator is 0.7 (note i). |
| Proposal | Duplicate-free sampling | Stochastic beam search (Kool et al. [1903.06059](https://arxiv.org/abs/1903.06059)); arithmetic sampling (Vilnis et al. [2210.15458](https://arxiv.org/abs/2210.15458)). ABSTRACT. | 30-50% of 10 samples are duplicates for short answers (Fadeeva et al.), so ordinary sampling is a weak arm. |
| Proposal | First-token-only randomness | Sample the first token uniformly from the top 20, then decode normally (REFT [2605.28295](https://arxiv.org/abs/2605.28295)); high temperature at the start (FIRE [2410.21236](https://arxiv.org/abs/2410.21236), ABSTRACT). | The cheapest rival to forcing ranks one by one. |
| Proposal | 36 first-character starts | One token per character A-Z, 0-9, selector total log-probability (Sok et al., Appendix H). | The published gold-free branching; its oracle is 64.2 vs 50.0 greedy. |
| Proposal | One forced informative start | Drop uninformative tokens from the ranked list, force the first informative one (Tao et al. [2412.20846](https://arxiv.org/abs/2412.20846)). | The one-start version of our operation. |
| Proposal | Candidates by prompting | "Give k answers with probabilities" (verbalized sampling [2510.01171](https://arxiv.org/abs/2510.01171), ABSTRACT); "an answer other than X" (KeyNavi [2410.02284](https://arxiv.org/abs/2410.02284): 10 queries x 5 first tokens). | If prompting covers as well, the token-level operation is not needed. |
| Upper bound | Gold first-token cue; oracle over the pool; pass@k of the plain model | Sok et al. (cue and oracle); pass@k with 100 samples and the unbiased estimator (Gekhman et al. 2026; Inside-Out uses 1,000 samples, 200 for Qwen3-32B). | Lets us state the gain as a share of what is reachable, and separates "not proposed" from "proposed but not chosen". |
| Control | Question-blind guessing pool | The k most frequent answers of the relation, without reading the question (Yona et al. [2410.15466](https://arxiv.org/abs/2410.15466)). For us: the most common first-name tokens forced on every paper. | Coverage at k can be guessing over a small answer set. |
| Selection | Random pick from the pool | S_gen in Jiang et al. [2404.04298](https://arxiv.org/abs/2404.04298) (to report their DG-Diff). | The published test of "discrimination beats generation" uses it. |
| Selection | Majority or plurality vote; per-name vote for lists | Self-consistency [2203.11171](https://arxiv.org/abs/2203.11171); 16 samples in Sok et al. (51.6); plurality in Li et al. | The default aggregation; +1.6 over greedy on facts in Sok et al. |
| Selection | Likelihood selectors on the same pool: total, mean and continuation log-probability; continuation entropy; chat-template likelihood | Sok et al. Appendix H and Table 2; Li et al. | Sok et al.'s negative result is about these. Our claim rests on beating them at equal pools (notes b, c, f, h, i). |
| Selection | CoT-decoding's margin | Mean over answer tokens of (top-1 minus top-2 probability), summed over paths with the same answer (Wang and Zhou). | It is the selector the operation was published with. |
| Selection | Pointwise P(True), also normalised over the pool | Kadavath et al. [2207.05221](https://arxiv.org/abs/2207.05221); Li et al.; normalisation in DINCO [2509.25532](https://arxiv.org/abs/2509.25532). | The published "explicit verification" selector; on little-known facts the model says yes too often. |
| Selection | Multiple choice with "none of the above"; more option orders or a removed option prior | Ren et al. [2312.09300](https://arxiv.org/abs/2312.09300); PriDe (Zheng et al. [2309.03882](https://arxiv.org/abs/2309.03882): prior estimated on about 5% of questions, cost x1.15; cyclic orders cost x n). | Our selector as published. Two seeded orders is fewer than the papers on order bias use (note c). |
| Selection | The model picks the most consistent answer | Universal self-consistency [2311.17311](https://arxiv.org/abs/2311.17311), default 8 samples. | Listwise self-selection by consistency, not correctness. |
| Selection | Confidence-weighted vote | CISC, Taubenfeld et al. [2502.06233](https://arxiv.org/abs/2502.06233). | Frequency times self-score; also the source of the within-question metric. |
| Selection | Probe re-ranking of the pool | Inside-Out: linear probe on the state of (question, answer), 2,000 labelled questions; Orgad et al. [2410.02707](https://arxiv.org/abs/2410.02707). | The best published selector on an author relation; expected gain is small (+1.7 points over majority). |
| Selection (lists) | Per-item vote and merge | Atomic Self-Consistency [2405.13131](https://arxiv.org/abs/2405.13131): 50 samples, threshold tuned on validation data. Fits lists only. | May add true items that no single candidate holds. |
| Prompting | Thinking ON, same weights | Qwen3-32B thinking ON: T 0.6, top-p 0.95, top-k 20 (Gekhman et al. 2026); Calderon et al. [2602.14080](https://arxiv.org/abs/2602.14080). Fair form: thinking-on greedy, or thinking-on samples with the same selector. | The largest prompt-side lever in 2026 papers, on our exact model. Named by notes a, b, d, e, f, g, h, i. |
| Prompting | Few-shot direct answering | 5 fixed same-relation demonstrations (Sok); 15 demonstrations (Mallen et al. [2212.10511](https://arxiv.org/abs/2212.10511)); 16-shot (Casademunt et al. [2603.05494](https://arxiv.org/abs/2603.05494): 72.3 vs steering 61.8 on Qwen3-32B); 50 pairs with no instruction (ZP-LKE [2404.12957](https://arxiv.org/abs/2404.12957)). | Prompting beat steering wherever both were tested on facts. Demonstrations must not share authors with the test paper (note f). |
| Prompting | Completion format without the chat template | LM-KBC 2026: base model in completion mode 0.6836 vs chat 0.5681 (ACL Anthology [2026.akbc-1.40](https://aclanthology.org/2026.akbc-1.40/)); next-token completion in Casademunt et al. | "Instruction tax" on recall. |
| Prompting | Recite-then-answer; generated context | RECITE [2210.01296](https://arxiv.org/abs/2210.01296): 20 sampled recitations and a vote; GenRead [2209.10063](https://arxiv.org/abs/2209.10063): "Generate a background document...", greedy. | The best-known parametric-only "generate first" methods; the fairest same-compute comparison (note f). |
| Prompting | Paraphrase or multi-format ensemble with a vote | LPAQA [1911.12543](https://arxiv.org/abs/1911.12543); SELF-COLLAB on Qwen3 (no arXiv id in the notes; [PDF](https://www.anlp.jp/proceedings/annual_meeting/2026/pdf_dir/C5-24.pdf)); LM-KBC systems. | Answers differ by phrasing, so paraphrases are a source of candidates. |
| Decoding | DoLa, SLED, DeCoRe | DoLa [2309.03883](https://arxiv.org/abs/2309.03883): even layers in buckets, alpha 0.1, repetition penalty 1.2; SLED [2411.02433](https://arxiv.org/abs/2411.02433); DeCoRe [2410.18860](https://arxiv.org/abs/2410.18860). | Reviewers expect one layer-contrast decoder. DeCoRe's Table 2 gives a citable reason to expect about zero. |
| Decoding | Cluster-argmax over tokens of the same answer | Yeom et al. [2605.22007](https://arxiv.org/abs/2605.22007), top-50 first tokens. | The published "concept-aware decoding" test (fixes 1.8-6.7%). |
| Control | Three cue controls for a forced first token | Random first token; plausible wrong first token; matched-prior crossed cue (Sok et al.). | The matched-prior control shows the continuation is knowledge, not a prior. |
| Control | Options-only multiple choice | Balepur et al. [2402.12483](https://arxiv.org/abs/2402.12483); Cho et al. [2502.18798](https://arxiv.org/abs/2502.18798). | Multiple choice can be passed from the options alone. |
| Control | Subject-masked selector | Entity masking in Li et al. | What remains with the subject hidden is prior, not recognition. |
| Control | Harder distractors for the "recognised" label | `same_field_swap` and `collaborator_swap` in the Zhong et al. release ([2611.23530](https://arxiv.org/abs/2611.23530)); the model's own wrong answers (Jiang et al.). | Our label uses real teams of other papers, the easy kind. |
| Control | The same pipeline on questions not chosen by recognition, and on a public single-answer benchmark | Note i: the notsure and unknown groups; EntityQuestions P50 or PopQA. | Otherwise the selector's gain may be built into the question set. |
| Reporting | Coverage, conversion and accuracy apart; within-question pair accuracy of each score | Li et al.; Taubenfeld et al.; Sok et al. Table 1. | Named by notes a, c, f, h, i. It shows where a gain or a loss comes from. |
| Reporting | A strict matching rule, more than one correctness rule, and a list-length control | Li et al.: 1.29 or 4.99 points on the same outputs by rule; Janiak et al. [2508.08285](https://arxiv.org/abs/2508.08285): answer length alone rivals detectors. | More names give more matches. |
| Reporting | The read-out letter matches what the model writes | Wang et al. [2402.14499](https://arxiv.org/abs/2402.14499); a prefill makes the read-out reliable (Cappelletti et al. [2505.15323](https://arxiv.org/abs/2505.15323)). | First-token letter probabilities and the written answer can disagree. |
| Reporting | The two "reverse" cells: recalled but not recognised; greedy right and selection makes it wrong | Note h, from recognition failure of recallable words and Guynn and McDaniel 1999. | Recognition is not a superset of recall. |
| Reporting | Popularity bands with paired, clustered statistics | Log10 page-view bins (Mallen) and the cut below 100 views (Self-RAG [2310.11511](https://arxiv.org/abs/2310.11511)); clustered and paired standard errors (Miller [2411.00640](https://arxiv.org/abs/2411.00640)); paired bootstrap with at least 1,000 resamples and seed variance (Sun [2606.12160](https://arxiv.org/abs/2606.12160)). | No standard band exists; using the two common ones costs nothing. |
| Steering | Matched random directions, a shuffled vector, and a trivial baseline next to them | Counts in print: 3 per layer (Brzezinka [2607.13568](https://arxiv.org/abs/2607.13568)), 10 (Liu [2605.05715](https://arxiv.org/abs/2605.05715)), 39 (Aluguvelly, REALM 2026). | Beating a random bank is necessary, not sufficient. |
| Steering | A sampling baseline at the same number of forward passes | "Beat temperature and top-p sweeps under matched conditions" (Sun's checklist). | A random push may act like sampling a different start (note d). |
| Steering | A positive control that the hook works; multiple-comparison correction; the smallest detectable effect | Liu [2605.05715](https://arxiv.org/abs/2605.05715). | The template for a credible negative steering result. |
| Steering | A general-capability check and an audit of what the changed answers are | Goyal and Daumé [2602.06256](https://arxiv.org/abs/2602.06256); Raj [2611.06001](https://arxiv.org/abs/2611.06001); Vicentino (no arXiv id in the notes). | "Efficacy alone may give a misleadingly optimistic picture." |
| Reference point | Training with a correctness reward | Yang et al. [2605.07153](https://arxiv.org/abs/2605.07153): PopQA +5 to +8 points; needs gold answers and a training run. | The "why not fine-tune" number. Not a baseline for a frozen method. |
| Reference point | Retrieval | Mallen et al.; Soudani et al. [2403.01432](https://arxiv.org/abs/2403.01432). | Without one retrieval number or a clear scope statement the paper invites "why not RAG" (note h). |
| Reference point | Neuron suppression for the author field | Chen et al. [2604.18880](https://arxiv.org/abs/2604.18880): 17.5% to 23.7-24.2% on Qwen2.5-32B. | The same fact type, a 64-layer Qwen, a causal gain on a frozen model (note e). |

---

## 7. Second dataset and second model

### 7.1 The candidates compared

All cells come from note g unless marked. "Inference" marks the agent's own reading.

| Candidate | Rare facts | Popularity signal in the data | Answer form, aliases | Distractors for a recognition test | Published closed-book numbers near our models | Licence, access |
|---|---|---|---|---|---|---|
| **PopQA** (Mallen et al. [2212.10511](https://arxiv.org/abs/2212.10511)) | 14,267 questions in the public file; 1,399 with fewer than 100 monthly views; median 975 views | Yes: `s_pop`, `o_pop` (monthly Wikipedia page views; the month is not stated) | One short answer; `possible_answers` alias list; alias substring match | Not provided. Same-relation objects matched on `o_pop` (inference) | Many (7.3). None for Qwen3-32B | Card states none; the GitHub repository is MIT |
| **EntityQuestions**, the 4 relations of Inside-Out (P26 spouse, P176 manufacturer, P264 record label, P50 author) ([2109.08535](https://arxiv.org/abs/2109.08535)) | About 1,700-1,770 test questions after filtering; greedy accuracy of 8B models about 21% | No field; must be added (hyperlink counts or page views) | Single entity; multi-answer questions removed by Inside-Out | Not provided; Inside-Out uses the model's own samples as wrong answers | Llama-3-8B 22.1, Mistral-7B 18.8, Gemma-2-9B 22.7 greedy (Inside-Out Table 1); Qwen3-32B used in Inside-Out Section 4.5 and in Thinking to Recall (curves only) | MIT |
| WiTQA ([2402.13492](https://arxiv.org/abs/2402.13492)) | 14,837 questions, binned down to subject-relation count 1-5 | Yes: subject count, subject-relation count, page views | Aliases of all valid objects | Not provided | Only in figures | CC BY-SA 4.0 |
| Head-to-Tail ([2308.10168](https://arxiv.org/abs/2308.10168)) | 18,171 questions; Academics domain 2,946 (MAG, DBLP) | Yes by construction (head, torso, tail) | Short answers; LLM judge | Not provided | Llama 2 70B 11.8 overall, 6.1 tail; old models only | Scripts only, CC BY-NC 4.0; data must be rebuilt and will differ |
| WikiProfile ([2602.14080](https://arxiv.org/abs/2602.14080)) | 2,150 facts; bottom vs top 20% by page views | Yes | Single object; Gemini autorater | **Yes**: 3 same-type distractors per question, direct and reverse | Gemma3 1B-27B only among open models | CC BY-SA 4.0, Hugging Face |
| SimpleQA / SimpleQA Verified ([2411.04368](https://arxiv.org/abs/2411.04368), [2509.07968](https://arxiv.org/abs/2509.07968)) | 4,326 / 1,000 hard questions | None | Single answer; LLM grader with "not attempted" | Not provided | Frontier models; Qwen3-32B in Thinking to Recall (curves) | simple-evals GitHub / Kaggle |
| QAMPARI, list answers ([2205.12665](https://arxiv.org/abs/2205.12665)) | 2,000 dev + test, at least 5 answers each (mean 13.23) | None | Sets with Wikidata aliases; precision, recall, F1 | Not provided | text-davinci-003 closed-book F1 13.8 | Project page |
| LM-KBC 2026, set answers (ACL Anthology [2026.akbc-1.28](https://aclanthology.org/2026.akbc-1.28/); note f) | 6 Wikidata relations with well-known subjects; answers are sets of 0 to many objects | Not stated in the note | Sets; macro-F1 | Not stated | Open models up to 32B: baseline 0.313 (Qwen3.5-9B, validation), winner 0.7060 | Shared task |
| Dreaming Up Authors, ours now ([2611.23530](https://arxiv.org/abs/2611.23530)) | 9,108 papers, 13 citation bins | Yes: citation count | List of 1-20 names; L1-L4 matcher | Three kinds in the release | GPT-4o, DeepSeek-R1, Claude Sonnet 4.5 | No licence stated |

Other sets the notes name as usable, with less detail: LongTailQA (about 6.5k disambiguated long-tail questions drawn from PopQA, EntityQuestions and WiTQA; MIT; notes f, g); ListQA (9,045 questions with lists of 3-10 items; NeurIPS 2026 poster, no arXiv id; notes a, b); TriviaQA + NQ-Open + WebQuestions, to line up with Sok et al.'s Appendix H (13,635 questions; note b); the title-to-director and song-to-performer sets of Ni et al. ([2505.17537](https://arxiv.org/abs/2505.17537); note c); PreciseWikiQA with 10 difficulty levels (note d); YAGO-QA (note b).

The agents' suggestions differ only in order, and all are inferences: note g suggests PopQA first (full set and long-tail subset, per relation), then EntityQuestions on the four relations with Inside-Out's filters, then WikiProfile as a small check of the recognition label. Notes a, h and i point to EntityQuestions P50 or PopQA; note f to EntityQuestions or SimpleQA-Verified. Note b adds TriviaQA and NQ. PopQA and EntityQuestions are single-answer sets; they serve the "any fact" claim, and our authorship set stays the list-valued testbed.

### 7.2 PopQA: the facts needed to run on it

| Item | Fact (their claim; note g, FULL TEXT of the paper and the dataset card) |
|---|---|
| Size | 14,267 rows in the Hugging Face file, one split called `test`. The paper's Appendix B says 14,282 questions were run on GPT-3 (note a also gives 14,282). |
| Relations (16), with counts | screenwriter 1,999; director 1,999; genre 1,619; producer 1,520; author 1,514; composer 978; country 838; capital 645; place of birth 584; father 570; sport 547; occupation 532; capital of 363; religion 338; mother 187; color 34 |
| Person-name relations | author, director, screenwriter, producer, composer, father, mother: 8,767 questions (note g's count). "Author" means authors of books and other works, usually one name (note a). |
| Guessable relations | Country, sport and color are guessable from the surface (Mallen et al.). Note g adds genre, religion and occupation as small answer vocabularies, where a 4-option test is easy to guess and the top-k first tokens will often contain the answer by chance. |
| Popularity | `s_pop`: min 2, median 975, mean 18,891, max 15.1 million |
| Standard prompt | "Q: <question> A:"; GPT-3 zero-shot; open models with 15 in-context examples, one from each other relation |
| Standard metric | Accuracy; correct if any substring of the output exactly matches any gold answer |
| Two standard forms | The full set, and the "long-tail subset" of 1,399 questions with fewer than 100 monthly views (Self-RAG [2310.11511](https://arxiv.org/abs/2310.11511)) |
| Splits | No official dev split. Precedents: 75/25 random splits repeated 100 times (the PopQA paper); a subject-disjoint 65/15/20 split (KEEN [2406.12673](https://arxiv.org/abs/2406.12673)) |
| Known defect | 8-30% of long-tail questions in PopQA, WiTQA and EntityQuestions name an entity whose name is not unique; removing the ambiguity raises accuracy by up to 24.7% (LongTailQA, LREC 2026, ACL Anthology [2026.lrec-1.405](https://aclanthology.org/2026.lrec-1.405/), no arXiv id; ABSTRACT) |
| Not checked | Whether `possible_answers` lists all valid objects for relations with several true answers (producer, screenwriter) |

### 7.3 Published closed-book numbers for models near ours

The subsets and matching rules differ, so rows are **not comparable across papers**.

| Source (read level) | Dataset and subset | Matching | Model: accuracy % |
|---|---|---|---|
| Mallen et al. [2212.10511](https://arxiv.org/abs/2212.10511) (FULL TEXT) | PopQA full; and the 4,000 least popular | alias substring | GPT-3 davinci-003 about 35; 20B model about 25. Least popular 4,000: 19 (davinci-003), 16 (20B), 15 (6B) |
| Self-RAG [2310.11511](https://arxiv.org/abs/2310.11511) (FULL TEXT, first 100k) | PopQA long-tail, 1,399 | gold answer included in the output | Llama2-7B 14.7; Llama2-13B 14.7; Alpaca-7B 23.6; Alpaca-13B 24.4; ChatGPT 29.3 |
| InstructRAG [2406.13629](https://arxiv.org/abs/2406.13629) (FULL TEXT) | PopQA long-tail, 1,399 | gold answer included | Llama-3-Instruct 8B 22.8; Llama-3-Instruct 70B 28.9 |
| DeCoRe [2410.18860](https://arxiv.org/abs/2410.18860) (FULL TEXT, first 100k; subset size not seen) | PopQA | exact match | Llama3-8B-Instruct 26.64; Llama3-70B-Instruct 40.63 |
| Soudani et al. [2403.01432](https://arxiv.org/abs/2403.01432) (FULL TEXT) | PopQA full | answer is a substring | Llama3-chat 8B 32.5; Mistral 7B about 21 |
| CorVer [2605.29648](https://arxiv.org/abs/2605.29648) (FULL TEXT, first 100k) | PopQA full, 14,267 | two-way substring with aliases | Llama-3.2-3B 18.54; Llama-3.1-8B 31.97; Qwen3-4B 17.73; **Qwen3-8B 21.45** |
| Yang et al. [2605.07153](https://arxiv.org/abs/2605.07153) (FULL TEXT) | PopQA | not stated in the notes | Llama-3.1-8B 23.52; OLMo-2-7B 21.07; Qwen2.5-7B 16.96 (before RL) |
| Inside-Out [2503.15299](https://arxiv.org/abs/2503.15299) (FULL TEXT) | EntityQuestions, 4 relations | exact match, then a judge | Llama-3-8B 22.1; Mistral-7B 18.8; Gemma-2-9B 22.7 |
| Head-to-Tail [2308.10168](https://arxiv.org/abs/2308.10168) (FULL TEXT) | all domains; Academics | ChatGPT judge | Llama 2 70B 11.8 overall, 6.1 tail; GPT-4 Academics 10.0 overall, 3.9 tail |

- **Qwen3-32B:** no closed-book PopQA or EntityQuestions accuracy was found as a plain number (two searches by note g). A PopQA leaderboard lists Qwen3-32B rows of 44.3-64.5, but every one is a retrieval or search setting. Note g's inference: expect our own unsteered number between Qwen3-8B (21.45, full set) and Llama-3-70B (40.63 exact match).
- **Methods on closed-book PopQA:** decoding and steering methods move it by about 0 (best published decoding gain about +0.2 points) or make it worse (ITI 26.64 to 15.63 on Llama-3-8B). Only training-time RL shows gains: Qwen3-8B 21.45 to 27.57, Llama-3.1-8B 31.97 to 36.69 (CorVer); Llama-3.1-8B 23.52 to 31.44 (Yang et al.). Note g's inference: a frozen-model gain of +2 points on PopQA would be larger than anything in DeCoRe's table.

### 7.4 A second model: what the notes say

No note recommends a second model. The facts that bear on the choice:

| Model | Where it has published reference numbers (from the notes) |
|---|---|
| Llama-3.1-8B (instruct) | Sok et al.'s Appendix H is run on it (13,635 questions; greedy 50.0, beam 53.0, 36 starts 52.2, oracle 64.2). PopQA 31.97 (CorVer), 23.52 (Yang). One of Li et al.'s models. |
| Llama-3-8B-Instruct | PopQA 22.8, 26.64, 32.5 by subset and rule; EntityQuestions 22.1; Inside-Out's main model (gap 14%). |
| Llama-3-70B / 3.1-70B | PopQA 28.9 (long-tail), 40.63 (exact match); the gold cue fixes 46.7% of errors (Sok). |
| Qwen3-8B | PopQA 21.45; Li et al. (gain of P(True) over likelihood +1.17); used by Fadeeva et al. and DINCO. |
| Qwen-2.5-32B | Sok et al.: the gold cue fixes 42.9% of errors; TriviaQA 74.8 to 86.9, NQ-Open 37.5 to 54.0, WebQ 46.9 to 58.5 with the gold cue. Chen et al. [2604.18880](https://arxiv.org/abs/2604.18880) study author neurons in Qwen2.5-32B-Instruct (64 layers). |
| Gemma-2-9B, Mistral-7B | Inside-Out (gaps 57% and 48%); EntityQuestions 22.7 and 18.8. |
| Gemma3 up to 27B | The only open family in Calderon et al. |

Two more facts: LM-KBC 2026 found that a base model in completion mode beats its instruction-tuned sibling in chat (0.6836 vs 0.5681); and note f did not check whether a base (not instruction-tuned) Qwen3-32B checkpoint exists.

---

## 8. Corrections to our earlier notes

The earlier files are `report_*.md` and `README.md` in `docs/discussions/literature/`. This table is what the agents wrote; this synthesis did not open the earlier files. "Notes disagree" marks a correction on which the nine notes are not at one.

| Earlier statement (file) | Correction | Source note |
|---|---|---|
| Zhong et al., "Dreaming Up Authors": "No arXiv version found"; "EMNLP 2026 from the filename only" (report_closest_work) | It is arXiv 2611.23530 (submitted 17 Nov 2026), EMNLP 2026 main conference, pages 53827-53863, DOI 10.18653/2026.emnlp-main.2372; authors Sijia Zhong, Tamir Yirga, Yijia Ma, Thai Le, Yifan Hu. Zero citing works on 2026-11-26. **Notes disagree:** note i found no arXiv record (it searched without the author names) and read "Anonymous ACL submission" on the first page of the PDF it fetched; notes a and e did not re-check. Note g fetched the arXiv and ACL Anthology abstract pages (ABSTRACT). | g; i; a |
| Same paper: one multiple-choice construction (implied) | The release supports three distractor constructions: `original` (three random same-field teams of the same size, the main result), `same_field_swap` (one author replaced by a random same-field author), `collaborator_swap` (one non-first author replaced by a collaborator of the first author); it reports raw and chance-corrected accuracy. | g |
| Inside-Out, "Limitation: 7-9B models only" (report_recall_mechanisms) | Outdated. Version 4 (6 Aug 2025) adds Qwen3-32B in Section 4.5, with 200 samples per question. **Notes disagree:** note f read only the abstract page ("three open-weights LLMs") and could not confirm. | a, e, g; f |
| Inside-Out, "the gap persists on Qwen3-32B" (report_closest_work) | True but small: 12.5% relative for Qwen3-32B, against 14% (Llama-3-8B), 48% (Mistral-7B), 57% (Gemma-2-9B). The headline "40%" is the average of the three small models. | a |
| Inside-Out, "9%" in one report and "7.2%" in another | Note a: both are in the paper. 9% (Introduction): the probe ranks the hand-added gold answer above every wrong candidate although 1,000 samples never produced it. 7.2% (Section 4.2): the stricter subset. **Notes disagree:** note h read only the abstract and says the two still disagree and the full text must be opened. | a; h |
| Inside-Out, "re-ranking with the probe gives +12% relative over greedy" (report_hallucination_probes, report_closest_work, report_steering_for_recall) | Confirmed, but in points it is small: greedy 21.2, random 13.3, majority 22.0, likelihood 22.3, probe 23.7, oracle 44.3, probe with the gold answer added by hand 32.0 (Table 1). The probe is 1.7 points above majority. | c, i |
| Orgad et al., "the probe gains up to 30-40 points" when picking among 30 samples (report_hallucination_probes, report_closest_work) | True for some strata only. Over all TriviaQA questions the probe does not beat majority vote (Mistral-7B 0.62 vs 0.65; Llama-8B 0.68 vs 0.68), and it loses where the model is mostly right (0.91 vs 1.00) (Table 13). | c |
| Calderon et al., "25-33% not recalled"; numbers marked unchecked | The paper has both: Introduction 25-33%, Section 5.1 26-34% (11-12% with thinking). Rare vs popular numbers confirmed. Venue now known: ICML 2026 (PMLR v306). 13 models; the only open family is Gemma3; no Qwen. Its "thinking" condition for GPT-4.1 and Gemma3 is chain-of-thought prompting, not a native thinking mode. | a, e, f, h |
| Thinking to Recall, "COLM 2026" (report_reverse_scoring) | **Notes disagree:** note a: the arXiv page (v1, 10 Mar 2026) names no venue, not confirmed. Note f: the Google Research blog says it will be presented at COLM 2026. Note i: from a search-result line only. | a; f; i |
| Thinking to Recall, "+12.2% by preferring clean traces" | It is a simulated expected accuracy when only traces with verified-correct facts are kept (27.9 to 31.3 on SimpleQA-Verified; facts checked with Gemini plus search). Not a method a closed-book model can run alone. | a, h |
| Davidson et al. 2605.27564, "injected facts" | Title: "The Future of Facts: Tracing the Factual Generation-Verification Gap". 150 synthetic facts plus natural experiments on frontier models; includes Qwen3 4B and 14B; a search result shows a NeurIPS 2026 poster page (not fetched). | a |
| Yang et al. 2605.07153, "about 27% relative gain" | Confirmed. Added: no gain on SimpleQA; no popularity analysis; Qwen3 only as Qwen3-30B-A3B on NQ. | a |
| Zhang et al. 2502.16143, "Findings ACL 2025" | The arXiv page names no venue. Not confirmed. | a |
| Chen et al. 2604.18880, "17.5% to 23.7% author accuracy" | Confirmed on the full page: 17.5% to 23.7-24.2%, random ablation 15.3%; probe AUC 0.892-0.935; the significance test is p = 0.062 over five fields. (Note a read only the abstract, which gives no percentages.) | e; a |
| report_steering_for_recall, gap 5: "self-verification: keep only sampled names that the model's own MC check accepts", listed as an open idea | Not open as an idea: Ren et al. 2023, Self-[In]Correct and Li et al. 2026 did it for single answers. Open only for name lists. | i |
| report_closest_work Q6 item 8 and report_steering_for_recall Q3 item 5: the rank of the gold first-name token, as an open measurement | Now published for single-entity answers (Sok et al. Table 24; Wen et al. Fig. 3). | i |
| report_closest_work Q2: "re-rank samples by MC, P(True), PMI or log P(title given authors)" as cheap options | Evidence since then: PMI did worse than mean log-likelihood for selection (Li et al. 2026); domain-conditional PMI hurts instruction-tuned models when options are shown (Wiegreffe et al. [2305.14596](https://arxiv.org/abs/2305.14596): 63.77 with listed options vs 54.04); multiple-choice self-selection is not better than a random own sample for most models (Jiang et al.). | c |
| report_closest_work: Kadavath et al., "P(True) is calibrated" | Weak across questions (worst score for PaLM in Cole et al.; "mostly no better than random" for 7-12B open models in Vashurin et al.), useful within a question (best of four scores in Taubenfeld et al.; better than likelihood in 7 of 9 models in Li et al.). | c |
| report_reverse_scoring: "not found: reverse scoring for closed-book entity recall" | Closest found now: InterrogateLLM ([2403.02889](https://arxiv.org/abs/2403.02889)) rebuilds the question from the answer; its "Books" set is title to author and year (Llama-2-7B AUC 0.822 vs SelfCheckGPT 0.784). It detects; it does not rerank. Note b adds a reverse-order language model that beats forward likelihood for reranking ([2412.02626](https://arxiv.org/abs/2412.02626), needs a separately trained model). | c, b |
| README: "no published work uses steering to make a model state facts it recognises" | Still holds for steering on 2026-11-26 (note d). But two 2026 papers work on the same gap with decoding: Sok et al. and Li et al. | c, d |
| Earlier reports: "first-token bottleneck" and "tip-of-the-tongue first letter" listed as open gaps with no direct literature | Now the main claim of Sok et al. 2026 and Yeom et al. 2026. No longer a gap. | e, h |
| report_recall_mechanisms: "I found no study of how a multi-token name is generated during factual recall" | Still no circuit study. Now there are output-side studies: Gupta et al. [2510.18871](https://arxiv.org/abs/2510.18871) (the layer of each answer token), Sok, Yeom, Ruscio and Thompson. | e |
| Earlier reports: "nobody has probed the decision point before a name" | Yeom et al.: detection of a coming error is at chance two or more steps before the answer step. Kumaran et al. [2603.17839](https://arxiv.org/abs/2603.17839) and Luo et al. [2601.07422](https://arxiv.org/abs/2601.07422): the signal is formed from the answer tokens. | e |
| Earlier reports did not have Yan and Jia 2502.20475 | Read in full; the only mechanistic study of list answers from memory. | e |
| BiPO numbers "not extracted" (earlier steering reports) | The TruthfulQA and hallucination results are only in figures. Hallucination is tested by open-ended generation scored by GPT-4 on the "unprompted hallucination" data of Rimsky et al., not on closed-book recall. TruthfulQA is scored as multiple choice. No random-vector control found in the text read. No venue on the page. | d |
| Casademunt et al. 2026, "only the agent's summary seen" | Read now (Table 1). The earlier numbers were right (44.9 to 61.8 with steering; 72.3 with 16-shot prompting). New: the vector is a generic "honesty" difference of means; no random-vector control is mentioned; SAE-based elicitation was "largely ineffective". | d |
| Roy et al. 2026, "only rough text from the PDF" | Title "Detection Without Correction: A Robust Asymmetry in Activation-Based Hallucination Probing", arXiv 2604.13068, v2 of 9 May 2026, no venue; 7 models from 117M to 7B. | d |
| Venues marked UNVERIFIED in the steering reports | Tan et al.: confirmed NeurIPS 2024 poster. Braun et al. 2505.24859: Findings of EACL 2026. Mean-centring (2312.03813), Im and Li (2502.02716), SADI (2410.12299), TruthFlow (2502.04556): the arXiv pages list no venue. MoSV: still abstract only (ICML 2026 workshop poster). ICV, Obeso et al., LRE: not checked. | d |
| Zhao, Hooi, Ng 2509.06861, "ICLR 2026 workshop" | Its arXiv page now says COLM 2026. | f |
| RECITE's gains (implied large) | Real but small for strong models on single-hop questions (PaLM-62B TriviaQA 65.38 to 65.84), and the numbers use 20 sampled recitations with a majority vote, not one recitation. | f |
| Li et al. 2024 (generator-validator consistency): fine-tuning "improved generation by 16%" | 16% is the average over six tasks (Section 6.3 says 14%). On closed-book QA the generator moved 0.663 to 0.675 exact match and stayed below plain self-training (0.684). Weak evidence that training turns factual recognition into recall. | h |
| Idea "part-list cuing: humans recall the rest worse" | Confirmed as a medium-sized effect (Pepe et al. 2023, 109 samples), but it reverses to a benefit when the memory is hard to reach (Lehmer and Bäuml 2018). | h |
| Kandpal et al.: the scale needed for the tail | The body says about 10^18 parameters (Section 4.2); the introduction says "one quadrillion" (as the fetch reported). Quote the section. | h |
| Hart 1965's procedure "from summaries" | Still from a summary (Mazancieux et al. 2020); only the citation record was fetched. | h |
| Not re-checked by anyone | Hernandez et al.'s (LRE) numbers, Chughtai et al.'s model and prompt count, the psychology primary sources, and every other item marked UNVERIFIED in the first read. | e, i |

---

## 9. Papers to read in full

Merged from the nine "ten papers" lists and ranked by how many lists name a paper and how high. At most 25. Each line says why.

| # | Paper | arXiv id | Why |
|---|---|---|---|
| 1 | Sok et al. 2026, "On the Tip of the Tongue: First-Token Cueing" | [2610.23400](https://arxiv.org/abs/2610.23400) | The closest paper to every part. Read Section 6, Tables 1, 2, 6, 14, 15, 24 and Appendices E, G, H, I in the PDF. Named by 8 lists. |
| 2 | Li et al. 2026, "Knowing Is Not Choosing" | [2609.33142](https://arxiv.org/abs/2609.33142) | Coverage, ranking, selection on Qwen3 models; the low-prior result on which the notes disagree (Table 25); the baselines and the entity-masking control. |
| 3 | Gekhman et al. 2025, "Inside-Out" | [2503.15299](https://arxiv.org/abs/2503.15299) | Section 4.5 (Qwen3-32B), Figure 2 (P50), Appendix A.4-A.6 (probe controls, not read), and the 9% vs 7.2% question. Named by 5 lists. |
| 4 | Wang and Zhou 2024, CoT-decoding | [2402.10200](https://arxiv.org/abs/2402.10200) | The operation and its selector; check the table numbers and anything on duplicate tokens. |
| 5 | Ren et al. 2023, "Sample and Select" | [2312.09300](https://arxiv.org/abs/2312.09300) | The multiple-choice selector with "none of the above" and order averaging. |
| 6 | Jiang et al., "Self-[In]Correct" | [2404.04298](https://arxiv.org/abs/2404.04298) | The negative result for the same selector, and the easy-distractor test (end of Appendix G not read). |
| 7 | Gekhman et al. 2026, "Thinking to Recall" | [2603.09906](https://arxiv.org/abs/2603.09906) | The thinking baseline on Qwen3-32B; read Figures 1, 2, 6 for the numbers the text lacks. |
| 8 | Calderon et al. 2026, "Empty Shelves or Lost Keys?" | [2602.14080](https://arxiv.org/abs/2602.14080) | The encoded-recalled-recognised design by popularity; the Gemma3 scaling; the distractor construction. Appendices not read. |
| 9 | Yeom et al. 2026, "Hallucination as Commitment Failure" | [2605.22007](https://arxiv.org/abs/2605.22007) | First-token failures against later divergence; the cluster-argmax test. Appendices G-O not read. |
| 10 | Ruscio and Thompson 2026, "Why LLMs Hallucinate Answers They Can Decode" | [2603.13911](https://arxiv.org/abs/2603.13911) | First token repaired, answer still wrong on PopQA; the read and transfer tests. |
| 11 | Tao et al., "Mining the Submerged Knowledge" | [2412.20846](https://arxiv.org/abs/2412.20846) | Hits@k by head, torso, tail and the filter decoding; read with its loose matching rule in mind. |
| 12 | Zhong et al. 2026, "Dreaming Up Authors", the published version | [2611.23530](https://arxiv.org/abs/2611.23530) | Check what changed against the anonymous PDF we read, and the two harder distractor constructions. Also settles the disagreement between notes g and i. |
| 13 | Mallen et al. 2023, PopQA | [2212.10511](https://arxiv.org/abs/2212.10511) | The figures by popularity bin and per relation, which no agent could read. |
| 14 | Yang et al. 2026, "RL Unlocks Parametric Knowledge" | [2605.07153](https://arxiv.org/abs/2605.07153) | The training route with pass@k analysis; the number a reviewer will put next to ours. |
| 15 | Davidson et al. 2026, "The Future of Facts" | [2605.27564](https://arxiv.org/abs/2605.27564) | Verification before generation by exposure; the chance correction; affirmation bias. Second half not read. |
| 16 | Liu 2026, "Decodable but Not Corrected" | [2605.05715](https://arxiv.org/abs/2605.05715) | The template for a credible negative steering result, with diagnostics. |
| 17 | Casademunt et al. 2026, censored LLMs | [2603.05494](https://arxiv.org/abs/2603.05494) | Same model as ours; the prompting baselines that beat steering. Appendices not read. |
| 18 | Yan and Jia 2025, "Promote, Suppress, Iterate" | [2502.20475](https://arxiv.org/abs/2502.20475) | The only mechanism paper on list answers. |
| 19 | Kalo et al. 2026, LM-KBC 2026 summary, with Lazzaroni et al. 2026 | no arXiv id in the notes; ACL Anthology [2026.akbc-1.28](https://aclanthology.org/2026.akbc-1.28/), [2026.akbc-1.45](https://aclanthology.org/2026.akbc-1.45/) | The closest public task (frozen models up to 32B, set answers) and 30+ negative results on verification. |
| 20 | Gema et al. 2024, DeCoRe | [2410.18860](https://arxiv.org/abs/2410.18860) | Table 2 and its protocol: the only table of decoding and steering baselines on closed-book PopQA. |
| 21 | Fadeeva et al., "Don't Throw Away Your Beams" | [2512.09538](https://arxiv.org/abs/2512.09538) | Beam search as the candidate pool; the duplicate analysis. |
| 22 | Wen et al. 2026, "The Benchmark Illusion" | [2606.17609](https://arxiv.org/abs/2606.17609) | "Recognition-only errors", the gold first-token rank, recovery by search. |
| 23 | Cheang et al. 2025, "Do LLMs Really Know What They Don't Know?" | [2510.09033](https://arxiv.org/abs/2510.09033) | Why probes and scores fail on plausible wrong answers. |
| 24 | Thirukovalluru et al. 2024, Atomic Self-Consistency | [2405.13131](https://arxiv.org/abs/2405.13131) | Item-level voting and merging for list answers. |
| 25 | Gekhman et al. 2024, SliCK | [2405.05904](https://arxiv.org/abs/2405.05904) | The sampling-based knowledge categories on EntityQuestions; what fine-tuning does to weakly known facts. |

Next in line (named by one list each, not ranked): LUMOS [2610.02902](https://arxiv.org/abs/2610.02902); Orgad et al. [2410.02707](https://arxiv.org/abs/2410.02707); Zheng et al. [2309.03882](https://arxiv.org/abs/2309.03882); Ni et al. [2505.17537](https://arxiv.org/abs/2505.17537); Soudani et al. [2403.01432](https://arxiv.org/abs/2403.01432); Li et al. 2023 [2310.01846](https://arxiv.org/abs/2310.01846); KeyNavi [2410.02284](https://arxiv.org/abs/2410.02284); GCoT-decoding [2604.06794](https://arxiv.org/abs/2604.06794); Farahani et al. [2601.12075](https://arxiv.org/abs/2601.12075); Yu et al. [2403.18167](https://arxiv.org/abs/2403.18167); RECITE [2210.01296](https://arxiv.org/abs/2210.01296); Head-to-Tail [2308.10168](https://arxiv.org/abs/2308.10168); and, for the human-memory framing, Watkins and Gardiner 1979 with Jacoby and Hollingshead 1990, and Tulving and Thomson 1973 with Schwartz and Metcalfe 2011 (journal articles, no arXiv ids; library access needed).

---

## 10. Ideas the agents listed

**These are the agents' inferences. They are not decisions and not recommendations.** No agent checked them against our run files. Most agents stated each idea for any fact (subject, relation, answer); ideas that fit only list answers or only the authorship testbed are marked. The letters show which notes listed the idea.

### Reporting

1. Report coverage (a correct candidate is in the pool), conversion (the selector picks it) and accuracy apart, for every method (a, c, f, h, i).
2. Split questions into "gold first token among the forced starts" and "not" (a, h).
3. Report our rank table in Sok et al.'s bins (1, 2-5, 6-50, 51-1,000, above 1,000) with "fixed by the cue" per bin (e).
4. Run the gold first-token cue on every question and give our gain as a share of the cue-recoverable errors (h).
5. Report pass@k of the plain model (100 samples) next to our method (b, g).
6. Give every number by popularity bin; no paper has this table for first-token rank, coverage, conversion, selectors or prompt baselines (a, b, c, f).
7. Use three outcomes per question (right, wrong, no answer); for lists add per-question recall thresholds (g).
8. State the ceiling: part of the recognition signal is not stored knowledge (a, h).
9. Count the two "criticism" cells: recalled but not recognised; greedy right and selection makes it wrong (h).
10. Cluster the bootstrap by subject entity on PopQA and state the number of clusters (g).

### The selector

11. Compare selectors on the same forced-start pool: total log-probability, continuation log-probability, continuation entropy, CoT-decoding's margin, a vote, the model's free choice, P(True), and the multiple choice (b, c, f, h, i).
12. Gate the selector: use it only when the pool has no clear majority (c).
13. Fewer, cleaner options: merge equivalent candidates, add "none of the above", and for pools above 8 run a small tournament instead of one long prompt (c).
14. Remove the option prior instead of averaging two orders (estimate it once and divide it out, or use cyclic orders) (c).
15. Normalise yes/no checks over the pool; combine with frequency as a weighted vote (c).
16. A probe as one more score, not as the method; ensemble it with an output score (c, e).
17. Prior correction with another prior: how often the model writes this answer for other subjects of the same relation, or the "asked for a wrong answer" prior (c).
18. Use the continuation confidence of a start against the median of the other starts as a selector feature (c).

### The proposal step

19. Branch again after the first token: at the first low-confidence position of each continuation (a, b). For list answers, branch at the start of every item (a, b; fits lists only).
20. Branch at the first token that carries the answer, not at the first token written; or use two-token starts where the first token is a short piece (e, h).
21. A fixed, model-independent candidate set: the best token for each of 36 first characters (a, f).
22. Reach deeper ranks with the same budget: sparse ranks, or one start per surface-form cluster (b).
23. Spend starts only where the first token is uncertain (first-token entropy); skip the candidate step when it is confident (a, b, h).
24. Pool candidates from complementary views (forced starts, completion format, recite-then-answer, a paraphrase, thinking on), then choose once (f).
25. Test candidates by prompting ("give k answers", "an answer other than X") as a cheap rival (b).

### List answers

26. Select items, not whole answers: vote per item over the pool, keep items above a threshold, merge (b, c; fits lists only).
27. Look at suppression of names already written, and at whether co-authors are promoted by the title or by the first author's name (d, e; fits lists only. Note e marks its part as a note on the authorship testbed, not a method direction).

### Controls

28. A question-blind baseline: force the k first tokens that are most common over all questions of the relation (a, c).
29. Mask the subject in the selector; test single-name swaps as distractors (a, c).
30. Add Sok et al.'s three controls to the forced-first-token result: random token, plausible wrong token, matched-prior pairing (e, f).
31. Options-only multiple choice, an answer-length control, and a check that the read-out letter matches what the model writes (c).
32. Check the recognition label on the `collaborator_swap` distractors of Zhong et al. (g).
33. Show that recognition of the chosen candidate is not just familiarity with the question (h).

### Datasets and baselines

34. PopQA in both standard forms, per relation, with the person-answer relations as the main group and DisambPopQA as a robustness column (a, g).
35. EntityQuestions P26, P176, P264, P50 with Inside-Out's filters; add page views for bands (a, f, g, i).
36. TriviaQA and NQ, to line up with Sok et al.'s Appendix H (b).
37. Label "known" on the second dataset in two ways, multiple choice and SliCK's sampling categories (g).
38. Add the missing arms to the coverage curve: beam search with all beams as the pool, diverse beam search, duplicate-free sampling, at 8, 16, 32 (b, i).
39. A prompt-baseline recipe on Qwen3-32B by citation bin: zero-shot chat; 5 same-relation demonstrations; the same as a completion without the chat template; recite-then-answer; thinking on; 3 to 5 formats with a per-name vote (f).
40. Show layer-contrast decoding (DoLa) even though about zero is expected; add late-layer baselines (subtract the last MLP's mean output, scale the final norm's bias, cluster-argmax) (b, e, g).

### Prompting

41. Factual priming with thinking off: ask for related facts first, drop primings that fail a self-check, then answer (f).
42. Format reinstatement: test the question against a source-like completion for the same fact (f).

### Steering

43. Test whether random-direction rescues are first-token changes, and whether the same items are rescued by sampling (d).
44. Move the push to the subject tokens in early layers (d).
45. A per-item push computed from the item, not a shared vector (d).
46. Optimise the push at test time with the model's own recognition score as the reward (d).
47. A head-level two-run intervention (JUICE), by popularity bin (d).
48. If the result stays negative, write it as "recognised, decodable, not correctable", with Liu's diagnostics, an audit of the changed answers, and a trivial baseline next to the random bank (d).
49. Before any new steering claim, add: 16-shot prompting, answer prefill, completion without the chat template, thinking on, sampling at the same number of forward passes, majority vote (d).

### Mechanism and positioning

50. A per-fact diagnosis of retrieval failure against decoding failure built from the published tests (e).
51. Introduce "propose, then recognise" as the generate-recognise account of recall turned into an algorithm, worded as an old and useful model, not a settled theory (h).
52. Explain the tail by two thresholds: with more exposures, verification crosses its threshold before generation, so the recognised-not-recalled set should be largest in the middle citation bins (h).
53. Present recognition as the trigger for retrieval: "no candidate is recognised" tells adaptive retrieval when it is needed (h).
54. Distil afterwards: use the frozen method's chosen answers as labels, fine-tune, and compare with RL on the same facts (h).
55. Three things that could be claimed as new, each as an empirical result and not as a new algorithm: the combination with a controlled comparison; an answer to Sok et al.'s open question; the setting (i).

---

## How the picture changed

Before this survey the open questions in our notes were "is there a first-token bottleneck?" and "can self-verification pick the right names?". Both now have published answers for single short answers: yes for the bottleneck, and mostly no for self-selection by likelihood or by a yes/no check. So the weight of the paper moves from the operation to the experiment: the same pool, several selectors, equal budget, coverage and conversion reported apart, on a population and an answer type that nobody has tested. The literature also names the result that would matter most either way: whether a recognition question beats likelihood at choosing among the model's own starts.

The second change is the size of the claim the evidence allows. Published work bounds it from two sides: a right first token leaves many answers wrong, and part of what a model "recognises" may not be stored. Several notes say the same three things about scope: claim the recognised set only; show the result next to thinking mode, beam search and equal-budget sampling; repeat it on one public single-answer set. These are the agents' readings, not decisions.

---

## Appendix: where the nine notes disagree with each other

| Topic | Version 1 | Version 2 | Comment |
|---|---|---|---|
| Public record of "Dreaming Up Authors" | Note g: arXiv 2611.23530, EMNLP 2026 main conference, with DOI and page numbers (abstract pages fetched). | Note i: no arXiv record found; the fetched PDF's first page says "Anonymous ACL submission"; "EMNLP 2026" only in the file name. Notes a and e: not re-checked. | Note i searched without the author names (its planned search with them did not run). Open the arXiv page to settle it. |
| Li et al. 2026, gain of verification by relation type | Notes a, c: +7.86 points in high-prior relations, +0.96 in the other six. | Note i: +10.04 in high-prior relations, +1.28 in low-prior relations (Table 25). | Both say the gain is near zero on low-prior, name-valued relations. Possibly two tables or two correctness rules. |
| Li et al. 2026, number of questions | Notes a, i, and note c's paper entry: 600 questions over 489 entities. | Note c's answer to its question 1: 541 fresh Wikidata questions. | |
| Calderon et al., share of non-encoded facts that thinking recovers | Note a: 5-15%. | Notes e, f, h: 5-20%. | The paper is also inconsistent on another number (25-33% vs 26-34%), as notes a and h report. |
| Calderon et al., popular-rare recall gap | Notes a, h: 21.3 points (84.6 vs 63.3). | Notes f, h: "narrows from 21.4 to 12.5" with thinking. | A rounding or section difference. |
| Inside-Out, 9% vs 7.2% | Note a: both are in the paper (Introduction; Section 4.2, a stricter subset). | Note h: the abstract states neither; the two earlier notes still disagree. | Note a read the full text; note h only the abstract. |
| Inside-Out on Qwen3-32B | Notes a, e, g: Section 4.5, 200 samples, gap 12.5%. | Note f: the abstract page says only "three open-weights LLMs"; not confirmed. | Note f read only the abstract page. |
| Inside-Out, questions with no correct sample | Notes a, e, g, i: in 56% of questions all 1,000 samples are wrong. | Note i also writes that the gold answer had to be added by hand in 64% of questions. | One note, two numbers; check the paper. |
| Thinking to Recall, venue | Note a: the arXiv page names no venue. | Note f: the Google Research blog says COLM 2026. Note i: COLM 2026 from a search-result line. | |
| Thinking to Recall, P50 among its EntityQuestions relations | Notes a, g: yes (250 questions each of P176, P264, P50, P26). | Note f: the fetch did not confirm it. | |
| Sok et al., gain of the gold-free search over greedy | Notes a, c, h, i: +2.1 exact match. | Note b: +2.2. | All notes give the same end points (50.0 and 52.2). |
| Sok et al., what sampled chain of thought (pass@16) recovers | Notes a, d, h, i: 77% (8B) and 62% (70B) of the cue-recoverable errors. | Notes b, f: 59% (8B) and 47% (70B) of baseline (greedy) errors. | Different denominators; both can be right. |
| Sok et al., AUROC of first-token entropy for correctness | Note e: 0.63-0.83 (Qwen-2.5-32B 0.761). Note f: 0.75-0.83 for the largest models (Table 23). | Notes b, h: about 0.6-0.85. | |
| Sok et al., how much was read | Notes a, b, c, e, f, h, i: the whole page or both halves, Appendix H included. | Note d: first 100,000 characters; Appendix H not read. | |
| CoT-decoding, table numbers | Note i: Mistral GSM8K numbers in Table 4; log-probability ranking in Table 2; comparison at equal paths in Tables 3, 4. | Note b: Mistral GSM8K numbers in Table 1; self-consistency comparison in Table 3; log-probability ranking in Table 2 (PaLM-2 L, top-100 GSM8K). Note c: Tables 3-4. | The numbers agree; the table labels do not. |
| CoT-decoding, read level | Notes b, c, i: FULL TEXT. | Notes a, e: ABSTRACT only (the HTML page gave no body). | |
| Chen et al. 2604.18880, "17.5% to 23.7%" | Note e: confirmed on the full page (23.7-24.2%; p = 0.062). | Note a: the abstract gives no percentages; not confirmed. | Note e read the full text. |
| PopQA size | Note a (and the paper's Appendix B): 14,282. | Note g: 14,267 rows in the public file. | Note g explains both. |
| Venues of Ren et al. 2312.09300 and Zheng et al. 2309.03882 | Note i: Ren et al. at a NeurIPS 2023 workshop (PMLR v239), from search-result lines. Note g: Zheng et al. is an ICLR 2024 spotlight. | Note c: neither venue is on the arXiv page. | |
| Yang et al. 2605.07153, which Qwen models | Note a: Qwen3 only as Qwen3-30B-A3B on NQ. | Note h: also Qwen2.5-14B, 32B and 72B on NQ. | Not in conflict; note h lists more. |
