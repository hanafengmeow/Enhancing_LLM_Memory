# Decoding-time methods that change which answer a frozen model writes (survey B, 2026-11-26)

**Status:** literature notes from one research agent, not decisions. Nobody re-checked the papers afterwards.

**How to read this file**
- Scope: methods that work on the output distribution only (no weight change, no hidden-state push). Papers already in
  `../README.md`, `../report_closest_work.md`, `../report_reverse_scoring.md` are not repeated; they are named only where
  this survey adds or corrects something.
- Read level per paper: **FULL TEXT** (the paper's HTML or a markdown copy was fetched and read through the fetch tool),
  **ABSTRACT** (only the arXiv or conference abstract page), **SNIPPET** (only a search-result summary).
- Every number is **their claim**. The fetch tool passes each page through a small reader model, so I never saw raw
  text: any number that goes into our paper must be checked against the PDF first. Long pages were read up to
  100,000 characters unless a second fetch is noted.
- "Relation to us" uses one of: same operation as ours | baseline we must compare with | supports | contradicts |
  dataset we could use | background.
- "Forced starts" below means our operation: take the k most likely distinct first answer tokens, force each, continue
  greedily, then select one candidate.
- Web search stopped working near the end (the session's shared search limit was reached). Three planned queries were
  not run; they are listed in "Searches run".

---

## Key question 1. Has anyone published "force each of the top-k distinct first answer tokens, continue greedily, then select" for closed-book factual recall?

### Takeaway
Yes, in part, and very recently. Sok et al. (arXiv 2610.23400, 16 Oct 2026) apply first-step branching to closed-book
factual QA: an oracle over every first token in the top-p 0.95 mass, and a gold-free search over 36 forced starts with
a log-probability selector, compared with beam search and self-consistency. Their gain from selection is small
(+2.2 EM points) and they conclude the model cannot pick the right start by itself. Nobody I found uses the model's own
multiple-choice question as the selector over forced starts, reports it by entity popularity, on list answers, or on a
"recognised but not recalled" cohort.

### Cited findings
- CoT-decoding (Wang and Zhou) branches only at the first decoding position on the top-k tokens (default k = 10),
  continues each path greedily, and picks by the answer-confidence gap Delta; its tasks are math, symbolic tasks and
  "year parity" (is a celebrity's birth year even or odd), which needs a recalled fact but is scored as even/odd. No
  open factual-recall task is tested. — [Hugging Face markdown copy of 2402.10200](https://huggingface.co/papers/2402.10200.md)
- Sok et al. say their "first-token oracle" applies Wang and Zhou's branching to factual answers: for each question,
  prefill every first token in the top-p 0.95 mass at the first answer position, complete each greedily, count the
  question as solved if any completion is correct (Section 6.1, Table 1). — [arXiv 2610.23400 HTML](https://arxiv.org/html/2610.23400)
- Their gold-free search (Appendix H; Llama-3.1 8B; TriviaQA + NQ-Open + WebQuestions, 13,635 questions, strict EM):
  for each of 36 characters (A-Z, 0-9) force the most likely token that starts with it, continue greedily, select by
  total log probability or by continuation log probability. Results: greedy 50.0, beam search width 8 53.0,
  self-consistency with 16 samples (T 0.7, top-p 0.95) 51.6, 36 starts + total log-prob 52.2, 36 starts + continuation
  log-prob 45.7, any of the 36 candidates correct (oracle) 64.2, gold first token 64.9. — [arXiv 2610.23400 HTML, second half](https://arxiv.org/html/2610.23400)
- They state that choosing among starts "will need evidence from outside the model, such as retrieval" (Section 7) and
  that whether inference-time methods recover the cueing gain without the gold answer "remains open". No P(True),
  yes/no or multiple-choice self-judgement of candidates is tried. — [arXiv 2610.23400 HTML](https://arxiv.org/html/2610.23400)
- Tao et al. (ICLR 2026 per a search listing) define Hits@k (the gold answer is among the top-k first-position tokens)
  and a filter decoding: when the model says "unsure", drop uninformative tokens from the ranked list, take the first
  informative token, append it and run the model again. One forced start, no selection among several. — [arXiv 2412.20846v2 HTML](https://arxiv.org/html/2412.20846v2)
- Yeom et al. test "cluster-argmax" over the top-50 first tokens (group surface forms of one answer, take the heaviest
  group): it recovers 5.7% and 6.7% of first-token selection failures on two base models and 2.4% and 1.8% on their
  instruction-tuned versions (Appendix E). — [arXiv 2605.22007 HTML](https://arxiv.org/html/2605.22007)
- Peng et al. (KeyNavi, ICLR 2025 per a search listing) use "decode each of the top-50 first tokens to a full answer"
  as the existing baseline for knowledge probing on list requests ("Please show me some [CATEGORY]"). — [arXiv 2410.02284 HTML](https://arxiv.org/html/2410.02284)
- GCoT-decoding extends CoT-decoding to free-form QA: first tokens at Fibonacci ranks (1, 2, 3, 5, 8, ...), greedy
  continuation, backtracking at low-confidence points, semantic clustering of answers; evaluated on SQuAD, BARQA and
  Auto Categorization, not on closed-book recall. — [arXiv 2604.06794 HTML](https://arxiv.org/html/2604.06794)
- Ren et al. turn selection among sampled answers into a multiple-choice question for the same model ("sample and
  select", with an optional "none of the above"); TruthfulQA and TL;DR, PaLM-2 and GPT-3. — [arXiv 2312.09300](https://arxiv.org/abs/2312.09300)
- The Semantic Scholar list of papers citing 2402.10200 (about 321 titles, screened by title only) shows one paper that
  applies first-token branching to factual recall: 2610.23400. — [Semantic Scholar citations API](https://api.semanticscholar.org/graph/v1/paper/arXiv:2402.10200/citations?fields=title,year,externalIds&limit=500)

### Inferences
- The operation itself is no longer new for factual QA (Sok et al. Section 6.1 and Appendix H; KeyNavi's baseline). What
  is not published, as far as I found: (1) the model's own multiple-choice choice as the selector over forced starts;
  (2) top-k distinct tokens by rank with strip + lowercase de-duplication (Sok et al. use one token per first
  character, or the top-p set); (3) results on long-tail items, on list answers, or on a cohort defined by recognition.
- Sok et al.'s negative result is about likelihood selectors. Our "choice" selector is a different kind of evidence
  (recognition). If it beats log-prob selection at equal pool size, that directly answers their open question; if it
  does not, their conclusion ("needs outside evidence") stands for us too.

### Gaps
- I could not run a last search for "multiple-choice self-selection over top-k forced starts" (search limit). Absence
  is therefore "not found in about 30 queries and one citation list", not "does not exist".
- The citation list was screened by title; a paper that uses first-token branching for facts under an unrelated title
  would be missed. Google Scholar's "cited by" page was not fetched.

---

## Key question 2. What is known about equal-budget comparisons of branching vs sampling vs beam search for covering the correct answer (oracle recall at k)?

### Takeaway
Very little, and nothing at equal k on closed-book facts. The closest numbers: 36 forced starts cover the right answer
for 64.2% of questions against 50.0% for greedy (Sok et al.), but they give no oracle number for beam or for samples.
Other work shows why sampling covers poorly (duplicates, low probability of rank-20 tokens) without measuring recall of
the gold answer.

### Cited findings
- Sok et al., Appendix H: oracle "any of 36 candidates" 64.2 EM vs greedy 50.0; on questions whose greedy first
  character is wrong, 41.7 vs 12.1. Budgets differ (36 starts, beam 8, 16 samples) and no oracle is given for beam or
  samples. — [arXiv 2610.23400 HTML, second half](https://arxiv.org/html/2610.23400)
- Sok et al., Section 6.1: pass@16 over sampled chain-of-thought answers recovers 59% (Llama-3.1 8B) and 47% (70B) of
  greedy errors; pass@16 over sampled direct answers "stays below cueing". — [arXiv 2610.23400 HTML](https://arxiv.org/html/2610.23400)
- Sok et al., rank of the gold first token among greedy errors (mean of 16 models): rank 1 7.4%, ranks 2-5 21.6%,
  6-50 30.0%, 51-1,000 27.4%, beyond 1,000 13.6%; the gold cue fixes 65.5% of errors at ranks 2-5 and 30.3% beyond
  1,000. — [arXiv 2610.23400 HTML, second half](https://arxiv.org/html/2610.23400)
- CoT-decoding, Table 3 (GSM8K, 10 paths each): self-consistency without a CoT prompt 12.9 / 40.6, CoT-decoding
  25.1 / 63.2 (Mistral-7B / PaLM-2 L). Reasoning task, not recall; the authors say sampling has low first-token
  diversity. — [Hugging Face markdown copy of 2402.10200](https://huggingface.co/papers/2402.10200.md)
- Fadeeva et al.: with 10 sampled candidates on TriviaQA (Gemma 3 4B base), 30-50% of outputs are duplicates for
  2-4 token answers (Figure 2); beam search with width 10 gives better consistency-based uncertainty than sampling, and
  the gain is largest for short outputs. They report no oracle recall and no accuracy. — [arXiv 2512.09538v1 HTML](https://arxiv.org/html/2512.09538v1)
- Kim and No (REFT): at temperature 2.0 a rank-20 first token still has probability about 1.8e-3, so a group of 8
  samples contains it at least once only about 1.4% of the time (Section 3); uniform sampling from the top-20 first
  tokens raises Pass@64 on math (e.g. Math Avg. 64.34 to 67.82, Table 3). Math and code, used for RL rollouts. — [arXiv 2605.28295 HTML](https://arxiv.org/html/2605.28295)
- KeyNavi: with 4 chains per question, "top first tokens" vs sampling gives GSM8K 77.56 vs 76.50, SVAMP 84.20 vs
  83.10, AQuA 57.09 vs 55.51 (Table 6): small gains at equal budget on reasoning. — [arXiv 2410.02284 HTML](https://arxiv.org/html/2410.02284)
- Entropy-Tree (branch where token entropy is high) vs 20 independent samples, pass@20: mixed; better in most cells,
  worse in some (e.g. Qwen2.5-14B MATH-500 88.40 vs 85.60 in favour of sampling). Math and science only. — [arXiv 2601.15296 HTML](https://arxiv.org/html/2601.15296)
- Shi et al.: for a single answer, deterministic methods beat stochastic ones on closed-ended tasks; with 20 samples
  and voting on GSM8K, sampling ends above the best deterministic method (36.92 vs 28.81, Llama2-7B-Chat). — [arXiv 2402.06925v3 HTML](https://arxiv.org/html/2402.06925v3)
- Yang et al.: about 18% of one-hop QA items never show the gold answer in 128 samples before RL. — [arXiv 2605.07153](https://arxiv.org/abs/2605.07153)
- Gekhman et al. (Thinking to Recall) report pass@k up to k = 100 with the unbiased estimator of Chen (2021);
  Qwen3-32B with thinking off is sampled at T 0.7, top-p 0.8, top-k 20. Numbers are only in figures. — [arXiv 2603.09906 HTML](https://arxiv.org/html/2603.09906)
- Brown et al.: coverage grows roughly log-linearly with the number of samples over four orders of magnitude, while
  majority vote and reward-model selection stop improving after several hundred samples. Code and proofs. — [arXiv 2407.21787](https://arxiv.org/abs/2407.21787)
- He et al. prove that vanilla beam search needs a number of samples quadratic in a token-level coverage coefficient
  for the best response to survive, and argue beam search beats best-of-N on long horizons. Theory for reasoning. — [arXiv 2609.38672](https://arxiv.org/abs/2609.38672)

### Inferences
- Our coverage numbers (a true author in 153 vs 126 of 566 questions at 8 candidates; 238 vs 195 at 32) are, as far as
  I found, the first equal-k oracle comparison of forced starts against ordinary sampling on closed-book facts. The
  missing arms are beam search (all k beams as the pool), diverse beam search, and sampling without replacement.
- Ordinary sampling is a weak comparison arm for short answers because a third to half of its budget goes to
  duplicates (Fadeeva et al.). A fair "sampling" arm is duplicate-free: stochastic beam search or arithmetic sampling.

### Gaps
- No paper found that reports oracle recall at k for forced starts, beam search and sampling at the same k on
  TriviaQA, NQ, PopQA or EntityQuestions.
- Sok et al. give no coverage-versus-k curve for forced starts (only the top-p set and the 36-character set).

---

## Key question 3. Which decoding methods report results by entity popularity (long tail)?

### Takeaway
Almost none. Only Tao et al. report a decoding intervention by head / torso / tail. DoLa-type methods are reported on
PopQA as a whole and gain nothing there.

### Cited findings
- Tao et al., Table 2 (accuracy, greedy to "unsure" filter): LLaMA3-70b on DBPedia head 11.2 to 23.0, torso 8.7 to
  18.1, tail 6.0 to 12.7; LLaMA3-8b head 9.8 to 13.6, torso 7.3 to 10.5, tail 5.1 to 7.6. Hits@100 for LLaMA3-8b on
  DBPedia: head 90.5, torso 88.1, tail 87.1 (Table 1); Hits@5: 48.3 / 42.4 / 36.9 (Table 3). The match rule is loose
  (a token counts if it shares three consecutive characters with the gold answer). — [arXiv 2412.20846v2 HTML](https://arxiv.org/html/2412.20846v2)
- DeCoRe, Table 2, closed-book EM, Llama3-8B-Instruct: PopQA greedy 26.64, DoLa (low) 26.58, DoLa (high) 26.49,
  activation decoding 26.38, DeCoRe 26.86-26.88; TriviaQA greedy 56.58, DoLa 56.50-56.63; NQ-Open greedy 29.04, DoLa
  29.15-29.19. Llama3-70B: PopQA greedy 40.63, contrastive decoding 37.03, DoLa 40.00-40.65. No popularity bins. — [arXiv 2410.18860 HTML](https://arxiv.org/html/2410.18860)
- Gabriel and Wang use PopQA and TriviaQA for first-token confidence (detection only, no bins in the abstract). — [arXiv 2605.05166](https://arxiv.org/abs/2605.05166)
- Ruscio and Thompson run on PopQA triples (500 evaluation records per model) and analyse token frequency, not entity
  popularity. — [arXiv 2603.13911 HTML](https://arxiv.org/html/2603.13911)
- Sok et al., Yeom et al., GCoT-decoding, KeyNavi, Fadeeva et al. and retrieval-constrained decoding report no
  popularity split. — [2610.23400](https://arxiv.org/html/2610.23400), [2605.22007](https://arxiv.org/html/2605.22007), [2604.06794](https://arxiv.org/html/2604.06794), [2410.02284](https://arxiv.org/html/2410.02284), [2512.09538](https://arxiv.org/html/2512.09538v1), [2509.23417](https://arxiv.org/html/2509.23417v1)

### Inferences
- A per-popularity table for forced starts, beam search, sampling + vote and DoLa on the same questions would be new.
  Our citation bins give that axis for free.
- Tao et al.'s gain shrinks toward the tail in absolute points (11.8, 9.4, 6.7 for LLaMA3-70b) while Hits@100 barely
  drops: the gold token is still in the list for tail items, but the single forced start finds it less often.

### Gaps
- The query "self-consistency / voting by popularity bin on closed-book QA" could not be run (search limit).

---

## Key question 4. Which methods are natural baselines next to forced starts, and what are their standard settings?

### Takeaway
Reviewers will expect beam search, sampling with a vote, CoT-decoding's own selector, and one layer-contrast decoder.
The settings below are the ones the fetched papers used; settings I only remember are marked "recalled".

### Cited findings (settings as used in the papers)

| Baseline | Setting in the literature | Source |
|---|---|---|
| Beam search, top beam and all beams as a pool | width 8 (Sok et al.), 10 (CoT-decoding Table 1, GCoT, Fadeeva et al.), 4 and 8 (Shi et al.) | [2610.23400](https://arxiv.org/html/2610.23400), [2402.10200](https://huggingface.co/papers/2402.10200.md), [2512.09538](https://arxiv.org/html/2512.09538v1), [2402.06925](https://arxiv.org/html/2402.06925v3) |
| Diverse beam search | several (beams, groups) pairs in Shi et al.; compared in Fadeeva et al. App. A.1, where plain beam was at least as good | [2402.06925](https://arxiv.org/html/2402.06925v3), [2512.09538](https://arxiv.org/html/2512.09538v1), [1610.02424](https://arxiv.org/abs/1610.02424) |
| Sampling + majority vote (self-consistency) | 16 samples, T 0.7, top-p 0.95 (Sok et al.); 10 samples (CoT-decoding, GCoT); for Qwen3-32B with thinking off T 0.7, top-p 0.8, top-k 20 (Gekhman et al.) | [2610.23400](https://arxiv.org/html/2610.23400), [2603.09906](https://arxiv.org/html/2603.09906), [2203.11171](https://arxiv.org/abs/2203.11171) |
| Sampling + the model picks the most consistent answer (universal self-consistency) | free-form answers; sample count not on the abstract page | [2311.17311](https://arxiv.org/abs/2311.17311) |
| Sampling + multiple-choice self-evaluation | Ren et al. "sample and select" with "none of the above" | [2312.09300](https://arxiv.org/abs/2312.09300) |
| CoT-decoding as published | first position, k = 10, greedy continuation, Delta = mean over answer tokens of (top-1 minus top-2 probability), answer = argmax of the sum of Delta over paths with that answer | [2402.10200](https://huggingface.co/papers/2402.10200.md) |
| 36-first-character search | one token per character A-Z, 0-9; selector total log-prob | [2610.23400](https://arxiv.org/html/2610.23400) |
| "Unsure" filter (one forced start) | first informative token of the ranked list | [2412.20846](https://arxiv.org/html/2412.20846v2) |
| DoLa | even layers in buckets ([0,16), [16,32) for 7B; more buckets for larger models), bucket chosen on validation data, premature layer by largest JSD, alpha 0.1, repetition penalty 1.2; latency 1.01-1.08x | [2309.03883v2](https://arxiv.org/html/2309.03883v2) |
| SLED | top-k tokens updated (k set to 2 in a figure caption), rate alpha tuned on about 5% of the data | [2411.02433](https://arxiv.org/html/2411.02433) |
| First-token-only exploration | sample the first token uniformly from the top-20, then decode normally (REFT); high temperature on the first token (FIRE) | [2605.28295](https://arxiv.org/html/2605.28295), [2410.21236](https://arxiv.org/abs/2410.21236) |
| Sampling without replacement | stochastic beam search (Gumbel-top-k); arithmetic sampling | [1903.06059](https://arxiv.org/abs/1903.06059), [2210.15458](https://arxiv.org/abs/2210.15458) |
| Candidates by prompting | ask for k answers with probabilities in one prompt (verbalized sampling); "an answer other than X" (KeyNavi in-context navigation, 10 queries x 5 first tokens) | [2510.01171](https://arxiv.org/abs/2510.01171), [2410.02284](https://arxiv.org/html/2410.02284) |

### Inferences
- Minimum set for our table, at pools of 8, 16, 32: greedy; beam search (top beam, and all beams + our selectors);
  ordinary samples + vote and + our selectors (already run); duplicate-free samples; CoT-decoding's Delta selector on
  our forced starts; DoLa (expected about zero, from DeCoRe's Table 2, but cheap and expected by reviewers).
- Diverse beam search penalty values and the usual 40 samples of self-consistency are recalled, not read here.

### Gaps
- Standard sample counts and temperatures of universal self-consistency, semantic entropy and min-p were not on the
  pages I fetched.

---

## Paper map by type

### (a) Branching on the first token or on top-k alternative tokens; first-token findings

**Wang and Zhou 2024, "Chain-of-Thought Reasoning without Prompting"**, NeurIPS 2024, arXiv 2402.10200,
https://huggingface.co/papers/2402.10200.md (also https://arxiv.org/abs/2402.10200). **FULL TEXT** (markdown copy).
- Setting: PaLM-2 (X-Small to Large), Mistral-7B (pre-trained and instruction-tuned), Gemma-7B. GSM8K, MultiArith,
  year parity, Coin Flip, Web of Lies, Multi-step Arithmetic, Sports Understanding, Object Counting. Accuracy.
- Branching rule: only the first decoding position, the top-k tokens, k = 10 by default (ablations in Figures 5-6).
  How duplicate or white-space tokens are handled is not stated.
- Continuation: greedy. Limits: 128 steps (PaLM-2); 200 / 400 new tokens on math and 50 / 100 on year parity
  (Mistral pre-trained / instruction-tuned).
- Selection: Delta = average over the answer tokens of (top-1 probability minus top-2 probability). Answer span: the
  last number (math), the option (even/odd), or the continuation after "So the answer is" (PaLM-2).
- Aggregation: choose the answer with the largest sum of Delta over the paths that give it ("agg path"); or the single
  path with the largest Delta ("max path").
- Factual recall: only year parity (needs a birth year, scored as even/odd): PaLM-2 L greedy 57.0, CoT-decoding 95.0
  (Table 2); Mistral 35.0 to 66.0 pre-trained, 62.2 to 73.5 instruction-tuned (Table 5).
- Other numbers: GSM8K Mistral-7B greedy 9.9, beam 10 6.7, temperature 0.7 7.5, top-k 4.9, nucleus 6.4,
  self-consistency without CoT prompt 12.9, CoT-decoding 25.1 (Table 1); 10 paths ranked by log-prob 37.0 and by
  length-normalised log-prob 51.0 vs Delta 72.0 (PaLM-2 L, GSM8K top-100, Table 2); max path 25.1 / 63.2 vs agg path
  25.3 / 64.1 (Table 7).
- Later positions: branching later gives less diversity; a wrong early token is hard to correct; branching at any
  token is future work.
- Relation to us: **same operation as ours** (branch + greedy + select), on reasoning. Differences: their selector is
  an answer-token probability gap; no de-duplication; no factual open answers; no long tail. Their Table 2 already
  shows that path log-probability is a poor selector.

**Sok, Yeom, Park, Park, Lee, Kim 2026, "On the Tip of the Tongue: First-Token Cueing as a Behavioral Probe of Recall
Failures in LLMs"**, arXiv 2610.23400 (16 Oct 2026, preprint), https://arxiv.org/html/2610.23400. **FULL TEXT** (both
halves; some appendix bodies were cut by the reader).
- Setting: 16 open instruction-tuned models (Gemma-3 270M-27B, Qwen-2.5 0.5B-72B, Llama-3.2 1B/3B, Llama-3.1 8B/70B).
  TriviaQA, NQ-Open, WebQuestions, MKQA in 7 languages. 5-shot direct-answer prompt, greedy, 50 tokens. Judge model
  gpt-oss-120b, plus exact match.
- What they did: prefill the gold answer's first token and continue greedily (an oracle probe). Controls: random
  token, plausible wrong token, generic prefix. Then: oracle over the model's own top-p 0.95 first tokens; crossed
  cues; a gold-free search.
- Key numbers: the gold first token corrects 21.6-48.6% of errors on answers of two or more tokens (Table 6; most
  models 40-50%). First-token oracle (Table 1): when a candidate is a prefix of the gold first token ("IN", 41-43% of
  errors) the oracle recovers 63.0% (8B) and 57.9% (70B); when none is ("NOT-IN") 24.8% and 22.6%. On IN questions
  the gold-cue gain grows with the size of the model's top-p candidate set, from about 0 at one candidate to +32-35
  points at nine or more (Table 12). Plausible wrong
  first token: accuracy falls below baseline (TriviaQA, 8B: 66.3 baseline, 86.1 gold cue, 51.7 wrong cue). Confidence
  selection between a correct and a matched incorrect start (Table 2): the correct start has lower continuation
  entropy in 60.0-66.7% of pairs; EM baseline / selected / gold cue = 15.3 / 25.3 / 30.1 (Llama 8B), 26.9 / 29.5 / 35.7
  (70B). Gold-free search and its comparison with beam 8 and 16 samples: see key question 1.
- Not there: self-judgement selectors, popularity bins, list answers, coverage against k.
- Relation to us: **same operation as ours** (Section 6.1 and Appendix H), presented as analysis. Differences: one
  token per first character or the top-p set, not top-k distinct tokens; likelihood selectors only; popular QA sets;
  single answers; unequal budgets. It is the main threat and the main support at once: coverage rises, selection by
  likelihood fails.

**Tao, Wang, Cai, Yang, Tang 2024/2026, "Are LLMs Really Not Knowledgeable? Mining the Submerged Knowledge in LLMs'
Memory"**, arXiv 2412.20846 (v2 28 Jan 2026), https://arxiv.org/html/2412.20846v2. ICLR 2026 (**SNIPPET**: a search
result listed the ICLR 2026 proceedings page). **FULL TEXT**.
- Setting: LLaMA2-13b/70b, LLaMA3-8b/70b, LLaMA3.1-8b, Qwen2-1.5b/7b/72b, Mistral-7B. DBPedia, IMDB, GoodReads, split
  into head / torso / tail after Sun et al. 2023. Greedy.
- What they did: Hits@k = share of questions whose gold answer appears in the top-k logits at the answer step (a token
  matches if it shares three consecutive characters with the gold answer); k = 1 to 100. Filter decoding (Algorithm 1):
  when the first answer is "unsure", remove tokens starting with "uns", empty strings, tokens under three characters
  and stop words, take the first informative token, append it to the prompt and run again. The k of the filter is not
  stated. The authors call it "an analytical probe".
- Key numbers: see key question 3. The reader noted an inconsistency: Hits@5 57.9% in the introduction vs 48.3% in
  Table 3 for LLaMA3-8b on DBPedia head.
- Relation to us: **supports** (the gold token is in the top-k even for tail items) and a one-start version of our
  operation. Differences: one start, no selection, triggered only by "unsure", loose matching, no sampling or beam
  comparison. Its skip rules (stop words, short tokens) are close to our start filter.

**Yeom, Sok, Kim, Park, Park, Kim 2026, "Hallucination as Commitment Failure: Larger LLMs Misfire Despite Knowing the
Answer"**, arXiv 2605.22007 (preprint), https://arxiv.org/html/2605.22007. **FULL TEXT** (first 100,000 characters).
- Setting: Qwen3.5 0.8B-9B, Llama-3.2 1B/3B, Llama-3.1 8B/70B, Qwen2.5-72B, instruct and base; TriviaQA, NQ-Open
  (3,000 samples per model), MMLU, ARC.
- What they did: sum the first-step probability over all surface forms of the gold answer; a "commitment failure" is a
  wrong answer with that mass at 0.2 or more.
- Key numbers: 16% to 47% of hallucinations are commitment failures, rising with model size. About 20% of them are
  first-token selection failures; about 80% start with a surface form of the right answer and then diverge. Mean
  probability of the wrong greedy token in selection failures: 0.31 (0.8B) to 0.57 (72B) for Qwen instruct.
  Cluster-argmax over the top-50 tokens recovers 1.8-6.7% of selection failures (Appendix E).
- Relation to us: **contradicts** a pure "the first token decides" reading (most of their failures diverge after a
  correct first token) and **supports** de-duplicating starts by surface form. Differences: popular QA sets, 1-3 token
  answers, no continuation branching.

**Ruscio and Thompson 2026, "On the Tip of the Tongue: Why LLMs Hallucinate Answers They Can Decode"**, arXiv
2603.13911 (v2 2 Oct 2026, preprint), https://arxiv.org/html/2603.13911. **FULL TEXT** (first 100,000 characters).
- Setting: eight 1B-8B checkpoints (Llama-3.1/3.2, Qwen2.5, Mistral-7B), PopQA triples, 500 records per run.
- What they did: test whether the gold first token is readable from middle layers ("read") but not ranked first
  ("write"); edit hidden states to repair the first token (uses the gold direction; not a decoding method).
- Key numbers: the edit recovers the gold first token in 82.7-92.5% of failures during greedy generation, but the full
  answer is then correct in only 30.5-38.0%.
- Relation to us: **background / contradicts** in part: on long-tail PopQA and small models a right first token leaves
  about two thirds of answers wrong, so a forced start is not enough by itself. Not output-distribution work.

**Luo, Qiu, Jian, Wang, Wu 2026, "GCoT-Decoding: Unlocking Deep Reasoning Paths for Universal Question Answering"**,
arXiv 2604.06794, https://arxiv.org/html/2604.06794. ACL Findings 2026 (**SNIPPET**). **FULL TEXT**.
- Setting: Mistral-7B, Gemma-7B, Llama-3.1-8B, Qwen2.5-14B. Fixed-answer: GSM8K, MultiArith, Sports. Free-form: SQuAD
  v1.1, BARQA, Auto Categorization (BLEU, MATCH).
- What they did: first tokens at Fibonacci ranks (1, 2, 3, 5, 8, ...; with K = 10 the last rank would be 89, derived
  from the stated sequence, not quoted), greedy continuation; backtrack one position
  at the first local confidence minimum below 0.2 and branch 2 more; score = length factor x mean top-1/top-2 gap over
  the answer; cluster answers with sentence embeddings (cosine 0.8), the heaviest cluster wins.
- Key numbers: SQuAD MATCH with Gemma 54.6 vs greedy 42.8 (Table 3); backtracking fires on 28.0% of questions and
  lifts MATCH 52.7 to 54.6 (Table 5); max path 41.9 vs clustering 54.6 on SQuAD (Table 6); gains level off after about
  5 paths. On GSM8K plain CoT-decoding is better for two of three models (Table 2).
- Relation to us: **baseline we must compare with** in spirit (sparse ranks, clustering vote, backtracking). Differences:
  open-book or reasoning data, no closed-book recall, no popularity.

**Peng, An, Shang 2024, "Correlation and Navigation in the Vocabulary Key Representation Space of Language Models"
(KeyNavi / in-context navigation)**, arXiv 2410.02284, https://arxiv.org/html/2410.02284. ICLR 2025 (**SNIPPET**).
**FULL TEXT**.
- Setting: LLaMA-3-8B-Instruct. ProbeSet: 60 categories, list requests, top-50 answers judged by GPT-4o (MAP@50,
  precision).
- What they did: baseline = decode each of the top-50 first tokens to a full answer. Finding: high-ranked first tokens
  cluster around the top token in the output-embedding space whether or not they are correct. Fix: put the answers
  already found into the prompt ("... other than X"), re-query, skip explored first tokens (10 queries x 5 tokens).
- Key numbers: tokens outside the top cluster are more accurate but ranked lower (Scientist 64.17 vs 50.62, Table 3);
  precision vanilla to navigation: Sports League 60.40 to 71.60, Food 76.40 to 91.20, one category falls (Table 4).
- Relation to us: **same operation as ours** as their baseline, on list questions; **baseline we must compare with**
  (in-context navigation). Differences: category lists with many valid answers, not one fact; no selection step; no
  long-tail measure.

**Gabriel and Wang 2026, "The First Token Knows: Single-Decode Confidence for Hallucination Detection"**, TRUST-AI
2026 (CEUR Vol. 4254), arXiv 2605.05166, https://arxiv.org/abs/2605.05166. **ABSTRACT** (+ **SNIPPET**: K = 100;
baseline 10 samples at T 0.7, top-p 0.95).
- First-token confidence = 1 minus the normalised entropy of the top-K first-token distribution; on PopQA and TriviaQA
  with three 7-8B models it matches or slightly beats semantic self-consistency (1 greedy + 10 samples + NLI).
- Relation to us: **supports** (the first-token distribution carries the uncertainty); a cheap gate for when to spend
  forced starts. Detection only.

**Kim and No 2026, "Diversifying RLVR Rollouts via First-Token Exploration" (REFT)**, arXiv 2605.28295,
https://arxiv.org/html/2605.28295. **FULL TEXT** (first 100,000 characters).
- Top-20 valid first tokens, sample 4 uniformly, continue with the normal decoder; used to diversify RL rollouts on
  math and code. First-token temperature 2.0 is a weaker control (Table 4). Numbers in key question 2.
- Relation to us: **supports** (first-token branching covers more than temperature) and **background** (training use).
  No facts.

**Chen et al. 2024, "Flaming-hot Initiation with Regular Execution Sampling" (FIRE)**, arXiv 2410.21236,
https://arxiv.org/abs/2410.21236. **ABSTRACT**. High temperature at the start, normal sampling after; math and code
with checkers. Relation: **baseline we must compare with** (cheap first-token diversification). The abstract does not
state that only the first token is heated.

**Cappelletti et al. 2025, "Improving LLM First-Token Predictions in Multiple-Choice QA via Output Prefilling"**,
arXiv 2505.15323, https://arxiv.org/abs/2505.15323. **ABSTRACT**. A prefix such as "The correct option is:" makes the
first-token probability a reliable multiple-choice readout. Relation: **background** for our multiple-choice selector
(how to read the choice).

**Snel and Oh 2025, "First Hallucination Tokens Are Different from Conditional Ones"**, arXiv 2507.20836,
https://arxiv.org/abs/2507.20836. **ABSTRACT**. The first hallucinated token of a span is far easier to detect than
later ones (RAGTruth). Relation: **supports** branching where a claim starts.

**Zhang, Press, Merrill, Liu, Smith 2023, "How Language Model Hallucinations Can Snowball"**, arXiv 2305.13534,
https://arxiv.org/abs/2305.13534. **ABSTRACT**. Models over-commit to an early wrong answer and then justify it;
ChatGPT recognises 67% and GPT-4 87% of its own mistakes when asked separately. Relation: **supports** (early
commitment; recognition after the fact).

**Yang, Li, Holtzman 2025, "LLM Probability Concentration: How Alignment Shrinks the Generative Horizon"**, TMLR 2026,
arXiv 2506.17871, https://arxiv.org/abs/2506.17871. **ABSTRACT**. Alignment tuning cuts the "branching factor"
(effective number of next tokens) 2-5x overall and up to 10x at early positions (12 to 1.2). Relation: **supports**
(why sampling from an instruction-tuned model rarely leaves the top start).

**Van Deventer, Troitskii, Ruis 2026, "The First Few Tokens Matter: Understanding Chain-of-Thought
Controllability"**, arXiv 2610.40939, https://arxiv.org/abs/2610.40939. **ABSTRACT**. Entropy collapses in the first
tokens of the reasoning; prefilling one token or banning frequent opening tokens restores control (+34-41 points).
Relation: **background**; "ban the frequent openers" is our stop-token skip in another setting.

**Foodeei, Fan, Jaggi 2025, "Semantic uncertainty in advanced decoding methods for LLM generation"**, arXiv
2506.17296, https://arxiv.org/abs/2506.17296. **ABSTRACT**. CoT-decoding gives higher semantic diversity with lower
predictive entropy; +48.8% code Pass@2. Relation: **background**.

**Wei et al. 2026, "Entropy-Tree: Tree-Based Decoding with Entropy-Guided Exploration"**, arXiv 2601.15296,
https://arxiv.org/html/2601.15296. **FULL TEXT**. Branch on the top-b tokens wherever token entropy is above the 80th
percentile (and attention importance is high), up to 20 leaves; compared with 20 independent samples on math and
science. Mixed pass@k (key question 2). Relation: **baseline we must compare with** in idea (branch at uncertain
positions after the first); no facts.

### (b) Beam search, diverse beam search, sampling without replacement, diversity-forcing

**Fadeeva et al. 2025, "Don't Throw Away Your Beams: Improving Consistency-based Uncertainties in LLMs via Beam
Search"**, arXiv 2512.09538, https://arxiv.org/html/2512.09538v1. ICLR 2026 (**SNIPPET**). **FULL TEXT** (first
100,000 characters).
- Gemma 3 4B, Llama 3.1 8B, Qwen 3 8B (base and instruct); TriviaQA and Web Questions closed-book, CoQA, HotpotQA,
  CommonsenseQA, ARC. Beam width 10, candidates weighted by probability. Duplicates among 10 samples: 30-50% for
  2-4 token answers, about 17% for 8+ tokens (Figure 2). Beam beats sampling for uncertainty from 2 candidates on,
  levels off at 3-5 (Figure 4); the gain disappears for outputs of about 7+ tokens (Figure 5); diverse beam search is
  not better than plain beam (Table 4).
- Relation to us: **baseline we must compare with** (beam as the candidate pool) and **supports** (sampling wastes
  budget on short answers). No accuracy or oracle recall. Our 96-token name lists are long outputs, where their beam
  advantage fades.

**Vijayakumar et al. 2016, "Diverse Beam Search"**, AAAI 2018, arXiv 1610.02424, https://arxiv.org/abs/1610.02424.
**ABSTRACT**. Beam groups with a diversity term. Relation: **baseline we must compare with**. Settings not on the page.

**Kool, van Hoof, Welling 2019, "Stochastic Beams and Where to Find Them"**, ICML 2019, arXiv 1903.06059,
https://arxiv.org/abs/1903.06059. **ABSTRACT**. Gumbel-top-k gives exact samples without replacement at beam-search
cost. Relation: **baseline we must compare with** (duplicate-free sampling at equal k).

**Vilnis et al. 2022, "Arithmetic Sampling: Parallel Diverse Decoding for Large Language Models"**, ICML 2023, arXiv
2210.15458, https://arxiv.org/abs/2210.15458. **ABSTRACT**. Samples from an implicit arithmetic code book: parallel,
provably diverse, unbiased; closes up to 63% of the BLEU gap between sampling and beam search on WMT. Relation:
**baseline we must compare with** (an alternative duplicate-free sampler).

**Meister, Forster, Cotterell 2021, "Determinantal Beam Search"**, ACL 2021, arXiv 2106.07400,
https://arxiv.org/abs/2106.07400. **ABSTRACT**. Beam selection as a determinantal point process to force diverse
beams. Relation: **background**.

**Zhang et al. 2025, "Verbalized Sampling: How to Mitigate Mode Collapse and Unlock LLM Diversity"**, arXiv
2510.01171 (ICML 2026 per a search listing, **SNIPPET**), https://arxiv.org/abs/2510.01171. **ABSTRACT**. Ask the model
for several answers with probabilities in one prompt; diversity 1.6-2.1x in creative writing "without sacrificing
factual accuracy". Relation: **baseline we must compare with** (candidates by prompting instead of forced tokens).

**Wong et al. 2024, "SimpleStrat: Diversifying Language Model Generation with Stratification"**, arXiv 2410.09038,
https://arxiv.org/abs/2410.09038. **ABSTRACT**. The model splits the answer space into strata, then samples within a
random stratum; CoverageQA (questions with many valid answers); recall +0.05 over GPT-4o. Relation: **background**
(coverage by prompting).

**He et al. 2026, "Provable Test-Time Scaling for Beam Search in LLM Reasoning"**, NeurIPS 2026, arXiv 2609.38672,
https://arxiv.org/abs/2609.38672. **ABSTRACT**. Theory: beam search vs best-of-N (key question 2). Relation: **background**.

Not found: a quality-diversity decoding paper tested on facts (not searched specifically before the search limit).

### (c) Temperature, nucleus, typical, min-p, mirostat: factual accuracy and coverage

**Shi et al. 2024, "A Thorough Examination of Decoding Methods in the Era of LLMs"**, EMNLP 2024, arXiv 2402.06925,
https://arxiv.org/html/2402.06925v3. **FULL TEXT** (first 100,000 characters).
- Llama-2 7B/13B/70B base and chat. Greedy, beam 4 and 8, diverse beam, contrastive search, contrastive decoding,
  FSD, DoLa, temperature, top-p, top-k, eta, Mirostat, typical. Tasks include FActScore (the only factual one).
- Key numbers: FActScore, Llama2-7B-Chat: beam search best at 47.80, the top three are deterministic, Mirostat and
  top-k about 44, DoLa lowest at 36.37 (it failed to stop generating). Deterministic methods win on closed-ended
  tasks for base models; aligned models are less sensitive.
- Relation to us: **baseline we must compare with** (beam search is the strongest single-answer decoder for facts
  here); **supports** greedy or beam over sampling for one answer. Long-form biographies, not short recall.

**Lee et al. 2022, "Factuality Enhanced Language Models for Open-Ended Text Generation"**, NeurIPS 2022, arXiv
2206.04624, https://arxiv.org/abs/2206.04624. **ABSTRACT**. Top-p sampling harms factuality through "uniform
randomness"; factual-nucleus sampling lowers randomness along the sentence. Relation: **background**.

**Fastowski, Prenkaj, Kasneci 2025, "From Confidence to Collapse in LLM Factual Robustness"**, arXiv 2508.16267,
https://arxiv.org/abs/2508.16267. **ABSTRACT**. Closed-book SQuAD, TriviaQA, HotpotQA, 5 models: accuracy drops by
about 60% under increased uncertainty; a robustness score from first-token entropy and temperature sensitivity.
Relation: **supports** (higher temperature lowers single-answer accuracy; uncertain facts are the fragile ones).

**Renze and Guven 2024, "The Effect of Sampling Temperature on Problem Solving in LLMs"**, Findings of EMNLP 2024,
arXiv 2402.05201, https://arxiv.org/abs/2402.05201. **ABSTRACT**. Temperatures 0.0-1.0 make no significant difference
on multiple-choice problems, nine models. Relation: **background**.

**Orly, Shem Ur, Oz 2026, "One Temperature to Rule Them All?"**, NeurIPS 2026,
https://neurips.cc/virtual/2026/poster/155832. **ABSTRACT**. For pass@K, mixing temperatures helps only modestly over
one temperature tuned to K. Tasks not named. Relation: **background** (tune T per budget for the sampling arm).

**Brown et al. 2024, "Large Language Monkeys"**, arXiv 2407.21787, https://arxiv.org/abs/2407.21787. **ABSTRACT**.
Coverage vs samples; selection plateaus (key question 2). Relation: **supports** (coverage and selection are separate
problems).

**Gekhman et al. 2026, "Thinking to Recall"**, arXiv 2603.09906, https://arxiv.org/html/2603.09906. **FULL TEXT**
(already in our notes; added here: the sampling settings for Qwen3-32B and that values are only in figures).
Relation: **baseline we must compare with** (thinking ON) and a **dataset we could use** (EntityQuestions,
SimpleQA-Verified).

**Gekhman et al. 2025, "Inside-Out"**, COLM 2025, arXiv 2503.15299, https://arxiv.org/abs/2503.15299. **ABSTRACT**
(already in our notes). Some gold answers never appear in 1,000 samples. Relation: **supports**.

**Yang et al. 2026, "Beyond Reasoning: Reinforcement Learning Unlocks Parametric Knowledge in LLMs"**, arXiv
2605.07153, https://arxiv.org/abs/2605.07153. **ABSTRACT** (already in our notes). Relation: **supports** (18% of
items never sampled in 128 tries).

**Nguyen et al. 2024, "Min-p Sampling"**, ICLR 2025, arXiv 2407.01082, https://arxiv.org/abs/2407.01082;
**Meister et al. 2022, "Locally Typical Sampling"**, TACL, arXiv 2202.00666, https://arxiv.org/abs/2202.00666;
**Basu et al. 2020, "Mirostat"**, arXiv 2007.14966, https://arxiv.org/abs/2007.14966. All **ABSTRACT**. Truncation
rules judged on text quality and diversity (min-p also on GPQA, GSM8K). None reports closed-book recall or coverage
of gold answers. Relation: **background**.

### (d) Sample and aggregate: self-consistency, free-form versions, minimum Bayes risk

**Wang et al. 2022, "Self-Consistency Improves Chain of Thought Reasoning"**, ICLR 2023, arXiv 2203.11171,
https://arxiv.org/abs/2203.11171. **ABSTRACT** (already in our notes). Relation: **baseline we must compare with**.

**Chen et al. 2023, "Universal Self-Consistency"**, arXiv 2311.17311, https://arxiv.org/abs/2311.17311. **ABSTRACT**.
The model itself picks the most consistent of its samples; works on free-form answers. Relation: **baseline we must
compare with** (a selector over our pool).

**Wang, Prasad, Stengel-Eskin, Bansal 2024, "Soft Self-Consistency"**, ACL 2024, arXiv 2402.13212,
https://arxiv.org/abs/2402.13212. **ABSTRACT**. Replace the vote with a continuous score from model likelihoods;
matches self-consistency with half the samples on agent tasks. Relation: **background** (our log-prob selectors are
this idea).

**Cheng et al. 2024, "Integrative Decoding"**, ICLR 2025, arXiv 2410.01556, https://arxiv.org/abs/2410.01556.
**ABSTRACT**. Prefix each of several inputs with a different sampled answer, decode them together and pick each next
token by aggregating: self-consistency inside the decoder. +11.2% TruthfulQA, +15.4% Biographies, +8.5% LongFact.
Relation: **baseline we must compare with** (decoding-time, training-free, built for factuality). Not tested on
short long-tail recall.

**Thirukovalluru, Huang, Dhingra 2024, "Atomic Self-Consistency"**, arXiv 2405.13131,
https://arxiv.org/abs/2405.13131. **ABSTRACT**. Merge the well-supported parts of many samples into one answer instead
of choosing one sample; ASQA, QAMPARI, QUEST, ELI5; "significant gains" over universal self-consistency. Relation:
**baseline we must compare with** for list answers (a per-item union over candidates).

**Bertsch et al. 2023, "It's MBR All the Way Down"**, arXiv 2310.01387, https://arxiv.org/abs/2310.01387;
**Suzgun, Melas-Kyriazi, Jurafsky 2022, "Follow the Wisdom of the Crowd"**, arXiv 2211.07634,
https://arxiv.org/abs/2211.07634. Both **ABSTRACT**. Minimum Bayes risk: pick the candidate closest to the others
under a utility; generalises majority voting. Relation: **baseline we must compare with** ("count" and overlap
selectors are MBR with a name-overlap utility).

**Kuhn, Gal, Farquhar 2023, "Semantic Uncertainty"**, ICLR 2023, arXiv 2302.09664,
https://arxiv.org/abs/2302.09664. **ABSTRACT**. Cluster samples by meaning. Relation: **background**.

**Aichberger et al. 2024, "Improving Uncertainty Estimation through Semantically Diverse Language Generation"**,
ICLR 2025, arXiv 2406.04306, https://arxiv.org/abs/2406.04306. **ABSTRACT**. Steers generation toward alternatives
that differ in meaning but stay likely. Relation: **background** (targeted alternatives instead of random samples).

**Razghandi et al. 2025, "CER: Confidence Enhanced Reasoning in LLMs"**, ACL 2025, arXiv 2502.14634,
https://arxiv.org/abs/2502.14634. **ABSTRACT**. Weight each chain's vote by the model's confidence on its key tokens
(numbers, proper nouns); up to +5.8% on open-domain generation. Relation: **background** (confidence-weighted vote).

**Tian et al. 2023, "Just Ask for Calibration"**, EMNLP 2023, arXiv 2305.14975,
https://arxiv.org/abs/2305.14975. **ABSTRACT**. Verbalised confidences on TriviaQA, SciQ, TruthfulQA. Relation:
**background**.

### (e) Contrastive and layer-contrast decoding for factuality

**Chuang et al. 2023, "DoLa"**, ICLR 2024, arXiv 2309.03883, https://arxiv.org/html/2309.03883v2. **FULL TEXT**
(already in our notes; added: settings in key question 4; no closed-book short-answer QA in the paper; GSM8K barely
moves).

**Gema et al. 2024, "DeCoRe: Decoding by Contrasting Retrieval Heads"**, arXiv 2410.18860,
https://arxiv.org/html/2410.18860. **FULL TEXT** (first 100,000 characters).
- Masks retrieval heads to build a weaker model, contrasts against it. Its Table 2 is the closed-book comparison we
  need: on TriviaQA, PopQA and NQ-Open DoLa, activation decoding and DeCoRe all stay within about 0.4 EM of greedy;
  contrastive decoding and ITI lose points (key question 3).
- Relation to us: **baseline we must compare with** and **supports**: layer-contrast decoding does not help
  closed-book recall, long-tail PopQA included.

**Zhang et al. 2024, "SLED"**, arXiv 2411.02433 (NeurIPS 2024 according to our earlier notes),
https://arxiv.org/html/2411.02433. **FULL TEXT**. FACTOR and TruthfulQA multiple choice only; DoLa is below greedy on
FACTOR in most rows (e.g. Gemma-3-12B-PT 66.67 greedy, 7.28 DoLa, 74.25 SLED). No closed-book short-answer QA.
Relation: **baseline we must compare with**; no evidence for recall.

**Li et al. 2022, "Contrastive Decoding"**, ACL 2023, arXiv 2210.15097, https://arxiv.org/abs/2210.15097.
**ABSTRACT**. Needs a small "amateur" model. Relation: **background** (loses EM on closed-book QA in DeCoRe Table 2).

**Shi et al. 2023, "Context-aware Decoding"**, arXiv 2305.14739, https://arxiv.org/abs/2305.14739. **ABSTRACT**.
Needs a context document: not applicable closed-book. **Background**.

**Zhang, Cui, Bi, Shi 2023, "Induce-then-Contrast Decoding"**, arXiv 2312.15710,
https://arxiv.org/abs/2312.15710. **ABSTRACT**. Needs a fine-tuned hallucinating copy of the model. **Background**.

**Chen et al. 2024, "In-Context Sharpness as Alerts" (activation decoding)**, arXiv 2403.01548,
https://arxiv.org/abs/2403.01548. **ABSTRACT**. Reads hidden states to adjust token scores; up to +8.6 on TruthfulQA;
no gain on closed-book QA in DeCoRe Table 2. **Background**.

**Sanchez et al. 2023, "Stay on topic with Classifier-Free Guidance"**, arXiv 2306.17806,
https://arxiv.org/abs/2306.17806. **ABSTRACT**. Contrast with and without the prompt. **Background**; no recall test.

**Wu et al. 2025, "Improve Decoding Factuality by Token-wise Cross Layer Entropy" (END)**, Findings of NAACL 2025,
arXiv 2502.03199, https://arxiv.org/abs/2502.03199. **ABSTRACT**. **Background**.

**Ryu et al. 2026, "Look Before You Leap: Factual Decoding with Internal Attribution Signals" (DescaPE)**, Findings
of EMNLP 2026, arXiv 2609.15745, https://arxiv.org/abs/2609.15745. **ABSTRACT**. A trained probe scores candidates;
1.10x latency. **Background** (needs training).

**Yang et al. 2024, "Decoding-Time Hallucinatory and Truthful Comparators"**, AAAI 2025, arXiv 2408.12325,
https://arxiv.org/abs/2408.12325. **ABSTRACT**. Needs trained comparator models. **Background**.

### (f) Constrained decoding to an entity vocabulary, answer-set enumeration, list completion

**El Hamdani et al. 2025, "Retrieval-Constrained Decoding Reveals Underestimated Parametric Knowledge in Language
Models"**, arXiv 2509.23417, https://arxiv.org/html/2509.23417v1. **FULL TEXT**.
- Tokens are restricted to a trie of candidate entity names (all objects of the question's relation in YAGO or
  Wikidata); a separator lets the model give several answers. YAGO-QA (19,137 questions, 50 relations), KAMEL.
- Key numbers (F1, Table 2): Llama-3.1-70B 32.3 to 46.0 on YAGO-QA and 8.7 to 32.0 on KAMEL; Llama-3.1-8B 20.8 to
  33.0. With a trie over all 3.6 million YAGO entities: 35.8 (70B) and 29.1 (8B), still above free decoding.
- Relation to us: **supports** (free decoding under-reads what the model holds; list answers scored per item) and a
  **dataset we could use**. It uses an outside entity list, so it breaks our "no external lookup" rule: an upper
  bound, not a baseline.

**De Cao et al. 2020, "Autoregressive Entity Retrieval" (GENRE)**, ICLR 2021, arXiv 2010.00904,
https://arxiv.org/abs/2010.00904. **ABSTRACT**. Generate entity names token by token (the trie constraint is not on
the abstract page; recalled). **Background**.

**Jiang et al. 2020, "X-FACTR"**, EMNLP 2020, arXiv 2010.06189, https://arxiv.org/abs/2010.06189. **ABSTRACT**.
Decoding algorithms for multi-token entities in cloze probes. **Background**.

**Cohen et al. 2023, "Crawling the Internal Knowledge-Base of Language Models"**, Findings of EACL 2023, arXiv
2301.12810, https://arxiv.org/abs/2301.12810. **ABSTRACT**. Prompts that trade precision against recall to list a
model's facts about an entity; precision 82-92%. **Background**.

**Kulkarni and Mahesh 2026, "ListQA"**, NeurIPS 2026, https://neurips.cc/virtual/2026/poster/139142. **ABSTRACT**.
9,045 questions whose answers are lists of 3-10 items; best model below 37% F1 without the source page.
**Dataset we could use** (list answers beyond authorship).

**Amouyal et al. 2022, "QAMPARI"**, arXiv 2205.12665, https://arxiv.org/abs/2205.12665. **ABSTRACT**. Questions with
many answers; best model 32.8 F1 (open-book). **Dataset we could use**.

**Zhang et al. 2026, "KnowledgeBerg"**, ACL Findings (per arXiv comments), arXiv 2604.17621,
https://arxiv.org/abs/2604.17621. **ABSTRACT**. Open models reach 5.26-36.88 F1 on enumerating a fixed set.
**Dataset we could use**.

**Mallen et al. 2022, "When Not to Trust Language Models" (PopQA)**, ACL 2023, arXiv 2212.10511,
https://arxiv.org/abs/2212.10511. **ABSTRACT**. 14k long-tail questions. **Dataset we could use** for the general-fact
test.

### (g) Look-ahead, backtracking, rollout scoring, reranking

**Ren et al. 2023, "Self-Evaluation Improves Selective Generation in LLMs"**, arXiv 2312.09300,
https://arxiv.org/abs/2312.09300. **ABSTRACT**. Sequence likelihood is a poor quality signal; token-level
multiple-choice or true/false self-evaluation of candidates is better calibrated. Relation: **same operation as
ours** for the selector alone (candidates from sampling). Differences: TruthfulQA and summaries, no forced starts.

**Xie et al. 2023, "Self-Evaluation Guided Beam Search for Reasoning"**, NeurIPS 2023, arXiv 2305.00633,
https://arxiv.org/abs/2305.00633. **ABSTRACT**. Self-evaluation scores steer a stochastic beam search step by step.
**Background**.

**Xu et al. 2025, "phi-Decoding"**, arXiv 2503.13288, https://arxiv.org/abs/2503.13288;
**Ma et al. 2024, "Non-myopic Generation" (Predictive-Decoding)**, arXiv 2410.17195,
https://arxiv.org/abs/2410.17195. Both **ABSTRACT**. Score a step by simulated future continuations. Reasoning and
planning tasks. **Background** (our greedy continuation is a one-rollout look-ahead for the first token).

**Lu et al. 2021, "NeuroLogic A*esque Decoding"**, arXiv 2112.08726, https://arxiv.org/abs/2112.08726.
**ABSTRACT**. Look-ahead heuristics inside beam search for constrained generation. **Background**.

**Liu et al. 2023, "Correction with Backtracking Reduces Hallucination in Summarization" (CoBa)**, arXiv 2310.16176,
https://arxiv.org/abs/2310.16176. **ABSTRACT**. Detect low-probability tokens, backtrack, choose another. Summaries.
**Background**.

**Guo et al. 2025, "DSVD: Dynamic Self-Verify Decoding"**, EMNLP 2025, arXiv 2503.03149,
https://arxiv.org/abs/2503.03149. **ABSTRACT** (+ **SNIPPET**: a hallucination detector trained on pseudo-labels).
Rollback when the detector fires. **Background** (needs a trained detector).

**Zhu, Rong, Luo 2026, "Token-Guard"**, ICLR 2026, arXiv 2601.21969, https://arxiv.org/abs/2601.21969.
**ABSTRACT**. Self-checking at each step with pruning and regeneration. **Background**.

**Li et al. 2024, "HalluCana"**, arXiv 2412.07965, https://arxiv.org/abs/2412.07965. **ABSTRACT**. Looks ahead with
hidden-state factuality signals in biographies. **Background** (uses hidden states).

**Cundy and Ermon 2023, "SequenceMatch"**, ICLR 2024, arXiv 2306.05426, https://arxiv.org/abs/2306.05426.
**ABSTRACT**. A backspace action; needs training. **Background**.

**Yee et al. 2019, "Simple and Effective Noisy Channel Modeling for NMT"**, EMNLP 2019, arXiv 1908.05731,
https://arxiv.org/abs/1908.05731. **ABSTRACT**. Rerank n-best lists with a reverse-direction model; up to +3.2 BLEU.
**Background** for reverse scoring (see `../report_reverse_scoring.md`).

**Varun et al. 2024, "Time-Reversal Provides Unsupervised Feedback to LLMs"**, NeurIPS 2024, arXiv 2412.02626,
https://arxiv.org/abs/2412.02626. **ABSTRACT**. A reverse-order language model scores the query given the response;
up to +5% over best-of-N by self perplexity on AlpacaEval. Needs a separately trained reverse model. **Background**;
it adds to `../report_reverse_scoring.md` (a reverse scorer that beats forward likelihood for reranking).

**Zhang et al. 2025, "Language Ranker"**, arXiv 2510.21883, https://arxiv.org/abs/2510.21883. **ABSTRACT**. A small
trained reranker on the base model's features. **Background** (needs training).

**Li et al. 2026, "When Reasoning Traces Become Performative"**, arXiv 2605.11746, and **Luo et al. 2026, "Only Say
What You Know"**, arXiv 2605.01749: fetched, not decoding methods for recall; left out.

---

## Ten papers we must read in full

1. Sok et al. 2026, arXiv 2610.23400: the closest work; read Section 6, Tables 1-2, Appendices E, G, H, I in the PDF.
2. Wang and Zhou 2024, arXiv 2402.10200: the operation and its Delta selector; check the PDF for anything on
   duplicate tokens.
3. Tao et al., arXiv 2412.20846 (ICLR 2026): Hits@k by head / torso / tail and the filter decoding.
4. Yeom et al. 2026, arXiv 2605.22007: first-token selection failures vs continuation divergence; the cluster-argmax
   test.
5. Peng et al., arXiv 2410.02284 (ICLR 2025): top-first-token probing on list questions; the clustering of top
   tokens; in-context navigation.
6. Luo et al. 2026, arXiv 2604.06794: sparse ranks, backtracking, clustering vote for free-form answers.
7. Fadeeva et al., arXiv 2512.09538 (ICLR 2026): beam search as the candidate pool; the duplicate analysis and its
   Appendix B.1 mass coverage (not read here).
8. Gema et al. 2024, arXiv 2410.18860: Table 2, the closed-book result for DoLa-type decoders on PopQA.
9. Ren et al. 2023, arXiv 2312.09300: multiple-choice self-evaluation as a selector (only the abstract was read).
10. Ruscio and Thompson 2026, arXiv 2603.13911: after the first token is fixed, most PopQA answers stay wrong.

Next in line: El Hamdani et al. 2509.23417 (list answers scored per item), Shi et al. 2402.06925 (decoder
comparison), Thirukovalluru et al. 2405.13131 (merging items across candidates).

## Threats to our novelty

| Threat | What they already have | What stays ours (as far as I found) |
|---|---|---|
| Sok et al. 2610.23400 | First-step branching on closed-book factual QA; oracle coverage; a gold-free search with likelihood selectors vs beam 8 and 16 samples; the claim that the model's own preference cannot choose | The multiple-choice selector; top-k distinct tokens; equal-k coverage curves; long tail; lists; the recognised-not-recalled cohort |
| Wang and Zhou 2402.10200; Luo et al. 2604.06794 | Top-k first-token branching + greedy + confidence selection, extended to free-form answers with clustering and backtracking | Closed-book long-tail recall; recognition as the selector |
| Tao et al. 2412.20846 | "The right answer is in the top-k first tokens", by head / torso / tail; a forced-start decoding | Several starts with selection; strict name matching |
| Peng et al. 2410.02284 | Decoding every top first token as a knowledge-probing baseline on list questions; a stronger variant by prompting | Single-fact recall; selection |
| Yeom et al. 2605.22007 | "Concept-aware decoding" (cluster the top-k first tokens) proposed and tested | Continuation-based candidates rather than first-token mass |
| Ren et al. 2312.09300 | The model's multiple-choice question over its own candidates | The candidate source (forced starts) |
| Fadeeva et al. 2512.09538 | Beam search beats sampling as a candidate pool for short QA answers | Accuracy and oracle recall rather than uncertainty |

- The operation alone cannot be the claim. A reviewer who knows 2610.23400 will ask: (1) why your selector works when
  theirs did not; (2) beam search at the same budget; (3) the same test on TriviaQA / NQ / PopQA.
- Our current margin over 8 ordinary samples (+0.035 per question, 95% CI -0.007 to +0.080) does not yet separate
  forced starts from sampling, which is also what Sok et al. found for likelihood selectors (52.2 vs 51.6 vs 53.0).

## Ideas this literature suggests (my inference, not a decision)

Each idea is stated for any fact; where it only fits lists, that is said.

1. **Make selection the contribution, and test it against Sok et al.'s open question.** On the same forced-start
   pool compare: total log-prob, continuation log-prob, continuation entropy (their Table 2 signal), CoT-decoding's
   Delta, and the multiple-choice choice. If recognition beats likelihood at equal pools, that is a direct answer to
   "choosing among starts needs outside evidence".
2. **Add the missing arms to the coverage curve:** beam search (all beams as the pool), diverse beam search, and
   duplicate-free sampling (stochastic beam search or arithmetic sampling), at 8, 16, 32. Report pass@k with the
   unbiased estimator used by Gekhman et al. and Sok et al.
3. **Run the same pipeline on a public long-tail single-answer set** (PopQA or EntityQuestions, plus TriviaQA / NQ to
   line up with Sok et al.'s Appendix H). This serves the "general for any fact" rule and gives the first
   per-popularity table for decoders.
4. **Branch beyond the first token.** Yeom et al.: about 80% of their commitment failures start right and diverge
   later; Ruscio and Thompson: a repaired first token leaves 62-70% of PopQA answers wrong; GCoT: backtracking at the
   first confidence dip helps. General form: branch again at the first low-confidence position of each continuation.
   For list answers: branch at the start of every item (Sok et al. name "the first token of each claim" as future
   work).
5. **Reach deeper ranks with the same budget.** The gold first token sits at ranks 6-50 for 30% and 51-1,000 for 27%
   of errors (Sok et al.); the teammate's median rank is 13. Sparse ranks (GCoT's Fibonacci seeds) or one start per
   surface-form cluster (Yeom et al., KeyNavi's finding that top tokens cluster) spend fewer starts on near-copies.
6. **Spend starts only where the first token is uncertain.** First-token entropy predicts errors (Gabriel and Wang;
   Sok et al. AUROC about 0.6-0.85) and the gold-cue gain grows with the number of first tokens in the model's
   top-p set (their Table 12). A budget rule from first-token entropy would cut cost on confident questions.
7. **For list answers, merge instead of choosing one candidate.** Atomic self-consistency keeps items supported
   across candidates; retrieval-constrained decoding scores items one by one. A per-item vote or per-item
   multiple-choice over the pool may add true items that no single candidate holds. This fits lists only.
8. **Candidates by prompting as a cheap rival:** "give k different answers" (verbalized sampling) and "an answer
   other than X" (KeyNavi). If these cover as well as forced starts, the token-level operation is not needed.
9. **Expect nothing from layer-contrast decoding, but show it.** DeCoRe's Table 2 gives a citable reason and one row
   in our table closes the question.

## Searches run

Web searches (in order; the tool allows no site-specific "cited by" pages, so citing papers came from the Semantic
Scholar API):
1. "CoT-decoding" top-k first token branching factual question answering knowledge recall
2. first token alternatives branching decoding closed-book QA long-tail entities correct answer low rank
3. Yeom 2026 answer commitment first decoding step language models factual QA
4. KeyNavi ICLR 2025 long-tail first token in-context navigation sampling diverse answers
5. beam search versus sampling large language models closed-book question answering coverage of correct answer oracle recall n-best
6. DoLa SLED contrastive decoding PopQA long-tail entities evaluation does not help
7. sampling temperature effect factual accuracy closed-book QA LLM pass@k samples contain correct answer 2025
8. prefill answer first token force alternatives greedy continuation select self-evaluation factual QA hallucination decoding 2025 2026
9. papers extending "Chain-of-Thought Reasoning without Prompting" Wang Zhou top-k first token paths uncertainty estimation factual
10. verbalized sampling diversity LLM 2025 arXiv; arithmetic sampling parallel diverse decoding LLM
11. decoding-time hallucination mitigation DoLa evaluated PopQA TriviaQA NQ closed-book accuracy marginal gains benchmark study
12. LLM answer candidates top-k tokens tree enumeration "knowledge" probing beam search closed-book hits@k parametric knowledge underestimated greedy
13. decoding strategy results by entity popularity long-tail PopQA beam search self-consistency sampling closed-book
14. openreview 2026 first-token branching factual recall "first token" enumerate candidates rerank closed-book LLM hidden knowledge decoding
15. LLM list questions multiple answers closed-book recall enumerate answers sampling union decoding "answer set" coverage
16. generate candidates then rerank with P(True) self-evaluation closed-book QA improves accuracy over greedy "sample and select" factual
17. Snel Oh 2025 first token hallucinated span uncertainty; Zeng 2026 first-token entropy reasoning step difficulty
18. backtracking decoding language model factual errors token-level rewind regenerate low confidence 2025 arXiv
19. enumerate top-k first answer tokens greedy completions each candidate answers uncertainty hallucination detection "first token" alternatives TriviaQA
20. beam search n-best answers closed-book QA LLM "oracle" top-k beam contains correct answer TriviaQA Natural Questions rerank
21. "Dynamic Self-Verify Decoding" arXiv
22. "CoT-decoding" limitation instruction-tuned models factual knowledge tasks no gain analysis replicate

Citation lists fetched: papers citing arXiv 2402.10200 (Semantic Scholar API, about 321 titles, screened by title);
papers citing arXiv 2412.20846 (1 title, unrelated).

Not run because the session's search limit was reached (to run in a follow-up):
- self-cueing / "tip of the tongue" methods that generate their own first-token or first-letter cue
- self-consistency or voting by entity-popularity bin on closed-book QA
- multiple-choice self-selection over top-k first-token candidates (a last check on key question 1)

Looked for and not found:
- A paper that uses the model's own multiple-choice question to select among forced first-token starts on closed-book
  facts.
- Oracle recall at equal k for forced starts vs beam search vs sampling on closed-book factual QA.
- Beam search, self-consistency or sampling results split by entity popularity.
- A replication or critique of CoT-decoding on factual QA; any paper that runs CoT-decoding on TriviaQA, NQ or PopQA.
- Quality-diversity decoding tested on factual recall.
- First-token branching for author lists or citations.
- Zeng et al. 2026 (first-token entropy and reasoning-step difficulty, cited by Sok et al.): not located.
- CoT-decoding's handling of duplicate or white-space first tokens: not stated in the copy I read.

Pages that could not be read: the arXiv PDF and HTML of 2402.10200 (binary / empty wrapper; the Hugging Face markdown
copy was used), the ACL Anthology PDF of DSVD, and the first Semantic Scholar request (rate limit; the retry worked).
