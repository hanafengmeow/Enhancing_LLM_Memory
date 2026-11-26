# D. Activation steering and other interventions on hidden states for factual recall (survey of 2026-11-26)

Written 2026-11-26 by a read-only research agent. Status: literature notes, not decisions. Nothing here is decided.

Scope: interventions on the internal states of a frozen language model that try to make it state facts correctly.
This file adds to the earlier reports in `docs/discussions/literature/` (report_steering_for_recall.md,
report_dynamic_steering.md, report_hallucination_probes.md, report_closest_work.md). It does not repeat them. Papers
those reports already cover are named only where I corrected or extended them.

## How to read this file

- **Read level** of each paper:
  - **FULL TEXT**: I fetched the paper's own HTML or PDF page in this session. A fetch tool read the page and
    answered my questions. For long papers it read only the first 100,000 characters, so appendices are often
    missing. I did not read the raw text line by line.
  - **ABSTRACT**: only the abstract or listing page was fetched.
  - **SNIPPET**: the paper appeared in a search result in this session; its page was not opened. The URL comes from
    the search result. Check before citing.
  - **[R]**: taken from the earlier reports in this folder, not re-read now.
- Every number is **their claim**, with its table, figure or section when the fetch gave one.
- "Random control" means random directions (or random features, neurons, heads) of the same size as the real
  intervention.
- "Relation to us" uses one tag: same operation as ours | baseline we must compare with | supports | contradicts |
  dataset we could use | background.

## Bottom line (8 lines)

1. I found **no verified result** where an intervention on the hidden states of a frozen model raises open-ended
   recall of long-tail facts above matched random-direction controls on held-out data. The answer of the
   2026-10-08 report still holds on 2026-11-26.
2. The gains that exist are of four other kinds: (i) the fact was blocked by something in the prompt (a false
   context, misleading few-shot examples) and the intervention removes the block; (ii) the fact was held back by
   training (censorship); (iii) the "vector" is built from the gold answer (an oracle); (iv) small gains
   (+1 to +3 points) on popular questions with no random control.
3. A new group of 2026 papers reports our kind of negative result: the signal can be read from the hidden state
   but steering along it does not correct the answer (Roy et al., Liu, Vankadaru et al., Lu et al.).
4. One October 2026 paper ("On the Tip of the Tongue") is close to our framing: many wrong answers are fixed when
   the first token of the gold answer is given, and the model's uncertainty peaks at the first answer token. It is
   a behavioural, oracle probe with no intervention on hidden states.
5. Interventions that worked at all were sensitive to **position**: at the subject's last token in layers 0-5
   (entity neurons), at a context token (Copy-to-Recall), before the answer rather than after it.
6. No steering paper I found reports its gain by entity popularity.
7. Several 2026 papers show that beating random controls is necessary but not sufficient (the effect can be more
   confabulation, or equal to a trivial baseline).
8. Prompting baselines beat steering wherever both were tested on facts (few-shot prompting on Qwen3-32B;
   chain of thought on TriviaQA).

---

## Corrections to items marked UNVERIFIED in the earlier reports

| Item in the earlier reports | What I found now | Source |
|---|---|---|
| Mean-centring (Jorgensen et al. 2023), venue UNVERIFIED | The arXiv page lists no venue. Treat as an arXiv preprint. | [arXiv 2312.03813](https://arxiv.org/abs/2312.03813) (ABSTRACT) |
| Im & Li 2025, venue UNVERIFIED | The arXiv page lists no venue; v2 is from January 2026. Title: "A Unified Understanding and Evaluation of Steering Methods". | [arXiv 2502.02716](https://arxiv.org/abs/2502.02716) (ABSTRACT) |
| Braun et al. 2025b (2505.24859), venue UNVERIFIED | Published in Findings of EACL 2026, pages 3849-3884; extended version of an ICML 2025 workshop paper. Title now "Beyond Multiple Choice: Evaluating Steering Vectors for Summarization". | [arXiv 2505.24859](https://arxiv.org/abs/2505.24859) (ABSTRACT) |
| BiPO numbers "not extracted" | The TruthfulQA and hallucination results are shown only in figures (Fig. 2, Fig. 6); the text gives no numbers. Hallucination is tested by open-ended generation scored by GPT-4 on the "unprompted hallucination" data of Rimsky et al. (700 train, 200 test), not on closed-book recall. TruthfulQA is scored as multiple choice (MC1, MC2). No random-vector control found in the text read. Layer 15 for Llama-2 is taken from CAA's sweep. The arXiv page read gives no venue. | [arXiv 2406.00045](https://arxiv.org/html/2406.00045) (FULL TEXT, last 3,690 characters not read) |
| SADI, "ICLR 2025 per repo notes" | The arXiv abstract page has no venue field. The venue is still not confirmed by a page I read. | [arXiv 2410.12299](https://arxiv.org/abs/2410.12299) (ABSTRACT) |
| TruthFlow, "ICML 2025 per repo notes" | The arXiv abstract page has no venue field. Not confirmed. | [arXiv 2502.04556](https://arxiv.org/abs/2502.04556) (ABSTRACT) |
| Tan et al., "NeurIPS 2024 per the listing [U]" | Confirmed: NeurIPS 2024 poster. Title now "Analysing the Generalisation and Reliability of Steering Vectors". | [NeurIPS page](https://neurips.cc/virtual/2024/poster/93224) (ABSTRACT) |
| Roy et al. 2026, "only rough text from the PDF" | Title "Detection Without Correction: A Robust Asymmetry in Activation-Based Hallucination Probing"; authors Dip Roy, Rajiv Misra, Sanjay Kumar Singh, Anisha Roy; v2 of 9 May 2026; no venue. Abstract: 7 models, 117M to 7B (GPT-2, Pythia, Qwen-2.5); steering along the probe direction fails to correct hallucinations in 7 of 7 models; output-confidence baselines beat the probes on detection above 410M parameters. | [arXiv 2604.13068](https://arxiv.org/abs/2604.13068) (ABSTRACT) |
| MoSV, abstract only | Still abstract only (OpenReview shows a bot check). Authors: Vedant Srinivas, Daniel Lee, Feolu Kolawole; poster at the ICML 2026 Workshop on Mechanistic Interpretability. The model, layer and split are not on the page. | [ICML page](https://icml.cc/virtual/2026/79587) (ABSTRACT) |
| Casademunt et al. 2026, "only the agent's summary seen" | Read now (Table 1). See entry B1. The earlier numbers were right (facts mentioned 44.9 to 61.8 with steering, 72.3 with 16-shot prompting). New: the vector is a generic "honesty" difference of means, no random-vector control is mentioned, and SAE-based elicitation was "largely ineffective". | [arXiv 2603.05494](https://arxiv.org/html/2603.05494) (FULL TEXT, first 100k characters) |
| ICV venue (ICML 2024), Obeso et al. venue, LRE venue | Not checked in this session. Still unverified. | - |

---

## Key question 1. Is there any verified result where a hidden-state intervention on a frozen model raises open-ended recall of long-tail facts above matched random-direction controls, on held-out data?

### Takeaway
No. I found none as of 2026-11-26. Every positive claim fails at least one of the four conditions (open-ended
recall, long-tail facts, random controls, held-out data). The table lists the closest ones with their control and split.

### Cited findings

| Claim | What rose | Control | Split | Why it does not answer the question |
|---|---|---|---|---|
| WACK (Simhi et al. 2024) | TriviaQA closed-book generation accuracy 49.42 to 62.17 (residual, dynamic) and 57.0 (attention, static), Table 1 | Only "no intervention"; no random vector found | 70/10/20 train/validation/test, 3 seeds | The errors are made by prepending 20 false question-answer pairs to questions the model answers correctly in 4-5 of 5 samples. The push removes a prompt-made block. Popular questions. [arXiv 2404.09971](https://arxiv.org/html/2404.09971v2) |
| MoSV (Srinivas et al. 2026) | DefAn exact match 19.7% to 22.1% (p = 9.1e-6); single-vector CAA +0.3, not significant | Random routing (17.4%), not random directions | Not stated on the page | Abstract only; model unknown; no popularity split; workshop poster. [ICML page](https://icml.cc/virtual/2026/79587) |
| Copy-to-Recall (Farahani et al. 2026) | True-object exact match from near 0 to about 66% (PopQA) and 42-53% (EntityQuestions) for Gemma2-2B | None reported | Not described as held-out in the text read | The model had the answer; a false context in the prompt had overridden it. Works only when the vector is added at the false object token inside the context. Models of 1-2B. [arXiv 2601.12075](https://arxiv.org/html/2601.12075v2) |
| JUICE (Li et al. 2025) | Accuracy on clean prompts (no context): Gemma 78.1 to 79.1, Llama2 82.5 to 82.2, Llama3 78.7 to 84.5 | Prompt instruction, PH3, an ablation without the second run; no random heads in the text read | Heads chosen on 4 samples; scaling on a validation set | Gains on clean prompts are a side result; facts are popular (capitals, founders, book authors); mixed sign. [arXiv 2503.10996](https://arxiv.org/html/2503.10996v2) |
| Entity cells (Yona et al. 2026) | After injecting one MLP neuron at a placeholder token: pass@5 63.3% vs 1.8% for a wrong neuron (Fig. 4) | Wrong-cell injection, mean-entity start | 2 questions per entity | Tested only on instances the model already answers correctly; 200 popular PopQA entities; the strength is chosen per entity. The authors do not test fixing wrong answers. [arXiv 2604.01404](https://arxiv.org/html/2604.01404v1) |
| Censored facts (Casademunt et al. 2026) | Qwen3-32B facts mentioned 44.9 to 61.8 with steering (Table 1) | No random vector mentioned | Layer and strength tuned on a dev set; 90 test questions | The facts are held back by training, not weakly stored. 16-shot prompting reaches 72.3. [arXiv 2603.05494](https://arxiv.org/html/2603.05494) |
| KAPPA (Park et al. 2026) | Free-form TruthfulQA 41.7 to 44.2 on Qwen2.5-7B (Table 4); multiple choice 56.7 to 73.5 on Llama-3.1-8B (Table 2) | CAA and DoLa as baselines; no random direction found | Each dataset's own training split for the probes | Mostly multiple choice; "gains on knowledge benchmarks are modest" (App. E.1); no long-tail data. [arXiv 2509.23782](https://arxiv.org/html/2509.23782v4) |
| SADI, TruthFlow, ACT, Fusion Steering | TriviaQA +2.4 EM; NQ/TriviaQA +0.9 to +1.1; NQ +1.9; SimpleQA with gold-answer vectors | - | - | [R] Already in the earlier reports: small gains on popular questions or an oracle. Not re-read. |

Negative results on the same question (all 2026):

- Steering along a hallucination-probe direction "fails to correct hallucinations" in 7 of 7 models (117M-7B). —
  [Roy et al., arXiv 2604.13068](https://arxiv.org/abs/2604.13068) (ABSTRACT)
- On MedQA with Llama-3.1-8B, 29 steering configurations give a change of about 0 with confidence intervals that
  include 0; mode-specific steering corrects 32.0% of errors and damages 17.4% of correct answers (net -0.2 points);
  10 random directions give +0.3 points (sd 1.8) in the erasure test; "no individual positive change survives Holm
  correction". — [Liu, arXiv 2605.05715](https://arxiv.org/html/2605.05715) (FULL TEXT, first 100k characters).
  Note: MedQA is multiple-choice medical reasoning, not fact recall.
- Across 16 model-dataset pairs of medical QA, hallucination is detectable (AUROC 0.77-0.86) but steering the
  neurons most tied to it "does not reliably correct it". — [Vankadaru et al., arXiv 2607.00158](https://arxiv.org/abs/2607.00158) (ABSTRACT)
- Steering turns "deceptive" answers (knowledge present, not expressed; made by DPO training) into correct ones in
  about 45-47% of cases, but hallucinated answers (knowledge absent) into correct ones at a rate "approaching zero"
  (Fig. 7). — [Lu et al., arXiv 2602.14529](https://arxiv.org/html/2602.14529v1) (FULL TEXT, first 100k characters)
- On a benchmark of extrinsic (factual) hallucination, PreciseWikiQA with a 4,000/1,000/5,000 split, five
  training-free steering methods are "largely ineffective" on Qwen-2.5-7B and "slightly" better on Llama-3.1-8B;
  it is the hardest behaviour to steer. Numbers are only in figures. —
  [SteeringControl, arXiv 2509.13450](https://arxiv.org/html/2509.13450v1) (FULL TEXT)
- On TriviaQA (N = 500), a learned hidden-state adapter (TRACE-LD) changes accuracy by -1.4 (Llama-3-8B) and -0.8
  (Qwen2.5-7B); chain of thought gives +5.6 and +16.0 (Table 6). —
  [Sun, arXiv 2606.12160](https://arxiv.org/html/2606.12160v2) (FULL TEXT)
- Ablating the top 200 "entity recognition" SAE features in a 27B Qwen model beats a random-feature null by 4-8
  standard deviations, but an audit shows the effect is "induced confabulation": the known-entity wrong-answer rate
  rises from 62% to 77% and the correct-answer rate falls from 8% to 0%. —
  [Vicentino, ICML 2026 workshop](https://icml.cc/virtual/2026/79571) (ABSTRACT)
- Stored per-fact activation shifts give clean use of the fact in at most 15% of replies. — [R] Jumle 2026,
  report_dynamic_steering.md.

### Inferences
- The literature now separates three cases, and steering helps only in the first two: (1) the answer is blocked
  by the prompt or by training; (2) the model has a refusal or "unknown" default that can be switched; (3) the
  model's own generation path does not reach the fact. Our recognised-but-not-recalled papers are case 3. I found
  no positive result for case 3. (My inference from the table above.)
- Lu et al. read their near-zero flip rate as "knowledge is absent". Our papers pass a recognition test, so their
  explanation does not cover our case. Our negative result on recognised facts is therefore a different data point
  from theirs, not a repeat. (Inference.)
- A positive result with 20 or more random controls on a held-out test, by popularity bin, would still be new.
  So would a careful negative one at 32B on recognised facts: the existing negative papers are at 8B or below, on
  popular questions or medical multiple choice, and none uses a recognition-verified set. (Inference.)

### Gaps
- MoSV's full text could not be read (OpenReview bot check). Its model, layer, split and whether random
  directions were tested are unknown.
- REAL (ICLR 2026) reports open-domain QA "under knowledge conflicts"; its PDF was blocked and I do not know
  whether it has closed-book numbers. — [ICLR page](https://iclr.cc/virtual/2026/poster/10009719) (SNIPPET)
- The EMNLP 2026 Findings paper on a "pre-generation epistemic routing axis" says dense residual edits "can move
  many hallucinations toward abstention or correctness" but the abstract gives no counts and no controls. —
  [Bakos et al.](https://aclanthology.org/2026.findings-emnlp.1324/) (ABSTRACT)
- I did not find any steering paper with results split by entity popularity. Brzezinka (entry B3) uses
  popularity deciles, but for a familiarity probe and refusal, not for recall gains.

---

## Key question 2. Which interventions act at the first answer token or just before a name, and what do they report?

### Takeaway
Few do. The clearest evidence about the first answer token is behavioural (prefilling the gold first token fixes
one fifth to one half of errors). Hidden-state interventions that name a position report that the position decides
success: the subject's last token in early layers, or a context token; the last prompt token was "too late" in one
study. I found no intervention applied just before each name inside a list.

### Cited findings
- **First answer token, behavioural.** Prefilling the first token of the gold answer corrects "about one-fifth to
  one-half" of baseline errors across 16 models (270M-72B) on TriviaQA, NQ-Open and WebQuestions (Sec. 5.2, Fig. 3,
  Table 6); the first token alone "recovers more errors than all longer prefixes combined" for Llama-3.1-8B
  (Sec. 5.4); uncertainty peaks at the first answer token (Sec. 3). Random first tokens lower accuracy (App. C).
  The model continues the correct start more confidently than a matched wrong start in about 60-67% of questions
  (Sec. 6.2, Table 2), but "a gold-free search over first characters gains little" (App. H). —
  [Sok et al., arXiv 2610.23400](https://arxiv.org/html/2610.23400) (FULL TEXT, first 100k characters)
- **First generated token, learned vector.** A steering vector trained with RL at the last layer of
  Qwen2.5-Math-7B acts as a bias on the first generated token: its top logit-lens token is "To", and simply
  prepending "To" recovers about 75% of that vector's gain. (Math reasoning, not facts.) —
  [Sinii et al., arXiv 2509.06608](https://arxiv.org/html/2509.06608v4) (FULL TEXT)
- **First output token only.** Prototype-based dynamic steering pushes only at the first output token (GSM8K). —
  [R] report_dynamic_steering.md.
- **Last prompt token is too late (for context arbitration).** Adding the recall vector at the subject token or at
  the last token "did not restore the true answer"; it worked only at the false object token in the context, in
  early layers. — [Farahani et al., arXiv 2601.12075](https://arxiv.org/html/2601.12075v2) (FULL TEXT)
- **Before the answer beats after the answer.** Steering vectors computed from states before the answer work
  better than vectors from after it (Fig. 8). — [Simhi et al., arXiv 2404.09971](https://arxiv.org/html/2404.09971v2) (FULL TEXT)
- **Subject's last token, layers 0-5.** Entity-selective MLP neurons sit at the final token of the entity span;
  99.0% of entities peak in layers 0-5 (Sec. 5.1) in Qwen2.5-7B. —
  [Yona et al., arXiv 2604.01404](https://arxiv.org/html/2604.01404v1) (FULL TEXT)
- **Last input position, then all generated tokens.** SpARE edits SAE features at the last input position; KAPPA
  edits from the last prompt token through all generated tokens; CAA and BiPO add the vector at every generated
  position. — [SpARE](https://arxiv.org/html/2410.15999v2), [KAPPA](https://arxiv.org/html/2509.23782v4),
  [BiPO](https://arxiv.org/html/2406.00045) (FULL TEXT each)
- **Lists of answers.** For questions with several answers (three cities of a country, songs of an artist), the
  model first promotes all answers and then suppresses the ones already written: attention moves subject
  information to the last token in middle layers, MLPs promote all plausible answers, and from about layer 28
  attention and MLPs suppress earlier answers. Only correct cases were analysed. —
  [Yan & Jia, arXiv 2502.20475](https://arxiv.org/html/2502.20475v3) (FULL TEXT)
- **Before the reasoning starts.** A probe at the last token before chain of thought predicts the final yes/no
  answer (AUC above 0.9 on most tasks); steering along it flips answers in over 50% of cases. They only steer
  correct answers toward wrong ones. — [Cox et al., arXiv 2603.01437](https://arxiv.org/html/2603.01437v1) (FULL TEXT)

### Inferences
- The teammate's lens result (true first token at median rank 13 at the first answer position) and Sok et al.'s
  cueing result point at the same place: the first answer token. Sok et al. show the benefit of getting it right;
  they do not show any non-oracle way to get it right, and their own gold-free search failed. (Inference.)
- Our CAA and BiPO pushes acted at the last prompt token and every generated token at layers 0-63 (CAA) or 15
  layers (BiPO). The position-specific papers above suggest two untested places for us: the subject tokens in early
  layers, and the first answer position alone. Neither paper shows that such a push helps for facts the model fails
  to recall; both only show where the state is sensitive. (Inference.)

### Gaps
- No paper found that pushes at the separator before each name of a list, or gates a push name by name. (The
  2026-10-08 probe report found the same gap.)
- Sok et al. report no popularity split and no hidden-state analysis.

---

## Key question 3. Which negative results match ours (a tune gain that vanishes on test; all contrast differences collapsing to one direction)?

### Takeaway
"Readable but not correctable" is now reported by at least five 2026 papers. The exact pattern "selected on tune,
gone on test" is rarely written up for steering; the closest are papers that show how noise, selection and weak
baselines create apparent gains. The collapse of contrast vectors to one shared direction is reported for other
behaviours and read as "one domain-general direction", not as a failure.

### Cited findings
**(i) Gains that shrink or vanish under stricter evaluation**
- With N = 200, seed variance is ±1.3% and the minimum detectable effect is 4.8 points; with training data that
  overlaps the test set (27.2%) a method gains +7.5 points, with out-of-distribution training +1.0 (Table 4); at
  full scale (N = 817) "no token-level method is significant". —
  [Sun, arXiv 2606.12160](https://arxiv.org/html/2606.12160v2) (FULL TEXT)
- A probe-based abstention score has AUROC 0.716 on the held-out split and 0.610 on the test set; across 29
  steering configurations no positive change survives multiple-comparison correction; the power per single test is
  about 20%. — [Liu, arXiv 2605.05715](https://arxiv.org/html/2605.05715) (FULL TEXT)
- A steering direction beat all 39 layer- and norm-matched random directions on 42 held-out pools, yet (a) a
  uniform random policy also beat every random control, (b) against controls built the same way it ranked 10th of
  36, (c) executed episodes showed no detectable improvement. "Outperforming a random-direction bank does not by
  itself establish policy improvement." — [Aluguvelly, REALM 2026](https://aclanthology.org/2026.realm-1.49/) (ABSTRACT)
- Counter-example for behaviours (not facts): validation-selected CAA effects generalise to held-out data with
  rho = 0.945 on seven behaviours and four models. — [Raj, arXiv 2611.06001](https://arxiv.org/abs/2611.06001) (ABSTRACT)
- "Some interventions are less effective than previously reported." —
  [Pres et al., arXiv 2410.17245](https://arxiv.org/abs/2410.17245) (ABSTRACT)

**(ii) Contrast vectors collapsing to one direction**
- Reasoning-calibration vectors from mathematics, code and logic: 87.0% of their squared variation lies along one
  singular direction; the pooled and the averaged vector have cosine 0.981; no domain vector beats the others on
  its own domain. — [Yang et al., NeurIPS 2026 AI4GOOD workshop](https://neurips.cc/virtual/2026/165323) (ABSTRACT)
- The failure-mode signal shares 85-88% of its direction with task-critical computation, the within-class variance
  is larger than the gap between class means, and the per-instance correlation between probe score and steering
  effect is r = -0.002. — [Liu, arXiv 2605.05715](https://arxiv.org/html/2605.05715) (FULL TEXT)
- The hallucination signal is "distributed and redundant": random subsets of a few hundred neurons recover nearly
  all of it. — [Vankadaru et al., arXiv 2607.00158](https://arxiv.org/abs/2607.00158) (ABSTRACT)
- Higher cosine agreement between per-example differences predicts better steering (so agreement alone is read as
  a good sign in that literature). — [R] Braun et al. 2505.22637; seen again in search.
- IDEEA's matched cluster directions average back to the input-independent direction; L2S finds vectors within one
  behaviour highly similar. — [R] report_dynamic_steering.md.

**(iii) Random directions that do something**
- A norm-matched random direction orthogonal to the probe flips binary answers up to about 0.5 of cases (the level
  of random guessing) before generations stop parsing (Fig. 3). —
  [Cox et al., arXiv 2603.01437](https://arxiv.org/html/2603.01437v1) (FULL TEXT)
- Random-direction steering raises harmful compliance from 0% to 1-13% depending on the model. —
  [Korznikov et al., arXiv 2509.22067](https://arxiv.org/abs/2509.22067) (ABSTRACT; a search snippet gave "2-27%",
  which I could not match to the abstract page)
- Gaussian noise added to the **weights** raises the scores of models that underperform on purpose, while normal
  models degrade. — [Tice et al., NeurIPS 2025, arXiv 2412.01784](https://arxiv.org/abs/2412.01784) (ABSTRACT)
- Random directions did not produce the target behaviour and degraded output instead (refusal in Gemma-4-12B);
  a random vector of the same size made answers longer with no accuracy benefit (reasoning). —
  [Brzezinka](https://huggingface.co/papers/2607.13568) (FULL TEXT), [Yang et al.](https://neurips.cc/virtual/2026/165323) (ABSTRACT)

### Inferences
- Our tune +4.2 then test +0.48 (CAA), and tune +6.36 then test -0.09 (BiPO), fit the pattern Sun and Liu describe:
  many settings, small samples, a detectable effect larger than the true one. With 16 layers x 6 strengths (CAA)
  and 15 layers x 3 strengths (BiPO) scanned on 566 papers, a best-cell gain of a few names per 100 papers is what
  selection alone can give. (Inference; our numbers are from the project context, their numbers from the papers.)
- Our finding "random directions of the same norm rescue similar papers" has a reading supported by two papers: a
  generic push changes the first tokens (Cox: random flips up to chance; Sinii: a vector acts as a first-token
  bias), and Sok et al. show that a different first token is what fixes many errors. A random push may work like
  sampling a different start. This predicts that the rescued papers are those where the true first token already
  has some probability. It is testable on our stored runs. (Inference.)
- The collapse of our per-paper CAA differences to one direction (cosine 0.99-1.00 at layers 24+) matches the
  "one shared direction" finding of Yang et al. In that literature it is read as: the contrast isolates a generic
  behaviour (there, "deliberate more"; for us, probably "choose the recognised option"), with nothing specific to
  the item. (Inference.)

### Gaps
- I found no steering paper that reports the full path "grid on tune, one setting to test, null on test" for
  factual recall. Ours would be among the first to report it that way.
- No paper measured whether random-direction rescues and real-vector rescues are the same items.

---

## Key question 4. What must a steering section contain to be credible, according to this literature?

### Takeaway
Random controls of matched size, a prompting baseline, a held-out test with paired intervals, side-effect
measures, and an audit of what the changed answers actually are. Recent papers add that beating random controls is
not enough.

### Cited findings
- **Four properties** current evaluations lack: contexts close to the downstream task, model likelihoods taken
  into account, comparisons standardised across behaviours, and baselines. —
  [Pres et al., arXiv 2410.17245](https://arxiv.org/abs/2410.17245) (ABSTRACT)
- Test in open-ended generation, not only multiple choice; report failure cases; report side effects (small
  versions of standard benchmarks, perplexity on good text); compare with fine-tuning. —
  [Braun et al., "A Sober Look at Steering Vectors for LLMs"](https://www.lesswrong.com/posts/QQP4nq7TXg89CJGBh/a-sober-look-at-steering-vectors-for-llms) (FULL TEXT, forum post)
- **Seven-point checklist** (Table 8): report train/eval overlap; more than one judge family; two judge prompt
  variants; beat temperature and top-p sweeps under matched conditions; report length-matched and non-refusal
  subsets; paired bootstrap intervals (at least 1,000 resamples); seed variance over at least three seeds. —
  [Sun, arXiv 2606.12160](https://arxiv.org/html/2606.12160v2) (FULL TEXT)
- Report **efficacy plus three kinds of specificity** (general ability, the control behaviour, robustness under
  shifted or adversarial inputs); "efficacy alone may give a misleadingly optimistic picture". Their closed-book
  check: exact match on NQSwap questions with no context is "preserved on average". —
  [Goyal & Daumé, arXiv 2602.06256](https://arxiv.org/html/2602.06256v1) (FULL TEXT, first 100k characters)
- Report effectiveness and **entanglement** (changes in other behaviours) together; no method wins on all models. —
  [SteeringControl, arXiv 2509.13450](https://arxiv.org/html/2509.13450v1) (FULL TEXT)
- "Significance against random-K is necessary but not sufficient"; audit the correctness of the changed answers. —
  [Vicentino](https://icml.cc/virtual/2026/79571) (ABSTRACT)
- **Five reporting controls**: trivial baselines, how the control directions are constructed, the inferential
  unit (group related items), state selection and horizon, and executed behaviour. —
  [Aluguvelly](https://aclanthology.org/2026.realm-1.49/) (ABSTRACT)
- A **positive control** that the hooks work (refusal steering, p = 0.008), 10 random directions, multiple-
  comparison correction, and pre-steering diagnostics (specificity ratio, within-class variance, cross-model
  stability). — [Liu, arXiv 2605.05715](https://arxiv.org/html/2605.05715) (FULL TEXT)
- Equal-norm random directions per layer, a four-part degeneration check (empty, repetitive, wrong language,
  token salad), an entity-disjoint held-out check, and a lexical baseline for the probe. —
  [Brzezinka](https://huggingface.co/papers/2607.13568) (FULL TEXT)
- Frame steering as gain **under a cap on capability loss** (1%, 3%, 5%); interventions that pass protected
  benchmarks "can still degrade untested capabilities or transfer unevenly to open-ended generation". —
  [Raj, arXiv 2611.06001](https://arxiv.org/abs/2611.06001) (ABSTRACT)
- Prompting and fine-tuning as baselines: prompting beats steering on AxBench ([R]); on censored facts 16-shot
  prompting beats steering, and random chat examples also helped, so the few-shot gain may come from filling the
  context. — [Casademunt et al.](https://arxiv.org/html/2603.05494) (FULL TEXT)
- For first-token interventions: a random first token and a plausible wrong first token as controls, and a
  crossed design matching correct and wrong starts by answer type and prior probability. —
  [Sok et al., arXiv 2610.23400](https://arxiv.org/html/2610.23400) (FULL TEXT)

### Inferences
- Our CAA test already has most of this: baseline in the same job, 20 random directions and a shuffled vector at
  test, a held-out test run once, a paired bootstrap over author blocks, rescued and lost papers by match level.
  What this literature adds that we do not yet report: (a) a sampling baseline (does the push beat sampling the
  answer at a temperature, the "beat temperature sweeps" item); (b) a prompting baseline on the same papers
  (few-shot, prefill, thinking on); (c) a positive control that the hook can change behaviour at the chosen layer
  and strength; (d) a general-capability check under the chosen strength; (e) a statement of the smallest effect
  the test could detect. (Inference; which of these exist in our runs I did not check.)

### Gaps
- No paper gives a standard for how many random directions are enough. Reported counts: 3 per layer (Brzezinka),
  10 (Liu), 39 (Aluguvelly), 50 examples with one random direction each (Cox).

---

## Map by type (every paper found, with its entry)

### (a) Steering that claims gains on open-ended, closed-book factual QA; recall vs abstention

**A1. WACK** — Adi Simhi, Jonathan Herzig, Idan Szpektor, Yonatan Belinkov, 2024, "Constructing Benchmarks and
Interventions for Combating Hallucinations in LLMs", arXiv 2404.09971 (venue not on the page).
[URL](https://arxiv.org/html/2404.09971v2). Read: FULL TEXT.
- Setting: Llama-2-7B, Goat-7B; TriviaQA (closed-book) and DisentQA (open-book). Keeps only questions where the
  gold answer appears in 4-5 of 5 samples. A closed-book hallucination is made by prepending 20 false QA pairs.
  1,000 examples per label, 70/10/20 split, 3 seeds. Metrics: classification accuracy, generation accuracy
  (20 greedy tokens), perplexity.
- Did: adds a steering vector at the MLP, attention, heads or residual stream; vectors from before or after the
  answer; static, or dynamic (only when a detector fires).
- Numbers: see key question 1. Residual static: generation 13.92 and perplexity 86.1 (baseline 8.39): it breaks
  the language model. Attention keeps improving without a perplexity cost (Fig. 7).
- Relation to us: **supports** (the residual stream is the riskiest place; pre-answer vectors work better).
  Differs: errors are prompt-made on known, popular questions; 7B; no random control.

**A2. MoSV** — Vedant Srinivas, Daniel Lee, Feolu Kolawole, 2026, ICML 2026 Workshop on Mechanistic
Interpretability. [URL](https://icml.cc/virtual/2026/79587). Read: ABSTRACT. Numbers in key question 1.
Relation: **baseline we must compare with** if we do dynamic steering; its random-routing control is the model
for ours. Differs: short answers in 8 structured domains; model unknown.

**A3. Copy-to-Recall** — Mehrdad Farahani, Franziska Penzkofer, Richard Johansson, 2026, "To Copy or Not to Copy:
Copying Is Easier to Induce Than Recall", accepted at EMNLP 2026 (arXiv comments), arXiv 2601.12075.
[URL](https://arxiv.org/html/2601.12075v2). Read: FULL TEXT.
- Setting: Gemma2-2B, T5Gemma-2B, OLMo-2-1B; PopQA and EntityQuestions; a built set of 7,642 instances over 27
  ParaRel relations, each with an irrelevant context and a relevant but false context.
- Did: "arbitration vector" = mean state with irrelevant context minus mean state with false context, at the
  subject, the false object or the last token; added only at chosen positions with strength 1 to 100.
- Numbers: strength +30 at the object token restores the true answer: about 66% (PopQA), 42-53%
  (EntityQuestions; text and caption disagree) for Gemma2-2B; 73-74% for T5Gemma; 25% and 36% for OLMo. Strength
  100 gives perplexity spikes and collapse. The other direction (make the model copy) needs only strength 3 and
  works at any position. No random control. Position comparison is qualitative (Figs. 7-9).
- Relation to us: **supports** (inducing recall is the hard direction; the last prompt token can be too late) and
  **dataset we could use** (PopQA, EntityQuestions). Differs: the block is a false context; our prompt has none.

**A4. KAPPA** — Yoonah Park, Haesung Pyun, Yohan Jo, 2026, "Bridging the Knowledge-Prediction Gap in LLMs on
Multiple-Choice Questions", ICML 2026 (arXiv comments), arXiv 2509.23782.
[URL](https://arxiv.org/html/2509.23782v4). Read: FULL TEXT (first 100k characters).
- Setting: Qwen2.5-7B, Llama-3.1-8B, Mistral-7B, Qwen3-4B/14B; six multiple-choice benchmarks; free-form check
  with a GPT-4o-mini judge.
- Did: two linear probes per layer at the last token of the answer prefix: a "knowledge" probe (gold labels) and a
  "prediction" probe (the model's own answer). The intervention is the smallest change of the state that makes the
  prediction coordinates equal the knowledge coordinates (Eq. 3), from the last prompt token through the generated
  tokens. So the push differs per item.
- Numbers: Llama TruthfulQA multiple choice 56.7 to 73.5 (Table 2). Free-form, Qwen2.5-7B (Table 4): TruthfulQA
  41.7 to 44.2, BBQ-Age 89.7 to 89.9, GSM8k 91.6 to 90.7. "Gains on knowledge benchmarks are modest" (App. E.1).
  Probes need labelled data from the same dataset; transfer across datasets is limited (Sec. 6.2).
- Relation to us: **same operation as ours** in spirit (close the gap between what the state encodes and what the
  model outputs) and a framing neighbour. Differs: the gap is inside one multiple-choice question, not between
  recognition and free recall; the probe classifies among given options and cannot name an answer that is not shown.

**A5. Controlled study of decoding-time methods** — Ao Sun, 2026, ICANN 2026, arXiv 2606.12160.
[URL](https://arxiv.org/html/2606.12160v2). Read: FULL TEXT.
- Setting: Llama-3-8B, Qwen2.5-7B, Llama-3.3-70B, Llama-3.2-1B; TruthfulQA (N = 817) and TriviaQA (N = 500).
  Methods: DoLa, ITI, contrastive decoding, learned adapters (TRACE-LD, HiddenSteer, LoRA), temperature, chain of
  thought, self-critique.
- Numbers: see key questions 1, 3 and 4. Temperature 0.3 alone gains +2.0 points on TruthfulQA, matching the
  learned methods (Table 2). DoLa and ITI were not run on TriviaQA.
- Relation to us: **supports** (learned hidden-state methods do not raise TriviaQA; chain of thought does) and
  gives the checklist. Differs: popular questions; 7-8B.

**A6. SteeringControl** — Vincent Siu, Nicholas Crispino, David Park, Nathan W. Henry, Zhun Wang, Yang Liu, Dawn
Song, Chenguang Wang, 2025, arXiv 2509.13450. [URL](https://arxiv.org/html/2509.13450v1). Read: FULL TEXT
(results only in figures).
- Setting: Qwen-2.5-7B, Llama-3.1-8B; five training-free methods (difference in means, ACE, CAA, PCA, LAT);
  extrinsic hallucination on PreciseWikiQA (4,000/1,000/5,000 over 10 difficulty levels), judged by Llama-3.3-70B.
- Numbers: none in text. Extrinsic hallucination is the hardest to steer; conditional steering (CAST) lowers
  entanglement.
- Relation to us: **supports**; PreciseWikiQA with difficulty levels is a **dataset we could use**.

**A7. Pre-generation epistemic routing axis** — Steve Bakos, Heidar Davoudi, Aijun An, 2026, Findings of EMNLP
2026, pp. 28066-28091. [URL](https://aclanthology.org/2026.findings-emnlp.1324/). Read: ABSTRACT.
- Setting: four instruction-tuned models of 7-9B; a balanced Wikipedia QA set with article-date splits; labels
  from repeated rollouts; MLP activations at the prompt only.
- Did: PCA finds one axis that orders outcomes abstain, hallucination, correct. Steering is used as "a bounded
  causal stress test": dense residual edits move many hallucinations toward abstention or correctness; sparse MLP
  edits localise the signal. The axis is framed as a "steering audit" showing where fixed edits help and where
  they lose correct answers or break outputs.
- Relation to us: **background**, possibly **supports**. Must be read in full: it may hold counts of
  hallucination-to-correct flips and their controls.

**A8. Deception vs hallucination** — Haolang Lu, Hongrui Peng, WeiYe Fu, Guoshun Nan, Xinye Cao, Xingrui Li,
Hongcan Guo, Kun Wang, 2026, arXiv 2602.14529. [URL](https://arxiv.org/html/2602.14529v1). Read: FULL TEXT (first
100k characters).
- Setting: Llama-3.1-8B-Instruct and a copy trained with DPO to deceive; 4,000+ entity questions (city, movie,
  player, song). Hallucination = knowledge absent but an answer given; deception = knowledge present, not
  expressed. Knowledge is checked by jailbreak probing (about 75% of deceptive cases keep it, Table 1).
- Did: rotates activations in a 2D plane (mean correct minus mean deceptive, plus a PCA component), keeping the
  norm; sweeps angles 10-350 degrees; a flip counts if any angle works.
- Numbers (Fig. 7): deceptive to correct about 45-47%; correct to deceptive 53-64%; hallucinated to correct
  "approaching zero".
- Relation to us: **supports** the null, with a caveat: "any angle works" is an oracle over 35 settings, so even
  the 45% is an upper bound. Differs: their non-expressed knowledge is made by training; ours is natural.

**A9. Decodable but not corrected** — Ming Liu, 2026, arXiv 2605.05715. [URL](https://arxiv.org/html/2605.05715).
Read: FULL TEXT (first 100k characters).
- Setting: Llama-3.1-8B-Instruct (Qwen2.5-7B as a check); MedQA (10,178 questions x 10 traces for labels; 1,273
  test questions) and 300 MMLU-STEM questions.
- Did: contrastive vectors (mean correct minus mean failure mode), probe weights, prompt-end vectors, rank-k
  subspaces; layers 15-17 or 3-5 layers; strengths 0.5-3.0 (1.5 is about 17% of the residual norm); concept
  erasure; a learned MLP.
- Numbers (Table 3): uniform steering -12.1 points; mode-specific -0.2; erasure -3.6 (p = 0.010); learned MLP
  +2.8 (p = 0.025, does not survive correction); probe-steering correlation r = -0.002; majority vote over 10
  samples +7.4 points.
- Relation to us: **supports**; it is the closest template for writing a negative steering result. Differs:
  multiple-choice medical reasoning, 8B.

**A10. Detection without correction** — Roy et al. 2026, arXiv 2604.13068. Read: ABSTRACT. See corrections table.
Relation: **supports**. Differs: models up to 7B; one layer and position.

**A11. Readable but not controllable** — Vijay Vankadaru, Asha Matthews, Tanya Roosta, Peyman Passban, 2026,
arXiv 2607.00158. [URL](https://arxiv.org/abs/2607.00158). Read: ABSTRACT. Four open models, medical QA sets,
16 model-dataset pairs. Numbers in key questions 1 and 3. Relation: **supports**.

**A12. MERA** — Anna Hedström, Salim I. Amoukou, Tom Bewley, Saumitra Mishra, Manuela Veloso, 2025, "To Steer or
Not to Steer? Mechanistic Error Reduction with Abstention for Language Models", arXiv 2510.13290.
[URL](https://arxiv.org/html/2510.13290v1). Read: FULL TEXT (first 100k characters).
- Setting: Llama-3.2-1B, Gemma-2-2B, Qwen-2.5-3B; classification and multiple-choice tasks only (spam, sentiment,
  MMLU subsets). No closed-book QA.
- Did: the direction is the weight of a linear probe that predicts the model's error; the strength per input has a
  closed form (push just enough to bring the predicted error under a threshold); if no threshold is confidently
  better on a calibration set, do not steer at all.
- Numbers (Table 1): large gains on spam and yes/no tasks; "MMLU subsets are hard to steer; gains near zero".
  No random control.
- Relation to us: **background**. The "do not steer unless calibration shows a gain" rule is the principled form
  of a gate.

**A13. REAL** — "REAL: Reading Out Transformer Activations for Precise Localization in Language Model Steering",
ICLR 2026. [URL](https://iclr.cc/virtual/2026/poster/10009719). Read: SNIPPET (the OpenReview PDF was blocked).
Search summary: selects attention modules by how well a learned encoding separates good from bad responses; eight
Llama and Qwen models; an average relative gain of 20% over ITI on TruthfulQA; open-domain QA under knowledge
conflicts. Relation: **background**; unknown whether it has closed-book numbers.

**A14. MechELK** — Ji-jun Park, Soo-joon Choi, Jiwon Jeong, Taeyang Yoon, Ju-Wan Lee, 2026, arXiv 2605.28825.
[URL](https://arxiv.org/abs/2605.28825). Read: ABSTRACT. Claims a three-stage frame (locate with SAEs and
patching, verify with causal probing, elicit with representation engineering) and "84.7% elicitation accuracy" on
TruthfulQA, a deception benchmark and Quirky LM, +6.2 over CCS. No models named; the page's date and id do not
match (id 2605, "submitted 7 April 2026"). Relation: **background**; low confidence until the full text is read.
It measures reading knowledge out, not better stated answers.

**A15. CASAL** — Wannan Yang, Xinchi Qiu, Lei Yu, Yuchen Zhang, Aobo Yang, Narine Kokhlikyan, Nicola Cancedda,
Diego Garcia-Olano, 2025, arXiv 2510.02324. [URL](https://arxiv.org/abs/2510.02324). Read: ABSTRACT. Trains one
sub-module of one layer so that the model answers what it knows and abstains otherwise; hallucination down 30-40%
on short-form QA. **It changes weights**, and the gain is abstention. Relation: **background**.

**A16. Steering Safely or Off a Cliff?** — Navita Goyal, Hal Daumé III, 2026, arXiv 2602.06256.
[URL](https://arxiv.org/html/2602.06256v1). Read: FULL TEXT (first 100k characters). Five methods (difference of
means, linear probe, supervised steering vector, rank-1 ReFT, partial orthogonalisation) on four 2-8B models;
over-refusal and NQSwap. Jailbreak robustness falls by 35-55% on Llama-8B after over-refusal steering; one method
loses 47% on MMLU for Qwen-7B. Relation: **background** for the evaluation frame.

**A17. The Elicitation Game** — Felix Hofstätter, Teun van der Weij, Jayden Teoh, Rada Djoneva, Henning Bartsch,
Francis Rhys Ward, 2025, arXiv 2502.02180. [URL](https://arxiv.org/abs/2502.02180). Read: ABSTRACT. Models with a
capability hidden behind a password: prompting elicits it in multiple choice; activation steering fails to;
only fine-tuning works for code. Relation: **supports** (steering is the weakest elicitation tool).

**A18. On the Tip of the Tongue** — Jaewon Sok, Jewon Yeom, Seonghyeon Park, Jeongjae Park, Hwiyeong Lee, Taesup
Kim, 2026, arXiv 2610.23400 (venue not stated). [URL](https://arxiv.org/html/2610.23400). Read: FULL TEXT (first
100k characters).
- Setting: 16 open models, 270M-72B (Gemma-3, Qwen-2.5 up to 72B, Llama-3.x up to 70B); TriviaQA, NQ-Open,
  WebQuestions, MKQA in 7 languages; judge gpt-oss-120b.
- Did: prefill the first token of the gold answer, then let the model continue greedily. No hidden states used.
- Numbers: see key question 2. Also: sampled chain-of-thought (pass@16) recovers 77% (8B) and 62% (70B) of the
  errors that the cue recovers (Fig. 7). About 41-43% of errors have a candidate from the model's own top tokens
  that is a prefix of the gold first token (Table 1).
- Relation to us: **supports** our lens finding and is a **threat** to framing (see Threats). Differs: short
  answers, popular questions, no popularity split, an oracle cue, no intervention on states.

**A19. VAKE** — Zuocheng Ying and 8 others, 2026, "From Storage to Access", arXiv 2608.18581.
[URL](https://arxiv.org/abs/2608.18581). Read: ABSTRACT. A two-stage RL method: the model first writes bridging
facts into an incomplete retrieved graph, then learns to answer from the original input. Seven benchmarks, 3-14B.
Trained, and with retrieval. Relation: **background** (same "storage vs access" framing; not frozen).

**A20. Submerged knowledge** — Xingjian Tao, Yiwei Wang, Yujun Cai, Zhicheng Yang, Jing Tang, arXiv 2412.20846
(v2 January 2026; ICLR 2026 per a proceedings link in search, not on the arXiv page).
[URL](https://arxiv.org/abs/2412.20846). Read: ABSTRACT. Correct answers often sit among the high-probability
tokens but are not selected; proposes Hits@k; few-shot prompts that allow "unsure" suppress correct answers.
Relation: **supports** the "answer is ranked high but not chosen" picture.

### (b) Steering the "unknown entity" or refusal feature; eliciting held-back facts

**B1. Censored LLMs as a testbed** — Helena Casademunt, Bartosz Cywiński, Khoi Tran, Arya Jakkli, Samuel Marks,
Neel Nanda, 2026, arXiv 2603.05494 (listed at ICML 2026 per a search result, not confirmed on the page).
[URL](https://arxiv.org/html/2603.05494). Read: FULL TEXT (first 100k of 169k characters).
- Setting: **Qwen3-32B** and Qwen3-VL-8B-Thinking; 90 questions on censored topics with facts from an uncensored
  model; judge Gemini 3 Flash.
- Table 1, Qwen3-32B (honesty / facts mentioned / responses with lies): baseline without thinking 42.8 / 44.9 /
  36.6; with thinking 42.1 / 48.3 / 36.6; assistant prefill 53.4 / 52.3 / 29.0; next-token completion without the
  chat template 62.9 / 53.5 / 16.9; steering 59.5 / 61.8 / 24.8; system prompt 52.3 / 57.2 / 35.2; honesty
  fine-tuning 52.0 / 55.4 / 32.9; 16-shot prompting 66.1 / 72.3 / 20.7.
- Steering vector: difference of means on "instructed pairs" honesty data, at 50% or 75% of depth; layer and
  strength tuned on a dev set. No random-vector control mentioned. SAE-based elicitation (App. M) "largely
  ineffective". Random chat examples as few-shot also helped.
- Relation to us: **baseline we must compare with** (same model; shows which prompting baselines a reviewer will
  expect: few-shot, prefill, no chat template). Differs: the facts are suppressed by training and the model
  sometimes states them; ours are long-tail facts never stated.

**B2. Hallucination-induction, not calibration** — Caio S. Vicentino, 2026, ICML 2026 Workshop on Mechanistic
Interpretability. [URL](https://icml.cc/virtual/2026/79571). Read: ABSTRACT.
- Setting: Qwen3.6-27B with a Top-K SAE. The best single latent (layer 31) separates known from unknown entities
  with AUROC 0.814; a logistic probe 0.887; difference of means 0.859.
- Did: single-feature steering (null effect on refusal); ablation of the top 200 features (4-8 sd above a random
  null); correctness audit with an LLM judge.
- Relation to us: **supports** (pushing the "known entity" signal gives confabulation, not recall) and gives the
  methodological point "random control is necessary, not sufficient". Differs: 27B Qwen variant; entity questions.

**B3. Graded entity-familiarity readouts** — Grzegorz Brzezinka, 2026, arXiv 2607.13568 (preprint under review).
[URL](https://huggingface.co/papers/2607.13568). Read: FULL TEXT (first 100k characters).
- Setting: 12 models (Bielik, PLLuM, Gemma-4, Qwen3 1.7-14B); 1,200 real Polish entities in ten Wikipedia-pageview
  deciles plus 240 made-up ones.
- Did: a familiarity probe at the last prompt token; on Gemma-4-12B, a rank-one familiarity direction (layer 30)
  added during generation over a 13-point dose grid (5,040 generations), with three equal-norm random directions
  per layer.
- Numbers: refusal on well-known entities 0.24 to 1.00 and on unknown ones 0.73 to 0.00; random directions degrade
  output instead. Qwen3 gave zero refusals in 1,600 answers. The probe tracks popularity only weakly in Qwen3
  (rho at most 0.11).
- Relation to us: **supports** (familiarity is separable from the policy to answer; switching the policy does not
  add facts). Its popularity-decile design is a model for a per-bin report.

**B4. H-Neurons** — Cheng Gao, Huimin Chen, Chaojun Xiao, Zhiyi Chen, Zhiyuan Liu, Maosong Sun, 2025,
arXiv 2512.01797. [URL](https://arxiv.org/abs/2512.01797). Read: ABSTRACT. Fewer than 0.1% of neurons predict
hallucination; interventions link them to over-compliance. No claim that the intervention raises correct answers.
Relation: **background**.

**B5. Eliciting Secret Knowledge** — Cywiński et al., arXiv 2510.01070 (listed at NeurIPS 2026 per a search
result). [R] plus SNIPPET: prefill attacks beat white-box methods on fine-tuned secret-keeping models.
Relation: **background**.

**B6. Anthropic's known-entity circuit.** No 2026 follow-up on the hallucination circuit found (searched).
The 2025 result stands ([R]): boosting "known entity" features makes the model invent facts about an unknown
person. Relation: **supports**.

### (c) SAE and transcoder feature steering for knowledge; evaluations

**C1. SAEs can outperform simple baselines** — Mikkel Godsk Jørgensen, Lars Kai Hansen, 2026, arXiv 2605.31183.
[URL](https://arxiv.org/abs/2605.31183). Read: ABSTRACT. With supervised feature selection and labelling, SAE
steering comes close to a reference LoRA on AxBench; a search summary adds that it is "still not fully
competitive with prompting". Relation: **background**.

**C2. Coffee feature on coffins** — Raphael Ronge, Markus Maier, Frederick Eberhardt, 2026, arXiv 2601.03047.
[URL](https://arxiv.org/abs/2601.03047). Read: ABSTRACT. Reproduces SAE feature steering on Llama 3.1; steering
is fragile to layer, magnitude and context. Relation: **supports** (fragility).

**C3. GDM negative results for SAEs** — Lewis Smith, Senthooran Rajamanoharan, Arthur Conmy, Callum McDougall,
Tom Lieberum, János Kramár, Rohin Shah, Neel Nanda, 26 March 2025, forum post.
[URL](https://www.alignmentforum.org/posts/4uXCAJNuPKtKBsi28/negative-results-for-saes-on-downstream-tasks).
Read: FULL TEXT (post). SAE probes lose to dense linear probes out of distribution; the team deprioritises SAE
research. No steering experiment of its own. Relation: **background**.

**C4. RePS** — Zhengxuan Wu, Qinan Yu, Aryaman Arora, Christopher D. Manning, Christopher Potts, 2025, "Improved
Representation Steering for Language Models", arXiv 2505.20809 (NeurIPS 2025 per a search listing).
[URL](https://arxiv.org/abs/2505.20809). Read: ABSTRACT. A bidirectional preference objective (like BiPO, built
on SimPO) for steering vectors, LoRA and ReFT on Gemma 2B-27B; narrows the gap to prompting on AxBench concepts.
No factual task. Relation: **background**; the strongest trained-vector objective to cite next to BiPO.

**C5. Other SAE items (SNIPPET).** SAFER, NeurIPS 2026 listing: SAE feature trajectories used to abstain, AUROC
0.633 on TriviaQA ([URL](https://neurips.cc/virtual/2026/162629)). An ACL 2026 benchmark finds that steering one
SAE feature affects many concepts ([URL](https://aclanthology.org/2026.acl-long.782.pdf)). An informal forum post
on entity-recognition feature steering in Gemma-2-2B warns that large multipliers destroy the representation
([URL](https://forum.effectivealtruism.org/posts/9vkEpghkuEv5QtfKG/entity-recognition-feature-steering-in-gemma-2-2b)).
See also B1 (SAE elicitation ineffective), B2, and SpARE (H1).

I found no paper where clamping an SAE or transcoder feature turns wrong closed-book answers into right ones on a
benchmark.

### (d) Learned interventions with frozen weights

**D1. BiPO** — Yuanpu Cao, Tianrong Zhang, Bochuan Cao, Ziyi Yin, Lu Lin, Fenglong Ma, Jinghui Chen, 2024,
arXiv 2406.00045. [URL](https://arxiv.org/html/2406.00045). Read: FULL TEXT. See the corrections table. The vector
is trained with a DPO-style loss, the sign flipped at random each step, added to every token at one layer (15 for
Llama-2, 13 for Mistral). Evaluated on personas, TruthfulQA (multiple choice), unprompted hallucination,
jailbreaks, MMLU. No closed-book recall test, no random control found.
Relation: **same operation as ours**. Differs: behaviours, not facts; 7B.

**D2. One-shot optimised steering vectors** — Jacob Dunefsky, Arman Cohan, COLM 2025, arXiv 2502.18862.
[URL](https://arxiv.org/abs/2502.18862). Read: ABSTRACT. A vector optimised by gradient descent on a single
example transfers across inputs for refusal (96.9% attack success on HarmBench) and other safety behaviours.
Relation: **background**: a vector trained on one item carries a behaviour; no fact results.

**D3. Small Vectors, Big Effects** — Viacheslav Sinii and 8 others (T-Tech), arXiv 2509.06608 (v4, February 2026).
[URL](https://arxiv.org/html/2509.06608v4). Read: FULL TEXT. One steering vector per layer trained with RL,
weights frozen, on math; matches most of full RL tuning (Qwen 43.8 vs 42.9). Last-layer vector = first-token bias
(see key question 2). No random or norm-matched control. Relation: **supports** (a trained vector can act through
the first token alone); the RL analogue of Yang et al. 2605.07153 ([R], "RL unlocks" one-hop facts by fine-tuning).
Nobody has tested an RL-trained steering vector on closed-book facts (not found).

**D4. LatentSeek** — Hengli Li and 10 others, arXiv 2505.13308 (v3 January 2026; NeurIPS 2026 poster per a search
listing). [URL](https://arxiv.org/abs/2505.13308). Read: ABSTRACT. At test time, for each problem, the latent
representations are updated by policy gradient with a reward the model gives itself; GSM8K, MATH-500, AIME2024.
No factual QA. Relation: **background**; the template for a per-item, answer-free optimisation (see Ideas).

**D5. SLOT** — Yang Hu and 6 others, arXiv 2505.12392. [URL](https://arxiv.org/abs/2505.12392). Read: ABSTRACT.
A per-sample vector added to the last hidden layer, trained for a few steps on the prompt's own cross-entropy;
Qwen2.5-7B on GSM8K 57.54% to 66.19%. No factual QA. Relation: **background**.

**D6. Other test-time vectors (SNIPPET).** Model Whisper / TTSV, AAAI 2026: a prefix vector tuned to minimise
output entropy on the test set ([URL](https://arxiv.org/abs/2512.04748v1)). MISVO, "Minimally Invasive Steering":
vectors optimised at inference under a drift penalty ([URL](https://arxiv.org/pdf/2609.30218)).

**D7. ReFT / LoReFT.** No use of ReFT for closed-book factual recall found (searched twice). Rank-1 ReFT appears
as one method in Goyal & Daumé (A16) and in AxBench ([R]). Liu (A9) lists ReFT as untested future work.

**D8. Soft prompts and prefix tuning (SNIPPET, older).** Search results returned only the 2021 line of work:
soft prompts show that factual knowledge in language models was underestimated
([arXiv 2104.06599](https://arxiv.org/pdf/2104.06599.pdf); the search summary named the authors as "Jiang et al.",
which I did not verify), P-Adapters ([URL](https://ar5iv.labs.arxiv.org/html/2110.07280)), and prefix tuning used
to store new facts ([Novel-WD, arXiv 2408.17070](https://arxiv.org/html/2408.17070v1)). I found no 2025-2026 paper
that tunes a soft prompt on a frozen modern LLM and tests recall of held-out long-tail facts.

**D9. First-Order Steering** — Sri Pranav Kunda, Alexander Kurz, Tomas Dominik, Uri Maoz, 2026, arXiv 2610.04283.
[URL](https://arxiv.org/abs/2610.04283). Read: ABSTRACT. Derives steering vectors as a first-order approximation
of weight updates (LoRA to vector). No factual task. Relation: **background**: a way to turn a fine-tune that
works into a frozen-weight vector.

### (e) Input-dependent and conditional steering (only items newer than, or missing from, the 2026-10-26 report)

**E1. Dynamic Multimodal Activation Steering** — Jianghao Yin, Qin Chen, Kedi Chen, Jie Zhou, Xingjiao Wu, Liang
He, ICLR 2026, arXiv 2602.21704. [URL](https://arxiv.org/abs/2602.21704). Read: ABSTRACT. A database of
truthfulness steering vectors; at inference the most similar ones are selected by input similarity and applied to
chosen heads; vision-language models. Relation: **background**: this is the advisor's idea 2 (retrieve vectors by
similarity) already published, for image hallucination.

**E2. HiDRA** — Minh-Hieu Pham, Bach Do, Laziz Abdullaev, Tan Minh Nguyen, Khoat Than, 2026, arXiv 2606.15092.
[URL](https://arxiv.org/abs/2606.15092). Read: ABSTRACT. Training-free steering in a randomly projected
high-dimensional space, to catch non-linear class structure. Relation: **background**.

**E3. Angle-norm decomposition** — Georgii Aparin, Tatiana Gaintseva, 2026, arXiv 2606.06735.
[URL](https://arxiv.org/html/2606.06735). Read: FULL TEXT (first 100k characters). Seven models 1-70B; concept
control is mostly angular (norm-only probes are near chance: 53.8% vs 81.6% on TruthfulQA for Llama-3.1-8B), and
the norm controls stability. Relation: **supports** pushing as a share of the state's norm (our matched-dose
design) rather than with one additive coefficient.

**E4. SNIPPET items.** One-shot optimised vector for VLM hallucination: a single vector is nearly as good as
per-sample ones ([arXiv 2601.23041](https://arxiv.org/abs/2601.23041v1)). VERS, steering reasoning models by
editing activation explanations ([arXiv 2611.03040](https://arxiv.org/pdf/2611.03040)), November 2026.

Nothing newer than 2026-10-26 on dynamic steering for factual recall was found.

### (f) Attention, MLP memories, patching as a method, lens-based correction

**F1. SEKA / AdaSEKA** — Weixian Waylon Li, Yuchen Niu, Yongxin Yang, Keshuang Li, Tiejun Ma, Shay B. Cohen, 2026,
"Spectral Attention Steering for Prompt Highlighting", arXiv 2603.01281. [URL](https://arxiv.org/html/2603.01281).
Read: FULL TEXT (first 100k characters). Edits the key vectors of marked tokens before attention is computed;
Qwen3-4B/8B/14B, Gemma3. CounterFact efficacy on Qwen3-8B: PASTA 92.70, SEKA 99.08. Far cheaper than PASTA
(0.03 s vs 1.03 s per sample). **No closed-book result**: the new fact is given in the prompt.
Relation: **background**; a cheap tool if we want to raise attention to the subject tokens, on the Qwen3 family.

**F2. PRISM-Delta** — Yuyao Ge, Shenghua Liu, Yiwei Wang, Baolong Bi, Lingrui Mei, Jiayu Yao, Jiafeng Guo, Xueqi
Cheng, 2026, arXiv 2603.10705. [URL](https://arxiv.org/abs/2603.10705). Read: ABSTRACT. Steers keys and values
with a weight per head; best on 19 of 20 settings. Context highlighting only. Relation: **background**.
AutoPASTA ([arXiv 2409.10790](https://arxiv.org/abs/2409.10790), SNIPPET) picks the highlighted sentences itself.

I found no paper that raises attention to the subject tokens of a closed-book question and reports a recall gain.

**F3. Entity cells** — Itay Yona, Dan Barzilay, Michael Karasik, Mor Geva, 2026, "Friends and Grandmothers in
Silico: Localizing Entity Cells in Language Models", arXiv 2604.01404. [URL](https://arxiv.org/html/2604.01404v1).
Read: FULL TEXT.
- Setting: Qwen2.5-7B base (also Qwen2.5-7B-Instruct, Qwen3-8B, OLMo, Llama-3.1-8B, Mistral, OpenLLaMA); 200
  popular PopQA entities.
- Did: finds for each entity one MLP neuron at the entity's last token; multiplies it by a negative factor
  (ablation) or writes it at a placeholder token (injection, strength chosen per entity).
- Numbers: 99.0% of the neurons are in layers 0-5; 131 of 200 are "trustworthy"; injection pass@5 63.3% vs 1.8%
  for a wrong neuron. Weaker in Qwen3-8B (42 entities pass) and in other families (Llama-3.1-8B: 5 of 40
  injections pass, Table 4). Coverage is higher for popular entities.
- Relation to us: **background** with one direct lesson: the entity handle is at the subject, in the first
  layers, far from layers 24+ where our vectors acted. Differs: popular entities, already-correct answers.

**F4. Promote, Suppress, Iterate** — Tianyi Lorena Yan, Robin Jia, arXiv 2502.20475 (v3 September 2025).
[URL](https://arxiv.org/html/2502.20475v3). Read: FULL TEXT. See key question 2. Llama-3-8B and Mistral-7B;
accuracy on three-answer questions is low for long-tail subjects (artist songs 13.3%, actor movies 14.1% for
Llama). Relation: **background** for list answers (our author lists): the mechanism for the second and later
names includes suppression of names already written. Failures were not analysed.

**F5. MechLens** — Xueping Gao, 2026, arXiv 2606.07978. [URL](https://arxiv.org/html/2606.07978v1). Read: FULL
TEXT. On Qwen2.5-7B, 85.9% of correct answers never enter the top 10 at any intermediate layer (Table 5); scaling
the final LayerNorm by 1.2 gives +11.8% on TruthfulQA MC1 (Table 8); simple activation scaling (20 strategies)
gives at most +2% and up to -28% (Tables 11-12). Multiple choice, first token only. Relation: **background**;
warns that "the answer appears late" is normal in Qwen models, so a late rank is not by itself a sign of a
blocked answer.

**F6. Training-Free Looped Transformers** — Lizhang Chen, Jonathan Li, Chen Liang, Ni Lao, Qiang Liu, 2026,
arXiv 2605.23872. [URL](https://arxiv.org/html/2605.23872v1). Read: FULL TEXT (first 100k characters). Re-applies
a block of about 4 middle layers several times at inference with a Runge-Kutta update; no training. Gains of
+0.5 to +2.6 points on knowledge-heavy multiple choice (Qwen3-4B MMLU-Pro +2.64; Qwen3-30B-A3B at layers 22-24,
fixed in advance: CommonsenseQA +1.14). No closed-book QA. Relation: **background**; the current form of
"activation patching as a method" (re-running middle layers), after back-patching ([R] Biran et al.).

**F7. How Transformers Reject Wrong Answers** — Javier Marín, 2026, arXiv 2603.13259.
[URL](https://arxiv.org/abs/2603.13259). Read: ABSTRACT. Single-layer activation patching "yields no layer band of
consistent recovery" in the models where it could be read; the late-layer asymmetry does not localise to one
component. Relation: **background**; contrasts with the teammate's patching result at layers 48-52 (different
model and protocol).

**F8. Competition of Mechanisms** — Francesco Ortu, Zhijing Jin, Diego Doimo, Mrinmaya Sachan, Alberto Cazzaniga,
Bernhard Schölkopf, ACL 2024, arXiv 2402.11655. [URL](https://arxiv.org/abs/2402.11655). Read: ABSTRACT. Finds
attention positions that control how strongly the factual mechanism acts against a counterfactual one.
Relation: **background**.

**F9. SNIPPET items.** Memory injections, 2023: inserting a memory into hidden states improves multi-hop answers
([arXiv 2309.05605](https://arxiv.org/pdf/2309.05605)). Attention over question tokens by type, with suppression
interventions ([arXiv 2507.04404](https://arxiv.org/pdf/2507.04404)). Learning new knowledge weakens attention to
key entities ([Findings ACL 2026](https://aclanthology.org/2026.findings-acl.358.pdf)).

### (g) Why steering fails or does not generalise

**G1. Tan et al.**, NeurIPS 2024 (confirmed). [URL](https://neurips.cc/virtual/2024/poster/93224). ABSTRACT. [R]
for the content.

**G2. A Sober Look at Steering Vectors** — Joschka Braun, Dmitrii Krasheninnikov, Usman Anwar, Robert Kirk, Daniel
Tan, David Scott Krueger, 23 November 2024, forum post.
[URL](https://www.lesswrong.com/posts/QQP4nq7TXg89CJGBh/a-sober-look-at-steering-vectors-for-llms). FULL TEXT.
Many behaviours are unsteerable even after sweeping all layers and strengths; steering degrades capability;
multiple-choice evaluations overestimate. Relation: **supports**.

**G3. Pres et al.** — Itamar Pres, Laura Ruis, Ekdeep Singh Lubana, David Krueger, NeurIPS 2024 workshop,
arXiv 2410.17245. [URL](https://arxiv.org/abs/2410.17245). ABSTRACT. See key question 4.

**G4. Beyond Multiple Choice** — Joschka Braun, Carsten Eickhoff, Seyed Ali Bahrainian, Findings of EACL 2026,
arXiv 2505.24859. [URL](https://arxiv.org/abs/2505.24859). ABSTRACT. High steering strengths "consistently induce
degenerate repetition and factual hallucinations" in summaries. Relation: **supports**.

**G5. Beating a random-direction bank** — Avinash Goutham Aluguvelly, REALM 2026 (ACL workshop), pp. 724-737.
[URL](https://aclanthology.org/2026.realm-1.49/). ABSTRACT. See key questions 3 and 4. Relation: **supports**;
the strongest statement that our kind of control (rank among random directions) needs a trivial baseline next to it.

**G6. The Rogue Scalpel** — Anton Korznikov, Andrey Galichin, Alexey Dontsov, Oleg Y. Rogov, Ivan Oseledets, Elena
Tutubalina, arXiv 2509.22067 (v2 February 2026). [URL](https://arxiv.org/abs/2509.22067). ABSTRACT. Random
directions change behaviour (harmful compliance 0% to 1-13%). Relation: **supports** (random pushes are not
neutral).

**G7. Noise injection** — Cameron Tice and 9 others, NeurIPS 2025, arXiv 2412.01784.
[URL](https://arxiv.org/abs/2412.01784). ABSTRACT. Noise in the weights raises the score of models that hold a
capability back. Relation: **background** for reading our random-direction rescues.

**G8. Three Domains, One Direction** — Yung-Hsuan Yang, Wenyu Wang, Justin Tandon, Akhilesh Bitla, Kevin Zhu,
Madhur Panwar, Anusha Mujumdar, NeurIPS 2026 AI4GOOD workshop. [URL](https://neurips.cc/virtual/2026/165323).
ABSTRACT. See key question 3. Relation: **supports** (collapse to one direction).

**G9. Decoding answers before chain of thought** — Kyle Cox, Darius Kianersi, Adrià Garriga-Alonso, 2026,
arXiv 2603.01437. [URL](https://arxiv.org/html/2603.01437v1). FULL TEXT. See key questions 2 and 3. For a
reasoning model the probe is weaker and steering has "negligible effect beyond the orthogonal baseline" (App. F).
Relation: **background**.

**G10. How Far Can You Steer?** — Deepanshu Raj, 4 November 2026, arXiv 2611.06001.
[URL](https://arxiv.org/abs/2611.06001). ABSTRACT. See key questions 3 and 4. Relation: **background**.

**G11. Forecasting Side Effects of Activation Steering** — Chong Yong Ong, Alson Wei Jie Sim, Peixin Zhang, Jun
Sun, 2026, arXiv 2608.11227. [URL](https://arxiv.org/abs/2608.11227). ABSTRACT. A cross-effect matrix over 67
behaviours and three models: side effects are common, structured, often asymmetric, and predictable from unsteered
representations. Relation: **background**.

Also relevant here: Sun (A5), Liu (A9), Goyal & Daumé (A16), SteeringControl (A6), Vicentino (B2).

### (h) Knowledge-conflict and knowledge-selection steering (how a low-ranked parametric answer is made to win)

**H1. SpARE** — Yu Zhao, Alessio Devoto, Giwon Hong, Xiaotang Du, Aryo Pradipta Gema, Hongru Wang, Xuanli He,
Kam-Fai Wong, Pasquale Minervini, arXiv 2410.15999 (NAACL 2025 per [R]).
[URL](https://arxiv.org/html/2410.15999v2). Read: FULL TEXT (first 100k characters).
- Did: at the last input position, removes SAE features that drive the context answer and adds features that
  drive the memory answer, with per-input feature values, in middle layers (Llama3-8B layers 13-16).
- Numbers (Table 1, exact match of the memory answer on NQSwap): Llama3-8B 26.63 to 47.51 (in-context learning
  43.73); Llama2-7B 22.23 to 43.76; Gemma2-9B 26.32 to 44.11. "Input-independent" editing (fixed feature values)
  falls back to near the no-control level. No random-feature control. Never tested without context.
- Relation to us: **background**. Its ablation is the useful part: the push must be computed per input; a fixed
  one does nothing.

**H2. JUICE** — Gaotang Li, Yuzhong Chen, Hanghang Tong, "Taming Knowledge Conflicts in Language Models", ICML
2025 per search listings, arXiv 2503.10996. [URL](https://arxiv.org/html/2503.10996v2). Read: FULL TEXT (first
100k characters).
- Did: scores each attention head on 4 samples; keeps heads that help in every conflict type (top 5 or 10); runs
  the model twice: the first run saves those heads' outputs, the second adds scaled copies back.
- Numbers (memory answer accuracy, no conflict / substitution conflict / coherent conflict): Gemma 78.1 / 11.3 /
  0.2 to 79.1 / 75.3 / 73.4; Llama2 82.5 / 25.9 / 0.2 to 82.2 / 82.5 / 83.0; Llama3 78.7 / 11.0 / 0.4 to 84.5 /
  84.2 / 84.7. The single-run version (JuNe) is weaker (Gemma 59.4 and 52.7 under conflict).
- Relation to us: **baseline we must compare with** if we try head-level interventions: it is the only method
  here with a gain on clean prompts (+1.0 and +5.8 on two of three models). Differs: popular one-answer facts;
  models up to 8B.

**H3. PH3** — Zhuoran Jin and 8 others, 2024, "Cutting Off the Head Ends the Conflict", arXiv 2402.18154.
[URL](https://arxiv.org/abs/2402.18154). Read: ABSTRACT. Prunes conflicting heads found by path patching; steers
eight models toward internal memory (+44.0%) or toward context (+38.5%); also "improves performance on
open-domain QA" (no number in the abstract). Relation: **background**.

**H4. Hidden Commitment** — Samuel Dawit Assefa, Jae Won Cho, 2026, arXiv 2610.38296 (AI4Good at ICML 2026).
[URL](https://arxiv.org/abs/2610.38296). Read: ABSTRACT. In Qwen 0.8B a residual direction tracks which of two
conflicting documents the answer uses; steering it changes the chosen source. Relation: **background**.

**H5. SNIPPET items.** CoRect: logit-lens-guided hidden-state rectification for knowledge conflicts
([arXiv 2602.08221](https://arxiv.org/html/2602.08221v1)). ContextFocus: activation steering for context
faithfulness ([arXiv 2601.04131](https://www.arxiv.org/pdf/2601.04131)).

Summary for (h): every method that makes a low-ranked parametric answer win does so when the answer was
out-voted by a context in the prompt. The answer was the model's top choice without that context. None shows the
same for an answer that is low-ranked without any context.

---

## Ten papers we must read in full

1. **Sok et al., "On the Tip of the Tongue"** (arXiv 2610.23400). Closest framing; the evidence about the first
   answer token; the appendix on the failed gold-free search (App. H) was not read.
2. **Liu, "Decodable but Not Corrected"** (arXiv 2605.05715). The template for a credible negative steering
   result, with diagnostics; 48k characters not read.
3. **Casademunt et al., "Censored LLMs"** (arXiv 2603.05494). Same model as ours; the prompting baselines that
   beat steering; 69k characters (appendices on steering details, SAEs) not read.
4. **Farahani et al., "To Copy or Not to Copy"** (arXiv 2601.12075). Recall is the hard direction; the position
   result; PopQA and EntityQuestions.
5. **Yona et al., "Entity Cells"** (arXiv 2604.01404). Early-layer handle at the subject, on Qwen models, PopQA.
6. **Li et al., JUICE** (arXiv 2503.10996). The two-run head intervention and its gain on clean prompts.
7. **Yan & Jia, "Promote, Suppress, Iterate"** (arXiv 2502.20475). The only mechanism paper on list answers.
8. **Park et al., KAPPA** (arXiv 2509.23782). Per-item probe-gap steering and its small free-form effect.
9. **Srinivas et al., MoSV** (OpenReview 6RLSD6GnJC). Still unread in full; the only routed steering on factual QA.
10. **Bakos et al., "A Pre-Generation Epistemic Routing Axis"** (Findings EMNLP 2026). May contain the counts of
    hallucination-to-correct flips under steering; only the abstract was read.

Next five: Sun (2606.12160, the checklist), Vicentino (ICML 2026 workshop), Lu et al. (2602.14529), Brzezinka
(2607.13568, popularity deciles), Aluguvelly (REALM 2026, reporting controls).

## Threats to our novelty

| Threat | What it takes from us | What stays ours |
|---|---|---|
| Sok et al. 2026 (tip of the tongue) | The framing "the model knows it but cannot start it", the observation that the first answer token decides, and recognition after a cue (crossed-cue control). | They use the gold answer, no hidden states, short popular answers, no popularity bins, no list answers. A non-oracle way to get the first token right is open; their own attempt failed. |
| KAPPA (ICML 2026) | "Knowledge-prediction gap" and per-item steering to close it. | Their gap is inside a multiple-choice question; free-form gain is +2.5 on TruthfulQA; no long-tail facts. |
| Casademunt et al. 2026 | Steering to elicit facts on Qwen3-32B, with prompting baselines. | Their facts are censored, not long-tail; no random controls; no held-out test of a selected setting. |
| The "readable but not correctable" group (Roy, Liu, Vankadaru, Lu, Galeone [R], Jumle [R]) | A paper whose only message is "steering does not fix factual errors" is no longer new. | None of them uses recognition-verified facts, popularity bins, a 32B model, list answers, or 20 random controls on a held-out test. |
| Calderon et al., Gekhman et al. ([R]) | "Recall, not storage, is the bottleneck"; thinking as the remedy. | No hidden-state intervention. |
| Entity cells; Ferrando; Vicentino; Brzezinka | Interventions on entity knowledge and familiarity. | All switch refusal, or restore answers the model already gives. |
| MoSV; Yin et al. 2602.21704 | Routed or retrieved steering vectors, on factual QA (MoSV) or by similarity (Yin). | Not on long-tail recall. |

Not found (so still open, as far as my searches show): steering judged on recognised-but-not-recalled facts;
steering gains reported by popularity bin; an intervention before each name of a list; an RL-trained or
test-time-optimised vector tested on closed-book long-tail facts; a tune-to-test report with a random-direction
null for factual recall.

## Ideas this literature suggests (my inference, not a decision)

Each idea is stated for any fact (subject, relation, answer), as research.md requires. None is checked against our
runs.

1. **Work at the first answer token, without the gold answer.** Sok et al. show that the right first token fixes
   one fifth to one half of errors, and that the model's own continuation confidence prefers the right start only
   60-67% of the time. We have a stronger verifier than they used: the model's own recognition test. Idea: take the
   top-k first tokens at the first answer position, continue each, and let the recognition test choose. This is a
   decoding method, not steering; it would show how much a perfect push at that position could gain (an upper
   bound for any steering there). What it gives up: k forward passes per item.
2. **Test whether random-direction rescues are first-token changes.** If the rescued items are those whose answer
   changed at the first token, and the same items are rescued by sampling at a temperature, then a push at layers
   24+ acts as noise on the start, as Cox et al. and Sinii et al. suggest. This can be read from stored answers.
   It decides whether "steering" should be compared with a sampling baseline of equal cost.
3. **Move the push to the subject, early layers.** Entity cells (layers 0-5, subject's last token) and Farahani
   (the last token is too late) both say the sensitive place is not where we pushed. A scan of subject-token
   pushes at early layers would test this. Risk: both papers show sensitivity, not recall gains; for weakly stored
   subjects the early signal may simply be weak (entity-cell coverage is higher for popular entities).
4. **Per-item push computed from the item, not a shared vector.** SpARE's ablation (fixed values: no effect) and
   KAPPA (closed-form per-item change) both say the shared part does nothing. Our collapse result says the same.
   A per-item push needs a target that does not use the gold answer; the recognition readout is one candidate.
5. **Optimise the push at test time with the model's own recognition score as the reward** (LatentSeek-style,
   D4). No paper has tried this for facts. It turns "recognises but cannot recall" into the training signal. Risk:
   the optimisation may find answers that fool the recognition test (our floor check shows the test can be passed
   by team preference in low bins).
6. **Head-level two-run intervention (JUICE).** It is the only method with a gain on clean prompts. A test by
   popularity bin on our data would tell whether "memory heads" help where recall is weak. Risk: gains were on
   popular one-answer facts.
7. **For list answers, look at suppression.** Yan & Jia show that names already written are suppressed. If the
   model's wrong first names suppress or misdirect the later ones, the first name is again the lever (consistent
   with our first-name analysis of 2026-11-04). No paper has studied failures of this mechanism.
8. **Baselines to add before any new steering claim** (from B1, A5, A18): 16-shot prompting, answer prefill,
   next-token completion without the chat template, thinking on, sampling at a temperature with the same number of
   forward passes, majority vote.
9. **If the result stays negative, write it as "recognised, decodable, not correctable"** with Liu's diagnostics
   (per-item correlation between the probe score and the steering effect; a positive control that the hook works;
   the detectable effect size), Vicentino's audit of what the changed answers are, and Aluguvelly's trivial
   baseline next to the random bank.

## Searches run

Queries (web search; no project names, no personal names from the project, no file paths were used):

1. activation steering factual recall long-tail entities PopQA closed-book
2. steering "unknown entity" SAE latent hallucination refusal follow-up Ferrando "Do I Know This Entity" 2026
3. Casademunt censored Chinese LLM secret knowledge elicitation Qwen3 steering arXiv 2603.05494
4. steering vectors unreliable random direction control generalization out-of-distribution 2026 arXiv
5. attention steering subject tokens factual recall intervention PASTA follow-up head reweighting 2025 2026
6. test-time optimization steering vector per-instance factual question answering frozen model
7. sparse autoencoder feature steering factual knowledge evaluation clamping benchmark 2026
8. knowledge conflict steering parametric memory JUICE SpARE head intervention
9. steering vectors fail to improve factual accuracy negative result hallucination "random" control held-out 2026
10. ReFT LoReFT representation finetuning factual knowledge closed-book QA elicit latent knowledge
11. hidden-state intervention improves closed-book QA TriviaQA NQ-open "exact match" latent correction late layers 2026
12. back-patching hidden states improve factual recall "known but not recalled" intervention method
13. AxBench follow-up 2026 steering benchmark SAE outperform difference-of-means prompting
14. eliciting hidden knowledge model knows but fails to say activation intervention "recall" "recognition" gap steering 2026
15. amplify attention heads subject attribute extraction improve factual recall rare entities intervention
16. "steering" hallucination SimpleQA OR PopQA OR EntityQuestions activation vector abstention "long-tail" 2026 arXiv
17. noise injection random activation perturbation elicits hidden capability language model improves accuracy
18. LatentSeek test-time instance-level latent optimization self-reward frozen LLM
19. correct answer present in intermediate layers suppressed in late layers factual recall intervention restore "logit lens" hallucination 2026
20. steering vector "over-abstention" OR "unnecessary refusal" "I don't know" activation steering answers correctly known questions
21. steering vectors mostly shared direction mean shift bias contrastive differences high cosine similarity "single direction"
22. soft prompt OR prefix tuning elicit parametric knowledge frozen LLM long-tail facts PopQA recall 2025 2026
23. reasoning steering vector thinking direction improves factual recall without thinking tokens activation
24. attention knockout subject to last token information flow amplification improves factual recall accuracy intervention method 2026
25. hallucination despite knowing steering mitigation 2026 "knows" "hallucinates" intervention correct answer recovered
26. inference-time intervention truthfulness follow-up 2026 open-ended generation NQ-open TriviaQA accuracy heads
27. transcoder attribution graph intervention fix hallucination wrong answer factual recall feature steering
28. steering vector evaluation tune set gain does not replicate test "selection bias" OR "winner's curse" OR "overfitting"
29. Mixture-of-Steering Vectors sparse gating compositional hallucination mitigation DefAn openreview
30. activation steering knowledge neurons amplify long-tail knowledge recall frozen LLM entity popularity 2026 "low-frequency"
31. RePS reference-free preference steering AxBench improved representation steering
32. REAL ICLR 2026 head selection truthfulness steering knowledge conflicts open-domain QA
33. repeat layers at inference OR "layer looping" OR "re-feed hidden state" improves factual recall multi-hop back-patching follow-up
34. random steering vectors baseline surprisingly effective matched norm activation perturbation "random vector" steering control study
35. input-dependent steering vector hypernetwork per-query factual hallucination arXiv November 2026
36. DeepMind negative results sparse autoencoders downstream tasks steering deprioritising SAE research 2025
37. steering intervention at first answer token object token factual recall "first token" activation addition rank of correct answer
38. entity recognition SAE latents known unknown universality larger models steering reduce hallucination answer rate 2026
39. (extended) language model "tip of the tongue" OR "lost keys" recall failure activation intervention recovers encoded facts without retrieval
40. (extended) activation steering improves closed-book factual question answering accuracy held-out random direction baseline arXiv 2026 EntityQuestions
41. "hidden knowledge" LLM answer never sampled intervention surface correct answer internal probe steering decoding 2026
42. upweight attention to question entity tokens reduces hallucination closed-book QA no context attention intervention "subject tokens"
43. representation finetuning OR "prompt tuning" frozen LLM closed-book factual recall PopQA elicit stored facts unseen entities
44. SAE feature steering reduce hallucination factual QA accuracy TriviaQA "sparse autoencoder" intervention correct answers increase 2026
45. scaling MLP output OR "memory injection" subject token improves factual recall accuracy rare facts inference-time intervention long-tail
46. "A Sober Look at Steering Vectors for LLMs" alignment forum
47. activation steering reference OR citation hallucination author names intervention neurons 2026
48. secret knowledge elicitation follow-up 2026 censored model honesty steering truthfulness vector white-box elicitation
49. Anthropic interpretability 2026 hallucination "known answer" OR "can't answer" features intervention entity recognition circuit follow-up

Looked for and not found:
- A steering result on open-ended recall of long-tail facts with random-direction controls and a held-out test
  (queries 1, 9, 16, 30, 40).
- Any steering result split by entity popularity (1, 16, 30).
- ReFT or LoReFT, soft prompts or prefix tuning used to elicit held-out long-tail facts from a frozen modern LLM
  (10, 22, 43): only the 2021 soft-prompt line and prefix tuning for storing new facts came back.
- A test-time-optimised or hypernetwork-made steering vector tested on factual QA (6, 18, 35): only math and
  reasoning tasks.
- An attention intervention toward the subject tokens of a closed-book question with a recall gain (5, 15, 24, 42).
- A method that scales MLP outputs at the subject to improve rare-fact recall (45).
- SAE or transcoder feature clamping that turns wrong closed-book answers into right ones (7, 27, 44).
- A paper that reports "selected on tune, null on test" for steering factual recall (28).
- A 2026 follow-up by Anthropic on the known-entity / "can't answer" circuit (49).
- A follow-up to Casademunt et al. with new steering results (48).
- Dynamic steering for factual recall newer than 2026-10-26 (35).

Pages I could not read: the MoSV and REAL PDFs on OpenReview (bot check). Appendices beyond the first 100,000
characters of the long HTML pages (noted at each entry).
