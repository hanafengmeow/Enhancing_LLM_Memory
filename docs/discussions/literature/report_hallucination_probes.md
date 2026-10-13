# Literature report 3: hallucination detectors that read internal states, and detectors that gate generation

**Source:** session B (16e4e147), 2026-10-08, background agent "Survey hallucination detection probes" (report received 16:42 UTC; original file `aa6f98cd53315018f.md` in a temporary folder). Copied in full on 2026-10-13; nothing in the report was changed or re-checked. Status of everything in it: literature notes, not decisions.

**What the agent was asked:** The agent was asked to read primary sources on token- and entity-level hallucination detection from internal states (Orgad et al. 2025, Obeso et al. 2025, Ferrando et al. 2025, KEEN, Snyder et al. 2024, Ji et al. 2024, CH-Wang et al. 2024, SAPLMA, P(IK), semantic-entropy probes, HaloScope, INSIDE, SAT Probe, Lookback Lens) and on detectors used to gate an intervention, resample or abstain. Then, for our setup: where the "will this name be correct" signal lives (before generation, at the decision point before an entity, on the entity's first token, on exact answer tokens), typical AUCs and the margin over logit baselines, generalisation across datasets and popularity, how to label "retrieved" vs "fabricated" names with less noise, whether anyone has gated steering or resampling with such a detector, concrete risks for our design with a mitigation for each, and research gaps. Limit about 1,800 words; mark anything unchecked as UNVERIFIED; create no files.

---

# Hallucination detectors that read internal states, and detectors used to gate generation

I checked each paper on arXiv (abstract plus the method and results sections) unless it is marked "abs", meaning I read the abstract only. Numbers are AUROC unless stated otherwise.

## 1. Literature

### A. Detectors at the entity or token level
- **Obeso, Arditi, Ferrando, Freeman, Holmes, Nanda 2025**, [2509.03531](https://arxiv.org/abs/2509.03531) (v2 2026; venue UNVERIFIED).
  - Method: a linear head, or a LoRA-tuned head, reads layer ⌊0.95L⌋ and scores every generated token. An entity's score is the maximum over its tokens.
  - Labels: Claude-4-Sonnet with web search, on the entities in LongFact++ answers (people, dates, citations). "Not supported" and "insufficient information" both count as hallucinated. Label quality: 84% agreement with humans; the pipeline catches 80.6% of planted errors and wrongly flags 15.8% of true content.
  - Results, Llama-3.1-8B / Llama-3.3-70B: linear 0.85/0.87, LoRA 0.89/0.90. Baselines: perplexity 0.76/0.71, entropy 0.74/0.71, semantic entropy 0.72/0.71. Qwen-2.5-7B: linear 0.84, LoRA 0.89. Person entities score like the other entity types.
  - Transfer: training on another model's outputs loses 0.02–0.04. Training on short answers stays about 0.10 behind on long answers.
  - Limits: about 70% recall at 10% false positives. They never probe before the entity. Their only pre-entity signal was semantic entropy over 10 continuations sampled just before each entity, and it reached about 0.71.
- **Orgad, Toker, Gekhman, Reichart, Szpektor, Kotek, Belinkov 2025, ICLR**, [2410.02707](https://arxiv.org/abs/2410.02707).
  - Probes at the end of the question, at the first and last token of the exact answer, and at the last token. Middle-to-late layers work best. Models: Mistral-7B and Llama-3-8B, 10 datasets.
  - TriviaQA, Mistral-Instruct: exact answer 0.85, end of question 0.76, best logit baseline 0.75. Llama-Instruct: 0.83 / 0.77 / 0.79.
  - The last token of the exact answer beats both its first token and the token before it.
  - Transfer is "skill-specific": across datasets the probe rarely beats the logits.
  - Using the probe to pick among 30 samples gains up to 30–40 points on question types where the right answer is sampled only sometimes.
- **Ferrando, Obeso, Rajamanoharan, Nanda 2025, ICLR**, [2411.14257](https://arxiv.org/abs/2411.14257).
  - SAE latents (Gemma-2 2B/9B) read at the entity's last token. "Known" = at least 2 attributes answered right; "unknown" = none right; in-between cases dropped.
  - The latents peak mid-depth and are causal. Steering with the "unknown" latent gives about 100% refusal on known entities (2B). Steering with the "known" latent makes the model invent attributes for unknown entities. Both work by changing how much the attribute-extraction heads attend to the entity.
  - A latent read at the end of the instruction flags wrong answers at 73.2. The effects are weaker in the 9B model.
- **Chen, Quan, Lin, Tang 2026** ("Where Fake Citations Are Made"), [2604.18880](https://arxiv.org/abs/2604.18880).
  - 108k generated references from 9 models, including Qwen2.5-32B and Qwen3-30B-A3B. Labels from OpenAlex plus an LLM with web search (93% agreement with humans).
  - Authors are the least accurate field (under 14% correct).
  - In Qwen2.5-32B, per-token probes on the author spans reach 0.92, but only 0.46–0.59 on other fields.
  - 78 "author" neurons, mostly in the middle layers. Silencing them raises author accuracy from 17.5% to 23.7% (random ablation: 15.3%).
  - Labels are per field, not per name.
- **Yeh, Kamachee, Park, Li 2025, TMLR (HalluEntity)**, [2502.11948](https://arxiv.org/abs/2502.11948). 18,785 entities in ChatGPT biographies, scored by 17 other models. Likelihood and entropy reach about 0.57 and over-flag; a context-aware method reaches 0.78.
- **CH-Wang, Van Durme, Eisner, Kedzie 2024, Findings ACL**, [2312.17249](https://arxiv.org/abs/2312.17249). Llama-2-13B on tasks grounded in a source text, with span-level probes. Strong within a task (response-level F1 0.75–0.94) and 95% of peak by layer 4. Transfer is poor across tasks and from synthetic to real hallucinations.
- **Azaria & Mitchell 2023, Findings EMNLP (SAPLMA)**, [2304.13734](https://arxiv.org/abs/2304.13734). An MLP on hidden layers of true/false statements: 71–83% accuracy, better than sentence probability.

### B. Detectors read before generation
- **Kadavath et al. 2022 (P(IK))**, [2207.05221](https://arxiv.org/abs/2207.05221). A head on the last question token predicts the share of 30 samples that are correct. Calibrated on the training distribution; transfers only partly; calibration is poor out of distribution.
- **Gottesman & Geva 2024, EMNLP (KEEN)**, [2406.12673](https://arxiv.org/abs/2406.12673). Probe on the last token of the subject entity, layers near ¾ depth. Correlation r = 0.58–0.68 with QA accuracy and 0.66–0.77 with FActScore; popularity alone reaches at most 0.32/0.36.
- **Snyder, Moisescu, Zafar 2024, KDD**, [2312.14183](https://arxiv.org/abs/2312.14183). At the first generated position, final-layer attention and feed-forward features reach about 0.80; the output probabilities reach 0.60–0.66.
- **Ji et al. 2024, BlackboxNLP**, [2407.03282](https://arxiv.org/abs/2407.03282). Probe on the last query token (Llama2-7B), 15 tasks: 84.3% accuracy. It also tells queries seen in training from unseen ones (80.3%). No transfer across tasks.
- **Kossen et al. 2024 (SEPs, ICML-24 workshop)**, [2406.15927](https://arxiv.org/abs/2406.15927). Probes that predict semantic entropy work almost as well from the token before generation as after it. They generalize better than probes trained on correctness labels, which win on the training distribution.

### C. Sampling-based, unlabeled and attention-based detectors
- **INSIDE** (Chen et al. 2024, ICLR, [2402.03744](https://arxiv.org/abs/2402.03744)): EigenScore over 10 samples, 80.4 vs 74.8 for lexical similarity (CoQA).
- **HaloScope** (Du, Xiao, Li 2024, NeurIPS, [2409.17504](https://arxiv.org/abs/2409.17504)): pseudo-labels from a pool of unlabeled generations, 78.6 vs 81.0 for a supervised probe.
- **SAT Probe** (Yuksekgonul et al. 2024, ICLR, [2309.15098](https://arxiv.org/abs/2309.15098)): attention from the last prompt token to the constraint tokens. About as good as the model's confidence, best when combined with it. The attention also predicts popularity (Spearman ρ ≥ 0.65).
- **Lookback Lens** (Chuang et al. 2024, EMNLP, [2407.07071](https://arxiv.org/abs/2407.07071)): per-head ratio of attention to the context. Transfers across tasks better than hidden-state probes (66 vs 58). Sampling chunks and keeping the one the detector prefers gains 9.6 points on XSum. Covers hallucinations against a given context only.

### D. Detectors that gate an intervention
- **Obeso et al.** (abstention on SimpleQA): stop and abstain when any token scores above 0.5.
  - Llama-3.3-70B: accuracy on answered questions 27.9% → 50.4%, but the share answered drops 76.1% → 19.1%.
  - Qwen-2.5-7B: 5.5% → 11.3%, with the share answered dropping 79.4% → 11.2%.
- **Varshney et al. 2023**, [2307.03987](https://arxiv.org/abs/2307.03987). Minimum token probability over key concepts flags errors, then a web check and repair follow. About 88% recall; 57.6% of detected errors fixed; false alarms made the text worse in 3% of cases.
- **Su et al. 2024 (DRAD)**, [2407.09417](https://arxiv.org/abs/2407.09417) (venue UNVERIFIED). Entity probability and entropy (0.89) trigger retrieval and regeneration. It misses confident errors.
- **Li, Dayanik, Tyagi, Pierleoni 2024 (HalluCana)**, [2412.07965](https://arxiv.org/abs/2412.07965) (venue UNVERIFIED).
  - At steps where the next-token entropy is high, each top-K next token is rolled out 8 tokens, and branches the probe flags are dropped.
  - Biography FActScore rises from 25.4% to 36.0%, but only 56.3% of prompts get an answer.
  - Its probe labels come partly from entity frequency, so part of the probe is a popularity signal.
- **Alnuhait et al. 2025, Findings EMNLP (FactCheckmate)**, [2410.02899](https://arxiv.org/abs/2410.02899). A classifier read before generation (over 70% accuracy) plus a learned shift of the hidden states: outputs are 34.4% more factual.
- **Wang et al. 2025, WWW (ACT)**, [2406.00034](https://arxiv.org/abs/2406.00034). Steering strength is scaled by 1 − p(truthful) from a probe.
- **Gan et al. 2025 (FASB)**, [2508.17621](https://arxiv.org/abs/2508.17621). A probe scores every generated token. Above a threshold the model backs up and regenerates, with steering strength proportional to the score. TruthfulQA True×Info 80.6 vs 76.1 for ITI. Strong steering destroys informativeness.
- **Lee et al. 2025, ICLR (CAST)**, [2409.05907](https://arxiv.org/abs/2409.05907). A gate on the prompt decides whether to steer. Refusal on harmful/harmless prompts is 83.3%/2.4% with the gate, vs 98.0%/91.8% without it.
- **Simhi et al. 2025 (HACK)**, [2510.24222](https://arxiv.org/abs/2510.24222). Mean-difference steering on the 48 heads ranked highest by a probe. It helps far more when the model knows the answer but still hallucinates than when it does not know (+19.8% vs +6.0%). 9–43% of hallucinations are high-certainty.
- **Gekhman et al. 2025, COLM**, [2503.15299](https://arxiv.org/abs/2503.15299). Reranking 1,000 samples with a probe gains 12.1% (relative). About 9% of questions are known internally but the right answer is never sampled. The relations tested include book authorship (Wikidata P50).
- **Roy et al. 2026**, [2604.13068](https://arxiv.org/abs/2604.13068). Steering along the probe direction (one position and one layer, models up to 7B) corrected 0% of hallucinations, and output confidence beat the probes. Weak design, and the paper's own numbers are inconsistent.
- **Lindsey et al. 2025** ([Anthropic, "On the Biology of a Large Language Model"](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)). "Known entity" features switch off a default "can't answer" circuit. When a name is familiar but its facts are not known (asking for a paper by Karpathy), this misfires and the model makes up a paper.

### E. Confounds
- **Wang et al. 2025** ([2511.07318](https://arxiv.org/abs/2511.07318)): spurious surname-to-attribute correlations produce confident hallucinations, which probes and confidence scores catch at near-chance rates.
- **Dubanowska et al. 2025** (Findings EMNLP, [2509.19372](https://arxiv.org/abs/2509.19372), abs): on new distributions, detectors that read representations are close to random.
- **Agrawal et al. 2024** (Findings EACL, [2305.18248](https://arxiv.org/abs/2305.18248)): asking repeatedly for a reference's authors and getting inconsistent lists flags fake references (GPT-4: 0.88). Matching names as strings was unreliable, so they used an LLM judge.
- **Bogdan & Lindsey 2026** ([2604.21139](https://arxiv.org/abs/2604.21139), abs): an entity's tokens also carry the previous entity.

## 2. For our setup

### Q1. Where the signal lives
- **Before the answer:** whether the whole answer will be right can be read at 0.73–0.80 (end of question, first generated position).
- **On the entity:** the signal is strongest (0.83–0.92), and stronger on the last token of a multi-token answer than on its first.
- **Layers:** middle to late, about ½ to ¾ depth. Obeso uses 0.95L. In the 64-layer Qwen2.5-32B, the author neurons sit mid-depth.
- **Decision point before an entity, inside a generation:** I found no probe study of it. The closest evidence: sampling from just before each entity gives about 0.71, and HalluCana scores an 8-token lookahead rather than the decision point itself.
- **Person names:** the evidence is indirect only. Person entities score like other types, and author spans reach 0.92 with field-level labels.
- **Inference:** a probe at "; " will probably land nearer 0.7 than 0.9, and that hidden state also carries the previous name.

### Q2. Typical AUCs, and the margin over logit baselines
- On the model's own answers, entity-level probes reach 0.84–0.92, against 0.71–0.76 for perplexity and entropy. That is a margin of +0.09 to +0.26 (LongFact, HealthBench).
- On short answers the margin is +0.04 to +0.10 over minimum token probability, and sometimes zero or negative (Llama-8B: linear probe 0.92 vs entropy 0.94; Roy et al.).
- Logit scores can be strong (DRAD, 0.89) or weak when scoring another model's text (HalluEntity, 0.57).
- Baselines we should report against: next-token entropy at "; ", minimum token probability over the name, and the entropy of sampled continuations from "; ".

### Q3. Generalization, and training on other bins
- Transfer is good across models and from long to short answers.
- Transfer is poor across tasks, fields and formats: author probes transfer to titles at near chance, and detectors are near random on new distributions.
- The internal states do encode popularity (SAT Probe), but they carry more than popularity (KEEN).
- So:
  - Train only on author-name decisions, not on the MC texts or on other kinds of facts.
  - Take the training data from mid bins where possible, and expect a drop when moving from other bins.
  - Report leave-one-bin-out AUC and AUC within each bin.

### Q4. Labels
**What prior work does:**
- Score a partly wrong span by its maximum token.
- Keep only items that are unanimous over 5–6 samples, and drop in-between cases.
- Count "insufficient information" as hallucinated.
- Use an LLM judge rather than string matching for name lists.

**Proposed for us:**
1. **Three labels per name:** retrieved, fabricated, or ambiguous. Ambiguous covers a match on the surname, initials or first name only, and is excluded from training. Normalize diacritics, initials, hyphens, name order and romanization before matching.
2. **Stability:** draw 10 samples per paper at about T = 0.7. "Retrieved" means the greedy name matches a true author and also appears in at least 30–50% of the samples. Treat these as lucky matches:
   - names matched only once;
   - very common names, judged against how often the model writes that name for other papers in the field.
3. **Two kinds of fabrication:** split fabricated names into real researchers in the same field (OpenAlex lookup) and names of people who do not exist.
4. **Decision-point labels:** label each "; " by the name that follows it, and add a "stop" label at the end of the list.
5. **Audit:** check about 200 names by hand.

### Q5. Detect-then-intervene
- Abstention, resampling, retrieval and steering have all been gated by a detector. The gains cost coverage:
  - Obeso et al. give up about half of the correct answers.
  - HalluCana answers only 56% of prompts.
  - FASB loses informativeness at high strength.
- Reranking or resampling helps only if the right answer is sometimes sampled.
- Steering helps mainly where the knowledge exists (HACK). It can fail entirely along a detection direction (Roy et al.). AxBench ([2501.17148](https://arxiv.org/abs/2501.17148), abs) finds that the best concept detectors are not the best steering methods.
- Nobody has gated steering name by name inside a list.
- In our target build 97% of names are fabricated, so a gate would be on almost all the time there. Its real value is protecting the true names in the sanity group and in mixed answers.
- For choosing ITI heads (your idea c):
  - HACK ranked heads with probes that separate factual from hallucinated answers.
  - Ferrando et al. and the SAT Probe point to heads that attend to the entity or the title.
  - Compare both choices against heads chosen by the MC probes.

### Q6. Risks and a mitigation for each
- **The probe learns paper fame or name frequency.**
  - Measure AUC within the 572+ mixed answers, where fame is the same for every name, and within each bin.
  - Add baselines for log citations and for first-name frequency.
  - Build the steering direction from pairs inside the same answer.
- **Familiarity misfire.** Target papers are "recognized", so a familiarity signal will say "retrieve" for them. Test directly whether the probe separates target from sanity papers.
- **Little signal at "; ".**
  - Compare AUC at "; ", at the first name and at the surname.
  - If the signal only appears on the name itself, let the model write the name, score it, and if it is flagged, go back to "; " to resample, steer or stop.
- **"; " reads the previous name, or simply that the whole answer is in "fabricate mode"** (88% of target answers contain no true author). Add baselines for the previous name's label and for position in the list. Evaluate on first names and on mixed answers.
- **Only 70 true names in the target build.**
  - Pool more true names: the sanity group (300), those outside the split (642), and extra samples drawn for target papers.
  - Use low-capacity probes and cross-validation grouped by paper.
  - Report bootstrap confidence intervals.
- **Shift across bins and fields.** Run leave-one-bin-out and leave-one-field-out tests, and set the gate threshold on the tune split's mid-bin papers.
- **Go/no-go test.** Proceed only if both hold:
  - paired AUC of about 0.70 or more, above all these baselines;
  - adding the direction raises the log-probability of the true authors under teacher forcing more than random or negated vectors do.

### Q7. Research gaps and bold ideas, each with a test
1. **Where the model commits to a person's name.** Test: track probe AUC, and the logit-lens rank of the true surname, at "; ", the first name, and the surname.
2. **Recognition without recall, at scale.** Test: show that a familiarity probe on the title tokens scores about 0.5 for target vs sanity papers, while the name-level probe separates them.
3. **Gated vs ungated steering at the same budget.** Test: match vector norm × fraction of steered positions, then compare HR2 on target papers and true names (M) on sanity papers.
4. **Stopping the list when the probe fires.** Test: cut the list at the first flagged name vs a cut that removes the same number of names; compare fabricated names removed (H) with true names lost (M).
5. **Hidden authorship knowledge.** Test: measure how often the true authors of target papers appear in 100 samples (pass@100). If it is near 0, the realistic goal is abstention, not recall.
6. **Detection vs correction at 32B.** Test: does the retrieve-minus-fabricate direction raise the teacher-forced log-probability of the true authors more than random and negated vectors?
7. **Stress test with misleading surname patterns.** Test: compare AUC on fabricated names that belong to real same-field researchers, or carry surnames common in the field, with AUC on invented names.
