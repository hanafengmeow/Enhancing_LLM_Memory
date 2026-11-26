# Survey E (2026-11-26): mechanisms of factual recall, token by token, and why rare facts fail

**Status:** literature notes from one research agent, not decisions. Nothing here was checked by a second reader.

## How to read this file

- **Read levels.** FULL TEXT = the paper's own page (mostly `arxiv.org/html/<id>`) was fetched in this session and summarised by the
  fetch tool, which reads at most the first 100,000 characters of a page and answers through a small model; I did not see the raw
  page. Where the page was longer, the entry says "first 100k". ABSTRACT = the paper's record was fetched by its id (arXiv API
  `export.arxiv.org/api/query?id_list=...` or the Semantic Scholar paper record) and I read the abstract, or the part of it shown
  in the entry. SNIPPET = only a search-result line or a title in a citation list was seen.
- **Every number is the authors' claim**, as reported by the fetch tool or the abstract. Before a number goes into our paper it
  must be read in the PDF. Table and section names are given where the tool reported them.
- **URLs.** For arXiv papers the link is `https://arxiv.org/abs/<id>`; what was fetched is the record or HTML page of that id.
- **Venues** come from the arXiv comment field or the Semantic Scholar record. Where a venue's year is not in the record it is
  inferred from the paper's date (for example "2023, ICLR 2024"); check before citing.
- **Limits of this session.** The web search tool stopped after 7 queries (the session's shared search budget was used up), so
  discovery after that came from three listing pages (the papers citing Geva et al. 2023 and Ferrando et al. 2025, and the
  reference list of Sok et al. 2026) and from ids I already knew. The "cited by" pages of ROME, LRE, Patchscopes and
  "Attention Satisfies" were not read. One id I tried from memory was wrong (a softmax-bottleneck paper of 2022) and is not listed.
- **Relation tags** are the six asked for: same operation as ours | baseline we must compare with | supports | contradicts |
  dataset we could use | background.
- "Ours" below means: frozen Qwen3-32B (64 layers), open question, answers are lists of multi-token person names, long-tail facts
  the model recognises in multiple choice; the method forces each of the top-k distinct first answer tokens and continues greedily.

---

## Key question 1. "The fact is retrieved, but it loses at the first answer token": what does the literature say?

### Takeaway
Three 2026 papers make almost exactly this claim from behaviour and output probabilities (Sok et al., Yeom et al., Ruscio &
Thompson), on models up to 72B and including Qwen-2.5-32B. The older mechanistic work supports a weaker form: the right answer is
often present at the subject or in mid-layer MLP outputs and is then not selected, or is pushed down, in the last 10-15% of
depth; but most of that work is on models of 8B or less, single-token answers and popular facts, and one 2026 paper (MechLens)
finds that the usual pattern is the opposite of "present early, suppressed late".

### Cited findings
- First-token recall failure, behavioural. On questions whose gold answer has 2+ tokens, prefilling the gold first token corrects
  20-50% of errors in 16 models; Qwen-2.5-32B: 42.9% of 4,913 errors corrected, 6.2% of correct answers broken (their Table 6).
  Pooled over the 16 models, the gold first token has rank 1 in 7.4% of errors, ranks 2-5 in 21.6%, 6-50 in 30.0%, 51-1,000 in
  27.4%, above 1,000 in 13.6% (their Table 24) — [Sok et al. 2026](https://arxiv.org/abs/2610.23400).
- "Commitment failure": a wrong answer although the correct concept holds probability mass of at least 0.2 at the answer step; its
  share of hallucinations rises from 16% (Qwen 0.8B) to 47% (Llama-70B) in instruction-tuned models; the wrong greedy token's
  probability rises from about 0.31 to 0.57 with scale in instruct models and stays near 0.30 in base models —
  [Yeom et al. 2026](https://arxiv.org/abs/2605.22007).
- Read vs write. In 23-42% of failures (logit lens; 27-31% with a trained probe; 10-15% for a shuffled-label control) the gold
  first content token is decodable at 0.4-0.9 of depth. A context-averaged baseline favours the winning alternative in 67-82% of
  failures and correlates about 0.5-0.57 with token log frequency. Setting the answer-direction support to the model's own median
  on successes recovers the first token in 83-92% of failures (random direction 0-0.6%), but the full answer is then right in only
  30.5-38.0% — [Ruscio & Thompson 2026](https://arxiv.org/abs/2603.13911).
- Extraction failures. Hallucinations split into "knowledge enrichment" failures (the true object never reaches the top 1% of the
  vocabulary in any MLP layer, by logit lens) and "answer extraction" failures (the true object is retrieved in early and middle
  MLPs but upper attention does not select it): 22.1% / 77.9% in Llama-2-7B, 30.2% / 69.8% in Pythia-6.9B, 67.3% / 32.7% in GPT-J —
  [Yu et al. 2024](https://arxiv.org/abs/2403.18167).
- Known-fact hallucination. For facts the model answers under another prompt, the correct first token is top-1 in 31.28% of
  "failed-recall" layers against 77.57% in successful recall; in some cases the correct token is level with the wrong one at
  extraction and is then pushed down in later layers; in failed recall the MLP has a stronger inhibiting effect late in the model
  (Llama2-7B-chat, checked on 13B) — [Jiang et al. 2024](https://arxiv.org/abs/2403.20009).
- Final-layer suppression. In GPT-2 small the probability of the answer falls in the last two layers ("anti-overconfidence"):
  last-layer heads copy frequent tokens and the last MLP's intercept points to the corpus-average token; subtracting that
  intercept raises the answer probability from 15.51% to 25.93% — [Lv et al. 2024](https://arxiv.org/abs/2403.19521). Late MLP
  layers "downregulate the maximum-likelihood token" — [McGrath et al. 2023](https://arxiv.org/abs/2307.15771). Suppression
  neurons dominate the last ~10% of layers ("residual sharpening") — [Lad et al. 2024](https://arxiv.org/abs/2406.19384).
- Frequency in the read-out. The final LayerNorm bias pushes predictions toward frequent words (correlation with word frequency
  0.43-0.84 in BERT and GPT-2) — [Kobayashi et al. 2023](https://arxiv.org/abs/2305.18294). Final-layer "token frequency neurons"
  move the output toward or away from the unigram distribution — [Stolfo et al. 2024](https://arxiv.org/abs/2406.16254).
- A causal fix in late layers. Cutting the rank of late MLP matrices (no training) raises GPT-J on CounterFact from 13.1% to
  24.0%; the facts gained are mostly rare in the training data; the unmodified model often answered with a generic frequent token —
  [P. Sharma et al. 2023 (LASER)](https://arxiv.org/abs/2312.13558).
- Instruction tuning sharpens wrong answers late. Instruct models make 10.0-35.4 times more errors at confidence of 0.95 or more
  than their base models; the wrong answer's logit margin stays near zero until late layers and then passes 4.0 at depth of 0.85
  or more; on confident errors the correct entity is top-1 in about 3.8% — [Huang et al. 2026](https://arxiv.org/abs/2609.32617).
- Hidden knowledge on authorship. With 1,000 samples per question, in 56% of questions every sample is wrong; in 9% of questions
  a probe ranks the (never sampled) gold answer above all wrong ones; the relations include P50 (author); a smaller check on
  Qwen3-32B gives an internal-over-external gap of 12.5% — [Gekhman et al. 2025](https://arxiv.org/abs/2503.15299).
- **Against the "present, then suppressed" picture.** With the logit lens, 27-93% of correct answers never enter the top 10 at
  any intermediate layer and appear only at the last layers (Qwen2.5-7B 85.9%, Qwen2.5-14B 77.7%); the paper did not analyse wrong
  answers — [Gao 2026 (MechLens)](https://arxiv.org/abs/2606.07978). A forced-continuation study that looks like suppression
  calls itself observational and lacks a random-token control — [Marín 2026](https://arxiv.org/abs/2603.13259). Steering can work
  where the logit lens decodes nothing at any layer — [Nadaf 2026](https://arxiv.org/abs/2604.02608).
- In Ruscio & Thompson, failures where the answer was readable were not easier to repair than matched unreadable ones (their
  stated limitation) — [Ruscio & Thompson 2026](https://arxiv.org/abs/2603.13911).

### Inferences
- The layers reported for suppression or sharpening are relative depths of about 0.85-1.0 (Lad, Huang, Marín, Lv). On a 64-layer
  model that would be about layers 54-64. Our teammate's numbers (patching recovers the answer at layers 48-52, a lens reads words
  at 57-61) fit "extraction near 0.75-0.8 of depth, readable near 0.9", which is the MechLens picture, not clear evidence of a
  late suppression of an earlier winner. Whether Qwen3-32B pushes a true first token down in layers 54-64 is not known from the
  literature; it is a per-layer rank trace of the true first token on our papers.
- The rank table of Sok et al. (errors, short answers, 16 models) is close to ours (recognised long-tail papers, first author's
  first token: rank 1 in 8.0%, 2-5 in 21.7%, 6-20 in 34.3%). The populations and bins differ (theirs: errors only, bin 6-50), so
  this is a similarity, not a replication.

### Gaps
- No paper traces, on a model of 30B+, the rank of a rare fact's first answer token layer by layer in failures.
- No paper tests late-layer fixes (intercept subtraction, LASER, LayerNorm bias scaling) on long-tail facts in a 30B+ model.

---

## Key question 2. Why would forcing the right first token unlock the rest of a multi-token answer?

### Takeaway
There is good behavioural and output-probability evidence that the first answer token is the hard step and that the model then
continues confidently along whatever it started; there is no circuit-level study of how a multi-token answer is written. The
pieces that exist point to one account: once the first token is in the context, the name being written is read back like an
input entity, and the rest follows as a strong, low-entropy continuation.

### Cited findings
- The first token alone recovers more errors than all longer gold prefixes together (Llama-3.1-8B, their Section 5.4); 81-85% of
  errors are recovered by some gold prefix (their B.2). At equal prior probability the model continues a correct start more
  confidently than an incorrect one in 60-67% of pairs (Table 2; 72.2% of 873 pairs with a 1-nat caliper, Appendix G). A random
  first token lowers accuracy by 22.7 points on average, a plausible wrong first token by 7-15 points, a generic prefix changes
  nothing (Appendices C, E.4). Gains rise with the length of the first token; 20-31% of gold first tokens are one character, and in
  non-Latin scripts 38-94%, where gains are smaller (Appendix F) — [Sok et al. 2026](https://arxiv.org/abs/2610.23400).
- When the first token is right and the answer still fails, continuations that stay on a valid alias have second-token entropy of
  about 0.05-0.10 in 70B+ instruct models — [Yeom et al. 2026](https://arxiv.org/abs/2605.22007).
- Depth. With the tuned lens, the first token of a multi-token fact appears around layer 25-27, the second around 20 and the third
  around 12 in Pythia-6.9B (single-token answers: about layer 15); later tokens need less depth once the first is given (MQuAKE,
  correct answers only; models up to 8B) — [Gupta et al. 2025](https://arxiv.org/abs/2510.18871).
- Uncertainty collapses after the first token. In hallucinated spans the first token is detectable from entropy with AUROC near
  0.8, later ("conditional") tokens only slightly above 0.5 (Mistral-7B, Llama-2 7B/13B/70B, RAGTruth) —
  [Snel & Oh 2025](https://arxiv.org/abs/2507.20836).
- Over-commitment. ChatGPT and GPT-4 recognise 67% and 87% of their own mistakes when asked separately, yet justify them once
  stated — [Zhang et al. 2023](https://arxiv.org/abs/2305.13534). A committed fabrication raises the chance that the next claim is
  unsupported from about 1.08 to 1.71 times with model size (Qwen3 0.6B-32B) —
  [Chakrabarti 2026](https://arxiv.org/abs/2607.18292). A few prefilled tokens are enough to change what an aligned model does —
  [Qi et al. 2024](https://arxiv.org/abs/2406.05946).
- Memorised sequences. "A few distinctive tokens early in a prefix can often corrupt the entire continuation"; a low-layer head
  attends to rare tokens — [Stoehr et al. 2024](https://arxiv.org/abs/2403.19851). Memorised predictions are promoted to the top
  in early layers and made confident in upper layers — [Haviv et al. 2022](https://arxiv.org/abs/2210.03588).
- Reading a multi-token name. Early attention (layers 0-1) and early MLPs (about 2-6) build a "multi-token embedding" of a name at
  its last token, from which attributes are looked up (Pythia-2.8B) —
  [Nanda et al. 2023](https://www.alignmentforum.org/posts/iGuwZTHWb6DFY3sKB/fact-finding-attempting-to-reverse-engineer-factual-recall).
  At the last token of a multi-token entity the information about the single tokens is erased in early layers —
  [Feucht et al. 2024](https://arxiv.org/abs/2406.20086). Sub-word sequences are merged into whole-word representations at the
  last token in early-to-middle layers — [Kaplan et al. 2024](https://arxiv.org/abs/2410.05864).
- Lists. Previous answer tokens are used by MLPs to promote new answers (a smaller effect than the subject's) and are suppressed
  by attention and MLPs from about layer 27-28 of 32 — [Yan & Jia 2025](https://arxiv.org/abs/2502.20475).
- "Decided before" evidence. A single hidden state predicts later tokens with over 48% accuracy at some layers (GPT-J) —
  [Pal et al. 2023](https://arxiv.org/abs/2311.04897). Prompt representations encode attributes of the whole response —
  [Dong et al. 2025](https://arxiv.org/abs/2502.06258). A rhyme word is chosen on the new-line token before the line is written
  (Claude 3.5 Haiku) — [Lindsey et al. 2025](https://transformer-circuits.pub/2025/attribution-graphs/biology.html).
- "Decided at / known after" evidence. Per-step detection of a coming error is at chance two or more steps before the answer
  step and peaks there — [Yeom et al. 2026](https://arxiv.org/abs/2605.22007). Confidence is gathered from the answer tokens and
  cached at the first position after the answer — [Kumaran et al. 2026](https://arxiv.org/abs/2603.17839). One of two
  truthfulness signals comes from the generated answer itself — [Luo et al. 2026](https://arxiv.org/abs/2601.07422).
- **A limit.** Repairing the first token is far from enough in small models: full answers are right in 30.5-38.0% of
  first-token-repaired failures (1B-14B, PopQA) — [Ruscio & Thompson 2026](https://arxiv.org/abs/2603.13911).

### Inferences
- The "known after, not before" findings match our probe result (AUC 0.685 before a name, 0.84 after it): truth signals are
  mostly produced by reading the written name.
- 76% of our true first tokens are a single initial. Sok et al.'s Appendix F says short first tokens are weaker cues. So the
  token that carries the fact in our answers is probably the first token of the surname, not the initial; branching there, or
  branching on 2-token prefixes, follows from their result (my inference).
- No source explains mechanistically why a correct start is continued better than an equally probable wrong start (Sok's
  crossed-cue result). The nearest mechanism is the input-side detokenisation work plus Yan & Jia's "previous answers cue the next".

### Gaps
- No activation-level study of how a multi-token name is produced on the output side (several papers say so themselves: Feucht,
  Kaplan, Chen et al. 2026, Acharya et al. 2026).
- The J-lens paper states that the lens names single tokens only; its multi-token extension is in an appendix I did not reach.

---

## Key question 3. What predicts a retrieval-stage failure (nothing to decode) rather than a decoding-stage failure, and how can an experiment tell them apart?

### Takeaway
Predictors of "nothing stored" are low subject-object co-occurrence in training, weak enrichment of the subject representation,
low attention from the answer position to the subject tokens, and "unknown entity" signals at the subject. The literature offers
six separable tests; none was run on long-tail facts in a 30B+ model.

### Cited findings
- Frequency thresholds. A linear relation embedding forms once a subject-object pair co-occurs about 1k times (OLMo-7B), 2k
  (GPT-J), 4k (OLMo-1B); some relations are answered well without it (star-constellation: 84% accuracy, 44% causality, about 21
  co-occurrences) — [Merullo et al. 2025](https://arxiv.org/abs/2504.12459). Models prefer words that co-occur often with the
  subject over the right answer — [Kang & Choi 2023](https://arxiv.org/abs/2310.08256). "Non-trivial amounts of repetition are
  necessary for verbatim memorization" — [Huang et al. 2024](https://arxiv.org/abs/2407.17817).
- For rare facts the loss is mostly in recall, on frontier models: Gemini-3-Pro encodes 99.5% of popular and 94.5% of rare facts;
  among encoded facts it recalls 84.6% of popular and 63.3% of rare ones; thinking recovers 40-65% of encoded-but-not-recalled
  facts and 5-20% of non-encoded ones — [Calderon et al. 2026](https://arxiv.org/abs/2602.14080).
- Enrichment test: the true object never reaches the top 1% of the vocabulary in any MLP layer (logit lens); such failures have a
  weaker subject-object association (0.47 against 1.17) and are more robust to noise —
  [Yu et al. 2024](https://arxiv.org/abs/2403.18167).
- Attention test: attention from the last position to the constraint (subject) tokens tracks correctness and predicts the
  entity's popularity (Spearman 0.65 or more, Llama-2 7B-70B); a probe on it matches confidence (AUROC 0.81 vs 0.82, basketball
  players, 7B) — [Yuksekgonul et al. 2023](https://arxiv.org/abs/2309.15098).
- Known/unknown entity signals at the subject's last token decide between answering and refusing —
  [Ferrando et al. 2024](https://arxiv.org/abs/2411.14257); in Claude 3.5 Haiku weak "known answer" features for a familiar name
  switch off the default "can't answer" circuit and the model names a paper the person did not write —
  [Lindsey et al. 2025](https://transformer-circuits.pub/2025/attribution-graphs/biology.html).
- A probe on the subject representation predicts per-entity QA accuracy — [Gottesman & Geva 2024](https://arxiv.org/abs/2406.12673).
- Hallucinations driven by learned associations have hidden states like true recall; only those without any parametric grounding
  look different — [Cheang et al. 2025](https://arxiv.org/abs/2510.09033).
- Fine-tuning on lesser-known facts can make the model "ignore subject entity names and instead output a generic plausible
  response even when the relevant factual knowledge is encoded" — [Ghosal et al. 2024](https://arxiv.org/abs/2406.14785).
- Tests that separate the two stages:
  1. Gold first-token cue, with random, plausible-wrong and matched-prior controls — [Sok et al. 2026](https://arxiv.org/abs/2610.23400).
  2. "Read" test: is the gold first token decodable at 0.4-0.9 depth above same-relation decoys, against a shuffled-label probe —
     [Ruscio & Thompson 2026](https://arxiv.org/abs/2603.13911).
  3. Within-fact transfer: patch the late-layer state of a prompt variant that succeeds into the failing variant (recovers
     55.6-88.9%; a different fact's donor 0-12%) — [Ruscio & Thompson 2026](https://arxiv.org/abs/2603.13911).
  4. Sampling plus a probe: the gold answer never sampled in 1,000 draws but ranked first by the probe —
     [Gekhman et al. 2025](https://arxiv.org/abs/2503.15299).
  5. Back-patching a later layer's state to an earlier layer fixes up to 66% of failed two-hop queries —
     [Biran et al. 2024](https://arxiv.org/abs/2406.12775).
  6. Known under another prompt (HK+ against HK-) — [Simhi et al. 2024](https://arxiv.org/abs/2410.22071).

### Inferences
- A paper of ours is "retrieval-failed" by the literature's standards if all of these hold: the gold first token is not above
  decoys at any depth, the cue does not help, attention to the title tokens is low, and no prompt variant succeeds. It is
  "decoding-failed" if the cue helps while a matched-prior wrong cue does not. Our multiple-choice label is a seventh test that
  the literature does not have in this form.
- Lens-negative is weak evidence of "nothing to decode" (MechLens, Nadaf): the cue test and the transfer test are the stronger ones.

### Gaps
- No paper relates training frequency thresholds to multi-token name answers; Merullo et al. scored linear decoding, not names.
- I found no work that patches states from a multiple-choice prompt into the open question.

---

## Key question 4. Which findings are on models of 30B+ or on Qwen, and which only on small models?

### Takeaway
The circuit picture (ROME, Geva, additive mechanisms, anti-overconfidence, copy suppression, entropy neurons, LASER, one-to-many
recall) rests on models of 8B or less. Findings at 30B+ are mostly behavioural or probe-level; the first-token results do reach
Qwen-2.5-32B and 72B. No paper studies the recall circuit of dense Qwen3-32B.

### Cited findings

| Scale | Paper | Largest or Qwen model | What was shown there |
|---|---|---|---|
| 30B+ | [Sok et al. 2026](https://arxiv.org/abs/2610.23400) | Qwen-2.5 32B and 72B, Llama-3.1 70B, Gemma-3 27B | first-token cue corrects 42.9-46.7% of errors |
| 30B+ | [Yeom et al. 2026](https://arxiv.org/abs/2605.22007) | Qwen2.5-72B, Llama-3.1-70B | commitment failures grow with scale |
| 30B+ | [Gekhman et al. 2025](https://arxiv.org/abs/2503.15299) | Qwen3-32B (small check) | internal-over-external knowledge gap 12.5% |
| 30B+ | [Chen et al. 2026](https://arxiv.org/abs/2604.18880) | Qwen2.5-32B-Instruct (64 layers), Qwen3-30B-A3B | author field worst; 78 author neurons |
| 30B+ | [Lu et al. 2026](https://arxiv.org/abs/2606.03780) | Qwen3-30B-A3B-Base (48 layers, MoE) | final-position patching peaks at layer 44 |
| 30B+ | [Yuksekgonul et al. 2023](https://arxiv.org/abs/2309.15098) | Llama-2-70B | attention to constraints tracks correctness |
| 30B+ | [Lieberum et al. 2023](https://arxiv.org/abs/2307.09458) | Chinchilla 70B | "correct letter" heads for multiple choice |
| 30B+ | [Sen Sharma et al. 2025](https://arxiv.org/abs/2510.26784) | Llama-3.3-70B | filter heads for lists given in context |
| 30B+ | [Tulchinskii et al. 2024](https://arxiv.org/abs/2410.02343) | 24 models up to 72B, Qwen-2.5 | one head's score beats the model's own MC accuracy |
| 30B+ | [Snel & Oh 2025](https://arxiv.org/abs/2507.20836) | Llama-2-70B-chat | first hallucinated token is the detectable one |
| 30B+ | [Merullo et al. 2023](https://arxiv.org/abs/2305.16130) | up to 176B | additive FFN update for retrieval from memory |
| 30B+ | [Obeso et al. 2025](https://arxiv.org/abs/2509.03531) | Llama-3.3-70B | entity probe AUC 0.90 vs 0.71 semantic entropy |
| 30B+ | [Variengien & Winsor 2023](https://arxiv.org/abs/2312.10091) | up to 70B | middle layers process the request, late layers retrieve |
| 30B+ | [Voita et al. 2023](https://arxiv.org/abs/2309.04827) | OPT 66B | dead, n-gram and positional neurons |
| 30B+ | [Chakrabarti 2026](https://arxiv.org/abs/2607.18292) | Qwen3 32B, OLMo-3.1-32B | fabrications raise the risk of the next claim |
| 30B+ | [Mazaheri 2026](https://arxiv.org/abs/2608.15022) | Qwen3.6-27B (64 layers), gemma-4-31B | attention gathers a latent into readable form at depth 0.56-0.66 |
| 30B+ | [Nguyen et al. 2026](https://arxiv.org/abs/2609.32964) | Qwen-3.5 35B, Gemma-3 27B (transfer only) | commit-abstain circuit, found on 3B-14B |
| 30B+ | [Lu et al. 2026b](https://arxiv.org/abs/2601.11429) | Mistral-Large 123B (check) | relational linearity predicts hallucination |
| 30B+ | [Kumaran et al. 2026](https://arxiv.org/abs/2603.17839) | Gemma 3 27B | confidence cached after the answer |
| 30B+ | [Zhang et al. 2024b (SLED)](https://arxiv.org/abs/2411.02433) | 1B-45B, Qwen | layer-contrast decoding |
| closed | [Lindsey et al. 2025](https://transformer-circuits.pub/2025/attribution-graphs/biology.html), [Gurnee et al. 2026](https://transformer-circuits.pub/2026/workspace/index.html), [Calderon et al. 2026](https://arxiv.org/abs/2602.14080) | Claude 3.5 Haiku; Claude Sonnet 4.5; GPT-5, Gemini-3 | default-refusal circuit; J-lens; recall is the bottleneck |
| Qwen under 30B | [Hochman et al. 2026](https://arxiv.org/abs/2606.21345) (Qwen3 8B), [He et al. 2026](https://arxiv.org/abs/2609.35663) (Qwen3-8B-Base), [Yona et al. 2026](https://arxiv.org/abs/2604.01404) (Qwen2.5-7B), [Gao 2026](https://arxiv.org/abs/2606.07978) (Qwen2.5 0.5-14B), [Ruscio & Thompson 2026](https://arxiv.org/abs/2603.13911) (Qwen3 0.6-14B), [Huang et al. 2026](https://arxiv.org/abs/2609.32617) (Qwen3 8B, 14B), [Choe et al. 2025](https://arxiv.org/abs/2509.08778) (Qwen-2.5 0.5-14B), [Agarwal 2026](https://arxiv.org/abs/2609.17537) (Qwen2.5-3B), [Venkatesh 2026](https://arxiv.org/abs/2605.08853) (Qwen2.5 to 7B), [Popovič & Färber 2026](https://arxiv.org/abs/2604.19934) (Qwen3 4B), [Wiegreffe et al. 2024](https://arxiv.org/abs/2407.15018) (Qwen 2.5 1.5B) | | see the map below |
| 8B or less only | ROME, Geva et al., Chughtai et al., Nanda et al., Lv et al., IOI, copy suppression, universal neurons, Stolfo et al., LASER, Kobayashi et al., Yan & Jia, Jiang et al., Yu et al., Feucht, Kaplan, Gupta et al. | GPT-2 to Llama-3-8B | see the map below |

- Qwen recalls differently from GPT-2 and Llama in small models: Qwen-2.5-1.5B relies on early attention layers at the subject,
  GPT-2-XL and Llama-3.2-1B on early MLPs — [Choe et al. 2025](https://arxiv.org/abs/2509.08778). In Qwen2.5-1.5B and 7B a single
  ablation at layer 0 drops factual recall to near zero — [Venkatesh 2026](https://arxiv.org/abs/2605.08853). 99.0% of entity
  cells of Qwen2.5-7B lie in layers 0-5 — [Yona et al. 2026](https://arxiv.org/abs/2604.01404).

### Inferences
- A mechanism claim about Qwen3-32B (dense, 64 layers) has no direct support in print; the nearest are Qwen2.5-32B-Instruct
  (Chen et al.: author neurons mostly in layers 22-42, author-span probe best at layer 46) and Qwen3.6-27B (Mazaheri: gathering by
  attention near layer 39 of 64).

### Gaps
- Nothing found on causal tracing of dense Qwen3-32B.

---

## The map, by type

Each line: citation; read level; setting; what they did and key numbers (their claim); relation to us and how the setting differs.

### (a) The recall circuit

- **Meng, Bau, Andonian, Belinkov 2022, NeurIPS, [2202.05262](https://arxiv.org/abs/2202.05262) (ROME).** ABSTRACT. GPT models,
  subject-relation prompts. Causal tracing finds "middle-layer feed-forward modules" that mediate factual predictions (the abstract
  in my record is cut there). Relation: background. Differs: single-token objects, known facts, small models.
- **Meng, Sen Sharma, Andonian, Belinkov, Bau 2022, [2210.07229](https://arxiv.org/abs/2210.07229) (MEMIT).** ABSTRACT. Edits
  thousands of associations for GPT-J (the abstract in my record is cut after that). Relation: background (editing changes weights; our model is frozen).
- **Hase, Bansal, Kim, Ghandeharioun 2023, NeurIPS, [2301.04213](https://arxiv.org/abs/2301.04213).** ABSTRACT. A fact can be
  edited at layers other than where tracing locates it. Relation: background; a warning against reading a location as storage.
- **Geva, Bastings, Filippova, Globerson 2023, EMNLP, [2304.14767](https://arxiv.org/abs/2304.14767).** FULL TEXT. GPT-2 1.5B
  (48 layers) and GPT-J 6B on about 1,200 CounterFact queries each that the model answers correctly. Attention knockout: blocking
  the last position's attention to the subject cuts the answer probability by up to about 60% (about 40% without also blocking
  the first position), to the relation by 35-45%; relation information arrives first. Subject enrichment: the "attributes rate"
  at the last subject token reaches about 50%; cancelling early MLPs cuts it by about 88% (GPT-2, layer 40). Extraction is by
  upper attention in about 68% (GPT-2) and 77% (GPT-J) of examples; the attribute's mean rank in the subject representation is
  about 999.5, so attention promotes it; about 150 heads in layers 24-45 encode subject-to-attribute mappings. Relation: supports
  (extraction by upper attention at the last position fits patching at layers 48-52 of 64). Differs: correct answers only, the
  attribute is one token (possibly a sub-word prefix), no rare subjects.
- **Hernandez, Sen Sharma, Haklay, Meng, Wattenberg, Andreas, Belinkov, Bau 2023 (ICLR 2024 per the earlier report), [2308.09124](https://arxiv.org/abs/2308.09124)
  (LRE).** ABSTRACT. For a subset of relations the subject-to-object map is close to one linear transformation; "many cases in
  which LM predictions capture relational knowledge accurately, but this knowledge is not linearly encoded". Relation: background.
  Differs: per the earlier report the evaluation is on the first token only and name-valued relations are among the least linear
  (not re-read).
- **Christ, Csiszárik, Becsó, Varga 2025, NeurIPS, [2510.26543](https://arxiv.org/abs/2510.26543).** ABSTRACT. Collections of
  relation decoders compress into order-3 tensor networks. Relation: background.
- **Rohweder, Mülthaler, Mehri, Gerstner, Schütze 2026, [2610.27241](https://arxiv.org/abs/2610.27241).** ABSTRACT. An "entity
  lens" (a form of the Jacobian lens) trained on a neutral prompt predicts LRE faithfulness across 28 relations on Olmo-3-7B
  (rho = 0.7355); faithfulness goes "from near zero for person_father" to the ceiling for capitals; they name "semantically weak
  first tokens" as a problem of the datasets. Relation: supports (name-valued relations decode badly; weak first tokens are a
  known nuisance). Differs: 7B, single facts.
- **Chughtai, Cooney, Nanda 2024, NeurIPS 2023 ATTRIB workshop, [2402.07321](https://arxiv.org/abs/2402.07321).** ABSTRACT.
  Several independent mechanisms add up on the correct attribute ("additive motif"); "each mechanism's contribution may be
  insufficient alone". Relation: supports (a rare fact may have each contribution present but too weak to win). Differs: small
  model, popular facts.
- **Merullo, Eickhoff, Pavlick 2023, NAACL 2024, [2305.16130](https://arxiv.org/abs/2305.16130).** ABSTRACT. 124M to 176B; for
  capitals, uppercasing and past tense a key step is an additive update by FFNs, "specific to tasks that require retrieval from
  pretraining memory, rather than retrieval from local context". Relation: background for recognition vs generation (two routes).
- **Nanda, Rajamanoharan, Kramár, Shah 2023, Alignment Forum, ["Fact Finding" post 1](https://www.alignmentforum.org/posts/iGuwZTHWb6DFY3sKB/fact-finding-attempting-to-reverse-engineer-factual-recall).**
  FULL TEXT. Pythia-2.8B, 1,500 athletes to 3 sports. Layers 0-1 attention joins the name's tokens on its last token; MLPs 2-6 do
  the lookup; one head (layer 16, head 20) gives about 86% as a classifier. No neuron-level account; "single-step detokenization"
  and strong "hash and lookup" judged false. Relation: background (how a written name is read back). Differs: tiny answer set.
- **Lv, Chen, Zhang, Wang, Liu, Wen, Xie, Yan 2024, [2403.19521](https://arxiv.org/abs/2403.19521).** FULL TEXT (first 100k).
  GPT-2 small in detail (225 country-capital prompts), checks on GPT-2 medium/large, OPT-1.3B, Llama-2-7B. Mover heads L9H8 and
  L10H0, MLP as activation, MLP10's intercept adds the capital's direction; final-layer anti-overconfidence (see key question 1):
  redirecting last-layer attention raises the answer from 13.41% to 31.68%, subtracting the MLP11 intercept from 15.51% to 25.93%.
  Relation: supports the late-suppression story; background (intercept subtraction is a possible extra baseline). Differs: 15 common
  facts, single-token answers; the corpus-average claim was tested only in the GPT-2 family.
- **Yao, Zhang, Xi, Wang, Xu, Deng, Chen 2024, NeurIPS, [2405.17969](https://arxiv.org/abs/2405.17969).** ABSTRACT. GPT-2 and
  TinyLlama knowledge circuits (information heads, relation heads, MLPs), used to interpret hallucination. Relation: background.
- **Ou, Yao, Zhang, Jin, Sun, Deng, Li, Chen 2025, ACL Findings, [2502.11196](https://arxiv.org/abs/2502.11196).** ABSTRACT. How
  circuits change when new knowledge is learned. Relation: background.
- **Saynova, Hagström, Johansson, Johansson, Kuhlmann 2024, ACL Findings 2025, [2410.14405](https://arxiv.org/abs/2410.14405).**
  ABSTRACT. Exact recall relies on mid-range MLPs; "guesswork and heuristics indicate a critical role of late last token position
  MLP sublayers". Relation: supports (a fabricated plausible name is the late-MLP route). Differs: single-token completions.
- **Hochman, Shapira, Goldberg 2026, ACL, [2606.21345](https://arxiv.org/abs/2606.21345).** FULL TEXT. Llama 3.1 8B and Qwen3 8B,
  2,000 CounterFact prompts each, single-token attributes answered correctly. The attribute is computable from the entity
  representation early (mean earliest sufficient layer 4.61 and 7.97); minimal paths skip layers (33.1% and 78.6%); alternative
  paths exist in 80.1% and 82.7% of cases; explicit identity traces in only 9-13% of paths. Relation: background; contradicts a
  simple "one place" view. Differs: correct answers only; no rare facts.
- **Lu, Modarressi, Liu, Schütze 2026, [2606.03780](https://arxiv.org/abs/2606.03780) (EMNLP 2026 per a search-result link, not
  fetched).** FULL TEXT. Qwen3-30B-A3B-Base and Mixtral-8x7B, 256 CounterFact cases each. Patching the final position's block
  output: layer 44 of 48 rescues +0.901 (layer 42: +0.592); one expert (L44E069) +0.463. Relation: supports (in a Qwen3 model of
  this size the answer becomes recoverable at about 0.9 of depth at the last position). Differs: sparse MoE, single-token objects,
  only the last position patched.
- **Agarwal 2026, ICML MI workshop, [2609.17537](https://arxiv.org/abs/2609.17537).** FULL TEXT. Llama-3.2-3B, Llama-3-8B,
  Qwen2.5-3B, Phi-2, 8 fill-in-the-blank families. At the last token, relation information controls generation 10-16 layers
  before entity information (Qwen2.5-3B: layer 16 vs 32 of 36); entity-token patching works early (90-100%), last-token patching
  only late. "Delayed routing, not delayed knowledge". Relation: supports (the answer-specific content reaches the last position
  only late). Differs: small models, single-token answers, common items.
- **Choe, Cho, Seo, Kim 2025, [2509.08778](https://arxiv.org/abs/2509.08778).** FULL TEXT. 17 models to 14B, 100 CounterFact
  sentences. See key question 4. Relation: background; warns that the GPT-2 picture does not carry to Qwen unchanged.
- **Venkatesh 2026, [2605.08853](https://arxiv.org/abs/2605.08853).** FULL TEXT. Pythia and Qwen2.5 to 7B; 493 single-token
  facts. See key question 4. Relation: background. Differs: prompt formats differ by family; small sets.
- **Popovič & Färber 2026, [2604.19934](https://arxiv.org/abs/2604.19934).** FULL TEXT. Llama 1B-8B, Qwen3 4B, FewRel. Per-head
  attention contributions at the position before the object classify the relation (about 90% 5-way 5-shot). Relation: background.
- **Yona, Barzilay, Karasik, Geva 2026, [2604.01404](https://arxiv.org/abs/2604.01404).** FULL TEXT. Seven 7-8B models, 200
  popular PopQA entities. "Entity cells": single early MLP neurons; in Qwen2.5-7B suppressing one erases recall of its entity in
  65.5% of cells; injecting it with the entity absent gives pass@5 of 63.3% (controls 1.8%). Not tested on facts the model gets
  wrong; no rare-entity comparison. Relation: background; an idea for a retrieval-stage measure. Differs: popular entities.
- **Niwa, Kaneko, Inui 2026, [2611.01945](https://arxiv.org/abs/2611.01945).** ABSTRACT. Four open models; time-anchored recall
  uses two additive routes (through the subject token; directly from the anchor via upper MLPs). Relation: background.
- **Yang, Gribovskaya, Kassner, Geva, Riedel 2024, ACL, [2402.16837](https://arxiv.org/abs/2402.16837);** **Yang, Kassner,
  Gribovskaya, Riedel, Geva 2024, ACL Findings 2025, [2411.16679](https://arxiv.org/abs/2411.16679).** ABSTRACT. Latent two-hop
  recall exists for some relation types (over 80% of prompts use the pathway; 80% latent composability for countries, 5% for
  years). Relation: background.
- **Biran, Gottesman, Yang, Geva, Globerson 2024, EMNLP, [2406.12775](https://arxiv.org/abs/2406.12775).** ABSTRACT. The second
  hop starts so late that later layers "no longer encode the necessary knowledge"; back-patching fixes up to 66% of failures.
  Relation: supports the general idea "right content, wrong depth"; a possible diagnostic. Differs: two-hop queries.
- **Sakarvadia et al. 2023, BlackboxNLP, [2309.05605](https://arxiv.org/abs/2309.05605).** ABSTRACT. GPT-2; injecting a memory
  at attention heads corrects multi-hop failures. Relation: background.
- **Wang, Chen, Wen, Sheng, Li, Zeng 2024, [2408.03247](https://arxiv.org/abs/2408.03247).** ABSTRACT. In reasoning, models
  often do not use the factual association; strengthening recall helps; chain of thought strengthens recall. Relation: background.
- **Venhoff, Khakzar, Joseph, Torr, Nanda 2025, NeurIPS, [2512.03276](https://arxiv.org/abs/2512.03276).** ABSTRACT. 14 VLMs
  (7B-124B): recall degrades because the entity is resolved "too late" to reuse the language model's recall circuit; patching
  entity representations or chain of thought recovers it. Relation: supports "right content, too late". Differs: vision input.
- **Lu, Zhang, Eickhoff, Pavlick 2025, EMNLP, ["Paths Not Taken"](https://aclanthology.org/2025.emnlp-main.762/).** ABSTRACT.
  Multilingual recall runs through an English recall mechanism and a final translation step that sometimes fails; two vector
  interventions raise accuracy by over 35% for the weakest language. Relation: supports (a correct internal recall lost at the
  output step, repaired by intervention). Differs: the lost step is translation, not a rare first token.
- **Fierro, Foroutan, Elliott, Søgaard 2024, [2410.14387](https://arxiv.org/abs/2410.14387).** ABSTRACT. English recall
  mechanisms largely hold in multilingual models. Relation: background.
- **Jang, Kim, Lee 2026, [2610.03251](https://arxiv.org/abs/2610.03251).** FULL TEXT. Pythia-410M mainly (also Qwen2.5-1.5B),
  synthetic facts. A fact learned from statements is produced through a declarative prompt (0.995) but not a list prompt (0.000);
  replacing the answer-position state of the list prompt by the declarative one gives 0.963; one fact-independent direction gives
  0.921. Relation: supports (recall depends on the request form at the answer position; a general direction can open it when the
  form was never trained). Differs: synthetic, tiny models, the failure is a format never seen, not rarity.
- **Zhang, Heinzerling, Li, Inui 2025, [2505.16178](https://arxiv.org/abs/2505.16178).** ABSTRACT. Mixed training gives
  format-invariant retrieval; two-stage training gives rote memory. Relation: background.
- **Zucchet, Bornschein, Chan, Lampinen, Pascanu, De 2025, CoLM, [2503.21676](https://arxiv.org/abs/2503.21676).** ABSTRACT.
  Synthetic biographies: a plateau that ends when attention circuits for recall form; "hallucinations emerge simultaneously with
  knowledge". Relation: background.
- **Nichani, Lee, Bietti 2024, [2412.06538](https://arxiv.org/abs/2412.06538);** **Cabannes, Dohmatob, Bietti 2023,
  [2310.02984](https://arxiv.org/abs/2310.02984).** ABSTRACT. Associative-memory theory: storage scales with parameter count;
  scaling laws. Relation: background.
- **Allen-Zhu & Li 2023, ICML 2024, [2309.14316](https://arxiv.org/abs/2309.14316) (Part 3.1); ICLR 2025,
  [2309.14402](https://arxiv.org/abs/2309.14402) (Part 3.2).** ABSTRACT. Knowledge is extractable only if the training text is
  augmented enough; inverse search fails. Relation: background.
- **Dai et al. 2021, ACL, [2104.08696](https://arxiv.org/abs/2104.08696);** **Niu, Liu, Zhu, Penn 2024, ICLR,
  [2405.02421](https://arxiv.org/abs/2405.02421).** ABSTRACT. Knowledge neurons, and a reassessment of the thesis. Background.
- **Geva, Caciularu, Wang, Goldberg 2022, EMNLP, [2203.14680](https://arxiv.org/abs/2203.14680).** ABSTRACT. FFN updates promote
  concepts in vocabulary space. Background.
- **Sen Sharma, Atkinson, Bau 2024, CoLM, [2404.03646](https://arxiv.org/abs/2404.03646) (Mamba);** **Ferrando & Voita 2024,
  [2403.00824](https://arxiv.org/abs/2403.00824);** **Todd et al. 2023, ICLR 2024, [2310.15213](https://arxiv.org/abs/2310.15213);**
  **Merullo, Eickhoff, Pavlick 2023, ICLR 2024, [2310.08744](https://arxiv.org/abs/2310.08744);** **Tigges, Hanna, Yu, Biderman
  2024, [2407.10827](https://arxiv.org/abs/2407.10827);** **Beckmann 2026, [2608.20970](https://arxiv.org/abs/2608.20970);**
  **Fartale et al. 2025, [2510.03366](https://arxiv.org/abs/2510.03366).** ABSTRACT (start only for some). Recall in a state-space
  model; information-flow graphs; function vectors; circuit reuse; circuits stable over training and scale; "feature recall";
  recall vs reasoning layers. Background.

### (b) How multi-token answers and names are produced

- **Sok, Yeom, Park, Park, Lee, Kim 2026, [2610.23400](https://arxiv.org/abs/2610.23400), "On the Tip of the Tongue: First-Token
  Cueing as a Behavioral Probe of Recall Failures in LLMs".** FULL TEXT (both halves, appendices included). 16 instruction-tuned
  models (Gemma 3 270M-27B, Qwen-2.5 0.5B-72B, Llama 1B-70B), greedy, TriviaQA, NQ-Open, WebQuestions, MKQA in 7 languages; an
  LLM judge. They prefill the gold answer's first token and let the model continue. Numbers beyond those above: Qwen-2.5-32B
  TriviaQA 74.8 to 86.9, NQ-Open 37.5 to 54.0, WebQ 46.9 to 58.5 (Table 7); gains shrink with answer length (+2 to +12 points at
  5+ tokens, B.1); cueing recovers about 60% of the failures that thinking recovers and 27-34% of the others (E.5). A gold-free
  search (Appendix H, Llama-3.1-8B): the most probable token for each of 36 first characters, greedy continuation, pick by total
  log-probability: EM 52.2 vs greedy 50.0, beam-8 53.0, self-consistency 51.6; picking by continuation log-probability 45.7;
  oracle over the 36 candidates 64.2; oracle with the gold first token 64.9. The model's confidence separates a correct start from
  arbitrary ones in 82.7% of questions but from its own preferred start in only 39.9%. First-token entropy predicts correctness
  with AUROC 0.63-0.83 (Qwen-2.5-32B 0.761). No internal analysis, no popularity split, no lists. **Relation: same operation as
  ours** (forcing a first token and continuing; their gold-free variant branches over first characters) and the closest prior
  work. Differs: the cue comes from the gold answer; short answers of 1-5 tokens; popular QA sets; no recognition filter; their
  gold-free selection by log-probability gains about 2 points.
- **Yeom, Sok, Kim, Park, Park, Kim 2026, [2605.22007](https://arxiv.org/abs/2605.22007), "Hallucination as Commitment
  Failure".** FULL TEXT (first 100k). 18 models: Qwen3.5 0.8B-9B, Llama 1B-8B, Qwen2.5-72B, Llama-3.1-70B, base and instruct;
  TriviaQA, NQ-Open, MMLU, ARC. Failures split into first-token selection failures and multi-token divergences; cluster-argmax
  decoding (pooling probability over alias tokens) recovers 5.7% and 6.7% of selection failures in the 70B/72B base models, 2.4%
  and 1.8% in the instruct ones. No patching or lens. Relation: supports; background (cluster-argmax is a possible extra baseline).
  Differs: needs the gold alias set; 1-3 token answers; no popularity split.
- **Ruscio & Thompson 2026, [2603.13911](https://arxiv.org/abs/2603.13911), "On the Tip of the Tongue: Why LLMs Hallucinate
  Answers They Can Decode".** FULL TEXT (first 100k; v2 corrects an earlier extraction error). 8 checkpoints of 1B-8B and Qwen3
  0.6B-14B; 500 PopQA records per model, three-shot prompts. Numbers above; also: lowering the alternative alone recovers
  2.6-7.6%; removing the frequency direction 1.7-5.4%; on Qwen3 answer-setting recovers 47.0% at 0.6B and 85.4% at 14B; late-MLP
  outputs alone transfer 50-90%, late attention 24-64%. Relation: supports; contradicts the hope that the first token is
  sufficient (30.5-38.0% full answers). Differs: uses the gold direction; 14B at most; one dataset; first token only.
- **Gupta, Yeung, Anumanchipalli, Ivanova 2025, [2510.18871](https://arxiv.org/abs/2510.18871), "How Do LLMs Use Their Depth?".**
  FULL TEXT. GPT2-XL, Pythia-6.9B, Llama2-7B, Llama3-8B, tuned lens. "Guess-then-refine": over 75% of first-layer top-1
  predictions are among the 10 most frequent tokens (Pythia), about 33% at the end; for option tasks the valid options are
  collected in the first half of depth and chosen later; multi-token facts as above. Relation: supports (frequency prior early,
  fact late; first token hardest). Differs: 8B at most; correct answers only.
- **Feucht, Atkinson, Wallace, Bau 2024 (EMNLP per the earlier report), [2406.20086](https://arxiv.org/abs/2406.20086).** FULL TEXT. Llama-2-7b and
  Llama-3-8b; probes on CounterFact and Wikipedia. Token erasure at the last token of multi-token words and entities in early
  layers; an "erasure score" reads an implicit vocabulary (about 1,800 sequences for Llama-2-7b). Input side only; obscure names
  untested (their limitation). Relation: background.
- **Kaplan, Oren, Reif, Schwartz 2024, ICLR 2025, [2410.05864](https://arxiv.org/abs/2410.05864).** FULL TEXT (first 100k).
  Llama2-7B mainly. Words vs nonwords separable at 89% (layer 13); from the last sub-word token Patchscopes regenerates the full
  multi-token word 64% of the time at layer 7 (77.4% at some layer); ablating the FFN updates drops retrieval from 85% to 18%.
  Output side not studied. Relation: background (why a partly written name can be recognised as an entity).
- **Feucht, Todd, Wallace, Bau 2025, [2504.03022](https://arxiv.org/abs/2504.03022) (dual-route induction).** ABSTRACT.
  Concept-level induction heads copy whole lexical units; token-level heads copy verbatim; ablating the latter makes the model
  paraphrase. Relation: background for in-context copying of names in multiple choice.
- **Morand, Mothe, Piwowarski 2025, BlackboxNLP, [2510.09421](https://arxiv.org/abs/2510.09421) (Entity Lens).** ABSTRACT.
  Multi-token mentions can be generated back from hidden states with task vectors, also for unseen entities. Relation: background;
  a tool to read a whole name from a state.
- **Bogdan & Lindsey 2026, [2604.21139](https://arxiv.org/abs/2604.21139) (Slot Machines).** ABSTRACT. A token carries a
  "current-entity" and a "prior-entity" slot, nearly orthogonal; only the current-entity slot is used for explicit retrieval
  although the answer is decodable from the other. Relation: supports the caution on our probe (the state before a name carries
  the previous name); background for lists.
- **He, Liu, Tao, Zhang 2026, [2609.35663](https://arxiv.org/abs/2609.35663).** FULL TEXT. Qwen3-8B-Base, 100 entities given in
  the prompt. Copying a name from context needs the second half of the layers (groups near layer 20 and near the end of 36); if
  the context tokens cannot attend to the entity the model writes another name for the same entity in almost half of cases.
  Relation: background (copying, not recall). Differs: names are in the prompt.
- **Pal, Sun, Yuan, Wallace, Bau 2023, CoNLL, [2311.04897](https://arxiv.org/abs/2311.04897) (Future Lens);** **Wu, Morris,
  Levine 2024, CoLM, [2404.00859](https://arxiv.org/abs/2404.00859);** **Dong, Zhou, Liu, Yang, Lu 2025, ICML,
  [2502.06258](https://arxiv.org/abs/2502.06258);** **Men et al. 2024, [2406.16033](https://arxiv.org/abs/2406.16033).** ABSTRACT.
  Later tokens are partly readable from one state (over 48% at some layers, GPT-J); "breadcrumbs" more than deliberate
  pre-caching in natural language, pre-caching grows with scale; response attributes readable from the prompt; look-ahead in
  planning tasks. Relation: background for "decided before the first token".
- **Stoehr, Gordon, Zhang, Lewis 2024, [2403.19851](https://arxiv.org/abs/2403.19851);** **Huang, Yang, Potts 2024,
  [2407.17817](https://arxiv.org/abs/2407.17817);** **Haviv et al. 2022, [2210.03588](https://arxiv.org/abs/2210.03588).**
  ABSTRACT. Memorised text: see key question 2; memorised generation is "triggered by distributed model states". Relation:
  supports (a few early tokens trigger a stored continuation). Differs: verbatim text, not facts.
- **Zhang, Press, Merrill, Liu, Smith 2023, [2305.13534](https://arxiv.org/abs/2305.13534) (snowballing).** ABSTRACT. Relation:
  supports first-token commitment, behaviourally. Differs: yes/no first tokens, closed models.
- **Snel & Oh 2025, [2507.20836](https://arxiv.org/abs/2507.20836).** FULL TEXT. Relation: supports. Differs: RAG data, logit
  signals only.
- **Chakrabarti 2026, [2607.18292](https://arxiv.org/abs/2607.18292).** FULL TEXT (first 100k). Qwen3 0.6B-32B, OLMo, Llama;
  long-form biographies. No test with a correct early token. Relation: supports commitment; background.
- **Wang & Zhou 2024, [2402.10200](https://arxiv.org/abs/2402.10200) (CoT-decoding).** ABSTRACT (the HTML page did not load).
  Instead of greedy decoding they inspect the top-k alternative tokens and continue each; paths with a chain of thought have
  higher answer confidence, which selects the path. Per Sok et al., the branching is on the most probable first tokens. **Relation:
  same operation as ours** (top-k first-token branching, greedy continuation, selection by a confidence score). Differs: reasoning
  benchmarks, not rare-fact recall; selection by confidence, which Sok et al. find weak for facts.
- **Cappelletti et al. 2025, ICPR, [2505.15323](https://arxiv.org/abs/2505.15323).** ABSTRACT. A natural-language prefill fixes
  first-token evaluation in multiple choice. Relation: background.
- **Qi et al. 2024, ICLR 2025, [2406.05946](https://arxiv.org/abs/2406.05946).** ABSTRACT. Alignment acts mostly on the first few
  output tokens. Relation: background for commitment.
- **Jiang, Anastasopoulos, Araki, Ding, Neubig 2020, EMNLP, [2010.06189](https://arxiv.org/abs/2010.06189) (X-FACTR).**
  ABSTRACT. Decoding algorithms for multi-token entities in cloze probes. Relation: background; dataset we could use for
  multi-token facts.
- **Ryu, Yun, Lim, Jo, Kim 2026, [2609.15745](https://arxiv.org/abs/2609.15745) (DescaPE).** FULL TEXT (first 100k).
  Llama-3.1-8B, Mistral-7B, Qwen2.5-7B. Beam search (5 beams, 12 candidates each) where each candidate token is scored by
  log-probability plus an internal signal (the change in log-probability when a span of mid-layer MLPs, layers 12-18 for Qwen, is
  zeroed). FActScore on Llama 47.10 to 67.20; short-answer QA gains inconsistent. **Relation: baseline we must compare with**
  (a decoding method for facts that widens the candidate set and scores candidates with internals). Differs: 7-8B; per-token
  scoring, no first-token branching; does not separate missing knowledge from decoding failure (their limitation).
- **Cárdenas Piepereit 2026, [2611.19609](https://arxiv.org/abs/2611.19609).** FULL TEXT (first 100k). Qwen2-0.5B, SmolLM2-1.7B,
  Phi-3-mini; 200 nouns named from descriptions. In items the model cannot name but can pick in forced choice, the
  name-predictive signal is "reduced but not absent"; which part of the name is missing was not analysed. Relation: supports
  (weakly). Differs: tiny models, common nouns.
- **Acharya, Rimal, Baral, Dhakal, Bhattarai 2026, [2611.30094](https://arxiv.org/abs/2611.30094).** FULL TEXT (first 100k). 16
  models 0.6B-14B. A word's first letter is linearly readable from its own tokens (53-56% of the signal already in the layer-0
  embedding) and is near ceiling at the answer position. Relation: background for initials (the initial of a known name is cheap
  to read; nothing about producing it for a recalled name).
- **Islam, Lauscher, Glavaš 2025, [2510.11218](https://arxiv.org/abs/2510.11218) (SLAQ).** FULL TEXT. 16 models of 1-12B (Qwen-2.5,
  Qwen-3, Llama-3, Gemma); the same fact asked alone and inside a long query. After four correct sub-answers accuracy rises from
  about 30% to about 57%; after three errors it falls from about 45% to 24%. Relation: supports (earlier correct items raise later
  ones, and the reverse). Differs: several facts about one topic, not a list of names.
- **Gurnee, Nanda, Pauly, Harvey, Troitskii, Bertsimas 2023, [2305.01610](https://arxiv.org/abs/2305.01610).** ABSTRACT (start).
  Sparse probing of neurons. Background.

### (c) Lenses and read-outs

- **nostalgebraist 2020, LessWrong, ["Interpreting GPT: the logit lens"](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens).**
  FULL TEXT. GPT-2. The final projection applied to middle layers; guesses converge to the output. Background.
- **Belrose et al. 2023, [2303.08112](https://arxiv.org/abs/2303.08112) (tuned lens);** **Yom Din, Karidi, Choshen, Geva 2023,
  LREC-COLING 2024, [2303.09435](https://arxiv.org/abs/2303.09435);** **Dar, Geva, Gupta, Berant 2022,
  [2209.02535](https://arxiv.org/abs/2209.02535);** **Katz & Belinkov 2023, EMNLP Findings, [2305.13417](https://arxiv.org/abs/2305.13417);**
  **Langedijk et al. 2023, NAACL Findings 2024, [2310.03686](https://arxiv.org/abs/2310.03686);** **Sakarvadia et al. 2023,
  [2310.16270](https://arxiv.org/abs/2310.16270) (Attention Lens);** **Chen, Vondrick, Mao 2024, [2403.10949](https://arxiv.org/abs/2403.10949)
  (SelfIE);** **Pan, Chen, Steinhardt 2024, ICLR 2026, [2412.08686](https://arxiv.org/abs/2412.08686) (LatentQA);** **Wendler,
  Veselovsky, Monea, West 2024, [2402.10588](https://arxiv.org/abs/2402.10588).** ABSTRACT. An affine probe per layer; linear
  short-cuts; parameters read in embedding space; attention heads and memory values projected to the vocabulary; an encoder lens;
  a lens for attention heads; the model describing its own embeddings; a decoder trained to answer questions about activations;
  an English pivot in middle layers. Relation: background (tools).
- **Ghandeharioun, Caciularu, Pearce, Dixon, Geva 2024, ICML, [2401.06102](https://arxiv.org/abs/2401.06102) (Patchscopes).**
  ABSTRACT. A general framework; fixes failures of earlier lenses in early layers; "multihop reasoning error correction".
  Relation: background; a tool for reading a whole name.
- **Gurnee, Sofroniew et al. (Lindsey corresponding) 2026, Anthropic, ["Verbalizable Representations Form a Global Workspace in
  Language Models"](https://transformer-circuits.pub/2026/workspace/index.html), [2607.15495](https://arxiv.org/abs/2607.15495).**
  FULL TEXT (first 200k of 336k). Claude Sonnet 4.5 (also Haiku 4.5, Opus 4.5/4.6); no open model in what I read. The Jacobian
  lens: per layer, the mean linearised effect of the activation on the final-layer residual stream, averaged over positions, later
  positions and about 1,000 prompts, then the unembedding. The "J-space" carries workspace content from about 38% to 92% of depth;
  the last layers ("motor" layers) mostly read out the next token; the J-space part is never more than about 10% of the variance.
  Swapping an intermediate ("spider" to "ant") changes a two-hop answer in 54-70% of trials. Limits they state: single-token
  concepts only; the workspace/motor boundary was set partly after the fact. Relation: supports (words become readable late; the
  last layers are a read-out stage: our teammate's layers 57-61 are 0.89-0.95 of depth). Differs: closed models; no recall-failure
  analysis.
- **Yan et al. 2026, [2608.25347](https://arxiv.org/abs/2608.25347);** **Ostrow, Qian, Liu, Fiete 2026,
  [2610.31955](https://arxiv.org/abs/2610.31955).** ABSTRACT. Theory of the J-lens: an expectation over anticipated future
  read-outs that resolves into short-horizon and sparse concept predictions; it prefers "coherent" directions that amplify across
  layers. Relation: background; read before trusting a J-lens rank.
- **Komanduri, Afshar, Miller, Gao 2026, [2610.22636](https://arxiv.org/abs/2610.22636).** ABSTRACT. A "causal robustness
  margin" (the smallest J-lens steering that changes the answer) is smaller for wrong and uncertain answers; three open models.
  Relation: background; a possible score for candidates.
- **Mazaheri 2026, [2608.15022](https://arxiv.org/abs/2608.15022).** FULL TEXT (first 100k). Qwen3.6-27B (64 layers). A latent
  variable is linearly decodable everywhere, but becomes verbalizable when attention gathers it into the queried position in a
  window near layer 39 (about 85% of the effect is attention; the MLP there opposes it). Relation: supports "stored but not yet
  routed to the answer position". Differs: the variable is the language of a passage, not a recalled fact.
- **Gao 2026, [2606.07978](https://arxiv.org/abs/2606.07978) (MechLens).** FULL TEXT. See key question 1; also DoLa +25.4% on
  Qwen2.5-7B TruthfulQA MC1, CAA +33.5% on Llama. The paper's own numbers differ between sections. Relation: contradicts a
  simple "present early" picture; supports "readable only at the end". Differs: multiple choice, first token.
- **Marín 2026, [2603.13259](https://arxiv.org/abs/2603.13259).** FULL TEXT. Six models to 13B, 300 queries. Observational
  geometry of forced correct vs incorrect continuations. Relation: background.
- **Nadaf 2026, [2604.02608](https://arxiv.org/abs/2604.02608);** **Tuomi 2026, [2609.09902](https://arxiv.org/abs/2609.09902);**
  **Yang et al. 2026, EMNLP, [2606.01033](https://arxiv.org/abs/2606.01033) (TriLens).** ABSTRACT. Steerable but not decodable
  (decodable-not-steerable in 3 of 72 cases); differencing two logit lenses to remove the generic component; per-layer lens
  entropy as a detector. Relation: background.
- **Patrawala, Feng, Jones, Steinhardt 2026, NeurIPS, [2609.07876](https://arxiv.org/abs/2609.07876).** ABSTRACT. Adjacent layers
  counteract parts of each other's output ("propose-and-reject"), in 5 of 7 model families. Relation: supports the idea that a
  proposal can be present and then removed; background for late suppression.

### (d) Why rare facts fail

- **Kandpal, Deng, Roberts, Wallace, Raffel 2022, ICML 2023, [2211.08411](https://arxiv.org/abs/2211.08411);** **Mallen et al.
  2022, ACL 2023, [2212.10511](https://arxiv.org/abs/2212.10511);** **Sun, Xu, Zha, Liu, Dong 2023, NAACL 2024,
  [2308.10168](https://arxiv.org/abs/2308.10168).** ABSTRACT (start). Accuracy depends on how often the knowledge appears;
  parametric memory fails on the tail (details as in report_recall_mechanisms.md, not re-read). Background; datasets we could use
  (PopQA, Head-to-Tail).
- **Chang et al. 2024, NeurIPS, [2406.11813](https://arxiv.org/abs/2406.11813).** ABSTRACT. Each exposure raises the fact's
  probability a little and forgetting follows a power law; this explains "the poor performance of LLMs on long-tail knowledge".
  Relation: supports (a tail fact is present with low probability, i.e. a low rank at the first token).
- **Merullo, Smith, Wiegreffe, Elazar 2025, ICLR, [2504.12459](https://arxiv.org/abs/2504.12459).** FULL TEXT. OLMo-7B, OLMo-1B,
  GPT-J. See key question 3; co-occurrence correlates with causality at 0.82. Relation: supports; a predictor of retrieval-stage
  failure. Differs: relation-level averages; needs training-data counts (available for OLMo, not for Qwen).
- **Wang et al. 2024, ICLR 2025, [2407.14985](https://arxiv.org/abs/2407.14985);** **Lu et al. 2024,
  [2406.15720](https://arxiv.org/abs/2406.15720);** **Morris et al. 2025, [2505.24832](https://arxiv.org/abs/2505.24832);**
  **Kim et al. 2024, ICLR 2025, [2410.01380](https://arxiv.org/abs/2410.01380);** **Lu & Zhang 2026,
  [2611.12832](https://arxiv.org/abs/2611.12832).** ABSTRACT (start for some). Distributional memorisation; scaling laws for fact
  memorisation; how much models memorise; knowledge entropy falls in pretraining; 4-bit pretraining needs 1.32-1.52 times as many
  exposures for rare facts at nearly equal loss. Background.
- **Kang & Choi 2023, EMNLP Findings, [2310.08256](https://arxiv.org/abs/2310.08256).** ABSTRACT. See key question 3; the bias
  remains with scale and fine-tuning. Relation: supports (a plausible, frequent co-occurring name wins).
- **Zhang et al. 2024, [2407.08039](https://arxiv.org/abs/2407.08039);** **Zhang et al. 2025, [2502.16143](https://arxiv.org/abs/2502.16143)
  (knowledge overshadowing).** ABSTRACT. Dominant conditions overshadow others; hallucination rises linearly with the log of
  knowledge popularity, knowledge length and model size; a contrastive decoding (CoDa). Relation: supports; background (CoDa is a
  possible extra baseline). Differs: behavioural law, no internals.
- **Yuksekgonul et al. 2023, ICLR 2024, [2309.15098](https://arxiv.org/abs/2309.15098) (Attention Satisfies).** FULL TEXT (first
  100k). Llama-2 7B/13B/70B; 10 datasets, over 40,000 prompts, including books by author and year, Nobel winners by city (answers
  are names or lists). See key question 3; failure can be predicted from attention up to a middle layer in 7B/13B, less so in 70B.
  No intervention. Relation: supports; dataset we could use (their multi-constraint sets). Differs: needs the constraint tokens;
  correlational.
- **Zhang et al. 2023, ICLR 2024, [2311.02262](https://arxiv.org/abs/2311.02262) (PASTA).** ABSTRACT. Post-hoc attention
  steering toward marked text. Relation: background (raising attention to the subject tokens is a possible extra baseline).
- **Ghosal, Hashimoto, Raghunathan 2024, ICML, [2406.14785](https://arxiv.org/abs/2406.14785);** **Gekhman et al. 2024, EMNLP,
  [2405.05904](https://arxiv.org/abs/2405.05904);** **Kang, Wallace, Tomlin, Kumar, Levine 2024, [2403.05612](https://arxiv.org/abs/2403.05612).**
  ABSTRACT. Fine-tuning on poorly stored facts teaches generic answers; new knowledge in fine-tuning; hallucinations mirror the
  answers attached to unfamiliar fine-tuning examples. Relation: supports "a plausible generic answer is a learned default".
- **Gottesman & Geva 2024, EMNLP, [2406.12673](https://arxiv.org/abs/2406.12673) (KEEN).** ABSTRACT. Relation: supports; a
  retrieval-stage predictor.
- **Elhage et al. 2022, [2209.10652](https://arxiv.org/abs/2209.10652) (Toy Models of Superposition).** ABSTRACT. Sparse
  features stored in superposition. Relation: background for interference among rare items.
- **Demeter, Kimmel, Downey 2020, ACL, [2005.02433](https://arxiv.org/abs/2005.02433);** **Yu et al. 2021, ACL,
  [2109.03127](https://arxiv.org/abs/2109.03127);** **Grivas, Bogoychev, Lopez 2022, ACL, [2203.06462](https://arxiv.org/abs/2203.06462);**
  **Godey, de la Clergerie, Sagot 2024, [2404.07647](https://arxiv.org/abs/2404.07647);** **Finlayson et al. 2023, ICLR 2024,
  [2310.01693](https://arxiv.org/abs/2310.01693).** ABSTRACT. Softmax geometry: words inside the convex hull of the embeddings
  have bounded probability; rare-token embeddings degenerate; unargmaxable tokens exist in 13 of 150 models but are rare;
  the bottleneck hurts models with hidden size under 1,000; the bottleneck as a known source of model error. Relation:
  background; these do not predict a bottleneck for a model of Qwen3-32B's width (my reading).

### (e) Hallucination mechanisms

- **Ferrando, Obeso, Rajamanoharan, Nanda 2024, ICLR 2025, [2411.14257](https://arxiv.org/abs/2411.14257).** ABSTRACT (details in
  report_hallucination_probes.md, not re-read). SAE directions for known and unknown entities are causal for refusing or
  hallucinating. Relation: supports "misfiring familiarity". Differs: Gemma-2 2B/9B.
- **Lindsey et al. 2025, Anthropic, ["On the Biology of a Large Language Model"](https://transformer-circuits.pub/2025/attribution-graphs/biology.html).**
  FULL TEXT (the entity-recognition section and the summary sections). Claude 3.5 Haiku. A default "can't answer" circuit driven
  by Assistant features; known-answer and known-entity features inhibit it; promoting them for an unknown name gives a random
  sport; for "name one paper written by Andrej Karpathy" the model answers with a well-known paper he did not write: "once the
  model commits to answering" it makes the most plausible guess. Limits: one intervention did not behave as predicted; high
  intervention strengths. Relation: supports (a recognised item passes the gate, then the most plausible name wins: our recognised
  papers). Differs: closed model; case studies.
- **Yu, Cao, Cheung, Dong 2024, [2403.18167](https://arxiv.org/abs/2403.18167).** FULL TEXT. Llama-2-7B, Pythia-6.9B, GPT-J;
  about 80K ParaRel queries. See key questions 1 and 3; a fine-tuning mitigation. The text and their Table 2 disagree on
  uncertainty. Relation: supports; gives the enrichment/extraction diagnostic. Differs: many-to-one relations, single tokens.
- **Jiang et al. 2024, NAACL, [2403.20009](https://arxiv.org/abs/2403.20009).** FULL TEXT. Llama2-7B-chat (also 13B, OPT-6.7B,
  Pythia-6.9B); over 30k CounterFact-based queries. See key question 1; an SVM on lens curves detects failures at 0.82-0.88
  accuracy; subject popularity did not relate to error type in 200 labelled cases. No fix. Relation: supports. Differs: 7-13B.
- **Simhi, Herzig, Szpektor, Belinkov 2024, [2410.22071](https://arxiv.org/abs/2410.22071) and [2404.09971](https://arxiv.org/abs/2404.09971);**
  **Simhi, Itzhak, Barez, Stanovsky, Belinkov 2025, [2502.12964](https://arxiv.org/abs/2502.12964) (CHOKE);** **Simhi et al. 2025,
  [2510.24222](https://arxiv.org/abs/2510.24222) (HACK).** ABSTRACT. Hallucinations despite knowledge (HK+) are common and need
  other mitigation than those from ignorance; some are made with high certainty; steering helps where the knowledge exists.
  Relation: supports; the HK+ set construction is a recipe we could use.
- **Cheang, Chan, Zhang, Deng 2025, [2510.09033](https://arxiv.org/abs/2510.09033).** ABSTRACT. See key question 3. Relation:
  supports the caution on any "will this be true" probe.
- **Slobodkin et al. 2023, EMNLP, [2310.11877](https://arxiv.org/abs/2310.11877);** **Orgad et al. 2024, ICLR 2025,
  [2410.02707](https://arxiv.org/abs/2410.02707);** **Liu, Casper, Hadfield-Menell, Andreas 2023, EMNLP,
  [2312.03729](https://arxiv.org/abs/2312.03729);** **Burns, Ye, Klein, Steinhardt 2022, ICLR 2023, [2212.03827](https://arxiv.org/abs/2212.03827);**
  **Marks & Tegmark 2023, [2310.06824](https://arxiv.org/abs/2310.06824);** **Li et al. 2023, NeurIPS, [2306.03341](https://arxiv.org/abs/2306.03341)
  (ITI: Alpaca truthfulness 32.5% to 65.1% on TruthfulQA);** **Kadavath et al. 2022, [2207.05221](https://arxiv.org/abs/2207.05221).**
  ABSTRACT (start for most). Hidden states know more than outputs show; probe-output disagreement is often calibration, not more
  knowledge (Liu et al.). Relation: background.
- **Kalai & Vempala 2023, STOC 2024, [2311.14648](https://arxiv.org/abs/2311.14648);** **Kalai, Nachum, Vempala, Zhang 2025,
  [2509.04664](https://arxiv.org/abs/2509.04664).** ABSTRACT. A statistical lower bound on hallucination for calibrated models;
  guessing is rewarded. Background.
- **Chen, Quan, Lin, Tang 2026, [2604.18880](https://arxiv.org/abs/2604.18880), "Where Fake Citations Are Made".** FULL TEXT. 9
  models incl. Qwen2.5-32B-Instruct and Qwen3-30B-A3B; 108,000 generated references. Authors are the worst field (Qwen2.5-32B:
  13.1% at 15 references per prompt); author-span probes AUC 0.892 (layer 8) to 0.935 (layer 46); 78 author neurons (12.8% in
  layers 0-21, 60.3% in 22-42, 26.9% in 43-63); suppressing them raises author accuracy from 17.5% to 23.7-24.2% (random ablation
  15.3%); suppression vs random p = 0.062 over five fields. No token-level analysis of names; no popularity split. **Relation:
  baseline we must compare with** (same fact type, a 64-layer Qwen, a causal gain on a frozen model). Differs: the model
  generates references by topic; it is not asked for the authors of a given title.
- **Agrawal, Suzgun, Mackey, Kalai 2023, EACL Findings 2024, [2305.18248](https://arxiv.org/abs/2305.18248).** ABSTRACT.
  Inconsistent author lists flag hallucinated references; models "often accurately recall the authors of real references".
  Relation: background on our testbed.
- **Wang et al. 2025, [2511.07318](https://arxiv.org/abs/2511.07318).** ABSTRACT. Spurious surname-attribute correlations give
  confident hallucinations that probes miss. Relation: background (name priors).
- **Obeso et al. 2025, [2509.03531](https://arxiv.org/abs/2509.03531).** ABSTRACT. Token-level entity probes at 70B. Background.
- **Nguyen et al. 2026, [2609.32964](https://arxiv.org/abs/2609.32964) (Commit-Abstain Circuit).** FULL TEXT (first 100k). Ten
  instruct models of 3-14B. The margin between the top commit token and the top abstain token at the last input position
  separates answerable from unanswerable inputs (mean AUROC 0.811); a sparse circuit (median 5.2% of components) mediates it;
  abstention-promoting contributions "arrive late and are often too weak". Relation: supports (the answer/abstain decision is
  taken at the first output token). Differs: unanswerable inputs; wrong answers to answerable questions not studied.
- **Huang et al. 2026, [2609.32617](https://arxiv.org/abs/2609.32617) (Alignment Paradox).** FULL TEXT (first 100k). Five
  base/instruct pairs of 7-14B incl. Qwen3-8B/14B; PopQA and TriviaQA. See key question 1; 68.4% of confident errors repeat the
  same fabricated entity across samples; self-consistency and DoLa remove at most about 8.3% of errors. Relation: supports;
  says DoLa-type baselines will be weak. Differs: their fix is a training change.
- **Lu, Liu, Gerstner, Hirlimann, Rohweder, Schütze 2026, [2601.11429](https://arxiv.org/abs/2601.11429).** FULL TEXT (first
  100k). Four 7-8B models plus Mistral 24B and 123B; synthetic unknown subjects. The more linear a relation, the more the model
  hallucinates for unknown subjects (r = .58-.84); for non-linear relations it refuses or invents wrong-type names. Relation:
  background (name-valued relations are among the non-linear ones).
- **Tamoyan, Dutta, Gurevych 2025, [2505.21399](https://arxiv.org/abs/2505.21399);** **Luo et al. 2026, ACL,
  [2601.07422](https://arxiv.org/abs/2601.07422);** **Ashuach et al. 2026, ACL, [2604.12373](https://arxiv.org/abs/2604.12373);**
  **Kumaran et al. 2026, [2603.17839](https://arxiv.org/abs/2603.17839);** **Kazei 2026, [2611.01272](https://arxiv.org/abs/2611.01272);**
  **Chen et al. 2026, [2605.05957](https://arxiv.org/abs/2605.05957).** ABSTRACT. A linear feature says whether recall will
  succeed (peaks in middle layers); question-anchored and answer-anchored truth signals; a model's own states beat another
  model's on factual questions where the two disagree, from early-to-mid layers on; confidence is cached after the answer;
  in small models a refusal direction "gates the opening speech act rather than the knowledge behind it", and forcing the opener
  gives the same refusal rate as steering; "knowing but not correcting" is a response-selection failure (Qwen3.5-9B, steering
  0% to 58.2%). Relation: supports (several independent reports that knowing and saying separate at the opening of the answer).

### (f) Recognition vs generation inside the model

- **Calderon, Ben-David, Gekhman, Ofek, Yona 2026, [2602.14080](https://arxiv.org/abs/2602.14080).** FULL TEXT (first 100k). 13
  models (Gemini-3, GPT-5 family, Gemma3 1B-27B); WikiProfile, 2,150 facts. GPT-5 and Gemini-3 encode 95-98% of facts; they fail
  to recall 26-34% directly (11-12% with thinking); recall failures are over 70% of GPT-5.2's errors; reverse questions are harder
  in generation (GPT-5: 82.9% vs 74%) but not in multiple choice. Behavioural only. Relation: supports; thinking mode is a
  baseline we must compare with. Differs: Wikipedia facts, closed models, single answers.
- **Davidson, Surina, Gulcehre 2026, [2605.27564](https://arxiv.org/abs/2605.27564).** FULL TEXT (first 100k). Gemma 3, Qwen 3
  (4B, 14B), Phi-4, Llama 3.2; 150 injected synthetic facts; natural data for frontier models. Verification is learned with less
  exposure than generation; after unrelated training generation collapses and verification keeps a higher floor; more reasoning
  effort does not close the gap. No mechanistic analysis. Relation: supports (a frequency band where a fact is verifiable but not
  producible). Differs: injected facts.
- **Gekhman et al. 2025, [2503.15299](https://arxiv.org/abs/2503.15299) (Inside-Out).** FULL TEXT (first 100k). Llama-3-8B,
  Mistral-7B, Gemma-2-9B, a check on Qwen3-32B; EntityQuestions relations spouse, manufacturer, record label, author (P50).
  Internal knowledge exceeds external by 40% relative (Gemma 57%, Mistral 48%, Llama 14%, Qwen3-32B 12.5%); picking the top
  answer of 1,000 samples with a probe gives 23.7% vs greedy 21.2% (+12.1% relative); with the gold answer added 32.0%. The cause
  is not established. **Relation: baseline we must compare with** (sample many, then choose with an internal verifier, on an
  author relation, with our model family). Differs: sampling instead of first-token branching; book authors, single answers.
- **Lin et al. 2024, NeurIPS, [2410.18808](https://arxiv.org/abs/2410.18808).** ABSTRACT. Models generalise to "B is A" in
  multiple choice when both are in the context, only if the training text was "[Name] is [Description]"; "an inherent bias in fact
  recalling". Relation: supports (recognition with the options in context is a different task).
- **Li et al. 2023 (ICLR 2024 per the earlier report), [2310.01846](https://arxiv.org/abs/2310.01846).** ABSTRACT. Generator-validator inconsistency.
  Background.
- **Lieberum et al. 2023, [2307.09458](https://arxiv.org/abs/2307.09458).** ABSTRACT. Chinchilla 70B; "correct letter" heads;
  their query and key subspaces partly encode "Nth item in an enumeration". Relation: supports (multiple choice is answered by
  heads that pick an item of an enumeration in the context).
- **Wiegreffe, Tafjord, Belinkov, Hajishirzi, Sabharwal 2024, ICLR, [2407.15018](https://arxiv.org/abs/2407.15018).** FULL
  TEXT (first 100k). Olmo 7B, Llama 3.1 8B, Qwen 2.5 0.5B/1.5B. The answer symbol is promoted by a few attention heads in a few
  middle layers (Olmo: layer 24 causal; 26, 27, 29 by projection); MLPs do not discriminate. No comparison with free generation.
  Relation: supports.
- **Tulchinskii et al. 2024, [2410.02343](https://arxiv.org/abs/2410.02343).** ABSTRACT. 24 models of 1.5B-72B incl. Qwen-2.5.
  "Select-and-copy" heads in middle layers pick the option by query-key alignment; one head's score beats the model's own accuracy
  by up to +27.4 points (HellaSwag) and +49.8 (HaluDialogue). Relation: supports (the right option is selected inside and lost on
  the way out, at up to 72B). Differs: multiple choice only.
- **Park, Pyun, Jo 2025, [2509.23782](https://arxiv.org/abs/2509.23782) (KAPPA).** FULL TEXT (first 100k). Llama 3.1 8B, Qwen
  2.5 7B (Qwen3 32B mentioned). A "knowledge" subspace and a "prediction" subspace drift apart after the middle layers
  (60-80 degrees to nearly 90); aligning them raises agreement by up to 22.2 points; the gap is small on knowledge benchmarks; in
  free generation TruthfulQA 41.7% to 44.2%. Relation: background (a possible extra baseline). Differs: multiple choice.
- **Sen Sharma, Rogers, Shapira, Bau 2025, [2510.26784](https://arxiv.org/abs/2510.26784) (filter heads).** FULL TEXT (first 100k).
  Llama-3.3-70B, Gemma-2-27B. Under 2% of heads, in middle layers, filter a list given in the prompt by a predicate; ablating them
  drops a multiple-choice variant to 0.4%. Relation: supports (picking the true list among options uses in-context list
  filtering, which free recall cannot use). Differs: nothing on producing a list from memory.
- **Yu, Merullo, Pavlick 2023 (EMNLP per the earlier report), [2310.15910](https://arxiv.org/abs/2310.15910);** **Ortu et al. 2024, ACL,
  [2402.11655](https://arxiv.org/abs/2402.11655);** **Monea et al. 2023, ACL 2024, [2312.02073](https://arxiv.org/abs/2312.02073);**
  **Jin et al. 2024, ACL, [2402.18154](https://arxiv.org/abs/2402.18154) (PH3);** **Minder et al. 2024, ICLR 2025,
  [2411.07404](https://arxiv.org/abs/2411.07404);** **Kahardipraja et al. 2025, NeurIPS, [2505.15807](https://arxiv.org/abs/2505.15807);**
  **Sun et al. 2024, ICLR 2025, [2410.11414](https://arxiv.org/abs/2410.11414) (ReDeEP).** ABSTRACT. Memory against context:
  separate heads promote the memorised and the in-context answer (scaling one head gives the in-context answer 88% of the time);
  "memory heads" and "context heads" in later layers (PH3: +44.0% use of internal memory); a 1-D subspace sets context vs prior;
  "in-context heads" and "parametric heads". Relation: supports (copying an option and recalling use different heads).
- **Farahani, Penzkofer, Johansson 2026, [2601.12075](https://arxiv.org/abs/2601.12075).** FULL TEXT. Gemma2-2B, T5Gemma-2B,
  OLMo-2-1B. A mean-difference vector moves the model between copying and recalling; "copying is easier to induce than recall".
  Relation: supports (one shared vector switches recall on only weakly; fits our CAA test). Differs: 1-2B models, context given.
- **Berglund et al. 2023, ICLR 2024, [2309.12288](https://arxiv.org/abs/2309.12288);** **Zhu et al. 2024, NeurIPS,
  [2405.04669](https://arxiv.org/abs/2405.04669);** **Wang & Sun 2025, ICLR, [2504.01928](https://arxiv.org/abs/2504.01928);**
  **Lv et al. 2023, EMNLP, [2311.07468](https://arxiv.org/abs/2311.07468);** **Kitouni et al. 2024, NeurIPS,
  [2406.05183](https://arxiv.org/abs/2406.05183).** ABSTRACT. Reversal curse and explanations: weight asymmetry from training
  dynamics; a binding problem; a failure of the next-token objective under another factorisation. Relation: background.
- **Variengien & Winsor 2023, [2312.10091](https://arxiv.org/abs/2312.10091).** ABSTRACT. 18 models to 70B: middle layers at the
  last position process the request, late layers fetch the entity from the context. Background for copying.

### (g) List and set recall

- **Yan & Jia 2025, EMNLP, [2502.20475](https://arxiv.org/abs/2502.20475), "Promote, Suppress, Iterate".** FULL TEXT.
  Llama-3-8B-Instruct, Mistral-7B-Instruct; country-cities, artist-songs, actor-movies with three answers; accuracy 72.8%, 13.3%,
  14.1% (Llama). Attention moves the subject to the last token (peak near layer 25); MLPs promote all candidates; from about
  layer 27-28 attention and MLPs suppress the answers already given; previous answers also help promote new ones. Only the first
  token of each answer and only correct cases; with five answers only one set keeps 100 correct cases. Relation: supports;
  dataset we could use. Differs: answers are not persons; correct cases only; 8B.
- **Gur-Arieh, Geva, Geiger 2025, ICLR 2026, [2510.06182](https://arxiv.org/abs/2510.06182);** **Feng & Steinhardt 2023, ICLR
  2024, [2310.17191](https://arxiv.org/abs/2310.17191);** **Danh, Nouwen, Poesio 2026, EMNLP, [2609.03687](https://arxiv.org/abs/2609.03687).**
  ABSTRACT. Binding and retrieving entities given in context (positional and other mechanisms; binding ids; plural reference).
  Background.
- **Wang et al. 2022, ICLR 2023, [2211.00593](https://arxiv.org/abs/2211.00593) (IOI);** **McDougall et al. 2023,
  [2310.04625](https://arxiv.org/abs/2310.04625) (copy suppression).** ABSTRACT. GPT-2 small. A head suppresses a token that
  earlier layers predict and that already appears in the context; explains 76.9% of L10H7. Relation: background for "do not
  repeat an author already written".
- **Hiraoka & Inui 2024, NAACL 2025, [2410.13497](https://arxiv.org/abs/2410.13497);** **Mahaut & Franzon 2025,
  [2504.01100](https://arxiv.org/abs/2504.01100);** **Yao et al. 2025, ACL, [2504.14218](https://arxiv.org/abs/2504.14218).**
  ABSTRACT. Repetition neurons and features. Background.
- **Cohen, Geva, Berant, Globerson 2023, EACL Findings, [2301.12810](https://arxiv.org/abs/2301.12810).** ABSTRACT. Crawling a
  knowledge graph out of a model from a seed entity. Background.

### (h) Decoding bottlenecks in the last layers

- **Stolfo et al. 2024, NeurIPS, [2406.16254](https://arxiv.org/abs/2406.16254).** FULL TEXT (first 100k). GPT-2, Pythia, Phi-2,
  Gemma 2B, Llama2 7B. Entropy neurons write into the unembedding's null space and act through the final LayerNorm (about 80% of
  their effect in GPT-2, Llama2 7B, Phi-2); token-frequency neurons. The example neuron promotes rare tokens. Relation:
  background. Differs: next-token prediction in general.
- **Gurnee et al. 2024, TMLR, [2401.12181](https://arxiv.org/abs/2401.12181).** ABSTRACT. GPT-2: 1-5% universal neurons; roles
  include "changing the entropy of the next token distribution". Background.
- **Lad, Lee, Gurnee, Tegmark 2024, [2406.19384](https://arxiv.org/abs/2406.19384).** FULL TEXT. Models of 124M-6.9B incl. Qwen
  2.5 to 3B. Four stages: detokenisation, feature engineering, prediction ensembling (midpoint to about 85% of depth), residual
  sharpening (last layers). Relation: supports the depth picture.
- **Halawi, Denain, Steinhardt 2023, ICLR 2024, [2307.09476](https://arxiv.org/abs/2307.09476).** ABSTRACT. With false few-shot
  examples accuracy falls after a "critical layer"; late "false induction heads". Relation: background (late layers can undo a
  correct intermediate answer). Differs: caused by the context.
- **Chuang et al. 2023, ICLR 2024, [2309.03883](https://arxiv.org/abs/2309.03883) (DoLa: +12-17 points on TruthfulQA for LLaMA);**
  **Zhang et al. 2024, NeurIPS, [2411.02433](https://arxiv.org/abs/2411.02433) (SLED);** **Gera et al. 2023, ACL,
  [2305.01628](https://arxiv.org/abs/2305.01628).** ABSTRACT. Decoding by contrasting the last layer with earlier ones.
  **Relation: baseline we must compare with** (training-free decoding for factuality). Differs: they re-weight the next-token
  distribution; nothing is forced.
- **P. Sharma, Ash, Misra 2023, ICLR, [2312.13558](https://arxiv.org/abs/2312.13558) (LASER).** FULL TEXT. Roberta, GPT-J,
  Llama-2-7B. See key question 1; best GPT-J setting keeps rank 4 of 4,096 in one late MLP matrix. Relation: supports; background (a
  possible extra baseline). Differs: changes weights (but no training); gains on Llama-2 are small (35.6 to 37.6 on CounterFact).
- **Kobayashi, Kuribayashi, Yokoi, Inui 2023, ACL, [2305.18294](https://arxiv.org/abs/2305.18294).** FULL TEXT. BERT, GPT-2.
  Scaling the final LayerNorm bias trades frequent for rare tokens. Relation: supports; a cheap test. Differs: small models.
- **McGrath et al. 2023, [2307.15771](https://arxiv.org/abs/2307.15771) (Hydra);** **Rushing & Nanda 2024, ICML,
  [2402.15390](https://arxiv.org/abs/2402.15390).** ABSTRACT. Self-repair after ablation; through the final LayerNorm scale and
  "Anti-Erasure" neurons. Background; a warning for ablation tests.
- **Voita, Ferrando, Nalmpantis 2023, ACL 2024, [2309.04827](https://arxiv.org/abs/2309.04827).** ABSTRACT. OPT to 66B. Background.

### Leads seen by title only (not read; from the list of papers citing Geva et al. 2023 or Ferrando et al. 2025)

SNIPPET (title in a citation list fetched from the Semantic Scholar API): "Hallucination Neurons and Where to Find Them"
(2609.29781); "Popular Knowledge Propagates More Errors in LLM Knowledge Updating" (2609.08067); "Layer-Order Inversion:
Rethinking Latent Multi-Hop Reasoning" (2601.03542); "LLM Microscope" (2510.04013); "No Answer Needed: Predicting LLM Answer
Accuracy from Question-Only Linear Probes" (2509.10625); "Linearly Decoding Refused Knowledge in Aligned Language Models"
(2507.00239); "Fine-Tuning Language Models to Know What They Know" (2602.02605). The list of Geva's citing papers was read only
in its first half.

---

## Corrections and additions to the earlier reports

| Earlier statement (report_recall_mechanisms.md / report_hallucination_probes.md) | What this session found |
|---|---|
| "I found no study of how a multi-token name is generated during factual recall" | Still no circuit study; now there are output-side studies: Gupta et al. 2025 (layer of each answer token), Sok et al. 2026, Yeom et al. 2026, Ruscio & Thompson 2026 |
| Inside-Out: "7-9B models only" | The page (v4) also reports a check on Qwen3-32B: gap 12.5% (their Section 4.5) |
| Calderon: "miss 25-33% without thinking" | The page says 26-34% not recalled directly, 11-12% with thinking; rare vs popular numbers confirmed (63.3 vs 84.6; 94.5 vs 99.5) |
| Hypothesis (c) "first-token bottleneck": no direct literature | Now the main claim of Sok et al. 2026 and Yeom et al. 2026 |
| "Nobody has probed the decision point before a name" | Yeom et al.: per-step detection is at chance two or more steps before the answer step; Kumaran et al. and Luo et al.: the signal is formed from the answer tokens |
| Yan & Jia not in the earlier reports | Read in full; the only mechanistic study of list answers from memory |
| Chen et al. 2026 numbers | Confirmed on the page (17.5% to 23.7%, random 15.3%; probe 0.892-0.935); the significance test is p = 0.062 |
| Items not re-checked here | Zhong et al. ("Dreaming Up Authors"), Casademunt et al., Hernandez's numbers, Chughtai's model and prompt count, the psychology sources |

---

## Ten papers we must read in full

1. Sok et al. 2026, "On the Tip of the Tongue: First-Token Cueing..." ([2610.23400](https://arxiv.org/abs/2610.23400)): our phenomenon, our intervention, Qwen-2.5-32B, and a gold-free search that gains little.
2. Yeom et al. 2026, "Hallucination as Commitment Failure" ([2605.22007](https://arxiv.org/abs/2605.22007)): first-token selection failure against multi-token divergence, by model size.
3. Ruscio & Thompson 2026, "Why LLMs Hallucinate Answers They Can Decode" ([2603.13911](https://arxiv.org/abs/2603.13911)): read/write split, the frequency baseline, and "first token repaired, answer still wrong".
4. Gekhman et al. 2025, "Inside-Out" ([2503.15299](https://arxiv.org/abs/2503.15299)): sample-then-verify baseline on an author relation, with a Qwen3-32B check.
5. Yan & Jia 2025, "Promote, Suppress, Iterate" ([2502.20475](https://arxiv.org/abs/2502.20475)): how a list is produced.
6. Yu et al. 2024, "Mechanistic Understanding and Mitigation of ... Non-Factual Hallucinations" ([2403.18167](https://arxiv.org/abs/2403.18167)): enrichment against extraction failures.
7. Gupta et al. 2025, "How Do LLMs Use Their Depth?" ([2510.18871](https://arxiv.org/abs/2510.18871)): depth of each token of a multi-token fact.
8. Wang & Zhou 2024, "Chain-of-Thought Reasoning Without Prompting" ([2402.10200](https://arxiv.org/abs/2402.10200)): the same decoding operation; I read only its abstract.
9. Yuksekgonul et al. 2023, "Attention Satisfies" ([2309.15098](https://arxiv.org/abs/2309.15098)): attention to the subject and popularity, at 70B, with list-type queries.
10. Jiang et al. 2024, "On LLMs' Hallucination with Regard to Known Facts" ([2403.20009](https://arxiv.org/abs/2403.20009)): the correct token pushed down in late layers.

Next in line: Calderon et al. 2026, Chen et al. 2026 ("Where Fake Citations Are Made"), Merullo et al. 2025, Gurnee et al. 2026 (J-lens), Ryu et al. 2026 (DescaPE).

---

## Threats to our novelty

1. **Sok et al. 2026** already state that many closed-book errors are first-token recall failures, use the tip-of-the-tongue
   framing, prefill the first token and continue greedily, test Qwen-2.5-32B and 72B, show the gold first token's rank table, run a
   matched-prior control and try a gold-free branch-and-select search. What they do not have: a selection rule that works without
   the gold answer (theirs gains about 2 EM points; the oracle over their candidates gains 14), a population chosen by recognition,
   long-tail stratification, list answers, any internal analysis.
2. **Wang & Zhou 2024** own the operation "branch on the top-k first tokens, continue greedily, select a path", for reasoning.
3. **Yeom et al. 2026** own "commitment failure" at the first decoding step and its growth with scale, with a decoding variant.
4. **Ruscio & Thompson 2026** own the read/write account and show that a repaired first token gives a correct full answer in
   only about a third of cases in models up to 14B: a reviewer can ask why our continuation works.
5. **Gekhman et al. 2025** own "the model knows the answer it never samples" and "sample many, choose with an internal
   verifier", on authorship (books), with Qwen3-32B in a side check. **Calderon et al. 2026** own "recall, not storage, is the
   bottleneck, more so for rare facts", with thinking as the fix.
6. **Ryu et al. 2026 (DescaPE)** and HalluCana (earlier report) are decoding methods for facts that widen candidates and score
   them with internals.
7. **Chen et al. 2026** report a causal gain on author names in a frozen 64-layer Qwen by suppressing 78 neurons.
8. **Tulchinskii et al. 2024** and **Park et al. 2025** own "the correct option is selected inside and lost at the output" for
   multiple choice.

What I did not find in print (within this session's limited search): first-token branching whose candidates are selected by the
model's own recognition; the method on facts filtered to "recognised but not recalled"; results on long-tail facts by frequency
bin; answers that are lists of multi-token names; any of this on dense Qwen3-32B.

---

## Ideas this literature suggests (my inference, not a decision)

1. Report our rank table in Sok et al.'s bins (1, 2-5, 6-50, 51-1,000, above 1,000) with "fixed by the cue" per bin, so the two
   tables can be put side by side; state that ours is long-tail and recognition-filtered.
2. Add their three controls to the forced-first-token result: a random first token, a plausible wrong first token (another real
   author's first token), and the matched-prior pairing. The matched-prior control is the one that shows the continuation is
   knowledge and not a prior.
3. Split our failures the way Yeom et al. do: first token wrong, or first token right and a later token wrong. With 76% initials
   the informative branching point may be the surname's first token; Sok et al.'s Appendix F (short first tokens are weak cues)
   and their constrained-first-character search point the same way. For a general fact the rule would read: branch at the first
   token that carries the answer, not at the first token written.
4. Selection is where the prior work is weak (log-probability picks the model's own wrong start). The literature says truth
   signals appear after the answer is written (Kumaran, Luo, Orgad, our 0.84), which is an argument for selecting whole
   continuations by recognition (multiple choice, P(True), a post-answer probe) and for Inside-Out's probe re-ranking as the
   baseline.
5. A per-fact diagnosis of retrieval against decoding failure built from published tests: cue recoverability with controls, the
   "read" test against same-relation decoys with a shuffled-label control, within-fact transfer from a prompt variant that
   succeeds, attention from the answer position to the subject tokens. It would say for which facts first-token branching can
   work, for any relation.
6. Late-layer baselines on the frozen model, each small: subtract the last MLP's mean output (Lv et al.), scale the final norm's
   bias (Kobayashi et al.), DoLa or SLED, cluster-argmax over tokens of the same answer (Yeom et al.). Huang et al. suggest these
   remove few errors; they belong in the baseline table.
7. Thinking mode as a baseline on the same facts (Calderon et al.; Sok et al. E.5: cueing recovers about 60% of what thinking
   recovers).
8. A testbed note only (not a method direction, since it exists because authors are collaborators): Yan & Jia's attention
   knock-out from the answer position to the previous answer tokens against the subject tokens would show whether co-authors are
   promoted by the title or by the first author's name.

---

## Searches run

Web search tool, in order (7 ran; then the session's shared search budget was used up and 2 more were refused):
1. "mechanistic interpretability why language models fail to recall rare long-tail facts retrieval vs decoding 2025 2026"
2. "correct answer present in residual stream intermediate layers but suppressed in final layers factual recall \"anti-overconfidence\""
3. "multi-token answer factual recall mechanism first token entity name generation interpretability how later tokens depend on first token"
4. "one-to-many factual queries language model mechanism \"promote\" \"suppress\" previous answers list recall interpretability"
5. "Jacobian lens transformer interpretability \"J-lens\" OR \"Jacobian lens\" hidden states read out future tokens 2025 2026"
6. "Qwen3 OR \"Qwen2.5-32B\" OR \"Llama-3.3-70B\" factual recall circuit causal tracing activation patching large model entity attribute 2025 2026 arXiv"
7. (refused) recognition vs recall, same circuit in multiple choice and free generation
8. (refused) top-k first-token branching decoding for closed-book factual recall

Other discovery: the list of papers citing Geva et al. 2023 (first half only) and Ferrando et al. 2025, and the reference list of
Sok et al. 2026, from the Semantic Scholar API; about 190 paper records fetched by id; about 60 pages fetched in full.

Looked for and not found (or not reached):
- A circuit-level study of how a multi-token answer or a person's name is written token by token during recall.
- A study that compares the components used when a model verifies a given answer and when it produces the same fact (only
  behavioural gaps and separate multiple-choice circuits were found).
- A mechanistic study of producing a list of persons from memory, or of one name cueing the next.
- Internal analyses of knowledge overshadowing; reversal-curse mechanisms in large pretrained models.
- Causal tracing of dense Qwen3-32B; the Qwen3-32B paper by Casademunt et al. named in the literature README.
- A softmax-bottleneck paper about rare facts (the id I remembered was wrong); the "cited by" pages of ROME, LRE, Patchscopes and
  "Attention Satisfies"; the second half of Geva's citing list; the second halves of several long pages (marked "first 100k").
- Not searched because the search budget ended: prior work on first-token branching for factual recall beyond Sok et al. and
  Wang & Zhou. The novelty section above must be read with this limit.
