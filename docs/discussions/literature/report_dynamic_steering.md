# Dynamic (input-dependent) activation steering: literature and fit to our setting

Written 2026-10-26 by a read-only research agent of the results session (the user asked for it after the advisor
suggested dynamic steering; version 3 = CAA). Archived reference, not a decision: nothing here is decided.

## 0. The advisor's words (meeting of about 2026-10-23, the user's transcript; speech-recognition errors fixed)
- [2061-2105 s] "There have been papers [that] use multiple steering vectors instead of one. Let's say in your training
  data there are two subjects, one on math, one on physics. So you could cluster them: I build a steering vector for
  math, one for physics, and when a new paper comes I use the steering vector for math [or] physics. Could also be
  just clustering the titles using their similarity."
- [2116-2124 s] "Instead of using one, you use multiple. And then the other possibility, which is probably easier..."
- [2145-2169 s] "In the original steering they have positive and negative examples. The vector always goes from negative
  to positive, and they come in pairs. Let's say you have ten pairs of positive [and] negative. Then you essentially
  have ten steering vectors."
- [2193-2247 s] "If I give a paper Z, [check] the distance from Z to A, Z to B, Z to C in the embedding. Your new steering
  vector will just be a weighted average of the ten steering vectors. The weight is higher if Z is closer."
- [2334-2383 s] "Now you have a new paper. You just check how similar my paper is to 'Attention Is All You Need', and how
  similar my paper title is to the physics paper. [Use] ninety percent of the 'Attention Is All You Need' steering
  vector and fifty percent of the physics paper steering vector. I obviously normalize it so the weights sum to one."
- [2393-2398 s] "Yeah, it's another way to do dynamic steering. It's probably easier than clustering."


How claims are marked:
- **[V]** verified: I read it in the paper's arXiv HTML or abstract page in this session, or computed it from our files.
- **[A]** abstract or listing page only: the paper's body was not available or not read.
- **[R]** taken from earlier notes in the repository (docs/discussions/...), not re-read now.
- **[U]** unverified: recalled from memory or from a search snippet. Check before citing.
- **[I]** my inference, not a result.

---

## 1. Summary (10 lines)

1. Dynamic steering is now a crowded area (2024-2026). There are three families. (a) Cluster-then-route: ACT, IDEEA, MoSV, FineSteer. (b) Retrieve-and-combine stored vectors: ELICIT, GRACE, "activation steering as memory". (c) Generate a vector from the input: SADI, L2S, HyperSteer, TruthFlow, PDS.
2. The paper closest to the advisor's idea 1 (cluster, one vector per cluster, route by input) is **MoSV** (ICML 2026 workshop) [A]. It uses K-means on contrastive difference vectors and a sparse router. On factual QA (DefAn), exact match went from 19.7% to 22.1%; single-vector CAA gave +0.3 points, not significant; random routing gave 17.4%. The training-free version is **IDEEA** (2609.02089, preprint) [V].
3. The paper closest to the advisor's idea 2 (similarity-weighted average of per-pair vectors) is **FineSteer's Mixture-of-Steering-Experts** (ACL 2026) [V]. Its weights are a softmax attention between the query state and K-means prototypes, but the attention is learned. The **Prototype-based Dynamic Steering** paper (2510.05498) [V] weights by projection onto prototypes, without training. I found no paper that does exactly the advisor's training-free kernel-weighted average over individual contrast pairs.
4. The learned version of idea 2 is **L2S** (NeurIPS 2025) [V]. It computes an "oracle" vector per input from that input's own contrastive completions, which needs the gold answer. A 2-layer MLP then learns to predict that vector from the query's hidden state.
5. No paper I found tests dynamic steering on open-ended recall of long-tail facts with a list of names as the answer. The factual results are all small: MoSV +2.4 EM on DefAn [A]; SADI +2.4 EM on TriviaQA [V]; TruthFlow's transfer to NQ/TriviaQA, +0.9 to +1.1 [V].
6. One 2026 preprint stores one activation shift per fact and retrieves it by cosine similarity ("activation steering as memory", 2610.14958) [V]. For facts it found clean use of the fact in at most 15% of replies, against 96-98% when the fact is in context. Its explanation: an averaged shift keeps only "say the word" and loses the question-specific retrieval.
7. **The collapse risk is real at layers 24+, and I measured it [V, our files].** The first-build wmean vector rests on about 5.5 effective build papers (the highest-margin ones). Its cosine with the mean of all 3,446 papers is 0.957 at layer 24 and 0.89-0.95 at layers 28-63. So an average of about 5 per-paper differences already points along the static mean. At layers 0-16 the same small average has cosine -0.01 to 0.38 with the mean: there the per-paper differences really do differ.
8. The per-paper differences are not identical at layer 24. From the label-shuffled controls' norms I estimate that a typical paper's difference has cosine of only about 0.64 with the mean [I, from our files]. But the off-mean part averages away over neighbours unless the routing embedding predicts it. This can be measured on the CPU from the stored differences, `diffs_c1.pt`.
9. What would be new for us: dynamic steering judged by true names in free generation of a long-tail list, routed by a general key (the model's own subject state, not the paper's field), with the collapse diagnostic and shuffled-routing controls.
10. The main risk is not only collapse. A neighbour paper's vector cannot carry paper Z's authors. A field-specific "name prior" can raise surname + initial matches by luck, and 38 of the 49 test rescues were already of that kind. A fair test therefore needs random directions of the same norm, shuffled routing, and matches counted at levels L1-L2.

---

## 2. The advisor's two ideas, restated

| | Idea 1: cluster, then route | Idea 2: similarity-weighted average of per-pair vectors |
|---|---|---|
| Build | Group the build papers (by subject, e.g. math vs physics, or by title similarity). Compute one steering vector per group. | Keep one steering vector per contrast pair (per build paper i: d_i). |
| At inference, for a new paper Z | Decide which group Z belongs to; push that group's vector. | Compute the similarity s(Z, i) of Z to every build paper i in an embedding. Set weights w_i proportional to s, summing to 1 (the advisor's example: 90% "Attention Is All You Need", 50% a physics paper, then normalised). Push v(Z) = sum_i w_i d_i. |
| In ML terms | Mixture of experts with a hard router; one vector per cluster. | Kernel regression (Nadaraya-Watson) of the steering vector on the input embedding; a soft kNN. |
| Limit cases | 1 cluster = CAA mean. | Uniform weights = CAA mean. Weight 1 on the nearest paper = 1-NN. |
| Our data | 3,446 build papers with stored per-paper C1 differences d_i, bf16 [3,446 x 64 x 5,120] in `data/runs/vectors/caa/2026-10-18_qwen3-32b_full_knr/diffs_c1.pt` (2.26 GB; git-ignored; copies in the cluster clone and in the Hugging Face backup) [V: offsite.csv and the vectors README]. | Same file. |

A point that holds for both ideas: a per-paper C1 difference for a new paper Z cannot be computed at test time. It needs Z's true author list, which is the answer. Both ideas therefore only route Z to build papers' vectors, and L2S has the same structure (an oracle vector that needs the answer, plus a learned predictor) [I].

---

## 3. Methods table

Gains are as reported by the authors. "Facts?" means whether anything was tested on factual or knowledge QA.

| Method (year, venue, id) | How vectors are built | How the input picks or weights them | Where applied | Tasks / models | Reported gains | Facts? | Code |
|---|---|---|---|---|---|---|---|
| **ACT** (Wang et al., WWW 2025, 2406.00034) [V] | Per question: mean head activation of truthful answers minus untruthful ones, last token; K-means on these into C = 2-3 clusters | **All** cluster vectors are applied (sum over clusters); each head's strength is α(1 - p_probe + β), with one probe per cluster and head; top 24 heads per cluster | Attention heads, generated tokens | TruthfulQA; LLaMA-7B, Llama-2(-Chat), Alpaca, Vicuna, Llama-3-8B | True*Info 23.1 -> 42.3 (LLaMA-7B, full data); NQ 50.6 -> 52.5 | NQ (MC-style, from TruthfulQA vectors) | github.com/tianlwang/ACT |
| **IDEEA** (Wang, Li, Liao, Leng, preprint Sep 2026, 2609.02089) [V] | K-means per head on positive and on negative last-token activations (n_c = 2-6); positive and negative clusters matched (quadratic assignment) into directions | **Hard**: "nearest-cluster" (closest centroid, Euclidean) or "min-perp" (the direction most aligned with the input activation) | Top-K heads by probe, last token, α·σ | TruthfulQA, dictator game, TwinViews, toxicity; Llama2-7B, Llama3-8B, Mistral-7B, Qwen2.5-7B, Gemma2 | TruthfulQA True×Info average gain over base 34.2% (min-perp) vs CAA 10.8%, ITI 16.2% | no | github.com/DSL-Lab/IDEEA |
| **MoSV** (Srinivas, Lee, Kolawole, ICML 2026 MechInterp workshop) [A] | Unsupervised clustering (K-means, K = 8 in the best variant) of contrastive difference vectors | A lightweight **sparse router**, trained, selects and composes vector(s) per prompt | not stated in the abstract | DefAn factual QA (8 domains, n = 10,615); model not stated | EM 19.7% -> 22.1% (p = 9.1e-6); single CAA +0.3 n.s.; random routing 17.4%; clusters recover the domain labels | **yes (short answers)** | none listed; OpenReview 6RLSD6GnJC |
| **FineSteer / MoSE** (Weng et al., ACL 2026, 2604.15488) [V] | δ_i = h+ - h- per intervention-needing query; K-means prototypes (K by Calinski-Harabasz) plus a PCA residual basis (10-15 components) | **Soft**: softmax of scaled dot-product attention between W_Q h_q and W_K C (learned, MSE to δ_i), plus learned residual coefficients; a subspace-energy gate decides whether to steer | One layer (e.g. 12 for hallucination), all tokens, λ 1.5-3.5 | Jailbreak, TruthfulQA; Llama-3(.1)-8B, Qwen2.5-7B, Gemma-2-9B | TruthfulQA True 62.35 vs TruthFlow 54.77, CAST 50.32 (Llama-3-8B) | no (TruthfulQA only) | github.com/YukinoAsuna/FineSteer |
| **Prototype-based Dynamic Steering, PDS** (Kayan & Zhang, preprint 2025, 2510.05498) [V] | d_i = h(CoT prompt) - h(neutral prompt), last token, layer 16; K-means prototypes (k by elbow) | v(h) = sum_j proj_{μ_j}(h): projection of the input state onto each prototype; unnormalised, no training | One layer, first output token only | GSM8K, AQuA-RAT, BIG-Bench; Llama-3-8B/70B-Instruct | GSM8K (neutral) 68 -> 74 (mean vector) -> 78 (PDS) | no | not found |
| **CAST** (Lee et al., ICLR 2025, 2409.05907) [V] | A condition vector: first PC of mean-centred, token-averaged prompt states; a behaviour vector (refusal) | Gate: cosine(h, tanh(proj_c h)) against a threshold θ at a chosen layer; several conditions combine with OR | Behaviour vector at chosen layers, all later passes | Refusal on harmful categories; Qwen-1.5, Llama, Hermes etc. | Qwen1.5-1.8B harmful refusal 45.8% -> 90.7%, harmless 0.0% -> 2.2% | no | github.com/IBM/activation-steering |
| **SADI** (Wang, Yang, Peng, 2410.12299; ICLR 2025 per [R], not on the arXiv page) [V] | Mean contrastive difference D over instances, last token, all layers; a top-K binary mask M | The vector is the input's own activation: A' = A + δ(A ⊙ M) | Heads (best), hidden states or FFN neurons | 8 MC tasks, TriviaQA, TruthfulQA, ToxiGen; LLaMA2-7B-chat and others | TriviaQA EM 41.6 -> 44.0 (ITI 42.8, CAA 43.2) | **TriviaQA** | github.com/weixuan-wang123/SADI |
| **L2S, Learn to Steer** (Parekh et al., NeurIPS 2025, 2508.12815) [V] | Oracle per input: h(X with its positive completion) - h(X with its negative completion), last token of the completion, layer L* | A 2-layer MLP (bottleneck 100) maps the query's last-token state at layer L' to the vector; MSE, ℓ1 and cosine loss | Layer L*, every generated token, α ≈ 2.2 | Safety, POPE, CHAIR; LLaVA-1.5-7B, Qwen2-VL-7B | POPE random 82.73 -> 84.29 (mean) -> 86.46 (L2S) | object hallucination | github.com/jayneelparekh/learn-to-steer |
| **TruthFlow** (Wang et al., 2502.04556; ICML 2025 per [R]) [V] | Per question: mean state of the correct answer minus the incorrect one | Rectified flow from the query's last-token state to its own correction vector, projected onto the top-k singular vectors of the training corrections | One middle layer (12-20), all tokens | TruthfulQA; Llama-2/3, Mistral, Gemma-2 | Llama3 True×Info 47.97 -> 61.15; transfer NQ 50.36 -> 51.21, TriviaQA 55.43 -> 56.49 | NQ, TriviaQA (transfer) | not on the page |
| **HyperSteer** (Sun et al., 2506.03292) [V] | A hypernetwork (a truncated copy of the base model) writes Δ from a steering prompt; the best variant cross-attends to the base model's states | The vector depends on the steering prompt and, in the cross-attention variant, on the base input | Layer 20, all positions | AxBench concepts; Gemma-2-2B/9B | Held-out: below prompting (0.608 vs 0.762 on 2B) | no | github.com/stanfordnlp/axbench |
| **ELICIT** (Wang et al., ICLR 2025, 2410.09343) [V] | A library: per task, 10 ICL prompts with 16 demos each; the task vector is the last-token state at every layer | A trained SimCSE-RoBERTa classifier scores the query against library prompts; if the top score passes the threshold, the top 10 are used, else no steering; layer by majority vote; the merging rule is not stated | h + 2.0 θ at one layer | 20 in-domain tasks plus unseen tasks; Llama3-8B, Mistral-7B, Pythia, Mamba | Llama3 in-domain 31.2 -> 43.5 (16-shot ICL 55.2) | knowledge MC tasks | github.com/LINs-lab/ELICIT |
| **GRACE** (Hartvigsen et al., NeurIPS 2023, 2211.11031) [V] | Per edit: key = layer l-1 state at the last prompt token; value = a replacement state trained by gradient | **Nearest key** (Euclidean) within its deferral radius ε replaces the layer output; otherwise no change | One layer | zsRE (T5), SCOTUS (BERT), hallucination (GPT2-XL) | zsRE TRR .69, ERR .96 | **editing facts** (inserts facts, does not elicit them) | github.com/thartvigsen/grace |
| **Activation steering as memory** (Jumle, preprint Oct 2026, 2610.14958) [V] | Per item: mean over follow-up tokens of (state with the experience - state with a reference), entropy-weighted, at 3 late layers | Cosine between the current key (whitened top-256 PCs of the model's own states) and stored keys; gated at the 95th percentile of matches on generic prompts | 3 late layers | 41 personal items incl. 12 facts (names, home town); Qwen3.5-2B/9B | Facts used cleanly at most 15% (in context 96-98%); at α = 2, 86-89% loops | **yes: facts and names; fails** | not checked |
| **ICV, in-context vectors** (Liu et al., 2311.06668; ICML 2024 [U]) [V] | First PC of h(y) - h(x) over demonstration pairs, last token, all layers | none (one vector per task); norm-preserving add | All layers, all tokens | Detox, safety, style; LLaMA-7B/13B, Falcon, Vicuna | ParaDetox toxicity (Falcon) 73.09 (ICL) -> 34.77 | no | github.com/shengliu66/ICV |
| **Dynamic Activation Composition** (Scalena, Sarti, Nissim, BlackboxNLP 2024, 2406.17563) [V] | Per property: mean head output of positive minus negative ICL prompts, per generation step | Per-step strength = KL between steered and unsteered (top-p truncated) next-token distributions, clipped to [0, 2] | All heads, every step | Language, safety, formality; Mistral-7B-Instruct | Best conditioning-fluency balance in multi-property steering | no | github.com/DanielSc4/Dynamic-Activation-Composition |
| **Adaptive strength only**: AdaSteer (2504.09466; EMNLP 2025 per [R]) [A]; Angular Steering (Vu & Nguyen, NeurIPS 2025, 2510.26243) [A]; CLAS (2604.24693) [A]; DSAS (2512.03661) [A]; W2S, per-input layer choice (EMNLP 2026, 2604.03867) [A] | one direction (or a 2-D plane) | Strength, rotation angle or layer per input or per token | — | Jailbreak, refusal, toxicity, alignment | Improvements over fixed strength (no numbers on the abstract pages) | no | various |
| **Others seen, not central**: QRAE (AAAI 2026, query-routed heads plus per-query vector calibration; TruthfulQA, transfer to TriviaQA/NQ) [A]; Fusion Steering (2505.22572, per-prompt vectors built from the gold answer; SimpleQA 3.5% -> 25.4% with a lenient score, 0 -> 13.1% strict; Gemma-2-2B) [A]; Adaptive Task Vectors (2506.03426, a small LM generates a per-query task vector) [A]; Steer2Adapt (2602.07276, combines basis vectors per task, not per input) [A]; REACT (EMNLP 2025, per-instance editing vectors with a classifier gate) [U, snippet]; MASteer, SteerVLM gates [U] | | | | | | | |

---

## 4. One paragraph per important method

**ACT (2406.00034) [V].** ACT is the oldest cluster method and the one the repository already noted as closest to our per-paper design (docs/discussions/iti/original_and_followups.md). It computes one "truthful minus untruthful" difference per question on head outputs, clusters these with K-means into 2 or 3 directions (the authors read them as kinds of hallucination), and trains one probe per cluster and head. At inference it does **not** route to one cluster: it adds all clusters' vectors, each scaled by α(1 - p + β), so a cluster's push is larger when its probe sees the activation as untruthful. This is soft routing through probe confidence, not through similarity to the input. TruthfulQA True*Info on LLaMA-7B went from 23.1 to 42.3; NQ only from 50.6 to 52.5, and no TriviaQA was run. Our difference from ACT: we have one answer format (a list of names) and one relation, so "kinds of hallucination" would have to be kinds of papers or kinds of failure (made-up names vs missing names).

**IDEEA (2609.02089) [V].** IDEEA is the training-free version of idea 1, done per attention head. It clusters the positive and the negative activations separately and matches the clusters into directions. Each input then takes one direction: either that of the nearest centroid, or the one most aligned with its own activation ("min-perp"). The motivation is that a concept's activations are multimodal, so one mean direction sits in one dominant mode; on Llama2-7B the paper links this to generic refusals (ITI refusal rate about .31, min-perp .08). The sweep starts at n_c = 2; the n_c = 1 case, which would be the mass-mean direction (my inference), is not reported. The paper says that with equal cluster counts and a linear assignment relaxed against the mean direction, the matched directions average back to the input-independent direction. That is the collapse case in the authors' own terms. The only QA benchmark is TruthfulQA.

**MoSV (ICML 2026 workshop) [A, abstract only].** MoSV is the only paper found that does cluster-then-route steering **on factual QA** and compares it with single-vector CAA. It clusters contrastive difference vectors (K = 8), trains a sparse router, and reports exact match on DefAn going from 19.7% to 22.1%, with CAA +0.3 points (not significant) and random routing 17.4%. It also reports that the K-means clusters recover DefAn's domain labels without supervision. The full paper could not be read: OpenReview showed a bot check, which I did not try to pass. So the model, layer, contrast data and router inputs are unknown. Its random-routing control (routing hurts when it is wrong) is the control idea 1 would need. Its gain is in short-answer exact match over 8 structured domains, a setting far from long-tail author lists.

**FineSteer (2604.15488) [V].** FineSteer's MoSE is the nearest published form of idea 2. The weights are a softmax over similarities between the query state and K-means prototypes of per-query differences. A low-rank PCA residual is added, and an energy-ratio gate decides whether to steer at all. Unlike the advisor's proposal, the similarity is learned: W_Q and W_K are trained with MSE to reproduce each training query's own difference vector. It is therefore half kernel regression, half L2S. It beats ITI, CAST and TruthFlow on TruthfulQA generation (Llama-3-8B True 62.35 vs 54.77 for TruthFlow), but CAA and ACT are not in its tables and no factual QA beyond TruthfulQA was run.

**Prototype-based Dynamic Steering (2510.05498) [V].** PDS is the training-free version: K-means prototypes of CoT-minus-neutral differences, and an input vector made by summing the projections of the input's state onto each prototype. It is compared directly with the single mean vector (difference of means, DoM) and beats it by a few points on GSM8K and AQuA-RAT (for example GSM8K neutral 68 -> 74 with DoM -> 78 with PDS). The paper has internal inconsistencies in α and the layer (text vs Table 11) [V]. Its push is only at the first output token.

**L2S (2508.12815) [V].** L2S makes explicit the structure that idea 2 hides. The best per-input vector, the "P2S oracle", needs the input's own correct and incorrect completions, which are not available at test time. A small MLP learns to predict that oracle from the query's state. The paper's analysis of why one mean fails fits our case well: vectors within one behaviour are highly similar, vectors across behaviours are not, and on POPE the contrastive vectors "vary widely across hallucinated objects, so a single average rarely helps". Its gains over the mean vector are modest (POPE adversarial 76.36 -> 77.76). For us, L2S is the learned counterpart of idea 2 and the natural next step if a CPU check shows that the per-paper residual is predictable from the title state. The repository's Codex note of 2026-10-26 lists "a small conditional intervention" in the same spirit (docs/discussions/codex/design/2026-10-26_codex_three_research_directions.md) [R].

**SADI (2410.12299) [V].** SADI makes the vector from the input's own activation, A + δ(A ⊙ M), where the mask M keeps the top-K coordinates of the mean contrast. It is the only method here with a gain on open-generation factual QA (TriviaQA EM 41.6 -> 44.0 vs CAA 43.2, LLaMA2-7B-chat), on popular questions. The "dynamic" part is an element-wise amplification of what the input already holds, which matches the repository's reading that a push can at best amplify what the title state holds (where_and_how_to_push_2026-10-21.md) [R].

**Activation steering as memory (2610.14958) [V].** This is the nearest **negative** result for idea 2 applied to facts. Each item, facts included, is stored as its own activation shift with a key from the model's own whitened states, and retrieved by cosine similarity with a calibrated gate. The gate works: about 98% of unrelated replies are unchanged. But facts are used cleanly in at most 15% of replies, against 96-98% with the fact in context, and stronger pushes give repetition loops. The authors explain that in context, attention recomputes the effect for each new question, while a stored shift is one fixed average. Only what is shared across questions survives, which for a fact is "the answer word", so it appears as repetition. For us this means that even a perfect retrieval of the right paper's shift may not produce correct recall [I].

**GRACE (2211.11031) [V].** GRACE is a kNN codebook in activation space: key = layer state at the last prompt token, value = a trained replacement state, used when the nearest key lies within its radius ε. It is the mechanism of idea 2 with hard 1-NN routing, but it **inserts** facts (editing) rather than eliciting stored ones, and each value is trained on the gold answer. Its findings on generalisation are useful: middle layers generalise to paraphrases better than early or late layers, and a larger ε gives more generalisation but more interference.

**ELICIT (2410.09343) [V].** ELICIT is retrieval of stored activation vectors from a library by a trained relevance classifier, with "no steering" when nothing is relevant. It is idea 2 at the task level: the library entries are task vectors, not per-example contrast vectors. The paper does not state how the top-10 retrieved vectors are combined. It stays well below 16-shot ICL on Llama3 (43.5 vs 55.2), so retrieved vectors are a cheap and partial substitute for demonstrations.

---

## 5. Fit to our setting (research.md: compare setting before borrowing)

Our setting: Qwen3-32B (64 layers, d = 5,120, bf16); the open question "Who are the authors of <title>?"; the answer is a list of names (96 greedy tokens); metric M = true authors named (also Info, H, HR2 = (H+U)/(M+H+U)); labels from the model's own answers plus a 4-order multiple choice; long-tail papers (citation bins); one relation (authorship) as testbed for a general method.

| Method | Their model / data | Their label and contrast | Their metric and answer form | Main difference from ours | How to handle it |
|---|---|---|---|---|---|
| ACT | 7-8B Llama family; TruthfulQA, 817 questions | Truthful vs untruthful answers per question | True*Info by GPT judge; one sentence | Clusters are "kinds of hallucination" across many relations; we have one relation and one answer format | Cluster over failure kinds (missed vs made-up names) or over subjects; keep ACT's probe-weighted strength as an option, not the routing |
| IDEEA | 2-9B models; TruthfulQA and trait datasets | Concept preserved vs violated, last token, per head | True×Info, trait scores | Per head; we steer the residual stream | Run the clustering on our per-paper residual-stream differences per layer (CPU); per-head needs new states (GPU) |
| MoSV | unknown model; DefAn, 8 domains, n = 10,615 | Contrastive (details unknown) | Exact match, short answers | Domains are relations (8 structured domains); we have one relation, so clusters would be fields or bins | Check whether our differences cluster at all (section 7); expect a field split only if the clusters show it |
| FineSteer MoSE | 7-9B instruct models; TruthfulQA (408 train) | Preferred vs undesired response | GPT-judged True; BLEURT | Learned router trained on hundreds of queries; we have 3,446 build papers | Enough data for a small router; but the target δ_i is our C1 difference, which may hold no author content (section 6) |
| PDS | Llama-3-8B/70B; GSM8K etc. | CoT vs neutral prompt (no labels needed) | Accuracy, one answer | A label-free contrast; ours needs the true list | Its projection weighting is training-free and easy to try on the stored differences |
| L2S | 7B vision-language models | Input-specific contrastive completions (gold) | Safety scores, POPE accuracy | Same structure as ours: the oracle vector needs the answer | Train g(title state) -> d_i on build papers, test on held-out build papers first (needs the title states: GPU) |
| SADI | 7B models; TriviaQA (popular questions) | Correct vs incorrect output | EM, one short answer | One entity name vs a list of 3-30 names; popular vs long-tail | Report per citation bin; count names by match level |
| TruthFlow | 7-13B; TruthfulQA | Correct minus incorrect answer states | True×Info; transfer NQ/TriviaQA +1 | Trained on 408 pairs; ours 3,446 | Same as L2S |
| Steering as memory | Qwen3.5-2B/9B; 12 personal facts | State with vs without the fact in context | Judge: fact used cleanly | Its stored shift carries the fact itself; our neighbours' vectors carry other papers' facts | Treat as an upper-bound warning: even the right paper's shift may not give recall |
| GRACE | T5, BERT, GPT2-XL; zsRE | Gold edit | Edit success, retention | Editing (the gold is known); we elicit | Only its kNN-in-activation-space mechanics and the layer finding carry over |
| ELICIT | 3-8B; 20 classification/QA tasks | ICL prompts (task-level) | Accuracy | Library of tasks, not of facts | Its "no vector if nothing is relevant" threshold is a design option for idea 2 |

Which ideas exist, which would be new:

| | Exists | Would be new for us |
|---|---|---|
| Idea 1 | Cluster-then-route on contrastive differences: ACT (all clusters, probe-weighted), IDEEA (nearest cluster, training-free), MoSV (sparse learned router, factual QA), FineSteer (soft, learned) | Applying it to long-tail list recall; clusters found in the model's own subject state rather than by topic labels (research.md: the method must be general, so "cluster by field" is a testbed shortcut, "cluster by the subject's representation" is general) |
| Idea 2 | Learned similarity weighting over prototypes (FineSteer); projection weights over prototypes (PDS); kNN codebook for editing (GRACE); cosine-retrieved per-item shifts for memory (Jumle 2026, fails for facts); retrieved task vectors (ELICIT) | A training-free, kernel-weighted average over **individual** per-pair vectors with explicit normalised weights: not found in my searches (several searches; this is not proof that none exists). It is the k-nearest-neighbour or kernel-regression baseline of L2S |

---

## 6. The collapse question

**The question.** At layers 24+ the four aggregates of our per-paper C1 differences agree (mean, median and the wider-tau wmean at cosine 0.99-1.00; PCA 0.47-0.97; experiment_design.md step 4). If most per-paper differences point the same way, then any weighted average of them, idea 2's included, is close to the static mean, and idea 1's cluster means are close to it too.

**Why aggregate agreement alone does not settle it [I].** In 5,120 dimensions, the mean and the median of 3,446 vectors agree even when each single vector is far from the mean, because the off-mean parts cancel in any large average. What matters for idea 2 is how far the average of a few neighbours is from the mean, and whether the off-mean part is predictable from the routing key.

**Two numbers from our own files (computed now, CPU, read-only):**

1. *A small average already collapses at layers 24+ [V].* The first build's wmean (vectors/caa/2026-10-18_qwen3-32b_full_knr, tau 2, about 5.46 effective papers: the build papers with the largest margins) has cosine with the mean of all 3,446 build papers of:

   | Layer | 0 | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 | 40 | 48 | 56 | 63 |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
   | cos(wmean of ~5.5 papers, mean) | 0.38 | 0.31 | 0.13 | -0.01 | 0.12 | 0.52 | **0.96** | 0.95 | 0.94 | 0.89 | 0.95 | 0.94 | 0.94 |
   | cos(median, mean), same run | 0.11 | 0.12 | 0.38 | 0.35 | 0.43 | 0.91 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

   So a k-nearest-neighbour average with k around 5 would point within about 15-27 degrees of the static mean at layers 24+. At layers 0-16 a 5-paper average points almost anywhere. The wmean's papers were chosen by margin, not by similarity, so this is an analogue of idea 2, not a test of it.

   Its natural norm at layer 24 is 33.7, against 14.6 for the mean [V]. Small averages cancel less, so they are longer. Pushed "at their own natural norm", a dynamic vector would be pushed more than twice as hard, which is a push-size confound (section 8). Our design scales every vector to length 1 and pushes with multiples of the source mean's natural norm, which already removes this confound if kept.

2. *A single paper's difference is far from the mean [I, estimated from our files].* For the label-shuffled controls (random ±1 sign per paper, mean, real mean direction removed), the expected squared length is about (1/n) × the mean squared off-mean length of a single paper's difference. With n = 3,446 and the 10 shuffled vectors of full2_knr, the off-mean part of a typical difference at layer 24 has length about 17.7, against 14.6 for the mean. The share of a paper's energy that lies along the mean is then about 0.41, and the typical cosine with the mean about 0.64 (0.56-0.89 at layers 24-63; under 0.1 at layers 0-20). This is a rough estimate. It treats the along-mean part of every paper as equal to the mean, which underestimates it, so the true cosine is probably somewhat higher.

**What the two numbers together say [I].** At layer 24, each paper's difference has a real paper-specific part, about 60% of its energy, but that part averages away fast. Five papers already give cosine 0.96. Idea 2 at layers 24+ can therefore differ from CAA only if (a) k is very small (1-3 neighbours; then the vector is mostly one paper's noise), or (b) the off-mean part is **predictable** from the routing key, so that neighbours share it rather than cancel it. Point (b) is the one quantity to measure. Note also what the off-mean part can contain: the C1 contrast compares texts with identical options that differ only in the answer letter, so the authors' identity is meant to cancel by design (docs/discussions/method/where_and_how_to_push_2026-10-21.md) [R]. What is left is probably prompt- and confidence-specific variation, not author content.

**Which dynamic methods avoid the collapse:**

| Route | Why it may not collapse | Evidence |
|---|---|---|
| Routing at layers 0-20, where 5-paper averages and the median differ from the mean (cosine -0.01 to 0.52) | The differences are diverse there | [V] our numbers; but the mean itself is tiny there (natural norm 0.004-0.75 vs 14.6 at layer 24) and the pilot found "no stable signal at layer 16" (experiment_design.md step 4) [R]. The diversity may be noise |
| Clusters checked first, with a fixed rule (silhouette; cluster-mean cosine to the global mean under 0.9) | Idea 1 only makes sense if clusters exist | IDEEA and MoSV report multimodality on their data [V/A]; ours is unmeasured |
| Vectors that use the input's own state: SADI (A ⊙ M), PDS (projection of h), FineSteer/L2S (learned from h) | The vector changes with the input even if every stored difference is the same | [V] for the methods; for us the result would be amplifying the title state, not adding content |
| A different contrast: vectors from the model's own generation (state before a true name vs before a made-up name) | The contrast is about names, not answer letters | The repo's KEY idea (next_steps.md). E6 found the pre-name state does not beat the list-position baseline (AUC 0.685 vs 0.728) [R], so this route has its own doubt |
| Learned per-input generators (L2S, HyperSteer, TruthFlow) | They predict the per-input oracle, which keeps its paper-specific part | Gains over the mean are small in all three [V] |

---

## 7. A first CPU-only check (no GPU, no costs)

All on **build papers only**: tune and test stay untouched, so the check spends nothing. It needs `diffs_c1.pt` (2.26 GB). Whether to fetch it to the laptop (`scripts/offsite/fetch.py --runs ...`) or run on a cluster CPU node is the user's call. Paper metadata (title, field, bin, authors) is in `data/prepared/papers_9108.csv`.

| Step | What | Output | Decision it changes |
|---|---|---|---|
| A. Spread | Per layer: the distribution of cos(d_i, mean without i) over the 3,446 build papers, by group (known/notsure/recalled), citation bin and field | Histograms per layer; the share of energy along the mean | Replaces the estimate in section 6 with the exact numbers |
| B. Clusters (idea 1) | K-means on unit-length d_i per layer, k = 2-8; silhouette; each cluster mean's cosine with the global mean; cluster purity against field, bin, group | Per layer: k, silhouette, cluster-mean cosines, purity | If every cluster mean has cosine > 0.95 with the global mean at layers 24+, idea 1 equals CAA there |
| C. Neighbour prediction (idea 2) | Leave-one-out on build: for paper i, neighbours j by (1) a CPU title embedding (TF-IDF, or a small sentence-embedding model if the user installs one), (2) same field, (3) same bin; weights = softmax(similarity / temperature), the advisor's normalisation; v_i = sum_j w_ij d_j. Measure cos(v_i, mean) (collapse) and cos(v_i - mean, d_i - mean) (does the routed residual predict i's own residual?) against **shuffled neighbours** (random papers with the same weights) | Per layer and k (1, 3, 5, 10, 50): collapse cosine; residual-prediction cosine and R², real vs shuffled | If the residual prediction does not beat shuffled neighbours at any layer, routing carries no paper-specific information |
| D. Leak check | Repeat C excluding neighbours that share any author surname + initial with i; report how often top-k neighbours share an author | Share of neighbours with shared authors; C with and without them | If prediction holds only with shared-author neighbours, the routing is retrieving the answer, not a general signal |
| E. (optional) What the residual promotes | Project cluster means or residual principal components through the unembedding matrix (needs only lm_head, about 1.5 GB bf16 [I]) and list the top tokens | Top tokens per cluster | If they are common surnames of a field, a dynamic push mostly adds a name prior (section 8) |

Decision tree (before running):
- **Collapse and no prediction** (C: cosine to mean > 0.95 for k ≥ 5 at layers 24+, residual prediction ≈ shuffled): idea 2 at those layers is CAA again; do not spend GPU on it. Early-layer routing only if B shows clusters there.
- **Prediction beats shuffled, no leak** (D holds): there is a routable per-paper part. A learned predictor (L2S-style) from the model's own title state is the next design; it needs a GPU pass for the title states (a separate decision).
- **Prediction only through shared authors** (D fails): the signal is leakage; report it as a finding, not as a method.
- **Clusters exist and align with field** (B): idea 1 is testable, but "field" is testbed-specific; restate the clusters in terms of the subject's representation before calling it a method.

---

## 8. Risks, rival explanations and the controls a fair test needs

| Risk / rival explanation | Why it matters for us | Control |
|---|---|---|
| **Push size, not direction.** Small averages are longer (natural norm 33.7 vs 14.6 at layer 24 [V]); a dynamic vector at its own norm pushes harder | v3 found that random directions raise M about as much as the vectors at layers 20-28 [R]; a stronger push alone could look like a gain | Scale every dynamic vector to length 1 and push with the same multiples of the static mean's natural norm (already our design); 20 random directions of matched norm per setting, as in the CAA test |
| **Noise.** The tune gain of CAA (+4.2 per 100 known papers) did not replicate on test (+0.48, CI -0.58 to +1.52) [R, experiment_design.md] | More routing choices (k, temperature, layer, embedding) mean more forking paths | Choose on tune, test one setting once (the existing test rule); paired bootstrap; rank among controls |
| **Answer leakage through the routing key.** Neighbours with similar titles may share authors (same lab) | Then the routed vector could carry the answer | Split v3 keeps papers sharing an author key (surname + first initial + field) in one part [V, experiment_design.md step 3], which blocks exact key overlap between build and tune/test; a co-author in another field is not blocked [I]. Report rescues separately for papers whose neighbours share an author |
| **Name prior and lucky matches.** Neighbours from the same field share common surnames | 38 of the 49 test rescues were surname + initial (L4) matches [R, commit 65bea8b]; a field prior raises such matches by chance and may raise H (made-up but plausible names) | Count matches at L1-L2 separately; report H and HR2; shuffled routing **within the same field and bin** (keeps the prior, breaks the paper link) |
| **Shuffled routing** | Tests whether the routing (which neighbour) matters at all | Same weights, random neighbours; MoSV's random routing fell below baseline (17.4% vs 19.7%) [A] |
| **Fame / bin confound** | Routing by title similarity may route by popularity; popular papers are easier | Report per citation bin; shuffle within bin |
| **"The model just names more people"** | Longer lists catch more true names | Report names written, H, Info; rescues vs losses per paper (the evaluate stage's rescues.csv) |
| **Content cannot come from neighbours** | Paper X's vector holds X's authors at best; Z needs Z's authors | Expect at most an "extract now" switch; the steering-as-memory paper shows even the right fact's shift fails [V]; the test is M on known papers vs random directions |
| **Recalled papers lose names under any push** (layers 24+) [R] | A dynamic push is still a push | Gate (CAST-style) or report recalled papers separately |

---

## 9. References (links)

Read in this session (HTML or abstract page):
- ACT: Wang et al., "Adaptive Activation Steering", WWW 2025. https://arxiv.org/abs/2406.00034 [V]
- IDEEA: Wang, Li, Liao, Leng, 2026. https://arxiv.org/abs/2609.02089 [V]
- MoSV: Srinivas, Lee, Kolawole, "Mixture-of-Steering Vectors: Sparse Gating for Compositional Hallucination Mitigation", ICML 2026 Workshop on Mechanistic Interpretability. https://icml.cc/virtual/2026/79587 [A]
- FineSteer: Weng et al., ACL 2026. https://arxiv.org/abs/2604.15488 [V]
- Prototype-Based Dynamic Steering: Kayan & Zhang, 2025. https://arxiv.org/abs/2510.05498 [V]
- CAST: Lee et al., "Programming Refusal with Conditional Activation Steering", ICLR 2025. https://arxiv.org/abs/2409.05907 [V]
- SADI: Wang, Yang, Peng, "Semantics-Adaptive Activation Intervention for LLMs via Dynamic Steering Vectors". https://arxiv.org/abs/2410.12299 [V] (venue ICLR 2025 per repo notes [R])
- L2S: Parekh et al., "Learning to Steer: Input-dependent Steering for Multimodal LLMs", NeurIPS 2025. https://arxiv.org/abs/2508.12815 [V]
- TruthFlow: Wang, Cao, Cao, Chen, 2025. https://arxiv.org/abs/2502.04556 [V] (ICML 2025 per repo notes [R])
- HyperSteer: Sun et al., 2025. https://arxiv.org/abs/2506.03292 [V]
- ELICIT: Wang, Yan, Zhang, Lin, ICLR 2025. https://arxiv.org/abs/2410.09343 [V]
- GRACE: Hartvigsen et al., "Aging with GRACE", NeurIPS 2023. https://arxiv.org/abs/2211.11031 [V]
- What Survives When Activation Steering Is Used as Memory: Jumle, 2026. https://arxiv.org/abs/2610.14958 [V]
- In-context Vectors: Liu, Ye, Xing, Zou. https://arxiv.org/abs/2311.06668 [V] (ICML 2024 [U])
- Dynamic Activation Composition: Scalena, Sarti, Nissim, BlackboxNLP 2024. https://arxiv.org/abs/2406.17563 [V]
- Braun et al., "Understanding (Un)Reliability of Steering Vectors", ICLR 2025 workshop. https://arxiv.org/abs/2505.22637 [V]: directional agreement (the mean cosine of per-example differences with the steering vector) predicts steering success; Llama2-7B-Chat, 36 datasets; anti-steerable samples 3-50%. Thesis version: https://arxiv.org/abs/2602.17881 [A]
- Tan et al., "Analyzing the Generalization and Reliability of Steering Vectors" (NeurIPS 2024 per the NeurIPS listing [U]). https://arxiv.org/abs/2407.12404 [A]
- Dunefsky & Cohan, "One-shot Optimized Steering Vectors", COLM 2025. https://arxiv.org/abs/2502.18862 [A]: single-example vectors can transfer across inputs (refusal suppression 96.9% ASR)
- Disentangling Steering Vectors: Hiramatsu et al., 2026. https://arxiv.org/abs/2609.07037 [A]: an SAE on instance-level steering vectors; difference-of-means vectors mix concepts
- AdaSteer: Zhao et al. https://arxiv.org/abs/2504.09466 [A]
- Angular Steering: Vu & Nguyen, NeurIPS 2025. https://arxiv.org/abs/2510.26243 [A]
- CLAS: Hsu, Beaglehole, Radhakrishnan, Belkin, 2026. https://arxiv.org/abs/2604.24693 [A]
- DSAS: Ferrando, Suau, Gonzàlez, Rodriguez. https://arxiv.org/abs/2512.03661 [A]
- Where to Steer (W2S): Gadgil, Lin, Lee, EMNLP 2026. https://arxiv.org/abs/2604.03867 [A]
- Deployable Per-Instance Multi-Layer Steering: Nelwan & Wicaksono, 2026. https://arxiv.org/abs/2608.08829 [A]
- Steer Like the LLM (PSR): Heyman & Vandeputte, ICML 2026. https://arxiv.org/abs/2605.03907 [A]
- Steer2Adapt: Han et al., 2026. https://arxiv.org/abs/2602.07276 [A]
- Adaptive Task Vectors: Kang et al., 2025. https://arxiv.org/abs/2506.03426 [A]
- QRAE: Liao et al., AAAI 2026. https://ojs.aaai.org/index.php/AAAI/article/view/40468 [A]
- Fusion Steering: Chang & Yasin, 2025. https://arxiv.org/abs/2505.22572 [A]
- REMEDI: Hernandez, Li, Andreas, COLM 2024. https://arxiv.org/abs/2304.00740 [A]
- Linear relational embeddings: Hernandez et al. https://arxiv.org/abs/2308.09124 [A] (ICLR 2024 [U]). One affine map per relation applied to the subject's state is the "per relation" form of a dynamic vector, relevant to the general method.

Recalled or seen only in snippets, not read: REACT (EMNLP 2025, per-instance editing vectors with a classifier gate) [U]; SAKE (ACL 2025) [U]; MAT-Steer (2502.12446, token-level gating over attribute vectors) [U]; Task vectors, Hendel et al. 2023 (2310.15916) [U]; Function vectors, Todd et al., ICLR 2024 (2310.15213) [R].

Repository files used: CLAUDE.md, HANDOFF.md, docs/experiment_design.md (steps 3-7, Changes), docs/next_steps.md, .claude/rules/research.md, docs/discussions/iti/original_and_followups.md, docs/discussions/literature/README.md, docs/discussions/method/README.md and where_and_how_to_push_2026-10-21.md, docs/discussions/codex/design/2026-10-21_claude_method_direction.md, src/elm/stages/vectors/README.md, data/offsite.csv, and data/runs/vectors/caa/2026-10-18_qwen3-32b_full_knr and _full2_knr (vectors_*.pt, read only, for section 6).
