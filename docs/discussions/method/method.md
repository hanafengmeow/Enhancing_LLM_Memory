# Recognition-to-recall self-distillation: a method proposal

**Status:** Proposed (assistant, 2026-10-21), not decided. Nothing coded, nothing run. It builds on the record of
the day's discussion ([record_2026-10-21.md](record_2026-10-21.md)) and the checked literature
([literature_check_2026-10-21.md](literature_check_2026-10-21.md)). v3 (CAA and its analyses) appears here only as
motivation and as a baseline.

## 1. The problem

A model can **recognise** many long-tail facts it cannot **recall**. On our testbed (Qwen3-32B, the Dreaming Up
Authors papers): 5,680 of 9,108 papers are "known", i.e. the model picks the true author list among four real teams
in at least 3 of 4 orders, yet writes almost no true author in the open question. Of the 566 known tune papers, 42
(7.4%) get at least one true author named with greedy decoding, 0.078 true authors per paper (A100 run, session
c133bf88). Citation count stands in for how often the fact was in the training data; the gap is largest in the
low and middle bins.

Example: for "Two Views of Belief" (authors Halpern and Fagin) the model answers "Gregory Provan", a plausible
researcher of the field who did not write it, although it picks the true list in the multiple choice.

The question is general: **how can a model turn facts it can verify into facts it can say, without being given the
answers?** Authorship is one testbed; any relation where verification beats generation is in scope.

## 2. The idea in one sentence

Use the model's own recognition as the teacher: sample answers, score each stated fact with the frozen model's
contrastive verification, and distill the preference into a tiny **input-conditioned** edit of the question's
representation, so that plain greedy decoding states what the model can verify.

What v3 taught us, and why this is different (fact, v3 runs): a vector read from the recognition contrast (CAA) is
the same direction for every paper at layers 24+ (cosine 0.99-1.00 across 3,446 build papers), and pushing it gives
a small gain that random directions mostly share (layer 24, 2x: 15 papers rescued, 10 of them also by a control).
A constant direction can change a policy (how willing the model is to commit) but cannot carry which names belong
to which paper. The method therefore (a) takes its training signal from verification of the model's own
candidates, per question, and (b) trains an edit whose output depends on the question's hidden state.

## 3. The method

Notation: q = a question (the open authorship prompt); y = an answer; a = one fact stated in y (one name; for
another relation, one value). pi = the frozen model; phi = the trained edit.

### 3.1 Verifier (no gold)
V(q, a) asks the frozen model (edit off) to pick a among K = 4 options: "Which of these researchers is an author
of '<title>'?", with 3 distractors drawn from names the model itself wrote for **other** build papers of the same
field and citation bin. v(a) = P(letter of a), normalised over the 4 letters and averaged over the 4 cyclic orders;
chance is 0.25.
- Why contrastive and not "Is X an author? yes/no" (P(True), Kadavath et al. 2022): our known group is defined by a
  contrast among plausible options, so this is the ability we know survives in the tail; and distractors from the
  same field cancel "X is a real researcher of this field", the confound behind real-but-misattributed names.
- Gives up: 4 forward passes per name; a distractor can by chance be a true co-author of q (rare; measured at
  evaluation, where gold is allowed).

### 3.2 Reward (shaped for recall, not for precision)
R(y) = sum over the facts a in y of (v(a) - tau), with tau between 0.25 and 1 (e.g. 0.5), chosen on tune.
- A fact the model verifies above tau adds reward; one below tau costs reward; saying nothing scores 0.
- Example (illustration, invented numbers): y1 = "Joseph Halpern; Gregory Provan" with v = 0.71, 0.22 gives
  R = 0.21 - 0.28 = -0.07; y2 = "Joseph Halpern; Ronald Fagin" with v = 0.71, 0.64 gives R = 0.35. y2 is preferred:
  more verified names, fewer unverified ones.
- Why a sum and not a mean: a mean rewards writing one safe name and stopping (precision); the sum rewards each
  additional verified fact (recall). Prior self-reward for factuality optimises the error rate (section 6), which
  can be lowered by saying less.

### 3.3 The trained edit
A low-rank representation edit (LoReFT, Wu et al. 2024): h <- h + R^T (W h + b - R h), rank r = 4, applied to the
hidden states of the **title tokens** in a small band of middle layers; the model's weights stay frozen. About 41k
parameters per layer at hidden size 5,120.
- Why the title tokens: the "do I know this entity" signal sits at the entity's last token and gates the heads that
  read attributes (Ferrando et al. 2025); recall can be moved only at the entity or object token (Farahani et al.
  2026). v3 pushed at the last prompt token and the generated tokens.
- Why input-conditioned: W h depends on what the model has read about this paper, so the edit can strengthen a
  paper-specific association instead of adding the same shift everywhere.
- Ablation built in: W = 0 leaves R^T b, a constant vector at the same positions, i.e. a trained steering vector.
  If the constant version does as well, the gain is a policy, not content (that is a finding either way).

### 3.4 Training: iterative self-distillation
Training questions: the build papers, kept only when some sample has R > 0 (the verifier decides; no gold, no
group labels). Gekhman et al. 2024 and Ghosal et al. 2024: train on facts the model sometimes gets, never on ones it
never gets, which teach it to ignore the subject.

For rounds t = 1, 2, 3:
1. Sample N = 8 answers per question from pi with the current edit (temperature 0.7, top-p 0.8, Qwen's
   non-thinking default), plus the greedy answer.
2. Score every answer with R (the verifier never has the edit on).
3. Pair y+ = the answer with the highest R (only if R > 0) against y- = the greedy answer, or the lowest R if the
   greedy answer is y+.
4. Update phi only, with the BiPO / DPO loss (beta = 0.1, as in BiPO) on the pairs.

Why pairs and not GRPO first: pairs are stable, cheap, and are the BiPO the proposal promised (3.4.4). GRPO
(Beyond Reasoning; Sinii et al. 2025 for bias-only RL) is the variant to try if pairs work.

### 3.5 Inference
Greedy decoding with the edit on. No sampling and no verifier at inference: the cost is that of a normal answer.
This separates the method from selecting among samples at inference (best-of-N, generate-then-select).

## 4. Why it could work, and how it could fail

| For | Against |
|---|---|
| The gap exists at the list level by construction: 5,680 known papers | Inside-Out on Qwen3-32B: the author relation has the smallest hidden gap, +5% |
| Beyond Reasoning: 83% of the RL gain comes from items never right in 128 samples, i.e. training teaches use of stored knowledge | The same paper: no gain on SimpleQA, base about 5%; our greedy base is 7.4% of known tune papers |
| Gekhman 2024: MaybeKnown items teach best | Name-level verification is unmeasured; the verifier may score familiarity, not this paper |
| Sinii et al. 2025: a per-layer bias trained by RL matches full RL (math) | v3: a recognition-derived signal can be content-free |

Failure modes and the guard in the design:

| If | It shows as | Guard |
|---|---|---|
| The verifier rewards famous field names | v rises, M flat, H up | distractors from the same field; M and H judged with gold only at evaluation; shuffled-reward control |
| The edit learns "say fewer names" | M down, H down | reward is a sum; pairs need R(y+) > 0 |
| Nothing recallable is reachable by sampling | few training questions survive the R > 0 filter | the premise check (section 5) stops before training |
| The edit memorises build papers | gain on build, none on tune | build, tune and test share no paper or author key (split v3) |
| Gains are a policy, not content | the constant-vector ablation matches the edit | reported as the finding; the content claim is dropped |

## 5. The one premise, checked before any training

The method needs a **name-level generation-verification gap**: the verifier must score true names above the
model's own made-up ones, and samples must sometimes contain a true name. One check, using gold only to read the
result:
1. Score with V the names already written in Step 1 by the A100 filter run (no generation): written true names,
   written made-up names (split into real researchers of the field and others, from data/prepared/coauthors.jsonl),
   and true authors the model did not write.
2. One sampling job: 8 answers per known build paper; how often does the answer with the highest R have more true
   names than the greedy one?

Go if true names separate from made-up real researchers better than a surname-frequency baseline does, and the
top-R sample beats greedy on M. Otherwise the method has nothing to distill on this relation: stop and choose
another relation (section 7) before spending on training.

## 6. Related work and what would be new

| Work | What it does | Difference |
|---|---|---|
| Tian et al. 2023, FactTune (ICLR 2024, arXiv 2311.08401) | ranks a model's long-form answers by its own confidence, DPO | goal: fewer false claims (error rate); ours: more true tail facts; consistency-based confidence is low exactly on tail facts (inferred) |
| Zhang et al. 2024, Self-Alignment for Factuality (ACL 2024, arXiv 2402.09267) | the model judges its own answers (P(True)-style), DPO | same goal as FactTune; non-contrastive judge; whole-model tuning |
| Li et al. 2023, generator-validator consistency (ICLR 2024, arXiv 2310.01846) | fine-tunes on the model's own consistent generator/validator pairs | general consistency, not long-tail recall; no frequency analysis |
| Song et al. 2024, Mind the Gap (ICLR 2025, arXiv 2412.02674) | self-improvement is governed by the generation-verification gap | the theory our premise (section 5) tests on tail facts |
| Inside-Out (Gekhman et al. 2025) | a probe selects among 1,000 samples | selects at inference, trains nothing; +2.5 points |
| Beyond Reasoning (Yang et al. 2026) | GRPO with a gold judge | gold reward; whole model |
| BiPO (Cao et al. 2024), LoReFT (Wu et al. 2024) | a vector or low-rank edit trained on given preferences or labels | gold supervision; not recall |

The four first rows were found on 2026-10-21 (abstracts read; full texts not yet). The combination is not new by
itself (Codex said the same). The contribution has to be a result: **on held-out long-tail facts, a gold-free
contrastive self-verification signal, distilled into a tiny edit at the question's tokens, makes greedy generation
state more true facts without more invented ones, beyond best-of-N with the same verifier, and where a P(True)
self-reward does not.** Plus the diagnosis from v3: directions read from recognition contrasts are content-free.

## 7. How the paper would test it

Primary metric: M, true authors named in the free answer (metric panel, src/elm/authorship/metrics/README.md), on
the known test papers, once, after every choice is made on tune. Also H, names written, strict M (L1-L3), losses
on the recalled group, and M by citation bin.

| Comparison | The question it answers |
|---|---|
| Greedy; thinking on (sampled, pass@k) | how far the plain model and its own reasoning go |
| CAA layer 24, 2x (v3) | does the method beat the best shared recognition direction |
| Best-of-8 with the same verifier at inference | is the gain internalised, or only search |
| Same training, shuffled reward | is it the verifier's information or just training |
| Same training, P(True) yes/no verifier | does the contrastive verifier matter (the novelty claim) |
| Constant vector (W = 0); the edit at answer positions | is the gain content or policy; does the site matter |
| Same training, gold reward | the ceiling of the scheme on this relation |
| A second relation: the publication year of the same papers (single value) or EntityQuestions on Qwen3-32B | is it general; the year needs only the parser changed |

## 8. Decisions for the user
1. Sampling at training time. On 2026-10-08 the user set multiple sampling aside (it was the teammate's
   generate-then-select). Here samples are used only to train; inference stays one greedy answer. Allowed or not?
2. The trained object: the LoReFT edit at the title tokens (recommended; the constant vector is its ablation), or a
   per-layer vector as the main object (closer to the steering story, weaker by Codex's argument), or LoRA
   (strongest, least distinct from self-training).
3. The second relation: the year of the same papers (cheap, same pipeline) or EntityQuestions (comparable with
   Inside-Out's published Qwen3-32B gaps).
