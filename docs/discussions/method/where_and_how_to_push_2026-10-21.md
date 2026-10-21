# Where to read, where to push, and steering that changes with the question (discussion, 2026-10-21)

Discussion between the user and the assistant, 2026-10-21 (session 55a6a79d, after the method proposal of
[method.md](method.md)). Everything here is proposed or raised, nothing decided. Two outside texts the user pasted
(origin not stated) are summarised and assessed; their named methods (SHIFT, SteerBoost, Spherical Steering,
HyperSteer, CAST) are not checked.

## 1. Pasted text 1: five "innovation directions" and four "gaps"

| Its proposal | Assessment against our data (assistant) |
|---|---|
| Contrast "correct long-tail recall" with "made up" states (RAG-guided positives) | Still an average over papers, so likely one shared direction again, as in v3 (inferred, not tested) |
| Gate: push only when the model hesitates (entropy, activation norm) | Decides when to push, not what; the push is still content-free. Could reduce the harm v3 found on the recalled group (they lose names under every push), not raise recall of known papers |
| Spherical rotation with adaptive strength | Changes how hard, not where; v3 swept 6 strengths, strength does not fix the direction |
| SAE feature subspace | Unknown whether usable SAEs exist for Qwen3-32B; training one is costly; does not say where content comes from |
| Gap 1: no single direction for long-tail facts; learn a query-conditioned steering function | Matches v3 (cosine 0.99-1.00 over 3,446 build papers at layers 24+; layer 24 2x rescues mostly shared with random directions) and Codex's recommendation. Can only amplify what the title state already holds |
| Gap 2: nearest-neighbour "retrieval in activation space" of past successful recalls | The neighbours are other papers' recalls, carrying other authors: wrong content or a shared direction again |
| Gap 3: cross-layer flow (neural ODE) | No evidence of a flow across layers (layers 24+ all one direction); most complex |
| Gap 4: uncertainty-aware steering | A gate again: when, not what |

## 2. Was v3's failure a matter of position? (raised by the user)

**Reading: not the position, the construction.** The C1 difference uses 4 texts (true list at A answered A; at A
answered B; at B answered B; at B answered A) and takes (1 - 2) + (3 - 4) at the answer letter. Texts 1 and 2 have
identical options and order; only the answer letter differs. So "who the authors are" cancels by design and only
"answered right vs wrong" is left. That is why every paper gives the same direction. Moving the read position
inside this contrast cannot help; another contrast is needed.

**Pushing: a real gap.** v3 pushed at the last prompt token and every generated token (p1_and_generated), never at
the title tokens. Ferrando et al. 2025: the "do I know this entity" signal sits at the entity's last token and gates
the attribute-reading heads. Farahani et al. 2026: memory recall could be restored only at the object token. A
shared vector cannot carry authors, but it might act as a switch ("extract now") whose content comes from the title
itself; at the answer positions the title has already been read.

**Discriminating test (proposed).** Read at the title's last token, contrast known papers with unknown papers (the
Ferrando contrast, not v3's right-vs-wrong), push only at the title tokens. More true authors on known papers than
random directions give -> the position was the problem. No change -> position is not the cause; see section 4.

## 3. Reading every token (raised by the user)

Read every token of the prompt (question + title, up to the answer start), not the generated tokens yet. One
forward pass gives every token at every layer, so compute is cheap; storage is the limit.

| What is stored | Per paper | 3,000 papers |
|---|---|---|
| ~25 prompt tokens x 64 layers x 5,120 values, bf16 | ~16 MB | ~49 GB (cluster home: 75 GB) |
| 6 role positions x 64 layers | ~3.9 MB | ~12 GB |
| Running known and unknown means per position and layer | - | tens of MB |

Plan: (1) one pass that keeps only running sums per role position and layer, giving a position x layer map of how
far known and unknown separate; (2) store per-paper states only at the best few positions, build the vectors there,
push there. Positions are aligned by role (first title word, last title word, closing quote, question mark, answer
start), since titles differ in length.

Constraint: split v3 has no unknown papers in build (unknown is 50% tune, 50% test). Options: contrast groups that
are in build (known vs notsure, or high vs low margin_all known), a new split taking some tune unknowns out (needs
the user), or accept that tune is used and keep test clean.

## 4. A rival explanation: the knowledge may be stored one way (proposed, assistant)

Most text mentioning a paper is a reference: "Halpern, J. Y., & Fagin, R. (1991). Two views of belief...", authors
first. A paper cited 100 times gives about 100 "author -> title" examples and at most one "title -> author" (its
own first page, if crawled). The open question asks title -> author, the reverse (the reversal curse, Berglund et al.
2023, recalled, not checked). This would explain all three observations: the multiple choice works (the names are
shown, so the model can check the stored direction), the open question fails, and no push helps (a vector cannot
turn a one-way association around).

Test (proposed): on known papers, give authors and year and let the model complete the title, against the open
question. Forward far better than backward -> one-way storage; both equally poor -> the hypothesis is wrong.
Method if it holds (outside steering, close to the teammate's generate-then-select; the user decides): build a
candidate pool from names the model wrote for papers of the same field, score each by p(title | "Name (year).")
minus the title's prior, output those above a threshold.

## 5. Pasted text 2: "energy-field steering" (query-conditioned, Riemannian)

Its proposal: learn a small energy E(q, h) that is high when the state heads toward fabrication; push along
v(q, h) = -grad_h E, optionally a natural gradient with the Fisher metric G(h) (the step that lowers E most for a
given change of the output distribution); train E with BiPO/DPO pairs (y+ = correct recall, y- = fabricated);
feedback control or model-predictive control across layers; a gate g(q, h) times the push v(q, h). It states the
hard limit itself (data processing inequality): if the state holds no information about the true fact, no function
of the state can create it.

| Point | Assessment (assistant) |
|---|---|
| A fixed vector changes behaviour, not fact identity; the data processing limit | Agreed; matches v3 |
| Energy gradient as the method | With a low-rank E (rank r), grad_h E always lies in the r directions of E's matrix with state-dependent weights: the same family as option 2 (v = A sigma(B h), LoReFT, hypernetworks) with A tied to B. A re-parameterisation, not a new capability |
| Train E so that E(h+) < E(h-) | Following a classifier's gradient is how adversarial examples are made: the state can be made to look like true recall without the name changing. The loss must go through the model (the push must raise p(true list)), i.e. BiPO, which is option 2 again |
| Natural gradient with Fisher G(h) | A principled strength (v3's 16x broke generation), but G is 5,120 x 5,120 per token through ~40 layers on a 32B model: only approximations are feasible, which weakens the theory |
| Model-predictive control | Several extra forward passes per token on 32B; refines how to push, not what |
| Training data y+ | Rare: 42 of 566 known tune papers name a true author greedily (A100 run); usable sources are the build gold lists (teacher forcing, as BiPO) and the 259 mixed build answers; sampling was set aside on 2026-10-08 |
| Its controls (unknown papers should not gain; shuffle title and state; a same-size module that sees only the title text; a second relation) | Good; keep |

## 6. The question that decides the family (proposed)

Does the title state of a known paper hold the author at all? Test on build known papers: read the title's last
token; train a small probe (linear and a small MLP) to predict the first author's surname as a vector in the
model's own unembedding space; on held-out papers, rank the true surname among the surnames of the 19 other teams
used in the gap step (chance 5%).

| Outcome | Meaning | Next |
|---|---|---|
| Clearly above 5% on held-out papers | The author is in the state, just not along one shared direction | Question-conditioned pushes are possible; start with the simplest (option 2); energy or natural-gradient forms only if they beat it |
| Near 5%, linear and MLP alike | By the data processing limit, no push computed from the state can recover it | The one-way storage route (section 4) |
