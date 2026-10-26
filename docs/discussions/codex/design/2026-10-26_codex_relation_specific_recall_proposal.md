# Proposal: relation-specific correction for frozen-model long-tail recall

Author: Codex. Date: 2026-10-26. Status: exploratory proposal; not implemented, not run, and not established as novel. Working title only, not a claimed new algorithm name.

Companion: [three research directions and verified repository evidence](2026-10-26_codex_three_research_directions.md). Evidence snapshot: `origin/main` at `16f7223`. This document owns the detailed new-method design; the companion owns the current CAA results and open-answer baseline plan. Both are written at the user's request, entirely inside the Codex discussion folder.

## 1. Aim and central idea

Improve correct long-tail factual content in free output, without changing the base model's weights. The method receives a question, not its answer. It may perform additional forward/backward computation, edit candidate answer tokens, or apply an activation intervention. Small supervised interventions are valid baselines or extensions. They are not base-weight retraining.

The proposed mechanism is **relation-specific correction**: evaluate whether a candidate answer is especially compatible with this subject and relation, rather than merely plausible for the general topic, then turn that computable score into a question-dependent correction. The score may use reverse sequence likelihood or the model's own recognition. The optimizer and the source of factual evidence are separate choices.

The motivating observation is that many wrong author outputs are real, related researchers. That suggests a possible entity-to-subject binding error, not just malformed-name generation. It does not establish how often this happens, where the information is stored, or whether a verifier can recover it. The existing CAA and E6 results motivate the proposal but do not prove its mechanism.

First implementation: a gold-free, deterministic answer-search prototype, with both raw and relation-contrast scores. A hidden-state feedback version and a cheap QK approximation are explicit branches. Do not add an activation edit merely to rename a successful search algorithm “steering.”

## 2. Problem, allowed information, and hypotheses

Let `x = (s, r)` denote a subject and requested relation, `a` an answer string, and `p_0(a|x)` the frozen model's ordinary autoregressive distribution. Answers can be one token, a multi-token entity, or a set represented as text. The main endpoint is correctness of complete free output, not an answer-prefix score or a closed candidate ranking.

At deployment, the core method sees `x`, its own generated candidates, frozen model internals, relation templates, and a declared pool of reference **subject strings only**. The pool is fixed independently of evaluation answers. It contains no attached answers, coauthor graph, external entity lookup, or retrieved evidence. This is answer-free auxiliary calibration data, not “no auxiliary data.” A no-pool variant using content-free templates or generated perturbations must be reported separately because it changes the controls.

Gold answers may be used for benchmark construction, development selection, evaluator-side diagnostics, and explicitly supervised CAA/ITI/BiPO/controller training. The search code and its stopping rule must not read held-out gold, recognition group labels, or an oracle candidate inclusion flag. Random sampling is not required by the core proposal; deterministic branching still incurs extra inference and must be counted.

| Hypothesis | What would support it | What would weaken it without proving knowledge absent |
|---|---|---|
| H1: an alternative score contains useful factual information | It distinguishes correct from hard, real-but-wrong candidates or adds value beyond forward likelihood. | No useful discrimination or complementarity on a sufficiently varied panel. |
| H2: subject contrast improves specificity | It improves complete-answer selection/correction beyond the raw score and shuffled subject controls. | It mainly suppresses broadly related true answers or follows reference-set noise. |
| H3: the signal can construct answers | Gold-free edits discover correct answers absent from the initial generated pool. | An oracle ranking gain never becomes a search gain. |
| H4: correction transfers to generation or amortization | A feedback edit or learned controller improves unrestricted output at matched compute/supervision. | Only the fixed diagnostic candidate list improves. |

These hypotheses are separable. H1 may hold without H3; reverse and recognition scores may help different items. A failed probe, a failed template, or a failed optimizer does not rule out all recall methods. Exploratory experiments report distributions and examples rather than demanding several arbitrary thresholds before any method is attempted.

## 3. Two computable evidence sources

### 3.1 Reverse-relation evidence

Use a relation-specific template `T_r(a)` with a candidate answer in the conditioning slot and the known subject as the scored continuation:

`C_rev(s,r,a) = sum_t log p_theta(s_t | T_r(a), s_<t)`.

For authorship, a candidate researcher or list conditions the likelihood of the given title. For another relation, the template expresses that inverse association in natural language. The subject is available in the question, so its tokens can be teacher-forced without revealing the unknown answer. Compute the loss only on the subject continuation; do not accidentally score the candidate tokens as if they were the target evidence.

An initial completion template could be `Bibliographic record\nAuthors: {a}\nTitle:` followed by the scored title. A distinct inverse-question template could ask `Name a work by {a}.` and score that same title as its answer. Neither template may repeat the title in its conditioning text: doing so creates a copying shortcut. For person-to-birthplace, an inverse template such as `A person born in {a} is` scores the known person's name; its many valid completions expose the inverse ambiguity rather than hiding it. These are candidate templates, not measured best prompts.

Bayes' rule would give `p(a|s,r) proportional to p(s|a,r) p(a|r)` if these probabilities came from one consistent joint model. Separately prompted LM conditionals need not be consistent, and a multiple-author work can make either direction ambiguous. Therefore reverse likelihood is a proposed compatibility score, not an exact posterior or proof of one-way storage. Training-text order is a hypothesis, not a known fact about this model's corpus.

Compare a natural inverse-question template and a document-style completion template to separate relation direction from formatting. Do not assume “surname first” is always the remembered representation. Raw sequence likelihood is the probabilistic version; per-token averaging is a useful length-normalized scoring variant, not the same likelihood. Report both where different subject lengths matter, and compare full entities rather than mixing whole teams with first-token scores.

### 3.2 Recognition evidence

Let a frozen, fixed-format judgment prompt ask whether `(s,r,a)` is correct. One possible score is the log odds of its positive versus negative verdict, `C_rec = log p_theta(yes|s,r,a) - log p_theta(no|s,r,a)`, with each verdict scored as its actual token sequence. Counterbalance verdict labels/templates on development data to detect answer-token bias. The value is a model judgment, not calibrated truth probability.

A multiple-choice recognition score is an alternative, but it depends on distractors and their ordering. For search, any distractors must be generated or drawn from an answer-free source declared in the method; the evaluator's gold-plus-wrong list is diagnostic only. Use the same frozen score definition when comparing search and steering so their gains do not silently come from different verifiers.

Recognition may supply useful evidence even when reverse likelihood does not, and vice versa. Measure their paired errors on the same full-answer candidates. A scorer need not beat forward likelihood in every aggregate ranking to provide complementary corrections on some items.

## 4. The proposed specificity signal

Choose `K` reference subjects `b_k` of the same relation, matched as far as possible on topic, format, and length without reading their answers. Let nonnegative weights `w_k` sum to one, and keep references and weights fixed throughout each query's search:

`R_gamma(s,r,a) = C(s,r,a) - gamma * sum_k w_k C(b_k,r,a)`.

Here `C` is either source from section 3; `gamma = 0` is the essential raw-score ablation. The references are comparison contexts, not certified negative facts. The same researcher can correctly author several compared papers. Development audits should report such collisions; held-out runtime must not consult gold to remove them. Random same-relation references and semantically close references are separate choices with different risks.

The mathematical motivation is an explicit approximation. If `C(s,r,a) = B_r(a) + E(s,r,a) + epsilon(s,r,a)`, where `B_r(a)` is a candidate-specific term shared across subjects, then at `gamma = 1`:

`R_1 = E(s,r,a) - sum_k w_k E(b_k,r,a) + epsilon(s,r,a) - sum_k w_k epsilon(b_k,r,a)`.

The shared term cancels algebraically under that additive assumption. This does not identify the remaining term as truth: useful common evidence can also be subtracted, references can be genuine matches, and noise can increase. With `gamma < 1`, some shared preference remains. The ablation asks whether this trade-off helps recall, not whether subtraction universally “removes the prior.”

For raw reverse log likelihood, `gamma = 1` is a log ratio against the weighted geometric mean of reference-subject likelihoods. It is not automatically pointwise mutual information. The target/reference continuations differ, and token-length normalization changes the probabilistic interpretation. A content-free subject score that is independent of `a` cannot change candidate rankings within one query, although it may help describe baseline difficulty.

A concrete, hypothetical example: the subject is the conversation's paper title “Two Views of Belief,” and the model starts with a plausible but wrong researcher. We test whether a candidate explains this particular title better than matched titles, not merely whether it sounds like a researcher. No scores or successful recovery of a named author are asserted by this example. The evaluator can know the answer; the optimizer cannot.

For a purely illustrative recognition-score calculation, suppose candidate A has target score 2.0 and reference mean 1.8, while candidate B has target score 1.7 and reference mean 0.3. Raw scoring prefers A; at `gamma=1`, their contrast scores are 0.2 and 1.4, so contrast prefers B. This demonstrates the intended change in ranking, not that B is true. If B merely makes the reference questions especially implausible, this can be a harmful flip, which is why both score components and evaluator-side correctness are retained.

## 5. From a score to a distribution: what the mathematics guarantees

For a finite permitted answer space (or a bounded score with a finite normalizer), consider the regularized objective over distributions `q`:

For this derivation, define termination and use a normalized reference distribution on the declared complete-answer space. If the implementation instead scores a subset of ordinary LM continuations, include its validity/length mask in the normalizer and future-value expectations; do not silently equate a restricted search distribution with the unrestricted LM.

`max_q E_q[R(x,a)] - (1/beta) KL(q(a)||p_0(a|x))`, with `beta > 0`.

A Lagrange multiplier for `sum_a q(a)=1` gives `R - (log q - log p_0 + 1)/beta - lambda = 0`. Therefore the optimizer is:

`q_beta(a|x) = p_0(a|x) exp(beta R(x,a)) / Z_beta(x)`.

This is an exact optimization identity for the chosen score and reference distribution. It does not prove `R` is factual, that the LM has the answer, or that greedy decoding finds the mode. It is an energy-tilted distribution; when `R` is a prompted reverse score, it should not be advertised as exact Bayesian recovery. Multiplying a forward conditional by a reverse conditional can reuse evidence rather than implement Bayes' rule.

The reference distribution discourages implausible strings, but does not make verifier hacking impossible. A sufficiently strong or erroneous score can still overwhelm it. Conversely, a strong forward-likelihood penalty can suppress exactly the rare correct answers we want. Compare a modest likelihood regularizer, a weaker one, and score-only search under the same syntax/budget constraints; report the resulting factuality/fluency trade-off.

### 5.1 Why a complete-answer verifier is not yet a token guide

For prefix `z`, define `V(z) = E_{a_suffix ~ p_0(.|x,z)}[exp(beta R(x,z+a_suffix))]`. Marginalizing the tilted distribution gives:

`q_beta(v|x,z) = p_0(v|x,z) V(zv) / V(z)`.

Thus correct token guidance needs the expected score of future completions, not simply a verdict on the unfinished string. A greedy completion is one biased deterministic approximation to that future value; a learned prefix predictor is another. Neither is exact, and a full-answer classifier cannot be substituted without explanation. This is the relevant connection to FUDGE-style future discrimination, not a newly discovered identity.

## 6. Implementation A: deterministic discrete answer correction

For a discrete candidate `a = (a_1,...,a_m)`, define the exact selection score `F_x(a) = R_gamma(x,a) + lambda log p_0(a|x)`. In the first implementation, use the gradient of `R_gamma` for proposals and evaluate the entire `F_x` on each discrete proposal. Freeze model parameters, expose gradients only for answer-slot input embeddings, and recompute the known-subject or verdict continuation. No soft embedding is permitted in the final reported answer.

At slot `j`, let `g_j = grad_{e_{a_j}} R_gamma(x,a)`. A vocabulary substitution has the first-order proposal score `Delta_hat(j,v) = g_j^T(e_v - e_{a_j})`. All vocabulary proposals at one slot can be ranked with one embedding-matrix product. If the continuous-input version of `R_gamma` has an `L`-Lipschitz gradient along that embedding segment, its Taylor remainder is bounded by `(L/2)||e_v-e_{a_j}||^2`; neither a small bound nor local linearity is guaranteed for distant token replacements. This approximation applies to the fixed-target compatibility score, not automatically to every part of `F_x`.

There is a subtle distinction for the forward likelihood regularizer: replacing an answer token changes both a conditioning embedding and the identity of a scored target token. Differentiating only the teacher-forced input embeddings omits that direct target change. Do not call it the full first-order change of `log p_0(a|x)`. An advanced proposal rule can add the explicit local token-likelihood change or use a documented target relaxation; the initial algorithm avoids this issue by computing the forward term exactly only when rescoring discrete proposals. A good gradient proposal can still lose under the full score.

```text
Input: question x; frozen model; fixed templates/reference subjects; declared compute budget.
Create initial pool A0 from greedy output and, optionally, deterministic beam alternatives.
Keep the initial baseline answer in the pool throughout the search.
For each search round and retained candidate:
    compute exact F and gradients of R at answer-token slots;
    propose top gradient substitutions within permitted token syntax;
    include a budgeted set of insertion/deletion or suffix-regeneration proposals;
    retokenize each proposed string and score its complete discrete form;
deduplicate, retain a bounded beam by F, and log all proposals and selection decisions.
Stop at the declared budget or when no allowed proposal improves F.
Return the best scored legal candidate, without evaluator labels or an oracle stopping rule.
```

The initial pool, slot count, beam width, proposal count, reference count, iteration limit, and any improvement tolerance are development choices, not known optimal values. Start small enough to inspect whole traces; show compute/quality curves rather than fixing an arbitrary scientific success threshold. Termination at local score stagnation means only failure of the current neighborhood, not exhaustive search.

Substitution alone cannot change token count and may trap the method in the wrong entity. Explicitly test a bounded insertion/deletion neighborhood or regenerate a suffix after an edited prefix. A generic “short entity string” format is allowed; an oracle dictionary of valid test authors is not. Syntax validity cannot certify that a generated person exists. Discrete rescoring must include all tokens after retokenization, with verified answer-slot and target-span alignment.

This is closed-book inference with internal search, not single-pass recall. It does not require random text sampling, but its deterministic alternatives must not be hidden in the compute accounting. Compare the same scorer with ordinary beam/proposal expansion at matched model work. If that performs equally well, the gradient optimizer is not the contribution.

The first experiment should run both evaluator-side candidate diagnostics and a small end-to-end search. In diagnostics, gold can be inserted to measure score quality; in the search branch it must never be inserted. Report initial-pool coverage, explored-pool coverage, selected accuracy, and newly found correct answers absent from the initial pool. Coverage and selection are different bottlenecks.

## 7. Implementation B: recognition-guided readout or hidden-state feedback

### 7.1 QK readout is a hypothesis-driven low-cost approximation

For a simplified compatibility `C = q^T W_K x_a` with fixed query `q` and linear key mapping, `grad_{x_a} C = W_K^T q`. If a candidate state can additionally be replaced by its token embedding, a vocabulary score is `s(v) = q^T W_K e_v`. One can test `logit'_v = logit_v + beta s(v)` after an explicitly defined scaling. This is an approximation to a compatibility derivative, not automatically to log factual probability.

Real Qwen attention includes contextual states, normalization, position-dependent rotations, and grouped-query/key structure. The selected query can itself depend on the candidate. In that case `grad_x(q(x)^T k(x)) = J_q(x)^T k(x) + J_k(x)^T q(x)`. Omitting either term needs evidence. A large attention weight on a name does not establish that its key is its static embedding or that the open-question query carries the same discrimination.

Test two transfers separately on development items: contextual candidate keys to static/template keys, and multiple-choice queries to open-question queries. Compare full candidate rankings and then full-answer generation, not only query cosine or attention locations. Select heads without held-out gold; compare random heads and shuffled question/query assignments. Multi-token entities and common first tokens need entity-level measurements. If the shortcut fails, a full contextual verifier may still work, but there is no guaranteed fallback quality.

### 7.2 A mathematically explicit activation-feedback version

Let `u` be an intervention at a declared causal site. Freeze an answer pool `A` and its gold-free scores during one update, and define `L_u(a)=log p_u(a|x)`, `pi_u(a)=softmax_{a in A} L_u(a)`, and `J_A(u)=sum_a pi_u(a) R(x,a)`. Then:

`grad_u J_A = sum_a pi_u(a) [R(x,a)-E_pi R] grad_u L_u(a)`.

This follows directly from the softmax derivative. It is a finite-candidate expected-reward gradient with a baseline; it is not a new policy-gradient theorem. A sufficiently small step `eta g` gives `J_A(eta g)=J_A(0)+eta ||g||^2+O(eta^2)` under smoothness. The guarantee concerns the proxy on `A`, not correct free output. Conditioning on `A` can conceal probability mass moving to unlisted wrong answers, and changing the pool during the update changes the objective.

Take a bounded step, then decode over the full vocabulary with no candidate restriction. Evaluate actual answers. Record both conditional probabilities and ordinary sequence likelihoods. Match a random perturbation to the actual intervention norm, include an incorrect-question score control, and rerun unsteered output under the same execution setup. A proxy gain without a free-output gain is a result about the proxy, not successful recall.

An output-KL trust region can bound distributional change; a practical implementation can use backtracking and measured next-token KL, or matrix-free curvature approximations. It does not require explicitly inverting a 5,120-square Fisher matrix per token. A local token-KL check does not bound all future sequence changes, so track sequence-level harm as well. Geometry regulates a direction; it does not provide factual information.

## 8. Implementation C: a small conditional controller

Use `delta_h = A sigma(B h + C h_q)` with frozen base weights, where `h_q` is a question representation and `h` the current causal generation state. Train only the add-on, either from the shared open-answer preferences or from useful per-query corrections produced by A/B. The literal fixed-vector baseline is `delta_h=v`; do not obtain it by an incorrect simplification of a LoReFT formula.

Compare a fixed BiPO vector, a parameter/budget-matched controller where feasible, and the per-query solver. Disclose that trainable capacity and inference compute cannot always both be matched in one comparison. Keep supervision and data partitions identical for the supervised comparison; teacher-derived supervision is a separate condition. There is no theorem that amortization must lose long-tail knowledge: measure its accuracy/cost trade-off, including answer-entity-disjoint and held-out-relation tests.

Conditional controllers, hypernetworks, and representation editing are established families. A novel claim would need more than this parameterization: for example, a demonstrated relation-specific correction target that transfers across unseen facts and improves over the same-capacity generic preference controller. If A already answers correctly at acceptable cost, C is an efficiency extension, not a prerequisite for calling the project a method.

## 9. A first experiment that both explores and builds

Use a fresh panel with at least two structurally different relation types, for example work-to-creator and person-to-birthplace. Add a third relation if practical. A location has many associated people; a creator has many works. This deliberately tests non-invertibility and prevents choosing only relations that favor reverse reconstruction. Include multi-token entities and common answers as well as long-tail cases.

The new panel need not be the existing tune papers or the old 20-candidate gap task. Separate development from held-out evaluation by subject and aliases, and document answer-entity overlap; an answer-disjoint challenge is valuable but can alter the frequency distribution. Keep source provenance and independently assessed answer validity. External benchmark facts belong to the evaluator, not the inference prompt or candidate source. Frequency metadata are proxies, not known pretraining counts; unsupported “long-tail” labels must be acknowledged.

| Component | Run and output | How it changes the method |
|---|---|---|
| Paired score read | Forward, reverse, recognition, and their subject contrasts on the same full-answer candidates; retain per-item scores and flips. | Select promising objectives and identify complementary errors; do not require one universal winner. |
| Gold-free search | Gradient proposals plus discrete verification from model-produced starts; retain complete search traces. | Test actual discovery, not just oracle reranking. |
| Cheap QK branch | Query/key transfer measurements and a small vocabulary-bias generation comparison. | Test whether a much cheaper approximation is usable. |
| Baseline comparison | Open-answer CAA/BiPO from the companion plan; compute-matched deterministic search and prompting. | Establish what the relational signal adds beyond supervision and extra compute. |

Proposed first-iteration ablations are `gamma=0` versus subject contrast, correct versus shuffled subject conditioning, and gradient versus non-gradient proposals under the same scorer. Add multiple-reference and multi-template combinations only after their individual effects are readable. Keep a retained baseline candidate and publish adverse examples, not just rescues. An approximate gradient with a useful verifier and an exact gradient with a useless verifier are different outcomes.

No runtime or card-count estimate has been measured for this proposal. For `B` retained candidates, `T` rounds, `J` edited slots, `P` proposals per slot, and `K` references, scoring can grow roughly as `T*B*J*P*(K+1)` complete-text evaluations before batching, deduplication, and cache reuse; gradient construction adds reverse-mode work. Sequence length and varying candidate prefixes limit caching. Count model forward/backward work, evaluated tokens, peak memory, and latency, not only final answers or nominal sample count.

Keep these jobs logically parallel: CAA dose/routing, open-answer baselines, and the new-method prototype. They answer different questions. Individual queries can be sharded independently once scoring templates and references are fixed. This is a proposed dependency structure, not authorization or submission of GPU work.

## 10. Evaluation, failure analysis, and implementation contract

Primary evaluation uses unrestricted returned answer strings: exact/alias-aware factual accuracy for scalar relations; correct and incorrect fact counts, recall, precision, and length for sets. For authorship, report strict and loose matching separately, wrong attribution separately from entity nonexistence where audited, and previously correct answers damaged. Do not imply an initial-only gold label supports a full-name identity judgment. Counterbalance any output-order or surname-first prompting baseline.

Report initial and final correctness, true discoveries outside the initial pool, rescues/losses, matched-compute effects, group/frequency distributions, and paired uncertainty over independent subjects. Report all explored settings and which data selected them. Development findings are exploratory; reserve held-out facts for the chosen method. The old known/unknown groups are optional diagnostic strata, not knowledge ground truth; improvement on unknown items is not a veto.

| Failure or rival explanation | Diagnostic and response |
|---|---|
| The score rewards topical fit or famous people | Compare real-but-wrong entities, subject swaps, and frequency-matched errors; inspect whether relation contrast helps. |
| Reference subjects are genuine matches | Audit collisions outside runtime; compare random/semantic references and raw scores; report whether broad true relations are penalized. |
| The contrast improves only by making references less likely | Log target and reference components separately; compare retaining absolute target support versus pure contrast. |
| Search exploits nonsense or verifier bias | Require discrete full-string rescoring, examine label/template robustness, and retain evaluator-side entity validity; fluency is no guarantee. |
| Search never reaches a valid name | Measure coverage separately; add variable-length edits and deterministic alternative starts; compare with ordinary beam expansion. |
| More compute or more emitted names explains the gain | Use compute-matched search and output-length/precision reporting, including fixed answer-count analyses when meaningful. |
| A candidate proxy rises but unrestricted output does not | Treat the feedback result as a failed generation transfer; keep a successful search result accurately labeled. |
| Only authorship or one inverse template works | Narrow the contribution; examine relation cardinality and template dependence instead of claiming all long-tail knowledge. |
| Numerical or alignment artifacts explain gains | Check scored spans, causal sites, cached versus uncached scoring, and zero-intervention output under matched batching. |

Implementation requirements, not implemented here: a relation/template interface; answer-slot and scored-span alignment; a reference selector with subject-only inputs; raw/contrast scorers; deterministic proposal/search; optional feedback and QK adapters; and an evaluator kept outside the search process. The existing inference hook detaches its vector and needs a distinct gradient-enabled path for training/feedback. Preserve frozen parameter checks and log whether any add-on is trained.

A future prototype written by Codex must also obey the user's directory boundary: any code, configuration, notes, or test artifacts Codex creates stay under `docs/discussions/codex/` unless the user explicitly expands that scope. This document does not create or authorize production pipeline files elsewhere. Experiment artifacts described below are a schema for a future implementation, not files created by this task.

Each trace should record model/tokenizer revision, numerical setup, template text, reference IDs and selection seed, candidate source, exact initial/final strings, gradient proposal ranks, target/reference/forward scores, explored candidates, intervention site/norm, stopping reason, and compute counters. Evaluator-side gold and correctness live in a separate evaluation record, joined only after inference. A gold-removal test should show that candidate generation and stopping are unchanged. Store enough traces to diagnose failure without rerunning the model.

For set-valued answers, initially edit complete answer strings and report duplicates, truncation, and output order as well as fact counts. A later fact-span-by-fact-span variant must preserve the preceding prefix and record any rewriting of earlier output; a state after a name cannot retrospectively steer that name's first token. Scalar and list results must remain separate so a list-length effect cannot masquerade as a general recall improvement.

## 11. Novelty boundaries and references

The following are relevant primary works or official project sources, not an exhaustive 2026 novelty search. Earlier in this conversation the inverse-prompting paper, ARCA paper/code, and COLD project/code were inspected. PPLM, FUDGE, and the controller families provide established conceptual comparisons; exact benchmark-level overlap should be rechecked before a manuscript claim.

| Work | Existing idea that overlaps | What this project would still need to establish |
|---|---|---|
| [Inverse Prompting](https://doi.org/10.1145/3447548.3467418), [official project](https://github.com/THUDM/InversePrompting) | Reverse prompt likelihood guides generation, including question answering. | Gold-free recovery of specific long-tail entities and the added value of relation contrast. Reverse scoring alone is not new. |
| [ARCA: Automatically Auditing Large Language Models via Discrete Optimization](https://proceedings.mlr.press/v202/jones23a.html) | Gradient token proposals and discrete rescoring can optimize input text for a fixed output. | A factual objective and discovery procedure that recover true relations, rather than merely make a target string likely. |
| [COLD Decoding](https://arxiv.org/abs/2202.11705) | Gradient-based constrained text generation, including known-context objectives. | Benefits beyond generic constrained optimization at comparable compute. |
| [AutoPrompt](https://aclanthology.org/2020.emnlp-main.346/) | Gradient-guided discrete prompt search for frozen-model tasks, including factual knowledge. | Unknown-answer discovery rather than learning a prompt from labeled targets. |
| [PPLM](https://arxiv.org/abs/1912.02164) and [FUDGE](https://aclanthology.org/2021.naacl-main.276/) | Gradient-based control and future-discriminator-guided generation. | Reliable per-fact guidance and its usable approximation for incomplete answers. Self-judgment alone is not a sufficient novelty claim. |
| [LoReFT / ReFT](https://arxiv.org/abs/2404.03592) and conditional/hypernetwork steering | Learned input-dependent representation interventions. | A better factual signal or demonstrable transfer/cost advantage, not merely another small controller. |
| [The Reversal Curse](https://arxiv.org/abs/2309.12288) | Directional asymmetry in learned relations. | Evidence that the useful direction exists for this model and these facts; asymmetry is not a universal premise. |

A defensible eventual contribution would be: **a specified, answer-free relational contrast produces useful corrections for unseen long-tail facts, and a concrete inference procedure turns them into more correct free output than strong supervised and compute-matched alternatives.** This sentence is a research target, not a current result. Evidence might support only part of it; the final paper must match that narrower result.

## 12. What we keep from the earlier mathematical discussion

The useful bridge is the adjoint/gradient of a computable compatibility function with respect to an unknown answer representation. Discrete verification handles the gap between a continuous proposal and an actual string. KL regularization describes a controllable trade-off; future-value marginalization identifies what token guidance is missing; subject contrast proposes a way to reduce generic compatibility. Each has explicit assumptions and a direct algorithmic role.

Other theories remain inspiration, not evidence: BBP concerns specified high-dimensional spectral models, not a proof that mean-difference CAA must fail; OMP requires an appropriate sparse generative dictionary and recovery conditions, not merely an LM unembedding; Hopfield attention analogies do not identify stored factual attractors; untied transformer blocks are not automatically iterations of a single contraction. A large or small fixed-point residual has no universal relation to knowledge rarity. Geometric or energy terminology alone adds no factual content.

Recommended first investment: implement the smallest gold-free reverse/recognition correction prototype with raw versus subject-contrast scores and actual multi-token answer search, alongside the open-answer BiPO baseline. Explore QK as a cheap alternative, not an established location of the answer. Build a learned controller if a useful correction can be transferred or approximated. No base-weight changes, external knowledge retrieval, GPU runs, or source-code edits have been performed by writing this proposal.

Documentation checks performed on 2026-10-26: relative links, Markdown structure, whitespace, and the exclusive Codex-folder change boundary. Small CPU-only finite-distribution examples also verified the KL-tilting objective identity, future-value token marginal, and the finite-candidate feedback derivative against central finite differences. These checks validate example arithmetic and document consistency, not model behavior, factual recovery, or novelty. The project test suite and model experiments were not run for this documentation-only change.
