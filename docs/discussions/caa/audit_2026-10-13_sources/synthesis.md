**PI synthesis: revising caa_plan_v2_draft.md after 8 audits (2026-10-13)**

Auditor short names: STEER (activation steering), KNOW (factual knowledge in LLMs), STATS (design and statistics), METRIC (evaluation metrics), AC (area chair), HPC (cluster engineering), PM (pre-mortem), PSY (psychometrics). Issue IDs are the auditors' own.

"Verified here" means I checked it today, read-only (script: scratchpad/pi_synth/check1.py, or the repo itself). All other numbers are the auditors' computations, which I did not re-run.

Bottom line: the plan has the right ingredients but three faults.
- Its recognition test cannot see cues that depend on the title.
- Its likelihood and screen metrics are confounded by name format and by "any disruption of the model".
- Its grid, its selection and its timeline cannot produce an honest result by 10/26.

## 1. Changes the plan must make (ranked)

Ranking = damage if not fixed × how hard it is to undo. Items 1–4 must be settled before the Stage 0 code is frozen: Stage 0 is the one expensive GPU step, and a split is frozen once a run uses it.

**1. Stage 0 must collect a null that keeps the title's topic, plus the raw material for calibration [blocker]**
- **Change:**
  - Add two topic-matched swapped titles per paper: the 1st and 2nd most similar titles by TF-IDF, same field, any bin, from a paper that shares no author with any option. Keep the true paper's year in the prompt.
  - Ask the real-team multiple-choice test (MC-RT) in 4 orders under each swapped title, and score the likelihood candidates under each. Keep the random same-field swap as a third null with no topic.
  - Likelihood test: 19 real-team lists, not 3, plus the true list. Score them under the real title, with the title hidden, and under both topic titles.
  - Save the per-token log p of every forced list with token-to-name offsets, the top-20 log probs at the last prompt position, and each answer's finish reason and token count.
  - MC construction:
    - One name format for all RT options.
    - Every option cut to the same first m names + "et al.".
    - Williams order design (ABDC, BCAD, CDBA, DACB) instead of cyclic orders.
    - Rotated few-shot answer letters. The random-field MC keeps the old prompt, for comparability.
    - A swapped title never comes from a paper by any option's team.
    - Distractors matched on year first, title similarity as tie-breaker.
    - A cap on how often one team is reused as a distractor.
  - To pay for this, run RT-title-hidden and the random-field MC on a stratified ~150 papers per bin (all of 4097+). The new labels do not use them.
- **Why:**
  - Both planned nulls delete the title. So the fit between title and team survives as "recognition": the team works on exactly this topic, the names match a country in the title, or the model rules out teams it knows work elsewhere.
  - Size of this cue: at 0–2 citations the model is right in both orders 48.5% of the time with the title vs 21.4% with it hidden. It names the first author for only 6 of 796 papers.
  - Single-author papers in bins 0–8: 49.7% vs 29.2% per order, with 1.1% recall.
  - The plan's "most similar title" step cannot work inside its pool: the 3rd distractor's cosine has a median of 0.00. A topic match over the whole field reaches a median of 0.226 (near1) and 0.187 (near2) (verified here).
  - One swap per paper cannot calibrate a two-part rule, and 3 teams cap a paper's p-value at 0.25.
- **Raised by:** KNOW B1, M1; STATS B1; AC B2; PM R3; PSY B1, B2, M4, M6; METRIC B1.
- **Cost:**
  - MC ≈169k passes (plan: 182k).
  - Likelihood ≈36k prompt calls × 20 continuations. continuation_logprobs already batches the continuations of one prompt (verified in src/elm/llm/local.py): about +1–2 GPU-h.
  - Code: +1–1.5 days.

**2. One name format; whole-name first-author measures replace the first-token rank and the gap to the model's own answer [blocker]**
- **Change:**
  - Write every teacher-forced candidate (true list, real teams, swap teams, the model's own answer) and every RT MC option as "F. Surname; F. Surname", under the unchanged open prompt. Generation and the scorer stay as they are.
  - Replace the first-token rank with a **first-author margin**: log p of the whole true first author at answer position 1, minus the mean over the real-team first authors. Also record its rank among the 20 candidates. The saved arrays allow splitting it into initial and surname parts.
  - Redefine L2 ("close") on this scale with an absolute threshold fixed before steering. Report the shares within 2, 5 and 10 nats.
  - Drop own-answer contrasts unless both sides use the same format.
- **Why:**
  - 73% of true first authors are stored as initials, against about a quarter of the model's names, and the prompt demands full names.
  - For 84% of papers the true first token is a lone capital letter (476 distinct first tokens over 9,108 papers). J, M and R alone put 21.7% of papers in a "top 5".
  - So the gap, flips, L2, the gate signal, C2-own and the screen all mostly measure format and letter frequency.
- **Raised by:** STEER M2; KNOW B2; METRIC B1, M4b; AC M3; PM R4; PSY M5.
- **Cost:** ~0.5 day of code; no extra GPU, because the margin is a prefix of the list pass.

**3. Split v2: built before the labels, author blocks by full name, folds inside dev [blocker, cheap]**
- **Change:**
  - Author key = exact normalised full name, not surname + first initial.
  - Split all 9,108 papers now, before any labels: dev 60% / test 40% per bin, with whole author blocks kept together. The 94 v1 tune papers go into dev.
  - Inside dev, 4 seeded folds of ≈15% each: folds 1–2 build, fold 3 tune-select, fold 4 tune-confirm.
  - split.csv holds only dev/test and the fold. The groups (target, guard, unknown) come from the label run.
  - At test, add a leakage row that excludes papers sharing a surname+initial key with any build paper. Bootstrap over author blocks, and put a balance table in card.json.
- **Why:**
  - The planned key chains 3,043 papers into one block (33.4%, verified here; the auditors found 2,982–3,138), mostly through common East Asian names. That block breaks 50/10/40 and shifts name origin between splits.
  - Exact full names give a largest block of 228 papers (2.5%, verified here).
  - Splitting before labelling lets the recognition rule, the least certain part of the plan, be recalibrated on CPU without breaking a frozen split.
  - The folds give an untouched confirm slice now and allow cross-fitting later without touching test.
- **Raised by:** all 8 (STEER M6, M3; KNOW B3; STATS B2, M5, m4; METRIC M7; AC M9; HPC M6; PM R8, R5; PSY B3).
- **Cost:** CPU minutes and ~0.5 day of code. It replaces the 10/07 decision (50/10/40), so it needs the lead's approval.

**4. Scope, compute and the Update 1 deliverable [blocker for 10/26]**
- **Change:**
  - Write the Update 1 deliverable now:
    - the Q0 measurement figure;
    - on tune-confirm target papers: baseline vs at most 3 CAA settings vs −v vs 10–20 null directions vs 2–3 cheap prompting baselines, labelled exploratory.
  - Cut the work:
    - only C1-RT and C2-RT;
    - mean aggregation, with unit-mean as a variant;
    - one position mode in the first screen phase, +v only.
  - Defer C3 steering, the gate, PCA/trimmed/tercile vectors, the own-answer, random-field and one-swap variants, the co-author swap, and thinking-on unless approved.
  - First, a 30-minute benchmark job:
    - tokens/s at batch 1/8/32 for MC, generation and teacher forcing;
    - device_map "cuda" vs "auto";
    - batched answers identical to unbatched?
  - Code batched MC letter probabilities and batched greedy generation. The screen batches settings per (paper, layer) on a cached prompt, which needs per-row vectors.
  - One run sheet for all Update 1 GPU jobs.
  - Dates:
    - Tue 10/13: decisions, split, benchmark.
    - Wed 10/14: D3 only.
    - Thu–Fri 10/15–16: Stage 0 code, smoke test, submit Friday evening.
    - Sat 10/17: labels and Gate 1.
    - Sun 10/18: Stage 1, controls and Gate 2.
    - Mon–Tue 10/19–20: screen, phases A and B.
    - Wed–Thu 10/21–22: Stage 3; freeze Thursday.
    - Fri 10/23: buffer.
    - Sat–Sun 10/24–25: slides.
- **Why:**
  - As written, Stage 2 needs about 12–140 GPU-h depending on batching (plan: 3–6 h).
  - Stage 3 needs ~13–15 h (plan: 4–5 h).
  - Stage 5 needs ~20–28 h (plan: 4–8 h).
  - Stage 0 is ~15 h without batching.
  - Stage 3 ends on the talk day, five code streams are unwritten, and every GPU job needs approval.
- **Raised by:** AC B1; HPC B1, B2, M1, M4; PM R1, R6; STEER M3c, m6; STATS M1.
- **Cost:** saves roughly 20–130 GPU-h. Batching code ~1–1.5 days.

**5. Recognition labels: a score specific to the paper, a ceiling class, per-bin FDR, known-group checks, and a target defined by forward evidence [blocker; CPU]**
- **Change:**
  - **Scores.**
    - MC: Δ = mean over orders of log-odds(true | real title) minus the same under the two topic titles.
    - Likelihood: Δ = the true first author's margin among the 20 candidates under the real title, minus the same under the topic titles.
    - The null for each paper is topic title 1 vs topic title 2.
    - Per-bin empirical p-values become Storey q-values (an estimate of the false share among the papers called recognised). Recognised = q < 0.1.
  - **"Ceiling" class.** A paper whose true team gets p ≥ 0.9 under both swapped titles is labelled "ceiling", not "not recognised". Recall or the likelihood test resolves it.
  - **Rules dropped.**
    - s_swap ≤ j.
    - "Hidden accuracy ≤ 30%, else rebuild".
    - "MC and likelihood agree" as validity evidence; report agreement within bins as kappa above its null instead.
  - **New Q0 criteria.**
    - At least 90% of known positives come out recognised or ceiling. Known positives = L1 papers, or a first-author match on a rare name key.
    - The estimated false share is reported per bin. Bins above 0.5 become falsification groups, not targets.
    - Single-author papers are reported separately.
  - **Primary steering target.**
    - Not-L1 papers with forward first-author evidence (likelihood q < 0.1), whatever MC says.
    - Build from papers that pass both tests (fallback: forward evidence only, if fewer than ~200).
    - MC-only papers form a pre-registered stratum predicted not to respond.
  - **Guard group.** All L1 papers, whatever their label. L1 is redefined so it does not depend on list length: first author correct at position 1, or recall ≥ 0.5. Drop the 30 surname-only papers.
  - **Gate 1.** Per bin, report the size of the forward-evidence target and how close the true first author is to the greedy one. Redo the power calculation on that stratum.
- **Why:**
  - s_swap ≤ j repeats the strict rule's failure: it calls 146 of the 205 papers the model already recalls "not recognised".
  - A fixed 5% false-positive rate per paper, across bins with very different true rates, gives about 0.3 true positives among passes at the bottom and over 0.9 at the top. That pattern alone would produce the Q4 result.
  - A shared additive vector can only amplify title → names evidence that already exists (inferred, KNOW). MC can be solved names → title (the reversal-curse papers), so MC-only papers dilute the target.
- **Raised by:** KNOW B1, M2, M3, M7; STATS B1, M4, m5; PSY B1, M1, M2, M3; METRIC M6, m2; AC B2, m12; PM R11.
- **Cost:** CPU; ~1 day of label-stage code. It can be changed later on CPU, because the split does not depend on it.

**6. The screen outcome must be specific to the paper, not "any disruption" [blocker for Stage 2]**
- **Change:**
  - Select on the change in the first-author margin. The list-level margin, Δ[ℓ(true) − mean ℓ(real teams)], is secondary. Gap, flip and first-token rank are descriptive only.
  - At the shortlisted settings, add:
    - the same margin with the title hidden (it must stay ≈0);
    - a difference-in-differences against L4 and unknown papers;
    - change in entropy and KL as covariates;
    - v compared with the nulls at matched KL, on own-answer tokens and on a fixed set of ~200 neutral prompts.
  - Pre-register failure signatures:
    - +v and −v both raise ℓ(true): not directional.
    - ℓ(true) and ℓ(RT) rise together: style or entropy.
    - Unchanged with the title hidden: a cue in the list.
    - A gain on L4 papers above the nulls: cue or chance.
    - n_names, H or refusals shift on unknown papers: a confidence shift.
    - The share of initials or of common surnames rises: format or fame drift.
- **Why:**
  - The model's own answer is its greedy choice. Any flattening of the output lowers ℓ(own) and raises ℓ(true) and flips, and a shift toward initials does the same.
  - On 10/8 the largest gain came from a random vector (+2.0, layer 39), against +0.2 to +1.0 for CAA. Those runs were discarded; this is an illustration only.
- **Raised by:** STEER B1, M4; METRIC M4; AC M4; PM R4; STATS M1(1); KNOW B2d.
- **Cost:** 3 extra short continuations (~5 tokens) per setting, about +30–50% screen cost; ~0.5 day of code; minutes of GPU for the neutral set.

**7. Honest selection: a two-phase screen, structured nulls, one primary setting [major]**
- **Change:**
  - **Phase A** on tune-select:
    - 2 contrasts × {mean, unit-mean} × every 4th layer (8 layers if the benchmark is slow) × 3–4 alphas;
    - "last prompt + generated" position, +v only.
    - Per (layer, alpha): 20 sign-flip vectors (free, from the saved differences) and 20 isotropic unit directions shared by all vectors. Sharing is valid because vectors have length 1 and alpha is relative to the layer norm.
    - Rank by z against the pooled null. Report v's best setting against the best null setting over the same grid (a max-statistic null).
  - **Phase B**, still on tune-select:
    - the top ~6 cells × {+v, −v} × {"last prompt + generated", the post-user-message mode CAA uses};
    - plus v_L4, v_swap and one format-matched unrelated contrast;
    - plus the oracle (item 8) in score-only mode.
  - Choose at most 3 settings, and write one primary setting into the pre-registration before any tune-confirm answer is read.
  - Stage 3 runs on tune-confirm only. The test gets exactly one primary setting; a gated version, if any, comes after it in the fixed sequence.
- **Why:** with 10 nulls the smallest p is 1/11, so ~175 of 1,920 settings pass by chance. The tune set would both pick and report the winner, and it holds only ~4 first-author successes.
- **Raised by:** STEER M3, M4; STATS M1, M5; METRIC M4d; HPC B1, M2; PM R5; AC M6.
- **Cost:** Phase A ~1 h, Phase B ~2–3.5 h (HPC's model, to be confirmed by the benchmark). That fits the plan's own 3–6 h.

**8. Positive controls, semantic nulls and stop rules [major]**
- **Change:**
  - **Pipeline control.** A CAA vector for an easy behaviour (for example "1 name" vs "6 names"), run through the same hook, layers and positions, must move that behaviour. alpha = 0 must reproduce the unsteered output.
  - **In-distribution check.** +v raises and −v lowers P(true letter) on held-out 2-option MC items.
  - **Oracle ceiling.** Each paper's own C2 difference in the shared name format, applied to that paper. Score-only in Phase B, generated on ~50 tune-confirm papers. It is an upper bound, never a method.
  - **Stage 1 promotion needs specificity, not only stability:**
    - split-half stability above the sign-flip null;
    - held-out AUROC on recognised papers higher than on L4 papers and on title-swapped texts by a preset margin (ΔAUROC ≥ 0.10, CI excluding 0);
    - corrected cos(v, v_swap) well below v's reliability ceiling.
  - **Stop rules:**
    - No contrast is both stable and specific: stop CAA and move to BiPO. BiPO trains one shared vector; the plan's risk 2 wrongly calls it per-paper.
    - The pipeline control fails: fix the pipeline before any screen.
    - The oracle cannot raise the margin: the shared vector cannot either.
    - Nothing beats the max-statistic null: report the null with a CI as an upper bound.
- **Why:**
  - Without these, a null cannot be told apart from a hook, layer or ceiling problem.
  - A positive could be agreement or confidence. Ferrando et al. 2025: familiarity directions change refusal and hallucination, not recall.
  - C1 is built from papers where the model already prefers the true list, so held-out sign agreement is high by construction.
- **Raised by:** KNOW M4; AC M7, M8; PM R2; METRIC (missing); STEER M1, M4; STATS M2.
- **Cost:** ~1 GPU-h in total; ~0.5 day of code.

**9. Primary endpoint, chance correction, pre-registration [major]**
- **Change:**
  - **Primary endpoint FA@1:** the first listed name, after a robust parse, is the true first author, net of chance.
  - **Chance:**
    - Each answer is scored against 10 null teams from the same field and bin, matched on name population (a surname-list proxy), without the no-shared-author rule.
    - A topic-matched null is secondary.
    - One chance function serves every condition and the teammates.
    - Sensitivity analysis: matches on name keys found in fewer than 5 papers.
  - **Fixed sequence**, stopping at the first test that fails:
    - H1: the continuous first-author margin, v minus the null family at matched KL;
    - H2: FA@1 net of chance, v vs baseline (paired sign-flip permutation) plus rank/z against 20 generated nulls;
    - H3: R-precision net of chance.
  - **Secondary metrics:** first author anywhere, P@1, recall, HR2 broken into ΔM/ΔH/ΔU, and M with the answer cut to the baseline's length.
  - **Guard margins:** numeric, judged with one-sided 95% CIs (defaults in §5, Q6).
  - **Q4:** one model of the per-paper gain on a spline of log(1+citations) and the recognition score, with partial pooling per bin. No per-bin tests.
  - **Pre-registration:**
    - Publish a minimum-detectable-effect table after the labels.
    - Write docs/discussions/caa/prereg.md with its sha256 in run.json.
    - Freeze the stage rules before Stage 3 and the test analysis before Stage 5.
- **Why:**
  - "First author correct" is undefined: 2.81% if matched anywhere vs 1.53% at position 1.
  - "Anywhere" and recall reward longer lists, while precision is 0 for 92.5% of targets.
  - The plan's chance null misses lucky matches on common names. For answers made of East Asian names, lucky M ≥ 1 is 6.2% under a population-matched null vs 1.3% under the plan's null.
  - +3 points needs 346, 434 or 608 test papers at 0.5%, 1% or 2% losses. Per-bin tests are hopeless.
- **Raised by:** METRIC B2, M1, M2; STATS M3, M6, m1, m3, m7; AC M6; PM R5, R10; KNOW M1(3); STEER M3.
- **Cost:** CPU; ~1 day.

**10. Guard rails and answer parsing [major]**
- **Change:**
  - **Robust parse** next to the vendored scorer:
    - classify each answer as clean list / preamble or hedge / refusal / empty / cut off at the token limit;
    - strip prose and remove duplicate names;
    - a refusal gets n_names = 0 and H = 0 and is reported as its own outcome.
  - **Retention guard:** every non-build paper with baseline M ≥ 1. Measure the share of matched authors still matched (margin −5 points) and exact-list retention. −v is tested here and on the target margin.
  - **Side effects per condition:**
    - distinct n_names, repetition, cut-offs at 96 tokens;
    - refusals, format-valid share;
    - name diversity and the share of common surnames;
    - KL on the neutral prompts.
  - A stratified 50-paper manual audit, half of it on steered answers.
- **Why:**
  - The scorer turns all ~40 refusals into ~2.7 fake names each, and a preamble ("The authors are: …") loses the first author.
  - Only 205 papers have HR2 ≤ 0.5, so "up to 100 per bin" is impossible.
  - KL on the target's own-answer tokens measures the intended push, not damage.
- **Raised by:** KNOW M6, B1(5); METRIC M3, M5, m2; STATS m5; AC m12; PM R10, R11; HPC m3.
- **Cost:** CPU; ~0.5–1 day.

**11. Contrasts: where to read them and what role they play [major]**
- **Change:**
  - **C2:** read at the separator positions (each ";" and the end of the list), where the input token is the same on both sides. Drop the "first answer token" read. C1 keeps its 4-text design read at the letter.
  - Both contrasts use the shared name format, and their negatives are teams from dev papers.
  - **Aggregation:**
    - mean is primary; unit-mean and bin-balanced are variants chosen on Stage 1 held-out metrics;
    - trimming measured against leave-one-out means; PCA as a diagnostic only.
  - **Norms:**
    - halve C1's differences before computing natural norms;
    - the typical norm is taken over content positions, excluding the first token and chat-template tokens.
  - **C3:** a Stage 1 diagnostic built from the mixed answers of all dev papers (~400). Matched on list position and on whether the previous name was right. Steered only after Update 1, and only if it passes item 8.
- **Why:**
  - Read at the last prompt token, C2's two sides are identical (difference = 0). Read at the first answer token, the difference is that token's identity. Averaging over answer tokens mixes in which names they are.
  - C1 and C2 are read after a candidate has been shown, so they capture judging a list. C3 is the only contrast read where the model is about to write a name, but it is small and confounded.
- **Raised by:** STEER M5, m1, m2, m5; KNOW M4; AC m11; PM R2, R9, R12.
- **Cost:** ~0.5 day of code; ~10–20 min of GPU for C3.

**12. Prompting baselines earlier [major]**
- **Change:**
  - **In Stage 0:** a greedy record-style prompt ("Title: … Year: … Authors:", initials allowed). Run it on all papers if batched generation is ready, else on 200 per bin. It is both a baseline and a "recallable with a better cue" measurement.
  - **Before 10/26, on the tune-confirm target:**
    - few-shot with 3 examples from the build folds;
    - dummy thinking: a fixed "<think>Let me think.</think>" prefill, greedy.
    - Real thinking (1,024-token cap, then force "</think>"; cut-offs count as no answer) only if the lead allows one sampled answer per paper.
  - **After 10/26:** title-contrastive decoding (CAD, with the title-hidden prompt as contrast), and steering on top of the best prompt.
  - **Claim:** steering beats the best baseline or adds to it.
- **Why:**
  - AxBench: prompting beats steering.
  - On Qwen3-32B, few-shot beat difference-of-means steering (72.3 vs 61.8 facts mentioned; Casademunt et al. 2026, Table 1, a different task).
  - Reasoning raises recall, including the author relation (Gekhman et al. 2026).
- **Raised by:** AC M5; KNOW M3(4), M5; PM R7; STEER (missing); HPC m4.
- **Cost:**
  - record-style ~0.4 h batched;
  - few-shot and dummy thinking ~0.2 h each;
  - thinking ~1–2 h;
  - CAD ~2× generation, after 10/26.

**13. Engineering correctness and reproducibility [major; the batched = unbatched test comes before any batched result]**
- **Change:**
  - **Steering hook:** SteeringHook needs per-row start offsets and per-row vectors. A tiny-model test checks that batched and unbatched scores are equal for 5 papers × all position modes × 2 alphas. Verified here: the hook takes one prompt_len and one vector.
  - **Hidden states:** read them with forward hooks on model.model.layers[L]. hidden_states[-1] is taken after the final norm, so layer 63 is in a different space.
  - **Noise floor:**
    - generate the baseline inside every steered job, with the same batching, padding and dtype;
    - measure the spontaneous flip rate once by re-generating ~300–500 papers at another batch size. The 3% seen across backends is an upper bound (inferred).
  - **Model pin:** fix the model revision in models.yaml; record the revision, chat-template and lock-file hashes in run.json.
  - **Run hygiene:**
    - one base seed with a purpose string per use;
    - MC item-file hashes in the resume settings;
    - a narrower git "dirty" check;
    - no full runs from a dirty tree.
  - **Storage:** differences as bf16 safetensors shards with isfinite checks; .jsonl.gz files; a backup for the 5–17 GB of differences.
  - **Job safety:**
    - a resume that survives a torn last line;
    - a clean stop on the end-of-time signal;
    - check how many GPUs the partition allows per user.
  - **Stage contracts:**
    - gap gets an "all papers" mode;
    - steer accepts several vectors runs and makes seeded unit random directions itself;
    - label and evaluate are added with the new-stage skill, and evaluate is CPU-only;
    - rename vectors_stage1.yaml.
- **Why:**
  - Batched scores would silently steer the wrong positions.
  - Small paired effects would drown in kernel noise.
  - The 11/03 scratch purge falls between tune and test.
  - The differences have no home.
- **Raised by:** HPC M3, M4, M5, M7, m1, m2; STEER m4; STATS m2; METRIC M6d; AC M6(1); PSY m1.
- **Cost:** ~1–1.5 days spread over the code streams.

**14. Framing and coordination [major]**
- **Change:**
  - Make Q0, a cue-controlled measurement of "recognised but not recalled" that corrects the old 93.9%, a contribution equal to steering.
  - Position the work against Chen et al. 2026 (suppressing author-field neurons), Ferrando 2025, Casademunt 2026 and Gekhman 2026. This is useful for D3 tomorrow.
  - Share one label file, one split and one metric module with the teammates.
  - Declare a policy for reusing the test split across CAA, BiPO, ITI and the teammates' methods.
  - Extend docs/discussions/caa/proposal_vs_code_2026-10-13.md with the v2 deviations.
  - Put BiPO on the calendar for Update 2.
- **Why:**
  - Two recognition definitions in one paper are a red flag.
  - Choosing a "best method" on a shared test is selection on test.
  - The graders will compare against the submitted proposal.
- **Raised by:** AC M10; STATS m6; PM R6; PSY (missing).
- **Cost:** writing time and one team agreement.

**Text fixes in the plan:**
- §0: 0.48 is accuracy *with* the title. What needs explaining is the +27-point effect of showing the title at 0–2 citations.
- §3.1: "one swap is no harder" is wrong. The true list is the "centroid" (the option sharing the most names with the others) in 88–92% of multi-author swap items. Any future co-author swap must change the same slot in all three distractors.
- Risk 2: BiPO trains one shared vector, not one per paper.
- "5.3" → 7.2.
- Split-half stability is Stage 1, not Stage 2.
- Stage 0 cost lines: open answers alone ≈4.8 h unbatched; MC ≈8–10 h unbatched with 421-token prompts.

## 2. Conflicts between auditors, and my resolution

1. **Which null keeps the topic but removes memory of the paper?**
   - Positions: real topic-matched titles (KNOW, STATS, PM); generated near-miss titles (PSY); papers published after the model's cutoff by the same teams (AC, PSY; KNOW optional); same-venue swaps (AC).
   - Resolution:
     - Two real topic-matched titles go into Stage 0.
     - The post-cutoff set (~400 papers via OpenAlex) is a separate small validation job after Stage 0. It recalibrates the thresholds on CPU, before Stage 5, or before 10/19 if it is ready.
     - Venue is a tie-breaker only.
   - Reason: swaps inside the dataset cannot remove the remaining topic fit (verified here: near1's median cosine is only 0.226, and its year differs by a median of 10 years). Only post-cutoff papers measure what remains, and that set needs no Stage 0 re-run.
2. **Is the topic-matched title a null or a positive condition?** (KNOW, STATS, AC, PSY, PM all ask)
   - Recommendation: a null for the primary target ("memory of this paper"). Papers that pass the random swap but not the topic swap are reported as a separate "knows the team's topic" stratum. The lead decides (§5, Q1).
3. **Papers whose true team is picked without the title.**
   - Positions: s_swap exclusion (plan); within-paper contrast plus a ceiling class (KNOW, PSY); calibration on the joint null (STATS).
   - Resolution: these fit together, so use all three. Exclusion is the one thing dropped, because it removes the best-known papers.
4. **Number of likelihood candidates.**
   - Positions: 3, 4, 19 or 50.
   - Resolution: 19 (9 if the benchmark is slow). Exact p ≥ 0.05 per paper suffices for per-bin q-values; 50 costs 2.5×.
5. **Target population.**
   - Positions: strong + weak (plan, STATS); forward evidence (KNOW); FDR-selected (PSY); posterior weights (AC).
   - Resolution: forward first-author evidence at per-bin q < 0.1 is the primary population. MC-only papers are a falsification stratum. Weighting by posterior probability is a sensitivity analysis.
6. **Screen objective.**
   - Positions: list-level margin (STEER, AC, PM, METRIC M4); first-author margin (METRIC B1, STATS); surname given the initial (KNOW).
   - Resolution: first-author margin primary, list margin secondary, the surname split descriptive. Reason: one quantity from label to screen to endpoint, measured where "last prompt + generated" acts.
7. **Primary endpoint.**
   - Positions: first author anywhere (STATS, PM); FA@1 (METRIC); P@1.
   - Resolution: FA@1; the other two are secondary. Reason: it does not depend on list length. The continuous H1 carries the power.
8. **What the primary test compares against.**
   - Positions: the baseline (plan, METRIC, STATS) or the null family at matched disruption (AC, STEER).
   - Resolution: both, in the fixed sequence. Target papers are chosen for being wrong, so any perturbation "helps".
9. **Selection structure.**
   - Positions: 5-fold (STEER); 2-fold (AC); tune-select/confirm with tune at 20% (STATS); 30/30/40 (PM).
   - Resolution: label-free 60/40 with 4 folds and fixed roles now; rotate the folds later only if power demands it.
10. **Author key.**
    - Positions: full name (STEER, STATS, AC); ≥2 shared authors (KNOW); rare keys (HPC, METRIC); within field (PSY); none (HPC alternative).
    - Resolution: full name plus a leakage row. Reason: transparent, the largest block is 228 papers (verified here), and the same split serves BiPO, probes and the teammates.
11. **Null directions.**
    - Positions: isotropic; sign-flip; covariance-matched; built on L4 papers or on swapped titles; an unrelated contrast.
    - Resolution: the screen uses sign-flip + isotropic. Phase B and the final run add v_L4, v_swap and one unrelated contrast. All comparisons are at matched KL. No covariance-matched family, because sign-flip vectors already sample the activation subspace.
12. **Layers in Phase A.**
    - Positions: every 4th layer (HPC, AC) or 6 layers (PM).
    - Resolution: every 4th layer if the benchmark allows, else 8 by AUROC. Layers 24–29 serve only as a labelled emergency fallback, because the user decided on 10/13 that the 10/8 runs are not used.
13. **Position modes.**
    - Resolution: Phase A uses "last prompt + generated"; Phase B adds the post-user-message mode. Drop "generated", which cannot change the first token, and "all", which changes how the title is read.
14. **C3.**
    - Positions: primary (KNOW) vs deferred (STEER, AC, HPC, PM).
    - Resolution: a Stage 1 diagnostic now, steering later. KNOW is right about where C3 is read, but ~400 confounded papers concentrated in high bins cannot carry a 10/26 screen.
15. **Default aggregation.**
    - Positions: unit-mean (plan), mean (STEER, AC), tercile-balanced (PM).
    - Resolution: mean (Im & Li 2025). Bin-balancing gives more weight to the low bins, whose labels are the noisiest.
16. **Guard margins.**
    - Positions: H +0.1, +0.25 or +0.3; retention −5 or −10 points.
    - Resolution:
      - H at most +0.25 distinct hallucinated names per answer;
      - retention at most 5 points lower on the M ≥ 1 pool;
      - n_names ratio at most 1.15;
      - refusals at most +2 points;
      - format-valid at least 95%;
      - neutral KL at most 0.1 as a guard on the final setting, and used for matching, not as a screen filter.
17. **Baselines.**
    - Positions: a large battery before 10/26 (AC) vs a minimal one (HPC, PM, STEER).
    - Resolution: record-style, few-shot and dummy thinking before 10/26; thinking if the lead approves sampling; CAD after.
18. **Known-group threshold.**
    - Positions: 95% (KNOW), 90% (AC), 80% (STATS, PSY).
    - Resolution: at least 90% recognised-or-ceiling, with its CI. PSY's "≤10% pass in bins 0–8" is reported as an upper bound feeding the FDR, not a hard gate.
19. **How to choose the real-team distractors.**
    - Positions: title first with a wider pool (STATS, KNOW) or year first (PSY).
    - Resolution: year first, title as tie-breaker. Validity now comes from the within-paper contrast against the topic titles, not from the options.
20. **Hidden-accuracy rebuild rule.** Dropped (KNOW, STATS, HPC). Hidden accuracy is reported as a measure of list preference.
21. **Outdated facts in the audits**, checked in the repo today:
    - Git exists: 3 commits on 10/13 (PM says there is no git).
    - ITI is parked, not deprioritised: decisions.md, 10/13 (PM says it was deprioritised).
    - The 10/8 runs are not used, per the user's 10/13 decision (the plan, STATS and AC lean on them).
    - Literature numbers: AC and KNOW read Casademunt's Table 1, Calderon's 40–65% and Gekhman's Qwen3-32B results in full text; PM checked only the abstracts. Cite them with table and section, and note the difference in task.

## 3. Proposals I would NOT adopt

1. **Generated fake near-miss titles (PSY B1).** They carry their own style cues and may coincide with real titles.
2. **50 candidate first authors (KNOW M3).** 19 lists suffice.
3. **Reverse likelihood, log p(title | authors), in Stage 0 (KNOW M2).** It helps interpretation but does not change a target defined by forward evidence. It can run later on a subset, or be the teammate's measurement.
4. **C3 as a primary 10/26 contrast, and the between-paper C4 (KNOW M4).** C4 would reopen the 10/13 decision against cross-paper vectors, and it stays confounded by fame and topic.
5. **Cross-fitting now (STEER M3; AC M6).** The fold structure allows it later. Fold-specific vectors in the steer stage are not worth the code before 10/26.
6. **AC's decoding battery:** in-house DoLa, contrastive decoding with Qwen3-0.6B, beam search, recite-then-answer. Each is new code plus another comparison. The strongest cheap competitors (prompting, thinking) are kept.
7. **A second model, a second relation, a LoRA reference, a cross-field transfer split (AC m13, M8c).** These are past Update 2. State the "no retraining" premise.
8. **Two or three full distractor sets with a reliability study (PSY M4).** One extra set on ~2,000 papers is enough.
9. **Hui–Walter latent-class model (PSY M3).** Optional. Its assumption is doubtful because both tests see the same title.
10. **Tercile-balanced aggregation as primary (PM R9).**
11. **Covariance-matched random nulls (STATS M1).**
12. **Dropping author-disjointness for CAA (HPC M6 alternative).**
13. **Sizing the build set from the 10/8 differences (STATS M3).** That contradicts the user's 10/13 decision.
14. **A measurement-only prompt asking for initials (KNOW B2).** The screen must measure under the prompt that is steered, and shared-format candidates cancel the format penalty.
15. **Different split fractions for strong and weak papers (STATS M6).**
16. **A hard KL < 0.1 filter inside the screen (STEER M4, after Arditi et al.).** Arditi's setting is ablating a refusal direction. Here KL matches v against the nulls and guards the final setting.
17. **Formally dropping ITI (PM).** The current decision is that ITI is parked.

## 4. Missing from the plan entirely

1. A written construct definition, and known-group criteria with numbers: known positives, and a post-cutoff known-negative set.
2. A headroom estimate before Stage 1 (forward-evidence target per bin, distance in nats), with the power recomputed on it.
3. Go/no-go gates after the labels, after Stage 1 and after the screen, with a decision tree for "works / null / harmful" at each one (research.md requires this).
4. Positive controls: a pipeline behaviour, an in-distribution MC check, a per-paper oracle, and alpha = 0 reproducing the unsteered output.
5. Semantic nulls (v_L4, v_swap, an unrelated contrast), comparisons at matched KL, and a neutral prompt set.
6. A held-out slice inside tune (tune-select / tune-confirm) and a selection-adjusted comparison (best v vs best null over the same grid).
7. An Update 1 deliverable with a freeze date (10/22), a fallback (if Stage 0 slips past 10/18: the Q0 figure + Stage 1 checks + positive controls), and D3 on 10/14 in the calendar.
8. Robust parsing, finish reasons, repetition, name diversity, and the spread of per-paper effects (share helped, share hurt).
9. A measured noise floor, a pinned model revision, and Stage 5 placed relative to the 11/03 purge.
10. A chance correction matched on name population and topic, shared by all conditions and teammates.
11. A storage and backup plan, a GPU-hour budget checked against partition limits, and one run sheet for approvals.
12. A data contract with the teammates and a policy for reusing the test split across methods.
13. A log of how v2 departs from the submitted proposal.
14. Single-author papers as a low-confound stratum.
15. A date for BiPO as the next shared-vector test.

## 5. Questions the project lead must decide

1. **Construct:** does "recognised" mean memory of *this paper* (my recommendation; topic-matched titles are then a null), or knowing which team works on the topic?
2. **Split:** replace the 10/07 rule with a 60/40 dev/test split per bin made before any labels, with four seeded folds inside dev (build 30 / tune-select 15 / tune-confirm 15), author blocks by full name, and the v1 tune papers kept out of test?
3. **Stage 0 content:**
   - Approve the extended Stage 0: two topic titles, 19 likelihood teams, one name format, per-token arrays, the record-style prompt, and a ~400-paper noise re-run.
   - Approve a 30-minute benchmark job first.
   - Expected cost: ~5–8 GPU-h batched, or ~15 h in two chained jobs if batching is not ready.
   - May all Update 1 GPU jobs be approved from one run sheet?
4. **OpenAlex:** use it (free, keyless) for ~400 post-cutoff papers as known negatives? Now, later, or never?
5. **Update 1 scope:** accept the thin pass, labelled exploratory?
   - the Q0 figure;
   - C1-RT and C2-RT only;
   - at most 3 settings on tune-confirm against ±v, 10–20 nulls and 2–3 prompting baselines.
6. **Endpoint and margins:** FA@1 net of chance as primary (P@1 and first author anywhere secondary), and the margins H +0.25, retention −5 points, n_names 1.15×, refusals +2 points, format-valid 95%, neutral KL 0.1?
7. **Thinking baseline:** one sampled answer per paper with a 1,024-token cap? The model card advises against greedy decoding with thinking on, and sampling was assigned to the generate-then-select direction. Or dummy thinking only?
8. **Teammates:** is this Stage 0 the single shared recognition measurement (one label file, one split, one metric module), with a declared policy for the test split?
9. **Fallback framing:** if fewer than ~300 test papers remain in the forward-evidence target, does the cue-controlled measurement become the headline of Updates 1–2?

## 6. Verdict on the staged shape

The order (measure → label → split → cheap checks → score-only screen → generate → gate → test once) is right in principle: measure on the weights you steer, spend CPU before GPU, select on tune, test once. It needs five changes.

1. **Split first, independent of the labels** (dev/test plus folds), so the recognition rule can be recalibrated without touching a frozen split.
2. **Stage 0 as the complete measurement**, because it is the only expensive step to redo: topic-matched nulls, 19 real-team candidates, one name format, per-token arrays, and the cheap record-style baseline.
3. **Two explicit gates.**
   - Gate 1, after labelling: known-group validity and a headroom count. Go, or make the measurement the headline.
   - Gate 2, after Stage 1: a stable *and* specific direction, and positive controls that work. Go, or stop CAA and move to BiPO.
4. **Honest selection:** a two-phase screen on tune-select against shared sign-flip and random nulls, using a first-author objective specific to the paper. One pre-registered primary setting. The 10/26 numbers come from an untouched tune-confirm fold, next to prompting baselines brought forward from Stage 5.
5. **The gate (Stage 4) moves off the critical path:** after Update 1, and only if effects differ across papers.

Resulting shape: label-free split → Stage 0 → label + Gate 1 → Stage 1 + controls + Gate 2 → screen A/B on tune-select → generation + baselines + oracle on tune-confirm → Update 1 → pre-registration frozen → test once → optional gate.

Built this way, the project yields a defensible result whichever way steering turns out: a cue-controlled measurement of "recognised but not recalled", and a bounded, null-controlled answer to whether one shared direction moves it.