# Analysis plan: what we look at in each run, and what it showed

Decided with the user on 2026-10-15. One entry per analysis: the question, why it matters (which decision or
claim it informs), the runs it reads, how it is computed, where its output goes, its state and its conclusion.
The conclusion is written here, under its entry, with numbers, the run id and the label verified (computed from
a run) or inferred; a conclusion that changes a research decision also gets a line in docs/decisions.md.

- Code: src/elm/stages/analysis/ (open_answers.py: A-C; mc.py: D; vector_states.py: E4; steer_partial.py: E5), written 2026-10-15; it reads
  other stages only through their results.py and re-scores every open answer with today's panel, whose values every
  table uses (the filter files store the counts but not the names behind them; run.json counts the answers whose
  stored m, h, u, hr2 differ from today's panel: 0 unless the scorer changed since the run, and then a label run
  built from the stored counts would differ from D4 by about that many papers).
- Config of the first run: config/experiments/analysis_v3_step1.yaml (the A100 Step 1 run, A2 against the 10/5 run).
- Command: `.venv/bin/python scripts/analysis/run.py --exp config/experiments/analysis_<name>.yaml`
- Output: data/runs/analysis/<date>_<model>_<name>/ (one csv per entry id, examples.md with raw answers,
  README.md, run.json with the runs read and their sha256).

States: planned, done (output exists), concluded (conclusion written below).

## A. The research goal: how much the model holds but cannot say

| Id | Question | Why | Reads | How | State |
|---|---|---|---|---|---|
| A1 | Per citation bin: the share of papers with at least one true author named (M >= 1), and the shares of R0 (M = 0), R1 (M >= 1, HR2 > 0.5), R2 (HR2 <= 0.5); mean M, H, U, Info, Truth | the long-tail baseline of the original weights: the "cannot say" papers are the ones steering must help | Step 1 open answers | panel columns per paper, grouped by `citation_bin` and overall | planned |
| A2 | The same papers answered through OpenRouter on 10/5 (data/runs/filter/2026-10-05_qwen3-32b_full/): the share with the same recall level, the share with identical text, the transition table R0/R1/R2 (10/5) x R0/R1/R2 (today) | whether the OpenRouter numbers (split v1, earlier team reports) can still be quoted; the 10/8 trial on 100 papers gave 11% identical text and 91% the same strict group | today's run and the 10/5 run | join on paper_id | planned |

## B. What the model does when it does not know

| Id | Question | Why | Reads | How | State |
|---|---|---|---|---|---|
| B1 | Refusals vs made-up names: the share of answers per `parse_class`; the mean number of names; per bin | the baseline for the rival explanation "steering only makes the model name more people" | Step 1 open answers | `parse_class`, `n_names` | planned |
| B2 | The made-up names written most often across papers (e.g. 10/5, paper e7f41e22: "James A. Hamilton; Sarah L. Thompson; Michael R. Johnson" for a team of 11 Dutch authors) | default names are an artifact a steering vector could push toward | Step 1 open answers | count `hallucinated` names over papers; top 50 with the number of papers | planned |
| B3 | Near misses: a made-up name whose surname is a true author's surname with another initial or first name | evidence of a stored but blurred memory, the phenomenon the project is about | Step 1 open answers | surname of each `hallucinated` name against the surnames of `unretrieved`; per bin | planned |
| B4 | Where the true authors appear: the share whose first name is the first true author (`fa1`) vs any true author (`first_is_any_true`); the position of each matched name in the model's list and in the true list | whether recall starts from the first author (asked by the user, 2026-10-13) | Step 1 open answers | `fa1`, `first_is_any_true`, `names`, `matched` | planned |

## C. Data quality of Step 1

| Id | Question | Why | Reads | How | State |
|---|---|---|---|---|---|
| C1 | The share of answers cut at 96 tokens, per team size (1, 2-3, 4-8, 9-20 authors) | if large teams are cut, Info is underestimated for them and max_new_tokens should grow | Step 1 open answers | `finish_reason`, `n_tokens`, `n_authors` | planned |
| C2 | The share of answers that end with the end-of-turn token | the open point "are the stop ids right" (HANDOFF) | Step 1 open answers | `finish_reason` | planned |
| C3 | Batched vs one at a time: the share of the 400 re-answered papers whose text changed, and whether their recall level changed | whether batch 16 changes answers (the A100 run has the noise re-run; the H200 speed test checks the H200) | open_results_noise.jsonl | `changed`; recall level of both texts | planned |

## D. Recognition (the multiple choice) and the groups

| Id | Question | Why | Reads | How | State |
|---|---|---|---|---|---|
| D1 | Per bin: the share of papers passing the team question (a >= 3 of 4 orders, a = 4), and the mean probability of the true option | how much the model recognises in the long tail | Step 1 multiple choice | per paper over the 4 orders | planned |
| D2 | Letter bias: the share of each chosen letter over all orders, and the accuracy per position of the true list | a model that prefers a letter passes some orders by chance | Step 1 multiple choice | `chosen`, `correct_label` | planned |
| D3 | team vs team_b on the 500 sampled papers: agreement of pass/fail, kappa | how far "recognised" depends on the false lists drawn | Step 1 multiple choice | per paper, both kinds | planned |
| D4 | The known group (named target before 2026-10-18): papers that pass the multiple choice and cannot say the authors (R0 or R1), per bin, with examples | the size of the population steering works on | open answers and multiple choice | the label stage's rule (plan_v3.md 1.3-1.5) | planned |

## E. Steering

| Id | Question | Result | State |
|---|---|---|---|
| E1 | The first pilot, source c_low (steer/2026-10-15_qwen3-32b_v3_pilot_c_low; 48 settings = mean/median/pca x layers 16/24/32 x 1 and 2 times the natural norm, 70 tune papers): does any setting raise Info on the 40 known papers beyond the controls? | No. Baseline on the known papers: Info 0.027, M 0.10, H 4.25, 4.35 names. No real setting raised Info or M; the largest changes were drops of 0.012 Info at the strongest settings, within the controls' range; the 10 recalled papers' answers did not change at all (Info 0.914 before and after). The pushes were inside the noise: the natural norm of the C1 mean vector is 0.0008 (L16), 0.059 (L24), 0.057 (L32) of the typical hidden-state norm, and at the strongest setting half of the answers were identical to the baseline, while batching alone changes 45% of texts (C3). (verified, 2026-10-15) | concluded: the strength grid of the pilot was too weak; next the strength sweep (steer_v3_pilot_strength.yaml: 4-32 times the natural norm at layers 24 and 32) |
| E3 | The strength sweep, source c_low (steer/2026-10-15_qwen3-32b_v3_pilot_strength_c_low): mean and pca vectors at layers 24 and 32, 4 / 8 / 16 / 32 x the natural norm (about 24% to 190% of the hidden state), same 70 papers and controls | The pushes now act: the share of answers identical to the no-push answer falls from 30-39% (4x) to 0% (32x); at 32x generation breaks (70-81% of answers are no longer a clean list, 12-16 names, mostly made up). But no setting raises M on the 40 known papers above the no-push 0.10 (best: 0.10; most 0.025-0.075, inside the random and shuffled controls' 0.000-0.175). One Info value stands out (pca L24 32x: 0.037 vs controls 0.000-0.013, z +6.3) but rests on 2 papers with M 0.05, so it is noise until replicated. Recalled papers lose with strength (Info 0.914 -> 0.45-0.79 at 32x), and the real vectors harm them less than random directions of the same norm (z +1 to +5). Unknown papers do not move. (verified, 2026-10-15) | concluded for c_low mean/pca at L24/L32 with this push position: strength is not the reason for the null. Next: rival explanations (the vector may encode 'the answer the model believes', not retrieval; the push position; 40 known papers detect only large effects; c_low's low-bin labels are preference-driven), tested with other sources (b, a, c_high), other positions and more known tune papers |
| E4 | Does the C1 direction mean "the answer is the true list" or "the answer is the option the model picks"? On known papers both coincide; they differ on unknown tune papers whose multiple choice chose the same false team in >= 3 orders. Separation of the stored tune contrasts per subset (known / those unknown papers / other unknown papers; e4.csv subsets `known`, `unknown_same_false_team`, `unknown_other`), every layer, every stored vector, bootstrap interval (config/experiments/analysis_v3_belief.yaml, CPU job on the cluster: states_tune.pt is not in git). Limit: the stored contrasts average the picked false team with the two the model did not pick, so a "what I pick" effect is diluted; a clean test needs the contrast against the picked team alone (a small GPU job) | analysis/2026-10-17_qwen3-32b_v3-belief (CPU job 11177011, 2.5 min): 566 tune known papers, 94 unknown tune papers that chose the same false team in >= 3 orders, 106 other unknown tune papers. Mean vector, L24 / L32, source c_low: known 0.93 / 0.93 (95% interval 0.91-0.95); same-false-team unknown papers 0.54 / 0.54 (0.44-0.64); other unknown papers 0.62 / 0.64 (0.53-0.74); label-shuffled vectors 0.47-0.54 on average (single ones 0.38-0.65). Mean projection: known 7.6-8.2, same-false-team unknown papers 0.66-0.73, other unknown papers 1.3-1.4. b and c_mid give the same numbers to two decimals: their mean vectors have cosine 0.993-1.000 with c_low at L24, L32 and L48 (0.15-0.81 at L16). (verified, 2026-10-18) | inconclusive: the same-false-team unknown papers sit lower than the other unknown papers (as "what I pick" predicts) but not below 0.5 and the intervals overlap; with the false lists averaged the test is too weak. Ruled out: a strong "what I pick" direction (it would put them clearly under 0.5). Next: the per-list contrast against the picked false team only (a small GPU job, not written). Also: at L24+ the low-, mid- and all-bin sources give one direction, so steering them separately at these layers tests the same vector |
| E2 | The same pilot with source b (steer/2026-10-15_qwen3-32b_v3_pilot_b, natural norms 0.0008 / 0.091 / 0.087 at L16 / L24 / L32) | The same: no rise of Info or M on the 40 known papers (0.027 -> 0.015-0.027, z down to -4.8 at L32 for the drops), unknown and recalled papers' answers unchanged in Info and M; H moved within the controls' range. (verified, 2026-10-15) | concluded: two sources, same null at 1-2 x; the strength sweep decides whether the pushes were simply too weak |
| E5 | A partial look at the steering run of known + notsure + recalled (steer/2026-10-18_qwen3-32b_full2_knr, 4 shards, still running; user, 2026-10-18): on the cells finished in every shard, does any real vector raise Info or M beyond its controls, and do the controls' effects change with the layer (the check before the controls of the layers within 2 are pooled, docs/experiment_design.md step 5)? Per finished setting the paired effect on info, m, h, n_names (all tune papers and per group); per real vector of a finished cell its rank among the cell's 5 controls and among the pooled controls of the same strength (25 once the 5 layers are finished); the controls per layer (config/experiments/analysis_steer_partial_full2_knr.yaml, CPU job on the cluster: the rows are in the clone only). A look while the run goes: no conclusion, tune ranks and test confirms | one analysis run per look, listed with its findings in e5_steer_partial.md (11 looks so far: analysis/2026-10-18_qwen3-32b_steer-partial-full2_knr to analysis/2026-10-19_qwen3-32b_steer-partial-full2_knr-L28; from now on named by the layers each look adds, e.g. steer-partial-full2_knr-L28) | current (11 looks, 72 of 384 cells, layers 0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56): only layer 24 shows the vectors above their controls on known M at 2x and 16x (+0.03 to +0.04 per paper, baseline 0.078) with fewer names written; its neighbours 20 and 28 do not, they share only a small gap at 8x with 24 (+0.01 to +0.02 per paper over the best control); shallow layers do nothing, layers 40+ either raise M only by more names (40) or break the answers (48, 56); recalled papers lose names under pushes at 24+; over 72 cells 53 of 288 vectors above all controls (chance 48); not yet: per-paper spread, paired bootstrap; details per look: e5_steer_partial.md |

Planned when the first steer run exists (the pilot, config/experiments/steer_v3_pilot.yaml): per setting the
change of M, H, Info and the number of names on known, unknown and recalled papers, against the random and
shuffled controls; the papers that changed most, with their answers before and after.

## F. Open design questions for the main experiment (user, 2026-10-15; decided after the meeting)

| Id | Question | What today's data says | Candidate |
|---|---|---|---|
| F1 | The recognition label: the 0-2 bin passes 38.6% under `group` (a >= 3) and 25.5% under `group_tight` (a = 4 and p_true >= 0.5), both far above the 10% floor of plan 1.4; a fixed team preference alone gives 25% strong passes | label/2026-10-15_qwen3-32b_v3_pilot (verified) | ask team_b for every paper (about 36,000 letter questions, about 1.5 h on an A100) and label "strong in both draws": on the 500 sampled papers it passes 7.7% of the 0-2 bin (3 of 39; chance under a team preference 1/16 = 6.3%) and 95% of the 4097+ bin (36 of 38) |
| F2 | A looser label (a >= 2) as a vector source: by independent guessing 26% of the papers the model does not recognise would pass it, so it was not used; a = 2 is "uncertain" | 0-2 bin: a = 2 in 17% of papers, a = 3 in 13%, a = 4 in 25.5% | a later vector-source variant, not in the pilot |
| F3 | Vector sources as an experiment variable (the pilot of 2026-10-15): a. every known paper of `group`, b. every known paper of `group_tight`, c. the known papers of `group_tight` per bin group (0-32, 33-512, 513+); every source tested on the same tune papers of all bins, reported per bin | configs vectors_v3_pilot_a / _b / _c_low / _c_mid / _c_high.yaml (`papers.group_column`, `papers.bins`), steer_v3_pilot.yaml once per vectors run (`--vectors-runs`, `--tag v3_pilot_<source>`) | later: a >= 2 source (F2), a "strong in both draws" source (F1) |
