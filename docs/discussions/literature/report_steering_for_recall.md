# Literature report 2: steering for factual recall, conditional steering, and why steering fails

**Source:** session B (16e4e147), 2026-10-08, background agent "Survey factuality steering methods" (report received 16:37 UTC; original file `a6b163bb11ac1e8e0.md` in a temporary folder). Copied in full on 2026-10-13; nothing in the report was changed or re-checked. Status of everything in it: literature notes, not decisions.

**What the agent was asked:** The agent was asked to read primary sources on steering for factuality and knowledge elicitation (ITI, NL-ITI, Truth Forest, ACT, LITO, TruthX, SADI), conditional and adaptive steering (CAST), steering directions and their reliability (CAA, mean-centring, the refusal direction, Tan et al. 2024, Braun et al. 2025, Im & Li 2025), learned interventions (ReFT, spectral editing, SpARE), decoding-time baselines (DoLa, SLED, contrastive decoding), and any 2024-2026 work that steers recall of specific facts, or reports that steering does not help. For each paper: what is intervened, how the direction and the strength or condition are set, datasets and key numbers, limitations. Then, for our setup: has steering ever improved open-ended recall of specific facts; how gated methods decide when and how hard to steer; what predicts whether a vector works and how to measure it before generation sweeps; reported failure modes; the baselines a reviewer would expect; a feasibility check of gated retrieve-vs-fabricate steering; research gaps. Limit about 1,800 words; mark anything unchecked as UNVERIFIED; create no files.

---

# Steering for factual recall: literature check for the Qwen3-32B author-recall project

All IDs are arxiv.org/abs/<id>. I checked each against its arXiv or proceedings page on 2026-10-08. Entries with no venue are arXiv preprints; the 2026 ones are not peer-reviewed. Numbers are as each paper reports them. "DiM" means difference of means.

## Bottom line
- **No verified paper shows activation steering improving open-ended recall of long-tail facts** the model fails to produce. Truthfulness-steering gains come from TruthfulQA, where "I have no comment" counts as true. On closed-book QA the gains are about zero or negative.
- Steering helps only when the fact can be shown to be reachable another way (another language, or a refusal trained into the model).
- Two 2026 preprints find that probe directions **detect hallucinations but do not correct them**.
- Reviewers will expect thinking mode, sample-then-verify and probe reranking as baselines.

## 1. Papers
**Truthfulness steering**
- **ITI**, Li et al. 2023, NeurIPS, 2306.03341.
  - Steers the top-K attention heads ranked by probe accuracy, along the mass-mean-shift direction (it beat the probe-weight and CCS directions).
  - Adds α·σ at every generated token, with K=48 and α=15.
  - Alpaca True*Info 32.5→65.1 (KL 0.61). True*Info follows an inverted U as α grows, and more answers become "no comment".
  - NQ and TriviaQA were tested only by likelihood ranking, not generation: 46.6→51.3 and 89.6→91.1.
- **Variants.**
  - NL-ITI (Hoscilowicz et al. 2024, Interspeech, 2403.18680): MLP probes over several tokens; MC1 36.4 (ITI)→50.2.
  - Truth Forest (Chen et al. 2024, AAAI, 2312.17484): orthogonal probes; True 40.8→74.5, but NQ MC1 only 43.9→44.3.
  - SEA (Qiu et al. 2024, NeurIPS, 2405.09719): spectral editing of MLP outputs; MC1 +2.5. The nonlinear version lowers NQ by 7.9%.
- **ACT**, Wang et al. 2025, WWW, 2406.00034. Several head vectors from K-means clusters; strength α(1−p_probe+β). True*Info +19% to +142% relative.
- **LITO**, Fatahi Bayat et al. 2024, Findings ACL, 2405.00301. Runs ITI at five strengths, and an LSTM picks one answer or abstains. On NQ, TA=√(truth·acc) goes 29.2→38.8 (ITI alone 31.7). Accuracy stays within 5% of ITI in 16 of 20 settings, so most of the gain is abstention.
- **TruthX**, Zhang, Yu, Feng 2024, ACL, 2402.17811. An autoencoder edits activations in a learned "truthful" space. True*Info 31.9→65.5, but TriviaQA multiple choice only 66.75→66.79. The authors say it "cannot create new knowledge".
- **SADI**, Wang, Yang, Peng 2025, ICLR, 2410.12299. Masks the top-K contrast elements and sets A′=A+δ(A⊙M), so the vector depends on the input. Zero-shot TriviaQA EM 41.6→44.0 (ITI 42.8, CAA 43.2). **This is the only gain in open-generation recall I found.**
- **TruthFlow**, Wang et al. 2025, ICML, 2502.04556. Flow matching produces a separate vector for each query. TruthfulQA +5 to +15; NQ 57.8→58.0, TriviaQA 64.0→64.9.

**Conditional and adaptive steering**
- **CAST**, Lee et al. 2025, ICLR, 2409.05907.
  - The condition vector is the first principal component of mean-centred, token-averaged prompt states.
  - It steers when cos(h, proj_c h) crosses a threshold θ. The layer, θ and comparison side come from grid search, and conditions combine with OR.
  - On Qwen-1.5, harmful refusal rose 45.8→90.7% while harmless refusal went only 0.0→2.2%. Steering without the condition refused 96.4% of harmless prompts.
  - Thresholds differ between models.
- **FASB**, Cheng, Gan et al. 2025, NeurIPS, 2508.17621. Head probes run during generation. It steers when p>β, with strength p·α, and backs up about 10 tokens. Llama2-7B-chat True*Info 66.5→80.6 (ITI 76.1), but Info falls 99.5→85.8.
- **AdaSteer**, Zhao et al. 2025, EMNLP, 2504.09466. Strength per input comes from logistic regression on projections. It reports CAST's AlpacaEval score at 37.8 vs 50.0, so gating still costs something.
- **SpARE**, Zhao et al. 2025, NAACL, 2410.15999. Edits SAE latents only after a conflict probe fires. It chooses between context and memory; it does not improve recall.

**Directions and reliability**
- **CAA**, Rimsky et al. 2024, ACL, 2312.06681. Residual DiM at the A/B answer letter, added at all generated positions. MMLU 0.63→0.57–0.65; output quality drops at large multipliers.
- **Refusal direction**, Arditi et al. 2024, NeurIPS, 2406.11717. The DiM is chosen by bypass/induce scores with KL<0.1 and layer<0.8L. Removing it costs 1.0–3.5 TruthfulQA points.
- **Mean-centring**, Jorgensen et al. 2023, 2312.03813 (venue UNVERIFIED).
- **Tan et al. 2024**, NeurIPS, 2407.12404, about 40 CAA datasets.
  - How much each input moves under steering varies widely and is often bimodal.
  - In some datasets about half the inputs move the wrong way ("anti-steerable").
  - A/B and Yes/No position biases matter.
  - Whether a behaviour can be steered depends mostly on the dataset, not the model (cross-model ρ=0.77).
- **Braun et al. 2025**, ICLR-25 workshop, 2505.22637. About one third of samples move the wrong way. Two things predict success: whether the per-pair differences point the same way (cosine), and how well the two classes separate along the direction (d′).
- **Im & Li 2025**, 2502.02716 (venue UNVERIFIED). The mean of differences is optimal under their objective and beats PCA and classifier directions.
- **Marks & Tegmark 2024**, COLM, 2310.06824: DiM directions are the most causal.
- **LoFiT**, Yin et al. 2024, NeurIPS, 2406.01563: heads chosen by probe accuracy do worse than learned head selection.
- **AxBench**, Wu et al. 2025, ICML, 2501.17148: prompting beats finetuning, which beats steering.
- **Steering off Course**, Da Silva et al. 2025, ACL, 2504.04635: DoLa helps only 3 of 10 models; Qwen2-72B MC1 0.44→0.39.
- **Braun et al. 2025b**, 2505.24859 (venue UNVERIFIED): strong steering causes repetition and hallucination.
- **ReFT** (NeurIPS 2024, 2404.03592) and **BiPO** (NeurIPS 2024, 2406.00045; I did not extract its numbers) report no open-ended recall results.

**Decoding methods**
- **DoLa**, Chuang et al. 2024, ICLR, 2309.03883: TruthfulQA +12 to +17 points on LLaMA-1.
- **SLED**, Zhang et al. 2024, NeurIPS, 2411.02433: Llama-2-7B-Chat FACTOR 56.8→65.2.
- **Contrastive decoding**, Li et al. 2023, ACL, 2210.15097: built for fluency, not facts.
- **DeCoRe**, Gema et al. 2025, Findings EMNLP, 2410.18860. Closed-book EM for Llama3-8B-Instruct:

| Dataset | Greedy | ITI | DoLa |
|---|---|---|---|
| TriviaQA | 56.6 | 48.4 | 56.6 |
| PopQA | 26.6 | 15.6 | 26.6 |
| NQ | 29.0 | 22.1 | 29.2 |

  At 70B, contrastive decoding lowers PopQA 40.6→37.0.
- **CoVe**, Dhuliawala et al. 2024, Findings ACL, 2309.11495. On list questions, precision rose 0.17→0.36, but true entities per answer fell 0.59→0.38.
- **Integrative Decoding**, Cheng et al. 2025, ICLR, 2410.01556: Biographies +15.4%.

**Knowledge access and probes**
- **Inside-Out**, Gekhman et al. 2025, COLM, 2503.15299.
  - Probes find about 40% more knowledge than the model's outputs show.
  - For 9% of questions the right answer is ranked first internally but never appears in 1,000 samples.
  - Reranking samples with the probe gains 12.1% relative.
  - The data include the author relation.
- **Empty Shelves or Lost Keys**, Calderon et al. 2026, 2602.14080.
  - Frontier models encode 95–98% of facts but fail to recall 26–34%.
  - Reverse-direction questions are harder to recall but no harder in multiple choice.
  - Thinking recovers 40–65% of the unrecalled facts, more for rare ones.
- **Orgad et al. 2025**, ICLR, 2410.02707.
  - The signal is strongest at the exact answer token (AUC 0.85 vs 0.71 at the last token).
  - Detectors do not transfer between tasks.
  - Using the probe to pick among 30 samples gains 30–40 points on some error types.
- **Ferrando et al. 2025**, ICLR, 2411.14257. Steering with the "unknown entity" latent makes the model refuse about 100% of questions about known entities. The "known entity" latent makes it invent attributes for unknown ones.
- **Obeso et al. 2025**, 2509.03531: probes on entity tokens reach AUC 0.90.
- **Tamoyan et al. 2025**, 2505.21399: features read before generation predict recall with accuracy 0.82.
- **Roy et al. 2026**, 2604.13068. Steered along the probe direction at one layer and position, on TriviaQA with 7 models up to 7B. It fixed 0 answers in all 42 configurations, and output confidence detected errors better than the probe.
- **Galeone et al. 2026**, 2606.24952: detection AUC 1.0, yet the detection direction is about 83° away from the refusal (control) direction.
- **Paths Not Taken**, Lu et al. 2025, EMNLP, 2505.20546: steering vectors raise Chinese recall 2.4→41.8%.
- **Casademunt et al. 2026**, 2603.05494. On facts Qwen3-32B was trained to suppress, DiM steering raised facts mentioned 44.9→61.8%, but few-shot prompting reached 72.3%.
- **Fusion Steering**, 2505.22572: SimpleQA 3.5→25.4%, but its vectors are built from the gold answer.

## 2. Answers for your setup
**Q1.** There are essentially no gains for long-tail facts.
- SADI gains 2.4 EM on popular TriviaQA questions.
- ITI loses 7–11 EM at 8B and 1–1.5 at 70B.
- Roy et al. fixed nothing.
- No steering paper splits its results by popularity.

Large gains (+17 to +39 points) appear only where access is blocked but the fact is reachable another way. That is what your "recognized" group assumes, so a positive result would be new.

**Q2.** The papers decide when and how hard to steer in five ways:
- a cosine threshold (CAST);
- a probe threshold, with strength proportional to the probe and backtracking (FASB, and ACT for strength);
- strength from regression (AdaSteer);
- picking among several strengths (LITO);
- a vector built from the input itself (SADI).

Gating clearly protects unaffected inputs for refusal (2.2% vs 96.4% harmless refusals). For truthfulness the protection is modest (Info 85.8 vs 80.6). No paper has measured whether already-correct factual recall survives steering, so your sanity group would be the first test.

**Q3. Checks before running any generation sweep.**
1. Per layer: cos(Δᵢ, v̄), the share of pairs with negative projection, and held-out d′ and AUROC, with folds grouped by paper.
2. How well v_MC, v_open and v_BiPO agree, and whether the directions before and after the model commits to a name agree.
3. Separate vectors from contrasts where the true answer is "A" and where it is "B" (to catch letter bias).
4. Per item, with teacher forcing: Δlog p(gold list) − Δlog p(own fabricated list). Also check KL<0.1 on neutral text.
5. The rank of each gold name's first token at the decision points.

Only sweep configurations that pass all five.

**Q4. Failure modes reported, and how they were measured.**
- Abstention or uninformative answers, measured with the GPT-judge Info score.
- Confident fabrication (Ferrando).
- Refusal (Ferrando, Arditi).
- Lost fluency or capability, measured with CE/KL, perplexity, MMLU and closed-book EM.
- Unreliability, measured as the share of anti-steerable samples.

Report M, H and U separately, plus repeated names, empty answers and sanity-group M. HR2 equals 1 whenever M=0, so it cannot show a drop in fabrications.

**Q5. Baselines a reviewer will expect.**
- Greedy decoding, thinking mode on, and caution or few-shot prompts.
- Self-consistency at the level of individual names.
- CoVe-style checking, using your own MC check as the validator.
- Probe reranking of sampled answers.
- DoLa and SLED; ITI and CAA.

Based on the results above, expect DoLa, ITI and CAA to give about zero. The hardest to beat should be thinking (40–65% of unrecalled facts recovered, in frontier models) and reranking (+12.1% relative).

**Q6. Feasibility of gated retrieve-vs-fabricate steering.**
For it: a signal exists before generation, gating protects inputs you don't want changed, and DiM is the most causal direction.

Against it:
- detecting is not the same as controlling (Roy, Galeone);
- the signal is strongest after the model commits to a name (Orgad);
- pushing toward "familiarity" can cause confident fabrication (Ferrando);
- steering cannot create a missing title→author link;
- the target group has only 70 true names.

Risks and fixes:
1. **Confound with how familiar the paper is.** Use pairs inside the same answer (572 mixed answers), fold by paper, and require the probe to beat citation-bin and output-entropy baselines by at least 0.05 AUC.
2. **Fabrication runs on once it starts.** Control for the name's position and whether the previous name was correct.
3. **Label noise.** Audit 100 labels by hand.
4. **The direction may just encode confidence.** Require that H does not rise in the negative group, and test the negated vector.
5. **The gate fires on nearly every target name.** Make sanity M the main side-effect metric.
6. **Pushing at a single position may be too weak.** Compare "back up and resample" with "stop the list".
7. **Probe accuracy is a weak way to pick ITI heads.** Rank heads by patching effect instead.
8. **AUC alone is not a go signal.** Add a causal check: −v should lower sanity M.

## 3. Gaps and bold ideas
1. **Are failures "lost keys" (stored but not reached) or "empty shelves" (not stored), by citation bin?** Test: compare gold-name rank, recognition and recall in each bin.
2. **Recognition may use the reverse link (author→title).** Test: if "which paper did X write" succeeds where title→author fails, steering cannot help.
3. **A vector distilled from thinking mode.** Test: take the DiM between thinking-on and thinking-off states at the start of the answer, and add it with thinking off.
4. **Title-contrastive decoding**, which your hidden-title control makes possible. Test: score names by log p(name|title) − λ·log p(name|title hidden).
5. **Self-verification.** Test: keep only sampled names that the model's own MC check accepts, at equal compute.
6. **Steering gain against how widely the fact appears.** Test: run the best vector across all 13 citation bins.
7. **Predicting the gain for each paper.** Test: Spearman correlation between the projection before steering and ΔM.

UNVERIFIED: venues for mean-centring, Im & Li and Braun 2025b; BiPO numbers not extracted. For Roy et al. I only had text pulled roughly from the PDF; it is a small-scale preprint.
