# Literature report 4: author and citation hallucination, eliciting hidden knowledge, and the closest work

**Source:** session B (16e4e147), 2026-10-08, background agent "Survey hidden-knowledge elicitation work" (report received 16:36 UTC; original file `ad3da4cc66a798c72.md` in a temporary folder). Copied in full on 2026-10-13; nothing in the report was changed or re-checked. Status of everything in it: literature notes, not decisions.

**What the agent was asked:** The agent was asked to read primary sources on citation and author hallucination (including Zhong et al. 2026 "Dreaming Up Authors" and Agrawal et al. 2024), hidden knowledge and recall vs recognition (Inside-Out, Orgad et al. 2025, generator-validator consistency, P(True)), black-box and sampling elicitation (SelfCheckGPT, self-consistency, recitation, generated-knowledge prompting), lens-based elicitation (Patchscopes, Future Lens), evidence on whether thinking modes help or hurt long-tail recall, and any 2025-2026 paper on facts a model recognises but cannot generate. Then, for our setup: the closest existing work and how we differ; methods that elicit hidden knowledge at test time without knowing the answer (cheap, sampling-based, or needing internals); whether thinking helps and whether to test Qwen3's thinking mode as a baseline; author-list specifics that matter; what a top-venue reviewer would find weak in a steering-only paper; research gaps. Limit about 1,800 words; mark anything unchecked as UNVERIFIED; create no files.

---

# Literature study: getting a model to generate author lists it recognizes but cannot recall

## Bottom line
- I found no published work that uses steering to make a model generate facts it recognizes but cannot recall. Zhong et al. mention activation interventions only as future work.
- 2026 papers agree that the bottleneck is recall, not storage (Calderon et al.; Gekhman et al., "Thinking to Recall"; Yang et al., "RL unlocks"). Thinking mode and RL each recover part of the gap, so reviewers will expect both as baselines.
- Zhong et al.'s multiple-choice (MC) test reports that 93.9% of recall failures are "recognized", but it had no options-only control. Our options-only result (36% correct both times, against 6% chance) suggests that figure is inflated, the choices-only effect shown by Balepur et al. 2024. This finding is a contribution in its own right.

## 1. Papers (verified unless marked UNVERIFIED)

**Author and citation hallucination**
- **Zhong, Yirga, Ma, Le, Hu 2026**, "Dreaming Up Authors: Factual Prevalence and LLM Hallucinations in Academic Authorship Attribution".
  - Source: anonymous-submission PDF on yifanhu.net, read in full (35 pages). EMNLP 2026 comes from the filename only, UNVERIFIED. No arXiv version found.
  - Setup: GPT-4o, DeepSeek-R1 and Claude Sonnet 4.5. Two names match when surname and first initial agree.
  - Recall: HR2 is above 0.98 at 0–2 citations. At 4,097+ citations it is 0.364 (GPT-4o), 0.362 (R1) and 0.169 (Claude).
  - MC test: GPT-4o, asked once, with random same-field teams as distractors and no title-hidden control. It reaches 78.9% chance-corrected accuracy even at 0–2 citations. The recognition–recall gap peaks (0.909) at 65–256 citations.
  - Qwen3-32B probes: the last prompt token predicts log citations (R²=0.615, layer 48) and mediates 67.3% of the citation–HR2 link. A probe after each generated name reaches AUROC 0.814, but AUPRC lift is only 1.019, because just 2.7% of names are true (we see 3%).
  - Name position: the first author is recalled best (GPT-4o miss rate 41.7%, against 70.5% for the 10th author).
  - List length: single-author papers get 2.5 names on average, 2.3 of them fabricated.
  - No intervention is tested.
- **Agrawal, Suzgun, Mackey, Kalai**, Findings EACL 2024, arXiv 2305.18248.
  - GPT-4 fabricated 46.8% of 1,000 computer-science references.
  - Asking for the authors several times and measuring overlap flags fakes (AUC 0.878). Asking "does this exist?" scores 0.887, and combining the two is best.
  - Limitation: detection only.
- **Niimi**, arXiv 2511.08877 (2025).
  - GPT-4.1 on 100 CS citations. Accuracy grows log-linearly with citations: it rises from about 90 and is near-verbatim by about 1,200.
  - Titles and first authors are learned first, co-authors later.
  - Limitation: tiny sample, one model.
- **Chen, Quan, Lin, Tang**, arXiv 2604.18880 (2026).
  - 9 open models, 108k references. The author field is the worst (3.4–13.3% correct), and reasoning distillation makes it worse.
  - Suppressing "field-hallucination neurons" in Qwen2.5-32B-Instruct raised author accuracy from 17.5% to 23.7% (random neurons: 15.3%).
  - Limitations: the task is topic → references; probes don't transfer across fields.
- **Algaba et al.**, Findings NAACL 2025, arXiv 2405.15739: generated references over-favour highly cited papers.
- **Kalai, Nachum, Vempala, Zhang**, arXiv 2509.04664 (2025): the share of facts seen once in training is a lower bound on the hallucination rate. Right/wrong grading rewards guessing.
- **Lindsey et al.**, Anthropic (2025).
  - "Known entity" features switch off a default "can't answer" circuit.
  - Asked for a paper by Karpathy, Claude 3.5 Haiku names the AlexNet paper: it knows the name but not the fact.

**Hidden knowledge; recall vs recognition**
- **Gekhman, Ben David, Orgad, Ofek, Belinkov, Szpektor, Herzig, Reichart**, COLM 2025, arXiv 2503.15299 ("Inside-Out").
  - Knowledge = the share of (correct, wrong) answer pairs ranked correctly, either internally (a hidden-state probe) or externally (token probabilities, P(True)).
  - Data: about 1,700 EntityQuestions items, including P50 (author), with 1,000 samples each.
  - Internal knowledge exceeds external by 40% relative.
  - For 9% of questions the probe ranks the gold answer first, yet 1,000 samples never produce it.
  - Re-ranking with the probe gives +12% relative over greedy. The gap persists on Qwen3-32B.
  - Limitation: single-answer facts.
- **Orgad et al.**, ICLR 2025, arXiv 2410.02707.
  - The truthfulness signal sits on the exact answer tokens. Probes transfer poorly across datasets.
  - Using the probe to choose among 30 samples gains 30–40 points on questions the model mostly gets wrong.
- **Calderon, Ben-David, Gekhman, Ofek, Yona**, arXiv 2602.14080 (2026), "Empty Shelves or Lost Keys?".
  - 13 models, no Qwen. A fact counts as "encoded" if the model completes it in a pretraining-like context.
  - Frontier models encode 95–98% of facts yet fail to recall 26–34% directly (11–12% with thinking). Thinking recovers 40–65% of those failures.
  - For Gemini-3-Pro the popularity gap is 21 points in recall but only 5 in encoding.
  - Reversed questions are no harder in MC form for 9 of 13 models.
  - Limitation: Wikipedia facts only.
- **Berglund et al.**, ICLR 2024, arXiv 2309.12288: GPT-4 answers 79% of questions in the trained direction but 33% when reversed.
- **Lin et al.**, NeurIPS 2024, arXiv 2410.18808: reversed questions succeed in MC form, where both entities are shown.
- **Balepur, Ravichander, Rudinger**, ACL 2024, arXiv 2402.12483: prompts showing only the answer options beat the majority baseline in 11 of 12 settings (up to +0.33).
- **Li, Shrivastava, Li, Hashimoto, Liang**, ICLR 2024, arXiv 2310.01846.
  - GPT-4's generated answers agree with its own validation of them only 76% of the time.
  - Fine-tuning for this agreement raised Alpaca-30B from 60% to 93% and improved generation by 16%.
- **Yang et al.**, arXiv 2605.07153 (2026).
  - RL with a right/wrong reward on one-hop QA, no chain of thought, gives about 27% relative gain. It works by moving probability onto answers the model already has.
  - Items whose answer never appears in 128 pre-RL samples (about 18% of the data) give about 83% of the gain.

**Black-box and sampling elicitation**
- **Kadavath et al.**, arXiv 2207.05221 (2022): P(True) is calibrated, and improves after the model sees its own samples.
- **Manakul, Liusie, Gales**, EMNLP 2023, arXiv 2303.08896 (SelfCheckGPT): disagreement between samples flags hallucinations.
- **Wang et al.**, ICLR 2023, arXiv 2203.11171: self-consistency gives +17.9% on GSM8K.
- **Sun, Wang, Tay, Yang, Zhou**, ICLR 2023, arXiv 2210.01296 (RECITE): recite a passage from memory, then answer. Gains on closed-book NQ, TriviaQA and HotpotQA.
- **Liu et al.**, ACL 2022, arXiv 2110.08387: generated-knowledge prompting; tested on commonsense only.
- **Dhuliawala et al.**, Findings ACL 2024, arXiv 2309.11495 (CoVe).
  - On Wikidata list questions, precision rises from 0.17 to 0.36, but correct items per answer fall from 0.59 to 0.38.
  - Verification removes wrong items; it does not add right ones.
- **Cywiński et al.**, arXiv 2510.01070 (2025): for secrets trained into a model, prefilling the answer beats logit lens and SAEs.

**Internals: lenses, probes, steering**
- **Ghandeharioun et al.**, ICML 2024, arXiv 2401.06102 (Patchscopes): fixes multi-hop errors, 19.6% → 50% (46 items).
- **Pal et al.**, CoNLL 2023, arXiv 2311.04897 (Future Lens): over 48% accuracy predicting later tokens from one GPT-J hidden state.
- **Chuang et al.**, ICLR 2024, arXiv 2309.03883 (DoLa): TruthfulQA +12–17 points.
- **Zhang et al.**, NeurIPS 2024, arXiv 2411.02433 (SLED): up to +20%.
- **Jiang et al.**, NAACL 2024, arXiv 2403.20009: on facts the model knows, wrong outputs lack the late-layer rise of the answer token. This detects errors with 88% accuracy.
- **Biran et al.**, EMNLP 2024, arXiv 2406.12775: a "back-patch" exists that fixes up to 66% of failed two-hop queries, but it is chosen knowing the answer.
- **Li et al.**, NeurIPS 2023, arXiv 2306.03341 (ITI): Alpaca on TruthfulQA, 32.5% → 65.1%.
- Other steering methods:
  - **Rimsky et al.**, ACL 2024 (CAA).
  - **Cao et al.**, NeurIPS 2024, arXiv 2406.00045 (BiPO).
  - **Wang et al.**, WWW 2025, arXiv 2406.00034 (ACT, which adapts steering strength).
  - **Lee et al.**, ICLR 2025, arXiv 2409.05907 (CAST, where a condition vector decides when to steer).
- **Ferrando, Obeso, Rajamanoharan, Nanda**, ICLR 2025, arXiv 2411.14257: found directions that track whether an entity is known. Steering along them makes models refuse known entities or hallucinate about unknown ones.
- **Gottesman & Geva**, EMNLP 2024, arXiv 2406.12673 (KEEN): a probe on the subject's hidden state predicts per-entity accuracy.
- **Obeso et al.**, arXiv 2509.03531 (2025): token-level probes for fabricated entities reach AUC 0.90, against 0.71 for semantic entropy (Llama-3.3-70B).
- Cautions:
  - **Wu et al.**, ICML 2025, arXiv 2501.17148 (AxBench): prompting beats fine-tuning, which beats steering.
  - **Tan et al.**, NeurIPS 2024, arXiv 2407.12404: how well steering works varies by input; on some datasets about 50% of inputs move the wrong way.
  - **Chang & Yasin**, arXiv 2505.22572 (2025): steering on SimpleQA (fully correct 0 → 13.1%, Gemma-2-2B), but each vector is built from that prompt's gold answer, so it is an oracle.

**Thinking and test-time compute**
- **Gekhman, Aharoni, Ofek, Geva, Reichart, Herzig**, arXiv 2603.09906 (2026), "Thinking to Recall".
  - Models: Gemini-2.5-Flash/Pro and Qwen3-32B.
  - Reasoning ON raises pass@k (k up to 100) on one-hop facts (SimpleQA-Verified; EntityQuestions including P50).
  - Part of the gain is extra computation (even dummy reasoning traces help). Part is "factual priming": recalling related facts helps reach the answer.
  - Traces containing hallucinated facts end correct less often (26.4% vs 41.4%). Preferring clean traces gives +12.2%.
- **Zhao, Hooi, Ng**, arXiv 2509.06861 (ICLR 2026 workshop).
  - Across 14 models, longer thinking rarely helps and often adds hallucinations.
  - Turning thinking on (vs off) does help: GPT-5 +21.3% on SimpleQA; Qwen3-8B has 47.1% fewer hallucinations.
- **Yao et al.**, arXiv 2505.23646 (2025): reasoning models trained with SFT then RL hallucinate less. Distillation-only or RL-only models hallucinate more.
- **Sprague et al.**, ICLR 2025, arXiv 2409.12183: chain of thought helps mainly on math and symbolic tasks.
- **o3 system card** (2025): PersonQA hallucination rate 0.33 (o3) and 0.48 (o4-mini), against 0.16 (o1).
- **DeepSeek-R1** (arXiv 2501.12948): SimpleQA 30.1, against 24.9 for V3.

## 2. For our setup

**Q1 Closest work.**
- Same idea:
  - Inside-Out: its probe knows answers that sampling never produces, but it only re-ranks.
  - Empty Shelves: recall is the bottleneck, and thinking is the remedy.
- Nearest method: ITI and CAA, but they steer toward truthfulness, not toward stored facts.
- Chen et al. 2026 is the only internal intervention on citation authors I found (+6 points, on a topic → references task).
- How we differ:
  - (a) Per-paper contrasts: same prompt, true list vs the model's own fabricated list.
  - (b) A recognized subset defined with a control for guessing.
  - (c) Citation bins give a dose axis.
  - (d) Answers are lists of 1–20 names, so gains must be split into M, H, U and name position.
  - (e) Title → authors is probably the reverse of the order in reference lists.

**Q2 Eliciting without knowing the answer.**
- Cheap, one pass, no internals needed:
  - Change the prompt format, or prefill the answer, e.g. BibTeX `title={…}, author={`.
  - Ask the model to recite the abstract first.
  - Turn thinking on.
- Needs sampling:
  - Vote per name across samples.
  - Agrawal-style consistency checks.
  - Re-rank samples by MC, P(True), PMI or log P(title | authors).
  - Limit: names never sampled (Inside-Out's 9%).
- Needs internals, one pass:
  - Layer-contrast decoding (DoLa, SLED).
  - Steering (CAA, ITI, BiPO, ACT), optionally gated as in CAST.
  - A probe that decides when to stop the list.
- Training baselines reviewers will expect: LoRA fine-tuning on the build lists, and RL with an HR2 reward (as in Yang 2026).

**Q3 Thinking.**
- For recall, the evidence mostly favours thinking ON: Calderon (recovers 40–65%), Gekhman 2026 (includes Qwen3-32B), Zhao (Qwen3-8B), and R1 beating V3.
- Against:
  - Longer thinking budgets add hallucinations.
  - o3 and o4-mini make more false claims.
  - Distillation-only models do worse, including on citation authors (Chen 2026).
- Recommendation: yes, run Qwen3-32B with thinking ON (same weights) as a baseline.
  - Report M, H, U and list length.
  - Add a run with thinking OFF plus a self-recited abstract, to separate priming from extra computation.
  - Try steering combined with thinking.

**Q4 Author-list specifics.**
- Matching: surname + initial gives free hits on common surnames (Wang, Li, Kim). Add a strict matching variant, and a chance baseline: the expected M of random same-field lists of the same length.
- Length: models over-generate, and longer lists raise M and H mechanically. Report M, H, U and length, not only HR2.
- Position: first authors are recovered first (Zhong, Niimi). Report recall by position; first-author recall alone is a clean secondary metric.
- Order: reference lists read "Authors. Title.", so title → authors is the reverse direction. Google Scholar and arXiv pages put the title first. Test both formats.
- Names: forcing Western order and initials loses information for East Asian names. Check which name groups gain.
- Recognition: true lists hang together (shared origins, co-author networks), so random same-field teams are easy to rule out. Add distractors that swap in real collaborators or change just one name.

**Q5 What a reviewer would see.**
- Weak points:
  1. Missing baselines: prompting, thinking, sampling + selection, DoLa, fine-tuning. AxBench found prompting beats steering.
  2. Tiny counts (70 true names) reported without confidence intervals.
  3. Gains in M that come only from longer lists.
  4. Leakage: authors shared between build and test papers, or steering that injects build-set names.
  5. No check on the unknown and already_right groups, or on general ability. Ferrando showed that forcing "known" causes fabrication.
  6. Shaky recognition labels.
  7. Only one model.
  8. No mechanism.
- What makes it strong:
  - Author-disjoint splits.
  - Gating that raises M on target papers without raising H on unknown ones.
  - Zero gain where the model cannot know (0–2 citations, papers after its training cutoff), and the largest gain where the gap peaks.
  - Names recovered that 100 samples never produce.
  - A second model family.
  - Gains that add on top of generate-then-select.

**Q6 Gaps we are placed to fill, with a one-line test each.**
1. Beyond the sampling limit (RL manages it; can steering?): count true names produced under steering that never appear in 100 unsteered samples at temperature 1.
2. Steering only when recognized: gate steering with a probe on the last prompt token that predicts "recognized". Compare M and H on target and unknown papers against always-on steering.
3. Stopping rule at each name: probe the separator before each name and stop the list at the first "fabricate". Compare H and M with Zhong's after-name probe.
4. Direction asymmetry: on the same papers, compare the question format, BibTeX prefill, APA-reference format, and an authors → title MC test.
5. Dose–response: apply one steering vector to all 13 citation bins and to post-cutoff papers, and fit bin × steering.
6. Is the prevalence direction the recall direction? Steer along a Zhong-style prevalence direction (from their last-prompt-token regression) vs the CAA vector; report their cosine and the change in M.
7. First-author cascade: prefill the true first author and measure co-author recall.
8. Choosing layers with the lens: correlate each paper's mid-layer rank of the gold first-name token (J-Lens) with its steering gain.

Non-arXiv sources: [Zhong et al. PDF](https://yifanhu.net/PUB/Factual_Prevalence_EMNLP_2026.pdf), [On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html), [o3 system card](https://cdn.openai.com/pdf/2221c875-02dc-4789-800b-e7758f3722c1/o3-and-o4-mini-system-card.pdf), [Zhao et al. workshop page](https://iclr.cc/virtual/2026/10021135), [CAA paper](https://aclanthology.org/2024.acl-long.828).

No project files were created or changed. To read the Zhong PDF I ran the project's `.venv` Python (pypdf) on the copy saved by the web fetch tool.
