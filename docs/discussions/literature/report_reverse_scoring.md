# Reverse scoring for author recall: has it been done? (agent report, 2026-10-19)

**Status:** Archived reference, not a decision. The user asked (2026-10-19) whether anyone has scored candidate
author lists in the "authors first" direction, P(title | "Authors (year).") instead of P(authors | title question).
The idea: reference lists put authors before titles, so asking title -> authors may be the reverse of the training
direction (the reversal curse), which would explain why the model recognises the true list in multiple choice but
cannot name it. One read-only research agent searched the web; its report is kept below in full. Labels: "read" =
the agent opened the paper, abstract or HTML; "read (summary)" = search-result summaries only; "recalled" = memory.
Nobody re-checked the papers afterwards.

## 1. Reversal curse
- Berglund et al. 2023, "The Reversal Curse", ICLR 2024, arXiv:2309.12288 (read, PDF text). Experiment 1: models
  fine-tuned on made-up facts; on reversed questions P(name | description) is no higher than a random name's.
  Experiment 2: real celebrities and their parents (pretraining facts): GPT-4 79% forward ("Who is Tom Cruise's
  mother?"), 33% reverse; Llama-1 base 7B-65B scored by the likelihood of the correct completion name the parent
  much better than the child (bars below 35%). Closeness: background; the strongest evidence that direction matters
  for pretraining facts; it compares likelihoods in both directions but never reranks candidates.
- Golovneva, Allen-Zhu, Weston, Sukhbaatar 2024, "Reverse Training to Nurse the Reversal Curse", arXiv:2403.13799
  (read, abstract): training on reversed text with whole entities; a training-side fix; background.
- Allen-Zhu & Li, "Physics of LMs 3.2: Knowledge Manipulation", ICLR 2025, arXiv:2309.14402 (read, abstract):
  inverse knowledge search is "virtually 0%" whatever the prompt, GPT-4 too; background.
- Lin, Fu et al. 2024, "Delving into the Reversal Curse", NeurIPS 2024, arXiv:2410.18808 (read (summary)):
  fine-tuned models answer "B is A" in multiple choice but fail it in open questions (recognition without recall),
  only when the name was the subject of the training text; with the description first, multiple choice fails too
  ("thinking bias" that starts from names). Closeness: partial overlap, the closest analysis of recognition vs
  generation under the curse; no reranking.
- Lv et al. 2024, EMNLP (BICO, arXiv:2311.07468), and Guo et al. 2024, Findings of ACL (arXiv:2403.00758) (read
  (summary)): training fixes; Guo et al. say inference-only fixes "can hardly" solve the curse.
- Kitouni et al. 2024, "Factorization Curse", arXiv:2406.05183 (read (summary)): background.

## 2. Noisy-channel and reverse-likelihood scoring
- Min, Lewis, Hajishirzi, Zettlemoyer 2022, ACL, arXiv:2108.04106 (read, abstract): P(input | label) for few-shot
  classification, more stable than direct scoring; classification only.
- Zou et al. 2021, KDD, "Inverse Prompting", arXiv:2103.10685 (read, abstract): reranks beam outputs by how well the
  text predicts the prompt back; Chinese poems and long-form QA, not entity recall.
- Sachan et al. 2022, EMNLP, "UPR", arXiv:2204.07496 (read (summary)): reranks retrieved passages by
  P(question | passage), no training, top-20 retrieval accuracy +6 to +18 points. Closeness: partial overlap (same
  maths, passages not closed-book answers).
- Echihabi & Marcu 2003, ACL P03-1003 (read (summary)): noisy-channel QA, picks the answer maximising
  P(Q | answer sentence) with a trained channel model.
- Holtzman et al. 2021, EMNLP, "Surface Form Competition", arXiv:2104.08315 (read, abstract): domain-conditional PMI
  corrects each option's prior; the main normalisation reference.
- LEDOM 2025, arXiv:2507.01335 (read (summary)): a reverse language model reranks reasoning chains.
- Yu et al. 2017, ICLR, "The Neural Noisy Channel"; Li et al. 2016, MMI reranking for dialogue (recalled): the
  channel term needs a tuned weight lambda.
- Not found: channel or reverse-likelihood scoring applied to closed-book recall of entities or facts.

## 3. LLM recall of authors and citations
- "Dreaming Up Authors" (anonymous EMNLP 2026 submission; yifanhu.net/PUB/Factual_Prevalence_EMNLP_2026.pdf) (read
  (summary)): 1.92M papers, hallucination above 98% for rarely cited papers; nothing on direction.
- Chen, Quan, Lin, Tang 2026, arXiv:2604.18880 (read, abstract): 9 models, 108,000 generated references; author names
  are the field most often wrong; "citation style has no measurable effect"; hallucination-related neurons in
  Qwen2.5-32B; no reverse direction.
- Agrawal, Suzgun, Mackey, Kalai 2023, arXiv:2305.18248 (read, abstract): asks for the authors of a generated
  reference and checks consistency to detect made-up references; verification, not reranking.
- "Hierarchical Memorization ... Citation Generation", arXiv:2511.08877 (read (summary)): GPT-4.1, 100 citations;
  titles and first authors memorised first (r = 0.60 and 0.50); co-authors accurate only at high citation counts;
  argues co-author lists appear mostly inside reference lists.
- REASONS, arXiv:2405.02228 (read (summary)): background.
- Not found: work that asks title -> authors in reference-list order, or scores P(title | authors).

## 4. The gap between recognising and recalling
- Calderon, Ben-David, Gekhman, Ofek, Yona 2026, arXiv:2602.14080 (read, HTML): 13 LLMs, about 4M answers,
  WikiProfile; reverse questions (ask for the subject) are harder in open answers (GPT-5 82.9% direct, 74% reverse)
  but not in multiple-choice verification (easier for 9 models, about equal for 4); the failure is in recall, not a
  missing association; "thinking" narrows the gap. Closeness: partial overlap (ties the gap to direction; tests no
  reformulation or reranking).
- Gekhman et al. 2025, "Inside-Out", COLM 2025, arXiv:2503.15299 (read, abstract): the model ranks answers better
  internally than it states them (average relative gap 40%); some right answers never appear in 1,000 samples.
- Gekhman et al. 2026, "Thinking to Recall", COLM 2026, arXiv:2603.09906 (read (summary)): reasoning recovers facts
  on SimpleQA and EntityQuestions (computational buffer, factual priming); direction not studied.

## Verdict (the agent's)
- (a) Not found after about 15 searches: nobody reranks candidate answers (authors or other entities) in closed book
  by P(title or description | candidate). Close: UPR (same maths, passages), Berglund (likelihood both ways), Lin et
  al. and Calderon et al. (recognition vs generation by direction).
- (b) New for us: an inference-only fix aimed at the reversal curse for pretraining facts (long-tail authorship); a
  test, per citation bin, of whether "authors first" is the learned direction; a link between our multiple-choice
  recognition and the forward likelihood.
- (c) Risks: (1) titles also precede authors in much training text (paper headers, arXiv pages, Scholar listings;
  the agent's inference), so title -> authors may not be reversed for many papers; (2) Lin et al.: recognition after
  the curse needs names-first training text, so the effect will vary by paper; (3) Calderon et al.: the direction gap
  is about 9 points and thinking closes much of it; (4) Chen et al.: citation style does not change hallucination;
  (5) the title is the same for all 20 candidates, so log P(title | A) ranks like PMI(title; A) (title frequency and
  length cancel) but not topic fit: a same-field or prolific team can make the title likely; add the control
  P(title | A) - P(title | A with the authors shuffled) and check the PMI_DC / lambda-weighted form; (6) generating
  candidates is still limited by the curse: reranking cannot rescue a list that was never generated.
- (d) Cheap check (inferred, no generation), on the gap stage's candidates (the true list + 19 real teams, all 9,108
  papers): score log P(title | "Authors (year). ") for the 20 lists; compare its top-1 rate with the forward 38.1%,
  per citation bin, and with the multiple-choice score and the margins; add a title-first variant ("Title. Authors")
  to separate direction from format; add the shuffled-authors control. Cost about one forward pass per candidate,
  like the gap run.
