# Survey F (2026-11-26): prompt-side methods for getting stored facts out of a frozen model

**Status:** literature notes from one research agent, not decisions. Nothing here was run on our data.

**Scope:** prompting, self-elicitation and knowledge probing, with no retrieval and no outside knowledge, 2019 to
November 2026. Steering, decoding and training methods are other agents' scope and appear only where they touch a
prompt-side claim.

**How to read the read levels (important):**
- Every page was read through the web fetch tool, which returns a small model's summary of the page, not the raw
  text. So every number below is "their claim as the fetch summary reported it". A number that matters for a
  decision should be checked against the PDF before it goes into a paper.
- FULL TEXT = the HTML or PDF body was fetched and queried (HTML pages are cut at 100,000 characters per call;
  where I read the second part too, I say so). ABSTRACT = only the arXiv or ACL Anthology abstract page.
  SNIPPET = only a search-result excerpt (used only in the last section, as leads, never as findings).
- Four PDFs were read by me as extracted text (pypdf): the LM-KBC 2026 summary (all 8 pages), Lazzaroni et al.
  (parts), SELF-COLLAB (parts), Asai et al. (first page).

**Corrections to our earlier notes (docs/discussions/literature/):**
- Zhao, Hooi, Ng (2509.06861) is listed there as "ICLR 2026 workshop"; its arXiv page now says COLM 2026.
- Calderon et al. (2602.14080) now has a venue: ICML 2026 (PMLR 306, pages 10872-10938). Its "thinking" condition
  for GPT-4.1 and Gemma3 is chain-of-thought prompting, not a native thinking mode (section 4).
- Thinking to Recall (2603.09906): the Google Research blog says it will be presented at COLM 2026.
- RECITE's gains are real but small for strong models on single-hop questions (PaLM-62B TriviaQA EM 65.38 to 65.84)
  and its numbers use 20 sampled recitations with a majority vote, not one recitation.
- "Inside-Out ... the gap persists on Qwen3-32B" (report_closest_work.md): the abstract page I fetched says only
  "three open-weights LLMs"; not confirmed this session.

---

## Key question 1: which prompt-side methods have verified gains on closed-book LONG-TAIL recall, and how large?

### Takeaway
Almost none are verified on the tail. Only two papers split a prompt-side gain by popularity: thinking helps rare
facts more than popular ones (Calderon et al.), and self-generated context (GenRead) does not help on unpopular
entities (Mallen et al.). Every other method below was tested on TriviaQA, NQ, WebQ or LAMA without a popularity split.

### Cited findings
- Thinking, by popularity: Gemini-3-Pro gains 20.1 points on rare facts and 11.3 on popular facts; the
  popular-rare recall gap narrows from 21.4 to 12.5 (their section 5.3) — [Calderon et al. 2026](https://arxiv.org/html/2602.14080)
- GenRead on PopQA: "little-to-no" gain over the plain model for smaller models, sizeable for GPT-3 davinci-003,
  and "like vanilla LMs, GenRead shows low performance on less popular entities" (section 5.2; no numbers in the
  text, only figures) — [Mallen et al. 2023](https://arxiv.org/html/2212.10511v4)
- Plain closed-book accuracy on the 4,000 least popular PopQA questions: 15%, 16%, 19% for GPT-Neo 6B, 20B and
  GPT-3 davinci-003 (section 4.2; the introduction gives 16% for the 6B model; 15-shot for the open models,
  zero-shot for GPT-3) — [Mallen et al. 2023](https://arxiv.org/html/2212.10511v4)
- Thinking on a hard, tail-heavy set: pass@k "nearly doubles" for Qwen3-32B on SimpleQA-Verified with reasoning on
  (Figure 1; no number in the text) — [Gekhman et al. 2026](https://arxiv.org/html/2603.09906)
- A "think step-by-step" cue on reasoning models: +0.8 Ex-Recall on average on TriviaQA and NQ (Table 1); no
  popularity split — [Ma and Hewitt 2026](https://arxiv.org/html/2602.22193v1)
- The gold first answer token as a cue corrects 40-50% of errors for most of 16 open models (TriviaQA, NQ-Open,
  WebQ); no popularity split, and it uses the gold answer — [Sok et al. 2026](https://arxiv.org/html/2610.23400)
- Disambiguating long-tail questions raises accuracy by up to 24.7% (PopQA, WITQA, EntityQA have 8-30% ambiguous
  entity names) — [Xion et al. 2026, LongTailQA](https://aclanthology.org/2026.lrec-1.405/)

### Inferences
- A table of prompt baselines by citation bin on our 9,108 papers would itself be new: the literature does not have one.
- The long-tail benchmarks' low scores partly come from ambiguous subjects; paper titles are mostly unique, so
  our testbed is cleaner on this point.

### Gaps
- No popularity split found for: few-shot count, recitation, paraphrase ensembles, self-consistency, persona,
  re-asking in another language, chat template vs completion.
- Head-to-Tail (Sun et al. 2024) was read at abstract level only; whether it varies the prompt is not known to me.

---

## Key question 2: the strongest prompting baseline we must compare with, and its recipe

### Takeaway
There is no single winner; the evidence points to four baselines that a reviewer will expect, in this order of
strength: (1) thinking mode on, same weights; (2) recite-then-answer with many samples and a vote; (3) few-shot
direct answering, also tried without the chat template; (4) paraphrase or multi-format ensembles with a vote.
Personas, generic answer prefixes, "think step by step" cues and incentive-style tricks give about nothing.

### Cited findings
- Thinking on is the largest prompt-side lever in 2026 papers: it recovers 40-65% of encoded-but-not-recalled facts
  in thinking-optimised models (section 5.3) — [Calderon et al. 2026](https://arxiv.org/html/2602.14080); disabling
  reasoning costs 6.9 Ex-Recall points on average (Table 1) — [Ma and Hewitt 2026](https://arxiv.org/html/2602.22193v1)
- Recite-and-answer recipe: few-shot exemplars of (question, recitation, answer), up to 20 sampled recitations,
  majority vote over answers. 5-shot NQ EM: PaLM-62B 25.76 to 28.70, UL2-20B 10.16 to 14.16, OPT-30B 14.97 to 17.84,
  Codex 31.45 to 35.84; TriviaQA: PaLM 65.38 to 65.84, UL2 48.73 to 53.42 — [Sun et al. 2023, RECITE](https://ar5iv.labs.arxiv.org/html/2210.01296)
- GenRead zero-shot recipe: "Generate a background document to answer the given question", greedy, then "Refer to
  the passage below and answer the following question". InstructGPT EM: NQ 20.9 to 28.0, TriviaQA 57.5 to 59.0,
  WebQ 18.6 to 24.6 (Table 1) — [Yu et al. 2023, GenRead](https://ar5iv.labs.arxiv.org/html/2209.10063)
- The closest public contest to our setting (LM-KBC 2026: open model up to 32B parameters, no retrieval, no
  fine-tuning, answers are sets of 0 to many objects): the winner (macro-F1 0.7060, baseline 0.313 on validation)
  used a base model in completion mode, relation-specific prompts, repeated sampling, a vote, and "a recitation
  format that first elicits contextual facts about the subject before committing to the target value" — [Kalo et al. 2026](https://aclanthology.org/2026.akbc-1.28/)
- Same contest: an instruction-tuned model through its chat interface scored 0.5681, the base model with text
  completion 0.6836 ("instruction tax") — [Khalil and Mourad 2026](https://aclanthology.org/2026.akbc-1.40/)
- 50 same-relation (subject, object) pairs with no instruction at all beat human-written prompts (response accuracy
  0.45 to 0.61) and mined prompts (0.32 to 0.61) over 49 open models; chat fine-tuning lowers the score — [Wu et al. 2025, ZP-LKE](https://arxiv.org/html/2404.12957v2)
- A generic answer prefix ("Given the question, my answer is: ") changes accuracy by +0.8, +0.7, -0.7 points
  (Llama-3.1 8B; TriviaQA, NQ-Open, WebQ; Table 15) — [Sok et al. 2026](https://arxiv.org/html/2610.23400)
- Personas: 162 personas, 4 model families, 2,410 factual questions: no gain over no persona; picking the best
  persona per question would help but cannot be predicted better than random — [Zheng et al. 2024](https://arxiv.org/abs/2311.10054);
  expert personas give no consistent gain on GPQA Diamond and MMLU-Pro across six models — [Basil et al. 2025](https://arxiv.org/abs/2512.05858)
- Chain of thought helps mainly maths and symbolic tasks (meta-analysis of 100+ papers, 20 datasets, 14 models) — [Sprague et al. 2025](https://arxiv.org/abs/2409.12183)

### Inferences (mine)
- Recipe to run on Qwen3-32B, each with the same scoring and by citation bin: (a) zero-shot chat, thinking off (our
  Step 1); (b) 5 fixed same-relation demonstrations (the set-up of Sok et al. and Mallen et al.); (c) the same
  without the chat template, as a completion ("Title: ... Authors:"); (d) recite-then-answer, 1 recitation greedy and
  20 sampled with a per-name vote; (e) thinking on; (f) 3 to 5 prompt formats, vote per name.
- (e) is the baseline most likely to beat us; (d) and (f) are the fairest "same compute" comparisons for a method
  that runs k forced starts plus a multiple-choice call.

### Gaps
- No paper compares these baselines head to head on one model with a popularity split.
- Whether a base (not instruction-tuned) Qwen3-32B checkpoint exists was not checked; the completion-format test
  can be run on the chat model without its template either way.

---

## Key question 3: does thinking recover recognised-but-not-recalled facts?

### Takeaway
Yes, partly, and it is the best-documented prompt-side effect, including on Qwen3-32B. The gain comes from two
things: extra computation (even meaningless filler text helps) and "factual priming" (the trace recalls related
facts, which then help reach the answer). Longer thinking does not keep helping, and traces with made-up facts end wrong more often.

### Cited findings — all from [Gekhman et al. 2026](https://arxiv.org/html/2603.09906) unless marked
- Models: Gemini-2.5-Flash, Gemini-2.5-Pro, Qwen3-32B; data: SimpleQA-Verified (1,000) and EntityQuestions (4
  relations x 250); metric pass@k from 100 samples. Reasoning raises pass@k for every model and data set; weaker
  models (Qwen3-32B) gain more; no per-model numbers in the text (Figures 1-2). No popularity split.
- Complex (multi-hop-labelled) questions gain no more than simple ones (section 4): the gain is recall, not logic.
- Filler reasoning (Gemini-2.5-Flash, pass@1): SimpleQA-Verified 0.206 off to 0.262 with a dummy trace;
  EntityQuestions 0.457 to 0.554 (section 5.1). Longer filler helps up to 2,048 tokens, then declines.
- Factual priming (section 5.2): facts taken from the model's own reasoning traces and given as context with
  reasoning OFF ("OFF Facts") beat a dummy string of the same length; a stricter version that removes every answer
  mention still beats the dummy. Numbers only in Figure 6.
- Traces with a hallucinated fact end correct less often: 26.4% vs 41.4% (SimpleQA-Verified), 32.2% vs 71.1%
  (EntityQuestions). Keeping only traces with correct facts: 27.9 to 31.3 and 56.9 to 59.8 (Table 1, simulated).
- Calderon et al.: frontier models encode 95-98% of facts but fail to recall 26-34% directly, 11-12% with thinking;
  among facts not encoded, thinking recovers only 5-20%. Question phrasing had no significant effect in 104 tests — [Calderon et al. 2026](https://arxiv.org/html/2602.14080)
- More thinking is not better: across 14 reasoning models, more test-time compute does not consistently raise
  accuracy on closed-book knowledge tasks and often adds hallucinations — [Zhao et al. 2026](https://arxiv.org/abs/2509.06861)
- Sampled chain of thought (pass@16) reaches the gold answer for 59% and 47% of baseline errors (Llama-3.1 8B, 70B);
  greedy chain of thought stays well below (section 6.1, Appendix E.5) — [Sok et al. 2026](https://arxiv.org/html/2610.23400)

### Inferences
- Thinking-on is a required baseline on Qwen3-32B. Because pass@k uses the gold answer to pick, the fair comparison
  with our method is thinking-on greedy (or thinking-on samples chosen by the same multiple choice).
- "OFF Facts" shows a prompt-only version exists: recall related facts first, then answer with thinking off. Nobody
  has published it as a method with the model's facts produced without the thinking mode; RECITE is the nearest.

### Gaps
- No number for Qwen3-32B in the text; it must be read from their figures.
- No paper tests thinking on list-valued answers such as author lists, or by citation count.

---

## Key question 4: which works use a partial cue of the answer PRODUCED BY THE MODEL to unlock the rest?

### Takeaway
One paper is very close to us: Sok et al. (October 2026) show that the first answer token is where recall fails,
and in an appendix they force the model's own candidate starts and pick by the model's score. They conclude that
finding a correct start is easy but choosing it is the open problem. Nobody was found who chooses among such forced
candidates by multiple choice, and nobody tests it on the long tail or on list answers.

### Cited findings
- Gold-free search (Appendix H, Llama-3.1 8B, strict EM, 13,635 questions): for each of 36 first characters (A-Z,
  0-9) force the most probable token starting with it, continue greedily, pick by total log-probability: 52.2% vs
  greedy 50.0%, beam search (width 8) 53.0%, self-consistency (16 samples) 51.6%. Oracle (any of the 36 correct):
  64.2%; gold first token: 64.9% — [Sok et al. 2026](https://arxiv.org/html/2610.23400)
- Own top-p starts (section 6.1, Table 1): forcing each first token in the top-p 0.95 set and continuing greedily,
  an oracle recovers 63.0% / 57.9% of errors whose gold start is in that set (43% / 41% of errors; Llama-3.1 8B / 70B).
- The model prefers its own wrong start: the correct start's continuation is more confident than the model's own
  wrong one in only 39.9% of cases, although it beats the median other candidate in 82.7% (Appendix H).
- In a controlled pair (gold start vs a matched wrong start), the correct start is continued more confidently in
  60.0-66.7% of questions; picking by confidence recovers a third to two thirds of the gold cue's gain (Table 2).
- Branching on the top-k alternative tokens at decoding, then choosing by answer confidence, was proposed for
  reasoning tasks — [Wang and Zhou 2024, CoT-decoding](https://arxiv.org/abs/2402.10200) (Sok et al. describe it as branching at the first step)
- The model evaluating its own candidate answers as a multiple choice, with a "none of the above" option, improves
  selective generation on TruthfulQA and TL;DR (PaLM-2, GPT-3) — [Ren et al. 2023](https://arxiv.org/abs/2312.09300)
- Self-generated related facts as the cue (not part of the answer): RECITE, GenRead, Self-Prompting, factual
  priming in Thinking to Recall (see Key question 3 and section (b)).
- Hints written by a larger model (LLaMA-70b) from the question alone, without the answer, then read by a smaller
  reader: TriviaQA few-shot EM 54.6 vs 41.26 for generated context (LLaMA-7b reader, Table 3) — [Mozafari et al. 2024, HintQA](https://arxiv.org/html/2409.16096v1)
- In LM-KBC 2026, systems build candidate pools from several prompts and then verify (one-token yes/no, vote
  thresholds, token confidence) — [Kalo et al. 2026](https://aclanthology.org/2026.akbc-1.28/); but "facts absent from the sampled outputs were rarely recovered through further prompting" over 30+ configurations — [Lazzaroni et al. 2026](https://aclanthology.org/2026.akbc-1.45/)

### Inferences
- Our operation (force each of the top-k distinct first tokens, continue greedily, choose by multiple choice) =
  Sok et al.'s candidate generation + a different selector. Our possible contribution is the selector (recognition
  by multiple choice instead of the generator's own likelihood) and the long-tail, list-answer setting.
- The teammate's oracle results map onto this literature: "true first initial given" is first-token cueing with a
  gold cue; "true first author given, 17.1% of co-authors named" is part-list cueing, which is a property of the
  authorship testbed (co-authors), not of a general fact.

### Gaps
- No work found where the model writes an explicit partial cue in words ("the surname starts with K") and then completes it.
- Sok et al. did not test multiple-choice or yes/no selection; they leave selection "with evidence from outside
  the model, such as retrieval" as future work.

---

## Key question 5: the upper bound — how much more can a better prompt extract than the default one?

### Takeaway
Three kinds of bounds exist, and they disagree in size. Prompt search on masked models: about +8 points real, +20
points with an oracle over prompts, and part of the learned-prompt gain is learning the answer distribution, not
recall. Modern cue and sampling oracles: a third to a half of errors are reachable. Contest experience: what never
enters the candidate pool is rarely recovered by more prompting.

### Cited findings
- LAMA, BERT-base, micro accuracy: manual prompt 31.1, best single prompt 34.1, optimised ensemble of 40 prompts
  39.6, oracle (any prompt right) 52.6; BERT-large 32.3 / 39.4 / 43.9 / 56.1 (Table 2). One-word changes move a
  relation by +10 to +23 points (Table 6) — [Jiang et al. 2020, LPAQA](https://ar5iv.labs.arxiv.org/html/1911.12543)
- Learned prompts: manual 31.1, LPAQA 34.1, AutoPrompt 42.2, OptiPrompt 48.6 (Table 2). Control: on a randomly
  initialised BERT, OptiPrompt still "predicts" 19.9% and fine-tuning 19.8% (AutoPrompt 0.0%); on the hard split
  (answers not guessable from the training distribution) the scores are 24.3 / 25.6 / 26.7 / 33.0 (Table 4) — [Zhong, Friedman, Chen 2021](https://ar5iv.labs.arxiv.org/html/2104.05240)
- Earlier good results came largely from biased prompts that overfit dataset artifacts; added examples and context
  help mainly through type guidance and answer leakage — [Cao et al. 2021](https://arxiv.org/abs/2106.09231)
- Soft-prompt mixtures and P-tuning raise LAMA further (abstracts give no numbers) — [Qin and Eisner 2021](https://arxiv.org/abs/2104.06599), [Liu et al. 2021](https://arxiv.org/abs/2103.10385); P-Adapters: +12-26% precision and +36-50% consistency over natural-language prompts — [Newman et al. 2021](https://arxiv.org/abs/2110.07280)
- In-context examples instead of a prompt: +35% relative over human prompts (0.45 to 0.61), +152% on a hard
  relation (0.17 to 0.43) — [Wu et al. 2025](https://arxiv.org/html/2404.12957v2)
- Gold first token: corrects 42.9% (Qwen-2.5 32B), 44.5% (Qwen-2.5 72B), 46.7% (Llama-3.1 70B), 44.6% (Gemma-3
  27B) of errors and breaks 4.2-6.2% of correct answers (Table 6); mean English EM over 16 models 18.3 to 39.2 on
  MKQA (Table 10) — [Sok et al. 2026](https://arxiv.org/html/2610.23400)
- Encoding vs recall: 95-98% of facts encoded, yet 26-34% not recalled directly (11-12% with thinking) — [Calderon et al. 2026](https://arxiv.org/html/2602.14080)
- Sampling has a ceiling: some answers the model ranks first internally never appear in 1,000 samples — [Gekhman et al. 2025, Inside-Out](https://arxiv.org/abs/2503.15299)
- Contest: 0.313 (baseline prompt, Qwen3.5-9B, validation) to 0.7060 (winner, test) macro-F1, but from model
  choice + access format + relation-specific prompts + selection together — [Kalo et al. 2026](https://aclanthology.org/2026.akbc-1.28/)

### Inferences
- For our paper the useful bound is the "any candidate correct" oracle of our own forced starts, reported next to
  what the multiple choice selects (coverage vs selection), as Sok et al. and the LM-KBC systems do.
- Tuned soft prompts are not a fair frozen-model baseline for a tail claim: the control experiments show they learn
  the answer distribution of the relation, which on authorship means common names.

### Gaps
- No modern (2024-2026) oracle-over-prompts number for a chat model on a long-tail set was found.

---

# The map, by type

Format per paper: citation; read level; setting; what; numbers (their claim); relation to us and how the setting differs.
"Differs" is not repeated when it is the usual one: popular single-answer facts, no popularity split, other models.

## (a) Knowledge probing and prompt search on frozen models

- **Petroni, Rocktäschel, Lewis, Bakhtin, Wu, Miller, Riedel 2019**, "Language Models as Knowledge Bases?" (LAMA), EMNLP 2019, [1909.01066](https://arxiv.org/abs/1909.01066). ABSTRACT. Cloze probes on BERT. Relation: background.
- **Jiang, Xu, Araki, Neubig 2020**, "How Can We Know What Language Models Know?" (LPAQA), TACL, [1911.12543](https://ar5iv.labs.arxiv.org/html/1911.12543). FULL TEXT. Mined and paraphrased prompts, ensembles; numbers in Key question 5. Relation: supports (a default prompt is a lower bound; ensembles of paraphrases are a baseline). Differs: masked model, single-token answers.
- **Shin, Razeghi, Logan, Wallace, Singh 2020**, AutoPrompt, arXiv preprint (the page lists no venue; "EMNLP 2020" is from my memory, not checked), [2010.15980](https://arxiv.org/abs/2010.15980). ABSTRACT. Gradient-guided token search. Relation: background.
- **Zhong, Friedman, Chen 2021**, "Factual Probing Is [MASK]: Learning vs. Learning to Recall" (OptiPrompt), NAACL 2021, [2104.05240](https://ar5iv.labs.arxiv.org/html/2104.05240). FULL TEXT. Numbers in Key question 5. Relation: supports (warns that trained prompts are not a clean recall baseline).
- **Cao, Lin, Han, Sun, Yan, Liao, Xue, Xu 2021**, "Knowledgeable or Educated Guess?", ACL 2021, [2106.09231](https://arxiv.org/abs/2106.09231). ABSTRACT. Relation: supports (prompt gains can be answer-prior effects; we need a names-prior control, such as our title-hidden prompt).
- **Haviv, Berant, Globerson 2021**, BERTese, EACL 2021, [2103.05327](https://arxiv.org/abs/2103.05327). ABSTRACT. A trained rewriter turns the query into one BERT answers better. Relation: background (needs training).
- **Liu, Zheng, Du, Ding, Qian, Yang, Tang 2021**, "GPT Understands, Too" (P-tuning), [2103.10385](https://arxiv.org/abs/2103.10385). ABSTRACT. Relation: background (trained prompt).
- **Qin, Eisner 2021**, "Learning How to Ask: Querying LMs with Mixtures of Soft Prompts", NAACL 2021, [2104.06599](https://arxiv.org/abs/2104.06599). ABSTRACT. Random initialisation works nearly as well as informed. Relation: background.
- **Newman, Choubey, Rajani 2021**, P-Adapters, [2110.07280](https://arxiv.org/abs/2110.07280). ABSTRACT. Relation: background.
- **Elazar, Kassner, Ravfogel, Ravichander, Hovy, Schütze, Goldberg 2021**, ParaRel, TACL, [2102.01017](https://arxiv.org/abs/2102.01017). ABSTRACT. 328 paraphrases for 38 relations; consistency across paraphrases is poor for every model. Relation: supports (answers differ by phrasing, so paraphrases are a source of candidates).
- **Kassner, Schütze 2020**, "Negated and Misprimed Probes", ACL 2020, [1911.03343](https://arxiv.org/abs/1911.03343). ABSTRACT. A misleading word before the cloze distracts the model. Relation: supports (a wrong cue hurts; see also Sok et al.'s wrong-cue control).
- **Jiang, Anastasopoulos, Araki, Ding, Neubig 2020**, X-FACTR, EMNLP 2020, [2010.06189](https://arxiv.org/abs/2010.06189). ABSTRACT. 23 languages, multi-token answers, a code-switching method improves access. Relation: background (re-asking across languages).
- **Qi, Fernández, Bisazza 2023**, "Cross-Lingual Consistency of Factual Knowledge", EMNLP 2023, [2310.10378](https://arxiv.org/abs/2310.10378). ABSTRACT. Bigger models are more accurate per language but not more consistent across languages. Relation: background.
- **Petroni, Lewis, Piktus, Rocktäschel, Wu, Miller, Riedel 2020**, "How Context Affects Language Models' Factual Predictions", AKBC 2020, [2005.04611](https://arxiv.org/abs/2005.04611). ABSTRACT. Retrieved context helps cloze answers. Relation: background (outside our no-retrieval rule).
- **Youssef, Koraş, Li, Schlötterer, Seifert 2023**, survey of factual probing, Findings EMNLP 2023, [2310.16570](https://arxiv.org/abs/2310.16570). ABSTRACT. Relation: background (a map of probing methods).
- **Wiland, Ploner, Akbik 2024**, BEAR, NAACL 2024, [2404.04113](https://arxiv.org/abs/2404.04113). ABSTRACT. Scores each fact by the log-likelihood of alternative statements; 7,731 items, 22 models. Relation: background (likelihood ranking = recognition, like our gap step).
- **Dong, Xu, Kong, Sui, Li 2023**, KaRR, NeurIPS 2023, [2305.10519](https://arxiv.org/abs/2305.10519). ABSTRACT. Knowledge measured over many prompt variants and aliases; instruction tuning sometimes lowers factual reliability. Relation: supports (chat tuning can cost recall).
- **Wang, Haddow, Birch, Peng 2023**, MONITOR, [2310.09820](https://arxiv.org/abs/2310.09820). ABSTRACT. Distance between output distributions under differently styled prompts, 12 models. Relation: background.
- **Wu, Khan, Das et al. 2025** (MPI-SWS and Boston University; the full author list was not captured), "Towards Reliable Latent Knowledge Estimation in LLMs: Zero-Prompt Many-Shot Based Factual Knowledge Extraction" (ZP-LKE), WSDM 2025, [2404.12957](https://arxiv.org/html/2404.12957v2). FULL TEXT (first 100k characters). 50 same-relation pairs, no instruction; numbers in Key questions 2 and 5; unknown examples do little harm, wrong examples hurt. Relation: baseline we must compare with (many-shot same-relation demonstrations). Differs: popular Wikidata facts, 49 open models up to 8x22B, single answers.
- **Cohen, Geva, Berant, Globerson 2023**, "Crawling the Internal Knowledge-Base of Language Models", Findings EACL 2023, [2301.12810](https://arxiv.org/abs/2301.12810). ABSTRACT. Step-by-step prompts expand a graph from a seed entity; 82-92% precision. Relation: background (iterative self-elicitation, precision-first).
- **Kalo, Razniewski, Zhang, Nguyen 2026**, "Summary of the AKBC 2026 Shared Task: LM-KBC, 5th Edition", AKBC 2026 pp. 409-416, [2026.akbc-1.28](https://aclanthology.org/2026.akbc-1.28/). FULL TEXT (PDF, all pages). Setting: open models up to 32B parameters, no fine-tuning, no retrieval; given (subject, relation) predict the full set of objects (0, 1 or many); 6 relations; macro-F1. Baseline Qwen3.5-9B: 0.313 (validation). Ranked test scores: 0.7060 (Gemma-4-31B base model, completion mode, recitation, sampling, vote), 0.6908 (Mistral-Small-3.2-24B, each prompt formulation a separate voter), 0.6836 (Gemma-3-27B pretrained checkpoint), down to 0.5408; a late entry 0.7121. Hardest relations: award winners (long lists, best 0.37) and capacity (numbers, best 0.34). Stated patterns: separate candidate generation from selection; repeated querying helps most when the queries give "complementary views"; majority voting cuts recall on long lists; backbone and access format can outweigh prompt-level changes. Relation: baseline we must compare with, and dataset we could use (closest public task: frozen model of our size, list answers). Differs: Wikidata relations with well-known subjects, relation-specific tuning on a train split.
- **Lazzaroni, Booker, Soler Valadés, Angermaier, Solovev 2026**, "Relation-Specific Elicitation of a Base Model under a 32B Closed-Book Budget", AKBC 2026 pp. 560-571, [2026.akbc-1.45](https://aclanthology.org/2026.akbc-1.45/). FULL TEXT (PDF, parts). gemma-4-31B base model. 0.6843 validation and 0.6961 test in the PDF abstract (the Anthology page summary gave 0.6975; the task summary lists 0.7121 on the live leaderboard). Negative results over 30+ configurations: self-consistency saturates near 40 samples; judge, debate, panel, self-refinement, generate-then-verify, a second model as proposer, logit-lens and function-vector read-outs give no consistent gain; a yes/no verification condition changed no prediction. Relation: contradicts (in part) the hope that more prompting or self-verification recovers missing facts; supports that selection and coverage are separate limits.
- **Khalil, Mourad 2026**, "The Instruction Tax on Factual Recall", AKBC 2026 pp. 518-526, [2026.akbc-1.40](https://aclanthology.org/2026.akbc-1.40/). ABSTRACT. Base model with training examples as the prompt, 64-256 samples, keep answers that repeat: 0.6836 vs 0.5681 for the instruction-tuned model in chat. Relation: baseline we must compare with (completion format, repeated sampling).
- **Ahmed 2026**, "Closed-Book Knowledge Base Construction with Calibrated Abstention and Numeric Self-Consistency", AKBC 2026 pp. 417-426, [2026.akbc-1.29](https://aclanthology.org/2026.akbc-1.29/). ABSTRACT. Predicting nothing everywhere scores 0.169; Gemma-4-31B one sample 0.461 vs 4-bit Qwen2.5-14B with voting 0.415. Relation: supports (a metric that rewards empty answers must be controlled; a bigger model beats voting on a smaller one).
- **Wei, Chen, Zheng, He, Gao 2026**, AKBC 2026 pp. 456-461, [2026.akbc-1.34](https://aclanthology.org/2026.akbc-1.34/). ABSTRACT. Multi-question paraphrase prompts + temperature sampling + voting, log-probability gating; Mistral-24B, validation macro-F1 0.6562. Relation: baseline we must compare with (paraphrase ensemble).
- **Cochintele, Dobrovăț, Nisioi 2026**, "One Workflow Does Not Fit All Relations", AKBC 2026 pp. 527-534, [2026.akbc-1.41](https://aclanthology.org/2026.akbc-1.41/). ABSTRACT. Macro-F1 0.313 to 0.531 by workflow and model choice (Gemma 3 27B). Relation: background.
- **Bui, Do, Nguyen 2026**, REAP, [2608.10963](https://arxiv.org/abs/2608.10963). ABSTRACT. Structured chain of thought, relation-specific queries, a reasoning-based empty-set gate; Mistral-Small-24B; test macro-F1 0.62. Relation: background.
- **Clay, Jiménez-Ruiz, Madhyastha 2025**, "Noise or Nuance", ISWC 2025 LM-KBC workshop, [2509.08903](https://arxiv.org/abs/2509.08903). ABSTRACT. Extra information improves generation; the model can screen out bad triples. Relation: background.

## (b) Generate-then-answer with the model's own text

- **Liu, Liu, Lu, Welleck, West, Le Bras, Choi, Hajishirzi 2022**, "Generated Knowledge Prompting for Commonsense Reasoning", ACL 2022, [2110.08387](https://arxiv.org/abs/2110.08387). ABSTRACT. Generate knowledge statements, then answer with them; commonsense tasks only (NumerSense, CSQA 2.0, QASC). Relation: background (never tested on entity facts).
- **Yu, Iter, Wang, Xu, Ju, Sanyal, Zhu, Zeng, Jiang 2023**, GenRead, ICLR 2023, [2209.10063](https://ar5iv.labs.arxiv.org/html/2209.10063). FULL TEXT (first 100k characters). Recipe and zero-shot numbers in Key question 2. With a trained reader and 10 clustered documents: TriviaQA 71.6, WebQ 54.4 EM. Authors' limits: generated documents hallucinate, are less diverse, and "may bias answers toward common entities". Relation: baseline we must compare with. Differs: popular questions, InstructGPT.
- **Sun, Wang, Tay, Yang, Zhou 2023**, RECITE, ICLR 2023, [2210.01296](https://ar5iv.labs.arxiv.org/html/2210.01296). FULL TEXT. Numbers in Key question 2. Error analysis (TriviaQA): for 21-22% of questions the answer is in none of 20 recitations; for about 20% it is in some sampled path but loses the vote. Relation: baseline we must compare with; supports the coverage-vs-selection split.
- **Li, Wang, Zhang, Zhao 2024**, "Self-Prompting Large Language Models for Zero-Shot Open-Domain QA", NAACL 2024, [2212.08635](https://arxiv.org/abs/2212.08635). ABSTRACT. The model writes its own pseudo question-passage-answer examples and uses them as demonstrations. Relation: baseline (optional; self-made few-shot).
- **Press, Zhang, Min, Schmidt, Smith, Lewis 2023**, Self-ask, Findings EMNLP 2023, [2210.03350](https://arxiv.org/abs/2210.03350). ABSTRACT. The model asks and answers follow-up questions; built for multi-hop. Relation: background.
- **Zheng, Mishra, Chen, Cheng, Chi, Le, Zhou 2024**, Step-Back Prompting, ICLR 2024, [2310.06117](https://arxiv.org/abs/2310.06117). ABSTRACT. Ask a more general question first; PaLM-2L: TimeQA +27%, MuSiQue +7%. Relation: background (knowledge QA with reasoning).
- **Yasunaga, Chen, Li, Pasupat, Leskovec, Liang, Chi, Zhou 2024**, analogical prompting, ICLR 2024, [2310.01714](https://arxiv.org/abs/2310.01714). ABSTRACT. The model recalls its own related examples first; maths and code. Relation: background.
- **Mozafari, Abdallah, Piryani, Jatowt 2024**, HintQA, Findings EMNLP 2024, [2409.16096](https://arxiv.org/html/2409.16096v1). FULL TEXT (first 100k characters). Numbers in Key question 4; T5-3b reader few-shot TriviaQA EM 38.54 vs 23.64 for generated context. Relation: supports (short answer-free hints beat a generated passage). Differs: hints come from a larger model, readers are small.
- **Fu, Huangfu, Yan, Ng, Qiu 2024**, Hint-before-Solving Prompting, [2402.14310](https://arxiv.org/abs/2402.14310). ABSTRACT. The model writes a hint, then solves; reasoning benchmarks, Llama2-70B-Chat +9.7 with chain of thought. Relation: background.
- **Li, Peng, He, Galley, Gao, Yan 2023**, Directional Stimulus Prompting, NeurIPS 2023, [2302.11520](https://arxiv.org/abs/2302.11520). ABSTRACT. A small trained policy model writes the hint. Relation: background (needs training).
- **Tan, Sun, Yang, Wang, Cao, Cheng 2024**, "Blinded by Generated Contexts", ACL 2024, [2401.11911](https://arxiv.org/abs/2401.11911). ABSTRACT. Models prefer their own generated context even when it is wrong. Relation: contradicts (a risk for recite-then-answer: a made-up recitation is trusted).
- **Mallen, Asai, Zhong, Das, Khashabi, Hajishirzi 2023**, PopQA, ACL 2023, [2212.10511](https://arxiv.org/html/2212.10511v4). FULL TEXT. Prompt "Q: <question> A:", 15 demonstrations from other relations for open models. Numbers in Key question 1. Relation: dataset we could use; contradicts self-generated context as a tail fix.
- **Dhuliawala, Komeili, Xu, Raileanu, Li, Celikyilmaz, Weston 2023**, Chain-of-Verification, [2309.11495](https://arxiv.org/abs/2309.11495). ABSTRACT. Draft, ask checking questions, revise; reduces hallucination on Wikidata list questions. Relation: background (our earlier notes: it removes wrong items, it does not add right ones).
- **Ying, Yang, Wu, Zhu, Wang, Wu, Cai, Yu, Song 2026**, "From Storage to Access" (VAKE), [2608.18581](https://arxiv.org/html/2608.18581). FULL TEXT. A policy is trained with GRPO to write bridging triples, then to answer by chain of thought; Qwen2.5-7B and Qwen3-8B; in-distribution multi-hop average 24.4 (base) / 28.2 (RECITE) / 28.9 (self-ask) / 33.1 (theirs). Relation: background. Differs: it trains the model and uses a retrieved subgraph, so it is not a frozen-model prompt baseline; its RECITE and self-ask rows are useful reference points.

## (c) Reasoning or thinking as a recall aid

- **Gekhman, Aharoni, Ofek, Geva, Reichart, Herzig 2026**, "Thinking to Recall", [2603.09906](https://arxiv.org/html/2603.09906) (COLM 2026 per the [Google Research blog](https://www.research.google/blog/thinking-to-recall-how-reasoning-unlocks-parametric-knowledge-in-llms/)). FULL TEXT. See Key question 3. Relation: baseline we must compare with (Qwen3-32B is one of their models; our earlier notes say their EntityQuestions relations include the author relation P50, which the fetch did not confirm). Differs: single-answer facts, pass@k with gold selection, no popularity split.
- **Calderon, Ben-David, Gekhman, Ofek, Yona 2026**, "Empty Shelves or Lost Keys?", ICML 2026, [2602.14080](https://arxiv.org/html/2602.14080) ([PMLR page](https://proceedings.mlr.press/v306/calderon26a.html)). FULL TEXT (first 100k characters). 13 models (Gemini, GPT, Gemma3; no Qwen), 2,150 Wikipedia facts x 10 questions. "Encoded" = the model completes the source sentence cut before the object, or answers a question placed after that context. Relation: supports (recall, not storage; a pretraining-like completion context reaches facts a question does not). Differs: Wikipedia facts.
- **Ma, Hewitt 2026**, "Improving Parametric Knowledge Access in Reasoning Language Models", [2602.22193](https://arxiv.org/html/2602.22193v1). FULL TEXT. GPT-OSS-20B, Olmo-3-7B-Think, R1-Distill-Qwen-1.5B, GPT-5.2. No reasoning 45.2 / with reasoning 60.1 / with cue 61.2 (GPT-OSS-20B, TriviaQA Ex-Recall). RL on TriviaQA: +9.9 Ex-Recall there, +4.2 NQ, +0.6 SimpleQA. Relation: supports (a wording cue is nearly worthless; reasoning itself matters); the RL part is outside our frozen rule.
- **Zhao, Hooi, Ng 2026**, "Test-Time Scaling in Reasoning Models Is Not Effective for Knowledge-Intensive Tasks Yet", COLM 2026, [2509.06861](https://arxiv.org/abs/2509.06861). ABSTRACT. Relation: supports (more thinking budget is not a stronger baseline than thinking on).
- **Sprague, Yin, Rodriguez, Jiang, Wadhwa, Singhal, Zhao, Ye, Mahowald, Durrett 2025**, "To CoT or not to CoT?", ICLR 2025, [2409.12183](https://arxiv.org/abs/2409.12183). ABSTRACT. Relation: supports (prompted chain of thought is weak for facts). Note the tension with the 2026 thinking results: native reasoning and sampled traces help recall, prompted greedy chain of thought on older models mostly did not.
- **Yang, Zang, Zhang, Shi, Su, Wang, Cheng, Sun 2026**, "Beyond Reasoning: Reinforcement Learning Unlocks Parametric Knowledge", [2605.07153](https://arxiv.org/abs/2605.07153). ABSTRACT. About 27% relative gain with no chain of thought; items never right in 128 samples (18% of data) give 83% of the gain. Relation: background (training; shows the tail of the answer distribution holds the fact).
- **Gekhman, Ben David, Orgad, Ofek, Belinkov, Szpektor, Herzig, Reichart 2025**, Inside-Out, COLM 2025, [2503.15299](https://arxiv.org/abs/2503.15299). ABSTRACT. Relation: supports (sampling alone has a ceiling).

## (d) Cueing, hints, personas, rephrasing, other languages, formats

- **Sok, Yeom, Park, Park, Lee, Kim 2026**, "On the Tip of the Tongue: First-Token Cueing as a Behavioral Probe of Recall Failures in LLMs", [2610.23400](https://arxiv.org/html/2610.23400) (16 October 2026, preprint). FULL TEXT (both halves of the HTML). 16 open chat models, 270M to 72B (Gemma-3, Qwen-2.5, Llama-3.x; not Qwen3-32B); TriviaQA, NQ-Open, WebQ, MKQA in 7 languages; system prompt "Answer the question directly...", 5 fixed demonstrations, chat template; the gold first token is prefilled and the model continues greedily. Numbers in Key questions 2, 4, 5. More: first-token entropy predicts errors (AUROC 0.75-0.83 for the largest models, Table 23); the gold cue fixes about two thirds of errors whose gold token ranked 2nd-5th and under a third when it ranked below 1,000; a random first token lowers accuracy by 22.7 points on average, a plausible wrong one by 7-15 points (Tables 8, 14); the first token alone recovers more errors than all longer gold prefixes together (section 5.4). Their limits: short answers only, the cue needs the gold answer, no popularity analysis. Relation: same operation as ours (forced first tokens; their Appendix H is a gold-free version with likelihood selection) and the main threat to novelty. Differs: popular single-answer QA, no multiple-choice selection, no list answers.
- **Yeom, Sok, Kim, Park, Park, Kim 2026**, "Hallucination as Commitment Failure: Larger LLMs Misfire Despite Knowing the Answer", [2605.22007](https://arxiv.org/abs/2605.22007). ABSTRACT. Qwen and Llama, 0.8B-72B, base and instruct. 16-47% of instruct-model hallucinations are "commitment failures" (the correct concept already has substantial probability), rising with scale; attributed to instruction tuning. Relation: supports (knows but picks wrong at the answer step); same group as Sok et al.
- **Snel, Oh 2025**, "First Hallucination Tokens Are Different from Conditional Ones", [2507.20836](https://arxiv.org/abs/2507.20836). ABSTRACT. The first hallucinated token is much easier to detect than later ones (RAGTruth). Relation: supports (the first step carries the signal).
- **Cappelletti, Poppi, Poppi, Yong, Garcia-Olano, Cornia, Baraldi, Cucchiara 2025**, "Improving LLM First-Token Predictions in Multiple-Choice Question Answering via Output Prefilling", [2505.15323](https://arxiv.org/abs/2505.15323). ABSTRACT. A prefix such as "The correct option is:" makes first-token scoring of multiple choice reliable. Relation: supports (useful for our multiple-choice step; as a recall aid a generic prefix does nothing, per Sok et al.).
- **Wang, Zhou 2024**, "Chain-of-Thought Reasoning Without Prompting" (CoT-decoding), [2402.10200](https://arxiv.org/abs/2402.10200). ABSTRACT. Relation: same operation as ours (top-k alternative tokens, then choose by confidence). Differs: reasoning tasks, confidence selection, not facts.
- **Zhang, Press, Merrill, Liu, Smith 2023**, "How Language Model Hallucinations Can Snowball", [2305.13534](https://arxiv.org/abs/2305.13534). ABSTRACT. After committing to a wrong answer the model justifies it, yet separately recognises 67% (ChatGPT) and 87% (GPT-4) of its own wrong claims. Relation: supports (recognition beats recall once the first step is wrong).
- **Deng, Zhang, Chen, Gu 2023**, "Rephrase and Respond", [2311.04205](https://arxiv.org/abs/2311.04205). ABSTRACT. The model restates the question, then answers. Relation: baseline (cheap, optional).
- **Xu, Yang, Lin, Wang, Zhou, Zhang, Mao 2023**, ExpertPrompting, [2305.14688](https://arxiv.org/abs/2305.14688). ABSTRACT. An auto-written expert persona per instruction; judged by GPT-4 on answer quality, not recall. Relation: background.
- **Zheng, Pei, Logeswaran, Lee, Jurgens 2024**, "When 'A Helpful Assistant' Is Not Really Helpful", Findings EMNLP 2024, [2311.10054](https://arxiv.org/abs/2311.10054). ABSTRACT. Numbers in Key question 2. Relation: contradicts personas as a recall aid.
- **Basil, Shapiro, Shapiro, Mollick, Mollick, Meincke 2025**, "Prompting Science Report 4: Playing Pretend", [2512.05858](https://arxiv.org/abs/2512.05858). ABSTRACT. Relation: contradicts personas (multiple-choice exams, not recall).
- **Huang, Fan, Li, Wu, Zhou, Zhang, Sun 2024**, "1+1>2: Can Large Language Models Serve as Cross-Lingual Knowledge Aggregators?", [2406.14721](https://arxiv.org/html/2406.14721v1). FULL TEXT. A trained per-language detector flags queries whose knowledge is thin in the asked language; the model picks a better language, answers there, translates back. Gains only when the question was asked in the "wrong" language (TriviaQA asked in Chinese: GPT-4 82.77 to 91.90, Qwen-turbo 41.53 to 52.99); asked in English, TriviaQA is unchanged. Relation: supports only for facts whose text lives mostly in another language; for English-language papers asked in English it predicts no gain.
- **Piratla, Jain, Singh, Cohn, Jyothi, Talukdar 2025**, "Rethinking Cross-lingual Gaps from a Statistical Viewpoint", [2510.15551](https://arxiv.org/abs/2510.15551). ABSTRACT. The cross-language gap is largely response variance; test-time ensembling improves transfer by up to 12 points. Relation: background.
- **Duwal 2025**, MKA, ICLR 2025 Building Trust workshop, [2503.23687](https://arxiv.org/abs/2503.23687). ABSTRACT. Ask in several languages and abstain unless the answers agree. Relation: background (abstention, not recall).
- **Asai, Lin, Kishimoto, Obi, Kosugi, Funakoshi, Okumura 2026**, "Can LLMs Be Constrained to the Past? Improving Knowledge Cutoff through Recall-Based Prompting", EMNLP 2026 pp. 20622-20637, [PDF](https://aclanthology.org/2026.emnlp-main.895.pdf). ABSTRACT (first page of the PDF). "Question-Recall": the model first recalls question-relevant information valid under a cutoff date. Relation: background (recall-first prompting used to restrict knowledge, not to get more out).

## (e) Few-shot, instructions, confidence, formats

- **Liu, Shen, Zhang, Dolan, Carin, Chen 2021**, "What Makes Good In-Context Examples for GPT-3?", [2101.06804](https://arxiv.org/abs/2101.06804). ABSTRACT. Choosing demonstrations similar to the test question beats random ones (they report gains of 45.5% on NQ). Relation: baseline (caution: similar examples may carry the answer; for us they must come from build papers and must not share authors with the test paper).
- **Tian, Mitchell, Zhou, Sharma, Rafailov, Yao, Finn, Manning 2023**, "Just Ask for Calibration", EMNLP 2023, [2305.14975](https://arxiv.org/abs/2305.14975). ABSTRACT. Stated confidence is better calibrated than token probabilities on TriviaQA, SciQ, TruthfulQA (about 50% lower calibration error). Relation: background (a possible selector).
- **Feng, Shi, Wang, Ding, Balachandran, Tsvetkov 2024**, "Don't Hallucinate, Abstain", ACL 2024, [2402.00367](https://arxiv.org/abs/2402.00367). ABSTRACT. Prompt-based self-reflection is a weak way to find knowledge gaps; model collaboration is better (+19.3% abstain accuracy). Relation: background.
- **Zhang, Yu, Chong, Sicilia, Tomz, Manning, Shi 2025**, Verbalized Sampling, [2510.01171](https://arxiv.org/abs/2510.01171). ABSTRACT. Ask for several candidate answers with probabilities in one reply; raises diversity 1.6-2.1x in creative tasks. Relation: baseline (a one-call way to get candidates; not tested for factual recall).
- **Wei, Karina, Chung, Jiao, Papay, Glaese, Schulman, Fedus 2024**, SimpleQA, [2411.04368](https://arxiv.org/abs/2411.04368). ABSTRACT. Relation: dataset we could use (general single-answer check; Qwen3-32B numbers exist in Thinking to Recall on its Verified version).
- **Sciavolino, Zhong, Lee, Chen 2021**, EntityQuestions, EMNLP 2021, [2109.08535](https://arxiv.org/abs/2109.08535). ABSTRACT. Relation: dataset we could use (has an author relation; used with Qwen3-32B in Thinking to Recall).
- **Sun, Xu, Zha, Liu, Dong 2024**, Head-to-Tail, NAACL 2024, [2308.10168](https://arxiv.org/abs/2308.10168). ABSTRACT. 18K questions by entity popularity, 16 models, all weak on torso and tail. Relation: dataset we could use.
- Format note (from Kalo et al. 2026, listed in (a)): the LM-KBC organisers release both a question-style and a fill-in-the-blank prompt template with their baseline. It is the only cloze-and-question pairing I found for a current chat model; the summary gives no comparison numbers.
- **Xion, Hadler, Cofala, Idahl, Roy, Nejdl 2026**, LongTailQA, LREC 2026, [2026.lrec-1.405](https://aclanthology.org/2026.lrec-1.405/). ABSTRACT. Relation: dataset we could use (disambiguated long-tail questions).
- **Maekawa, Iso, Gurajada, Bhutani 2024**, WiTQA, NAACL 2024, [2402.13492](https://arxiv.org/abs/2402.13492). ABSTRACT. Recall depends on the entity-relation pair's frequency, not the entity's alone. Relation: dataset we could use.

## (f) Repeated questioning and self-ensembles

- **Wang, Wei, Schuurmans, Le, Chi, Narang, Chowdhery, Zhou 2023**, Self-Consistency, ICLR 2023, [2203.11171](https://arxiv.org/abs/2203.11171). ABSTRACT. Sample many, majority vote; reasoning gains (GSM8K +17.9%). Relation: baseline we must compare with (vote per name). On facts it gave +1.6 points over greedy in Sok et al.'s Appendix H.
- **Chen, Aksitov, Alon, Ren, Xiao, Yin, Prakash, Sutton, Wang, Zhou 2023**, Universal Self-Consistency, [2311.17311](https://arxiv.org/abs/2311.17311). ABSTRACT. The model itself picks the most consistent of its sampled free-form answers. Relation: baseline (selection by the model, without options built from forced starts).
- **Thirukovalluru, Huang, Dhingra 2024**, Atomic Self-Consistency, [2405.13131](https://arxiv.org/abs/2405.13131). ABSTRACT. Merge the well-supported parts of several samples into one answer; ASQA, QAMPARI, QUEST, ELI5. Relation: baseline for list answers (a per-item merge across samples aims at recall of items, which is our M).
- **Arora, Narayan, Chen, Orr, Guha, Bhatia, Chami, Sala, Ré 2022**, Ask Me Anything, [2210.02441](https://arxiv.org/abs/2210.02441). ABSTRACT. The model rewrites the input into several question prompts; outputs combined by weak supervision; +10.2% over few-shot on average. Relation: background.
- **Du, Li, Torralba, Tenenbaum, Mordatch 2023**, multi-agent debate, [2305.14325](https://arxiv.org/abs/2305.14325). ABSTRACT. Relation: background (Lazzaroni et al. found debate gave no consistent gain in closed-book extraction).
- **Cohen, Hamri, Geva, Globerson 2023**, LM vs LM, [2305.13281](https://arxiv.org/abs/2305.13281). ABSTRACT. A second model cross-examines a claim to detect errors. Relation: background (detection).
- **Ren, Zhao, Vu, Liu, Lakshminarayanan 2023**, "Self-Evaluation Improves Selective Generation in Large Language Models", [2312.09300](https://arxiv.org/abs/2312.09300). ABSTRACT. Relation: same operation as ours for the selection half (own candidates shown as multiple choice, with "none of the above"). Differs: used to abstain, on TruthfulQA and summaries.
- **Guo, Zhao, Yoshinaga 2026**, "Rephrasing to Remember: Test-Time Scaling for Knowledge Recall in LLMs" (SELF-COLLAB), ANLP 2026 annual meeting (not peer reviewed), [PDF](https://www.anlp.jp/proceedings/annual_meeting/2026/pdf_dir/C5-24.pdf). FULL TEXT (PDF, parts). The model writes up to two paraphrases of the question; the next-token logits of the original and the paraphrases are averaged at every step. Qwen3 0.6B-14B, 200 questions per set. MyriadLAMA zero-shot EM, original / mean of paraphrases / ensemble: 8B 0.255 / 0.253 / 0.305, 14B 0.235 / 0.213 / 0.280; 5-shot 14B 0.365 / 0.374 / 0.460 but 0.6B and 1.7B get worse. Relation: baseline we must compare with (self-paraphrase ensemble on the Qwen3 family). Differs: logit averaging, small samples, no tail split.
- **Leviathan, Kalman, Matias 2025**, "Prompt Repetition Improves Non-Reasoning LLMs", [2512.14982](https://arxiv.org/abs/2512.14982). ABSTRACT. Repeating the input helps when reasoning is off (Gemini, GPT, Claude, Deepseek). Relation: baseline (free to add: the title appears twice).
- **Xu, Tao, Shen, Xu, Xu, Long, Lou, Ma 2024**, Re-Reading (Re2), EMNLP 2024, [2309.06275](https://arxiv.org/abs/2309.06275). ABSTRACT. Same idea on 14 reasoning sets. Relation: background.

## (g) Negative results and instability

- **Sclar, Choi, Tsvetkov, Suhr 2024**, FormatSpread, ICLR 2024, [2310.11324](https://arxiv.org/abs/2310.11324). ABSTRACT. Meaning-preserving format changes move accuracy by up to 76 points (LLaMA-2-13B); persists with more shots and instruction tuning. Relation: supports (report a range over formats, not one prompt).
- **Mizrahi, Kaplan, Malkin, Dror, Shahaf, Stanovsky 2024**, "State of What Art? A Call for Multi-Prompt LLM Evaluation", TACL, [2401.00595](https://arxiv.org/abs/2401.00595). ABSTRACT. 20 models, 39 tasks, 6.5M instances: single-prompt results are fragile. Relation: supports.
- **Salinas, Morstatter 2024**, "The Butterfly Effect of Altering Prompts", [2401.03729](https://arxiv.org/abs/2401.03729). ABSTRACT. A trailing space or an output-format request changes labels. Relation: supports.
- Negative results already listed above: GenRead on unpopular entities (Mallen); generic answer prefix (Sok); personas (Zheng; Basil); "think step by step" cue (Ma and Hewitt); more thinking budget (Zhao); verification, debate, self-refinement in closed-book extraction (Lazzaroni); self-generated context trusted when wrong (Tan); prompted chain of thought for non-symbolic tasks (Sprague); trained prompts learning the answer distribution (Zhong; Cao).

---

# Ten papers we must read in full

1. Sok et al. 2026, "On the Tip of the Tongue" (2610.23400): same candidate-generation step as ours, with oracle and gold-free numbers; read Appendix H, Tables 1, 2, 6, 14, 15.
2. Gekhman et al. 2026, "Thinking to Recall" (2603.09906): the thinking baseline on Qwen3-32B; read Figures 1, 2, 6 for the numbers the text lacks.
3. Calderon et al. 2026, "Empty Shelves or Lost Keys?" (2602.14080): the encoded-vs-recalled design and the only popularity split of a thinking gain.
4. Kalo et al. 2026, LM-KBC 2026 summary (2026.akbc-1.28), together with the winner's paper (Silchenko 2026, "Coverage is not knowledge: why closed-book knowledge base construction looks selection bound", not fetched): the closest public task to ours.
5. Lazzaroni et al. 2026 (2026.akbc-1.45): 30+ negative results on verification and selection with a 31B base model.
6. Sun et al. 2023, RECITE (2210.01296): the recitation baseline and its coverage-vs-vote error analysis.
7. Mallen et al. 2023, PopQA (2212.10511): the few-shot recipe and the GenRead-on-tail result (figures).
8. Wu et al. 2025, ZP-LKE (2404.12957): the many-shot, no-instruction baseline and the base-vs-chat finding.
9. Zhong, Friedman, Chen 2021, OptiPrompt (2104.05240): the control experiments every "better prompt extracts more" claim must pass.
10. Wang and Zhou 2024, CoT-decoding (2402.10200) with Ren et al. 2023 (2312.09300): the two halves of our method as published for other purposes.

# Threats to our novelty

| Threat | What they already have | What they do not have |
|---|---|---|
| Sok et al. 2026 (2610.23400) | The claim that recall fails at the first answer token; forced starts from the model's own top-p set and from 36 characters; oracle bounds; selection by likelihood and by continuation confidence; the conclusion that selection is the open problem | Selection by multiple choice or any recognition test; long-tail split; list answers; Qwen3-32B |
| Wang and Zhou 2024 (CoT-decoding) | Branch on the top-k alternative tokens, continue greedily, choose by confidence | Factual recall; recognition-based choice |
| Ren et al. 2023 | The model's own candidates shown as multiple choice with "none of the above" | Candidates from forced starts; use for recall rather than abstention |
| LM-KBC 2026 systems (Kalo et al.; Sun et al. 2026 "A forced answer channel...", not fetched) | Frozen models up to 32B, candidate pools from many prompts, one-token yes/no verification, list answers | Long-tail facts; a general method (they tune per relation) |
| Thinking mode (Gekhman 2026; Calderon 2026) | A simple switch that recovers 40-65% of encoded-but-not-recalled facts, tested on Qwen3-32B | If thinking-on beats us on our tail bins at similar cost, our method needs to add to it, not replace it |
| Yeom et al. 2026 | The framing "the model knows but misfires at the answer step", across scales | An intervention |
| Lazzaroni et al. 2026; Silchenko 2026 (title only) | Evidence that self-verification adds little and that closed-book extraction is "selection bound" | Our recognition signal differs (true list vs other real teams); whether it escapes their negative result is an empirical question |

The first row is the serious one: a reviewer who knows that paper will read our method as "their Appendix H with a
multiple-choice selector". The answer has to be shown with numbers: how much the multiple choice selects beyond
likelihood, on the tail, at the same number of forward passes.

# Ideas this literature suggests (my inference, not a decision)

Each idea is stated for any fact (subject, relation, answer); authorship is the testbed.

1. **Report coverage and selection separately.** For every method: the share of questions where any candidate is
   right (oracle) and the share the selector picks. Sok et al., RECITE and LM-KBC all found the two differ widely.
2. **Selector comparison at equal candidates.** On our forced-start candidates compare: total log-probability,
   continuation confidence (both from Sok et al.), a vote, the model's free choice (universal self-consistency), and
   our multiple choice. Sok et al. found the model prefers its own wrong start under likelihood; whether a
   recognition question avoids that preference is the question our method rests on.
3. **Candidates from complementary views, one selector.** Pool the forced starts with answers from other formats
   (completion format without the chat template, recite-then-answer, a paraphrase, thinking on), then choose once.
   LM-KBC's summary says repeated querying helps most when the views differ.
4. **A closed cue alphabet instead of top-k tokens.** Force each first character (36 options) rather than the top-k
   tokens: Sok et al.'s oracle for this is 64.2% vs 50.0% greedy. It is the gold-free form of the teammate's
   "true first initial" result and works for any answer string.
5. **Factual priming with thinking off.** Ask for related facts first (for any fact: other facts about the subject),
   then answer; drop primings that fail a self-check, since traces with made-up facts end wrong more often
   (Thinking to Recall, Table 1). This is the prompt-only reading of their "OFF Facts" condition.
6. **Format reinstatement as a baseline family.** Calderon et al. reach "encoded" facts by continuing
   pretraining-like text; the contest winners used base models in completion mode. Test the question against a
   source-like completion for the same fact, with and without the chat template.
7. **Every baseline by popularity bin.** Nobody reports prompt baselines by popularity on a frozen 32B model; our 13
   citation bins can.
8. **A generality check on a single-answer set.** Run the method and the baselines on EntityQuestions or
   SimpleQA-Verified with Qwen3-32B, where Thinking to Recall gives reference curves.
9. **Controls from the probing debate.** Any gain must beat an answer-prior control (the same prompt with the
   subject hidden) and a wrong-cue control (Sok et al.: a plausible wrong start costs 7-15 points).

Testbed-only note (not a method candidate): "given the true first author, the model names 17.1% of the co-authors"
is part-list cueing; it exists because authors of one paper are collaborators and says nothing about a single-answer fact.

# Searches run

Queries (web search, one run each):
- prompting methods closed-book long-tail factual recall PopQA low popularity LLM 2025
- tip-of-the-tongue large language model self-generated cues recall facts prompting
- reasoning thinking mode helps parametric knowledge recall single-hop factual questions 2026 arXiv
- generated context GenRead recitation fails rare entities long-tail hallucinated passage closed-book QA
- hint generation improves LLM question answering HintQA hints instead of retrieved or generated context
- asking the same factual question in multiple languages aggregate answers cross-lingual ensemble LLM factual accuracy
- chat template versus raw completion prompt factual recall instruction-tuned model knowledge probing difference
- commitment failure first token LLM factual; first hallucination tokens
- verbalized sampling ask LLM for multiple candidate answers with probabilities then select factual QA recall
- latent knowledge estimation in-context examples instead of prompts zero-prompt many-shot factual knowledge extraction
- LM-KBC 2026 shared task knowledge base construction from language models no retrieval no fine-tuning 32 billion parameters results
- expert persona role prompt does not improve factual question accuracy LLM study
- paraphrase ensemble question rephrasing self-consistency improves closed-book factual QA accuracy LLM tail entities
- LLM recall author list given paper title prompt format BibTeX citation completion authors accuracy hallucination 2025 2026
- self-cueing iterative recall prompting LLM associative retrieval cue generation parametric knowledge unlock answer
- few-shot demonstrations closed-book QA long-tail entities in-context examples effect PopQA EntityQuestions popularity
- prompt repetition improves non-reasoning LLMs; re-reading the question improves; repeated query factual
- thinking tokens factual recall long-tail entity popularity reasoning models SimpleQA analysis popularity 2026
- relation-wise self-consistency LM-KBC 2025 winning system knowledge base construction
- prefilling first token multiple-choice question answering LLM; answer prefix prefill improves closed-book QA
- cloze completion versus question format generative LLM factual knowledge probing which format elicits more facts instruction-tuned
- instruction "I don't know" allowed abstain prompt effect on correct answers closed-book QA accuracy
- eliciting parametric knowledge without retrieval new prompting method long-tail facts recall OpenReview ICLR 2027 submission
- LLM self-generated partial answer cue first letter / initial hint own guess improves recall closed-book QA
- GenRead recitation self-generated knowledge baseline PopQA long-tail accuracy table 2024 2025

Looked for and not found:
- A paper that splits the gain of few-shot prompting, recitation, paraphrase ensembles, self-consistency, personas
  or re-asking in another language by entity popularity.
- A method in which the model states a partial cue of the answer in words (first letter, initial) and then completes
  it, or one that chooses among forced-start candidates by multiple choice.
- A controlled chat-template vs plain-completion study on the same chat model's weights (the LM-KBC result
  compares a base checkpoint with its instruction-tuned sibling).
- A head-to-head of cloze vs question format on instruction-tuned models.
- The effect of an "I don't know is allowed" instruction on the number of correct answers.
- Any prompt-format study of title-to-authors recall (BibTeX, reference-list or page-style formats); the 2025-2026
  citation papers found measure error rates, not format effects.
- An OpenReview page of an ICLR 2027 submission on this topic (the search returned none).
- Per-model numbers for Qwen3-32B in Thinking to Recall (figures only).

Leads seen only in search results, NOT fetched and NOT verified (do not cite from here):
- Albert-Roulhac and Zouaq 2025, ReWiSe (LM-KBC 2025 winner on Qwen3-8B, relation-wise self-consistency over 20
  samples, macro-F1 44% vs baseline 21% per the snippet): https://ceur-ws.org/Vol-4041/paper7.pdf
- Silchenko 2026, Kunze and Both 2026 (MAVE), Sun, Wei, Hsieh 2026, Sasaki 2026, Tym 2026: AKBC 2026 system papers
  named in the task summary: https://aclanthology.org/2026.akbc-1/
- CALM (cross-lingual majority vote as an alignment target): arXiv 2501.18457. "Found in Translation": arXiv 2505.21999.
- "The Price of Format: Diversity Collapse in LLMs": arXiv 2505.18949.
- "More Thinking, Less Reading?" (NeurIPS 2026): https://neurips.cc/virtual/2026/163672
- Rao and Callison-Burch 2026, BibTeX citation hallucinations in agents: arXiv 2604.03159.
- I-CALM (prompt-only abstention with partial credit): arXiv 2604.03904. Abstention survey: arXiv 2407.18418.
- Semantic consistency / Ask-to-Choose: arXiv 2308.09138. MemoCue (cues for human recall): arXiv 2507.23633.
- "Fine Tuning vs. Retrieval Augmented Generation for Less Popular Knowledge": arXiv 2403.01432.
