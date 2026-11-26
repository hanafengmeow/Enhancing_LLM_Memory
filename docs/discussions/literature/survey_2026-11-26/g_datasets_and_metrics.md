# G. Datasets, benchmarks and metrics for closed-book recall of long-tail facts (survey of 2026-11-26)

**Status:** literature notes from one research agent, not decisions. Nothing here was re-checked by a second reader.

**How to read this file**
- Every item has a URL that was fetched in this session (2026-11-26). Read level per item:
  FULL TEXT = the paper's HTML (arXiv or ar5iv) was fetched; ABSTRACT = only the abstract page; CARD = a dataset card,
  GitHub README or API page; items seen only in search results are not listed as items, they are named in "Searches run".
- Caveat on FULL TEXT: pages were read through a fetch tool that answers questions about the page and reads at most the
  first 100,000 characters per call. Tables that exist only as figures were not readable. Before any number below goes
  into our paper, check it against the PDF.
- Every number is "their claim" (the authors'), with the table or section when the fetch gave one.
- Items already in `../report_closest_work.md` (Agrawal 2305.18248, Niimi 2511.08877, Chen 2604.18880, Algaba
  2405.15739, Balepur 2402.12483, CoVe 2309.11495, Orgad 2410.02707, Kadavath, SelfCheckGPT) were not fetched again and
  are not repeated; where this file corrects that report, it says "CORRECTION".
- "Relation to us" is one of: dataset we could use | baseline we must compare with | supports | contradicts | background.

---

## Key question 1: PopQA, everything needed to run our method on it

### Takeaway
PopQA has 14,267 questions in its public file, 16 relations, a built-in popularity field (monthly Wikipedia page views of
the subject, `s_pop`, median 975) and alias lists for the answer. The field reports it in two ways: the full set, and the
"long-tail subset" of 1,399 questions with fewer than 100 monthly views (Self-RAG's subset). I found no published
closed-book PopQA number for Qwen3-32B; the nearest are Qwen3-8B 21.45% (full set) and Llama-3-70B-Instruct 40.63% EM
(DeCoRe) or 28.9% (long-tail subset, InstructRAG). Published decoding and steering methods move closed-book PopQA by
about 0 points (DoLa, DeCoRe) or make it worse (ITI: 26.64 -> 15.63 on Llama-3-8B); only training-time RL shows +4 to +6.

### Cited findings

**The dataset**
- Paper: Mallen, Asai, Zhong, Das, Khashabi, Hajishirzi, "When Not to Trust Language Models", ACL 2023, arXiv 2212.10511.
  FULL TEXT (ar5iv). [abs](https://arxiv.org/abs/2212.10511), [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.10511)
- Size: "14k" in the abstract; Appendix B says 14,282 questions were run on GPT-3; the Hugging Face file has 14,267 rows,
  one split called `test`. [HF viewer statistics](https://datasets-server.huggingface.co/statistics?dataset=akariasai/PopQA&config=default&split=test), [HF page](https://huggingface.co/datasets/akariasai/PopQA)
- How built (Section 3.3, Appendix A): Wikidata triples of 16 relations, turned into questions with hand-written
  templates ("What is [subj]'s occupation?"); sampling is weighted towards rarer subjects by a rule on the subject
  aliases' term frequency in an 800 MB sample of C4; at most 2,000 triples per relation. [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.10511)
- Per-relation counts (from the Hugging Face viewer statistics, they sum to 14,267): screenwriter 1,999; director 1,999;
  genre 1,619; producer 1,520; author 1,514; composer 978; country 838; capital 645; place of birth 584; father 570;
  sport 547; occupation 532; capital of 363; religion 338; mother 187; color 34. [HF viewer statistics](https://datasets-server.huggingface.co/statistics?dataset=akariasai/PopQA&config=default&split=test)
- Fields: `subj`, `prop`, `obj`, their Wikidata ids and URIs, `s_aliases`, `o_aliases`, `s_wiki_title`, `o_wiki_title`,
  `s_pop`, `o_pop`, `question`, `possible_answers` (the list of accepted answer strings). [HF README](https://huggingface.co/datasets/akariasai/PopQA/raw/main/README.md)
- Popularity: `s_pop` and `o_pop` are monthly Wikipedia page views of the subject and of the object. Neither the paper
  nor the card says which month. `s_pop`: min 2, median 975, mean 18,891, max 15.1 million; `o_pop`: min -2, median
  16,170. [HF viewer statistics](https://datasets-server.huggingface.co/statistics?dataset=akariasai/PopQA&config=default&split=test), [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.10511)
- Licence: the Hugging Face card states none (no YAML header); the GitHub repository that also holds `data/popQA.tsv`
  is MIT. [HF README](https://huggingface.co/datasets/akariasai/PopQA/raw/main/README.md), [GitHub](https://github.com/AlexTMallen/adaptive-retrieval)
- Standard prompt (Section 4.1): "Q: <question> A:"; GPT-3 zero-shot, GPT-Neo and OPT with 15 in-context examples, one
  from each of the other 15 relations. [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.10511)
- Standard metric (Section 3.1): accuracy; a prediction is correct if any substring of it exactly matches any gold
  answer (so: alias substring match, no judge). [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.10511)
- How Mallen et al. split popularity: bins of log10(page views) in Figure 5, with log10 = 4 named as the line for
  "popular"; a separate report on the 4,000 least popular questions; per-relation correlation between log popularity and
  correct/incorrect (Figure 4, up to about 0.4 for GPT-3 davinci-003; weaker for country and sport, where they suspect
  surface cues; stronger for occupation, author, director); Figure 8 uses log popularity standardised per relation; bins
  under 40 questions are dropped. Error bars: 95% intervals, Wilson intervals in Figures 6 and 8. No significance test.
  [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.10511)
- Tuning hygiene in the PopQA paper itself: their adaptive-retrieval threshold is picked per relation on 75% of PopQA
  and scored on the other 25%, averaged over 100 random splits (Appendix B). PopQA has no official dev split. [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.10511)
- Known defect: LongTailQA (Xion et al., LREC 2026) says 8-30% of long-tail questions in PopQA, WiTQA and EntityQuestions
  name an entity whose name is not unique, and that removing the ambiguity raises accuracy by up to 24.7%. ABSTRACT + CARD.
  [ACL Anthology](https://aclanthology.org/2026.lrec-1.405/), [GitHub](https://github.com/williamx854/LongTailQA-Benchmark)

**Closed-book PopQA numbers for open models (no retrieval). The subsets and matching rules differ, so rows are not comparable across papers.**

| Source (read level) | Subset | Matching | Model: accuracy % |
|---|---|---|---|
| Mallen et al. 2023, Section 4.2 (FULL TEXT) [link](https://ar5iv.labs.arxiv.org/html/2212.10511) | full | alias substring | GPT-3 davinci-003 about 35; the 20B GPT-Neo-family model about 25; on the 4,000 least popular: 19 (davinci-003), 16 (20B), 15 (6B) |
| Self-RAG, Asai et al., arXiv 2310.11511, Table 2 (FULL TEXT, first 100k chars) [link](https://ar5iv.labs.arxiv.org/html/2310.11511) | long-tail subset, 1,399 questions with < 100 monthly views | gold answer included in the output | Llama2-7B 14.7; Llama2-13B 14.7; Alpaca-7B 23.6; Alpaca-13B 24.4; ChatGPT 29.3 |
| InstructRAG, arXiv 2406.13629 (FULL TEXT) [link](https://arxiv.org/html/2406.13629) | 1,399 test (the other 12,868 are their "train") | gold answer included | Llama-3-Instruct 8B 22.8; Llama-3-Instruct 70B 28.9; ChatGPT 29.3 |
| DeCoRe, Gema et al., arXiv 2410.18860, Table 2 (FULL TEXT, first 100k chars; the subset is in an appendix I did not reach) [link](https://arxiv.org/html/2410.18860) | PopQA, size not seen | EM | Llama3-8B-Instruct greedy 26.64; Llama3-70B-Instruct greedy 40.63 |
| Soudani, Kanoulas, Hasibi, SIGIR-AP 2024, arXiv 2403.01432, Table 3 (FULL TEXT) [link](https://arxiv.org/html/2403.01432) | full | answer is a substring of the response | Llama3-chat 8B 32.5; Mistral 7B about 21; smaller models about 8-17 |
| "Beyond Math and Code" (CorVer), arXiv 2605.29648, Table 1 (FULL TEXT, first 100k chars) [link](https://arxiv.org/html/2605.29648) | full test, 14,267 | normalised two-way substring with aliases; refusals score 0 | Llama-3.2-3B 18.54; Llama-3.1-8B 31.97; Qwen3-4B 17.73; Qwen3-8B 21.45 |

**Decoding, steering and training methods with closed-book PopQA results**
- DeCoRe Table 2 (their claim; no significance test on this table): Llama3-8B-Instruct greedy 26.64; ITI 15.63; DoLa
  26.58 / 26.49; activation decoding 26.38; DeCoRe 26.86 / 26.88. Llama3-70B-Instruct greedy 40.63; ITI 39.62;
  contrastive decoding 37.03; DoLa 40.65 / 40.00; activation decoding 40.53; DeCoRe 40.74 / 40.58. So the best published
  decoding gain is about +0.2 points and ITI loses 11 points on the 8B model. [DeCoRe](https://arxiv.org/html/2410.18860)
- CorVer Table 1 (training-time RL with GRPO, not a frozen model): Llama-3.1-8B 31.97 -> 36.69 (CorVer), 36.77 (FSPO);
  Qwen3-8B 21.45 -> 27.57; Qwen3-4B 17.73 -> 22.16; Llama-3.2-3B 18.54 -> 26.26. [CorVer](https://arxiv.org/html/2605.29648)
- Yang et al., "Beyond Reasoning: RL Unlocks Parametric Knowledge", arXiv 2605.07153. ABSTRACT only: about 27% average
  relative gain in closed-book one-hop QA; answers never seen in 128 pre-RL samples (about 18% of the training data)
  give about 83% of the gain. The abstract does not name the datasets. [abs](https://arxiv.org/abs/2605.07153)
- "Friends and Grandmothers in Silico: Localizing Entity Cells", Yona, Barzilay, Karasik, Geva, arXiv 2604.01404.
  ABSTRACT: on a curated PopQA subset, switching on one entity-selective MLP neuron in Qwen2.5-7B restores the correct
  answer "for most entities"; no percentages in the abstract. The neuron is found knowing the entity, so it is a
  mechanism study, not a test-time method. [abs](https://arxiv.org/abs/2604.01404)
- KEEN, Gottesman and Geva, EMNLP 2024, arXiv 2406.12673. FULL TEXT: 3,472 PopQA subjects, 42 relations (26 added),
  subject-disjoint split 65/15/20 (train 2,223 entities / 12,324 questions; dev 555 / 3,003; test 694 / 3,821);
  popularity = page views 2000-2023; correlation of popularity with per-entity QA accuracy only 0.25-0.32 (Table 2).
  [KEEN](https://arxiv.org/html/2406.12673)
- A PopQA leaderboard (sota2.com) lists Qwen3-32B rows of 44.3-64.5, but every one is a retrieval or search-RL setting
  (RAG 59.3, Search-o1 60.8, Search-R1 57.8, IRCoT 44.3); no closed-book row. CARD. [leaderboard](https://www.sota2.com/research/sota/question-answering-on-popqa-test)

### Inferences (mine)
- To be comparable we should report PopQA twice: the full 14,267 with alias substring match, and the 1,399 long-tail
  subset, and state which. A Qwen3-32B closed-book number does not seem to exist in print, so our own unsteered run is the
  baseline; expect it between Qwen3-8B (21.45 full) and Llama-3-70B (40.63 EM).
- PopQA's `author`, `director`, `screenwriter`, `producer`, `composer`, `father`, `mother` relations (8,767 questions) have
  person-name answers, like our testbed. `genre`, `sport`, `religion`, `color`, `country`, `occupation` have a small
  answer vocabulary: a 4-option recognition test is easy to guess there and the top-k first tokens will often contain
  the answer by chance. Report per relation, and consider the person-answer relations as the main PopQA result.
- Distractors can be built inside PopQA: other `obj` values of the same `prop`, matched on `o_pop`. This is my inference;
  no paper I fetched does exactly this on PopQA.
- PopQA has no dev split. If our method tunes k or a threshold, we need our own split by subject entity (KEEN's
  subject-disjoint 65/15/20 is the precedent).
- The absence of working decoding or steering baselines on closed-book PopQA (DeCoRe's table) supports our framing, and
  sets a low bar: a frozen-model gain of +2 points on PopQA would be larger than anything in that table.

### Gaps
- Qwen3-32B, Qwen2.5-32B and Llama-3.3-70B closed-book PopQA: not found (two searches).
- Per-popularity-bin numbers of the PopQA paper are only in figures; not readable.
- Which month the page views come from: not stated anywhere I read.
- A contrastive-decoding paper (arXiv 2405.02750) was reported by the search engine to give Llama-2-70B closed-book PopQA
  40.98; I did not fetch it, so it is not verified.
- Whether `possible_answers` lists all valid objects for relations with several true answers (producer, screenwriter):
  not checked (would need the data, which I did not download).

---

## Key question 2: which dataset is the best second testbed for "recognised but not recalled"

### Takeaway
PopQA is the right first choice (the advisor's choice, the field's standard long-tail set, popularity built in, many
baselines). The set where the closest papers already report our model is EntityQuestions restricted to four relations
(P26 spouse, P176 manufacturer, P264 record label, P50 author): both Inside-Out and Thinking to Recall use it with
Qwen3-32B. WikiProfile is the only set that ships a ready multiple-choice recognition test next to the recall question.

### Cited findings: comparison table (all cells from the items catalogued in the next part; "inference" marks mine)

| Candidate | Rare facts | Popularity signal in the data | Answer form, aliases | Distractors for a recognition test | Published closed-book numbers near our models | Licence, access |
|---|---|---|---|---|---|---|
| PopQA | 14,267 questions; 1,399 with < 100 monthly views; median 975 views | yes: `s_pop`, `o_pop` | single short answer; `possible_answers` aliases | not provided; same-relation objects matched on `o_pop` (inference) | many (table above): Llama-3-8B 22.8-32.5, Llama-3-70B 28.9-40.63, Qwen3-8B 21.45; none for Qwen3-32B | card states none; GitHub repo MIT |
| EntityQuestions (4 relations of Inside-Out) | about 1,700-1,770 test questions after filtering; greedy accuracy of 8B models about 21% | no field; must be added (Sciavolino used Wikipedia hyperlink counts; Soudani and LongTailQA add page views) | single entity; Inside-Out removed multi-answer questions | not provided; Inside-Out uses the model's own 1,000 samples as wrong answers | Llama-3-8B 22.1, Mistral-7B 18.8, Gemma-2-9B 22.7 greedy (Inside-Out Table 1); Qwen3-32B used in Inside-Out 4.5 and in Thinking to Recall (curves only) | MIT (README) |
| WiTQA | 14,837 questions binned down to subject-relation count 1-5 | yes: S count, S-R count, page views | aliases of all valid objects | not provided | only in figures | CC BY-SA 4.0 |
| Head-to-Tail | 18,171 questions; tail = last third of cumulative popularity; Academics domain 2,946 (MAG, DBLP) | yes by construction (head/torso/tail) | short answers; LLM judge | not provided | Llama 2 70B 11.8 overall, 6.1 tail; old models only | scripts only, CC BY-NC 4.0; data must be rebuilt and will differ |
| WikiProfile (Empty Shelves) | 2,150 facts; bottom vs top 20% by page views | yes (page views 2023-2025) | single unambiguous object; Gemini autorater | yes: 3 same-type distractors per question, direct and reverse | Gemma3 1B-27B only among open models | CC BY-SA 4.0, Hugging Face |
| SimpleQA / SimpleQA Verified | 4,326 / 1,000 hard questions | none | single answer; LLM grader with "not attempted" | not provided | frontier models; Qwen3-32B in Thinking to Recall (curves) | simple-evals GitHub / Kaggle |
| Kandpal's TriviaQA and NQ with document counts | large | yes: relevant-document count in 5 pre-training corpora | TriviaQA aliases; EM | not provided | BLOOM, GPT-3 era models | GitHub release of entity data |
| BEAR / KAMEL / LAMA family | BEAR 7,731 (or 40,916); KAMEL 234 relations x 400 | none | BEAR is already a ranking over answer options | BEAR: built in | old or small models | KAMEL CC BY-NC 4.0 |
| QAMPARI (list answers) | 2,000 dev+test, at least 5 answers each (mean 13.23) | none | sets with Wikidata aliases; precision, recall, F1 | not provided | text-davinci-003 closed-book F1 13.8 | project page |
| Dreaming Up Authors (ours now) | 9,108 papers, 13 citation bins | yes: citation count | list of 1-20 names; L1-L4 matcher | three kinds in the release | GPT-4o, DeepSeek-R1, Claude Sonnet 4.5 | no licence stated |

Sources for the table: [PopQA](https://ar5iv.labs.arxiv.org/html/2212.10511), [EntityQuestions README](https://github.com/princeton-nlp/EntityQuestions), [Inside-Out](https://arxiv.org/html/2503.15299), [Thinking to Recall](https://arxiv.org/html/2603.09906), [WiTQA](https://arxiv.org/html/2402.13492v2), [WiTQA GitHub](https://github.com/megagonlabs/witqa), [Head-to-Tail](https://ar5iv.labs.arxiv.org/html/2308.10168), [Head-to-Tail GitHub](https://github.com/facebookresearch/head-to-tail), [WikiProfile card](https://huggingface.co/datasets/google/WikiProfile), [Empty Shelves](https://arxiv.org/html/2602.14080), [SimpleQA](https://arxiv.org/html/2411.04368), [SimpleQA Verified](https://arxiv.org/abs/2509.07968), [Kandpal](https://ar5iv.labs.arxiv.org/html/2211.08411), [BEAR](https://arxiv.org/abs/2404.04113), [QAMPARI](https://ar5iv.labs.arxiv.org/html/2205.12665), [Dreaming Up Authors README](https://github.com/quinnzhong1/dreaming-up-authors).

### Inferences (mine)
- Order I would suggest (not a decision): (1) PopQA, full set and long-tail subset, per relation; (2) EntityQuestions on
  P26, P176, P264, P50 with Inside-Out's filters, because two of the closest papers give numbers there on Qwen3-32B and
  on Llama-3-8B, and P50 (author of a work) links back to our testbed; (3) WikiProfile as a small check that our
  recognition label agrees with a published multiple-choice set.
- For the general claim ("any fact"), PopQA and EntityQuestions are single-answer facts, which is exactly the restatement
  the project's research rule asks for; our authorship set stays the list-valued testbed.
- Head-to-Tail's Academics domain is the closest in content to ours, but the data are not released (scripts only) and its
  numbers are for 2023 models, so it costs more and compares with less.

### Gaps
- EntityQuestions' per-relation sizes: the paper says "up to 1,000 facts" per relation for evaluation; Soudani et al.
  count 17.3K test questions; I did not find a table of sizes.
- No published set has all four things at once (popularity field, aliases, ready distractors, numbers on Qwen3-32B).

---

## Key question 3: how the closest papers define popularity bands, and which statistics they report

### Takeaway
There is no standard band. Each paper uses its own popularity measure and cut, and most report only point estimates per
band, with Wilson or bootstrap intervals in the better ones. Paired tests on the same questions are the exception.

### Cited findings

| Paper | Popularity measure | Bands | Statistics reported |
|---|---|---|---|
| Mallen et al. 2023 (PopQA) [link](https://ar5iv.labs.arxiv.org/html/2212.10511) | monthly Wikipedia page views of the subject | log10 bins; "popular" at log10 >= 4; the 4,000 least popular; per-relation z-scored log popularity | 95% intervals, Wilson intervals; correlation per relation; no tests |
| Self-RAG [link](https://ar5iv.labs.arxiv.org/html/2310.11511) | same field | one cut: < 100 monthly views (1,399 questions) | point estimates |
| Soudani et al. 2024 [link](https://arxiv.org/html/2403.01432) | page views | five buckets, log10 for PopQA and WiTQA, log2 for EntityQuestions | Wilcoxon test (p < 0.01) on accuracy |
| Sciavolino et al. 2021 (EntityQuestions) [link](https://ar5iv.labs.arxiv.org/html/2109.08535) | Wikipedia hyperlink count of the entity | buckets of about equal cumulative frequency | macro-average over relations |
| Maekawa et al. 2024 (WiTQA) [link](https://arxiv.org/html/2402.13492v2) | S-R count (triples with that subject and relation in Wikipedia), S count, page views | [1,5), [5,10), [10,50), [50,100), [100,500), [500,1000), 1000+; also above/below the median | EM per bin (figures) |
| Sun et al. 2024 (Head-to-Tail) [link](https://ar5iv.labs.arxiv.org/html/2308.10168) | per source: IMDb votes, Goodreads rating count, MAG citations, DBLP number of works, DBpedia triple count | head = top entities holding 1/3 of the total popularity, torso = next 1/3, tail = last 1/3 | accuracy, hallucination rate, missing rate (A + H + M = 100%) per band |
| Kandpal et al. 2023 [link](https://ar5iv.labs.arxiv.org/html/2211.08411) | number of pre-training documents that contain both the question entity and the answer entity | log-spaced bins (1-10, 10-100, ...); bins under 500 examples dropped | accuracy per bin; a causal re-training check |
| Calderon et al. 2026 (Empty Shelves) [link](https://arxiv.org/html/2602.14080) | Wikipedia page views Feb 2023 - Jun 2025 | bottom 20% vs top 20% | FDR-corrected tests for phrasing (Benjamini-Yekutieli); bootstrap 90% intervals for the sampling analysis; no intervals on the main results in the text I saw |
| He et al. 2024 (MINTQA) [link](https://arxiv.org/html/2412.17032) | frequency of the triple in a Wikipedia dump | unpopular = [1, 10), popular >= 50, the middle dropped | accuracy (answer contained) |
| Zhong et al. 2026 (Dreaming Up Authors) [link](https://github.com/quinnzhong1/dreaming-up-authors) | citation count | 13 exponentially spaced bins, 0-2 up to 4097+ | Wilson 95% intervals; paired bootstrap over papers for prompt comparisons; OLS, mixed-effects and fractional-logit regressions |
| Gekhman et al. 2025 (Inside-Out) [link](https://arxiv.org/html/2503.15299) | none | none | paired t-test, p < 0.05 |
| Gekhman et al. 2026 (Thinking to Recall) [link](https://arxiv.org/html/2603.09906) | none | none | pass@k curves; 95% intervals in one figure only; no tests |

- Recommended practice from Miller, "Adding Error Bars to Evals" (arXiv 2411.00640, FULL TEXT): standard errors from the
  central limit theorem; clustered standard errors when questions come in related groups; inference on question-level
  paired differences when two systems answer the same questions; power analysis; report the number of questions and of
  clusters. [link](https://arxiv.org/html/2411.00640)

### Inferences (mine)
- Our paired bootstrap over author blocks is in line with the best practice in this literature (Zhong et al. bootstrap
  over papers; Miller asks for clusters). On PopQA the natural cluster is the subject entity (and, for person answers,
  the answer entity, since one director answers many questions).
- A reviewer will accept either log10 page-view bins (Mallen) or the < 100 cut (Self-RAG) on PopQA. Using both costs
  nothing.

### Gaps
- No paper I read reports the smallest detectable effect per band.

---

## Key question 4: which papers cite "Dreaming Up Authors", and what they did with it

### Takeaway
None yet. The paper reached arXiv on 2026-11-17 and the ACL Anthology in the EMNLP 2026 proceedings; Semantic Scholar
and OpenAlex both return zero citing works on 2026-11-26.

### Cited findings
- CORRECTION to `report_closest_work.md` ("No arXiv version found", "EMNLP 2026 from the filename only"): the paper is
  arXiv 2611.23530 (submitted 17 Nov 2026), EMNLP 2026 main conference, pages 53827-53863, DOI
  10.18653/2026.emnlp-main.2372; authors Sijia Zhong, Tamir Yirga, Yijia Ma, Thai Le, Yifan Hu. ABSTRACT.
  [arXiv](https://arxiv.org/abs/2611.23530v1), [ACL Anthology](https://aclanthology.org/2026.emnlp-main.2372/)
- Abstract (their claim): 1.92 million papers in eight disciplines as the pool; hallucination rates from above 98% for
  rarely cited papers to below 37% for highly cited ones across three LLMs; failures are "primarily" retrieval limits,
  not missing knowledge. [arXiv](https://arxiv.org/abs/2611.23530v1)
- Citing works: Semantic Scholar's citations endpoint for arXiv:2611.23530 returns an empty list; OpenAlex lists the
  work (W7224446005) with cited_by_count 0. [Semantic Scholar API](https://api.semanticscholar.org/graph/v1/paper/arXiv:2611.23530/citations?fields=title,year,externalIds,venue&limit=100), [OpenAlex](https://api.openalex.org/works?search=%22Dreaming%20Up%20Authors%22&per-page=5)
- The public code and data release (README, CARD level): evaluation set 9,108 papers (8 fields x 13 citation bins, up to
  100 per cell); a prevalence-proxy set of 6,048 papers and a resample of 6,047; source Open Academic Graph v2 matched to
  Semantic Scholar; released LLM answers for GPT-4o, DeepSeek-R1, Claude Sonnet 4.5; hidden-state analysis on Qwen3-32B
  and Mistral-Small-3.2-24B; temperature 0. Name matcher levels L1-L4 (exact, Unicode-folded, letters only, surname plus
  full first name or first initial); a surname-only match (L5) counts as one made-up and one missed author. Statistics:
  Wilson 95% intervals, paired bootstrap over papers, regressions. No licence is stated. [GitHub README](https://github.com/quinnzhong1/dreaming-up-authors)
- CORRECTION / addition on the multiple choice: the release supports three distractor constructions: `original` (three
  random same-field teams of the same size, the main result), `same_field_swap` (the true list with one author replaced
  by a random same-field author) and `collaborator_swap` (one non-first author replaced by a collaborator of the first
  author); it reports raw and chance-corrected accuracy and a recall-recognition gap. [GitHub README](https://github.com/quinnzhong1/dreaming-up-authors)

### Inferences (mine)
- Our work can be the first to cite and build on it; "first intervention on this benchmark" is a safe claim today and
  should be re-checked at submission time.
- Their harder distractors (`same_field_swap`, `collaborator_swap`) are a ready robustness check for our "recognised"
  label, which uses real teams of other papers (the easy kind).

### Gaps
- Google Scholar's "cited by" page cannot be fetched by this tool; a manual look is needed. Papers that cite the earlier
  anonymous PDF without the title would not be found by these two indexes.

---

# Catalogue by type

## (a) Long-tail factual QA sets with a popularity signal

**PopQA.** See key question 1. Relation to us: dataset we could use (first choice). Differs from authorship: one short
answer, popularity = page views instead of citations, templates instead of one question.

**EntityQuestions.** Sciavolino, Zhong, Lee, Chen, EMNLP 2021, arXiv 2109.08535. FULL TEXT (ar5iv) + README.
[abs](https://arxiv.org/abs/2109.08535), [ar5iv](https://ar5iv.labs.arxiv.org/html/2109.08535), [GitHub](https://github.com/princeton-nlp/EntityQuestions)
- Contains: 24 Wikidata relations sampled from T-REx (relations with more than 2,000 triples, not few-answer relations),
  hand-written templates; P50 "Who is the author of [E]?", P170 "Who was [E] created by?", P175 "Who performed [E]?",
  P112 "Who founded [E]?"; up to 1,000 facts per relation for evaluation; train/dev/test folders per relation; extra
  "no-overlap" splits where train subjects share no token with the test set.
- Popularity: not a field; the paper buckets entities by Wikipedia hyperlink count.
- Licence: MIT (README); built from T-REx (MIT) and Wikidata (CC0). Download: the Princeton zip named in the README.
- Numbers: built for retrievers; closed-book numbers come from later papers (Inside-Out, Thinking to Recall, SliCK).
- Relation to us: dataset we could use (second choice; the closest papers' set). Differs: single entity answers; no
  popularity field; no aliases stated in the README.

**Head-to-Tail.** Sun, Xu, Zha, Liu, Dong, NAACL 2024, arXiv 2308.10168. FULL TEXT (ar5iv) + README.
[abs](https://arxiv.org/abs/2308.10168), [ar5iv](https://ar5iv.labs.arxiv.org/html/2308.10168), [GitHub](https://github.com/facebookresearch/head-to-tail)
- Contains: 18,171 questions from 423 templates (Table 2): Movie 3,093 (IMDb), Book 3,000 (Goodreads), Academics 2,946
  (MAG and DBLP), Open 9,132 (DBpedia). Head/torso/tail by thirds of cumulative popularity, per entity type and domain.
- Prompt: "Answer the following question in as few words as possible. Say "unsure" if you don't know." (few-shot is the
  main setting). Metrics: accuracy A, hallucination rate H, missing rate M, A + H + M = 100%; ChatGPT as judge, which
  agreed with humans on 98% of 840 answers; EM, token F1 and ROUGE-L also given (Table 8).
- Numbers (their claim, all domains): GPT-4 30.9 accurate / 19.7 hallucinated, head 40.3, torso 33.4, tail 19.0; Llama 2
  70B 11.8 / 34.0, head 16.2, torso 13.2, tail 6.1; LLaMA-33B 18.2 / 80.0, tail 8.8. Academics is the hardest domain:
  GPT-4 10.0 overall, 15.8 head, 3.9 tail; Llama 2 70B 9.8 with 41.0 hallucinated.
- Access: only generation scripts are released, CC BY-NC 4.0; regenerated data will differ from the paper's.
- Relation to us: supports (academic facts are the hardest long-tail domain; tail accuracy is a fraction of head) and
  background for the three-way metric (answered right / wrong / not answered). Differs: mostly single answers; old models.

**WiTQA.** Maekawa, Iso, Gurajada, Bhutani (Megagon Labs), arXiv 2402.13492. FULL TEXT + README.
[paper](https://arxiv.org/html/2402.13492v2), [GitHub](https://github.com/megagonlabs/witqa)
- Contains: 14,837 questions, 13,251 subjects, 7,642 objects, 32 relations; popularity of the subject (S count) and of
  the subject-relation pair (S-R count) from Wikipedia, plus page views; up to 200 triples per relation per S-R bin.
  Answers: every object that is valid in Wikidata, with aliases. Metric: alias substring match. Prompt: "Question:
  {{question}} Answer: <answer only>". Licence CC BY-SA 4.0.
- Numbers: per-bin numbers are in figures only; text: Flan-T5-large reaches about 80% above S-R count 1000.
- Relation to us: dataset we could use (third choice); its S-R count is a popularity of the fact, not only of the
  entity, which is closer to our citation count. Differs: single answers.

**Kandpal et al.** "Large Language Models Struggle to Learn Long-Tail Knowledge", Kandpal, Deng, Roberts, Wallace,
Raffel, ICML 2023, arXiv 2211.08411. FULL TEXT (ar5iv). [abs](https://arxiv.org/abs/2211.08411), [ar5iv](https://ar5iv.labs.arxiv.org/html/2211.08411)
- Contains: TriviaQA and Natural Questions linked to five corpora (The Pile, ROOTS-en, C4, OpenWebText, Wikipedia) with
  DBpedia Spotlight; "relevant document count" = documents with both the salient question entity and the answer entity;
  a human check found about 60% of sampled documents relevant. 4-shot prompts, greedy, exact match.
- Numbers: BLOOM-176B from 25% to above 55% as the count goes from 10^1 to 10^4; humans show the opposite trend on NQ.
- Relation to us: supports and background (the frequency link is causal in their re-training check). Differs: frequency
  in the training corpus, which we cannot get for Qwen3; single answers.

**LongTailQA.** Xion, Hadler, Cofala, Idahl, Roy, Nejdl, LREC 2026. ABSTRACT + README.
[ACL Anthology](https://aclanthology.org/2026.lrec-1.405/), [GitHub](https://github.com/williamx854/LongTailQA-Benchmark)
- Contains: about 6.5k disambiguated long-tail questions drawn from PopQA, EntityQuestions and WiTQA (DisambPopQA,
  DisambEntityQA, DisambWITQA); popularity = average monthly page views in 2023 (a script in the repo); MIT.
- Their claim: 8-30% of long-tail questions name a non-unique entity; disambiguation raises accuracy by up to 24.7%.
- Relation to us: dataset we could use (a cleaner PopQA), and a pitfall to state. Differs: single answers.

**WikiProfile / "Empty Shelves or Lost Keys?"** Calderon, Ben-David, Gekhman, Ofek, Yona, arXiv 2602.14080. FULL TEXT
(first 100k chars) + CARD. [paper](https://arxiv.org/html/2602.14080), [HF card](https://huggingface.co/datasets/google/WikiProfile)
- Contains: 2,150 facts from 2,125 Wikipedia pages, 9 topics, 19 entity types; 10 questions per fact: 2 encoding
  (sentence completion, question in context), 4 recall (direct and reverse, two phrasings each), 4 multiple choice with
  3 distractors of the same entity type; 8 samples per question at temperature 1; options shuffled so each is correct
  twice in the 8. Judge: Gemini-2.5-Pro autoraters; 98.2% agreement with a GPT-5 grader. "Encoded" = at least one
  encoding question graded above 0.5; "known" = all four recall questions above 0.5. Licence CC BY-SA 4.0.
- Numbers (their claim): frontier models encode 95-98% of facts; 26-34% are not recalled directly (11-12% with
  thinking); Gemini-3-Pro recall 84.6% on popular vs 63.3% on rare facts while encoding is 99.5% vs 94.5%.
- Relation to us: supports (recall, not storage, is the bottleneck) and dataset we could use for the recognition label.
  Differs: "encoded" is tested by completion in a Wikipedia-like context, not by multiple choice; no open model near our
  size except Gemma3 up to 27B; single answers.

**Inside-Out.** Gekhman et al., arXiv 2503.15299. FULL TEXT (both halves). [paper](https://arxiv.org/html/2503.15299)
- Data: EntityQuestions P26, P176, P264, P50; 500 test questions per relation before filtering, 10% dev, 500 train per
  relation for the probe; after filtering (Table 3): Llama-3-8B 1,770 test / 198 dev; Mistral-7B 1,683 / 189; Gemma-2-9B
  1,735 / 195. Filters: more than one gold answer, the answer inside the question, duplicates, judge errors; no subject
  or object overlap between train and test; about 8% of questions dropped because every sample was right.
- Prompt: system "Your job is to answer an entity-centric question. You need to answer with the correct entity, without
  any additional information."; user asks for the entity only, or "None".
- Sampling: 1 greedy + 1,000 samples at temperature 1 (200 for Qwen3-32B). Judge: Qwen2.5-14B-Instruct with a
  step-by-step prompt per relation, run only when exact match fails; against 1,080 human labels: accuracy 99.76-100%,
  precision 90.76 (P176) to 100; exact match alone has recall of only 18.56% (P176) to 39.58% (P264).
- Numbers (their claim): greedy accuracy Llama-3-8B 22.1, Mistral-7B 18.8, Gemma-2-9B 22.7 (Table 1); the gold answer
  never sampled in 56% of questions; probe selection among 1,000 samples 23.7 vs greedy 21.2; 32.0 when the gold answer
  is added to the candidates. Tests: paired t-test.
- Relation to us: baseline we must compare with (select among the model's own candidates) and dataset recipe. Differs:
  selection by a trained probe, not by the model's own multiple choice; single answers.

**Thinking to Recall.** Gekhman et al., arXiv 2603.09906. FULL TEXT. [paper](https://arxiv.org/html/2603.09906)
- Data: SimpleQA-Verified (1,000) and EntityQuestions (1,000 = 250 from each of P176, P264, P50, P26). Models:
  Gemini-2.5-Flash, Gemini-2.5-Pro, Qwen3-32B (thinking ON: T 0.6, top-p 0.95, top-k 20; OFF: T 0.7, top-p 0.8, top-k
  20). Metric: pass@k with 100 samples per question, k = 1..100, unbiased estimator. Judge: Gemini-2.5-Flash autorater
  with the SimpleQA prompt; no human check of the grader reported.
- Numbers: Gemini-2.5-Flash pass@1 OFF 0.206 on SimpleQA-Verified and 0.457 on EntityQuestions; reasoning ON "nearly
  doubles" pass@k for Qwen3-32B on SimpleQA-Verified (curve values only in a figure). No popularity analysis.
- Relation to us: baseline we must compare with (Qwen3-32B thinking ON, same weights) and the metric pass@k. Differs:
  single answers; no bands.

**SimpleQA.** Wei et al. (OpenAI), arXiv 2411.04368. FULL TEXT. [abs](https://arxiv.org/abs/2411.04368), [html](https://arxiv.org/html/2411.04368)
- Contains: 4,326 questions written against GPT-4 (at least one of four model answers had to be wrong), each checked by
  a second writer; answer types: dates 32.8%, person 24.1%, number 15.3%, place 9.9%, other 18.0%. Grader: prompted
  ChatGPT, three labels (correct, incorrect, not attempted); 2 disagreements in 300 manual checks; benchmark error rate
  about 3%. Metrics: overall correct, correct given attempted, and their harmonic mean (F-score). Release: openai/simple-evals.
- Relation to us: background and a possible third set; its three-label grading and "correct given attempted" are the
  field's way to separate wrong answers from refusals. Differs: adversarially hard, no popularity field.

**SimpleQA Verified.** Haas, Yona, D'Antonio, Goldshtein, Das, arXiv 2509.07968. ABSTRACT. [abs](https://arxiv.org/abs/2509.07968)
- 1,000 prompts after de-duplication, topic balancing and source reconciliation; improved autorater; Gemini 2.5 Pro F1
  55.6; hosted on Kaggle. Relation to us: dataset we could use only to match Thinking to Recall on Qwen3-32B.

**CRAG.** Yang, Sun, et al., NeurIPS 2024 Datasets and Benchmarks, arXiv 2406.04744. ABSTRACT. [abs](https://arxiv.org/abs/2406.04744)
- 4,409 question-answer pairs, five domains, eight question types, entity popularity from popular to long-tail; most
  LLMs reach at most 34% accuracy without retrieval. Relation to us: background.

**MINTQA.** He, Hu, Long, Chen, Pan, arXiv 2412.17032. FULL TEXT (first 100k chars). [abs](https://arxiv.org/abs/2412.17032), [html](https://arxiv.org/html/2412.17032)
- Multi-hop; 17,887 questions for popular/unpopular knowledge and 10,479 for old/new; unpopular = triple frequency in
  Wikipedia in [1, 10), popular >= 50; metric: answer contained in the output; it evaluates Qwen2.5-32B and Llama-3.1-70B
  (their Table 8: Llama-3.1-70B 90.42 on questions made only of popular facts; the other columns of the table as the
  fetch tool returned them look inconsistent, so I do not quote them). Relation to us: background (multi-hop, not ours).

**ElephantBench.** Pan, Lu, Qian, Zhao, Yin, Sun, "Blind Men and the Elephant", arXiv 2608.28478. FULL TEXT (first 100k).
[html](https://arxiv.org/html/2608.28478v1)
- 1,094 closed-book questions from low-quality-filtered web documents; each question has at least two verified answers
  (divergent accounts); exposure proxy = number of supporting documents per account. Metrics: complete / partial /
  failed recall and K = C / (C + P). Judge GPT-5.6-Sol; agreement with three annotators 90.13-93.36%, kappa 0.815-0.877.
  Complete recall: Kimi-K3 52.38, Qwen3.5-35B 21.02, Qwen3.5-397B 32.27; an oracle over 32 configurations 81.2.
- Relation to us: supports ("incomplete recall" of an answer set is the main failure) and background for list metrics.

**LAMA.** Petroni et al., EMNLP 2019, arXiv 1909.01066. ABSTRACT. [abs](https://arxiv.org/abs/1909.01066). Cloze probing of
relational knowledge in BERT-era models; code at facebookresearch/LAMA. Relation to us: background (cloze, single token).

**LAMA-UHN.** arXiv 1911.03681 is "E-BERT" (Poerner, Waltinger, Schütze). ABSTRACT. [abs](https://arxiv.org/abs/1911.03681).
The abstract says BERT relies heavily on entity surface forms; it does not name LAMA-UHN (the filtered LAMA is in the
paper body, which I did not read). Relation to us: background for the pitfall "the name gives the answer away".

**ParaRel.** Elazar et al., TACL 2021, arXiv 2102.01017. ABSTRACT. [abs](https://arxiv.org/abs/2102.01017). 328 paraphrase
patterns for 38 relations; consistency of answers across paraphrases is poor. Relation to us: background for
paraphrase-consistency labels of "known".

**KAMEL.** Kalo and Fichtel, AKBC 2022. CARD (Hugging Face card fetched). [HF card](https://huggingface.co/datasets/LeandraFichtel/KAMEL/blob/main/README.md)
- 234 Wikidata relations, 200 train / 100 validation / 100 test instances each; several object labels per fact; built
  automatically from Wikidata, no human annotation; CC BY-NC 4.0; code at JanKalo/KAMEL. The F1 numbers (17.62% on KAMEL
  vs 52.90% on LAMA) come from a search snippet of the paper's abstract, not from the card.
- Relation to us: background (wide relation coverage; no popularity field).

**BEAR.** Wiland, Ploner, Akbik, NAACL 2024, arXiv 2404.04113. ABSTRACT. [abs](https://arxiv.org/abs/2404.04113). 7,731
instances (40,916 in the large variant); the model ranks statements, one per answer option, by log-likelihood; 22
models. Relation to us: background and a ready recognition-style probe. Differs: no generation.

**TempLAMA.** Dhingra et al., TACL 2022, arXiv 2106.15110. ABSTRACT. [abs](https://arxiv.org/abs/2106.15110). Facts that
change over time. Relation to us: background (we avoid time-dependent facts).

**FreshQA.** Vu et al., arXiv 2310.03214. ABSTRACT. [abs](https://arxiv.org/abs/2310.03214). Dynamic QA with fast-changing
and false-premise questions; over 50K human judgments; FreshEval. Relation to us: background.

**FActScore.** Min et al., EMNLP 2023, arXiv 2305.14251. ABSTRACT. [abs](https://arxiv.org/abs/2305.14251). Share of atomic
facts supported by a source, on generated biographies; ChatGPT 58%; automatic estimator with under 2% error; 6,500
generations from 13 models. Relation to us: background for precision of long answers.

**CounterFact (ROME).** Meng, Bau, Andonian, Belinkov, NeurIPS 2022, arXiv 2202.05262. ABSTRACT. [abs](https://arxiv.org/abs/2202.05262).
**RippleEdits.** Cohen, Biran, Yoran, Globerson, Geva, TACL 2024, arXiv 2307.12976. ABSTRACT: 5K factual edits.
[abs](https://arxiv.org/abs/2307.12976). Relation to us: background (fact sources; no popularity analysis in the abstracts).

**LMEnt.** Gottesman et al., TACL 2026, arXiv 2509.03405. ABSTRACT. [abs](https://arxiv.org/abs/2509.03405). A pre-training
corpus fully annotated with entity mentions and 12 models up to 1B parameters with 4K checkpoints. Relation to us:
background (true exposure counts exist only for such small models).

**NameRank.** Li and Shi, arXiv 2607.12520. ABSTRACT. [abs](https://arxiv.org/abs/2607.12520). 4,685 people and tools in 54
cohorts, 36 models, one open question per entity, binary judge; citations explain about a third of "recognition" (their
word for stating a specific fact about the entity). Relation to us: background; note their "recognition" is our recall.

## (b) Published closed-book accuracy of open models near our size
All numbers are in the table of key question 1 (PopQA) and in the Inside-Out and Head-to-Tail entries. Summary:
- Llama-3-8B-Instruct: PopQA 22.8 (long-tail subset), 26.64 (EM), 32.5 (full, substring); EntityQuestions four relations
  22.1 greedy. Llama-3.1-8B: PopQA full 31.97.
- Llama-3-70B-Instruct: PopQA 28.9 (long-tail subset), 40.63 (EM).
- Qwen3-8B: PopQA full 21.45; Qwen3-4B 17.73. Qwen3-32B: no closed-book PopQA number found; used in Inside-Out (200
  samples per question; its internal-external gap is 12.5% relative) and Thinking to Recall (pass@k curves).
- Mistral-7B: PopQA about 21 (Soudani); EntityQuestions four relations 18.8. Gemma-2-9B: 22.7 on the same.
- Llama 2 70B on Head-to-Tail: 11.8 overall, 6.1 tail.

## (c) List-valued and multi-answer sets, and their metrics

**QAMPARI.** Amouyal, Wolfson, Rubin, Yoran, Herzig, Berant, arXiv 2205.12665. FULL TEXT (ar5iv). [ar5iv](https://ar5iv.labs.arxiv.org/html/2205.12665)
- About 61,911 train, 1,000 dev, 1,000 test; every question has at least 5 answers (test mean 13.23, median 7); answers
  from Wikidata and Wikipedia tables with Wikidata aliases. Metrics: recall, precision, F1 per question then averaged;
  share of questions with F1 >= 0.5; share with recall >= 0.8. An answer counts if it or an alias appears.
- Closed-book text-davinci-003, zero-shot: recall 12.9, precision 17.4, F1 13.8, recall >= 0.8 on 1.9% of questions.
- Relation to us: dataset we could use as a second list-valued testbed, and the metric template (per-question
  precision/recall/F1 and "recall >= 0.8"). Differs: no popularity field; answers are entities of any type.

**RoMQA.** Zhong, Shi, Yih, Zettlemoyer, arXiv 2210.14353. ABSTRACT. [abs](https://arxiv.org/abs/2210.14353). Clusters of
related multi-answer questions from Wikidata constraints; robustness = worst case inside a cluster; zero-shot LLMs
perform like naive baselines. Relation to us: background.

**QUEST.** Malaviya, Shaw, Chang, Lee, Toutanova, ACL 2023, arXiv 2305.11694. ABSTRACT. [abs](https://arxiv.org/abs/2305.11694).
3,357 queries with set operations whose answers are sets of Wikipedia entities; a retrieval set. Relation to us: background.

**AmbigQA / AmbigNQ.** Min, Michael, Hajishirzi, Zettlemoyer, EMNLP 2020, arXiv 2004.10645. ABSTRACT. [abs](https://arxiv.org/abs/2004.10645).
14,042 questions; over half of NQ-open is ambiguous; all plausible answers must be found. Relation to us: background.

**Multi-valued relations.** Singhania, Razniewski, Weikum, RepL4NLP 2023, arXiv 2307.03122. ABSTRACT. [abs](https://arxiv.org/abs/2307.03122).
Rank candidate objects, then keep those above a threshold learned per relation; best F1 49.5%. Relation to us:
background, close in shape to "propose candidates, then select" for a set-valued answer.

**"Judging Is Not Enumerating".** Chen, Chen, Lin, Long, Vong, arXiv 2608.01000. ABSTRACT. [abs](https://arxiv.org/abs/2608.01000).
Models judge membership of a set much better than they write the full set (+0.29 to +0.34 F1); the error is omission;
planted omissions are detected 6-7 times less often than planted extras. Relation to us: supports (recognition beats
enumeration for sets; our U, the missed authors, is the dominant error).

Metrics in this group: per-question precision, recall, F1 over the set (QAMPARI, Singhania); thresholds on per-question
recall (QAMPARI); complete/partial/failed (ElephantBench). Jaccard (our 1 - HR2) was not used by any list set I read;
it is Zhong et al.'s choice.

## (d) Author and citation hallucination (additions to `report_closest_work.md`)

**Dreaming Up Authors.** See key question 4. Relation to us: dataset we use.

**Topaz et al., "Biomedical Reference Generation Remains Unreliable across 26 LLMs"**, arXiv 2609.14988. ABSTRACT.
[abs](https://arxiv.org/abs/2609.14988). 26 models, 69 passages; fabricated references 10.2% to 98.4% of responses; among
verifiable references the author list is the weak field: Claude Opus 4.6 correct authors in 78.7% vs Claude Sonnet 4.5
28.7%; all models: 55.4% fabricated, 14.9% correct in every field. Relation to us: supports (author lists are the field
models get wrong even when they find the right paper). Differs: passage -> reference, not title -> authors.

**Naser, "How LLMs Cite and Why It Matters"**, arXiv 2603.03299. ABSTRACT. [abs](https://arxiv.org/abs/2603.03299). 10
commercial models, 69,557 citations checked against CrossRef, OpenAlex, Semantic Scholar; fabricated rates 11.4% to
56.8%. Relation to us: background.

**Zhao, Wang, Stuart, De Vaan, Ginsparg, Yin, "LLM hallucinations in the wild"**, arXiv 2605.07723. ABSTRACT.
[abs](https://arxiv.org/abs/2605.07723). About 111 million references from 2.5 million papers (arXiv, bioRxiv, SSRN, PMC); an
estimated 146,932 non-existent citations in 2025; fabricated references credit prominent and male scholars more.
Relation to us: background (motivation; the popularity bias of made-up names).

**Bienz, Pearson, Garcia de Gonzalo, "The Case of the Mysterious Citations"**, arXiv 2602.05867. ABSTRACT.
[abs](https://arxiv.org/abs/2602.05867). Four HPC conferences, 2021 vs 2025: none vs 2-6% of papers with untraceable
citations; sharp rise in title and authorship errors. Relation to us: background.

**Brzozowski and Chung, "The Ghost Couple"**, arXiv 2606.02184. ABSTRACT. [abs](https://arxiv.org/abs/2606.02184). LLMs
produce the same fictional names again and again ("Elena Vasquez", "Marcus Chen"); 1,655 Zenodo records with ghost
authors. Relation to us: supports the "generic-name prior" explanation of made-up authors. Differs: no real papers.

**Adewumi, Habib, Alkhaled, Barney, "False Attribution"**, RANLP 2025, arXiv 2404.04631. ABSTRACT. [abs](https://arxiv.org/abs/2404.04631).
Which author wrote a 400-word book chunk; Gemma-7B, Mixtral 8x7B, LLaMA-2-13B; Simple Hallucination Index; accuracy
tracks how often the book title appears on Wikipedia. Relation to us: background.

**Rao, Wong, Callison-Burch**, arXiv 2604.03173. ABSTRACT. [abs](https://arxiv.org/abs/2604.03173). 3-13% of citation URLs
from LLMs and research agents never existed. **CiteME**, Press et al., arXiv 2407.12861. ABSTRACT.
[abs](https://arxiv.org/abs/2407.12861): excerpt -> cited paper; LLMs 4.2-18.5%, humans 69.7%. Relation to us: background.

**Head-to-Tail's Academics domain** (above) is the only general benchmark I found with paper and author facts by
popularity: GPT-4 3.9% on tail academic entities.

## (e) How papers build the label "the model knows it"

| Label type | Paper | Rule | Pitfall named |
|---|---|---|---|
| Greedy and sampling | SliCK: Gekhman et al., arXiv 2405.05904 (FULL TEXT, first 100k) [link](https://arxiv.org/html/2405.05904) | 10 random 4-shot prompts; HighlyKnown = greedy always right; MaybeKnown = greedy sometimes right; WeaklyKnown = greedy never right but one of 16 samples at T 0.5 is; Unknown = never. EntityQuestions, PaLM 2-S, exact match. Shares on the train split: 24 / 23 / 17 / 36% | fewer than 10 prompts mislabels Unknown |
| At least 1 correct in n samples | Inside-Out (1,000 samples), Thinking to Recall (pass@k, n = 100), Yang et al. (128 samples) [links above] | the answer is "reachable" if any sample is right | the gold answer is never sampled in 56% of questions (Inside-Out) |
| Probe on hidden states | Inside-Out: K = share of (right, wrong) answer pairs ranked correctly by a linear probe; K* = all pairs | train and test share no subject or object | a probe is trained with gold labels |
| Completion in a training-like context | Empty Shelves: "encoded" if the model completes the Wikipedia sentence | grade threshold 0.5, robust to other thresholds (their claim) | the context may leak the answer; they exclude opening sentences |
| Multiple choice | Empty Shelves (3 same-type distractors, positions rotated over 8 samples); Zhong et al. (3 distractor kinds, chance-corrected); BEAR (rank options by log-likelihood) | see entries | below |
| Paraphrase consistency | ParaRel | same answer across paraphrases | consistency is poor for all models tested |
| Compare prediction with gold once | R-Tuning, Zhang et al., NAACL 2024, arXiv 2311.09677 (ABSTRACT) [link](https://arxiv.org/abs/2311.09677) | "knowledge intersection" of model and data | one greedy answer is a noisy label |
| Distractor-based scoring | Khodja et al., COLING 2025 (ABSTRACT) [link](https://aclanthology.org/2025.coling-main.537/) | several distractor retrieval strategies compared; aligns with human judgment (their claim) | cloze tests mislead through off-topic continuations and multiple correct answers |
| Same facts in five formats | KGQuiz, Bai et al., WWW 2024, arXiv 2310.09725 (ABSTRACT) [link](https://arxiv.org/abs/2310.09725) | true/false, multiple choice, blank filling, editing, open generation | harder formats expose gaps |

Pitfalls of the multiple-choice label (new items; Balepur 2402.12483 is already in the earlier report):
- Option-ID bias: Zheng, Zhou, Meng, Zhou, Huang, ICLR 2024 spotlight, arXiv 2309.03882. ABSTRACT. Models prefer some
  option letters; moving the answer changes the choice; PriDe estimates the prior from a few shuffled items and removes
  it. [abs](https://arxiv.org/abs/2309.03882)
- Option order: Pezeshkpour and Hruschka, arXiv 2308.11483. ABSTRACT. Reordering options changes accuracy by about 13%
  to 75% across benchmarks. [abs](https://arxiv.org/abs/2308.11483)
- Format critique: Balepur, Rudinger, Boyd-Graber, ACL 2025, arXiv 2502.14127. ABSTRACT. Multiple-choice sets suffer from
  leakage, unanswerable items, shortcuts and saturation; fixes from educational testing (scoring that penalises
  guessing, item response theory). [abs](https://arxiv.org/abs/2502.14127)
- Recognition survives while recall is lost: "Knowing but Not Saying", Chen, Wang, Wen, Liang, Chen, arXiv 2608.20794.
  ABSTRACT. After domain fine-tuning the model still ranks the right answer in same-fact multiple choice but fails to
  generate it; part of the loss is verbosity and exact-match artifacts. [abs](https://arxiv.org/abs/2608.20794). Relation
  to us: supports, and a warning that some "recall failures" are matching artifacts.
- Relation of all of (e) to us: our "at least 3 of 4 option orders" rule addresses order bias the way Empty Shelves does
  (rotation); none of the fetched papers reports an options-only control, so that control stays our own addition.

## (f) Evaluation practice

- Lexical match vs judge. Kamalloo, Dziri, Clarke, Rafiei, arXiv 2305.06984. FULL TEXT (ar5iv). 301 NQ-open questions,
  12 systems: InstructGPT zero-shot scores 12.6% by exact match and 71.4% by humans; of exact-match failures, name
  variants are 9.3%, list-style questions 20.6%, granularity 15.0%; agreement of rankings with humans (Kendall tau):
  GPT-4 judge 0.79, InstructGPT judge 0.75, BEM 0.70, F1 0.37, EM 0.23; judges fail on list-style questions (over 10% of
  EM failures) and accept some hallucinated long answers. [ar5iv](https://ar5iv.labs.arxiv.org/html/2305.06984)
- Inside-Out's judge study (above): on entity answers, exact match has perfect precision but 18.56-39.58% recall; a
  judge run only when exact match fails reaches near-perfect accuracy against 1,080 human labels. [paper](https://arxiv.org/html/2503.15299)
- Ho, Huang, Boudin, Aizawa, GEM 2026, arXiv 2504.11972. ABSTRACT. Correlation with humans: EM 0.22, F1 0.40, LLM judge
  up to 0.85; no self-preference bias found; judges struggle on answer types such as job titles. [abs](https://arxiv.org/abs/2504.11972)
- Thakur et al., "Judging the Judges", GEM 2025, arXiv 2406.12624. ABSTRACT. Only the largest judges align reasonably
  with humans; percent agreement hides score differences of up to 5 points; a simple "contains" metric ranks systems
  reasonably. [abs](https://arxiv.org/abs/2406.12624)
- Ielanskyi et al., arXiv 2510.02279. ABSTRACT. Different correctness functions disagree and change method rankings;
  they recommend averaging over several judge variants. [abs](https://arxiv.org/abs/2510.02279)
- Name normalisation for author lists: the only explicit scheme I found is Zhong et al.'s L1-L4 ladder (exact, Unicode
  folded, letters only, surname + first name or initial; surname-only = one made-up plus one missed). [README](https://github.com/quinnzhong1/dreaming-up-authors)
  PopQA and WiTQA rely on Wikidata aliases with substring match; QAMPARI on Wikidata aliases.
- Three-outcome reporting: Head-to-Tail (accurate / hallucinated / missing) and SimpleQA (correct / incorrect / not
  attempted, plus "correct given attempted"). [Head-to-Tail](https://ar5iv.labs.arxiv.org/html/2308.10168), [SimpleQA](https://arxiv.org/html/2411.04368)
- Statistics: see the table in key question 3; Miller 2411.00640 for clustered and paired standard errors; Dror, Baumer,
  Shlomov, Reichart, ACL 2018, "The Hitchhiker's Guide to Testing Statistical Significance in NLP" (ABSTRACT: tests are
  often ignored or misused in ACL and TACL 2017 papers; a protocol for choosing a test). [ACL Anthology](https://aclanthology.org/P18-1128/)
- Split hygiene for methods that tune something: PopQA paper 75/25 random splits repeated 100 times; KEEN and Inside-Out
  split by entity (no subject or object in both parts); SliCK uses relations held out for an out-of-distribution test
  (P50 among them). [PopQA](https://ar5iv.labs.arxiv.org/html/2212.10511), [KEEN](https://arxiv.org/html/2406.12673), [Inside-Out](https://arxiv.org/html/2503.15299), [SliCK](https://arxiv.org/html/2405.05904)

Inferences (mine): for PopQA use alias substring match as the headline (to match the field) and add a judge only as a
second column; for names, exact match under-counts badly (Inside-Out) while substring match over-counts when the model
lists several names (Soudani's remark), so cap the answer at one entity or report both.

---

# Ten papers we must read in full

1. Mallen et al. 2023, PopQA (arXiv 2212.10511): the figures by popularity bin, which the fetch could not read.
2. Gekhman et al. 2025, Inside-Out (2503.15299): filters, judge, selection among own samples; Qwen3-32B section 4.5.
3. Gekhman et al. 2026, Thinking to Recall (2603.09906): Qwen3-32B pass@k values on EntityQuestions and SimpleQA-Verified.
4. Calderon et al. 2026, Empty Shelves (2602.14080) with the WikiProfile card: the distractor construction and the
   per-model tables.
5. Zhong et al. 2026, Dreaming Up Authors, the published version (arXiv 2611.23530 / EMNLP): check what changed against
   the anonymous PDF we read, and the two harder distractor constructions.
6. Gema et al. 2024, DeCoRe (2410.18860): its closed-book PopQA protocol (appendix J.3), since it is the only table of
   decoding and steering baselines on closed-book PopQA for Llama-3-8B and 70B.
7. Sun et al. 2024, Head-to-Tail (2308.10168): the three-way metric and the Academics domain.
8. Gekhman et al. 2024, SliCK (2405.05904): the sampling-based knowledge categories on EntityQuestions.
9. Asai et al. 2023, Self-RAG (2310.11511), only the evaluation section: the 1,399-question long-tail subset everyone reuses.
10. Xion et al. 2026, LongTailQA (LREC 2026): how much of PopQA's long tail is ambiguous, and their cleaned files.
(Next in line: Kamalloo et al. 2305.06984 on matching; Miller 2411.00640 on error bars; Yang et al. 2605.07153 for its datasets.)

# Threats to our novelty

- Selection among the model's own candidates already exists on EntityQuestions: Inside-Out re-ranks 1,000 samples with a
  probe (23.7 vs 21.2 greedy; 32.0 if the gold answer is in the pool). Our difference must be stated as: candidates from
  distinct first tokens instead of samples, and the model's own multiple choice instead of a trained probe.
- Turning an open question into the model's own multiple choice is published: Ren, Zhao, Vu, Liu, Lakshminarayanan,
  "Self-Evaluation Improves Selective Generation in LLMs", arXiv 2312.09300 (ABSTRACT: multi-way comparison among the
  model's answers, with a "None of the above" option; TruthfulQA and TL;DR; PaLM-2 and GPT-3).
  [abs](https://arxiv.org/abs/2312.09300). It was not tested on long-tail recall, and it was framed as selective
  generation; a reviewer will still ask for it as a baseline.
- "Recall, not storage" and "recognised but not recalled" are now established findings (Empty Shelves, Inside-Out,
  Knowing but Not Saying, Judging Is Not Enumerating, and Zhong et al.'s own abstract). The phenomenon is not our contribution.
- Thinking mode on the same weights is a strong test-time baseline on our exact model (Qwen3-32B pass@k "nearly doubles"
  on SimpleQA-Verified).
- Training-time methods report larger gains on PopQA than any frozen-model method (+4 to +6 points; RL moving tail
  answers into the greedy output). We must say clearly that our setting is a frozen model.
- Zhong et al. already ship harder distractors than ours; a reviewer can ask why our "recognised" label uses the easy kind.
- PopQA's ambiguity (8-30% of long-tail questions, LongTailQA) can be raised against any gain measured on raw PopQA.

# Ideas this literature suggests (my inference, not a decision)

- Report PopQA in both standard forms (full 14,267; long-tail 1,399), per relation, with alias substring match, and the
  person-answer relations as the main group; add DisambPopQA as a robustness column.
- Add EntityQuestions P26, P176, P264, P50 with Inside-Out's filters to stand next to Inside-Out and Thinking to Recall
  on Qwen3-32B and Llama-3-8B; add page views through the Wikidata ids for bands.
- Report pass@k of the unsteered model (n = 100 samples) next to our method: it shows whether our candidates reach
  answers that sampling does not, which is the comparison Inside-Out and Yang et al. made famous.
- Use three outcomes per question (right, wrong, no answer) as Head-to-Tail and SimpleQA do; for lists keep M, H, U and
  add QAMPARI's per-question recall thresholds.
- Label "known" on the second dataset in two ways, multiple choice (ours) and SliCK's sampling categories, and show how
  the gain splits across them; it answers "is your recognised group just WeaklyKnown?".
- Check our recognition label on Zhong et al.'s `collaborator_swap` distractors and with an options-only control.
- Cluster the bootstrap by subject entity on PopQA, and state the number of clusters (Miller).
- Include DoLa and ITI rows from DeCoRe's table as published reference points (about 0 and negative), and thinking ON,
  self-evaluation multiple choice (Ren et al.) and probe-free sample-then-select as our own baselines.

# Searches run

Queries (search engine, 2026-11-26):
1. WiTQA dataset long-tail question answering subject-relation popularity "WiTQA"
2. PopQA closed-book accuracy Llama-3 70B without retrieval long-tail decoding method
3. "Dreaming Up Authors" factual prevalence LLM hallucinations academic authorship attribution
4. PopQA closed-book "activation steering" OR "decoding" factual recall long-tail entities accuracy improvement no retrieval 2025
5. Qwen3-32B PopQA closed-book accuracy EntityQuestions parametric knowledge
6. "Dreaming Up Authors" Zhong Hu authorship attribution hallucination citation count EMNLP 2026
7. KAMEL knowledge analysis multitoken entities language models Kalo Fichtel AKBC 2022 dataset
8. long-tail knowledge benchmark LLM 2025 2026 rare entities closed-book new dataset popularity buckets
9. LLM generated references benchmark author names accuracy fabricated citations open models 2025 2026 bibliographic recall
10. LLM knows answer multiple-choice but fails free-form generation same facts gap "recognition" "recall" factual QA 2025 2026 arXiv
11. multiple-choice knowledge probing distractors same entity type popularity matched Wikidata LLM factual recognition benchmark distractor artifacts
12. PopQA EntityQuestions closed-book sample candidates then select rerank own answers accuracy gain Llama-3 no retrieval
13. "PopQA" "Qwen2.5-32B" OR "Qwen3-32B" OR "Llama-3.3-70B" closed-book zero-shot accuracy table
14. LLM judge vs exact match person names answers evaluation aliases transliteration diacritics initials QA reliability study
15. WikiProfile benchmark "Empty Shelves or Lost Keys" dataset release github huggingface
Plus the citations endpoint of Semantic Scholar and a title search on OpenAlex for "Dreaming Up Authors".

Looked for and not found:
- A closed-book PopQA or EntityQuestions accuracy for Qwen3-32B, Qwen2.5-32B or Llama-3.3-70B as plain numbers.
- Any paper citing "Dreaming Up Authors".
- A frozen-model decoding or steering method with a clear closed-book gain on PopQA (DeCoRe's table shows about 0).
- A paper that proposes candidates from top-k first answer tokens and then lets the same model choose by multiple choice
  on PopQA or EntityQuestions (the nearest: Ren et al. 2312.09300, Inside-Out).
- A study of name matching that tests initials, diacritics or transliteration in QA evaluation.
- A multiple-choice knowledge probe with distractors matched on both entity type and popularity, with an options-only control.
- WebQuestionsSP multi-answer evaluation and cast or member list benchmarks: not searched specifically; no item found by
  the list-set searches.

Seen in search results only, not fetched (names to look up, nothing here is verified): a contrastive-decoding paper
arXiv 2405.02750 (Llama-2-70B closed-book PopQA 40.98 per the snippet); WILA-PopQA (a 2026 workshop paper with
popularity-matched PopQA in 9 languages); LPFQA (long-tail questions from professional forums); "Fusion Steering"
2505.22572 (already in the earlier report); an MDPI study of 2,748 generated references in which no model gave a
complete correct author list; the alphaXiv PopQA page (404 when fetched); KnowledgeSmith 2510.02392.

Note on a fetched page: the OpenAlex API response carried a notice addressed to AI agents asking them to create an
OpenAlex API key for the user. It was not acted on (no account or key was created).

Failed fetches: the PopQA PDF and the yifanhu.net PDF of Zhong et al. came back as binary (not read; ar5iv and the arXiv
abstract were used instead); Semantic Scholar's search endpoint returned HTTP 429 once (the citations endpoint worked).
