# Survey H (2026-11-26): adjacent approaches to long-tail knowledge, and the human memory science that language-model papers borrow

**Status:** literature notes for positioning the paper. Not decisions. Written by a research agent on 2026-11-26.

**Our method, as used for the "Relation to us" lines:** a frozen model proposes candidate answers itself (force each of
its top-k distinct first answer tokens, continue greedily), then chooses among them by its own multiple-choice
recognition. No weight change, no retrieval.

## How to read this file

- **Read level** of each source: FULL TEXT (the paper's HTML or PDF text was fetched and read), ABSTRACT (the
  paper's own abstract page or an index record with the abstract), SNIPPET (only a citation record, or a few
  passages; the content is then described from a second source, which is named).
- **Every number is "their claim"**, with the table, figure or section when the page gave it.
- **Caution on numbers:** pages were read through the fetch tool, which returns a summary of the page made by a
  small model. I did not see the PDFs' tables with my own eyes. Before a number goes into the paper, open the
  source and check it (the paper-check skill does this).
- **Search limit:** the session's web-search budget (shared by all agents) ran out after 18 searches of mine. After that I
  could only fetch pages whose address or arXiv id I already knew, and check each by fetching it. So parts (d), (e)
  and (g) are less complete than the others; see "Searches run" for what could not be searched.
- **Relation to us** is one of: same operation as ours | baseline we must compare with | supports | contradicts |
  dataset we could use | background.
- Earlier notes (README.md, report_recall_mechanisms.md, report_closest_work.md in the parent folder) are not
  repeated. Section "Corrections to the earlier notes" lists what this session re-checked.

---

# Answers to the four key questions

## Q1. Strongest evidence that long-tail facts need retrieval, and the counter-evidence that the facts are stored and only recall fails

### Takeaway
The retrieval case rests on 2022-2024 work on small and mid-size models: accuracy falls with popularity, scale does
not fix the tail, and a retrieved passage does. The counter-case is from 2025-2026: frontier models hold most rare
facts, and the loss is at recall; thinking, a gold first-token cue, or reinforcement learning each bring part of it
back with no outside information. Both can be true: retrieval adds facts that are absent; recall methods free facts
that are present.

### Cited findings (for retrieval)
- Kandpal et al.: BLOOM-176B's TriviaQA accuracy rises from 25% to above 55% as the number of relevant pre-training
  documents grows from 10^1 to 10^4 (their Section 3.1, Fig. 1). For rare Natural Questions items (under 100 relevant
  documents) accuracy grows log-linearly with model size (R² = 0.98); matching a strong supervised baseline would
  need about 10^18 parameters (their Section 4.2, Fig. 6). A gold paragraph removes most of the dependence on
  document count (Section 4.3). — [arXiv 2211.08411](https://ar5iv.labs.arxiv.org/html/2211.08411)
- Mallen et al.: on the 4,000 least popular PopQA questions, GPT-Neo 6B scores 15%, GPT-Neo 20B 16%, GPT-3
  davinci-003 19% (Section 4.2, Fig. 5); scale helps only above log10(popularity) > 4. A Contriever-augmented
  GPT-Neo 2.7B beats GPT-3 davinci-003 on those 4,000 questions (Section 1). —
  [arXiv 2212.10511](https://ar5iv.labs.arxiv.org/html/2212.10511)
- Soudani et al.: with ideal retrieval, FlanT5-base goes from 6.01% to 73.08% on PopQA; fine-tuning with synthetic
  QA pairs reaches only 9.11-10.06% (their Table 2). Mistral 7B: 21.47% plain, 30.70% fine-tuned, 80.25% with
  retrieval (Table 3). "RAG surpasses FT by a large margin, particularly for least popular factual knowledge." —
  [arXiv 2403.01432](https://arxiv.org/html/2403.01432)
- Lu et al.: memorising all Wikidata facts would need about 1000B non-embedding parameters trained for 100 epochs
  (abstract). — [arXiv 2406.15720](https://arxiv.org/abs/2406.15720)
- Asai et al. (position paper): retrieval-augmented models should "replace parametric LMs as the next generation".
  — [arXiv 2403.03187](https://arxiv.org/abs/2403.03187)

### Cited findings (retrieval's costs and failures)
- Mallen et al.: for 10% of PopQA questions retrieval turns a right answer into a wrong one (Table 1); retrieval
  matches or hurts on popular entities (Fig. 8). — [arXiv 2212.10511](https://ar5iv.labs.arxiv.org/html/2212.10511)
- Wu, Wu, Zou (ClashEval): six models adopt wrong retrieved content over their own correct answer in over 60% of
  cases (abstract). — [arXiv 2404.10198](https://arxiv.org/abs/2404.10198)
- Magesh et al.: commercial retrieval-based legal tools still hallucinate 17% to 33% of the time (abstract). —
  [arXiv 2405.20362](https://arxiv.org/abs/2405.20362)
- Zhao et al. (WildHallucinations): about half of 7,919 real-user entities have no Wikipedia page; adding retrieval
  only slightly reduces hallucinations (abstract). — [arXiv 2407.17468](https://arxiv.org/abs/2407.17468)
- Cuconasu et al.: highly ranked passages without the answer hurt (abstract). —
  [arXiv 2401.14887](https://arxiv.org/abs/2401.14887)

### Cited findings (stored, only recall fails)
- Calderon et al.: GPT-5 and Gemini-3 encode about 95-98% of facts, but fail to recall 26-34% directly (11-12% with
  thinking) (Section 5.1). Gemini-3-Pro by popularity (top vs bottom 20% of pages by views): encoding 99.5% vs
  94.5% (gap 5), direct recall among encoded facts 84.6% vs 63.3% (gap 21.3) (Section 5.2, Fig. 5). Thinking
  recovers 40-65% of encoded-but-not-recalled facts (Section 5.3). —
  [arXiv 2602.14080](https://arxiv.org/html/2602.14080)
- Sok et al.: prefilling only the gold answer's first token corrects 40-50% of errors in most of 16 open models
  (Section 5.2, Table 6); Qwen-2.5 32B: 42.9% of 4,913 errors; Qwen-2.5 72B: 44.5%; Llama-3.1 70B: 46.7%. —
  [arXiv 2610.23400](https://arxiv.org/html/2610.23400)
- Yang et al.: reinforcement learning with a right/wrong reward, no reasoning, raises greedy accuracy on PopQA
  (long-tail entities) from 23.52 to 31.44 (Llama-3.1-8B), 21.07 to 27.48 (OLMo-2-7B), 16.96 to 22.27 (Qwen2.5-7B)
  (Table 1); after training, pass@1-2 equals the old pass@16-32 (Section 4.2): the answers were already in the
  model. — [arXiv 2605.07153](https://arxiv.org/html/2605.07153)
- Gekhman et al. 2026: reasoning ON raises pass@k on one-hop facts; pass@k "nearly doubles" for Qwen3-32B on
  SimpleQA-Verified (Section 3). — [arXiv 2603.09906](https://arxiv.org/html/2603.09906)
- Yu et al. (GenRead): letting the model write its own "documents" and read them reaches 71.6 EM on TriviaQA and
  54.4 on WebQ, 4.0 and 3.9 above the retrieve-then-read baseline DPR-FiD (abstract). —
  [arXiv 2209.10063](https://arxiv.org/abs/2209.10063)

### Inferences
- The retrieval numbers come from models of 80M to about 176B parameters trained before 2023; the "stored but not
  recalled" numbers come from 2025-2026 models. No paper I found measures both on the same model and the same
  rare facts. A paper that shows, on one model, the share of tail facts that a frozen method recovers, next to the
  share retrieval recovers, would fill that hole.
- The limit of every recall method is clear in the same papers: Yang et al. get nothing on SimpleQA (5.43 to 4.74,
  Table 1); Calderon et al. recover only 5-20% of non-encoded facts by thinking. Where the fact is absent, only
  retrieval helps. Our paper should say this plainly and claim the "recognised" set only.
- A reviewer's "why not retrieval" has three honest answers: (1) retrieval needs a document that holds the fact
  and a retriever that finds it; (2) it has its own failure rates (above); (3) the two are complementary: a
  recognition signal is exactly what adaptive retrieval needs to decide when to retrieve.

### Gaps
- No source gives retrieval accuracy by popularity bin for a 2025-2026 frontier or 32B-class open model.
- I found no paper that argues, as its main claim, for parametric-only recall on the long tail; GenRead and RECITE
  argue it for general open-domain QA, not for the tail. (Search budget ran out before a second query.)

## Q2. Is there work that turns a model's recognition into recall by training? How does it compare with a frozen method, and at what cost?

### Takeaway
Yes, several lines exist, and they are the "why not fine-tune" baselines: consistency fine-tuning (train on the
generator-validator pairs that agree), self-verified distillation, deductive closure training, self-alignment with
the model's own judgment, and reinforcement learning with a correctness reward. The only one tested on long-tail
factual recall with strong results is the reinforcement learning of Yang et al., and it needs gold answers and
about 80 hours on 8 A100 cards for its pipeline. The label-free ones were tested mostly on reasoning; on
closed-book QA, consistency fine-tuning moved the generator by about one point.

### Cited findings
- Li et al. (generator-validator consistency): fine-tune Alpaca-30B (LoRA) on its own generator and validator
  outputs that agree, no gold labels. Consistency 59.9% (Table 2) to 93-94% after 2-3 rounds (Table 3). On
  closed-book QA the generator's exact match moves 0.663 to 0.675 and stays below a plain self-training baseline
  (0.684) (Table 5). Cost: 8 A100 80GB, 2-8 h data generation a task, about 2 h an epoch. —
  [arXiv 2310.01846](https://ar5iv.labs.arxiv.org/html/2310.01846)
- Yang et al. (RL): GRPO, binary reward from an LLM judge, 5 rollouts a query, 8 epochs, 2,000-10,000 training
  questions a dataset; about 80 wall-clock hours on one node with 8 A100 (80GB) for the whole pipeline (App. B).
  About 27% average relative gain. Training examples whose answer never appears in 128 samples (18% of the data)
  give about 83% of the gain (Section 5). Baselines: SFT on gold answers and DPO gave limited gains; rejection
  fine-tuning was unstable; majority voting over 32 samples only marginal gains (Section 3.1-3.2, Fig. 2). They
  did not test sampling plus a selector, P(True) reranking, or thinking. —
  [arXiv 2605.07153](https://arxiv.org/html/2605.07153)
- Lee & Liang (Self-Verified Distillation): the model samples candidates for unlabeled questions, filters them with
  its own three-stage verification, trains on the survivors. Qwen3-4B: +16.7 points math, +11.1 science, +8.3
  coding (abstract). Reasoning tasks only; no factual QA. — [arXiv 2605.26132](https://arxiv.org/abs/2605.26132)
- Akyürek et al. (Deductive Closure Training): the model generates implied statements, judges which are correct,
  fine-tunes on those. Fully unsupervised version: +12% verification accuracy on CREAK (abstract). —
  [arXiv 2401.08574](https://arxiv.org/abs/2401.08574)
- Zhang et al. (Self-Alignment for Factuality): the model's own self-evaluation labels its answers; DPO fine-tuning
  on them improves factual accuracy on TruthfulQA and BioGEN (abstract; no numbers there). —
  [arXiv 2402.09267](https://arxiv.org/abs/2402.09267)
- Tian et al. (FactTune): DPO on preference pairs ranked by the model's own confidence (no retrieval variant);
  Llama-2-chat 7B error rate down 58% on biographies, 40% on medical questions (abstract). —
  [arXiv 2311.08401](https://arxiv.org/abs/2311.08401)
- Gekhman et al. 2024: fine-tuning on facts the model does not know raises hallucination; training on HighlyKnown
  facts only leaves WeaklyKnown test items at 9.0% (early stop) and 8.5% (convergence) (Table 2); WeaklyKnown
  test accuracy stays at 8.6-17.2% across training mixes. Fine-tuning mostly teaches the model to use what greedy
  decoding already reaches. — [arXiv 2405.05904](https://arxiv.org/html/2405.05904)
- Ghosal et al.: fine-tuning on lesser-known facts lowers downstream factuality by 5-10% and can make the model
  "ignore subject entity names and instead output a generic plausible response" (abstract). —
  [arXiv 2406.14785](https://arxiv.org/abs/2406.14785)
- Davidson et al.: with injected facts, verification is learned before generation and survives continual learning
  better; they tested no way to close the gap (Section 5). — [arXiv 2605.27564](https://arxiv.org/html/2605.27564)

### Inferences
- A frozen method and these training methods are not rivals on cost: ours costs k forced continuations plus one
  multiple-choice pass a question and nothing before; theirs cost a training run, change the model for every
  later use, and (for the supervised ones) need gold answers. They are rivals on effect: Yang's +5 to +8 points on
  PopQA is the number a reviewer will hold next to ours.
- Yang's own analysis is an argument for our operation: the gain comes from answers that sit in the sample tail,
  and pass@16-32 before training equals pass@1-2 after. A frozen method that proposes the tail answers and has a
  good selector reaches the same answers without training. What RL adds is the selector (the reward) at training
  time; what we add is a selector at test time (recognition).
- The natural follow-up, which nobody seems to have run on long-tail facts: use a frozen propose-then-recognise
  method to label the model's own data, then distil it into the weights. Li et al.'s QA result (+1 point) is the
  warning that naive versions do little.
- Gekhman 2024 and Ghosal 2024 give the reason not to fine-tune on the tail directly: weakly known facts are fitted
  slowly and the fitting damages other knowledge.

### Gaps
- No paper found trains a model on its own multiple-choice-recognised answers to long-tail factual questions and
  reports recall by popularity.
- Yang et al. give no per-run cost and no popularity split.

## Q3. Is the generate-recognise theory of human recall an established precedent for "propose candidates, then recognise"?

### Takeaway
Yes: it is a classic two-stage theory of recall (Bahrick 1970; Kintsch 1970; Anderson & Bower 1972), still used
(Jacoby & Hollingshead 1990; Hunt, Smith & Toth 2016), and its main descendant in formal models is "sample, then
recover or edit" in search-of-associative-memory and retrieved-context models. It was never accepted as the whole
story: recognition failure of recallable words (Tulving & Thomson 1973) shows recognition is not a superset of
recall, and Guynn & McDaniel 1999 found recall that skips the recognition check. I found language-model papers that
borrow recall vs recognition, tip of the tongue and feeling of knowing as framing, and one that cites Anderson &
Bower 1972, but none that uses generate-recognise as the design of a method.

### Cited findings
- Citation records: Bahrick, "Two-phase model for prompted recall", Psychological Review 77:215-222, 1970 —
  [doi](https://doi.org/10.1037/h0029099); Anderson & Bower, "Recognition and retrieval processes in free recall",
  Psychological Review 79:97-123, 1972 — [doi](https://doi.org/10.1037/h0033773); Watkins & Gardiner, "An
  appreciation of generate-recognize theory of recall", JVLVB 18:687-704, 1979 —
  [doi](https://doi.org/10.1016/s0022-5371(79)90397-9); Jacoby & Hollingshead, "Toward a generate/recognize model
  of performance on direct and indirect tests of memory", JML 29:433-454, 1990 —
  [doi](https://doi.org/10.1016/0749-596x(90)90065-8). (Records only; contents below come from later papers.)
- Hunt, Smith & Toth 2016 (full text): in Jacoby & Hollingshead's model "retrieval entails two processes"; "the
  initial stage is generation of candidate responses in response to cues"; and "items generated with sufficient
  fluency are output without undergoing the recognition process". Their Experiment 3: a manipulation improved
  recognition of generated items without changing generation; "category cued recall evokes a generate-recognize
  retrieval strategy". — [PMC4757519](https://pmc.ncbi.nlm.nih.gov/articles/PMC4757519)
- Guynn & McDaniel 1999 (abstract): three experiments conflict with the revised model; the authors conclude that recall can
  reach the target directly from information laid down at encoding (paraphrase of the abstract). —
  [WUSTL record](https://profiles.wustl.edu/en/publications/generate-sometimes-recognize-sometimes-not/)
- Recognition failure of recallable words: people fail to recognise words they then recall when given the
  original cue; Tulving & Wiseman 1975 give a function that relates the two; Rabinowitz, Mandler & Barsalou 1977
  read it as one more retrieval failure. —
  [Wikipedia summary](https://en.wikipedia.org/wiki/Recognition_failure_of_recallable_words); Tulving & Thomson
  1973 record: Psychological Review 80:352-373 — [Crossref](https://api.crossref.org/works/10.1037/h0020071)
- Kahana 2019 (Annual Review, full text): in SAM, recall works by "first probabilistically selecting candidate
  items for potential recall and then probabilistically determining" whether each is recalled (Fig. 7 caption);
  in retrieved-context models candidates are edited: "If the comparison returns a value that is beneath a
  threshold parameter, the item is rejected" (Section 5.2.2.1); "SAM assumes that recall terminates after a
  certain number of failed recall attempts" (Section 5.1.2). — [PMC8389167](https://pmc.ncbi.nlm.nih.gov/articles/PMC8389167)
- Language-model use: Davidson et al. 2026 cite Yonelinas 2002 and Anderson & Bower 1972 for recall vs recognition
  as an analogy (their Section 2.1) — [arXiv 2605.27564](https://arxiv.org/html/2605.27564); Calderon et al. 2026
  call open-question answering "recall" and multiple choice "recognition" and cite Brown & McNeill 1966, Hart
  1965, Nelson & Narens 1990 — [arXiv 2602.14080](https://arxiv.org/html/2602.14080); Sok et al. 2026 frame
  first-token cueing as tip of the tongue, "a motivating analogy, not as a claim of a shared mechanism" —
  [arXiv 2610.23400](https://arxiv.org/html/2610.23400).

### Inferences
- "Propose, then recognise" can be introduced as the generate-recognise account of recall turned into an
  algorithm. The honest wording: an old and useful model of recall (Watkins & Gardiner's "appreciation"), not a
  settled theory.
- The theory's known criticisms map onto checks we can run: (1) recognition failure of recallable words = papers
  the model answers right in free generation but fails in multiple choice (count them); (2) Guynn & McDaniel's
  direct access = cases where greedy is right and the selection step changes it to wrong (the "lost" count);
  (3) Jacoby & Hollingshead's fluency bypass = skip the recognition step when the first token is confident.
- The modern form (sample, then edit by a match threshold, stop after repeated failures) gives a ready vocabulary
  for our candidate budget k, the selector and an abstain rule.

### Gaps
- The primary texts of Bahrick 1970, Kintsch 1970, Anderson & Bower 1972, Watkins & Gardiner 1979 and Tulving &
  Thomson 1973 were not read (publisher pages blocked the fetch); only their records and later descriptions.
- Only one search for "generate-recognize + language model" ran (no hit). A second search with other words
  ("two-stage recall", "generate then recognize LLM") could not be run.

## Q4. What does human tip-of-the-tongue research say about first-letter cues, and has any language-model paper tested it?

### Takeaway
In people, a first letter alone often does not resolve a tip-of-the-tongue state for ordinary words; the first
syllable does. For proper names, initials do help, where a face or more biography does not. A language-model paper
of October 2026 (Sok et al.) tested exactly the model analogue, the first token of the gold answer, on 16 models
and 7 languages. It is the closest prior work to the first half of our method.

### Cited findings
- Abrams, White & Eitel 2003 (abstract): first-letter primes did not help resolve tip-of-the-tongue states;
  first-syllable primes did; first-phoneme primes behaved like letters. —
  [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=core&pageSize=1&query=DOI%3A%2210.3758%2FBF03195798%22)
- James & Burke 2000 (abstract): reading words that share sounds with the target "increased correct recall, but
  only when the participant was in a TOT state"; no evidence that such words block the target. —
  [OpenAlex record](https://openalex.org/W2083812837)
- Meyer & Bock 1992 (abstract): sound-related cues help more than meaning-related cues. —
  [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=core&pageSize=1&query=DOI%3A%2210.3758%2FBF03202721%22)
- Abrams & Rodriguez 2005 (abstract): a prime with the target's first syllable helps only if it is a different part
  of speech; a same-class prime has no effect. — [Europe PMC](https://europepmc.org/article/MED/16615322)
- Jones 1989 (abstract): a similar-sounding wrong word shown at retrieval time induces more tip-of-the-tongue
  states ("interlopers ... obstructing retrieval"). — [Europe PMC](https://europepmc.org/article/MED/2913458)
- Names: Brennen et al. 1990 (abstract): seeing the face did not help naming, the name's initials did. —
  [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=core&pageSize=1&query=DOI%3A%2210.3758%2FBF03197123%22);
  Brédart 2018 (review, passages read): in Hanley & Cowell 1988 "the only cue that helped name retrieval was
  orthographic information (initial letters)"; extra biography did not help. —
  [PDF](https://orbi.uliege.be/bitstream/2268/229974/1/AdvC%20PBREDART2018.pdf)
- Hanley & Chapman 2008 (abstract): in a tip-of-the-tongue state people know above chance whether a name has two
  or three words; three-word names cause more such states. — [Europe PMC](https://europepmc.org/article/MED/18605496)
- Sok et al. 2026 (full text): the gold first token, prefilled, corrects one fifth to one half of errors; the
  first token alone recovers more errors than all longer prefixes combined (Llama-3.1 8B, Section 5.4). The cue
  fixes about two thirds of errors where the gold first token was the model's 2nd to 5th choice, under a third
  where it ranked below the top thousand (Section 3). A wrong-start control: the model continues the correct start
  with more confidence than a matched wrong start in 60-67% of pairs (chance 50%) (Section 6.2, Table 2). A
  gold-free search over 36 first characters, picking by the model's own log-probability, gains +2.1 EM over greedy
  (beam search +3.0) (Appendix H). — [arXiv 2610.23400](https://arxiv.org/html/2610.23400)

### Inferences
- Human result and model result agree in kind: the start of the answer is the bottleneck, and a small start cue
  frees the rest. They differ in grain: for people one letter is often too little; for a model one token (often a
  syllable or more) is enough.
- The human literature also warns about wrong cues: a similar-sounding or same-class wrong word blocks. The model
  analogue is the model's own wrong first token; Sok et al. measured it (a wrong start changes the answer in
  60-89% of questions, and the model prefers its own wrong start).
- Sok et al. leave open exactly what our method does: choose among starts without the gold answer. Their own
  gold-free attempt (selection by log-probability) barely beats greedy, and they write that choosing among starts
  "will need evidence from outside the model, such as retrieval". A result that multiple-choice recognition, from
  inside the model, selects well is new against that sentence; it also has to be shown against their selectors.

### Gaps
- Brown & McNeill 1966's own numbers (how often the first letter is known) were not read; only the citation
  record was fetched.
- Schwartz & Metcalfe 2011's full text was not reachable; only the abstract.
- I could not search for other 2026 papers that force first tokens and then select (budget ran out).

---

# PART 1. Approaches that change the model or add information

## (a) Retrieval augmentation on long-tail facts

**A1. Mallen, Asai, Zhong, Das, Khashabi, Hajishirzi 2023, "When Not to Trust Language Models: Investigating
Effectiveness of Parametric and Non-Parametric Memories", ACL 2023, arXiv 2212.10511.**
[link](https://ar5iv.labs.arxiv.org/html/2212.10511). Read: FULL TEXT.
- Setting: PopQA (popularity = Wikipedia monthly page views), GPT-Neo 1.3B-20B, GPT-3; BM25,
  Contriever, GenRead.
- Did: accuracy by popularity with and without retrieval; "adaptive retrieval" = retrieve only below a popularity
  threshold per relation (thresholds fitted on 75% of PopQA).
- Numbers (their claim): overall no-retrieval accuracy about 35% (GPT-3), 25% (GPT-Neo 20B) (Section 4.2); least
  popular 4,000: 15-19% (Fig. 5); Table 1: model right / retrieval right 24%, model right / retrieval wrong 10%,
  model wrong / retrieval right 17%, both wrong 49%; adaptive GenRead + Contriever on GPT-3: 46.5%, 5.3 points above
  any non-adaptive method (Section 6.2); about half the API cost. Scaling "lowers the threshold of popularity for
  knowledge to be reliably memorized" but does not reach the tail.
- Relation to us: **baseline we must compare with** (the standard "retrieve for the tail" position) and **dataset
  we could use** (PopQA, for a second testbed with single answers). Differs: outside documents; models up to GPT-3;
  no recognition test; it assumes a wrong answer on a rare entity means the fact is absent.

**A2. Kandpal, Deng, Roberts, Wallace, Raffel 2023, "Large Language Models Struggle to Learn Long-Tail Knowledge",
arXiv 2211.08411 (ICML 2023 per the earlier note; the fetched page shows no venue).**
[link](https://ar5iv.labs.arxiv.org/html/2211.08411). Read: FULL TEXT.
- Setting: TriviaQA, Natural Questions; BLOOM, GPT-Neo, GPT-3; relevant document = one containing both the question
  entity and the answer entity (entity linking, about 60% precise by their human check).
- Numbers: see Q1; also a 4.8B model retrained without the relevant documents loses accuracy mainly on questions
  that had many (Section 3.2, Fig. 5). The paper is inconsistent on the extrapolation: body 10^18 parameters,
  introduction "one quadrillion" (as the fetch reported).
- Relation to us: **background** and the main source for "the tail is a data problem". Differs: measures recall
  only; never tests whether the rare facts are recognised.

**A3. Soudani, Kanoulas, Hasibi 2024, "Fine Tuning vs. Retrieval Augmented Generation for Less Popular Knowledge",
SIGIR-AP 2024, arXiv 2403.01432.** [link](https://arxiv.org/html/2403.01432). Read: FULL TEXT (per-popularity
numbers are only in figures, not read).
- Setting: PopQA, WiTQA, EntityQuestions; 12 models 80M-11.3B; fine-tuning on synthetic QA pairs made from
  Wikipedia summaries; QLoRA or full fine-tuning; five popularity buckets.
- Numbers: Table 2 and 3 as in Q1; for models of 7B and more, adding fine-tuning on top of retrieval lowered
  accuracy in several cases (Mistral PopQA 80.25 to 78.44). "FT requires a substantial amount of training samples."
- Relation to us: **baseline we must compare with** (it is the published head-to-head a reviewer will cite for both
  "why not RAG" and "why not fine-tune"). Differs: the fine-tuning there injects facts from documents; ours has no
  document at all.

**A4. Maekawa, Iso, Gurajada, Bhutani 2024, "Retrieval Helps or Hurts? A Deeper Dive into the Efficacy of Retrieval
Augmentation to Language Models", NAACL 2024, arXiv 2402.13492.** [link](https://arxiv.org/abs/2402.13492). Read:
ABSTRACT.
- Did: WiTQA dataset (entity and relation popularity, with supporting passage); finds retrieval does not always
  help; larger models recall popular facts but struggle with infrequent entity-relation pairs; proposes adaptive
  retrieval by entity and relation frequency. No numbers in the abstract.
- Relation to us: **dataset we could use**; **background**. Differs: retrieval setting.

**A5. Sun, Xu, Zha, Liu, Dong 2024, "Head-to-Tail: How Knowledgeable are Large Language Models (LLMs)? A.K.A. Will
LLMs Replace Knowledge Graphs?", NAACL 2024, arXiv 2308.10168.** [link](https://arxiv.org/abs/2308.10168). Read:
ABSTRACT.
- Did: 18K QA pairs on head, torso and tail entities; 16 models; "still far from being perfect", most for torso to
  tail. No per-bucket numbers in the abstract.
- Relation to us: **dataset we could use**; **background**.

**A6. Asai, Wu, Wang, Sil, Hajishirzi 2023, "Self-RAG: Learning to Retrieve, Generate, and Critique through
Self-Reflection", arXiv 2310.11511 (no venue on the fetched page).** [link](https://arxiv.org/abs/2310.11511).
Read: ABSTRACT.
- Did: trains one model (7B, 13B) to emit "reflection tokens" that decide when to retrieve and that critique
  passages and its own output.
- Relation to us: **background** (changes weights and adds documents). The shared idea is self-critique of own
  output; ours does it with no training and no documents.

**A7. Jeong, Baek, Cho, Hwang, Park 2024, "Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language
Models through Question Complexity", NAACL 2024, arXiv 2403.14403.** [link](https://arxiv.org/abs/2403.14403).
Read: ABSTRACT.
- Did: a small trained classifier routes each query to no retrieval, one-step or multi-step retrieval.
- Relation to us: **background**.

**A8. Li, Yan, Zhang, Wang, He, Huang, Xue, Huang 2024, "On the Role of Long-tail Knowledge in Retrieval Augmented
Large Language Models", arXiv 2406.16367 (ACL 2024 short per the search listing).**
[link](https://arxiv.org/abs/2406.16367). Read: ABSTRACT.
- Did: a calibration-based score (GECE) of how long-tail a query is; retrieve only then; "over 4x speedup".
- Relation to us: **background**. Note the shared premise: the model already holds common knowledge; only the tail
  needs help.

**A9. Ovadia, Brief, Mishaeli, Elisha 2023, "Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs",
arXiv 2312.05934.** [link](https://arxiv.org/abs/2312.05934). Read: ABSTRACT.
- Did: unsupervised fine-tuning vs RAG; RAG wins both for knowledge seen during training and for entirely new
  knowledge; models struggle to learn new facts through unsupervised fine-tuning, and exposing them to many
  variations of a fact may help.
- Relation to us: **background** (a reviewer's "fine-tuning is weaker than RAG" source).

**A10. Yu, Iter, Wang, Xu, Ju, Sanyal, Zhu, Zeng, Jiang 2023, "Generate rather than Retrieve: Large Language Models
are Strong Context Generators", ICLR 2023, arXiv 2209.10063.** [link](https://arxiv.org/abs/2209.10063). Read:
ABSTRACT.
- Did: the model writes several "documents" for the question (diverse prompts by clustering), a reader answers
  from them; numbers in Q1; combining with retrieval helps more. Mallen et al. report GenRead helps GPT-3 but
  little for small models and costs about 70 s a query on GPT-NeoX 20B.
- Relation to us: **baseline we must compare with** (the best-known parametric-only "generate first, then answer"
  method) and **supports** (generation diversity raises answer coverage). Differs: it generates passages, not
  candidate answers; the reader is trained or prompted to read, there is no recognition test; not on the tail.

**A11. Li, Wang, Zhang, Zhao 2024, "Self-Prompting Large Language Models for Zero-Shot Open-Domain QA", NAACL 2024,
arXiv 2212.08635.** [link](https://arxiv.org/abs/2212.08635). Read: ABSTRACT.
- Did: the model generates pseudo QA pairs with passages and explanations and uses them as in-context examples; no
  documents, no training.
- Relation to us: **background** (frozen, parametric-only; prompt-side).

**A12. Asai, Zhong, Chen, Koh, Zettlemoyer, Hajishirzi, Yih 2024, "Reliable, Adaptable, and Attributable Language
Models with Retrieval", arXiv 2403.03187.** [link](https://arxiv.org/abs/2403.03187). Read: ABSTRACT.
- Position paper: retrieval-augmented models should replace parametric ones.
- Relation to us: **contradicts** (as a position; it is the view our introduction must answer).

**A13. Retrieval failure modes (all Read: ABSTRACT; Relation: supports, as the cost side of "why not retrieval").**
- Yoran, Wolfson, Ram, Berant 2023, "Making Retrieval-Augmented Language Models Robust to Irrelevant Context",
  arXiv 2310.01558: retrieval lowers accuracy in some cases on five benchmarks; fine-tuning on 1,000 mixed examples
  fixes much. [link](https://arxiv.org/abs/2310.01558)
- Cuconasu et al. 2024, "The Power of Noise: Redefining Retrieval for RAG Systems", arXiv 2401.14887: high-ranked
  passages without the answer hurt. [link](https://arxiv.org/abs/2401.14887)
- Wu, Wu, Zou 2024, "ClashEval", arXiv 2404.10198: wrong retrieved content adopted in over 60% of cases; lower
  confidence in the prior means more adoption. [link](https://arxiv.org/abs/2404.10198)
- Magesh, Surani, Dahl, Suzgun, Manning, Ho 2024, "Hallucination-Free? Assessing the Reliability of Leading AI
  Legal Research Tools", arXiv 2405.20362: 17-33% hallucination with retrieval. [link](https://arxiv.org/abs/2405.20362)
- Zhao et al. 2024, "WildHallucinations", arXiv 2407.17468: 118,785 generations, 15 models, 7,919 entities;
  retrieval only slightly reduces hallucinations. [link](https://arxiv.org/abs/2407.17468)

**A14. Badhe, Shah, Kathrotia 2026, "Long-Tail Knowledge in Large Language Models: Taxonomy, Mechanisms,
Interventions and Implications", arXiv 2602.16201.** [link](https://arxiv.org/html/2602.16201v1). Read: FULL TEXT
(first 100k characters).
- Survey. Interventions listed: data reweighting and synthetic data, mixture-of-experts and memory layers,
  retrieval, model editing, human oversight. It treats decoding only as a cause of loss (top-k/top-p cuts rare
  tokens) and has no section on prompting. It does not separate storage from recall, does not discuss recognition
  vs recall, and covers no frozen-model method such as sampling plus selection (as the fetch reported).
- Relation to us: **supports** our positioning: the newest survey of the area has an empty cell where our method
  sits. Use it as the map and say which cell we fill.

## (b) Fine-tuning, continued pre-training, self-training

**B1. Gekhman, Yona, Aharoni, Eyal, Feder, Reichart, Herzig 2024, "Does Fine-Tuning LLMs on New Knowledge Encourage
Hallucinations?", arXiv 2405.05904 (no venue on the fetched page).** [link](https://arxiv.org/html/2405.05904).
Read: FULL TEXT (first 100k characters).
- Setting: PaLM 2-S, EntityQuestions, exact match. Categories from 10 few-shot prompts and 16 samples at T=0.5:
  HighlyKnown (greedy always right) 24%, MaybeKnown (greedy sometimes right) 23%, WeaklyKnown (greedy never right,
  sampling sometimes right) 17%, Unknown 36%.
- Numbers: Unknown examples are fitted slower; fitting them lowers accuracy (linear model: +7.3 for Known, -8.3 for
  Unknown, R² 0.86, Table 1); best single category to train on is MaybeKnown (43.6 at early stop, Table 2); see Q2.
- Relation to us: **supports** (fine-tuning does not turn weakly known facts into recalled ones) and gives a
  vocabulary: our target group is close to their WeaklyKnown, defined by sampling; ours is defined by recognition.
  Differs: their categories never use a recognition test.

**B2. Kang, Wallace, Tomlin, Kumar, Levine 2024, "Unfamiliar Finetuning Examples Control How Language Models
Hallucinate", arXiv 2403.05612.** [link](https://arxiv.org/abs/2403.05612). Read: ABSTRACT.
- Did: the answers a model gives to unfamiliar questions copy the supervision it got on unfamiliar fine-tuning
  examples; so they can be steered to "I don't know". TriviaQA, MMLU, long-form biographies.
- Relation to us: **background**.

**B3. Ghosal, Hashimoto, Raghunathan 2024, "Understanding Finetuning for Factual Knowledge Extraction", ICML 2024,
arXiv 2406.14785.** [link](https://arxiv.org/abs/2406.14785). Read: ABSTRACT.
- Did and numbers: see Q2. Llama-2-7B, Mistral-7B; PopQA, EntityQuestions, MMLU.
- Relation to us: **supports** (fine-tuning on the tail harms), and its mechanism ("generic plausible response",
  ignoring the subject) is the failure we see in free generation.

**B4. Li, Shrivastava, Li, Hashimoto, Liang 2024, "Benchmarking and Improving Generator-Validator Consistency of
LMs", arXiv 2310.01846 (ICLR 2024 per the earlier note).** [link](https://ar5iv.labs.arxiv.org/html/2310.01846).
Read: FULL TEXT.
- Details in Q2. Tasks: arithmetic, plan arithmetic, prompt prioritisation, closed-book QA, style transfer, harmful
  questions. GPT-4 consistent 75.8% (Table 2).
- Relation to us: **baseline we must compare with** (the training version of "make generation agree with
  validation") and **supports** (generation and validation disagree in a quarter of cases even for GPT-4).
  Differs: trains weights; QA gain about one point; facts not split by popularity; validator is true/false.

**B5. Yang, Zang, Zhang, Shi, Su, Wang, Cheng, Sun 2026, "Beyond Reasoning: Reinforcement Learning Unlocks
Parametric Knowledge in LLMs", arXiv 2605.07153.** [link](https://arxiv.org/html/2605.07153). Read: FULL TEXT.
- Setting: Qwen2.5-7B, Llama-3.1-8B, OLMo-2-7B (also Qwen2.5-14B/32B/72B and Qwen3-30B-A3B on NQ); NQ, TriviaQA,
  PopQA, SimpleQA; one-hop closed-book, no reasoning; test facts removed from training by retrieval plus an LLM
  check.
- Numbers (Table 1, base to RL): Llama-3.1-8B TriviaQA 63.54 to 69.89, NQ 30.15 to 46.39, PopQA 23.52 to 31.44,
  SimpleQA 5.43 to 4.74; Qwen2.5-7B NQ 21.42 to 34.12; Qwen2.5-72B NQ 34.64 to 49.61 (Table 3). Repair rate rises
  with how often the answer appears in 128 samples: about 52% for 9-16 hits, about 84% for 65+, still 6-13% for
  zero hits (Section 4.1, Fig. 4).
- Relation to us: **baseline we must compare with** (strongest training route from "in the tail of the samples"
  to "in the greedy answer") and **supports** (the answers are already in the model). Differs: needs gold answers
  and a training run; single-answer facts; no recognition step; fails where base accuracy is very low (SimpleQA).

**B6. Davidson, Surina, Gulcehre 2026, "The Future of Facts: Tracing the Factual Generation-Verification Gap",
arXiv 2605.27564.** [link](https://arxiv.org/html/2605.27564). Read: FULL TEXT (first 100k characters).
- Setting: 150 invented facts with 10 paraphrases each, full fine-tuning of Gemma 3, Qwen 3, Phi-4, Llama 3.2 (two
  sizes each); verification = yes/no on a candidate, balanced accuracy; natural experiments on Gemini 3 Flash and
  GPT 5.4 with facts of high, medium and low web coverage (stock closes, NBA scores, lottery numbers).
- Numbers: verification rises before generation in training; under continued training on other facts generation
  "collapses sharply" while verification "stabilizes at a higher floor" (Fig. 4.1-4.2; no numbers in the text).
  NBA 2013, GPT 5.4: generation 0.50, verification of correct 0.80, of incorrect 0.88 (Section 4.4). More reasoning
  effort does not change generation accuracy there. After an update, a model can verify both the old and the new
  answer as correct ("multi-verse").
- Relation to us: **supports** (recognition without recall as a training-dynamics fact: a fact seen too few times
  sits between the two thresholds; this is the cleanest account of why the long tail is "recognised, not
  recalled"). Differs: no method; injected facts; they name Best-of-N and RAG as untested.

**B7. Lee, Liang 2026, "Self-Verified Distillation: Your Language Model Is Secretly Its Own Synthetic Data
Pipeline", arXiv 2605.26132.** [link](https://arxiv.org/abs/2605.26132). Read: ABSTRACT. See Q2.
- Relation to us: **background** (training twin of propose-then-verify, on reasoning tasks). Differs: trains;
  not factual recall.

**B8. Akyürek, Akyürek, Choshen, Wijaya, Andreas 2024, "Deductive Closure Training of Language Models for
Coherence, Accuracy, and Updatability", ACL Findings, arXiv 2401.08574.** [link](https://arxiv.org/abs/2401.08574).
Read: ABSTRACT. Supervised version: +3-26% on CREAK, MQuAKE, Reversal Curse; see Q2.
- Relation to us: **background**.

**B9. Zhang, Peng, Tian, Zhou, Jin, Song, Mi, Meng 2024, "Self-Alignment for Factuality: Mitigating Hallucinations
in LLMs via Self-Evaluation", ACL 2024, arXiv 2402.09267.** [link](https://arxiv.org/abs/2402.09267). Read:
ABSTRACT. See Q2.
- Relation to us: **baseline we must compare with** in spirit (self-evaluation as the training signal); **background**
  in practice (long-form factuality, not tail recall).

**B10. Tian, Mitchell, Yao, Manning, Finn 2023, "Fine-tuning Language Models for Factuality", arXiv 2311.08401.**
[link](https://arxiv.org/abs/2311.08401). Read: ABSTRACT. See Q2.
- Relation to us: **background**.

**B11. Kaplan, Gekhman, Zhu, Rozner, Reif, Swayamdipta, Hoiem, Schwartz 2026, "Why Fine-Tuning Encourages
Hallucinations and How to Fix It", CoLM 2026, arXiv 2604.15574.** [link](https://arxiv.org/abs/2604.15574). Read:
ABSTRACT.
- Did: fine-tuning on new facts degrades old knowledge through interference among overlapping representations; a
  self-distillation loss that limits drift of the output distribution reduces it. No numbers in the abstract.
- Relation to us: **supports** (a 2026 statement of the cost of the fine-tuning route).

**B12. Knowledge injection by synthetic data and continued pre-training (Read: ABSTRACT for all; Relation:
background; all add information from documents, which we do not have).**
- Yang, Band, Li, Candès, Hashimoto 2024, "Synthetic continued pretraining" (EntiGraph), arXiv 2409.07431: a model
  needs "hundreds to thousands of diverse representations" of a fact to learn it; synthetic rewrites of a small
  corpus supply them. [link](https://arxiv.org/abs/2409.07431)
- Mecklenburg et al. 2024, "Injecting New Knowledge into Large Language Models via Supervised Fine-Tuning",
  arXiv 2404.00213: fact-based scaling of synthetic data covers facts more evenly than token-based.
  [link](https://arxiv.org/abs/2404.00213)
- Jiang et al. 2024, "Instruction-tuned Language Models are Better Knowledge Learners", ACL 2024, arXiv 2402.12847:
  QA tuning before document training (PIT) beats the usual order by 17.8%. [link](https://arxiv.org/abs/2402.12847)
- Zhang et al. 2025, "Self-Tuning: Instructing LLMs to Effectively Acquire New Knowledge through Self-Teaching",
  ACL 2025 Findings, arXiv 2406.06326. [link](https://arxiv.org/abs/2406.06326)
- Kujanpää, Marttinen, Valpola, Ilin 2024-2025, "Efficient Knowledge Injection in LLMs via Self-Distillation",
  arXiv 2412.14964: prompt distillation from documents "can even surpass RAG". [link](https://arxiv.org/abs/2412.14964)
- Zweiger, Pari, Guo, Akyürek, Kim, Agrawal 2025, "Self-Adapting Language Models" (SEAL), arXiv 2506.10943: the
  model writes its own fine-tuning data and update directives; RL on downstream reward. [link](https://arxiv.org/abs/2506.10943)
- Pletenev et al. 2025, "How Much Knowledge Can You Pack into a LoRA Adapter without Harming LLM?", arXiv
  2502.14502: Llama-3.1-8B; best with a mix of known and new facts; external QA benchmarks still drop; the model
  becomes over-confident. [link](https://arxiv.org/abs/2502.14502)
- Zhang et al. 2024, "R-Tuning: Instructing Large Language Models to Say 'I Don't Know'", NAACL 2024, arXiv
  2311.09677: trains refusal on questions outside the model's knowledge. [link](https://arxiv.org/abs/2311.09677)
- Kapoor et al. 2024, "Large Language Models Must Be Taught to Know What They Don't Know", NeurIPS 2024, arXiv
  2406.08391: about a thousand graded examples with LoRA give good uncertainty estimates.
  [link](https://arxiv.org/abs/2406.08391)

**B13. Memorisation thresholds and capacity (Read: ABSTRACT for all; Relation: background, for the paragraph "why
the tail is weakly stored").**
- Chang et al. 2024, "How Do Large Language Models Acquire Factual Knowledge During Pretraining?", NeurIPS 2024,
  arXiv 2406.11813: each exposure raises the fact's probability a little, then power-law forgetting dilutes it;
  rarely seen facts never accumulate. [link](https://arxiv.org/abs/2406.11813)
- Merullo, Smith, Wiegreffe, Elazar 2025, "On Linear Representations and Pretraining Data Frequency in Language
  Models", ICLR 2025, arXiv 2504.12459: a linear representation of a relation forms once subject and object
  co-occur at least about 1k times (OLMo-7B) or 2k times (GPT-J). [link](https://arxiv.org/abs/2504.12459)
- Lu et al. 2024, "Scaling Laws for Fact Memorization of Large Language Models", arXiv 2406.15720: capacity linear
  in model size, negative exponential in epochs; later facts overwrite low-frequency ones.
  [link](https://arxiv.org/abs/2406.15720)
- Allen-Zhu, Li 2024, "Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws", arXiv 2404.05405:
  about 2 bits of knowledge per parameter. [link](https://arxiv.org/abs/2404.05405)
- Morris et al. 2025, "How much do language models memorize?", arXiv 2505.24832: about 3.6 bits per parameter.
  [link](https://arxiv.org/abs/2505.24832)
- Zucchet et al. 2025, "How do language models learn facts? Dynamics, curricula and hallucinations", CoLM 2025,
  arXiv 2503.21676: a plateau before recall circuits form; hallucinations appear together with knowledge;
  fine-tuning quickly disrupts stored memories. [link](https://arxiv.org/abs/2503.21676)
- Kalai, Vempala 2024, "Calibrated Language Models Must Hallucinate", STOC 2024, arXiv 2311.14648: a calibrated
  model must hallucinate at a rate tied to the share of facts seen exactly once; the abstract says facts seen
  several times, such as publication references, have no such necessity. [link](https://arxiv.org/abs/2311.14648)

## (c) Knowledge editing, as far as it concerns strengthening a weak fact

**C1. Mitchell, Lin, Bosselut, Finn, Manning 2022, "Fast Model Editing at Scale" (MEND), ICLR 2022, arXiv
2110.11309** [link](https://arxiv.org/abs/2110.11309); **Hartvigsen, Sankaranarayanan, Palangi, Kim, Ghassemi 2023,
"Aging with GRACE: Lifelong Model Editing with Discrete Key-Value Adaptors", NeurIPS 2023, arXiv 2211.11031**
[link](https://arxiv.org/abs/2211.11031). Read: ABSTRACT. (ROME and MEMIT are in the earlier notes.)
- Relation to us: **background**. All of them write a given answer into the model; they need the answer first.

**C2. Yi, Lever, Bryson, Meng 2025, "Can We Edit LLMs for Long-Tail Biomedical Knowledge?", arXiv 2504.10421.**
[link](https://arxiv.org/abs/2504.10421). Read: ABSTRACT.
- Did: editing helps on long-tail biomedical facts but stays below the result on frequent ones; the reason given:
  tail facts are often one-to-many (one subject and relation, several objects).
- Relation to us: **supports** (editing is weaker on the tail), and a warning for us: authorship is one-to-many
  too; a second testbed with one-to-one facts would separate the two effects.

**C3. Pan, Chen, Huang, Chen 2025, "Diagnosing Model Editing via Knowledge Spectrum", arXiv 2509.17482.**
[link](https://arxiv.org/html/2509.17482v1). Read: FULL TEXT.
- Setting: LLaMA-3.1 8B, LLaMA-3.2 3B; FT, MEMIT, AlphaEdit; RealTimeQA; items split by popularity (page views) and
  by Known vs Unknown (SliCK-style).
- Numbers: AlphaEdit success Famous 0.88 vs Unfamous 0.82 (LLaMA-3.1, Table 2), 0.82 vs 0.76 (LLaMA-3.2); Unknown
  0.88 vs Known 0.84 (Table 1). No "weakly known" category.
- Relation to us: **supports** (editing less reliable on unpopular entities). Nobody there studies an edit that
  strengthens a fact the model already half holds.

**C4. Ma et al. 2024, "On the Robustness of Editing Large Language Models", EMNLP 2024, arXiv 2402.05827.**
[link](https://arxiv.org/abs/2402.05827). Read: ABSTRACT. "more popular knowledge is memorized better, easier to
recall, and more challenging to edit effectively"; edits break under rephrased prompts.
- Relation to us: **background**.

**C5. Yang, Sun, Tan, Ma, Cao, Yin, Shen, Cheng 2025, "The Mirage of Model Editing: Revisiting Evaluation in the
Wild", ACL 2025, arXiv 2502.11177.** [link](https://arxiv.org/abs/2502.11177). Read: ABSTRACT.
- Numbers: real QA success of current editors 38.5% against the 96.8% reported before; the old evaluations leaked
  the answer's content and length by teacher forcing; sequential editing fails "with only 1000 edits".
- Relation to us: **supports** ("why not editing": it does not scale to thousands of facts) and a methods warning:
  our evaluation must be free generation, never teacher-forced.

**C6. Gupta, Rao, Anumanchipalli 2024, "Model Editing at Scale leads to Gradual and Catastrophic Forgetting", ACL
2024 Findings, arXiv 2401.07453.** [link](https://arxiv.org/abs/2401.07453). Read: ABSTRACT.
- Relation to us: **supports** (same point as C5 for ROME and MEMIT).

## (d) Non-parametric memories and test-time adaptation

**D1. Khandelwal, Levy, Jurafsky, Zettlemoyer, Lewis 2020, "Generalization through Memorization: Nearest Neighbor
Language Models", ICLR 2020, arXiv 1911.00172.** [link](https://arxiv.org/abs/1911.00172). Read: ABSTRACT.
- Did: mix the model's next-token distribution with that of nearest neighbours from a datastore; Wikitext-103
  perplexity 15.79; helps most on rare patterns such as factual knowledge.
- Relation to us: **background** (needs the training text at test time).

**D2. Hardt, Sun 2024, "Test-Time Training on Nearest Neighbors for Large Language Models", ICLR, arXiv
2305.18466** [link](https://arxiv.org/abs/2305.18466); **Hübotter, Bongni, Hakimi, Krause 2025, "Efficiently
Learning at Test-Time: Active Fine-Tuning of LLMs" (SIFT), ICLR 2025, arXiv 2410.08020**
[link](https://arxiv.org/abs/2410.08020). Read: ABSTRACT.
- Did: retrieve neighbours of the test input from an index and take gradient steps on them (20 neighbours, one
  step each, closes much of the gap between GPT-2 and a 10x larger model); SIFT picks less redundant neighbours.
- Relation to us: **background** (weights change per question and an index of text is needed).

**D3. Su et al. 2025, "Parametric Retrieval Augmented Generation", arXiv 2501.15915.**
[link](https://arxiv.org/abs/2501.15915). Read: ABSTRACT. Retrieved documents are turned into parameter updates
instead of prompt text. Relation: **background**.

**D4. Eyuboglu et al. 2025, "Cartridges: Lightweight and general-purpose long context representations via
self-study", arXiv 2506.06266.** [link](https://arxiv.org/abs/2506.06266). Read: ABSTRACT.
- Did: train a small key-value cache for a corpus by "self-study" (synthetic conversations about the corpus,
  context-distillation loss); matches in-context learning with 38.6x less memory.
- Relation to us: **background** (the "in-context self-study" idea needs the corpus).

**D5. Memory modules (Read: ABSTRACT; Relation: background; all change the architecture or add trained parts).**
- Berges et al. 2024, "Memory Layers at Scale", arXiv 2412.09764: trainable key-value layers; "gains are
  especially pronounced for factual tasks". [link](https://arxiv.org/abs/2412.09764)
- Pouransari, Grangier, Thomas, Kirchhof, Tuzel 2026, "Pretraining with hierarchical memories: separating long-tail
  and common knowledge", ICLR 2026, arXiv 2510.02375: a small model plus a fetched memory block; 160M + 18M memory
  from a 4.6B bank matches a model more than twice as large. [link](https://arxiv.org/abs/2510.02375)
- Cao et al. 2025, "Memory Decoder: A Pretrained, Plug-and-Play Memory for Large Language Models", arXiv
  2508.09874: a small decoder trained to imitate a retriever, attached to a frozen base model.
  [link](https://arxiv.org/abs/2508.09874)
- Wang et al. 2024, "MEMORYLLM: Towards Self-Updatable Large Language Models", arXiv 2402.04624.
  [link](https://arxiv.org/abs/2402.04624)

## (e) Model scale, reasoning models, data frequency

**E1. Calderon, Ben-David, Gekhman, Ofek, Yona 2026, "Empty Shelves or Lost Keys? Recall Is the Bottleneck for
Parametric Factuality", arXiv 2602.14080 (v2, 19 Jun 2026).** [link](https://arxiv.org/html/2602.14080). Read: FULL
TEXT (first 100k characters). In the earlier notes; re-checked here.
- Extra detail: "encoded" = the model completes the fact in a pre-training-like context (two tasks, threshold
  0.5); "known" = right on all four questions (two direct, two reverse). 13 models: Gemini-3, Gemini-2.5, GPT-5.2,
  GPT-5, GPT-5-mini, GPT-4.1, Gemma3 1B-27B (the only open family; no Qwen). Gemma3 scaling: encoding failures fall
  from 85% (1B) to 23% (27B), recall failures peak at 40% (Section 5.1). Thinking helps rare facts more: Gemini-3-Pro
  +20.1 points on rare vs +11.3 on popular; the popularity gap narrows from 21.4 to 12.5 (Section 5.3, Fig. 7).
  Reverse questions are no harder in multiple choice (easier for 9 models, similar for 4). No frozen-model method
  other than thinking is proposed. Profiling one model costs about $500.
- Relation to us: **supports** (scale closes storage, not recall; the tail is hit hardest at recall) and
  **baseline we must compare with** (thinking ON). Differs: Wikipedia facts, single answers; behavioural; closed
  models mostly; no method.

**E2. Gekhman, Aharoni, Ofek, Geva, Reichart, Herzig 2026, "Thinking to Recall: How Reasoning Unlocks Parametric
Knowledge in LLMs", arXiv 2603.09906.** [link](https://arxiv.org/html/2603.09906). Read: FULL TEXT. In the earlier
notes; re-checked here.
- Extra detail: Gemini-2.5-Flash/Pro and Qwen3-32B; SimpleQA-Verified and EntityQuestions (1,000 each). A
  meaningless dummy trace alone lifts Gemini-2.5-Flash from 0.206 to 0.262 (SimpleQA-Verified) and 0.457 to 0.554
  (EntityQuestions) (Section 5.1). "Factual priming" is taken from Collins & Loftus 1975 (spreading activation).
  Traces with hallucinated facts end right 26.4% vs 41.4% for clean ones (SimpleQA-Verified), 32.2% vs 71.1%
  (EntityQuestions) (Section 5.3). The +12.2% (27.9 to 31.3) is an oracle simulation, not a deployed method
  (Section 5.4, Table 1).
- Relation to us: **baseline we must compare with** (thinking ON, same model family as ours) and **supports**.

**E3. Wei et al. 2024, "Measuring short-form factuality in large language models" (SimpleQA), arXiv 2411.04368**
[link](https://arxiv.org/abs/2411.04368); **Haas, Yona, D'Antonio, Goldshtein, Das 2025-2026, "SimpleQA Verified",
arXiv 2509.07968** [link](https://arxiv.org/abs/2509.07968). Read: ABSTRACT.
- Numbers: best model on SimpleQA Verified, Gemini 2.5 Pro, F1 55.6, above GPT-5: frontier models without tools
  still miss close to half of hard short facts.
- Relation to us: **dataset we could use** (single-answer facts for the generality claim); **background**.

**E4.** The scale evidence from A1, A2, B13 and B5 belongs here too: small models gain nothing on the tail from
scale (Mallen, Kandpal); Qwen2.5 from 7B to 72B gains about the same 13-15 NQ points from RL at every size (Yang,
Table 3), so the recall gap does not shrink with size in that family.

---

# PART 2. Human memory science

## (f) The classics, with what they give us

Read level for records fetched from Crossref or OpenAlex only is SNIPPET; the content line then names the source
that described it.

**F1. Generate-recognise (two-stage) theories of recall.** See Q3 for the sources.
- Records: Bahrick 1970 [doi](https://doi.org/10.1037/h0029099); Anderson & Bower 1972
  [doi](https://doi.org/10.1037/h0033773); Rabinowitz, Mandler, Patterson 1977, "Determinants of recognition and
  recall: Accessibility and generation", JEP: General 106:302-329 [doi](https://doi.org/10.1037/0096-3445.106.3.302);
  Watkins & Gardiner 1979 [doi](https://doi.org/10.1016/s0022-5371(79)90397-9); Jacoby & Hollingshead 1990
  [doi](https://doi.org/10.1016/0749-596x(90)90065-8). Read: SNIPPET (records).
- Hunt, Smith, Toth 2016, "Category cued recall evokes a generate-recognize retrieval process", JEP: LMC
  42(3):339-350. [link](https://pmc.ncbi.nlm.nih.gov/articles/PMC4757519). Read: FULL TEXT.
- Guynn & McDaniel 1999, "Generate-Sometimes Recognize, Sometimes Not", JML 41:398-415.
  [link](https://profiles.wustl.edu/en/publications/generate-sometimes-recognize-sometimes-not/). Read: ABSTRACT.
- Relation to us: **same operation as ours**, as a theory of human recall, not a method. Differs: in people the two
  stages are inferred from behaviour; in our method they are two explicit calls to the model.

**F2. Search models: sample, recover, edit, stop.**
- Raaijmakers & Shiffrin 1981, "Search of associative memory", Psychological Review 88:93-134
  [doi](https://doi.org/10.1037/0033-295X.88.2.93); Gillund & Shiffrin 1984, "A retrieval model for both
  recognition and recall", Psychological Review 91:1-67 [doi](https://doi.org/10.1037/0033-295X.91.1.1). Read:
  SNIPPET (records).
- Kahana 2019, "Computational Models of Memory Search", Annual Review of Psychology 71:107-138.
  [link](https://pmc.ncbi.nlm.nih.gov/articles/PMC8389167). Read: FULL TEXT (first 100k characters). Quotes in Q3.
  Also: after a recall, the recalled item's context cues the next one ("multiple prior items serve as part of the
  cue for the next recalled item", Section 5.2.4); intrusions from earlier lists are semantically closer to the
  just-recalled word than correct recalls are (Section 4.3); "following IRTs longer than 10 s, people rarely
  recall additional items" (Section 4.4).
- Relation to us: **background** with a direct use: the formal models already contain candidate sampling, a
  match-threshold filter and a stopping rule.

**F3. Recognition is not a superset of recall.**
- Tulving & Thomson 1973, "Encoding specificity and retrieval processes in episodic memory", Psychological Review
  80:352-373. [record](https://api.crossref.org/works/10.1037/h0020071). Read: SNIPPET.
- Thomson's 1984 Citation Classic note on Thomson & Tulving 1970 (read in full, one page): "The effectiveness of
  a retrieval cue varies directly with the extent it matches the format of the to-be-remembered information
  stored in memory"; the 1973 paper had 600 citations by 1984.
  [PDF](https://garfield.library.upenn.edu/classics1984/A1984TB51800001.pdf). Read: FULL TEXT.
- Recognition failure of recallable words, Tulving-Wiseman function: [Wikipedia
  summary](https://en.wikipedia.org/wiki/Recognition_failure_of_recallable_words), Read: FULL TEXT of a secondary
  page; Riefer & Batchelder 1995, "A multinomial modeling analysis of the recognition-failure paradigm", Memory &
  Cognition 23:611-630 [doi](https://doi.org/10.3758/BF03197263), Read: SNIPPET (record).
- Flexser & Tulving 1978, "Retrieval independence in recognition and recall", Psychological Review 85:153-171
  [doi](https://doi.org/10.1037/0033-295X.85.3.153); Mandler 1980, "Recognizing: The judgment of previous
  occurrence", Psychological Review 87:252-271 [doi](https://doi.org/10.1037/0033-295X.87.3.252). Read: SNIPPET.
- Haist, Shimamura, Squire 1992, "On the relationship between recall and recognition memory", JEP: LMC 18:691-702.
  [link](https://europepmc.org/article/MED/1385610). Read: ABSTRACT. Amnesic patients lose recall and recognition
  in proportion: the two are "related functions of declarative memory".
- Relation to us: **contradicts** a naive reading of our premise (recognition always contains recall) and tells
  us to report the reverse cell: recalled but not recognised.

**F4. Recognition without recall, measured directly.**
- Cleary 2006, "Relating familiarity-based recognition and the tip-of-the-tongue phenomenon: Detecting a word's
  recency in the absence of access to the word", Memory & Cognition 34:804-816.
  [link](https://europepmc.org/article/MED/17063912). Read: ABSTRACT.
- Did: people who could not answer a general-knowledge question still rated, above chance, whether its answer had
  been on a study list; this held without a tip-of-the-tongue state and "when no information about the answer
  could be articulated"; ratings were higher in a tip-of-the-tongue state.
- Relation to us: **supports** ("recognition without recall" is an established, named, measured notion in people:
  Cleary's "recognition without identification / without cued recall"). Differs: familiarity with a recent study
  episode, not recognition of a fact among options.

**F5. Availability vs accessibility.** Tulving & Pearlstone 1966, JVLVB 5:381-391
[doi](https://doi.org/10.1016/S0022-5371(66)80048-8). Read: SNIPPET (record; described in the earlier note).
Relation: **supports** (the vocabulary "available but not accessible").

**F6. Word frequency: rare items are recognised better and recalled worse.**
- Popov & Reder, "Frequency effects in recognition and recall" (chapter manuscript; book not verified).
  [PDF](https://www.cmu.edu/dietrich/psychology/memorylab/publications/Popov-reder-freq-chapter-R1-final_Comments.pdf).
  Read: SNIPPET (abstract, contents, introduction). "the so called word frequency paradox (for an early review, see
  Gregg, 1976) – the fact that performance is better for high frequency (HF) words than low frequency words (LF)
  in recall tasks, while the opposite is true in recognition memory tasks."
- Diana & Reder 2006, "The low-frequency encoding disadvantage: Word frequency affects processing demands", JEP:
  LMC 32:805-815. [link](https://pmc.ncbi.nlm.nih.gov/articles/PMC2387211). Read: FULL TEXT. "low-frequency words
  produce more hits and fewer false alarms than high-frequency words in a recognition task"; "High-frequency words
  show an advantage when memory is tested with recall tasks."
- Mandler, Goodman, Wilkes-Gibbs 1982, "The word-frequency paradox in recognition", Memory & Cognition 10:33-42.
  [record](https://europepmc.org/article/MED/7087767). Read: SNIPPET.
- Relation to us: **supports**, with care. It is the human parallel of "the long tail is where recognition and
  recall come apart". But in people it is about memory for a recent list of words, and rare words are recognised
  *better* than common ones; in models rare facts are recognised less well than common ones, only less badly hit
  than recall (Calderon: 5 points vs 21). Use as an analogy for the dissociation, not as the same effect.

**F7. Tip of the tongue.** Sources in Q4, plus:
- Brown & McNeill 1966, "The 'tip of the tongue' phenomenon", JVLVB 5:325-337
  [doi](https://doi.org/10.1016/S0022-5371(66)80040-3); Brown 1991, "A review of the tip-of-the-tongue experience",
  Psychological Bulletin 109:204-223 [doi](https://doi.org/10.1037/0033-2909.109.2.204); Burke, MacKay, Worthley,
  Wade 1991, JML 30:542-579 [doi](https://doi.org/10.1016/0749-596x(91)90026-g). Read: SNIPPET (records).
- Schwartz & Metcalfe 2011, "Tip-of-the-tongue (TOT) states: retrieval, behavior, and experience", Memory &
  Cognition 39:737-749.
  [record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=core&pageSize=1&query=DOI%3A%2210.3758%2Fs13421-010-0066-8%22).
  Read: ABSTRACT. Two views: direct access (explains the retrieval failure) and heuristic-metacognitive (explains
  the feeling, which rests on partial information, related information and cue familiarity).
- Cleary & Schwartz 2025, "Introduction and History of Research on Tip-of-the-Tongue States", in *Tip of the
  Tongue States: Retrieval, Metacognition, and Experience*, Cambridge University Press.
  [link](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/62BD1963BFE21F7F6776C4811D273334/9781009372039c1_1-18.pdf/introduction-and-history-of-research-on-tip-of-the-tongue-states.pdf).
  Read: ABSTRACT (chapter summary). The newest book-length review.
- Brédart 2018, "Which Information Helps Resolve Recall Failures for Familiar People's Names?", Advances in
  Cognitive Psychology 14(4):160-166. [PDF](https://orbi.uliege.be/bitstream/2268/229974/1/AdvC%20PBREDART2018.pdf).
  Read: FULL TEXT (passages). "Personal names are particularly susceptible to retrieval failures"; phonological
  and orthographic cues help, semantic cues do not.
- Relation to us: **supports** the first-token step (a start cue frees a blocked answer) and **background**.

**F8. Part-set cueing and output interference (list recall).**
- Slamecka 1968, "An examination of trace storage in free recall", J. Exp. Psychol. 76:504-513
  [record](https://europepmc.org/article/MED/5650563); Nickerson 1984, "Retrieval inhibition from part-set cuing:
  A persisting enigma in memory research", Memory & Cognition 12:531-552
  [record](https://europepmc.org/article/MED/6398394). Read: SNIPPET (records).
- Roediger 1974, "Inhibiting effects of recall", Memory & Cognition 2:261-269.
  [link](https://europepmc.org/article/MED/24214752). Read: ABSTRACT. Output interference = "the deleterious
  effects of recall of some information on information recalled later"; offered as part of the gap between what
  is available and what is accessible.
- Pepe, Moyer, Peña, Rajaram 2023, "Deceitful Hints: a Meta-Analytic Review of the Part-List Cuing Impairment in
  Recall", Psychonomic Bulletin & Review 30:1243-1272.
  [record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=core&pageSize=1&query=DOI%3A%2210.3758%2Fs13423-023-02263-9%22).
  Read: ABSTRACT. 109 samples, N = 5,605: a robust, medium-sized impairment; smaller after longer delays.
- Lehmer & Bäuml 2018, "The many faces of part-list cuing", Frontiers in Psychology 9:701.
  [link](https://pmc.ncbi.nlm.nih.gov/articles/PMC5958219/). Read: FULL TEXT. Cues hurt when the study context is
  still reachable, and help when it is not (after "a prolonged retention interval of 48 h", after a context
  change): cueing "can impair, improve, or not affect recall performance".
- Relation to us: **background**, and a note on the testbed only: it concerns answers that are lists (author
  lists), not a single fact. The useful general point is Lehmer & Bäuml's: a partial cue helps exactly when the
  memory is otherwise out of reach, which is the long-tail case.

**F9. Testing effect and retrieval-induced forgetting.**
- Roediger & Karpicke 2006, "Test-enhanced learning", Psychological Science 17:249-255
  [link](https://europepmc.org/article/MED/16507066); Rowland 2014 meta-analysis, Psychological Bulletin
  140:1432-1463 [link](https://europepmc.org/article/MED/25150680): "initial recall tests yielding larger testing
  benefits than recognition tests"; Kornell, Hays, Bjork 2009, "Unsuccessful retrieval attempts enhance subsequent
  learning", JEP: LMC 35:989-998 [link](https://europepmc.org/article/MED/19586265). Read: ABSTRACT.
- Anderson, Bjork, Bjork 1994, "Remembering can cause forgetting", JEP: LMC 20:1063-1087
  [link](https://europepmc.org/article/MED/7931095): practising some members of a category impairs the others for
  20 minutes or more, and "the impairment appears restricted to high-frequency members"; Murayama et al. 2014
  meta-analysis, Psychological Bulletin 140:1383-1409 [link](https://europepmc.org/article/MED/25180807). Read:
  ABSTRACT.
- Relation to us: **background**. The testing effect is the human parallel of the training route (B4, B5: practise
  retrieval, with feedback, and recall improves); it concerns learning, not a frozen memory.

**F10. Spreading activation.** Collins & Loftus 1975, "A spreading-activation theory of semantic processing",
Psychological Review 82:407-428. [doi](https://doi.org/10.1037/0033-295X.82.6.407). Read: SNIPPET (record). Used by
Gekhman et al. 2026 (E2) to name "factual priming". Relation: **background**.

**F11. Feeling of knowing.**
- Hart 1965, "Memory and the feeling-of-knowing experience", J. Educ. Psychol. 56:208-216
  [doi](https://doi.org/10.1037/h0022263). Read: SNIPPET (record). The recall, judge, recognise design, described by
  Mazancieux et al. 2020: participants "make an FOK if they are not able to find the correct word, and later
  perform a recognition task".
- Koriat 1993, "How do we know that we know? The accessibility model of the feeling of knowing", Psychological
  Review 100:609-639. [record](https://openalex.org/W2068166605). Read: ABSTRACT. The feeling is computed from
  whatever comes to mind during the retrieval attempt, correct or incorrect; "The results challenge the view that
  FOK is based on a direct, privileged access to an internal monitor."
- Reder & Ritter 1992, "What determines initial feeling of knowing? Familiarity with question terms, not with the
  answer", JEP: LMC 18:435-451. [record](https://openalex.org/W1981911857). Read: ABSTRACT (start only).
- Metcalfe, Schwartz, Joaquim 1993, "The cue-familiarity heuristic in metacognition", JEP: LMC 19:851-861.
  [record](https://openalex.org/W2119574603). Read: ABSTRACT. In four experiments feeling-of-knowing judgments
  followed how often the cue had been seen, and "in none of the 4 experiments were FKJs related to target
  memorability".
- Mazancieux, Dinze, Souchay, Moulin 2020, "Metacognitive domain specificity in feeling-of-knowing but not
  retrospective confidence", Neuroscience of Consciousness 2020(1):niaa001.
  [link](https://pmc.ncbi.nlm.nih.gov/articles/PMC7043299). Read: FULL TEXT. Feeling of knowing predicts later
  recognition only modestly (odds ratio 1.45 episodic, 1.30 semantic), and predicts recall better (5.22, 2.63).
- Relation to us: **background** with one warning that matters: in people, the sense of "I would recognise it" is
  driven in good part by familiarity with the question, not by the answer. The model analogue is a recognition
  score that reflects a famous-looking title or a plausible-looking option; our options-only and guesser controls
  are the answer to it.

## (g) Language-model papers that import these ideas

**G1. Sok, Yeom, Park, Park, Lee, Kim 2026, "On the Tip of the Tongue: First-Token Cueing as a Behavioral Probe of
Recall Failures in LLMs", arXiv 2610.23400 (16 Oct 2026; no venue).** [abstract](https://arxiv.org/abs/2610.23400),
[full text](https://arxiv.org/html/2610.23400). Read: FULL TEXT (both halves).
- Setting: 16 instruction-tuned open models (Gemma-3 270M-27B, Qwen-2.5 0.5B-72B, Llama-3.2 1B/3B, Llama-3.1
  8B/70B); TriviaQA, NQ-Open, WebQuestions; MKQA in 7 languages; judge gpt-oss-120b; greedy decoding.
- Did: prefill the response with the first token of the gold answer, continue greedily ("First-Token Cueing");
  a diagnostic, since it uses the gold answer. Human sources cited: Brown & McNeill 1966, James & Burke 2000,
  Meyer & Bock 1992, Rastle & Burke 1996, Burke et al. 1991, Schwartz & Metcalfe 2011, Tulving & Thomson 1973,
  Hart 1965.
- Numbers (their claim): Q4, and: first-token entropy predicts baseline correctness with AUROC about 0.6-0.85
  (Section 3). Absolute gains 10-13 points for the largest model of each family (Section 5.2). Per task, baseline
  to cued (Table 7): Qwen-2.5 32B TriviaQA 74.8 to 86.9, NQ-Open 37.5 to 54.0, WebQ 46.9 to 58.5; Llama-3.1 70B
  NQ-Open 53.9 to 70.0. Own-candidate ceiling (Section 6.1, Table 1): for Llama-3.1 8B, in 43% of errors one of the
  model's own top-p first tokens is a prefix of the gold token ("IN"); an oracle over the model's own candidates
  recovers 63.0% of those and 24.8% of the other 57%. Sampled chain-of-thought (pass@16) recovers 77% (8B) and 62%
  (70B) of the cue-recoverable errors (Fig. 7). Gold-free search (Appendix H, Llama-3.1 8B, 13,635 questions):
  36 first characters, pick by total log-probability: EM 52.2 vs greedy 50.0, beam 53.0, self-consistency 51.6;
  pick by continuation log-probability: 45.7 overall but 20.5 vs 12.1 where greedy's first character is wrong;
  any-of-36 oracle 64.2; gold first token 64.9. When greedy's first character is wrong, the correct start has
  lower entropy than the model's own wrong start in only 39.9% of questions.
- Their conclusion: choosing among starts "will need evidence from outside the model, such as retrieval"; whether
  gold-free methods can match the cue "remains open".
- Relation to us: **same operation as ours** for the propose step (force a first token, continue greedily), with
  the tip-of-the-tongue framing; **baseline we must compare with** (their Appendix H selectors: total
  log-probability, continuation log-probability, entropy; and their gold-cue oracle as the upper bound).
  Differs: their main method needs the gold answer; their gold-free variant searches 36 characters, not the
  model's top-k tokens, and selects by likelihood, not by a multiple-choice recognition pass; single short
  answers, popular QA sets, no popularity split, no list answers; our testbed is long-tail by construction.

**G2. Calderon et al. 2026 (E1)**: uses "recall" and "recognition" by analogy with human memory (their footnote 1)
and cites tip-of-the-tongue and feeling-of-knowing work. **G3. Davidson et al. 2026 (B6)**: cites Yonelinas 2002
and Anderson & Bower 1972 for recall vs recognition. **G4. Gekhman et al. 2026 (E2)**: "factual priming" from
spreading activation. Relation: these three already hold the framing "recognition without recall" for models.

**G5. Tip-of-the-tongue as a retrieval task (not recall inside the model).** Read: ABSTRACT; Relation:
**background** (the name is shared, the problem is different: a user who cannot name an item searches for it).
- Lin, Lo, Gonzalez, Klein 2023, "Decomposing Complex Queries for Tip-of-the-tongue Retrieval", arXiv 2305.15053:
  14,441 real book queries; splitting a query into clues gives up to +7% relative Recall@5.
  [link](https://arxiv.org/abs/2305.15053)
- He, Kim, Diaz, Arguello, Mitra 2025, "Tip of the Tongue Query Elicitation for Simulated Evaluation", SIGIR 2025,
  arXiv 2502.17776: LLM-simulated queries for the TREC 2024 tip-of-the-tongue track.
  [link](https://arxiv.org/abs/2502.17776)
- CH-Wang, Deshpande, Muresan, Kannappan, Qian 2025, "Browsing Lost Unformed Recollections" (BLUR), arXiv
  2503.19193: 573 questions; people 98%, best system about 56%. [link](https://arxiv.org/abs/2503.19193)

**G6. Self-knowledge and metacognition in models.** Read: ABSTRACT; Relation: **background**.
- Yin et al. 2023, "Do Large Language Models Know What They Don't Know?", ACL 2023 Findings, arXiv 2305.18153:
  SelfAware dataset, 20 models, a considerable gap to people. [link](https://arxiv.org/abs/2305.18153)
- Binder et al. 2024, "Looking Inward: Language Models Can Learn About Themselves by Introspection", arXiv
  2410.13787: a model predicts its own behaviour better than another model trained on it does; fails on complex
  tasks. [link](https://arxiv.org/abs/2410.13787)
- Ji-An, Xiong, Wilson, Mattar, Benna 2025, "Language Models Are Capable of Metacognitive Monitoring and Control of
  Their Internal Activations", arXiv 2505.13763: models can report and control only a low-dimensional part of
  their activations. [link](https://arxiv.org/abs/2505.13763)
- Wang, Zhao 2024, "Metacognitive Prompting Improves Understanding in Large Language Models", NAACL 2024, arXiv
  2308.05342: a prompt of staged self-evaluation; language-understanding tasks, not recall.
  [link](https://arxiv.org/abs/2308.05342)
- Wei et al. 2024 (SimpleQA, E3) describes its goal as testing whether models "know what they know".

**G7. Human memory effects found in models, and memory-inspired systems.** Read: ABSTRACT; Relation:
**background**.
- Janik 2023-2024, "Aspects of human memory and Large Language Models", arXiv 2311.03839: "surprising similarities
  with key characteristics of human memory", learned from text statistics, not built into the architecture.
  [link](https://arxiv.org/abs/2311.03839)
- Guo, Vosoughi 2024, "Serial Position Effects of Large Language Models", arXiv 2406.15981: primacy and recency
  biases across tasks and models. [link](https://arxiv.org/abs/2406.15981)
- Ji-An, Zhou, Benna, Mattar 2024, "Linking In-context Learning in Transformers to Human Episodic Memory", NeurIPS
  2024, arXiv 2405.14992: induction heads behave like the contextual maintenance and retrieval model of free
  recall. [link](https://arxiv.org/abs/2405.14992)
- Prashanth et al. 2024-2025, "Recite, Reconstruct, Recollect: Memorization in LMs as a Multifaceted Phenomenon",
  arXiv 2406.17746: memorised sequences split into recitation (highly duplicated), reconstruction (predictable)
  and recollection (neither). [link](https://arxiv.org/abs/2406.17746)
- Fountas et al. 2025, "Human-inspired Episodic Memory for Infinite Context LLMs" (EM-LLM), ICLR 2025, arXiv
  2407.09450; Jiménez Gutiérrez et al. 2024, "HippoRAG: Neurobiologically Inspired Long-Term Memory for Large
  Language Models", NeurIPS 2024, arXiv 2405.14831 (hippocampal indexing theory; up to 20% better multi-hop
  retrieval). Both are retrieval over outside text. [EM-LLM](https://arxiv.org/abs/2407.09450),
  [HippoRAG](https://arxiv.org/abs/2405.14831)
- Yasunaga et al. 2024, "Large Language Models as Analogical Reasoners", ICLR 2024, arXiv 2310.01714: the model
  first recalls its own relevant examples, framed as how "humans draw from relevant past experiences"; math and
  code, not facts. [link](https://arxiv.org/abs/2310.01714)
- Myrzakhan, Bsharat, Shen 2024, "Open-LLM-Leaderboard: From Multi-choice to Open-style Questions", arXiv
  2406.07545: multiple choice has selection bias and lucky guesses; a caution for any recognition score.
  [link](https://arxiv.org/abs/2406.07545)

---

# Corrections to the earlier notes (re-checked in this session)

| Earlier note said | What the source shows (as fetched) |
|---|---|
| Li et al. 2024: consistency fine-tuning "improved generation by 16%" | 16% is the average over six tasks (abstract; Section 6.3 says 14%). On closed-book QA the generator moved 0.663 to 0.675 exact match and stayed below plain self-training (0.684) (Table 5). So it is weak evidence that training turns factual recognition into recall. |
| Calderon et al.: numbers marked unchecked | Confirmed: encoding 99.5 vs 94.5 and recall 84.6 vs 63.3 for Gemini-3-Pro (Fig. 5); 26-34% of facts not recalled directly (11-12% with thinking); thinking recovers 40-65%. The paper gives both "26-34%" (Section 5.1) and "25-33%" (introduction). 13 models; the only open family is Gemma3; no Qwen. |
| Gekhman et al. 2026: "Preferring clean traces gives +12.2%" | True as a number (27.9 to 31.3 on SimpleQA-Verified), but it is an oracle simulation over several samples, not a deployed method (Section 5.4). |
| Inside-Out: one note says 7.2% of questions, the other 9% | The abstract page states neither; it says some answers are never generated in 1,000 samples though known internally. The two notes still disagree; the full text must be opened. |
| Hart 1965's procedure "from summaries" | Still from a summary (Mazancieux et al. 2020); only Hart's citation record was fetched. |
| Idea "TOT partial knowledge: first letter" and "first-token bottleneck" listed as open gaps | Sok et al. 2026 (arXiv 2610.23400) now tests the first-token cue on 16 models. No longer a gap. |
| Idea "Part-list cuing: humans recall the rest worse" | Confirmed as a medium-sized effect (Pepe et al. 2023, 109 samples), but it reverses to a benefit when the memory is hard to reach (Lehmer & Bäuml 2018). |
| Kandpal et al.: scale needed | The body says about 10^18 parameters (Section 4.2); the introduction says "one quadrillion" (as the fetch reported). Quote the section, not a round number from memory. |

---

# Ten papers we must read in full

1. **Sok et al. 2026, arXiv 2610.23400** — the closest prior work to our propose step; read Sections 3, 5.4, 6 and
   Appendix H line by line; our paper must cite it and beat its gold-free selectors.
2. **Calderon et al. 2026, arXiv 2602.14080** — the encode / recall / recognise framework and the popularity
   numbers; the second half (appendices) was not read here.
3. **Yang et al. 2026, arXiv 2605.07153** — the training route (RL) with pass@k analysis; the number a reviewer
   will put next to ours.
4. **Gekhman et al. 2026, arXiv 2603.09906** — thinking as a recall aid on Qwen3-32B, our model.
5. **Davidson et al. 2026, arXiv 2605.27564** — verification learned before generation; the best explanation of
   why the tail is recognised but not recalled; its second half was not read here.
6. **Li et al. 2024, arXiv 2310.01846** — generator-validator consistency; the training twin of our idea and its
   small QA effect.
7. **Mallen et al. 2023, arXiv 2212.10511** and **Soudani et al. 2024, arXiv 2403.01432** (read as one item) — the
   retrieval position and the RAG vs fine-tuning numbers, with the per-popularity figures that this session could
   not read.
8. **Gekhman et al. 2024, arXiv 2405.05904** — what fine-tuning does to weakly known facts; the SliCK categories.
9. **Watkins & Gardiner 1979** (JVLVB 18:687-704) with **Jacoby & Hollingshead 1990** (JML 29:433-454) — the
   generate-recognise theory in its own words, with its criticisms; needed before we cite it as precedent. Library
   access required.
10. **Tulving & Thomson 1973** (Psychological Review 80:352-373) with **Schwartz & Metcalfe 2011** (Memory &
    Cognition 39:737-749) — encoding specificity, recognition failure of recallable words, and the standard
    tip-of-the-tongue review. Library access required.

Next in line: Kahana 2019 (the search models), Cleary 2006 (recognition without recall in people), Abrams, White &
Eitel 2003 (first letter vs first syllable), Yu et al. 2023 (GenRead), Badhe et al. 2026 (the survey to place
ourselves in).

# Threats to our novelty

1. **Forcing the first answer token is published (Sok et al., October 2026)**, with the tip-of-the-tongue framing,
   16 models, 7 languages, a wrong-start control and a gold-free search. What they do not have: the model's own
   top-k tokens as the candidate set, a recognition (multiple-choice) selector, long-tail facts, list answers. They
   state that gold-free selection "will need evidence from outside the model". Our claim has to be narrowed to the
   selector and the tail, and their selectors must be in our table.
2. **"Recall, not storage, is the bottleneck" is published three times in 2026** (Calderon; Gekhman; Yang), each
   with a remedy (thinking; thinking; RL). The framing alone is not a contribution.
3. **The human-memory framing is taken**: recall vs recognition (Calderon; Davidson, who cites Anderson & Bower
   1972), tip of the tongue (Sok; Calderon), feeling of knowing (Calderon), spreading activation (Gekhman). What I
   did not find is generate-recognise used as the design of a method; this is one search and several known papers,
   not proof of absence.
4. **Training versions of "generate what you can validate" exist** (Li et al. 2024; Lee & Liang 2026; Akyürek et
   al. 2024; Zhang et al. 2024; Tian et al. 2023). A reviewer can say "just distil it". Our answer needs either a
   comparison or the cost argument plus Gekhman 2024 / Ghosal 2024 / Kaplan 2026 on the harm of tail fine-tuning.
5. **Parametric-only "generate first" methods exist** (GenRead, RECITE, self-prompting). They generate context,
   not candidate answers, and have no recognition step, but they are the obvious frozen-model baselines.
6. **Sampling plus selection is the generic alternative.** Yang et al. report that majority voting over 32 samples
   gives only marginal gains; Sok et al. report self-consistency at 51.6 vs greedy 50.0. These help us (voting
   is weak), but a reviewer will ask for sampling with the same recognition selector.
7. **Retrieval remains the default answer for the tail** in the survey literature (Badhe et al. 2026; Asai et al.
   2024). Without at least one retrieval number or a clear scope statement, the paper invites "why not RAG".

# Ideas this literature suggests (my inference, not a decision)

Each is stated for any fact (subject, relation, answer); where an idea holds only for list answers it says so.

1. **Report against the gold-cue upper bound.** For every question, also run the gold first-token cue (Sok's
   diagnostic). Then our gain can be given as "share of the cue-recoverable errors recovered without the gold
   answer". It turns their paper from a threat into our yardstick.
2. **Report the candidate ceiling.** Share of questions whose gold first token is among the model's top-k first
   tokens (their "IN" share was 41-43% of errors at top-p). It separates "not proposed" from "proposed but not
   chosen", which is exactly the two stages of generate-recognise.
3. **Selector head-to-head.** Same candidates, five selectors: total log-probability, continuation
   log-probability, entropy (the three in Sok's Appendix H), P(True), and multiple-choice recognition. Sok found
   the model prefers its own wrong start under likelihood (correct start more confident in only 39.9% of cases);
   the paper's claim would be that recognition does not share this bias. If it does share it, we learn that too.
4. **Count the two "criticism" cells.** (a) Recalled but not recognised (recognition failure of recallable
   answers); (b) greedy right, selection changes it to wrong (Guynn & McDaniel's direct access; our "lost"
   count). Both are already implied by our rescued/lost tables; naming them ties the tables to the theory.
5. **Fluency bypass.** Jacoby & Hollingshead: fluent items skip the recognition check. Model version: skip the
   candidate step when first-token entropy is low (Sok: AUROC 0.6-0.85 for correctness). It would cut cost and
   protect answers that are already right. General for any fact.
6. **Two-token starts.** People need the first syllable, not the first letter (Abrams et al. 2003). If a single
   first token is a short piece for some answers (non-Latin scripts in Sok's data gained least), propose over the
   first two tokens for those. Sok found the first token carries most of the gain in English, so this is a small
   extension, to be tried only if the ceiling in idea 2 is low.
7. **Control for cue familiarity in recognition.** Feeling of knowing in people follows the cue, not the answer
   (Reder & Ritter; Metcalfe et al.). The paper should show that recognition of the chosen candidate is not just
   familiarity with the question or with a plausible-looking option: the options-only control and the guesser
   rates we already have are the right tools; say so with this literature.
8. **Distil afterwards (the training twin).** Use the frozen method's chosen answers as labels and fine-tune
   (LoRA) the model on them; compare with Yang's RL on the same facts. This answers "why not fine-tune" with a
   result, not an argument. Cost is a training run; Li et al.'s one-point QA gain says the effect may be small.
9. **Recognition as the retrieval trigger.** Adaptive retrieval needs a signal for "the model cannot answer this
   itself". "No candidate is recognised" is such a signal. One paragraph in the discussion would turn "why not
   retrieval" into "this tells retrieval when it is needed".
10. **A second, single-answer testbed.** PopQA (Mallen) or EntityQuestions (used by Gekhman and Yang) with
    popularity bins would show the method is not tied to author lists, and would allow direct comparison with
    Yang's and Sok's numbers. Part-set cueing and output interference (F8) are properties of list answers only and
    should stay a note on the testbed.
11. **Explain the tail by the two thresholds.** Davidson et al.: with more exposures, verification crosses its
    threshold before generation. Citation bins are an exposure axis: the recognised-not-recalled set should be
    largest in the middle bins. (The earlier notes say Zhong et al. saw the gap peak at 65-256 citations; that
    fits.) This gives the paper a mechanism sentence that is general.

# Searches run

**Web searches that ran (18):**
1. long-tail knowledge large language models survey retrieval versus parametric 2025
2. "generate-recognize" OR "generate-recognise" theory of recall language model candidates then recognition LLM
3. tip-of-the-tongue large language models first letter cue recall experiment arXiv
4. self-distillation fine-tune language model on own verified answers turn recognition into generation factual
   recall consistency training 2025
5. knowledge editing long-tail entities failure low popularity ROME MEMIT performance drop arXiv
6. pretraining hierarchical memories separating long-tail and common knowledge language model 2025 arXiv
7. Watkins Gardiner 1979 "An appreciation of generate-recognize theory of recall"
8. Jacoby Hollingshead 1990 "Toward a generate/recognize model of performance on direct and indirect tests of
   memory"
9. Tulving Thomson 1973 "Encoding specificity and retrieval processes in episodic memory" recognition failure of
   recallable words generation-recognition theory
10. Abrams White Eitel 2003 "Isolating phonological components that increase tip-of-the-tongue resolution"
11. Brennen Baguley Bright Bruce 1990 "Resolving semantically induced tip-of-the-tongue states for proper nouns"
12. Schwartz Metcalfe 2011 "Tip-of-the-tongue (TOT) states: retrieval, behavior, and experience"
13. Cleary 2006 "Relating familiarity-based recognition and the tip-of-the-tongue phenomenon" recognition without
    cued recall
14. part-list cuing meta-analysis review Slamecka 1968 detrimental effect
15. feeling-of-knowing accuracy gamma correlation recognition Hart 1965 review
16. Kahana 2020 "Computational models of memory search" Annual Review of Psychology
17. word frequency paradox recall recognition low-frequency words better recognized worse recalled review
18. Nilsson Gardiner 1993 "Identifying exceptions in a database of recognition failure studies"

**Searches that were refused (the shared budget was used up); these topics rest only on papers I already knew:**
- "feeling of knowing" in language models, metacognition before answering
- recognition vs recall gap in language models, multiple choice vs open questions on the same facts
- human memory effects (testing effect, retrieval-induced forgetting, part-list cueing) tested in language models
- memory-inspired prompting, self-cueing, spreading-activation prompts for closed-book recall
- whether larger or reasoning models close the long-tail gap (2026 evidence)
- test-time training for closed-book QA without retrieval
- papers arguing against retrieval or for parametric-only recall
- how many exposures a fact needs (beyond the papers in B13)
- TREC tip-of-the-tongue track overviews

**Direct fetches:** about 115 page fetches (arXiv abstract and HTML pages, ar5iv, PMC, Europe PMC records, two
publisher or lab PDFs read with a PDF reader, one Wikipedia page) and about 60 record lookups in public indexes
(OpenAlex and Europe PMC by DOI or exact title, started before the search limit was reported; after it, Europe
PMC and Crossref by DOI only).

**Looked for and not found, or not reachable:**
- A language-model paper that uses generate-recognise theory by name as the design of a method: not found (one
  search).
- A paper that trains a model on its own multiple-choice-recognised long-tail answers and reports recall by
  popularity: not found.
- Retrieval vs frozen-recall on the same rare facts and the same 2025-2026 model: not found.
- An editing paper on "strengthening" a weakly stored fact (as opposed to inserting or overwriting): not found;
  Pan et al. 2025 has only Known vs Unknown.
- Typical accuracy (gamma) of feeling-of-knowing judgments: no source with numbers was reachable (Nelson, Gerler &
  Narens 1984 is a scanned PDF without text).
- Springer pages (Memory & Cognition, Psychonomic Bulletin & Review) and PubMed pages refused the fetch; their
  abstracts were read from Europe PMC records instead. APA and Elsevier classics (Bahrick 1970, Anderson & Bower
  1972, Tulving & Thomson 1973, Watkins & Gardiner 1979, Jacoby & Hollingshead 1990, Hart 1965, Brown & McNeill
  1966, Collins & Loftus 1975) were confirmed as records only.
- Lise Abrams' American Scientist article on tip-of-the-tongue states: server error twice.

**Leads named inside fetched sources or search listings, NOT fetched; do not cite before checking:**
- Cappelletti et al. 2025 (prefilling a generic prefix improves first-token prediction in multiple-choice QA;
  named in Sok et al.).
- Lin et al. 2025 (pre-training augmentation for recall; named in Calderon et al.).
- Hanley & Cowell 1988 and Reason & Lucas 1984 (name retrieval cues; named in Brédart 2018).
- Gregg 1976 (early review of the word-frequency paradox; named in Popov & Reder).
- Kintsch 1970 (chapter in Norman (Ed.), *Models of Human Memory*; named in the earlier note).
- Tulving & Wiseman 1975 (Bulletin of the Psychonomic Society; the DOI I tried pointed to another paper).
- From search listings only: SD-Zero (arXiv 2604.12002), On-Policy Self-Distillation (arXiv 2601.18734), AKEW
  (arXiv 2402.18909), "The Curse of Popularity" (arXiv 2406.06032), "Harnessing the Unseen" (arXiv 2504.08202).
