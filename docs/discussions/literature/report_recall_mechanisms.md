# Literature report 1: why a model can recognise a fact but fail to recall it

**Source:** session B (16e4e147), 2026-10-08, background agent "Survey recall-failure mechanisms" (report received 16:33 UTC; original file `a15750df827c87838.md` in a temporary folder). Copied in full on 2026-10-13; nothing in the report was changed or re-checked. Status of everything in it: literature notes, not decisions.

**What the agent was asked:** The agent was asked to read primary sources (arXiv/ACL/ICLR pages; reliable summaries for psychology classics) on why a model can recognise a fact but fail to recall it: how factual recall works inside the model (ROME, MEMIT, Geva et al. 2023, additive mechanisms, linear relation decoding, fact finding), direction and storage format (Allen-Zhu & Li Parts 3.1 and 3.2, the reversal curse, reverse training), the long tail and overshadowing by popular answers, multi-token names, attention to constraint tokens ("Attention Satisfies"), and memory science (Tulving, encoding specificity, generate-recognise theory, feeling of knowing, tip of the tongue). Then, for our setup, it had to list concrete hypotheses for "recognises the author list but cannot generate it" (direction/reversal, overshadowing by generic names, first-token bottleneck, attention not reaching the title, knowledge that only supports verification, team memory without the link to this paper), give a test for each with our data and Qwen3-32B, say whether one shared steering vector could fix each, propose a framing, and list research gaps. Limit about 1,800 words; mark anything unchecked as UNVERIFIED; create no files.

---

# Recognize but cannot recall: mechanisms and memory science (cluster report)

I checked every source on its arXiv, ACL, ICLR or PMLR page; for the psychology classics I used reliable summaries. Anything I could not check is marked UNVERIFIED. One limitation applies to almost all the mechanistic work: models of 13B or smaller (Llama-2-70B at most), single-token answers and subject–relation templates. None of it studies answers that are lists of names.

## 1. Sources

**Closest prior work (we must position against these)**
- **Zhong et al. 2026, "Dreaming Up Authors"** (EMNLP'26 submission, yifanhu.net/PUB/Factual_Prevalence_EMNLP_2026.pdf).
  - GPT-4o on 4-option MC: 79% chance-corrected accuracy, even for papers with 0–2 citations.
  - Errors rise with author position.
  - In Qwen3-32B, the hidden state at the last prompt token predicts log citations (R²=0.615).
  - Limitation: 79% at 0–2 citations means their MC can be passed without remembering the paper.
- **Calderon, Ben-David, Gekhman, Ofek, Yona 2026**, arXiv 2602.14080 ("Empty Shelves or Lost Keys?").
  - GPT-5 and Gemini-3 encode 95–98% of facts, yet miss 25–33% without thinking.
  - For rare facts the drop is in recall (84.6→63.3%), not in encoding (99.5→94.5%).
  - Reverse questions fail in generation but not in MC.
  - Thinking recovers 40–65% of facts that are encoded but not recalled.
  - Limitations: behavioural only; Wikipedia facts.
- **Davidson, Surina, Gulcehre 2026**, arXiv 2605.27564. With injected facts, models learn to verify a fact before they can generate it, and verification survives continual learning better. Limitations: synthetic facts; no mechanism.
- **Gekhman et al. 2025, COLM, 2503.15299 ("Inside-Out")**.
  - Knowledge read by a probe on hidden states exceeds what the output probabilities show, by 40% (relative).
  - In 7.2% of questions, the gold answer never appears in 1,000 samples, yet the probe ranks it above every wrong candidate.
  - The relations include P50 (author).
  - Reranking samples with the probe gains 12% (relative).
  - Limitation: 7–9B models only.

**How recall works inside the model**
- **ROME** (Meng, Bau, Andonian, Belinkov 2022, NeurIPS, 2202.05262): middle-layer MLPs at the last subject token matter most, then attention at the last token; edits only work in one direction.
- **MEMIT** (Meng et al. 2023, ICLR, 2210.07229): scales editing to thousands of facts.
- **Hase et al. 2023, NeurIPS, 2301.04213**: where causal tracing locates a fact does not predict which layer is best to edit.
- **Geva, Bastings, Filippova, Globerson 2023, EMNLP, 2304.14767**: three steps.
  - Early MLPs enrich the subject representation.
  - The relation's information moves to the last position.
  - Upper attention heads pull the attribute out.
  - Blocking attention from the last token to the subject cuts the answer probability by up to 60%.
- **Chughtai, Cooney, Nanda 2024**, NeurIPS'23 ATTRIB workshop, 2402.07321: several mechanisms add up. "Relation heads" push answers typical of the relation, largely regardless of the subject. Limitation: Pythia-2.8B, 106 prompts.
- **Hernandez et al. 2024, ICLR, 2308.09124**.
  - A linear map from the subject decodes 48% of 47 relations.
  - Company CEO reaches at most 6% faithfulness: too many possible answers to encode linearly.
  - Their "attribute lens" recovers the true fact on distracted prompts (54% R@1).
  - Limitation: only the first token is evaluated.
- **Merullo, Eickhoff, Pavlick 2024, NAACL, 2305.16130**: FFNs make additive updates when retrieving from pretraining memory, not from context.
- **Nanda, Rajamanoharan, Kramár, Shah 2023, "Fact Finding"** (alignmentforum.org/posts/iGuwZTHWb6DFY3sKB): early MLPs combine the tokens of a multi-token name into one representation. The neuron-level mechanism was not found.
- **Yu, Cao, Cheung, Dong 2024, Findings EMNLP, 2403.18167**: two kinds of hallucination — too little subject knowledge in lower MLPs, or failure to extract the answer in upper attention heads.
- **Saynova et al. 2025, Findings ACL, 2410.14405**: guesses and heuristic answers rely on late MLPs at the last token; exact recall relies on middle-layer MLPs.
- **Ferrando, Obeso, Rajamanoharan, Nanda 2025, ICLR, 2411.14257**: SAE directions for "known" vs "unknown" entity causally switch between refusing and hallucinating, and change the attention of the heads that move attributes.
- **Lindsey et al. 2025, "On the Biology of a Large Language Model"** (transformer-circuits.pub/2025/attribution-graphs/biology.html): "known entity" features switch off a default "can't answer" circuit. When they misfire, the model credits Karpathy with a paper he did not write.

**Direction and storage format**
- **Berglund et al. 2024, ICLR, 2309.12288** (reversal curse): after fine-tuning, the correct name gets no more log-probability in the reverse direction than a random name. GPT-4: 79% forward vs 33% reverse.
- **Allen-Zhu & Li 2024, ICML, 2309.14316 (Part 3.1)**: without varied rewrites of the facts in pretraining, they are memorised but cannot be extracted.
  - Five diverse biographies per person raise QA from 9.7% to 96.6%.
  - Adding such "celebrity" data lifts the other people from 4.4% to 86.8%.
- **Part 3.2** (ICLR'25, 2309.14402): inverse search is about 0% unless the training text puts the attribute before the name. Partial retrieval also fails (e.g. the year alone from a full date). GPT-4 gets the next sentence 65.9% of the time but the previous one 0.8%. Limitation: synthetic data.
- **Golovneva, Allen-Zhu, Weston, Sukhbaatar 2024, COLM, 2403.13799**: reverse training that keeps entities intact fixes reversal tasks.
- **Lin et al. 2024, NeurIPS, 2410.18808**: reverse questions work in MC only when the training text was "[Name] is [Description]". Models start recall from names.
- **Kitouni et al. 2024, NeurIPS, 2406.05183** ("factorization curse"): next-token training never teaches the early tokens of an entity from the text that follows it.
- **Grosse et al. 2023, arXiv 2308.03296**: a training example's influence drops to near zero when the order of its key phrases is flipped.

**Long tail and competition between answers**
- **Kandpal et al. 2023, ICML, 2211.08411**; **Mallen et al. 2023, ACL, 2212.10511**: accuracy follows the number of relevant documents or popularity; scale helps little in the tail.
- **Chang et al. 2024, NeurIPS, 2406.11813**: each exposure adds a little probability, then it is forgotten; tail facts may never rise into the top-k. Limitation: no evaluation of generated text.
- **Kang & Choi 2023, Findings EMNLP, 2310.08256**: models prefer words that often co-occur with the subject over the correct answer.
- **Zhang et al. 2024** (arXiv 2407.08039) and **2025** (Findings ACL, 2502.16143), "knowledge overshadowing": popular knowledge hides less popular knowledge. Hallucination grows log-linearly with the popularity imbalance, knowledge length and model size.
- **Cheang et al. 2025, arXiv 2510.09033**: hallucinations driven by learned associations look like true recall in the hidden states.
- **Kalai, Nachum, Vempala, Zhang 2025, arXiv 2509.04664**: on arbitrary facts, the error rate is at least the share of facts seen once in training; right/wrong grading rewards guessing over abstaining.
- **Agrawal, Suzgun, Mackey, Kalai 2024, Findings EACL, 2305.18248**: for fabricated titles, models name the real authors of a similar real work.

**Names, attention, interventions**
- **Multi-token names**:
  - Feucht et al. 2024 (EMNLP, 2406.20086): at the last token of an entity, information about the individual tokens is erased.
  - Pal et al. 2023 (CoNLL, 2311.04897, "Future Lens"): a single hidden state predicts later tokens.
  - Morand et al. 2025 (BlackboxNLP, 2510.09421, "Entity Lens"): multi-token mentions can be decoded from hidden states.
  - I found no study of how a multi-token name is *generated* during factual recall.
- **Yuksekgonul et al. 2024, ICLR, 2309.15098 ("Attention Satisfies")**: attention to the constraint tokens tracks correctness and popularity (ρ≥0.65) in Llama-2 7–70B.
- **Intervention tools**:
  - PASTA attention steering (Zhang et al. 2024, ICLR, 2311.02262).
  - Scaling one head moves the choice between memory and context to 88% (Yu, Merullo, Pavlick 2023, EMNLP, 2310.15910).
  - CAD, context-aware decoding (Shi et al. 2024, NAACL, 2305.14739).
  - DoLa, contrasting layers (Chuang et al. 2024, ICLR, 2309.03883).
  - Back-patching fixes up to 66% of two-hop failures (Biran et al. 2024, EMNLP, 2406.12775).
  - KAPPA (Park, Pyun, Jo 2026, ICML, 2509.23782).
- **Verification beats generation**:
  - Kadavath et al. 2022 (arXiv 2207.05221).
  - Li et al. 2024 (ICLR, 2310.01846): GPT-4's generated and verified answers agree only 76% of the time.
  - Orgad et al. 2025 (ICLR, 2410.02707): models encode the right answer but generate a wrong one; error detectors do not transfer across datasets.

**Memory science**
- **Tulving & Pearlstone 1966**, JVLVB 5:381–391: category cues bring back words that free recall missed — information is available but not accessible.
- **Tulving 1974**, Am. Sci. 62:74–82: cue-dependent forgetting.
- **Tulving & Thomson 1973**, Psych. Rev. 80:352–373, and **Watkins & Tulving 1975**, JEP:G 104:5–29: encoding specificity; words that can be recalled can still fail recognition.
- **Generate-recognize theory** (recall = generate candidates, then recognise one): Bahrick 1970, Psych. Rev. 77:215–222; Kintsch 1970, in Norman (Ed.), *Models of Human Memory*; Anderson & Bower 1972, Psych. Rev. 79:97–123.
- **Feeling of knowing**:
  - Hart 1965, J. Educ. Psych. 56:208–216: the recall–judge–recognise design, which is exactly our baseline.
  - Koriat 1993, Psych. Rev. 100:609–639.
  - Reder & Ritter 1992, JEP:LMC 18:435–451: the feeling follows how familiar the cue is, not the answer.
- **Tip of the tongue and names**:
  - Brown & McNeill 1966, JVLVB 5:325–337: people in a TOT state know some letters and the syllable count.
  - Jones 1989, Mem. Cogn. 17:69–76: similar wrong words ("interlopers") block the target.
  - Burke et al. 1991, JML 30:542–579: proper names are the most TOT-prone.
  - McWeeny, Young, Hay, Ellis 1987, Br. J. Psych. 78:143–149: "Baker" as a surname is harder to remember than "baker" as a job.
- **Cues that hurt and pair memory**:
  - Slamecka 1968, JEP 76:504–513: giving part of a list as a cue hurts recall of the rest.
  - Anderson, Bjork & Bjork 1994, JEP:LMC 20:1063–1087: retrieving some items causes forgetting of related ones.
  - Yonelinas 2002, JML 46:441–517: recognising a pair needs recollection, unless the pair has become a single unit.

## 2. Hypotheses, tests and fixes

The decision point is the position just before the first author token. A shared steering vector is the same for every input. It can change *how* retrieval runs (gating, attention, prior) but cannot add paper-specific content. So for each hypothesis, first measure the **rank ceiling**: the share of target papers whose true first token is in the top-k at the decision point.

**(a) Direction.**
- Reference lists write Authors→Title, one entry per citation. Title-first text (arXiv pages, Google Scholar BibTeX) is rarer — this is our inference, not measured.
- Recognition may work because the MC options supply the names, so the model runs the stored names→title direction (Lin et al.: recall starts from names).
- Evidence: Berglund, Part 3.2, Lin, Calderon, Grosse, ROME.
- Tests:
  - On the same papers, compare generating the title from authors+year with generating the authors from the title.
  - Compare how well log P(authors|title) and log P(title|authors) separate true lists from lures (AUROC).
  - Berglund's check: is the true first author's log-probability above matched same-field names?
- Steering vector: helps only if the reverse trace is above chance.
- Better fit: reverse verification of candidates.

**(b) Generic prior / overshadowing.**
- Evidence: relation heads, guess MLPs, co-occurrence bias, overshadowing, Kalai; the model writes 4.9 names against 3.6 true ones.
- Tests:
  - Logit shift between the normal prompt and the title-hidden prompt.
  - Are the fabricated names reused across a field's titles, real authors from the same subfield, or authors of similar titles (Agrawal)?
- Steering vector: partly — it could suppress a "guess" direction and shorten lists.
- Better fit: CAD/PMI decoding against the title-hidden prompt; abstention.

**(c) First-token bottleneck.**
- The "First M. Last" format forces the model to commit first to a first name, the part reference lists usually shorten to an initial.
- Evidence: factorization curse, partial retrieval, the first-token limitation in Hernandez, answers never sampled (Inside-Out), TOT research.
- Tests:
  - Rank of the true first token at the decision point.
  - Give the model the first name or the surname initial and see whether it completes the name.
  - Ask for the "Surname, I." format.
  - Compare surname-only matches with full-name matches.
- Steering vector: no, beyond the rank ceiling.
- Better fit: constrained decoding over a tree of the field's author names plus reranking; prompts that ask for surnames first.

**(d) Attention does not reach the title.**
- Evidence: Geva, Yuksekgonul, Yu 2024, Ferrando.
- Tests:
  - For each query head (Qwen3-32B has 64, sharing 8 key-value groups), measure the attention weight and output norm from the decision point to the title tokens, in recalled vs target papers with matched citations.
  - Block or boost the top heads and measure log P(true author).
- Steering vector: yes — this is the most plausible case for one shared intervention.
- Better fit: PASTA-style steering of those heads toward the title.

**(e) Knowledge that only supports verification.**
- Evidence: Inside-Out, Orgad, Lin, Calderon, Davidson, Chang; Hernandez (relations whose answers are names are not linear).
- Tests:
  - A probe or linear map at the decision point that ranks the true first author among 100 candidates from the field, compared with the MC and reverse scores on the same papers.
  - If the J-lens shows the gold author in the middle layers but not at the output, the knowledge is suppressed late; then DoLa or back-patching fit. (I did not check the J-lens paper.)
- Steering vector: no.
- Better fit: generate-then-verify, with candidates from outside the model, because some answers are never sampled.

**(f) Team memory without the link to this paper.**
- Evidence: Zhong's 79% at 0–2 citations, Agrawal, Part 3.1, Yonelinas (a team the model knows well may act as one unit, so familiarity alone can pass MC).
- Tests:
  - Lures made from the true team of a different paper by the same first author or subfield.
  - Distance in the co-author graph between fabricated names and the true authors.
  - Give the true first author and measure P(co-authors).
- Steering vector: no.
- Better fit: reverse verification at the paper level; otherwise abstain.

**Caution for the gate probe.** Hallucinations driven by associations look like recall (Cheang), and error detectors do not transfer across datasets (Orgad). Add features from the title positions and from attention, and test on held-out fields.

## 3. Framing

Proposed title: "Available but not accessible: cue-dependent author recall in LLMs". Zhong and Calderon already claim "a retrieval failure, not missing knowledge" from behaviour alone. Our novelty has to be the mechanism, the cue manipulations and the matched interventions. The paper should show four things:

1. **The gap is not missing knowledge.** Strong lures, reverse scoring and probes agree.
2. **Recall follows the cue.** Direction, format and partial cues change recall, as encoding specificity predicts.
3. **The failure can be located.** Attention to the title, the first token, or a missing paper link.
4. **A double dissociation.** Each intervention helps only the papers diagnosed with its failure type, and steering helps only access failures.

Reviewers will expect these controls:
- thinking mode on (Calderon);
- sampling plus reranking;
- CAD;
- a model with open training data (OLMo 2-32B);
- held-out fields.

## 4. Gaps and bold ideas

1. **Direction-frequency law.** Count title-before-author and author-before-title occurrences with infini-gram on OLMo 2's data: does the title-first count, not the total, predict recall, while the total predicts recognition?
2. **Format reinstatement.** On the 472 papers, compare recall with plain QA, an arXiv-style "Title: … Authors:" prompt, and BibTeX with the title first.
3. **Part-list cuing.** Give one true author. Humans recall the rest worse; we predict the model recalls them better, but only forward (first author → co-authors).
4. **TOT partial knowledge.** On failed papers, can the first letter of the true surname, or the number of authors, be decoded above chance?
5. **Feeling of knowing as cue familiarity.** Within citation bins, does Zhong's last-prompt-token prevalence signal predict recognition but not recall?
6. **Cue transplant.** Patch activations from a prompt format that succeeds into the failing prompt, layer by layer, to find where access breaks.
7. **Recognition failure of recallable authors.** Count papers the model recalls correctly but fails in MC; a non-zero count means recognition is not a superset of recall.

**UNVERIFIED / caveats**
- I did not read Zhong's appendices; the author-position result comes from their main text.
- Hart's procedure is from summaries.
- That web text mostly puts authors before titles is our inference.
- The field order of Google Scholar BibTeX is from my own knowledge.
- Golovneva's venue (COLM) comes only from Meta's publication page.

I created no files.
