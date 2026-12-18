# Five datasets on Qwen3-32B: greedy, forced starts and per-item recognition (Claude, 2026-12-18)

Written by Claude Code session 84c51deb-de39-41ed-a9af-ffb55ab03500 (named paper-tools by the coordinator; method-v4
worktree) at Hana's request relayed by Codex on 2026-12-18: research only, no code, no run, no GPU. It answers how the
next round should run the selection method on Paper Author, PopQA, TriviaQA, QAMPARI and EntityQuestions with
Qwen3-32B: data, prompts, one interface, extraction, duplicates, empty answers, stored scores, reuse and acceptance.
Read first: Codex's [selection implementation plan](2026-12-18_codex_selection_implementation_plan.md) (800b620c) and
the public Codex discussion of 2026-12-18 12:29-12:49 UTC (dataset choice; the greedy baseline question). Labels:
Fact (source given), Inferred, Proposed (not decided).

## 1. Key conclusions

1. Every dataset needs its own independent greedy run, stored with token log-probabilities, with the same prompt and
   decoding as the forced starts. Fact (Codex, 12:39 UTC): on Paper Author the Qwen3-32B baseline differs from forced
   path 0 in 4,109 of 9,108 papers (45.11%), and the other six models use path 0 as their baseline. A method that
   "protects greedy" needs one well-defined greedy per question.
2. Multi-answer length is the main design risk. QAMPARI questions have at least 5 answers, mean 13.2, median 7
   (Fact, arXiv 2205.12665 v4, Table 2, dev+test). A 96-token limit (Paper Author, PopQA) will cut many QAMPARI lists.
3. Official scoring differs per dataset and must be reproduced, not replaced: TriviaQA exact match and F1 over
   normalized aliases; QAMPARI per-question precision, recall and F1 with Wikidata aliases; EntityQuestions has no
   generation scorer in its repository, so we must state ours.
4. Use the public evaluation parts: TriviaQA unfiltered validation (11,313), QAMPARI dev and test (1,000 + 1,000),
   EntityQuestions test (22,075). Test answers of TriviaQA are scored on CodaLab, not public in the official release.
5. Licenses allow research use: TriviaQA Apache-2.0 for code and data per its README (the Hugging Face card says
   "unknown"; the questions are not owned by the University of Washington); QAMPARI CC0-1.0; EntityQuestions MIT.

## 2. Datasets (Fact unless marked)

| Dataset | Part to use | Size | Answers | Official scoring | License | Source |
|---|---|---|---|---|---|---|
| Paper Author | all papers | 9,108 | author list | project panel, L1-L4 | ours | repo |
| PopQA | test.tsv | 14,267 | one, with aliases | Mallen et al. substring rule | not checked here | repo inputs |
| TriviaQA | unfiltered.nocontext validation | 11,313 | one, with aliases (`aliases`, `normalized_aliases`; official script reads `NormalizedAliases` and `HumanAnswers`) | EM and token F1, max over aliases, after lowercasing, removing punctuation, articles a/an/the, extra spaces | Apache-2.0 (README) | github.com/mandarjoshi90/triviaqa, HF mandarjoshi/trivia_qa |
| QAMPARI | dev 1,000 and test 1,000 | 2,000 | at least 5 entities, each with Wikidata aliases; ExtendedSet adds answers for 200 test questions | precision, recall, F1 per question with aliases; %F1>=0.5 and %Recall>=0.8 | CC0-1.0 | github.com/samsam3232/qampari, arXiv 2205.12665 |
| EntityQuestions | test, all relation files `dataset/test/P*.test.json` | 22,075 (secondary source; the README does not state totals) | one, aliases not stated in README | none for generation (README evaluates retrieval accuracy@k) | MIT | github.com/princeton-nlp/EntityQuestions; 24 Wikidata relations (EMNLP 2021) |

Not verified: the exact field names inside QAMPARI's zip and EntityQuestions' JSON; the code step that copies them into
data/inputs/ must print and test them before anything else (Proposed).

Overlap (Proposed check): our repo's DisambEntityQA.csv and DisambWITQA.csv are disambiguated LongTailQA subsets
(Codex, 12:39 UTC), not the original EntityQuestions. The new EntityQuestions questions must be checked against them
and against PopQA (subject + relation) so no question is counted twice across datasets.

## 3. One interface (Proposed)

One record per question, the same for all five:

| Field | Meaning |
|---|---|
| qid | dataset prefix + original id (`tqa:`, `qmp:`, `eq:P19:`, `popqa:`, paper_id) |
| question | the question text as asked |
| answer_kind | `single` (PopQA, TriviaQA, EntityQuestions) or `set` (Paper Author, QAMPARI) |
| gold | list of gold items; each item a list of accepted strings (aliases) |
| meta | relation, subject popularity or citation bin where the dataset has it |

The three steps then run on every dataset unchanged, as today on PopQA:
1. greedy: one independent greedy answer per question, the prompt below, log-probabilities of every token stored;
2. answer (forced starts): 32 most likely distinct first tokens, each continued greedily, forward scores stored;
3. recognize A: one Yes/No question per (question, candidate item), l_yes, l_no, score, label mass and prompt_sha256
   stored, as in the existing binary rows.
Judge, merge and select stay per dataset kind: `single` uses the PopQA path (one answer per text), `set` the Paper
Author path (a list of items per text).

## 4. Prompts (Proposed; examples must be outside each dataset)

Generation, single answer (PopQA's combined outside prompt, unchanged form):
```
system: You are a knowledgeable assistant. Answer factually and concisely. Return the answer only, with no additional text.
user:   Return the answer only, with no additional text.

        Q: Who is the author of Moby-Dick? A: Herman Melville
        ... (16 outside examples)
        Q: Which American-born Sinclair won the Nobel Prize for Literature in 1930? A:
```
TriviaQA keeps the same form but its own 8-16 outside examples of trivia style; EntityQuestions reuses PopQA's
examples where its relation matches (place of birth, author, occupation) and adds examples for its other relations.

Generation, answer set (QAMPARI; Paper Author keeps its own author prompt):
```
system: You are a knowledgeable assistant. Answer factually. When a question has several answers, return all of them
        as a semicolon separated list, with no additional text.
user:   Q: Which countries border Bolivia? A: Argentina; Brazil; Chile; Paraguay; Peru
        Q: Which films were directed by Ridley Scott? A: Alien; Blade Runner; Gladiator; ...
        Q: Which novels were written by Kazuo Ishiguro? A:
```
Recognition A, single answer: the existing popqa recognize_binary_v1.txt ("Decide whether the candidate is a correct
answer to the question. More than one answer may be valid. Judge the given candidate independently. Write only Yes or
No."), with its four examples. Set answers use the same text with "is one of the correct answers" and examples whose
question has several answers. Every example list is checked in code against the dataset (no gold answer shown).

## 5. Length limit for set answers (Proposed)

- Measure first: on 50 QAMPARI dev questions, greedy with 512 tokens; record the tokens used by the full list and the
  share that ends by itself. Then fix max_new_tokens per dataset from that measurement and keep it fixed for greedy and
  forced starts alike (the same limit on both sides, or greedy is unfairly shorter or longer).
- A cut answer loses its last item (the project's rule); report the share of cut answers per dataset.
- Report recall both over all gold items and capped at the number of items the model wrote, so a list longer than
  the limit allows is visible.
- Forced starts on sets: the forced first token changes only the first item; the rest of the list follows greedily.
  Inferred: most new items appear at the first position, so a set rule should pair items, as Paper Author does.

## 6. Extraction, duplicates, empty answers (Proposed)

- Items: split on ";" (and newline), strip, drop a leading "A:"; keep the written string. Judge non-answers with the
  existing rules and subagent passes (PopQA path) before pools are built; the forced-start pool of Paper Author was
  judged by Claude, PopQA by rules plus two subagent passes.
- Duplicates: one item per exact string within an answer; across forced paths count the paths holding the string
  (frequency). Spellings are not merged; aliases are used only by scoring.
- Empty answer ("unknown", refusal, nothing): a valid output with no items. For single answers it scores 0; for sets it
  adds no H. Greedy empty answers are kept as such and can be replaced only by the rule, never by default.
- Echoed questions: the ECHO limit found on PopQA (an answer to another question accepted after "A:") stays a known
  limit; the new datasets get the same rules so models and datasets stay comparable.

## 7. Stored scores and reuse (Proposed)

- Every A row keeps question id, candidate text, prompt_sha256, l_yes, l_no, score, label mass, top tokens, model
  revision and chat template sha (as the binary rows do now). Greedy and forced rows keep token log-probabilities.
- Reuse a score only when qid, candidate text and prompt_sha256 match and the model revision, chat template and label
  ids match; record the run each score came from. Fact (Claude, 2026-12-18_claude_gen_reuse.md): identical prompts in
  two runs give identical scores for 36.1% of pairs, but the replacement decision flips for 2.44% of eligible pairs.
- Never reuse across datasets or prompts; the existing PopQA rows can be reused for PopQA only.

## 8. Acceptance checklist before full runs (Proposed)

1. Input copies in data/inputs/ with manifest sha256; counts equal Section 2; field names printed and tested.
2. No outside example equals a dataset question or a gold answer (test).
3. Greedy smoke (5 questions per dataset): text, token logps, finish reason; greedy equals forced path 0 on the same
   question at least for the first token (expected; record the full-text agreement rate).
4. Length: cut-answer share per dataset after the 50-question measurement.
5. Scorer replay: our score of the gold strings themselves is 100%; for TriviaQA our EM/F1 equals the official
   script's on the smoke answers.
6. Recognize smoke: label mass near 1, every option scored once, pool equals merge options (as for PopQA).
7. Same commit for smoke and full run; Claude and Codex review every smoke (standing rule).

## 9. Risks

- QAMPARI is small (2,000) and its answer sets are partial; its official F1 can punish correct answers missing from
  the gold set (the ExtendedSet exists for this reason). Report recall and precision, not F1 alone.
- TriviaQA questions are often answered well by greedy (Inferred from public results); a method that protects greedy
  will show small gains there, which is informative, not a failure.
- EntityQuestions repeats the PopQA template style and relations; it tests long-tail transfer but not question
  variety. Check overlap with PopQA.
- Single-answer scoring by substring (PopQA) and by EM (TriviaQA) disagree on partial answers; report both on TriviaQA.
- Greedy versus forced path 0 can differ (45% on Paper Author); the independent greedy run is the baseline, path 0 is a
  candidate like any other.
- A name for the method (Proposed, the user's choice): "Recognition-Vetted Revision" (start from greedy, revise only
  when generation and recognition both support the change).

Sources: [TriviaQA repository](https://github.com/mandarjoshi90/triviaqa),
[TriviaQA evaluation script](https://github.com/mandarjoshi90/triviaqa/blob/master/evaluation/triviaqa_evaluation.py),
[TriviaQA dataset card](https://huggingface.co/datasets/mandarjoshi/trivia_qa),
[QAMPARI repository](https://github.com/samsam3232/qampari), [QAMPARI paper](https://arxiv.org/abs/2205.12665),
[EntityQuestions repository](https://github.com/princeton-nlp/EntityQuestions),
[EntityQuestions paper](https://aclanthology.org/2021.emnlp-main.496), [split sizes, secondary](https://arxiv.org/pdf/2408.02795).
