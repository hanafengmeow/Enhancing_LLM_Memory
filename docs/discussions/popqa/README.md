# PopQA as a second testbed

Every experiment should also run on PopQA (Mallen et al. 2023): single-answer questions about one fact of a
Wikidata entity, with the subject's page views as its popularity (user, 2026-12-07). Session popqa-port.

| File | What it holds |
|---|---|
| dataset_facts.md | facts about PopQA and LongTailQA's DisambPopQA counted from the downloaded files, and how prior work scores PopQA |

## Items
- Download of PopQA test.tsv and DisambPopQA.csv: decided (user, 2026-12-08).
- Every one of the 14,267 questions is asked; the long tail, the ambiguous subjects and the guessable relations are
  handled when the results are read: decided (user, 2026-12-08).
- DisambPopQA's rewritten questions asked in addition to the originals, never instead: proposed (popqa-port,
  2026-12-08).
- Scoring: the common rule (any answer string inside the reply, case-insensitive) as the main number and a stricter
  one beside it; the questions asked as given, one turn, thinking off, with an instruction to answer briefly:
  proposed (popqa-port, 2026-12-08).
- Where the port lives (a new folder popqa/ first, shared code moved into core when a second experiment uses it):
  proposed (popqa-port, 2026-12-07).
