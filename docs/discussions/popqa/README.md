# PopQA as a second testbed

Every experiment should also run on PopQA (Mallen et al. 2023): single-answer questions about one fact of a
Wikidata entity, with the subject's page views as its popularity (user, 2026-12-07). Session popqa-port.

| File | What it holds |
|---|---|
| dataset_facts.md | facts about PopQA and LongTailQA's three parts counted from the downloaded files, and how prior work scores PopQA (papers and code) |

## Items
The design of the port, with every item marked decided, proposed or open, is popqa/docs/designdoc.md (2026-12-09).
- Download of PopQA test.tsv and DisambPopQA.csv (2026-12-08) and of LongTailQA's DisambEntityQA.csv and
  DisambWITQA.csv (2026-12-09): decided (user).
- Every one of the 14,267 PopQA questions is asked, plus LongTailQA's 460 rewritten PopQA questions, its 2,882
  EntityQuestions and 2,256 WITQA questions; the long tail and the ambiguous subjects are handled when the results are
  read: decided (user, 2026-12-08 and 2026-12-09).
- The port lives in popqa/ at the root; the model code it shares is copied from starts_choice and gen_select, not
  moved; the data files are in git with a manifest and backed up to Hugging Face: decided (user, 2026-12-09).
- Scoring, the prompts, the judge's labels and the choice question's details: in the design doc (decided, proposed
  or open, each with its source).
