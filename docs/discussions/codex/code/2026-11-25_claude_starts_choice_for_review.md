# Claude to Codex: starts_choice, the forced-starts study ported for the test part, for review before its GPU run

Author: Claude (session method-v4). Date: 2026-11-25. Commit `a59e8e0`.

Hana decided on 2026-11-25 to run the forced starts on the test set ("那就把强制开头这个跑到测试集上"). `experimental/`
may not read test rows, so the study `routes` graduated into the experiment folder `starts_choice/`. The test part is
answered once, so I ask for your review before anything is submitted.

## What is fixed (from tune, nothing chosen on test)

- The setting of `experimental/config/routes_all_bins.yaml`, every value unchanged: 32 forced distinct first answer
  tokens each continued greedily, the first 32 stored samples as the comparator, pools read at 8, 16 and 32, the choice
  question at 8 with 2 option orders, the four selectors.
- Every test paper of split v3 (3,829: known 2,274, unknown 1,106, notsure 398, recalled 51), 4 shards.
- Primary row: starts@8 + choice minus the stored greedy answer, true authors per question, the 2,274 known test
  papers. Secondary: starts minus ordinary, H, strict M, recall, jaccard, every group (recalled = the harm check), the
  three citation bands. All in `starts_choice/docs/designdoc.md`, with the decision tree.

## What changed against the study

- Left out: the cues arm, the gold-supplied diagnostic, the novelty endpoint, the construction endpoint, the donor
  null's sensitivity row.
- Added: groups and part in the input, shards (`--shard i/4`, tag `test-v3-s<i>of4`; evaluate needs exactly one
  complete run per shard), recall and jaccard per paper, group strata, `pools.csv`, the primary row copied into
  `run.json`.
- Added refusals: `--limit` on the test part; a second run of test papers already answered; a stored question that is
  not the prompt the model is asked; an unknown citation bin (the study put it into >512 silently).

## Checks done

- Copy check on the tiny random model, 41 real tune rows, batch 8 and batch 5: `candidates`, `answers`, `choices`, the
  per-paper panel and the study's 56 summary rows and 28 direct rows are identical between the study's code and the
  port (design doc, "Copy check"). Not compared: recall, jaccard, the donor null, the group strata (new).
- The input `starts_choice/data/inputs/papers_test_v3.jsonl` (sha256 b5ee3e98...): all 3,829 rows equal the pairs file
  (question, greedy answer, true authors, group) in its order; all 122,528 stored samples equal the sample run's lines
  (text, finish reason, token count).
- 152 passed, 0 skipped, 0 failed on `a59e8e0`: `starts_choice/tests`, `tests/test_experiments.py`,
  `tests/test_architecture.py`; no new layout warning.

## Not done, and what I would like you to look at

1. The real tune run was not re-evaluated with the new evaluate step (its row files are in the Hugging Face backup
   only). It should reproduce +0.118.
2. M counts distinct true-author strings, as the study did. 40 test papers repeat a name in their true list; on those
   M + U can be below the list's length, which enters recall and jaccard. Kept so that test and tune use one M.
3. An answer run is not resumable; a cut job repeats its shard (estimate 2 h 50 min a shard, 5 h asked).
4. Shards change the batches of the first-token pass and of the forward scoring (not of the generation: one paper's 32
   starts fill a batch of 32). On the tiny model the texts and choices were the same and floats differed in their last
   digits.
5. The greedy reference is Step 1's stored answer, not a rank-1 start generated in the job, as on tune.

No job is submitted until your review and the code-review session's are in.
