# selector_v3b

Feature engineering for the learned answer selector (V3-B). The assignment is the section "Claude: V3-B feature
engineering" of `docs/discussions/codex/design/2026-12-18_selector_v3_inputs.md` (main 11a9af94); the roadmap is
`2026-12-18_codex_selector_roadmap.md` in the same folder. Branch `codex/selector-v3b`; Codex reviews it before V3-C.

## Question

With the V2 reference frozen (its pairs, its matching, its objective, its split and its edit budget), which signals
that exist at inference time, which votes of the comparative recognition (B) and which historical rule decisions are
worth giving to the selector as features, and do they reach the estimator exactly as computed?

This phase builds and tests the feature code on CPU fixtures only. It fits no model on real data, scores no target,
reads no test paper, and writes nothing outside its own four folders.

## Stages

| Stage | What | Code |
|---|---|---|
| contract | the `selector_v3_1` key, items and pairs, forbidden feature names, counted joins and filters | `contract.py` |
| adapter | a V2 input bundle row to an item; the split decides the part; labels and citation stay outside | `adapter.py` |
| sources | the settings, the pinned inventories, complete and unavailable recognition cells | `sources.py` |
| interface with A | A's export at two pinned commits (items, candidate records, pair records, shared bundle rows), read through git, adapted field by field; what A does not export is named in the report and stays None | `interface/` |
| B0 | the V2 reference pinned: pair membership and 22 base + 19 path + 17 span columns, the controls freq_a (22), freq_a_path (41), freq_a_path_span (58); the V2 source run read-only for parity; the feature ledger and the guard at fit and predict | `reference/` |
| B1 | 94 new inference-time columns in 13 groups, read from the item's own K only, NaN where the input holds no value | `signals.py` |
| B2 | the B windows audited against pool, schedule and parser; the vote table as the existing parser scores it, alternates apart; 30 pair columns in 6 groups (two flags a side tell measured, abstained and no valid reply apart), NaN for a cell without a complete B run; the same rows with and without votes; PopQA schema and coverage only | `votes/` |
| B3 | the historical rules as 0/1 pair indicators (33 with the current settings, 7 groups), not policy outputs; the four cut-off columns are controls only and never fitted; add and delete in their own tables | `rules/` |
| check | the ledger of all stages on a small sample of real rows, counts only | `smoke.py` |
| B2 on real pairs | A's exported view of a cell joined with the cell's complete B run; every stage on the same pairs with and without votes, counts only | `b2_check.py` |
| PopQA transfer | one question text of the stored PopQA runs as an item of the task popqa, part transfer, for the frozen columns; never fitted on | `interface/popqa_items.py` |

Columns of one row: the 58 of V2, the 94 of B1, the 30 of B2 and the 33 of B3 have distinct names
(`contract.check_feature_names`). The V2 reference and B1 return the pair keys of their rows; B2 and B3 take one
item's pairs and return rows in that order; `votes.features.paired_views` and the small-sample check compare the
ordered keys before two stages are put side by side.

### The interface with V3-A

Both branches name their schema `selector_v3_1` and share the eight-field key; the other fields differ. B adapts A's
export explicitly (`interface/a_records.py`, the mapping table is its docstring): `schema_version` to `schema`, one
`prompt_sha256` and one `source_sha256` to `prompt_hashes` and `source_hashes` under the key `a_export` (A does not
say which prompt or file each hashes), `option` to `candidate_id`, `candidates` to `frequency`, `score` and the label
numbers to `a_score` and `a_*`, `signal_state` (measured, abstention, unavailable) to `a_state` (measured, abstained,
unavailable), `supporting_starts` to `support_starts`, `incumbent_candidate_id` to `old_candidate_id`; the two texts of
a pair record are compared with the item's and a shifted slot or a renamed candidate is refused. A's
`gold_authors`, `citation_bin` and `fixture_case` are returned apart. The tests run A's five exported items and the
11 candidate and 8 pair records A's own code builds from them (stored as A wrote them, re-made from the commit when it
is in the repository) through to the 58-, 94- and 28-column matrices and an estimator behind the guard.

Two versions of A's export are pinned (settings `a_interface`): b9718da0, the first, kept reproducible with its own
stored copies and tests, and 1546d2e0, the current one. Since 1546d2e0 A's records also carry companion keys under B's
names and name the entries of `prompt_hashes` (`A`) and `source_hashes` (`primary`). B still reads A's own fields and
uses a companion only to check it: a record whose two spellings disagree is refused; the named hash dictionaries are
kept as A wrote them. The alias `abstained` for `abstention` is read only when the caller passes the schema file of
a version that declares it. A's shared fixtures of that version (8 rows in the V2 bundle layout with a split
manifest) go through B's own bundle adapter and split loader unchanged, keep A's `signal_state` as `a_state`, and
give the same 58 columns in B's copy and in the V2 source.

Not in A's export, reported and left None or NaN: which prompt the one hash belongs to and any B prompt hash; a hash
per source file; a span token count; B votes; in the flat candidate records also the path and span signals
(`has_path` None: the 41- and 58-column sets and the top-ten membership are refused by name, the 22-column set
works) and the Greedy answer (`MissingFromA` unless the caller gives it). An empty list of supporting starts for a
name that was written is A's default for "unknown" and becomes None, not zero starts.

### What stays missing

| Case | In the matrix | Reported as |
|---|---|---|
| a signal the input does not hold (no supporting starts, no aligned span, `span_token_count`) | NaN | ledger: missing count; a whole column: dropped, "no value computed" |
| V2's own columns where V2 wrote 0 for an unavailable signal | 0, as V2 (the reference is frozen) | ledger: `n_zero_filled` |
| a model or K without a complete B run | NaN in every B2 column and B3's six B rules | unavailable (`sources.UnavailableCell` when a cell is asked for) |
| a name no voting window showed | rate 0 by the existing parser (every window stays in its denominator), the alternate rate NaN | state abstained (a window answered NO_MATCH) or no_valid_reply (its windows were cut, empty, mixed or without an exact name), never measured |
| a vote table of another paper, K or model | refused | `ContractError`: every table row carries its paper, K and model |
| a model and K without a historical cut-off | NaN in the four cut-off columns | unavailable, "no historical calibration" |

### The historical rules, as replayed

The inventory holds no replay code; Codex read the original replay on 2026-12-18 and settled what the written
description left open. B3 follows it: the median is the median A of the whole pool, with old <= median < new; a gap
needs new > old and a difference of at least the gap; cross is old < 0 < new; a re-selection (equal count, top
filter) orders by score or frequency descending and breaks ties by the smaller original option; the top filter's
probability is, per name, the log-sum-exp of forward_sum over the valid paths that wrote it (`path_prob_sum` is its
softmax form and gives the same order), cut at N (30 and 50 by probability, 30 by frequency) and then re-selected by
A (`rule_top_prob<N>_then_a`); a cut-off is "at least tau", frequency being candidates / K.

The 18 cut-offs (3 models x 3 K x A and frequency) are pinned in the settings from the earlier selection runs' cards
(branch method-v4 at cbe28154, `calibration.tau`; a test compares them with the cards when that commit is in the
repository). They were tuned on the old split's validation labels, so their four columns are historical controls
only: the ledger drops them from every manifest ("historical control only"), no new training or tuning reads them,
and a view without a calibration has NaN there. Every B3 column is a pair indicator, not the output of a policy: a
policy also pairs, resolves conflicts and re-parses, and none of that is in a column.

### Independent review (2026-12-18, commits up to 3d29c7b6)

A reviewer that did not write the code found 14 points; all confirmed ones are fixed with a test that failed before
the fix, except three left as they are: the view's K is the row's `k` and is not compared with the K in a pool run's
name (a name is not parsed for a number); "late" in `late_start_share` is the second half of K by definition in the
code, not a setting; the small-sample check writes its view's `greedy_origin` and its placeholder model revision in
code. The reviewer also re-derived, on synthetic rows, the V2 copy against the source (2,927 pairs, no cell
differing), B3's replace rules (8,126 pairs) and 17 B1 columns (1,859 pairs) without a difference.

A second review (commits 3d29c7b6 to 28641a3e: the interface with A, B2 on real pairs, the replayed rules, PopQA)
confirmed 15 more points, fixed in 0bf897e9 with tests that failed first. The two that mattered: a historical
cut-off was looked up by model and K only, so a PopQA item was given the paper task's threshold (now by task; PopQA
has none); and a candidate no window could be read for could not be told from an abstained one in the B2 matrix (now
two flags a side). The rest made the adapters stricter: nothing of A's or PopQA's rows is repaired, defaulted or read
past. Left as they are: a name is not checked for a number that names its K; the indicator test for
`path_prob_sum` ordering names as the log-sum-exp holds unless a share underflows to 0 (the reviewer found none below
1e-300 among 467,798 candidates of two K8 views; K16 and K32 views were not scanned).

## Inputs

Read-only, named by root and relative path and pinned by bytes and sha256 in
`experimental/config/selector_v3b/selector_v3_evidence.csv` (a copy of the design note's file index):

- root `worktrees` (the folder that holds this worktree): the split
  `selector-signals/experimental/config/citation_502030_v1.csv` (4,554 build, 1,821 tune, 2,733 test), the V2 source
  and its five input bundles under `carbon-selector/` at 03b71c73.
- root `inventory` (outside the repository; `SELECTOR_V3_INVENTORY`): the three complete Paper B cells and the
  historical analysis tables.

These sources are not copied into `experimental/data/inputs/`: the design note pins them where they are, the bundles
hold the true authors, and raw rows are not to be published. This departs from experimental/README.md's rule that
inputs are copies; the departure is the design note's.

What the inputs do not hold yet (A's contract brings it): a model revision per view (the check writes
"not-bound-in-the-v2-bundle"), the supporting starts of each option (B1's support and prefix groups are NaN on the V2
bundles), a token count per name span, and a pool view for the three Paper B cells (the V2 bundles are Qwen3-32B
K8/16/32 and K32 of the two large models; the complete B cells are Qwen2.5-72B K8/K16 and Llama-3.3-70B K8).

## How to run

    PYTHONPATH=core/src:experimental/src .venv/bin/python -m pytest -q experimental/tests/selector_v3b
    PYTHONPATH=core/src:experimental/src .venv/bin/python -m experimental.selector_v3b.smoke

The tests need none of the read-only sources except one: the live comparison with the V2 source is skipped when
`carbon-selector` is not on the machine (the stored `tests/selector_v3b/reference/golden_v2_reference.json` is always
compared).

## Runs

`experimental/data/runs/selector_v3b/2026-12-18_qwen3-32b_smoke` (code 71f9ff01; CPU, about 3 seconds): the check on
a small sample of real rows. Its csv tables are git-ignored like every csv under experimental/data/runs/ and stay in
the worktree; run.json holds the headline counts. Nothing was fitted or scored.

| What | Sample | Result |
|---|---|---|
| the pinned V2 copy against the V2 source | the first 200 tune papers of the Qwen3-32B K8 bundle; 173 have pairs, 4,754 pairs | the pair lists and the names are identical; 0 cells differ in the 22-, 41- and 58-column sets |
| the V2 reference's columns | the same pairs | all 58 kept; `old_has_path` and `new_has_path` are constant (every option has a path); 14 span columns hold cells V2 filled with 0 (35 rows on the old side, 112 on the new side, 136 in the differences) |
| B1 | the same pairs | 73 of 94 columns computed; 21 have no value: the 19 support and prefix columns (the bundles hold no supporting starts) and the 2 span token counts |
| B3 | the same pairs, no B rates | 21 of 28 columns computed; `rule_greedy` is constant; the six B rules are unavailable |
| raw fields | 6,169 candidates | frequency, A and the path fields for all; the span fields for 6,036 (97.8%); supporting starts and span token counts for none |
| B windows | the first 200 build and tune papers of shard 1 of Llama-3.3-70B K8 (the shard has 759 papers; its 239 test papers and their 8,802 windows were dropped before use) | 7,307 windows, every one equal to its schedule and to the parser's parse: valid 6,588, partial 242, abstain 375, truncated 82, invalid 18, mixed 2, empty 0; 39 repeated and 372 unmatched fields; 26 of 7,307 candidates were shown only in windows that did not vote |

`experimental/data/runs/selector_v3b/2026-12-18_qwen3-32b_smoke-r2` (code cc28d79d): the same check after the
review's fixes, a new run beside the first. Every count above is unchanged. New in it: the two constant V2 columns
read "fitted, kept by the frozen reference"; the 26 candidates no voting window showed are all abstained (each had a
NO_MATCH window) and none is no_valid_reply; run.json lists the four source files the run read, by root, relative
path and sha256.

### B2 on the real pairs of the three complete Paper B cells

Runs `2026-12-18_llama-3.3-70b_b2-real-v2-k8`, `2026-12-18_qwen2.5-72b_b2-real-v2-k8` and
`2026-12-18_qwen2.5-72b_b2-real-v2-k16` (code 0bf897e9, after the second review's fixes; CPU, about a minute each).
The first runs (`b2-real-v1`, code e40f01d6, B2 with 28 columns) are kept beside them: every count below is the
same in both, and the stricter adapter of the second run refused no row of the real views. Each joins A's exported view of
the cell (4,554 build and 1,821 tune papers, A's own pair records) with the cell's complete B run. Nothing was fitted,
no file of true authors was opened, no test paper was read; csv tables are git-ignored, run.json holds the counts.

| | Llama-3.3-70B K8 | Qwen2.5-72B K8 | Qwen2.5-72B K16 |
|---|---:|---:|---:|
| papers (all have a vote table; no pool differs) | 6,375 | 6,375 | 6,375 |
| papers with at least one pair | 6,016 | 6,178 | 6,184 |
| pairs (build / tune) | 283,379 (203,885 / 79,494) | 248,660 (178,252 / 70,408) | 244,707 (175,235 / 69,472) |
| papers whose A pairs are the pairs B builds | 6,375 | 6,375 | 6,375 |
| B windows, all equal to schedule and parser | 246,426 | 221,372 | 411,824 |
| windows answered NO_MATCH | 16,187 (6.6%) | 119,871 (54.1%) | 237,902 (57.8%) |
| windows cut, mixed or without an exact name | 2,214 | 44 | 75 |
| candidates measured / abstained / no valid reply | 245,797 / 626 / 3 | 189,274 / 32,098 / 0 | 348,134 / 63,690 / 0 |
| B1 columns with a value (of 94) | 94 | 94 | 94 |
| B2 columns with a value, with votes / without (of 30) | 30 / 0 | 30 / 0 | 30 / 0 (one constant: every pool fills a window) |
| B3 columns with a value, with votes / without (of 33) | 33 / 27 | 33 / 27 | 33 / 27 |
| cells whose value differs between with and without | 0 | 0 | 0 |
| anomalies (rates outside 0..1, inverted intervals, refused items, other pools, other pairs) | 0 | 0 | 0 |

What the counts say, and no more: (1) the join is clean in all three cells: every paper has its votes, every pool is
the same pool, A's pairs are B's pairs; (2) without votes every B2 column and B3's six B rules are empty (NaN), never
zero, and votes change no other column; (3) Qwen2.5-72B answers NO_MATCH in more than half of its windows, so about
15% of its candidates were shown only in abstaining windows: the parser's rate for them is 0 (the window counts as an
exposure) while the rate over voting windows is undefined, and the two must not be read as the same zero;
(4) eight B2 columns have undefined cells even with votes (a name never picked has no pick position or rank, a name
without a voting window has no alternate rate, a pool with a constant side has no rank correlation), counted per
column in with_without.csv.

B1's 21 columns that were empty on the V2 bundles (19 on supporting starts and prefixes, 2 span token counts) all
have values on A's views, which carry the starts and the token counts: the 19 have no missing cell in any of the
three cells; the two token counts are missing only where a name has no aligned span (for example 3,583 of 283,379
rows on the old side for Llama-3.3-70B K8). On the V2 bundles they stay empty: the bundles do not hold those fields.

### PopQA as a frozen-feature transfer task: the nine cells

Runs `2026-12-18_<model>_popqa-transfer-v2-k<K>` for Qwen3-32B, Qwen2.5-72B and Llama-3.3-70B at K 8, 16 and 32 (code
0bf897e9, after the second review's fixes; CPU). The first runs (`popqa-transfer-v1`, code 28641a3e, 10 to 32
seconds each) are kept beside them: every count in the table is the same in both. They differ in one thing: in the
first runs the four historical cut-off columns of B3 were computed on PopQA with the paper task's thresholds (the
second review's first finding); in the second they are empty, because PopQA has no calibration. Those columns are
controls only and were in no manifest in either run. Each reads the cell's A run with its merge pool, the model's independent
Greedy run and its forced-start answers, every file with the bytes and sha256 of the backup manifest at the pinned
commit of method-v4, and counts the V2 reference's, B1's and B3's columns on the items' V2 pairs. Nothing was fitted,
normalised, balanced or tuned on PopQA; no evaluation file (the answers' correctness) was opened.

| Model, K | candidates | Greedy answer in the pool / not in it | texts with a pair | pairs |
|---|---:|---:|---:|---:|
| Qwen3-32B, 8 | 93,494 | 11,107 / 1,961 | 7,476 | 49,143 |
| Qwen3-32B, 16 | 186,782 | 11,121 / 1,947 | 6,826 | 61,954 |
| Qwen3-32B, 32 | 375,388 | 11,144 / 1,924 | 6,476 | 54,394 |
| Qwen2.5-72B, 8 | 88,185 | 11,779 / 1,289 | 7,749 | 47,195 |
| Qwen2.5-72B, 16 | 173,451 | 11,790 / 1,278 | 6,890 | 57,007 |
| Qwen2.5-72B, 32 | 346,259 | 11,801 / 1,267 | 6,261 | 46,376 |
| Llama-3.3-70B, 8 | 88,319 | 11,707 / 1,361 | 6,023 | 34,514 |
| Llama-3.3-70B, 16 | 171,831 | 11,721 / 1,347 | 5,148 | 40,066 |
| Llama-3.3-70B, 32 | 339,430 | 11,732 / 1,336 | 4,395 | 29,808 |

In every cell: 13,068 question texts stand for 14,267 scored questions (kept apart from the items); the candidate
count is the inventory's; every candidate has its A row and its path signals; no item is refused by the reference;
no Greedy answer is empty. A text has a pair only when its Greedy answer is in the pool and a challenger is at least
as frequent (the unlocked membership, top ten). A Greedy answer that is not in the pool (1,267 to 1,961 texts a
cell) is kept unmatched and has no pair: nothing is comparable there.

What is not equivalent to the paper task, counted and not hidden: on PopQA 11 of the 58 frozen columns are constant
(one Greedy name per question: `greedy_n_names`, `greedy_present_frac`; a single answer has no place in a list and
always has its own span: the two `has_path`, the two `first_pos_frac`, `old_has_span`, `new_has_span`,
`both_have_span`, the two `span_cov_frac`), and 5 of B1's 94 are. A model fitted on paper build rows keeps its build
scaling for them, so they add one fixed offset to every PopQA prediction and cannot rank PopQA pairs. The span
columns are an adaptation (the reply's own tokens without the stop token), not the papers' name spans inside a list.
B votes were not joined here: for PopQA this study holds the vote schema and coverage only. Of B3's 33 columns 23
have values on PopQA: the six B rules (no votes joined) and the four cut-offs (no calibration) are empty.

### Transfer tasks beyond PopQA: what exists (read-only check, 2026-12-18)

Looked for files, loaders, settings and stored runs in the worktrees method-v4, selector-v3a, selector-v3b,
carbon-selector, selector-signals and popqa-port. Nothing was downloaded or created.

| Dataset | Inputs in the repository | Stored model runs | Interface in this study | Missing before a frozen transfer |
|---|---|---|---|---|
| EntityQuestions | only LongTailQA's disambiguated part, `popqa/data/inputs/DisambEntityQA.csv`: 2,882 rows, 2,877 distinct question texts, pinned in the popqa experiment's manifest; the original benchmark's files are not here | Qwen3-32B: its Greedy, forced-start and merge runs include these texts (a merge pool of 18,647 texts = 13,068 PopQA + 448 PopQA-disamb + 2,877 EntityQA + 2,254 WITQA); Qwen2.5-72B and Llama-3.3-70B: merge pools hold the 13,068 PopQA texts only; A and B recognition ran on PopQA texts only, for all three models | `interface/popqa_items.py` reads this layout (text_id, merge options, binary rows, Greedy, forced starts) and would apply unchanged | A recognition on these texts for each model, and merge pools for the two large models (GPU work); a decision whether the LongTailQA part stands for EntityQuestions; the dataset's scoring |
| TriviaQA | none: no file, loader, setting or run in any of the worktrees | none | none | the dataset files (a download), a loader and prompts, every model run, its scoring |
| QAMPARI | none | none | none; its questions have several answers, so an item would have several incumbent slots like a paper's author list and needs its own rule for splitting an answer into slots | everything TriviaQA lacks, plus that splitting rule and a set-valued scoring |

Not verified: that no selection analysis has looked at the EntityQuestions texts (the inventory lists no such
analysis; that is not proof). WITQA (2,254 texts, the same state as EntityQuestions) is in the same runs and was not
asked about.

## State

2026-12-18. Written tests first and tested on synthetic fixtures (`fixtures.py`, `votes/synthetic.py`, A's own
fixtures): the contract, the adapters (V2 bundles, A's export at two pinned versions and its views, PopQA), B0 to B3,
the ledger and the guard. Run on real rows, CPU, counts only: the small-sample check (twice), B2 on the pairs of the
three complete Paper B cells, PopQA's nine cells. Reviewed twice by a reviewer that did not write the code; the
confirmed findings are fixed.

Not done, by the assignment: fitting any model, scoring against true authors or answers, the test part, GPU, cloud.
Waiting on others: A's views of the other six cells (B1 and the reference can be counted on them when they land; B2
cannot, their B runs are partial), recognition runs on EntityQuestions texts, and any data for TriviaQA and QAMPARI.
