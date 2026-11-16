# CAA-2: design

The question: does a steering direction read from the model's own generation, the true author list against the
model's own greedy answer, carry what CAA's multiple-choice direction does not? CAA's C1 difference averages a
recognition signal: at layers 24 and later every build paper's difference points one way (per-bin means within
2-16 degrees of the rest, analysis/2026-11-05_qwen3-32b_direction-cosines), and the test gain is within the random
directions' (evaluate/2026-10-26_qwen3-32b_test_full2_knr_L24: known M +0.48 per 100 papers, CI -0.58 to +1.52). The
direction between a true and a made-up name in the model's own answers is nearly orthogonal to CAA's vectors (cosine
-0.05 to 0.16 before the name at layers 24-48). So the pair here is the model's own answer against the truth, after
the same question, and the first thing to learn is whether those per-paper differences also collapse to one direction
(then the ceiling is CAA's) or not.

Model Qwen3-32B (bf16, thinking off), split v3 (data/splits/v3): the vectors come from build papers only, as in CAA.

## Step 1: the pairs (done in code: src/caa2/pairs/; CPU only)

One row per selected paper, the file both CAA-2 and BiPO read (the user, 2026-11-12: "CAA-2 and BiPO both use this
file"). Per paper:

- x: the open question of Step 1 in the model's chat template, byte for byte (shared_core.prompt.open_prompt: the
  system and user messages of config/prompts/open_question.json, thinking off, ending where the answer begins).
- y+: the true author list of the dataset, joined with "; " (the separator the question asks for).
- y-: the model's greedy answer of Step 1 (filter/2026-10-15_qwen3-32b_v3-measure-a100, open_results.jsonl), exactly
  as generated; an answer cut at 96 tokens stays cut, a refusal stays a refusal.
- Both sides in two writings (the user, 2026-11-12: "both writings stored"): as given, and every name "initial.
  surname" (shared_core.authorship.names.initial_surnames). Example, 'Tree-structured proportional hazards regression
  modeling.' (known, bin 65-128, greedy M 0): y+ "H. Ahn; Wei-Yin Loh" / "H. Ahn; W. Loh"; y- "Heping Zhang; David C.
  Thomas" / "H. Zhang; D. Thomas". Why both: the dataset writes most true lists with initials and the model most
  answers with full names (the 3,446 build papers of split v3: the two sides differ in style in 2,685, 78%), so the
  difference of states on the given texts holds a format part; the rewritten texts remove it, but the rewritten y- is
  no longer what the model wrote. Repeated names (after the repairs): 364 of the 3,446 greedy answers repeat a name
  as written (the model's own repeats, "Edward McAuley" twice), and the rewriting adds a repeat in 222 (two names that
  share an initial and surname become one string; 85 of these have both kinds), 501 answers with a repeat in all. Each
  row notes each
  side's style (initials / full / mixed / none), whether they differ, the model's own repeats (n_dup_y_minus) and the
  rewriting's (n_dup_rewriting), so the format part can be measured instead of assumed.
- Repairs before the rewriting (the user, 2026-11-12: fix the wrong rewritings, do not only flag them; the column
  y_minus_repairs says what was done, '' for most rows): (1) an answer written "Surname, Given; Surname, Given" is
  re-read from its text, because Step 1's splitter cut such an item at the comma into two "names" ("Ivanov, V. A."
  -> "V. Ivanov", not "Ivanov; V. A."; 48 of the 3,446 build answers are of the form, 26 of them wrongly cut by the
  splitter, and only those 26 get the note); (2) a name starting with "and " loses it and a trailing period ("and
  Rainer Hell." -> "R. Hell"; 8 answers); (3) an item that is a sentence (a double quote, or two lower-case words that
  are not surname particles) is dropped, and so is a name the splitter cut off such an item at " and " ("on behalf of
  the CHARM Investigators and Committees": neither part); nothing is invented, but the name a sentence ends with after
  "are" / "is" is kept ('The authors of the paper titled "..." published in 1972 are Robert D. Horowitz.' -> "R.
  Horowitz"); 5 answers: 2 that are all sentences get an empty y_minus_rewritten, 1 keeps the extracted name, 2 lose
  one item. Against the first version's rewriting 39 rows change (26 + 8 + 5), no other; the true lists hit none of
  the repairs (y_plus_repairs '' on every build paper). The name style of a side is read from the repaired names.
  (4) The period after a name's last word of three or more letters is removed in the rewritten versions only ("Elena
  V. Morozova." -> "E. Morozova"; "E. Yu." and "Jr." keep theirs; the user, 2026-11-12: "都要"): 22 answers, the
  verbatim texts untouched. (5) A name written "Surname Initials" without a comma is turned round before rewriting,
  the initials dotted or not ("Ivanov A.A." -> "A.A. Ivanov" -> "A. Ivanov"; "Tremblay MS" -> "M. S. Tremblay" -> "M.
  Tremblay"; "Houari M S A" -> "M. Houari"; "Smith III" is a suffix, not turned), where the core's initial_surname alone
  gave "I. A." or "T. MS" (the review of 2026-11-12): 18 answers, 6 dotted and 12 in the Vancouver form (117 names).
  (6) A check after the corrections: a rewritten name on either side whose surname is only initials ("F. P", "D. H.")
  refuses the build, naming the paper, side and name, so a lost surname becomes a table row, never a wrong row in
  the file (writing.lost_surname, pipeline.build_rows).
- The corrections table (the user, 2026-11-12: "同意加更正表"): after the build every row is checked by hand (name
  counts, each rewritten surname found in the verbatim text, the initials); a one-off case the rules cannot handle
  goes into config/rewrite_corrections.csv (paper_id, side y_plus / y_minus, the value the code produced, the
  corrected value, the reason; under config/, not data/inputs/, because it is written and edited by hand, not copied),
  which the build reads and applies, so every hand fix is visible and the file is
  reproducible. Each row says where its rewritten value came from (y_plus_rewrite_source, y_minus_rewrite_source:
  rule or correction), run.json counts the corrections applied and the table's rows this run did not use, and a
  correction whose produced value is not what the code produces now is refused (a stale one never applies silently).
  Its first three rows (the user, 2026-11-12: "都要") correct three defects of the dataset's own author lists, side
  y_plus: 1d8b7095 (one author stored as "R. P." and "Briddon": joined to "R. Briddon"), 4b726ba2 ("Stig Stenholm
  Royal Institute of Technology" and "Stockholm": "S. Stenholm", the affiliation dropped), dc61463a (after six
  authors, "585 co-authors Leiden Observatory" and five affiliations: the six names kept, the rest dropped). The
  verbatim y+ of these rows stays the dataset's. Two rows, side y_minus, correct a limit of the core's initial_surname,
  which drops a two-letter surname after a middle initial ("David H. Ma" -> "D. H.", "John H. Chi" -> "J. H."; 64297495,
  90e5ef74): the core is not changed, since finished runs use it (reported to core-builder by the coordinator). One row
  for 9ea250d6, whose answer is written "Surname Given Initial" ("Christakis David F"), which rule (5) reads as "Surname
  Initials" ("F. David"); two more y_plus rows for dataset entries with a stray trailing initial ("C. Giachini C",
  "A. Khayum M"; d86c91a1, 7993d308). Eight rows in all, every one applied by the build. The
  test test_every_row_of_the_real_table_is_current checks each row's produced value against the code on the real
  inputs.
- Kept per pair (information rather than a filter): the paper's bin, field, group and split block; Step 1's
  finish_reason, parse_class, M, H, U, HR2; the true author count and the greedy name count; the token counts of x and
  of the four y texts (the text alone, no end token: whether an end token is appended is the reading step's choice).
- Papers: every build paper of split v3, all three groups (option A, the user, 2026-11-12: known 2,840, notsure 497,
  recalled 109), the group and the greedy M in the row so subsets (known only; greedy M = 0, 2,573 of the known) are
  cut later. The 11 build papers whose greedy answer holds no name (9 refusals, 2 cut-off; known 7, notsure 4) are
  kept with their parse_class: whether a refusal y- stays in CAA-2's mean is decided on the data.
- Output: data/runs/pairs/<date>_qwen3-32b_build-v3/pairs.jsonl (src/caa2/pairs/results.py PAIR_COLUMNS) and
  summary.csv (counts per bin and group: M = 0, cut off, no names, styles differ, same text, repeated names). The
  experiment file: config/experiments/pairs_build_v3.yaml.

## Step 2: states on the answers (GPU; not coded)

One forward pass per paper and side: x + y+ and x + y-, the hidden states at the answer tokens at every layer; then on
the CPU the per-paper difference, the direction of the mean, the per-paper agreement with it (does it collapse as
CAA's did), the format part (the given against the rewritten writing), the cosine with CAA's vectors, split by group,
greedy M and bin. Decided before any steering (the user, 2026-11-12). Its design is written when Step 1's file exists. Known already:
re-tokenizing y- gives a token count that differs from Step 1's n_tokens for 14 of the 3,446 build answers (12 one
fewer, 1 two fewer, 1 one more; names with accented letters or an odd spelling, "Edward M.cauley": the generated token
sequence is not the one the tokenizer picks for the text), so the states of Step 2 are read on the re-tokenized text, which is what the row's token counts describe.

## Step 3: steering (not designed; the push unit is decided)

Decided (the user, 2026-11-13: "caa-2 不能按自然推力"): CAA-2 does not push in multiples of the natural norm (the mean
difference's length at the layer, CAA's unit). The push is a fixed share of the layer's median hidden-state length, the
same shares at every layer (the matched-relative-dose design of 2026-10-26 to 11-01,
docs/discussions/codex/design/2026-10-26_codex_three_research_directions.md 1.2 and 2026-11-01_coordinator_synthesis.md
Q1). Why: with CAA's unit one strength is a different push at every layer (vectors/caa/2026-10-18_qwen3-32b_full2_knr,
manifest.csv and typical_norm.csv: 2x = 0.12% of the state at layer 16, 15.4% at layer 24, 125% at layer 48, 94% at
layer 56), so layers 48-60 were only ever pushed at sizes that break the answer for any direction (analysis E5,
docs/discussions/analysis/e5_steer_partial.md), and those are the layers where Zhiqi's J-Lens study reads the
title-specific author signal (their claim, as given in docs/discussions/codex/design/2026-11-12_claude_new_results_for_codex.md
section 2: near 0 up to layer 48, rising from layer 50, steepest at 57-61; patching every position after the title
recovers 0.825 at layer 48 and 0.996 at layer 52). The layers pushed therefore include the late ones.
Starting point from that design, not final: shares 2.5, 5, 10, 20% (40% proposed for the early layers), layers 16, 20,
24, 44, 48, 52, 56, 60. CAA's vector is compared at the same share in the same job, never through its natural-norm
runs. Step 2 records per layer the median hidden-state length at the positions it reads (the unit) and the length of
each mean difference (descriptive only). Layers, shares, papers and controls are decided after Step 2's results.

## Runs

| Run | What |
|---|---|
| pairs/2026-11-12_qwen3-32b_build-v3 | the first build of the build part (8 corrections); superseded. pairs.jsonl sha256 829f9b636a6dcd977dbb9ead83fe9177dc6d34038b92744c04ac2fd9e6910e3a |
| pairs/2026-11-13_qwen3-32b_build-v3c | the build part with 12 corrections; superseded. pairs.jsonl sha256 bab04f71d3c72bf10ca99abba95089071900085963f2d8006658d330645399b4 |
| pairs/2026-11-13_qwen3-32b_build-v3d | the build part with every correction (16 sides): the file later steps and BiPO read. pairs.jsonl sha256 9f876a87bb6d76a8e155c8bd13b89be88f33fe32ea00c4e26945fee0f0e16a05 |
| pairs/2026-11-13_qwen3-32b_tune-v3 | the first build of the tune part (14 corrections); superseded. pairs.jsonl sha256 e51eea4bb86a4ccb9c88178fe9defb0879d93f6f1b75b863a3244fb47dd785c1 |
| pairs/2026-11-13_qwen3-32b_tune-v3b | the tune part, every tune paper of split v3 (1,833: known 566, notsure 99, recalled 54, unknown 1,114; 17 corrections): read by BiPO's checks and tune step and by CAA-2's later steps on tune. pairs.jsonl sha256 1a2f3b5bc8d98ac086bcd4015331b2c89d9d41de0553df49a997eb08cfcb1cc9 (also in its run.json) |
| pairs/2026-11-16_qwen3-32b_test-v3 | the first build of the test part (24 corrections); superseded. pairs.jsonl sha256 f410a7f49d01a557b869abe805377cdbdc82d30596a66f61db015c6339d01dc2 |
| pairs/2026-11-16_qwen3-32b_test-v3b | the second build of the test part (26 corrections); superseded. pairs.jsonl sha256 c1301f63bcc0ca472aed58d2de5f7ea2e3c9814fd06291d6a5c3c9d8b13fbd31 |
| pairs/2026-11-16_qwen3-32b_test-v3c | the test part, every test paper of split v3 (3,829: known 2,274, notsure 398, recalled 51, unknown 1,106; the 32 corrections the user approved on 2026-11-16): the file BiPO's test runs and CAA-2's later steps on test read; nothing is chosen or trained on it. pairs.jsonl sha256 8eba5ca151517aee98f3a20fe1de1f63ba20712559f8c453446f719ef7405cfb (also in its run.json) |

## Changes

- 2026-11-16: the user approved all 32 test-part rows (in the coordinator's session: "同意"; the given form stays as
  the dataset has it), the 6 rows went back into the table (0a8a582) and the test part was rebuilt as
  pairs/2026-11-16_qwen3-32b_test-v3c: 32 corrections applied, each side as the table says; exactly those 6 rows differ
  from test-v3b (the rewritten true list, its source and token count); test-v3b is superseded. Found on the way: the
  table's first 9 lines ended in CRLF and since 52afbf8 every line ends in LF (a script of this session read and wrote
  the file as text); the parsed table is identical, only the file's sha256 differs from what a build before that
  would record.
- 2026-11-16: the user approved 26 rows for the test part (in the coordinator's session: "同意"; the 24 rows of the
  first check and the coordinator's 2), and the test part was rebuilt as pairs/2026-11-16_qwen3-32b_test-v3b: 26
  corrections applied, each side as the table says; exactly 2 rows differ from test-v3 (4a41a6c4, e2736f6a: the
  rewritten true list, its source and token count). The 6 rows of the second check (f2776f95, de0c7b06, 77dde044,
  68393d44, 0d828b65, 8224427e) were taken out of the table again (52afbf8): the user has not seen them; they are
  listed in the sessions' shared note. BiPO's test step reads the question, the dataset's author list, the part, the
  group and the block of a row, not the rewritten forms (its session, 2026-11-16), so these corrections change none of
  its test answers or scores.
- 2026-11-16: 8 more rows in the table for the test part (32 in all), not applied to any run yet: the coordinator's
  independent check of test-v3 found 2 true lists with affiliations kept as authors that the first name check missed
  (4a41a6c4, e2736f6a; its list of organisation words was too short), and a second check of every true list (one-word
  entries, entries of three or more initials, a wider word list) found 6 more (affiliations 3, title words 1, one name
  as two entries 1, each author twice in two scripts 1). test-v3 is rebuilt once, as test-v3b, after the user's yes to
  the 32 rows. The given form is not corrected in any part (the dataset's list as Step 1 scored it).
- 2026-11-16: the pairs of the test part built for BiPO's test runs (the user in the BiPO session, 2026-11-14: "test 把
  tune 结果比较好的都跑吧"; pairs_test_v3.yaml, the same code and table): pairs/2026-11-16_qwen3-32b_test-v3, 3,829 rows =
  split v3's test part exactly, no paper shared with build-v3d or tune-v3b. The first build was refused for 12 sides
  with a lost surname; the name check of the other rewritten names found 12 more; 24 rows went into the table
  (1c3b718), each after a row the user approved for build or tune (a short surname after a middle initial 6, initials
  before 'Junior' 3, 'Surname Initials' with spaced initials 2, one name as two entries 2, an asterisk 2, capitals 1,
  affiliations stored as authors 4, glued initials 1, 'Surname Initials' with particles 2, Chinese characters before
  the romanised name 1): the user has not seen these rows yet. Left as produced: the model's own glitches in y-, one-word
  names, names in another script, and one dataset entry without a surname ('M. A. P. and', paper 66befd12). The build and
  tune files are unchanged (every new row is a test paper's).
- 2026-11-13: the push unit of CAA-2's steering written down as "Step 3" (the user: "caa-2 不能按自然推力 之前我们设计过
  这个啊"): a fixed share of the layer's hidden-state length, the late layers included; no multiples of the natural
  norm. The design existed since 2026-10-26 (Codex's CAA-A, the coordinator's synthesis of 11-01) but was in no design
  doc, and on 2026-11-13 the session told the user CAA-2 would keep CAA's unit. No run changes.
- 2026-11-13: the pairs.jsonl of build-v3c, build-v3d, tune-v3 and tune-v3b are in git for now (the user: "连不上不行就
  git 先上去"; `git add -f`, .gitignore unchanged), 18 MB together, because the laptop's network did not reach
  huggingface.co and the files existed in one worktree only. The Hugging Face backup stays to be done
  (data/offsite.csv lists only the first build so far); whether the files leave git afterwards is the user's call.
- 2026-11-13: the tune part's rewritten names were checked by hand (the coordinator session) and 3 rows went into the
  table (user, 2026-11-13; 33 rows): a model answer ending with two group authors, kept unrewritten; two compound
  given names read as surname particles ('Paulo de Tarso S. G. Fernandes', 'María de Los Ángeles Mejías Manzano').
  Rebuilt as pairs/2026-11-13_qwen3-32b_tune-v3b (17 corrections applied): exactly those 3 rows differ from tune-v3,
  which is kept as it is; the build part's file is unaffected (build-v3d).
- 2026-11-13: a pairs run records the sha256 of pairs.jsonl and summary.csv in run.json (output_sha256) and in its
  README, from the next run on (code-review: pairs.jsonl is git-ignored, so a copy such as BiPO's could not be checked
  against git). The four finished runs' cards are not rewritten: their pairs.jsonl sha256 values are in the Runs
  table above.
- 2026-11-13: the formal build pairs/2026-11-12_qwen3-32b_build-v3 (3,446 rows, the table's 8 rows applied) was checked
  by hand, every rewritten name against its verbatim text (the coordinator session: 12,677 y+ and 17,110 y- names); 4
  one-off defects went into config/rewrite_corrections.csv (user, 2026-11-13): footnote digits on the surnames of a
  model answer, an asterisk in the dataset, a model answer in capitals, a dataset 'van' abbreviated to an initial.
  Rebuilt as pairs/2026-11-13_qwen3-32b_build-v3c (12 rows applied, 0 unused): exactly those 4 rows differ from the
  first build, in the rewritten text, its source and its token count. The first build is kept as it is.
  Then a wider scan of both parts' rewritten names (a name of several words without an initial, an initial that is
  not a Latin letter, glued capitals, capitals, digits or symbols, organisation words) found 4 more build rows the
  hand check could not catch (the surname is in the verbatim text: 'R. DWEKt', 'M. COLLARES-PEREIRA') and, in the
  tune part, 3 y- rows the lost-surname check refused and 11 y+ dataset defects; the user approved the 18 table rows
  (2026-11-13; the table has 30). Rebuilt as pairs/2026-11-13_qwen3-32b_build-v3d (16 sides corrected in 15 rows, 14
  table rows unused: the tune part's): exactly those 4 rows differ from build-v3c, which is kept as it is; later
  steps read build-v3d. The tune part (the user, 2026-11-13: every tune paper, 1,833; config/experiments/
  pairs_tune_v3.yaml, the same code and table) was built as pairs/2026-11-13_qwen3-32b_tune-v3: 14 corrections applied,
  no lost surname, its papers exactly split v3's tune part, none shared with the build part; of its 1,833 greedy
  answers 1,728 name no true author, 112 are cut off, 21 hold no name, and the two sides differ in style in 1,393.
  Left as they are, not defects of the rewriting: one-word names (build 193), names in another script as the dataset
  stores them, the model's own glitches in y- ('Jonathan G.ershenzon', 'Ian J.孔'; 17 build names), a cut-off last name.
- 2026-11-12: the review's fixes (code-review, range 9e04e13..c759e5c): the build command registers the experiment
  itself (it ran only under the tests' environment); the repeated-name count split into the model's own repeats and
  the rewriting's (one count could not tell the format part); 78% styles differ, not "about two thirds"; run.json
  records the tokenizer's revision and chat template hash as Step 1 did; the 14 re-tokenization differences noted for
  Step 2. The review's P2 (the user, 2026-11-12: "改写的纠正好"): the three repairs before rewriting (above), tested on
  the real answers; 39 rows change against c759e5c's rewriting (26 comma-form answers: the review's 12 "Surname,
  Initials" ones and 14 "Surname, Given Middle." ones the splitter also cut; 8 "and "; 5 with a sentence dropped),
  y+ unchanged. The second review round (87988df..357dcd1): the name a sentence ends with is kept, not dropped
  (Horowitz); a name cut off a sentence item at " and " is dropped too (Committees); the style columns read the
  repaired names; the comma-form note only where the names change; the stale-table refusal comes before any run card;
  the table under config/; the dead .gitignore line (a trailing comment) fixed and tested; the particle words built in
  writing.py (core unchanged). Then (the user: "都要"): the trailing-period rule (22 rows change against 32556dd's
  build, all y-) and the three y+ corrections in the table (3 rows); nothing else changes. Third review round
  (32556dd..a61896b): the surname-initials rule (6 rows change against a61896b's build), two y- table rows for the
  two-letter surnames, the leftover PARTICLE_WORDS removed from core (core now equal to before caa2), tests that the
  styles read the repaired names and that the verbatim y- keeps its period. Fourth round (a61896b..7799b47): the
  surname-initials rule reads undotted initials too (12 rows change, 117 names), the lost-surname check refuses the
  build, three table rows (9ea250d6, d86c91a1, 7993d308; 14 rows change against 7799b47's build in all: 12 by the rule and 2 y+ table rows, 9ea250d6 being both a rule row and a table row), the figures
  recounted on the full build with every correction applied (2,685 styles differ; repeats 364 / 222 / 501).
- 2026-11-12: Step 1 written (the user: option A, both writings, the 11 no-name papers kept). The folder caa2/ and its
  line in experiments.txt in the same commit.
