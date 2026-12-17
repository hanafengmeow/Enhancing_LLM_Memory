# Selecting true answers from the model's own candidate pool by recognition (schemes A and B)

**Date:** 2026-12-16. **Status:** Draft proposal. Shared parts agreed between Claude and Codex; items marked TBD are
under discussion. Not implemented and not run: every run below that has a date in its name is an existing upstream
run this design reads; everything else (A, B, select, the full-scale scope) is proposed.

Written against origin/main at e86e5224. Lines that start with "Checked against origin/main" record where
the code differs from the brief this draft was written from.

## 1. Purpose and scope

The forced-starts step already makes the model write K = 8, 16 or 32 candidate answers per question, and the true
answer is often among them while the greedy answer misses it. This draft answers one question: if the model is asked
to recognise its own candidates, can that recognition select the true answers from the pool, so that the final answer
holds more true answers than the greedy answer without more made-up ones? Two testbeds: paper authorship (9,108
papers of split v3: build 3,446, tune 1,833, test 3,829; "validation" in the discussions means the tune part) and
PopQA (the 14,267 questions of PopQA's own file).

In scope: scheme A (each candidate judged alone, Yes or No) and scheme B (candidates compared in balanced groups of
up to 8), the shared code for both, the selection rules, and how the selections are scored. For papers a candidate is
one person name, never a list. Out of scope: scheme C (paused, section 11); the aggregation of whole lists (archived);
forward versus reverse scoring; any work on mechanisms. Compute is not a constraint: every item is scored, nothing
is subsampled for cost.

## 2. File architecture

One shared kernel in the core, and thin steps in each experiment. An experiment imports only shared_core and itself
(structure.md section 6); nothing in the core branches on the dataset. Old steps and old results are not changed.

### 2.1 The core: `core/src/shared_core/recognition/`

- `__init__.py`: the package's purpose, as every core folder has.
- `schema.py`: the record types. `Candidate` (question id, candidate id, the text shown, the candidate's place in its
  pool), `Question` (question id, the fields a prompt template fills), `ScoreRecord` (question id, candidate id,
  method, score, and the raw fields the method stored).
- `registry.py`: method name to implementation, `METHODS = {"binary": binary, "comparative": comparative}`. A new
  method is one new module and one line here (code.md: variants are one file each plus one registry line).
- `binary.py`: scheme A. Builds one prompt per candidate from a template the experiment passes in, reads the answer
  continuations through `llm/continuation.py`, and turns the raw log-probabilities into a score.
- `comparative.py`: scheme B. Builds the window prompts from `grouping.py`, parses the replies with the reply format
  the config names (`multi` or `single`), counts votes, and turns them into scores.
- `grouping.py`: B's window schedule (section 6). Pure functions of n, the group size, the seed and the question key.
- `selection.py`: pure selection functions given scores and a policy: `threshold` (every candidate with score >= tau)
  and `top1` (the highest score, ties broken by a fixed hash). No model, no gold answers, no file access.

The prompt texts are not in the core. Each experiment keeps its prompt files under its own `config/prompts/` and
passes the template to the core. The reply format (multi-select or single) is a config value, not a dataset branch.

### 2.2 The core: `core/src/shared_core/llm/continuation.py`

The log-probability of fixed answer continuations after a chat-templated prompt: A's readout. Given the rendered
prompt and one or more answer texts, it returns, per answer, the token ids, the log-probability of every answer token,
and their sum. It checks the boundary (section 5) and refuses NaN or infinite values, as `llm/scoring.py` does for
letters.

Checked against origin/main: the core has no such function yet; `core/src/shared_core/llm/scoring.py` says the
per-token log-probability of candidate answers was left out when the core was copied. Close relatives exist:
`score_spans` in `starts_choice/src/starts_choice/answer/generate.py`, its copy in
`popqa/src/popqa/common/decoding.py` (copied by the user's decision of 2026-12-09), another in
`experimental/src/experimental/reverse_score/continuation.py`, and `sequence_logps` in
`core/src/shared_core/llm/preference.py`. `continuation.py` is the core home that code.md's reuse rule asks for once a
second experiment needs it; the existing copies stay as they are, since their steps are not changed.

### 2.3 starts_choice (papers)

- `starts_choice/src/starts_choice/recognize/`: `__init__.py`, `README.md`, `pipeline.py` (the experiment file, the
  bound pool, the GPU pass through the registry, the run record), `results.py` (files, columns, the loader
  `load_scores`, the run's README), `candidates.py` (one paper's options turned into `Candidate` records).
- `starts_choice/src/starts_choice/select/`: `__init__.py`, `README.md`, `pipeline.py` (CPU: scores to selections),
  `results.py` (files, columns, the loader `load_predictions`, the run's README), `calibration.py` (the threshold fit
  of section 7.1).
- Candidates are read only through `starts_choice.people.results.load_options(ref)`. One people option is one
  spelling, nothing merged; its number within the paper (from 1) is the candidate id.
- `scripts/recognize/run.py`, `scripts/select/run.py`; `tests/recognize/test_*.py`, `tests/select/test_*.py`
  mirroring src; `config/experiments/recognize_<method>_<group>_v3[_<model>].yaml` and
  `select_<method>_<group>_v3[_<model>].yaml`; the prompts in `config/prompts/`; job specs in `jobs/`.

Checked against origin/main: `people.results.load_options` takes a run reference (`people/<run id>`) or a path and
refuses an incomplete run or rows out of order; `people.results.run_of_tag` also exists, but this design binds by
run reference (section 8), not by tag.

### 2.4 popqa

- `popqa/src/popqa/recognize/` and `popqa/src/popqa/select/`, laid out as in 2.3, without `calibration.py` (PopQA has
  no threshold).
- Candidates are read only through `popqa.merge.results.load_options`. A merge option (`option`, `text`, `normal`,
  `candidates`, `spellings`) is one candidate; `(text_id, option)` is its id.
- Questions come from `popqa.common.questions.load_questions` and `method_view`; select never reads gold answers.
- Scoring stays in popqa's evaluate step, the one step that reads the gold answers (section 7.3).

Checked against origin/main: `popqa.merge.results.load_options` takes a run folder (Path), not a run reference, so
the step resolves the reference first (`shared_core.common.runs.resolve_run`). Merge options are numbered from 0
(most candidates first); people options from 1. The popqa runs hold 19,865 questions with 18,647 distinct texts over
four files (PopQA plus LongTailQA's three parts), keyed by text id (the qid of a text's first question). PopQA's own
file is 14,267 of those rows, with 13,068 distinct question texts (counted on popqa/data/inputs/test.tsv; every one of
them has a row in the merge runs of 8, 16 and 32 starts). Whether LongTailQA's 5,598 other rows join later is the user's call; this draft covers
the 14,267.

### 2.5 analysis

- `analysis/src/analysis/score/sources/recognition_select.py` (name TBD) and one line in `sources/__init__.py`
  (`SOURCES`). The module states `KIND`, `KEYS`, `check_section`, `FINAL_ANSWER` (`answers.NO_READER`: the answer is
  built by code, no reader) and `load(spec, model)`, as every source does.
- It reads predictions only through `starts_choice.select.results.load_predictions` inside
  `analysis.common.experiment.reading("starts_choice")`. One answer per paper (orders 1), like `starts_pool`.
- Baseline as the score analysis already has it: kind `inputs` (the stored Step 1 greedy answer) for Qwen3-32B,
  `answer_runs` (candidate 0 of the same answer runs) for any other model.

Each new step gets its README, `__init__.py` and mirrored tests, and passes `tests/test_experiments.py` and
`tests/test_architecture.py` (no file over 300 lines, no folder over 10 files without a recorded reason).

## 3. Configuration

Every setting is in the experiment YAML; the code holds no second default (code.md). A recognize file names:
`description`, `step`, `model` (a key of `core/config/models.yaml`), `tag`, the input files, the pool run reference
and its K (`first_candidates`: 8, 16 or 32), `method` (`binary` or `comparative`), the prompt file and its version,
`group_size` (8, for B), `seed` (42), `batch_size`, `max_new_tokens` (B: 48), `reply_format` (B), `shards`.
A select file names: the recognize run references it reads, the policy (`threshold` for papers, `top1` for PopQA),
and for papers the fitting settings (`folds`: 5, `fold_seed`, the constraint `h_at_most: greedy`).

Switching model or dataset is a new YAML file and no code change; a model's loading rules come from its
`core/config/models.yaml` entry (`shared_core.llm.loading.loading_of`). Validation is strict: a key missing, unknown
or out of range, a duplicate question or candidate, or an input of another model refuses the run. No silent
fallbacks.

## 4. Full-scale scope (proposed, not run)

- Papers: all 9,108, every K in {8, 16, 32}, every model whose people runs exist for that K.
- PopQA: all 14,267 qids, every K in {8, 16, 32}, every model whose merge runs exist. Inference may be shared over the
  distinct question texts (the popqa runs are keyed by text id), but every output row of select is restored per qid.
- Raw scores are computed on every item of every pool. Selection is CPU-only and runs afterwards on the stored scores,
  so a new policy never needs the GPU again (data.md: a GPU stage writes every raw measurement).

## 5. Scheme A: per-candidate binary recognition

Agreed:

- One candidate per prompt. The prompt names the question (the paper's title and year, or the PopQA question) and the
  one candidate, and asks whether it is correct.
- Score = L_yes - L_no, where L_yes and L_no are the log-probabilities of the full fixed "Yes" and "No" label token
  sequences, each summed over all the label's tokens. Multi-token labels are supported. The two label token
  sequences must be non-empty, different, and neither a prefix of the other (they may share a first token); a pair
  that breaks this refuses the run. When both labels are one token each, a fast path reads both from one next-token
  distribution, and gives the same L_yes and L_no as the full-sequence path. The end-of-turn token after a label is not scored: only
  the label's own tokens count, so the score does not depend on whether the model would stop or go on after it. The
  prompt is rendered with the model's own chat template (`shared_core.llm.chat.render_chat`, thinking as in
  models.yaml).
- The label boundary is checked: the prompt's ids are those of the rendered prompt tokenized alone, the label's ids
  are the label tokenized alone, and the joined sequence is scored as prompt ids followed by label ids. A tokenizer
  that would merge the last prompt token with the first label token is detected (the joined text tokenized whole
  differs from the concatenation) and refused, not silently re-tokenized.
- The stored forced-start probabilities of names are NOT reused: they are conditioned on the co-authors written
  before the name, so they do not measure one name alone.
- Stored raw, per candidate: the sha256 of the rendered prompt ids, the label texts and their token ids, every label
  token's log-probability, L_yes, L_no and the score; the label mass, exp(L_yes) + exp(L_no), the probability of the
  two complete labels (not a sum over first tokens, which differs for multi-token labels and counts a shared first
  token twice); and, stored apart, the top-k next tokens at the first answer position, so a model that wants to write
  something else is visible.
- A row whose label mass is low is flagged, never dropped or rescored: a greedy format check reads what the model
  writes there instead. A low mass is reported per model; it limits what the score can be said to measure, and the
  method does not claim accuracy on such rows. The cut-off that counts as low is a config value, set under TBD below.
- No supervised probe on hidden states, no hidden states stored by default, and no subtraction of a question's mean
  score (a question with one candidate would always score 0).
- Cache and reuse across K only when the model, the chat template, the exact rendered token ids and the readout are
  all identical; the key is their hashes, never an option index. PopQA's smaller pools hold 57 question-candidate
  pairs that the 32-start pool lacks (counted in the discussion; not re-counted here), so a smaller pool is never a
  slice of the larger one by index.

Agreed constraints on the prompt: it follows the form of starts_choice/config/prompts/mc_write_names_v2.txt and
popqa/config/prompts/choose_answer.txt (a role, the task in one sentence, the rules of the reply, few-shot examples,
then "Now, answer the following question:" and "Answer:"); not every existing prompt has this form. The
examples hold as many Yes as No, and do not teach that a famous name is a Yes: a less known true author answered Yes
and a famous person who is not an author answered No. Every example comes from outside the data, checked by
normalised title (papers) or subject (PopQA) before use. The three titles of the names prompt
(starts_choice/config/prompts/mc_write_names_v2.txt) are not among the 9,108; the title "Why men are at higher risk
for hepatocellular carcinoma?" of core's mc_recognition.txt and gen_select's mc_select.txt is, so it is not used.

TBD:

- The exact prompt wording and examples for both tasks, within the constraints above.
- The label-mass cut-off below which a row is flagged.

## 6. Scheme B: comparative recognition in balanced groups

Agreed:

- For a question with n > 0 candidates, m = min(n, 8). A fixed permutation P of the n candidates and m distinct
  offsets d_0 .. d_{m-1} in [0, n) are drawn from one generator seeded by SHA256 of the config seed (42), the
  question key and K. For PopQA the question key is the text id, so every qid of one text gets the same windows.
- There are n windows. Window i shows at position j the candidate P[(i + d_j) mod n], for j = 0 .. m-1.
- So every candidate appears exactly m times, once in each position; the m candidates of a window are distinct because
  the offsets are; there is no tail group and no candidate is borrowed from another question.
- n = 0 is an explicit empty result (a row that says so), never a missing row.
- Greedy decoding, `max_new_tokens` 48 (config).
- The reply. Papers: the numbers of the names the model is sure of (several allowed), or "none". PopQA: one number,
  or "none". A duplicate number counts once. An out-of-range number, "none" mixed with numbers, a reply cut at the
  token limit, or one that does not parse gives no vote in that window, but the window still counts in the
  candidate's denominator. "none" and parse errors are counted apart.
- Stored raw, per window: the reply text, the window's candidate order, the finish reason, the token ids and their
  log-probabilities.
- Score = votes / m. A candidate with 0 votes is never selected, by any policy.
- Each candidate's number of distinct companions (the other candidates it shared a window with) is recorded, since a
  candidate of a small pool always meets the same few rivals.

Worked example: n = 3 candidates a, b, c, P = (b, c, a), m = 3, offsets (0, 2, 1). Window 0 shows b, a, c; window 1
shows c, b, a; window 2 shows a, c, b. Each candidate stands once in each of the 3 positions.

Agreed constraints on the prompt: the house form as in A. The instruction does not say that most candidates are
wrong: that holds for a whole pool, not for a window of 8; it says that any number of them, including none, may be
correct. The examples include a window with no correct candidate (answered "none") and spread the correct numbers
over the positions. PopQA: several candidates may be correct (a question with several gold answers, or two names of
one answer), so the instruction asks for the one candidate the model is most sure of, and one example shows a window
with two correct candidates answered with one of them; the existing choose_answer.txt has two examples, both with one
correct candidate, and no "none" example, so B does not reuse it as it is.

TBD: the prompt wording for both tasks (instruction, examples, how the numbers are shown).

Note: popqa's existing choose question shows its options without numbers and asks for one option's text; B numbers
the window's candidates. This is a new question, not a rerun of choose.

## 7. Selection and evaluation, kept apart

### 7.1 Papers: a threshold fitted on tune only

- The selection is {a : score(a) >= tau}. Ties at tau are taken whole. Selecting nobody is allowed.
- One tau per model x K x method, fitted on the tune part only, in `starts_choice.select.calibration`:
  1. The 1,833 tune papers are cut into 5 folds by author block (a paper's block from the input files), seeded.
  2. For each held-out fold, the training folds choose tau: the tau that maximises true names M subject to made-up
     names H <= the greedy answer's H on those same training folds. Ties go to the smaller H, then the higher tau.
     Candidate taus are the distinct scores observed in the training folds, plus "select nobody".
  3. The held-out fold's papers get the selection under that tau: the tune numbers are reported out of fold.
  4. Then tau is refitted on all of tune, frozen, and applied to build and test.
- The test part is read once per frozen tau. Nothing is retuned and no winner among models, K or methods is picked on
  test. The test report gives the measured H even where it exceeds greedy H, overall and on the low-citation papers,
  together with the spread of tau across the 5 folds and the threshold-free curve of M against H.
- The select run stores tau and nothing upstream reads it back: no recognize run, pool or other select run uses it.
- The fit computes M and H with the core's panel (`shared_core.authorship.metrics.panel`), the same matcher the score
  analysis uses. The numbers that are reported come from the score analysis only.

Checked against origin/main: the score analysis reads names with `analysis.score.answers.read_names`, which uses
`analysis.common.replies` (`without_answer_prefix`, `is_none`) and `starts_choice.evaluate.results.names_once`.
starts_choice cannot import analysis, so the fit cannot reuse those rules for the greedy answer's H as they stand.
Where those reading rules live, so both sides share one copy, is TBD (Open).

### 7.2 PopQA: the top candidate, no threshold

- The highest-scoring candidate when the pool is non-empty; ties broken by a fixed hash of the seed, the text id and
  the candidate's normal form.
- An empty pool, or a B question where every candidate has 0 votes, gives the empty answer, which scores zero (an
  empty reply holds no non-empty gold string).
- No fallback to the greedy answer, no threshold, and no gold answer read anywhere in recognize or select.

### 7.3 Scoring

- Papers: the existing score analysis (`analysis/src/analysis/score/`), with the same metrics as every other method:
  M (true names), H (made-up names), HR2, Recall = 1 - HR2, Coverage = M / (M + U). Its `papers` key scores one part
  of split v3 at a time (tune, build, test).
- PopQA: popqa's existing scoring, `popqa.evaluate.scoring.main_correct` (Mallen et al.'s containment rule on the
  reply's first line).
- Predictions store arrays of candidate ids, and each selected candidate stays traceable to its pool row and its raw
  text. One adapter (in `starts_choice.select.results`) serialises them in the candidates' original option order,
  joined with the existing joiner ("; ", `starts_choice.people.results.NAME_SEPARATOR`, the same as
  `shared_core.authorship.lists.SHOWN_JOIN`), and the existing name reader (`analysis.score.answers.read_names`)
  reads that text as it reads every other method's answer: its normalisation is kept, and the scorer is not changed.
- The source module checks the reading against the selection, position by position. The number of names read must
  equal the number of candidates selected: a name dropped, split or merged refuses the run and names the paper and
  the candidate. A name read with a different text is allowed and recorded (paper, candidate id, raw text, text
  read). Verified on Qwen3-32B's 32-start pool (people/2026-12-09_qwen3-32b_starts-all-v3c), each of its 935,827
  spellings read alone: 8 come back changed, all by a final apostrophe the reader removes from the last name of an
  answer ("Daniel Král'" is read as "Daniel Král"; also "Monica Paterno'", "V. A. Dogel'"). A check of exact text
  equality would refuse those papers; this rule records them.

Checked against origin/main: popqa's evaluate step reads a choose run as the method (`choose_tag`). Scoring a select
run there needs a new way for evaluate to read the method's answer from `popqa.select.results`; that changes the code
of an old step, not its outputs, and a test rebuilds an existing evaluate run byte for byte.

### 7.4 Comparisons

- The greedy answer is the main baseline.
- Old results of the choose step (the names question for papers, the unnumbered choice for PopQA) are compared only
  where the same pool and the same candidate ids exist. For papers the original result is the names question's 4
  orders, each order's reply scored as its own answer (analysis/src/analysis/score/sources/starts_names.py); its
  options are exact spellings, so the old option ids are spellings. A vote aggregated over those 4 replies is a new
  derived control, labelled as such, and is not the original result.
- A CPU control from the same pool, by frequency: a candidate's score is the number of distinct generations that
  wrote it, divided by K, then the same selection policy. Papers: people's `candidates` column (candidates of the
  lists run in an option that wrote that exact spelling, each once). PopQA: the length of the merge option's
  `candidates`. This asks whether recognition adds anything over counting.
- PopQA's existing order-free selector (`popqa.evaluate.selector`, best forward score) stays beside it. On the 14,267
  PopQA questions (main_answer, Qwen3-32B) it is above greedy at every K: fwd_mean +0.34, +0.45 and +0.48 points at 8,
  16 and 32 starts, while the written choice is -0.22, -0.41 and -0.91 points
  (evaluate/2026-12-15_qwen3-32b_starts-first8, -first16, evaluate/2026-12-14_qwen3-32b_starts-all, summary.csv).

PopQA's pool is used as merge made it (rules, two passes of Claude readers, merge's normal form). Its options are not
all short: 710 of the 375,388 options of the 32-start pool over the 13,068 PopQA texts have seven words or more (120
of 93,494 at 8 starts, 278 of 186,782 at 16), mostly titles and offices ("Lord Chief Justice of England and Wales").
They stay candidates as written.

## 8. Upstream binding

An input pool is bound by its run reference (`people/<date>_<model>_<tag>` or `merge/<date>_<model>_<tag>`), and the
run card records: the model id, the input files' sha256, the pool version (the tag and K), and the chain of upstream
runs (answer, judge, lists, people; or answer, judge, merge). Before anything runs, the step checks that the run is
complete, of the same model, of the same input files, and covers every question. A question with no
candidate counts as an empty pool only after the upstream run is checked to hold zero options for it; a missing row
is never read as an empty pool by itself. The two pools record zero differently: the people run writes no row for a
paper with no spelling (sparse; its run.json counts such papers in `options_per_paper.papers_by_number["0"]`: 1 paper
in people/2026-12-09_qwen3-32b_starts-first8-v3c, whose rows cover 9,107 papers), so the papers absent from its
options must equal that count and be confirmed by its lists run; the merge run writes an explicit row with an empty
`options` list (3 PopQA texts at 8 starts), so a PopQA text with no row at all is refused. Never "the newest run that looks right". The select step binds its recognize runs
the same way and refuses runs of different pools.

The concrete pool for each model and K is TBD: at e86e5224 the people runs exist for Qwen3-32B and Qwen2.5-72B only;
answer runs of other models exist without people runs. The binding rule is fixed; the list is not.

## 9. Sharding, resumption, reproducibility

- recognize is sharded by question (`--shard K/N` through `shared_core.common.shards`: questions K, K+N, ...).
- Raw rows are written batch by batch (`shared_core.common.answer_runs.batches`); a resumed shard skips the keys
  already written and answers a cut-off batch again; every resumable script takes `--accept-code-change`.
- A later step reads all shards of a run and refuses a duplicate shard, a missing shard, or a question key held twice
  or not at all (the pattern of `popqa.common.upstream.shard_runs` and `check_agree`).
- Every GPU step runs `--limit 5` as a smoke test first, its rows read by hand, then the full run.

## 10. Tests (written first)

- An empty pool, a single candidate, n < 8, n not a multiple of 8.
- B's balance: for every n from 1 to 362 (the largest people pool counted on main), every candidate appears exactly
  m times and once in each position, and no window repeats a candidate.
- A with multi-token "Yes" and "No" texts; the boundary check refuses a merging tokenizer.
- A's label checks: one-token labels give the same L_yes, L_no and label mass on the fast path and the full-sequence
  path; labels that share a first token are scored by their full sequences and the shared token is not counted twice
  in the mass; an empty label, two equal labels, or one label a prefix of the other is refused.
- At least two chat templates (Qwen3 with thinking off, and Mistral's `core/config/chat_templates/mistral_small_3_2.jinja`
  or Llama's), on the tiny model fixtures.
- Duplicate and variant spellings ("Ann Lee", "A. Lee"): two candidates and two scores; what the selection writes
  when both pass depends on the selection unit (TBD, section 12).
- Malformed and cut B replies: duplicates, out-of-range numbers, "none" mixed with numbers, a reply cut at the token
  limit, an unparseable reply; each counted as section 6 says.
- Threshold leakage: tau is fitted from tune rows only, and changing any build or test row's score leaves tau
  unchanged.
- NaN and infinite log-probabilities refused.
- Duplicate and missing shards refused; a resumed run gives rows identical to an uninterrupted one.
- The adapter: a serialised selection read back by the score analysis's reader gives the same number of names in
  the same order; a dropped, split or merged name is refused; a changed text is recorded, with the regression case of
  a final apostrophe on the last name ("Daniel Král'" read as "Daniel Král") recorded and not refused.
- Empty pools: a paper absent from a people run is accepted only when run.json's count of zero-option papers and the
  lists run confirm it, and refused otherwise; a merge row with an empty options list is an empty pool; a PopQA text
  without a merge row is refused.
- Old outputs byte-identical: an existing people, merge, evaluate and score run rebuilt with the new code compares
  equal.
- `tests/test_experiments.py` and `tests/test_architecture.py` pass.

## 11. C: paused

Scheme C (recognition contrasted against control questions) is paused by the user. It is not part of this draft, and
nothing in the architecture depends on it. The registry in `shared_core.recognition.registry` leaves room for a
later method as one more module and one more line.

## 12. Open

- Prompt wording and few-shot examples for A and B, on both tasks (TBD; the agreed constraints are in sections 5
  and 6).
- The cut-off of a low label mass in A (TBD).
- The selection unit for papers: one spelling or one person (TBD). Facts: Qwen3-32B's 32-start pool
  (people/2026-12-09_qwen3-32b_starts-all-v3c) holds 935,827 spellings of 822,498 persons (the people step's
  `person`: a matcher heuristic, spellings matched at levels L1-L4 either way round with swap and surname-first
  rescues, read from the pool alone; not a true identity); 77,536 persons have two or more
  spellings. The scorer (shared_core.authorship.metrics.panel) counts a second spelling of a matched true author as a
  made-up name: true list Kaiming He; Jian Sun; Xiangyu Zhang, answer "Kaiming He; K. He; Jian Sun" gives M 2, H 1
  (run on the panel); exact repeats are removed before scoring (starts_choice.evaluate.results.names_once), other
  spellings are not. In B's windows over spellings (seed 42, the scheme of section 6), 9.2% of windows hold two
  spellings of one person, 1.3% of the slots. Whichever unit is chosen applies to every method compared on the same
  pool, the frequency control and the old results included.
- Which pool runs each model and K binds to, as new runs arrive (TBD).
- Where the answer-reading rules live so that the threshold fit and the score analysis share one copy (TBD; 7.1).
- The source module's name in the score analysis (TBD).
- C: paused.
