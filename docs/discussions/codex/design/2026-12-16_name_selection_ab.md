# Selecting true answers from the model's own candidate pool by recognition (schemes A and B)

The 2026-12-17 implementation covers recognition and selection for Paper Author and PopQA.
Dated input runs refer to existing candidate pools. Section 9 lists the four Qwen3-32B smoke jobs.
Each job exercises recognition only. Full runs and selection on validation remain separate steps.
Section 12 records decisions to revisit after stage 2.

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

### Execution order

1. Lock the existing candidate runs, prompts and scoring conventions. Build no new candidate pool.
2. Run A and B independently, one score per displayed spelling or answer. Save the candidate-to-source
   mapping, prompt version, scores and raw replies needed to replay selection. Complete the initial
   spelling-level selection and validation before considering any person-level change. Do not implement
   a person-level selector or a new extractor in this phase.
3. Revisit the questions in section 12 using validation results. Freeze selection before reading test
   outcomes. Neither a diagnostic nor a new threshold requires another model run on unchanged inputs.

## 2. File architecture

One shared kernel in the core, and thin steps in each experiment. An experiment imports only shared_core and itself
(structure.md section 6); nothing in the core branches on the dataset. Existing evaluation steps also read the new predictions. Earlier results stay unchanged.

### 2.1 The core: `core/src/shared_core/recognition/`

- `__init__.py`: the package's purpose, as every core folder has.
- `schema.py`: the record types and names. `Candidate` (question id, candidate id, the text shown, the candidate's
  0-based place in its pool), `Question` (question id, the fields a prompt template fills, its candidates in pool
  order; it refuses a candidate of another question, places out of order and a candidate id held twice). Also
  `METHOD_NAMES`, `REPLY_FORMATS` (`multi`, `single`), `WINDOW_STATUSES` and `VOTING_STATUSES` (section 6.2). There is
  no score record type: each method's raw row is described by its `ROW_COLUMNS`.
- `registry.py`: method name to module path, `METHODS = {"binary": "shared_core.recognition.binary", "comparative":
  "shared_core.recognition.comparative"}`, imported on use by `method(name)`; an unknown name is refused. A new
  method is one new module and one line here (code.md: variants are one file each plus one registry line).
- `binary.py`: scheme A. `items` (one item per candidate, question order then place order), `score_rows` (the rendered
  prompts the experiment passes in, read through `llm/continuation.py`, one raw row per candidate) and `scores`.
- `comparative.py`: scheme B. `check_shown` (the preflight of section 6), `budget`, `generate_windows`, `parse_reply`
  (reply format `multi` or `single`) and `vote_scores` (votes / m per place). The experiment renders the window
  prompts from the windows `grouping.schedule` gives.
- `grouping.py`: B's window schedule (section 6): `schedule`, `seed_int`, `windows`, and the counts `appearances` and
  `companions`. Pure functions of n, the group size, the seed, the question key and K.
- `selection.py`: pure selection functions given scores and policy values: `threshold` (every candidate with score
  >= tau; with vote counts, a candidate with no vote is never selected), `tie_digest` and `top1` (the highest score,
  exact ties broken by the digest of section 7.2). No model, no gold answers, no file access.
- `settings.py`: the method keys of a recognize experiment file (`METHOD_KEYS`, `check_method_settings`), one rule for
  both experiments: every key of the method required, a key of the other method refused.

The prompt texts are not in the core. Each experiment keeps its prompt files under its own `config/prompts/`, renders
the prompts itself and passes them to the core. The reply format (multi-select or single) is a config value, not a
dataset branch.

### 2.2 The core: `core/src/shared_core/llm/continuation.py`

The log-probability of fixed answer continuations after a chat-templated prompt: A's readout. `label_logps_batch`
takes the rendered prompts and the labels and returns, per prompt and label, the token ids, the log-probability of
every label token and their sum, the top next tokens at the first answer position and the sha256 of the prompt's token
ids (`prompt_sha256`). `check_labels` and `check_boundary` (section 5) run on every prompt before the first forward.
Rows are left-padded with position ids from the mask, and only the last positions' logits are computed. NaN or
infinite values are refused (`scoring.NonFiniteProbabilityError`), as `llm/scoring.py` does for letters.

The older relatives stay as they are, since their steps are not changed: `score_spans` in
`starts_choice/src/starts_choice/answer/generate.py`, its copy in `popqa/src/popqa/common/decoding.py` (copied by the
user's decision of 2026-12-09), another in `experimental/src/experimental/reverse_score/continuation.py`, and
`sequence_logps` in `core/src/shared_core/llm/preference.py`. `continuation.py` is the core home that code.md's reuse
rule asks for now that two experiments need it.

### 2.2a The core: one answer reader (`core/src/shared_core/authorship/metrics/answers.py`)

The final-answer reading rules moved here unchanged from `analysis.common.replies` (`without_answer_prefix`,
`is_none`), `starts_choice.evaluate.results` (`names_once`) and `analysis.score.answers` (`read_names`,
`score_answer`, `METRICS`, `NO_VALUE`); those modules import them back under the same names, so a step of an
experiment (the select step's fit) and the score analysis read an answer the same way. Two helpers of section 7.4 are
new: `matched_gold_indices` (the true-author rows behind M) and `transitions` (retained, recovered, lost). They rest on
two small read-only helpers: `Scorer.match_rows` in `recall.py` (the matcher's `gt_index` of each strong pair) and
`matched_rows` in `panel.py` (the answer cleaned exactly as `panel` cleans it). Nothing in the vendor matcher changes.
A parity test (`core/tests/authorship/metrics/test_answers.py`) holds, as literals, outputs the analysis functions
gave before the move. The model's greedy baseline moved the same way, unchanged, from `starts_choice.evaluate.pipeline`
to `starts_choice/src/starts_choice/common/greedy.py`, because the select step needs it too.

### 2.3 starts_choice (papers)

- `starts_choice/src/starts_choice/recognize/`: `__init__.py`, `README.md`, `experiment.py` (the experiment file's
  keys and its pools table, `pool_ref`), `prompts.py` (the template file, its placeholders, the chat rendering),
  `candidates.py` (the papers' people options turned into `Question` and `Candidate` records), `passes.py` (each
  method's items and the function that answers one batch, through the registry), `pipeline.py` (`run_recognize`: the
  bound pool, the preflight, the run card, the batches) and `results.py` (files, columns, the loader `load_scores`, the
  run's README).
- `starts_choice/src/starts_choice/select/`: `__init__.py`, `README.md`, `calibration.py` (the threshold fit of
  section 7.1), `adapter.py` (selected options to the answer text, read back: section 7.3), `pipeline.py` (CPU:
  `run_select`, scores to selections, the frequency control of section 7.5) and `results.py` (the file, columns, the
  writer, the loader `load_predictions`, the run's README).
- `starts_choice/src/starts_choice/common/pool_binding.py` (`bind_people_pool`, `pool_k`: section 8, shared by
  recognize and the select step's frequency control) and `common/greedy.py` (`greedy_baseline`, section 2.2a).
- Candidates are read only through `starts_choice.people.results.load_options(ref)`, called by `bind_people_pool`
  with the run reference of the experiment file's pools table (never `people.results.run_of_tag`). It refuses an
  incomplete run or rows out of order. One people option is one spelling, nothing merged; its number within the
  paper (from 1) is the candidate id, and its 0-based index the place.
- `scripts/recognize/run.py`, `scripts/select/run.py`; `tests/recognize/test_*.py`, `tests/select/test_*.py`,
  `tests/common/test_pool_binding.py`, `tests/common/test_greedy.py` mirroring src;
  `config/experiments/recognize_binary_v1.yaml`, `recognize_comparative_v1.yaml`, `recognize_comparative_v2.yaml`
  (one file per method and prompt version for every model and K) and `select_v1.yaml` (one file for every model, K and
  method); the prompts `config/prompts/recognize_binary_v1.txt`, `recognize_comparative_v1.txt` and
  `recognize_comparative_v2.txt`; the smoke job specs `jobs/recognize_binary_smoke.job` and
  `jobs/recognize_comparative_smoke.job` (section 9; B's runs the v2 file).

### 2.4 popqa

- `popqa/src/popqa/recognize/`: `__init__.py`, `README.md`, `prompts.py` (the template file, its fields filled in
  one pass of replacement, never `str.format`, the chat rendering), `pipeline.py` (`run_recognize`, with the
  experiment file's checks in `load_settings`) and `results.py` (files, columns, the loader `load_scores`, the run's
  README).
- `popqa/src/popqa/select/`: `__init__.py`, `README.md`, `policy.py` (one text's pick: top1, the zero-vote kinds,
  the frequency rows), `pipeline.py` (`run_select`) and `results.py` (the file, columns, the loader
  `load_predictions`, the run's README). No calibration: PopQA has no threshold.
- `popqa/src/popqa/common/pool_binding.py` (`bind_pool`: section 8) and `common/pool_candidates.py` (`popqa_texts`,
  `pool_rows`, `to_questions`).
- Candidates are read only through `popqa.merge.results.load_options`, called by `bind_pool`. A merge option
  (`option`, `text`, `normal`, `candidates`, `spellings`) is one candidate; `(text_id, option)` is its id. A pool keeps
  `option`, `text` and `normal` of each option; the options must be numbered 0, 1, ... in order, so an option's number
  is also its place.
- Questions come from `popqa.common.questions.load_questions` and `method_view` (`popqa_texts`); select never reads
  gold answers.
- Scoring stays in popqa's evaluate step, the one step that reads the gold answers (section 7.3); evaluate now also
  reads a select run as the method (`select_run`) and then writes `transitions.csv`.
- Scripts `popqa/scripts/recognize/run.py` and `popqa/scripts/select/run.py`; tests in `popqa/tests/recognize/`,
  `popqa/tests/select/` and `popqa/tests/common/` (pool binding, pool candidates); the experiment files
  `config/experiments/recognize_binary_v1.yaml`, `recognize_comparative_v1.yaml`, `recognize_comparative_v2.yaml` and
  `select_v1.yaml`; the prompts `config/prompts/recognize_binary_v1.txt`, `recognize_comparative_v1.txt` and
  `recognize_comparative_v2.txt`; the smoke job specs `jobs/recognize_binary_smoke.job` and
  `jobs/recognize_comparative_smoke.job` (B's runs the v2 file).

`popqa.merge.results.load_options` takes a run folder (Path), not a run reference, so `bind_pool` resolves the
reference first (`shared_core.common.runs.resolve_run`). Merge options are numbered from 0
(most candidates first); people options from 1. The popqa runs hold 19,865 questions with 18,647 distinct texts over
four files (PopQA plus LongTailQA's three parts), keyed by text id (the qid of a text's first question). PopQA's own
file is 14,267 of those rows, with 13,068 distinct question texts (counted on popqa/data/inputs/test.tsv; every one of
them has a row in the merge runs of 8, 16 and 32 starts). Whether LongTailQA's 5,598 other rows join later is the user's call; this draft covers
the 14,267.

### 2.5 analysis

- `analysis/src/analysis/score/sources/recognition_select.py` and one line in `sources/__init__.py`
  (`SOURCES`). The module states `KIND`, `KEYS`, `check_section`, `FINAL_ANSWER` (`answers.NO_READER`: the answer is
  built by code, no reader) and `load(spec, model)`, as every source does, and also `run_tag` (the run's tag gets the
  select run's own tag), `gold_flags` and `TRANSITIONS = True` (the extra output of section 7.4). Its section keys:
  `folder`, `inputs`, `select_run` (null in the file, named on the command line) and `pools` (per model, the people
  runs the recognize step binds). It refuses a select run of another model, of a pool not named for the model, of
  other input files, or that does not hold exactly the table's papers with their part and author block.
- It reads predictions only through `starts_choice.select.results.load_predictions` inside
  `analysis.common.experiment.reading("starts_choice")`. One answer per paper (orders 1), like `starts_pool`.
- Baseline as the score analysis already has it: kind `inputs` (the stored Step 1 greedy answer) for Qwen3-32B,
  `answer_runs` (candidate 0 of the same answer runs) for any other model. The experiment file
  `analysis/config/experiments/score_recognition_v1.yaml` gives it per model (`baseline: {by_model: ...}`).
- The score pipeline gained three command-line overrides, `--model`, `--select-run` and `--papers` (build, tune or
  test), recorded in the run's settings (`overrides`); with `--papers` the part is added to the run tag. A source that
  declares `TRANSITIONS` also writes `transitions.csv` (section 7.4); every other source's run is as before.

Each new step gets its README, `__init__.py` and mirrored tests, and passes `tests/test_experiments.py` and
`tests/test_architecture.py` (no file over 300 lines, no folder over 10 files without a recorded reason).

## 3. Configuration

Every setting is in the experiment YAML or on the command line; the code holds no second default (code.md).

There is one recognize file per method per experiment (`recognize_binary_v1.yaml`, `recognize_comparative_v1.yaml`
in starts_choice and in popqa), serving every model and K. Its `pools` table maps a model (a key of
`core/config/models.yaml`) to K (8, 16, 32) and K to the exact pool run reference (`people/...` for papers,
`merge/...` for PopQA); the command line's `--model` and `--k` pick the entry, and `--shard` and `--limit` pick the
part of the run. The file has no `model`, `first_candidates` or `shards` key. Its keys:

- Shared, starts_choice: `description`, `step` (`recognize`), `method` (`binary` or `comparative`), `version` (`v1`,
  part of the run folder's name), `prompt` (the template file), `papers` (the input files, in the people runs' order),
  `pools`, `batch_size`. Shared, popqa: `description`, `step`, `method`, `tag` (`v1`), `pools`, `prompt`, `batch_size`
  (the input files are popqa's fixed ones).
- Scheme A: `labels` (`{"yes": "Yes", "no": "No"}`; the keys are quoted, since YAML reads a bare yes or no as true or
  false) and `top_k` (20, the next tokens stored at the first answer position). `batch_size` (64) counts forward rows:
  one row per prompt on the fast path (both labels one token), one per prompt and label otherwise.
- Scheme B: `group_size` (8), `seed` (42), `reply_format` (`multi` for papers, `single` for PopQA), `empty_reply`
  (`NO_MATCH`), `reply_margin_tokens` (16). `batch_size` counts windows per generation pass (32 for papers, 64 for
  PopQA; estimates, not measured).

The method keys are checked by `shared_core.recognition.settings` (every key of the method required, a key of the
other method refused); the shared keys and the pools table by each experiment. The prompt file's sha256 is recorded
in the run's settings.

A select file: starts_choice `select_v1.yaml` names `description`, `step`, `tag` (`select-v1`), `papers`, `policy`
(`threshold`), `folds` (5), `fold_seed` (42) and `h_at_most` (`greedy`); popqa `select_v1.yaml` names
`description`, `step`, `tag` (`v1`), `policy` (`top1`) and `seed` (42). The recognize run is named on the command
line (`--scores <ref> --shards N`), or the pool for the frequency control (`--frequency <ref>`). The score analysis
reads `analysis/config/experiments/score_recognition_v1.yaml` (section 2.5).

Switching model is a command-line choice when the pools table holds the model, and adding a model or a pool is a line
of YAML, no code change; a model's loading rules come from its `core/config/models.yaml` entry
(`shared_core.llm.loading.loading_of`). Validation is strict: a key missing, unknown or out of range, a model or K
outside the pools table, a duplicate question or candidate, or an input of another model refuses the run. No silent
fallbacks.

## 4. Full-scale scope (proposed, not run)

- Papers: all 9,108, every K in {8, 16, 32}, every model whose people runs exist for that K.
- PopQA: all 14,267 qids, every K in {8, 16, 32}, every model whose merge runs exist. Inference is shared over the
  13,068 distinct question texts (the popqa runs are keyed by text id; the recognize step asks each text once), and
  every output row of select is restored per qid, in PopQA's file order.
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
  token twice); and the top-k next tokens at the first answer position (`top_k` 20, each [id, text, probability]), so
  a model that wants to write something else is visible. As implemented these are the columns of one row per
  candidate (`binary.jsonl.gz`: `prompt_sha256`, `label_ids`, `token_logps`, `l_yes`, `l_no`, `score`, `label_mass`,
  `top_tokens`, with the paper or text id, the candidate id, its text and the batch index; starts_choice adds the
  place); the top tokens are a column of that row, not a separate file.
- Store label mass as a continuous diagnostic. Report its distribution per model and inspect the lowest
  values during validation. There is no filtering, new generation or score adjustment based on this value.
- No supervised probe on hidden states, no hidden states stored by default, and no subtraction of a question's mean
  score (a question with one candidate would always score 0).
- Cache and reuse across K only when the model, the chat template, the exact rendered token ids and the readout are
  all identical; the key is their hashes, never an option index. PopQA's smaller pools hold 57 question-candidate
  pairs that the 32-start pool lacks (counted in the discussion; not re-counted here), so a smaller pool is never a
  slice of the larger one by index. As implemented there is no cache: each K is its own run, every candidate scored.
- As implemented, the prompt is one user message rendered by `render_chat` (starts_choice through
  `mc_messages`), ending where the answer begins. starts_choice fills `{title}`, `{year}` and `{candidate}` with
  `str.format` after checking each placeholder appears once; popqa fills `{question}` and `{candidate}` in one pass of
  replacement, so braces in a question or candidate are sent as written. The question carries the title and year (or
  the PopQA question) only, never a gold answer.

Agreed constraints on the prompt: it follows the form of starts_choice/config/prompts/mc_write_names_v2.txt and
popqa/config/prompts/choose_answer.txt (a role, the task in one sentence, the rules of the reply, few-shot examples,
then "Now, answer the following question:" and "Answer:"); not every existing prompt has this form. The
examples hold as many Yes as No, and do not teach that a famous name is a Yes: a less known true author answered Yes
and a famous person who is not an author answered No. Every example comes from outside the data, checked by
normalised title (papers) or subject (PopQA) before use. The three titles of the names prompt
(starts_choice/config/prompts/mc_write_names_v2.txt) are not among the 9,108; the title "Why men are at higher risk
for hepatocellular carcinoma?" of core's mc_recognition.txt and gen_select's mc_select.txt is, so it is not used.

The versioned prompt must include these task instructions and demonstrate both labels. Each example uses
the same fields as the query. The assistant starts directly after the chat template's response boundary.
No matching rules, answer keys for the query or evaluation instructions appear in any inference prompt.

- Papers. "You are an academic assistant. Determine whether the candidate is one of the authors of the
  paper identified by its title and publication year. Answer Yes if so and No otherwise. Write only Yes
  or No." Show title, year, candidate name and answer. Use Deep residual learning for image recognition
  (2016) with Kaiming He (Yes) and Geoffrey Hinton (No), then Attention is all you need (2017) with
  Kaiming He (No) and Llion Jones (Yes).
- PopQA. "You are a factual question-answering assistant. Decide whether the candidate is a correct
  answer to the question. More than one answer may be valid. Judge the given candidate independently.
  Write only Yes or No." Use the author of Moby-Dick with Herman Melville (Yes) and Nathaniel Hawthorne
  (No), then the largest ocean with Atlantic Ocean (No) and Pacific Ocean (Yes).

## 6. Scheme B: comparative recognition in balanced groups

Agreed:

- For a question with n > 0 candidates, m = min(n, 8). A fixed permutation P of the n candidates and m distinct
  offsets d_0 .. d_{m-1} in [0, n) are drawn from one generator seeded by SHA256 of the config seed (42), the
  question key and K. For PopQA the question key is the text id, so every qid of one text gets the same windows.
  As implemented (`grouping.schedule`): `random.Random` seeded by the first 8 bytes, big-endian, of the sha256 of the
  compact JSON [seed, question_key, K] (literal Unicode), then P = `rng.sample(range(n), n)` and the offsets =
  `rng.sample(range(n), m)`, in that order. For papers the question key is the paper id.
- There are n windows. Window i shows at position j the candidate P[(i + d_j) mod n], for j = 0 .. m-1.
- So every candidate appears exactly m times, once in each position; the m candidates of a window are distinct because
  the offsets are; there is no tail group and no candidate is borrowed from another question.
- n = 0 is an explicit empty result (a row that says so), never a missing row.
- For a paper, show the group as unnumbered names. A reply can select any subset, including the empty set.
  For PopQA show unnumbered answers and request one or zero, even if several answers are correct. Only
  internal records use option IDs. The model copies the displayed text. It never writes an index.
- The reserved reply `NO_MATCH` means the model chooses no option in this group. Preflight rejects an
  option that collides with the reserved reply, duplicate display texts, or a paper name containing a
  semicolon. A literal `None` can be an answer. On the Qwen3-32B PopQA inputs it appears in 1, 2 and 5
  options at K of 8, 16 and 32 respectively. Do not use the refusal reader to parse votes.
- As implemented, the preflight (`comparative.check_shown`) runs on every question's whole pool before the run folder
  is made (a window shows a subset of its pool) and also refuses an empty text and a text with outer whitespace (a
  reply is compared after its outer whitespace is stripped); the semicolon check applies to the `multi` format only.
  Papers show a window's names on one line joined by "; " (`Candidate names: ...`), PopQA one candidate per line
  (`Candidate answers:`), both in window order.

### 6.1 Prompt and decoding

- Paper instruction. "You are an academic assistant. Given the title, year and candidate names, select all
  authors of this paper from the candidates. Order is random. Copy each selected name exactly as shown, once,
  in the order shown. Separate names with a semicolon and a space. If you select nobody, write NO_MATCH.
  Write nothing else." Show the same title, year, candidate names and answer fields in the examples and
  query. Demonstrate multiple, single and zero selections in different positions.
- PopQA instruction. "You are a factual question-answering assistant. Select the candidate answer you are
  most confident answers the question correctly. More than one may be correct. Copy exactly one candidate
  as shown. If you select no candidate, write NO_MATCH. Write nothing else." Demonstrate a single answer,
  a choice between two valid alternatives and a group with no match.
- PopQA B prompt versions. v1 (`recognize_comparative_v1.txt`, tag v1) follows the house form and ends the query with
  "Answer:". Its Qwen3-32B smoke run, recognize/2026-12-17_qwen3-32b_comparative-k8-v1-smoke5, wrote 21 of 33 replies
  as "Answer: <exact option>" (the other 12 were bare exact options); the strict parser reads those invalid, and the
  parser stays strict (section 6.2). v2 (`recognize_comparative_v2.txt`, `recognize_comparative_v2.yaml`, tag v2,
  2026-12-17) keeps v1's task sentences and examples, adds the reply rule ("only one candidate, copied exactly as
  shown, or NO_MATCH; no "Answer:" or any other label, no quotes, no explanation"), shows each example's reply on its
  own line exactly as it must be written, and ends the query with the candidate list. PopQA B runs use v2; v1 and its
  smoke run stay as they are. The v2 smoke run, recognize/2026-12-17_qwen3-32b_comparative-k8-v2-smoke5, read 33 of 33
  windows valid with no "Answer:" label; PopQA B's full runs use v2.
- Paper B prompt versions. v1 (`starts_choice/config/prompts/recognize_comparative_v1.txt`, version v1) ends the query
  with "Answer:". Its Qwen3-32B smoke run, starts_choice recognize/2026-12-17_qwen3-32b_comparative-k8-v1-smoke5, wrote
  165 of 197 replies as "Answer: <names>", so each first name was unmatched and 164 windows were partial; after the
  label the names were exact in 196 of 197 (one window named a person not shown). v2
  (`recognize_comparative_v2.txt`, `starts_choice/config/experiments/recognize_comparative_v2.yaml`, version v2,
  2026-12-17, commit ea704973) keeps v1's task sentences and examples, adds the reply rule ("only the selected names,
  each copied exactly as shown, separated by "; ", or NO_MATCH; no "Answer:" or any other label, no quotes, no
  explanation"), shows each example's reply on its own line exactly as it must be written, and ends the query with the
  candidate names. Paper B runs use v2 once its smoke run is accepted; v1 and its smoke run stay as they are. The
  parser is the same strict one on both tasks. Each model's B runs are accepted on the version they actually ran.
- Use versioned few-shot templates with out-of-data examples checked offline. The prompt contains no
  evaluation, tie-breaking, partition or frequency information. Log the template digest per run.
- Use greedy decoding. Stop immediately at the model's configured end-of-turn or EOS. Compute a per-window
  guard in the actual response context using the model's tokenizer. For Paper budget the full group joined
  in display order by `; `. For PopQA budget the longest one of the displayed options. Take the larger of
  that token count and the count for `NO_MATCH`, then add the configured margin (initially 16 tokens,
  including room for the stop token). Verify that the prompt plus budget fits the context before inference.
  Do not clip the prompt or candidates. Group batches by budget or stop each sequence individually. Record
  the actual budget, token IDs, log probabilities, decoded text and stop reason. A guard hit is truncation.
- As implemented (`comparative.budget`, `comparative.generate_windows`): the stop ids are the union of the model's
  EOS ids (its generation config's `eos_token_id` and the tokenizer's EOS) and the chat template's end-of-turn tokens
  (`turn_end_ids`: the token after a final answer and the one after an answer another turn follows); starts_choice
  records them in the run card (`stop_ids`). Decoding is plain greedy whatever the model's generation config holds:
  `do_sample=False`, the sampling values None and `repetition_penalty` fixed at 1.0 (Qwen2.5-72B-Instruct's config
  sets 1.05). Before any inference a window whose prompt tokens plus budget exceed the model's context
  (`max_position_embeddings`, read from the text config when the top-level config has none, as for Mistral3; a
  model with neither is refused) is refused. Rows are batched in order of budget, at most `batch_size` a batch, and a
  batch is closed early so that its padded width (its longest prompt plus its largest budget) stays within the
  context. Each row is cut at its own budget and at its first stop id (the stop token not kept), so a reply does not
  depend on its batch. A reply that reaches its
  budget before a stop token has finish reason `length` and status `truncated`. Each window row stores the members,
  their candidate ids (papers), the shown texts, `prompt_sha256`, `budget`, `text`, `token_ids`, `token_logps`,
  `finish_reason` and the parse (`status`, `picked`, `unmatched`, `repeats`); starts_choice also stores
  `prompt_tokens`.

### 6.2 Reply mapping and votes

- Preserve the raw reply. Remove only the chat framing and outer whitespace. A standalone `NO_MATCH` is a
  valid abstention. An empty reply, truncation, or mixing the marker with other items is invalid and earns
  no votes. Failed inference or a missing window is an incomplete run, never an abstention.
- Paper splits on semicolons only and strips whitespace around fields. Within a normally terminated reply,
  each exact in-window name earns one vote at most. Log repeats and unmatched fields. A mixed reply with
  valid and unmatched fields retains only the exact votes and is flagged partial. No exact hit is invalid.
- PopQA treats the full reply as one field, including punctuation and commas. Only one exact match counts.
  Neither task rewrites case, initials, periods, accents, apostrophes or internal whitespace. No L4 matching,
  alias lookup, reader model or new candidate. Return the original option ID for each exact match.
- Score each option by votes divided by its m scheduled appearances. Invalid and abstaining windows remain
  in the denominator. Record per-window membership, order, status, parsed IDs and unmatched text. Report
  distinct companion counts, invalid, partial, truncated and abstention rates, ties and zero-vote rates.
  Distinguish immediate empty output from an explicit abstention on both tasks. During the smoke run
  count legacy "none"/"None" replies, literal "None" options, and near misses from trailing punctuation
  without repairing them. The abstention marker differs from the old Names prompt.
  The first run uses one balanced schedule. No additional rotations or second model pass.
- As implemented (`comparative.parse_reply`, `vote_scores`): a window's status is one of `valid`, `partial`,
  `abstain`, `empty`, `truncated`, `mixed` (the marker beside other fields) or `invalid` (no exact hit); only `valid`
  and `partial` windows vote. `vote_scores` refuses a missing or duplicate window, a window that is not m distinct
  places, a place not shown exactly m times, and a picked position outside the window or picked twice; it also
  computes each place's distinct companions. Stored per window: the status, the picked positions, the unmatched
  fields and the repeats; a starts_choice run card counts the windows by status. The status rates and companion
  counts are not yet reported by any step; popqa's evaluate reports the zero-vote kinds (section 7.4).

Example for three candidates a, b and c with P = (b, c, a) and offsets (0, 2, 1). The windows are
(b, a, c), (c, b, a) and (a, c, b). Each candidate occupies each position exactly once.

## 7. Selection and evaluation, kept apart

### 7.1 Papers: a threshold fitted on validation only

- Use every spelling with score >= tau. For B also require at least one vote, even if tau is zero. Ties at tau are taken whole. Selecting nobody is allowed.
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

As implemented (`starts_choice.select.calibration`, `select.pipeline`): `block_folds` shuffles the tune papers'
author blocks by `fold_seed` (from their sorted ids), then deals them largest first, each to the fold with the fewest
papers so far; a block is never split. `paper_curve` gives one paper's selection and (M, H) at each of its distinct
scores, plus "select nobody"; `fit_tau` sweeps the taus from the highest down and keeps the best under the budget
(select nobody counts as the highest tau); `calibrate` fits per held-out fold on the other folds, then refits on all of
tune. The reading rules are shared through the core (section 2.2a): M, H and the greedy answer's H come from
`shared_core.authorship.metrics.answers.score_answer`, the score analysis's own reader and panel call, on the
adapter's text (section 7.3); the greedy answer comes from `starts_choice.common.greedy.greedy_baseline` (the inputs'
stored answer for Qwen3-32B, candidate 0 of the answer runs the lists run read for any other model). Only the tune
papers' true authors are read. A tune paper's prediction row holds its fold and out-of-fold tau, a build or test
paper's the frozen tau; run.json holds the calibration (the refit, and per fold its tau, training M, H and budget, and
the held-out M and H). The select run refuses input files without a tune paper.

### 7.2 PopQA

- Both methods return one answer for every nonempty pool. Use the largest score. Among exact ties take
  the smallest SHA-256 digest of the UTF-8 encoding of the compact JSON array [seed, text_id, normal],
  with literal Unicode and no separator whitespace. Use one fixed seed for both methods and all K.
  Do not use option order, frequency, Greedy, golds or any other signal to break ties.
- B can abstain within a group. If the entire pool ties at zero, the same rule makes a reproducible
  guess. Mark it explicitly. Report the count and accuracy of positive-vote and zero-vote cases separately.
  Within zero-vote cases distinguish all valid abstentions, mixed abstentions and invalid replies, and
  no valid replies at all. Never interpret a guessed hit as evidence of recognition.
- A confirmed empty pool alone gives an empty prediction scored zero. A missing record is an error.
  Restore each text's selection to all original qids before evaluation.
- As implemented (`popqa.select.policy.pick` over `shared_core.recognition.selection.top1`): scheme A's score is
  L_yes - L_no, scheme B's votes / m; a tie among options with equal normals is refused (no rule would decide). A
  zero-vote pool of B is picked by the digest and marked `guessed`, with its kind in `zero_vote`: `all_abstain` (every
  window a valid NO_MATCH), `abstain_and_failed` (some NO_MATCH, the others empty, truncated, mixed or invalid) or
  `all_failed` (no valid reply). Rows that do not cover the pool exactly are refused. The predictions
  (`predictions.jsonl.gz`, one row per PopQA qid in PopQA's file order) hold the qid, text id, method, K, n_options,
  the picked option, its text and normal, top_score, n_tied, tie_broken, guessed, empty_pool and zero_vote.

### 7.3 Scoring

- Papers: the existing score analysis (`analysis/src/analysis/score/`), with the same metrics as every other method:
  M (true names), H (made-up names), HR2, Recall = 1 - HR2, Coverage = M / (M + U). Its `papers` key scores one part
  of split v3 at a time (tune, build, test).
- PopQA: popqa's existing scoring, `popqa.evaluate.scoring.main_correct` (Mallen et al.'s containment rule on the
  reply's first line).
- Predictions store arrays of candidate ids, and each selected candidate stays traceable to its pool row and its raw
  text. One adapter (`starts_choice.select.adapter`) serialises them in the candidates' original option order,
  joined with the existing joiner ("; ", `starts_choice.people.results.NAME_SEPARATOR`, the same as
  `shared_core.authorship.lists.SHOWN_JOIN`), and the existing name reader (`read_names`, now in
  `shared_core.authorship.metrics.answers` and imported back by `analysis.score.answers`) reads that text as it reads
  every other method's answer: its normalisation is kept, and the scorer is not changed. A select row
  (`predictions.jsonl`, one per paper) holds the paper id, part, author block, fold, tau, n_options, `selected` (the
  option numbers, ascending), `names` (their spellings), `text` (the names joined) and `changed`.
- The reading is checked against the selection, position by position, twice. The adapter (`read_back`) reads the
  joined answer, not each spelling alone: the joined read count must equal the selected count, else the select run is
  refused, naming the paper and the first option whose prefix of the answer reads as another number of names. A name
  read with a different text is allowed and recorded as `{paper_id, candidate, raw, read}` in the row's `changed`.
  Before the fit, a `pool_reading` preflight reads every paper's whole pool joined as one answer and records, in the
  select run card, the papers whose pool reads as another number of names than it has options (recorded, never
  refused), so a selection the adapter would refuse is visible up front. The score source re-checks the same rule:
  the selected ids each once and ascending, as many as their spellings, the text equal to the spellings joined, and
  the joined read count equal to the selected count; a dropped, split or merged name refuses the score run and names
  the paper and the candidate, and changed texts are recorded in its settings (`changed_texts`). Verified on
  Qwen3-32B's 32-start pool (people/2026-12-09_qwen3-32b_starts-all-v3c), each of its 935,827
  spellings read alone: 8 come back changed, all by a final apostrophe the reader removes from the last name of an
  answer ("Daniel Král'" is read as "Daniel Král"; also "Monica Paterno'", "V. A. Dogel'"). A check of exact text
  equality would refuse those papers; this rule records them.

popqa's evaluate step reads either a choose run (`choose_tag`, `choose_shards`) or a select run (`select_run`: its
reference) as the method; an experiment file naming both, or neither, is refused. With a select run it reads the
predictions through `popqa.select.results.load_predictions`, refuses one of another model or pool, or that does not
hold exactly the PopQA questions of the scored texts, and turns each pick into the method's one answer
(`evaluate.method.select_answers`: kind `scored` for scheme A and the frequency control, `voted` or `guessed` for
scheme B, or `empty_pool`; the pick checked against its text's merge options, and a guess of a method that does not
vote refused); only PopQA's questions are scored, and each question row also holds `method_guessed`,
`method_zero_vote` and its `transition`. This changes the code of an old step, not its outputs: a test rebuilds a choose-based evaluate on a tiny
chain and compares it byte for byte with digests taken before the change.

For papers, the score analysis runs one part of split v3 at a time with
`python analysis/scripts/score/run.py --exp score_recognition_v1.yaml --model <model> --select-run select/<run id>
--papers <part>`; the run tag is `recognition-v1-<the select run's tag>-<part>`.

### 7.4 Retained, recovered and lost answers

Use the same final-answer reader and same strong one-to-one pairs used for M. Expose the existing
`gt_index` from those pairs through a read-only scoring helper. No change to the vendor matcher, the L4
cutoff, the treatment of L5 or the order of matching. For each paper form G (Greedy matched gold row
indices) and S (selected answer matched gold row indices). Save the following sets and their counts in
the analysis output only. Do not collapse equal names at different indices.

- Retained = intersection of G and S.
- Recovered = S minus G.
- Lost = G minus S.

Assert retained + lost = Greedy M, retained + recovered = method M, and recovered - lost = delta M on
each paper. Flag gold records with repeated strings or ambiguous surname/initial matches and report the
counts on those papers separately. Indices reflect scorer assignments, not verified identity. PopQA
uses the analogous correct-to-correct, incorrect-to-correct and correct-to-incorrect transitions per qid.
Keep these outcomes separate from inference. The published scoring definitions stay fixed.

As implemented for papers: `matched_gold_indices` (core, section 2.2a) gives G and S from the same reading and panel
call as M; the score pipeline's `transition_row` checks the three identities on every paper and refuses the run when
one fails. `transitions.csv` (score runs of the `recognition_select` source only) holds one row per paper: part,
citation bin, both M, the retained, recovered and lost rows as lists and their counts, and the flags `gold_repeated`
(a string of the true list held twice or more) and `gold_same_initial` (two different true names with one surname and
first initial). run.json `transitions` sums the counts over all papers, the papers with each flag, and the unflagged
papers. As implemented for PopQA: evaluate's `transition` per question (`correct->correct`, `incorrect->correct`,
`correct->incorrect`, `incorrect->incorrect` on main_answer; none while the judge left the direct answer unsure), and
`transitions.csv` per group, labelled by the select run's method: questions, resolved, the four transitions; for A
and the frequency control the scored picks, for B the voted picks and each zero-vote kind (`all_abstain`,
`abstain_and_failed`, `all_failed`), each with how many are correct (the columns of the other method left empty); and
the empty pools. A select run holding picks of more than one method is refused.

### 7.5 Comparisons

- The greedy answer is the main baseline.
- Old results of the choose step (the names question for papers, the unnumbered choice for PopQA) are compared only
  where the same pool and the same candidate ids exist. For papers the original result is the names question's 4
  orders, each order's reply scored as its own answer (analysis/src/analysis/score/sources/starts_names.py); its
  options are exact spellings, so the old option ids are spellings. A vote aggregated over those 4 replies is a new
  derived control, labelled as such, and is not the original result.
- A CPU control from the same pool, by frequency: a candidate's score is the number of distinct generations that
  wrote it, divided by K, then the same selection policy. Papers: people's `candidates` column (candidates of the
  lists run in an option that wrote that exact spelling, each once). PopQA: the length of the merge option's
  `candidates`. This asks whether recognition adds anything over counting. As implemented in both select steps:
  `--frequency people/<run id>` (papers; K from the pool's lists run, the run tag `frequency-k<K>-select-v1`) or
  `--frequency merge/<run id>` (PopQA; the merge run bound as recognize binds it, model and K read from its chain, the
  run tag `frequency-k<K>-top1-v1`), then the same threshold fit or top1. A frequency pick is never a guess.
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

As implemented for papers (`starts_choice.common.pool_binding.bind_people_pool`): the people run is read by its
reference; it must be complete, of the model, of the same input files (sha256) and number of papers; its lists run
complete and of the model; and the pool's K (`pool_k`) equal to the K asked for. `pool_k` is the lists run's
`first_candidates`; when the key is missing or "all" (lists/2026-12-01_qwen3-32b_starts-all-v3 predates it) it is the
`n_candidates` of the answer runs that lists run read, which must agree. A paper absent from the people run is an
empty pool only when the number of absent papers equals `papers_by_number["0"]` and the lists run holds no option for
any of them; such a paper gets an explicit row in the recognize run's `papers.jsonl.gz` (`empty_pool` true) and no
score row. The recognize run card records the chain as `upstream_chain` ({people, lists, judge, answer runs}) and in
`upstream_runs`, and the settings record the model, K, the people and lists runs, the input files and their sha256,
and the prompt file and its sha256. The select step reads one recognize run, binds that run's pool again (same model,
same input files), and refuses a recognize run of other input files or of another K than its pool's, and scores that
do not cover exactly the options of every paper (none for a confirmed empty pool).

As implemented for PopQA (`popqa.common.pool_binding.bind_pool`): the merge run must be complete and of the model,
with exactly one judge run upstream, which judged an answer run of the same model; every shard of that answer run must
be of the model and record the same inputs manifest as `popqa/data/inputs/manifest.csv`, and agree on
`n_candidates`. K is the merge run's `first_candidates`, or, when it is missing or "all", the answer run's
`n_candidates`; it must equal the K asked for. `pool_rows` refuses a text with no merge row and options not numbered
0, 1, ... in order; an explicit empty `options` list is an empty pool, written as such in the recognize run's
`pools.jsonl.gz`. The recognize run card's `upstream_runs` hold the chain (answer shards, judge, merge); its
settings record the model, K, pool, input files and the prompt file's sha256. The select step reads the pool, model
and K from the recognize run's settings.

Verified run inventory at 2f063dab. Expand the following shorthand to one exact run reference per
configuration. Resolve no date by search. In order of K = 8, 16, 32, use `first8`, `first16`, `all` for
the part between `starts-` and the final version on papers.

- `people/2026-12-09_qwen3-32b_starts-{part}-v3c` and `people/2026-12-09_qwen2.5-72b_starts-{part}-v3`.
- `people/2026-12-16_{model}_starts-{part}-v3` for `llama-3.1-8b`, `llama-3.3-70b`, `mistral-small-3.2-24b`,
  `olmo-3.1-32b` and `qwen3-14b`. These five use the rule screen and Claude readers for extraction.
  The two earlier runs used the earlier judge. Record this difference for cross-model comparisons.
- PopQA has verified merge pools for Qwen3-32B only. Use `merge/2026-12-14_qwen3-32b_starts-first8`,
  `merge/2026-12-14_qwen3-32b_starts-first16` and `merge/2026-12-09_qwen3-32b_starts-all2`, all from
  `starts-all-subagent2`. The rules-only `starts-all` pool is not the 32-start input.
- PopQA pools for the six other models do not exist yet. Their upstream runs (greedy, answer, judge, merge) are made
  over PopQA's own file only (13,068 texts, 14,267 qids; section 2.4), not the four-file default of
  `popqa.common.answer_run.run_texts` (18,647 texts); LongTailQA stays the user's separate call. No pool is borrowed
  from another model; each model's merge refs join the pools table once its runs exist.

The 21 paper pool run cards are complete for 9,108 papers apiece. A run card alone does not establish
that local payloads exist. Verify the actual files, their contents and provenance on the execution host.

## 9. Sharding, resumption, reproducibility

- recognize is sharded by question (`--shard K/N` through `shared_core.common.shards`: questions K, K+N, ...).
- Raw rows are written batch by batch (`shared_core.common.answer_runs.batches`); a resumed shard skips the keys
  already written and answers a cut-off batch again; every resumable script takes `--accept-code-change`.
- A later step reads all shards of a run and refuses a duplicate shard, a missing shard, or a question key held twice
  or not at all (the pattern of `popqa.common.upstream.shard_runs` and `check_agree`).
- Every GPU step runs `--limit 5` as a smoke test first, its rows read by hand, then the full run.

As implemented:

- Run folders. starts_choice: `data/runs/recognize/<date>_<model>_<method>-k<K>-<version>[-smoke<N>][-s<i>of<n>]/`
  (`papers.jsonl.gz` and `binary.jsonl.gz` or `windows.jsonl.gz`) and
  `data/runs/select/<date>_<model>_<recognize tag or frequency-k<K>>-select-v1/` (`predictions.jsonl`). popqa:
  `data/runs/recognize/<date>_<model>_<method>-k<K>-<tag>[-smoke<N>][.shard<K>of<N>]/` (`pools.jsonl.gz` and the
  rows file) and `data/runs/select/<date>_<model>_<recognize tag>-top1-<tag>/` (`predictions.jsonl.gz`). Score:
  `analysis/data/runs/score/<date>_<model>_recognition-v1-<select run's tag>[-<part>]/`.
- Shards. starts_choice's `--shard I/N` makes N complete runs of their own (papers I-1, I-1+N, ...; tag suffix
  `-s<I>of<N>`, as its earlier steps), and `recognize.results.load_scores(ref, n_shards)` finds exactly one complete
  run per shard by tag. popqa's `--shard K/N` uses `shared_core.common.shards` (texts K, K+N, ...; suffix
  `.shard<K>of<N>`), and its `load_scores` reads each shard folder, which must be complete and record its shard.
- `load_scores` (both) refuses a missing, incomplete or duplicate shard, shards whose settings differ but for the
  shard, a question held by two shards, a question count other than the run's, and a question whose rows are not its
  pool's and its plan's: for A one row per candidate with the pool's id and text at that place, for B exactly the
  windows of `grouping.schedule` (members and shown texts; papers also the candidate ids), so a stale or swapped row is
  never read under another candidate's name. starts_choice also checks each `papers.jsonl` row against the bound people
  run (option numbers and texts in order; an empty pool only for a paper without options). popqa re-binds the merge run its
  settings name (the full check of section 8 again) and requires each row of the pools file the run wrote to equal the
  pool rebuilt from that merge run (option ids, texts, normal forms, qids, question) before the rows are checked. B's scores then come from `vote_scores`.
- A shard whose questions all have empty pools asks nothing and still writes its rows file, empty; `load_scores`
  requires that file of every shard.
- Rows are written batch by batch through `append_batches` with a `batch_index` column; a resumed run answers a cut
  batch again; the same command on a complete run does nothing; `--accept-code-change REASON` is recorded.
- CLIs. `python starts_choice/scripts/recognize/run.py --exp recognize_<method>_v1.yaml --model <key> --k <K>
  [--shard I/N] [--limit N] [--accept-code-change REASON]`; `python starts_choice/scripts/select/run.py --exp
  select_v1.yaml --scores recognize/<run id> --shards N [--tag T]` or `--frequency people/<run id>`; the popqa scripts
  take the same recognize arguments (`--shard K/N`) and `--scores recognize/<run id> --shards N` or `--frequency
  merge/<run id>` for select.
- Smoke job specs (Qwen3-32B, K = 8, one H200 for 1 hour): `starts_choice/jobs/recognize_binary_smoke.job` and
  `recognize_comparative_smoke.job` run `starts_choice/scripts/recognize/run.py` with `--exp
  recognize_<method>_v1.yaml --model qwen3-32b --k 8 --limit 5` (the first 5 papers of the input files, pool
  people/2026-12-09_qwen3-32b_starts-first8-v3c); `popqa/jobs/recognize_binary_smoke.job` and
  `recognize_comparative_smoke.job` run `popqa/scripts/recognize/run.py` with the same arguments (5 PopQA texts taken
  in turn from every relation, pool merge/2026-12-14_qwen3-32b_starts-first8). Both B jobs run
  `recognize_comparative_v2.yaml` (since 087e442a for PopQA and ea704973 for papers). The A jobs write
  `recognize/<date>_qwen3-32b_binary-k8-v1-smoke5/`, the B jobs `recognize/<date>_qwen3-32b_comparative-k8-v2-smoke5/`;
  the earlier B smoke runs with v1 (`comparative-k8-v1-smoke5`, both tasks) stay as records. For the specified inputs, expect 197 rows per Paper job and 33 per PopQA job.

## 10. Tests

- An empty pool, a single candidate, n < 8, n not a multiple of 8.
- B's balance: for every n from 1 to 500, every candidate appears exactly
  m times and once in each position, and no window repeats a candidate.
- A with multi-token "Yes" and "No" texts; the boundary check refuses a merging tokenizer.
- A's label checks: one-token labels give the same L_yes, L_no and label mass on the fast path and the full-sequence
  path; labels that share a first token are scored by their full sequences and the shared token is not counted twice
  in the mass; an empty label, two equal labels, or one label a prefix of the other is refused.
- At least two chat templates (Qwen3 with thinking off, and Mistral's `core/config/chat_templates/mistral_small_3_2.jinja`
  or Llama's), on the tiny model fixtures.
- Keep "Ann Lee" and "A. Lee" as separate candidates and scores. Exact repeats in one reply vote once.
- B checks exact spelling, punctuation, semicolons, multiword answers, a literal "None", NO_MATCH,
  mixed markers, partial matches, empty replies, repeated fields, context overflow and guard hits.
- Check early stopping, full-group copy budgets and batch-invariant truncation. Verify both tasks'
  tie policies, a valid abstention versus failed output, and no forced selection for papers.
- Check the three transition identities on repeated gold strings and weak matches. Rebuild the original metrics.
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

As implemented, the tests are in `core/tests/recognition/`, `core/tests/llm/test_continuation.py`,
`core/tests/authorship/metrics/test_answers.py`, `starts_choice/tests/{recognize,select,common}/`,
`popqa/tests/{recognize,select,common}/`, `popqa/tests/evaluate/` and `analysis/tests/score/`, all on tiny-model
fixtures or hand-written runs. The balance test covers every n from 1 to 500 (its comment gives 433 as the largest
real pool). The old-output checks as written: the core's reading rules against literal outputs of the analysis
functions before the move, a choose-based popqa evaluate against digests taken before the change, and every stored
score run's README rebuilt byte for byte.

## 11. C: paused

Scheme C (recognition contrasted against control questions) is paused by the user. It is not part of this draft, and
nothing in the architecture depends on it. The registry in `shared_core.recognition.registry` leaves room for a
later method as one more module and one more line.

## 12. Decisions deferred until after stage 2

Do not implement these alternatives now. Review them after raw A/B scores and the first spelling-level
validation results are available. Use validation only to decide changes. Record any decision before test.

- **One spelling per person.** Within a paper and a particular pool, `person` is a local group number.
  Each spelling joins the first group whose representative (its first spelling) matches at L1 through L4
  in either direction, including the existing name-order rescues. The group can merge different people or
  split one person. Never treat it as a gold identity or carry its numeric value across pools.
  The Qwen3-32B 32-start pool contains 935,827 spellings in 822,498 groups. A full name and an initial
  form can earn one M and one H together. After stage 2, measure how often multiple selected spellings
  share a group. If material, compare keeping all with keeping the highest-scoring spelling per group
  on the same validation folds at the same Greedy error budget. Inspect M, H, Recall and recovered/lost
  counts, including cases of distinct coauthors with matching initials. Preserve raw scores and the
  original baselines. Apply any derived comparison consistently and label it separately.
- **Number of groupings.** Review ties, companion counts, zero-vote cases and parse failures before
  considering more exposures. Keep the single schedule for now.
- **Extraction changes.** During implementation review, Codex checks PopQA sentence extraction,
  multiple answers versus one compound name, punctuation, long titles, abstentions and the exact
  merge binding against raw replies. Review the new Paper screen and readers separately, including
  verbatim copying and cut names. Keep extraction independent of correctness. Do not relabel or change
  pools in place. A confirmed systematic defect requires a versioned comparison before replacement.
- **Shared reading rules.** Before threshold fitting, ensure calibration and reporting use exactly
  the same final-answer parsing, scoring and Greedy inputs as section 7.1. This is required for
  selection, not a dependency for recording raw recognition scores.
