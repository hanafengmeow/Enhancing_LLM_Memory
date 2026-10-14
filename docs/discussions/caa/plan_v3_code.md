# Plan v3: code, data and pipeline design

**Status: Proposed (assistant, 2026-10-13), waiting for the user's OK.** Companion of [plan_v3.md](plan_v3.md).
Nothing here exists yet except where marked "exists". The rules it follows: structure.md (homes), code.md, data.md.

## 1. Principles

1. **One setting is data, not code.** A steering setting (method, aggregation, kind, seed, layer, strength,
   position mode, sign) is one record with a stable id; grids are expanded from a config file; results are long
   tables keyed by (paper_id, setting_id). Adding a method, a control kind or a position mode adds rows, not code
   paths.
2. **Every vector carries its kind.** Stored vectors say whether they are real, random or label-shuffled, with
   their seed and natural length, so the steer stage can never mistake a control for a method.
3. **CPU work is its own stage.** Labels, splits, checks and statistics never need a GPU and can be re-run in
   minutes when a rule changes; GPU stages only measure.
4. **A run is self-describing.** run.json records the config, the upstream run ids, input file hashes, the git
   commit, the model revision and the chat-template hash; README.md explains every file and column.
5. **Batched equals unbatched.** Any batched path is accepted only after a tiny-model test shows the same numbers
   as the one-at-a-time path.

## 2. Folder layout (src/elm/)

```
common/        config, runs, files                      exists
llm/           chat.py (template)                       exists
               local.py -> split by job:                change
                 loading.py, generation.py (batched greedy, first-name mode),
                 scoring.py (letter probabilities; candidate log p with prefix cache),
                 states.py (hidden states at given positions via forward hooks)
               hooks.py (SteeringHook: per-row vectors, per-row prompt_len, 4 modes)   change
authorship/    papers.py (loader, name formatting "initial. surname")                   change
               questions/ open.py, mc4.py, mc2.py (shared option format)               change
               distractors/ base.py (one interface), random_field.py (exists),
                 real_team.py (new), coauthor.py (new, later), same_field_swap.py (exists, not default)
               candidates.py (the 20 candidate lists per paper)                        new
               metrics/ recall.py (exists) + panel.py (Info, Truth, F1, product, FA@1, exact,
                 n_names, parse class, chance-corrected M) + README.md                 change
stages/        prepare/  items for each distractor kind; candidates                   change
               filter/   measure: open answers + letter probabilities, batched        change
               gap/      candidate log p, unsteered, all papers                        change
               label/    rules -> paper_labels.csv (new stage, new-stage skill)        new
               split/    parts + blocks from a label run                               change
               vectors/  methods/ (mc_contrast = C1, open_answer = C2),
                         controls/ (label_shuffle; random is seeded in steer),
                         aggregation.py (4), checks.py, diffs.py, results.py           change
               steer/    settings.py (Setting, grid), score.py (fast score),
                         generate.py (answers), pipeline.py, report.py, results.py     change
               evaluate/ statistics on tune and test runs (new stage)                  new
vendor/        the old team's matcher and metrics                                      exists
```
scripts/<stage>/<verb>.py stays one thin entry point per stage; config/experiments/<stage>_<what>.yaml per run.

## 3. Data contracts (every file and column; the stage README repeats them)

**prepared (CPU, rebuilt only on purpose)**
- `papers_9108.csv` (exists): paper_id, title, year, field, citations, citation_bin, n_authors, authors_json.
- `mc_team.jsonl`: paper_id, kind="team", options (4 lists in the shared format), correct_index, false_sources
  (the 3 paper_ids), orders (the 4 permutations), format="initial_surname". `mc_coauthor.jsonl` later, same columns.
- `candidates.jsonl`: paper_id, lists (20: index 0 = the true list, 1-3 = the multiple-choice false lists, 4-19
  more by the same rule), sources, format. Built once; the gap and steer stages read it.
- `flags.csv`: paper_id, flag_country (0/1), the matched word.

**filter run (step 1, GPU)**: `open_results.jsonl.gz`: paper_id, generated_text, finish_reason, n_tokens, parse_class
(clean_list / preamble / refusal / empty / cut_off), names (parsed), m, h, u, hr2, fa1, exact, n_names, own_first_name;
`mc_results.jsonl.gz`: paper_id, kind, order_index, order, correct_label, probs (A-D), mass (sum of the four), chosen,
correct; `bin_table.csv`; run.json; README.md.

**gap run (step 1.5, GPU)**: `candidate_logp.jsonl.gz`: paper_id, candidate_index, n_names, per_name_logp (list),
per_token_logp (list), token_offsets, plus one row for the model's own first name (candidate_index = -1).

**label run (step 2, CPU)**: `paper_labels.csv`: paper_id, citation_bin, field, recall_level (R0/R1/R2), m, h, u,
hr2, fa1, mc_team_a, mc_team_p_true, mc_team_outcome (pass / strong / uncertain / fail), mc_coauthor_* (when
present), flag_country, margin_pos1, margin_all, own_margin, group; `bin_table.csv` (counts per bin and group, the
0-2 floor check); `rules.yaml` (the thresholds used, copied from config/labels/<name>.yaml); run.json; README.md.

**split (step 3, CPU)**: `split.csv`: paper_id, citation_bin, group, block_id, part (build / tune / test);
`card.json`: label run id, seed, fractions, block key, sizes per bin x group x part, largest block, leakage share.

**vectors run (step 4)**: `vectors.safetensors` + `manifest.csv`: vector_id, method (c1 / c2), aggregation (mean /
wmean / median / pca), kind (real / shuffled), seed, n_papers, natural_norm per layer; `typical_norm.csv` (per
layer); `diffs/<method>/shard_*.safetensors` (bf16, per-paper differences; scratch and laptop only, never git);
`states/<method>/tune_*.safetensors` (tune and control papers' states for the checks); `checks.csv` (split-half,
separation rates, cosines); run.json; README.md.

**steer run (steps 5-8)**: `grid.json` (the expanded settings); `scores.jsonl.gz` (score path): paper_id, setting_id,
logp_true_per_position, margin_pos1, margin_all, own_margin, batch_id; the unsteered row has setting_id="baseline";
`answers.jsonl.gz` (generate path): paper_id, setting_id, generated_text, finish_reason, parse_class and the metric
panel; `first_names.jsonl.gz` (screen B): paper_id, setting_id, first_name, fa1, any_true_first; `summary_*.csv`
per setting with effects, z against controls, best-control bar; figures/.

**evaluate run (step 9, CPU)**: `tests.csv` (each pre-registered test: statistic, p, interval), `groups.csv`,
`bins.csv`, `papers.csv` (per-paper effects), figures/.

## 4. The setting and its grid

```python
@dataclass(frozen=True)
class Setting:
    method: str        # c1 | c2 | random | shuffled
    aggregation: str   # mean | wmean | median | pca | none (controls)
    seed: int          # 0 for real vectors
    layer: int
    alpha: float       # fraction of the typical hidden-state norm
    position: str      # p1_and_generated | assistant_turn | generated_only | all
    sign: int          # +1 | -1
    @property
    def setting_id(self): ...   # "c1-mean-L28-a0.08-p1gen-plus", "random-s7-L28-a0.08-p1gen-plus"
```
- `expand_grid(config)` returns the list of settings: real vectors x layers x alphas x positions x signs, plus the
  controls per (layer, alpha, position) with seeds 1..n. Random directions are drawn from the seed (unit length,
  Gaussian) at run time; shuffled vectors are read from the vectors run.
- The baseline (alpha = 0) is one setting, run inside every job with the same batching.
- Screen B and tune read the settings they continue from a `from_run` field in the config and a `keep` rule
  (top cells, top settings) applied by the report of the earlier run, written to `kept_settings.json` there.

## 5. The hook and the two model paths

- **SteeringHook** (exists; changes): accepts `vectors` of shape [batch, d] (one per row) and `alpha_abs` [batch]
  (alpha x typical norm, computed once per layer), `prompt_len` per row, and the four position modes. The hook
  adds `alpha_abs[i] * vectors[i]` at the rows' positions.
- **Score path** (`llm/scoring.py`): per paper, the prompt is run once up to the token before the last prompt token
  (unsteered), its key/value cache is kept; for a batch of settings, the last prompt token plus the 20 candidate
  lists are run with per-row vectors and the per-position log p is read. Valid for `p1_and_generated` and
  `generated_only`; for `assistant_turn` the cache stops before `<|im_start|>assistant`; for `all` nothing is cached.
- **Generate path** (`llm/generation.py`): left-padded batches of papers at one setting (or one paper at several
  settings) with per-row vectors; greedy; a `max_new_tokens` of 96 (answers) or 10 (first-name mode).
- **Equality tests** (tiny model qwen3-0.6b): batched = unbatched for scores and answers; alpha = 0 = no hook;
  `p1_and_generated` with teacher forcing = the same with generation on the first token.

## 6. Stage entry points and configs

| Stage | Script | Config keys (config/experiments/) |
|---|---|---|
| prepare | scripts/prepare/build_items.py, build_candidates.py | kinds, n_candidates, pool rules (field, bin window, size, year, reuse cap), format |
| filter | scripts/filter/run_local.py | kinds, orders, batch sizes, papers |
| gap | scripts/gap/run.py | candidates file, filter run (own first name), batch sizes |
| label | scripts/label/make.py | filter run, gap run, rules file (config/labels/v3.yaml: thresholds a, p_true, HR2, flags) |
| split | scripts/split/make.py | label run, fractions, block key, seed, name |
| vectors | scripts/vectors/build.py | split, methods, aggregations, n_shuffled, which papers' states to save |
| steer | scripts/steer/run.py | vectors runs, mode (score / first_name / answers), layers, alphas, positions, signs, controls, papers (parts x groups, limits), from_run and keep |
| evaluate | scripts/evaluate/run.py | steer runs, label run, split, prereg file |

base.yaml changes: `model.default: qwen3-32b`; `split.default: v2` read by every stage; `model.fallback` removed.
`config/prereg.md` (or docs/discussions/caa/prereg.md) holds the chosen setting and the test rules; its sha256 goes
into the test run's run.json.

## 7. Tests

- Unit: the name formatter ("Shelley Wu" -> "S. Wu", particles kept); the Williams orders (each option in each
  position once); the parser classes; the label rules on a toy table; the block builder (field-scoped key); the
  grid expansion and setting ids; the chance-corrected M.
- Tiny-model smoke tests (CPU, qwen3-0.6b, --limit 5) for every GPU stage; the equality tests of section 5.
- Architecture test: the new stages registered; every column documented; files under the size limits.

## 8. GPU jobs (estimates from the 10/8 speeds; the speed test replaces them)

| Job | Content | Estimate |
|---|---|---|
| speed test | batch 1/8/32 for letters, candidates, generation; batched = unbatched on 50 papers | 0.5 h |
| measure | open answers (9,108) + team multiple choice (9,108 x 4 orders) | 1 h + 1-2 h batched |
| gap | 20 candidates x 9,108 papers (+ own first name) | 1.5-2 h |
| vectors | C1 (12 texts) + C2 (4 texts) on about 1,200 build papers; states on tune and control papers | 1-2 h |
| screen A | 512 real settings + 640 controls, 300 papers, score path with prefix cache | 6-8 h |
| screen B | 8 cells x (8 real + 30 controls + 8 -v), 600 papers; positions for the top 2; first names | 8-12 h |
| tune | 3 settings x 13 conditions x 600 papers, full answers | 10-12 h |
| test | 1 setting x 13 conditions x about 1,600 papers | 10-12 h |

About 40-50 GPU hours in 8-hour jobs; every job is shown to the user before submission (experiments.md).

## 9. Co-author data (for the coauthor kind, future; API terms verified by an agent on 2026-10-14)

Our `paper_id` is a Semantic Scholar id, so no title search is needed. Two free routes, both without a key:
- **Semantic Scholar, keyless.** `POST /paper/batch` (500 ids per call, 19 calls) returns each paper's author ids;
  `/author/{id}/papers` returns an author's papers with their authors (co-authors = the union). Keyless search is
  refused (429), but these two endpoints answered every live call. Our 2026-10-05 keyless fetch log shows about
  4 s per author; 8,929 distinct first authors = about 10 hours, a plain Python script left running on the laptop
  in the background. The shared keyless pool is "1000 requests per second shared among all unauthenticated users",
  so the speed is not guaranteed; keys are no longer given to free email domains (ours was refused).
- **OpenAlex, free key.** Lookup by DOI is free (the DOIs come from the S2 batch call), one list call per author
  costs $0.0001; the whole fetch is about $0.91 against a free key's $1 per day budget, about 10 minutes of calls
  (keyless: $0.10 per day, about 9 days). Not every paper may resolve by DOI (unverified).
The result goes to `data/prepared/coauthors.jsonl` and `mc_coauthor.jsonl` (one position replaced in all three
false lists; never the first author; each false list a different real collaborator of the first author).
Changing data/prepared/ needs the user's decision (data.md).

## 10. Changes to existing code and data (each needs the user's OK before it is made)

| # | Change | Why |
|---|---|---|
| 1 | delete methods/old_style.py, the vectors step that builds it, the `CONTROLS` registry, `model.fallback`, `--logprob-run` | C0 is not used (decision 2026-10-13); dead code |
| 2 | `scripts/filter/summarize.py` and `write_run_card` refuse to rewrite a complete run | data.md: finished runs are never edited |
| 3 | one default split name in base.yaml | "v1" is hard-coded in 7 places |
| 4 | base.yaml default model qwen3-32b; the steer docstring; the README folder map (docs/discussions/, docs/references/) | stale |
| 5 | split `llm/local.py`, `steer/pipeline.py`, `filter/runner.py` by job | they will pass 300 lines |
| 6 | one loader of papers by part and group (label stage), used by every later stage | one group definition |
| 7 | distractors share one interface; the kind is a field of the item | real_team and coauthor without editing a dispatcher |
| 8 | vectors carry a kind; steer selects by kind | controls never enter a method grid by accident |
| 9 | `data.md`: collaborators_cache is the only copy of the Semantic Scholar fetch, not deletable | the rule calls caches deletable |
| 10 | retire bench_model.py's own prompts and the Colab notebook; check_gpu.py takes models.yaml names | rule compliance |

## 11. Open engineering questions

- Letter tokens: which token ids the model uses for "A".."D" after `</think>\n\n` (plain or with a space); the
  smoke test prints the probability mass on the four letters; a low mass means the model is not answering with a
  letter and the prompt or template must be checked before any label is made.
- Candidate tokenisation: the candidate text is tokenised together with the prompt; the prompt's tokens must come
  out unchanged (the existing check in continuation_logprobs), and name offsets are kept per candidate.
- Prefix caching under steering: the cache is built unsteered up to the token before the last prompt token, so
  `p1_and_generated` is exact; the equality test covers it.
- Determinism: greedy decoding in bf16 can change with batch composition; the noise re-run (400 papers at another
  batch size) measures the floor once, and the baseline is generated inside every steered job.
- Storage: per-paper differences for 1,200 papers x 2 methods x 64 layers x 5,120 x 2 bytes = about 1.6 GB per
  method; shards on scratch and a laptop copy; scratch is wiped on the first Tuesday of each month.
