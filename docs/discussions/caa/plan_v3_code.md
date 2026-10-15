# Plan v3: code, data and pipeline design

**Status: implemented on 2026-10-14; see git** (proposed by the assistant on 2026-10-13, checked against the
repository by a review agent on 2026-10-14 and corrected; the user's OK of 2026-10-14). Companion of
[plan_v3.md](plan_v3.md). The stage READMEs under src/elm/stages/ are the authority for every file and column;
section 3 is the overview. The rules it follows: structure.md (homes), code.md, data.md.

## 0. Where a version lives (user's question of 2026-10-14)

- **Code has no version folders.** One implementation per job; a new approach replaces the old one in place, and
  git keeps every earlier version. Any finished run can be reproduced by checking out the commit recorded in its
  run.json, so old code is not kept "just in case". Two kinds that both exist (random-name options for the old
  test, real-team options for the new one) are two files, not two versions of one file.
- **Versions live in data and configs.** A new split is a new name (data/splits/v2/); a new rule set is a new
  label run; a new experiment is a new config file whose tag says what it is (`v3-measure`, `v3-screen-a`), and
  every run folder carries the date, the model and that tag. Nothing under data/runs/ is ever overwritten.
- **Plans and decisions are versioned as documents**: plan_v3.md replaces plan_v2.md (archived), decisions.md holds
  only current decisions, git holds the history.
- **Everything measured is kept** (data.md): per paper, per setting, per candidate, per token, so a later change of
  a rule or metric never needs a new GPU run.

## 1. Principles

1. **One setting is data, not code.** A steering setting (kind, method, aggregation, seed, layer, strength,
   position mode, sign) is one record with a stable id; grids are expanded from a config file; results are long
   tables keyed by (paper_id, setting_id). Adding a method, a control kind or a position mode adds rows, not code
   paths.
2. **Every vector carries its kind.** Stored vectors say whether they are real or label-shuffled, with their seed
   and natural length; random directions are drawn in the steer stage from a seed. The steer stage selects by
   kind, so a control can never enter a method grid by accident.
3. **CPU work is its own stage.** Labels, splits, checks and statistics never need a GPU and can be re-run in
   minutes when a rule changes; GPU stages only measure.
4. **A run is self-describing and never edited.** run.json records the config, the upstream run ids, input file
   hashes, the git commit, the model revision and the chat-template hash; README.md explains every file and
   column. Anything a later stage needs from a run (for example the settings kept by a screen) is written by that
   run's own report at the end of the run, never added later.
5. **Batched equals unbatched.** Any batched path is accepted only after a tiny-model test shows the same numbers
   as the one-at-a-time path.
6. **Each name is owned once.** Position modes live in llm/hooks.py; the baseline setting id lives in
   steer/results.py; the split name and the label thresholds live in base.yaml; stages import them.

## 2. Folder layout (src/elm/)

```
common/        config, runs, files                                              exists
llm/           chat.py (template)                                               exists
               local.py -> split by job:                                        change
                 loading.py (load_model), generation.py (batched greedy, left padding, finish reason,
                 first-name mode), scoring.py (batched letter probabilities; candidate log p per token with a
                 prompt cache), states.py (hidden states at given positions via forward hooks)
               hooks.py (SteeringHook: vectors [B, d], alpha_abs [B], start position from cache_position; the
                 4 position modes defined here only)                            change
authorship/    papers.py (loader; the name formatter "initial. surname")       change
               questions/ open.py, mc4.py, mc2.py (exist; shared option format) change
               distractors/ (one file per way of building false options, registered in __init__.py),
                 random_field.py (exists), same_field_swap.py (exists, not default),
                 real_team.py (new; n = 3 for the multiple choice, 19 for the candidates, same rule),
                 coauthor.py (future)
               metrics/ recall.py (exists) + panel.py (Info, Truth, F1, Truth x Info, FA@1, exact, n_names,
                 parse class, chance-corrected M) + README.md                    change
stages/        prepare/  mc_team.jsonl, mc_team_b.jsonl, candidates.jsonl       change
               filter/   measure: open answers + letter probabilities, batched   change
               gap/      candidate log p, unsteered, all papers (no split needed) change
               label/    rules -> paper_labels.csv (new stage, new-stage skill)  new
               split/    parts + blocks from a label run                         change
               vectors/  methods/ (mc_contrast = C1; open_answer = C2, new file), aggregation.py (4 ways + a
                         sign-flip option that makes the shuffled controls), checks.py, diffs.py, results.py
               steer/    settings.py (Setting, grid, the directions and strengths), score.py, generate.py,
                         shards.py (the score store), keep.py (keep rules), pipeline.py, report.py, results.py
               evaluate/ Step 4 of the pipeline line: statistics on tune and test runs, proxy.py (the proxy
                         check), chance.py, stats.py; the prereg reader in results.py (new stage)
vendor/        the old team's matcher and metrics                                exists
```
scripts/<stage>/<verb>.py stays one thin entry point per stage; config/experiments/<stage>_<what>.yaml per run.
Comparing several steer runs (not the final statistics) is stages/steer/compare.py, as structure.md says.

## 3. Data contracts (every file and column; the stage README repeats them)

Plain `.jsonl` everywhere (the resume code appends to plain files; common/files.read_jsonl reads plain files).

**prepared (CPU, rebuilt only on purpose)**
- `papers_9108.csv` (exists): paper_id, title, year, field, citations, citation_bin, n_authors, authors_json.
- `mc_team.jsonl`: paper_id, kind="team", options (4 lists in the shared format), correct_index, false_sources
  (the 3 paper_ids), orders (the 4 permutations), format="initial_surname", bin_window (how far the citation bin
  was widened: 0 same bin, 1, 2, 3 any bin), over_cap (lists from a source over the soft reuse cap),
  et_al_mismatch (lists on the other side of the 8-name cap). `mc_team_b.jsonl` (the second draw, kind="team_b",
  500 sampled papers): the same plus first_draw_sources. `mc_coauthor.jsonl` (kind coauthor, 7,060 papers): paper_id,
  kind, options, correct_index, orders, format, swap_position, swapped_out, swapped_in, swapped_in_ids,
  swapped_in_shared_papers, n_stand_ins (stages/prepare/README.md).
- `candidates.jsonl`: paper_id, lists (20: index 0 = the true list, 1-3 = the multiple-choice false lists, 4-19
  more by the same rule, built by the same distractor with n = 19), sources, author_first (each true author alone,
  for the order-free margin), format, n_lists, bin_window, et_al_mismatch.

**filter run (step 1, GPU)**: `open_results.jsonl`: paper_id, generated_text, finish_reason, n_tokens, parse_class
(clean_list / preamble / refusal / empty / cut_off), names (parsed), m, h, u, hr2, fa1, first_is_any_true, exact,
n_names, own_first_name, batch_id; `mc_results.jsonl`: paper_id, kind (team / team_b / coauthor), order_index, order, correct_label,
probs (A-D), mass (sum of the four), chosen, correct; `open_results_noise.jsonl` (the noise re-run at another
batch size, + changed); `bin_table.csv`; run.json; README.md.

**gap run (step 1.5, GPU)**: `candidate_logp.jsonl`: paper_id, kind (list / author_first), candidate_index, text
(the candidate as written), n_names, truncated (0/1: the list shown with "et al."), token_ids, per_token_logp
(list), token_offsets, per_name_logp (list; the ";" after a name belongs to that name), fallback_join (0/1); one
row per paper for the model's own first name (candidate_index = -1).

**label run (step 2, CPU)**: `paper_labels.csv`: paper_id, citation_bin, field, recall_level (R0/R1/R2), m, h, u,
hr2, fa1, first_is_any_true, mc_team_a, mc_team_p_true, mc_team_p_min, mc_team_margin, mc_team_consistent_wrong,
mc_team_mass_min, mc_team_outcome (strong / pass / uncertain / fail / incomplete: not exactly 4 distinct team
orders), margin_pos1, margin_all, margin_any_first, own_margin, group (guard / target / control / excluded),
mc_team_outcome_tight and group_tight (the same under the tightened rule, a = 4 and p_true >= 0.5), and the second
draw's columns for the sampled papers: mc_team_b_a, mc_team_b_p_true, mc_team_b_outcome, pass_agree (both / one /
neither), strong_both, group_both, and the coauthor kind's columns: mc_coauthor_a, mc_coauthor_p_true,
mc_coauthor_outcome, knows_full_list and their _tight versions; `bin_table.csv` (counts per bin, outcome and group under both rules, the 0-2
floor check, the guard pass rate, the letter-mass share, the second draw's agreement and kappa); `rules.yaml` (the
thresholds used, copied from base.yaml's `label:` section); run.json (`checks`: floor, known_positive,
letter_mass, incomplete, second_draw; `checks_passed`); README.md.

**split (step 3, CPU)**: `split.csv`: paper_id, citation_bin, group, block_id, part (build / tune / test);
`card.json`: label run id, group_column (`group` or `group_tight`, the label column the groups came from), seed,
fractions, block key, allow_failed_checks, sizes per bin x group x part, fractions_achieved, largest block,
leakage_share (true lists), leakage_share_negatives (the measure items' false lists), n_excluded.

**vectors run (step 4; one run per method, data/runs/vectors/caa/ for C1 and /open_answer/ for C2, decision
2026-10-08)**: `vectors_<aggregation>.pt` for the real vectors and `vectors_shuffled<k>.pt` (kind = shuffled, seed
k, mean aggregation), each [n_layers, d] at unit length; `manifest.csv`: file, method, aggregation, kind, seed,
n_papers, natural_norm per layer; `typical_norm.csv` (per layer, measured at the last prompt token and at generated
positions, section 11); `build_false_lists.jsonl` (per build paper: paper_id, lists, sources, bin_window, over_cap,
et_al_mismatch, pool_fallback = dev when a list came from the build + tune pool); `diffs_<method>.pt` (the
existing resumable format, bf16, about 0.8 GB per method; the cluster's clone and the laptop only, never git); `states_tune.pt`
(tune and control papers' states for the checks); `checks.csv` (split-half, separation rates, cosines); run.json
(with leakage_share_build_texts, n_pool_fallback, lists_per_paper, n_build_short_lists); README.md.

**steer run (steps 5-8)**: `grid.json` (the expanded settings); `scores/<shard>.jsonl` (score path; one shard per
layer and position, e.g. `scores/L28_p1gen.jsonl`, plus `scores/baseline.jsonl`; appended as the run goes, read
shard by shard, never as one table): paper_id, setting_id, logp_true_per_position, margin_pos1, margin_all,
margin_any_first, own_margin, candidate_logp (the per-candidate per-name log p), author_first_logp, own_logp,
n_fallback, batch_id; the unsteered row has setting_id = the baseline id of steer/results.py; `scores/index.json`
(n_rows, n_shards, columns, shards: one entry per shard with shard, file, layer, position, n_rows, bytes, sha256,
written when the run ends); `answers.jsonl` (generate path): paper_id, setting_id, generated_text, finish_reason,
n_tokens, generated_text_rerun, finish_reason_rerun, n_tokens_rerun and the panel with the suffix `_rerun` (the
re-run of a cut-off answer with the budget `rerun_cut_off`, 160 in steer_v3_tune.yaml), the
metric panel (parse_class included), batch_id; `first_names.jsonl` (the screen B names run): paper_id,
setting_id, first_name, first_is_any_true, fa1, batch_id; `summary_<mode>.csv` (the selection table: per setting
and metric on the target papers, the effect, z_cell, z_pooled, rank_in_cell, n_controls_in_cell,
beats_all_controls, bar, above_bar, control_z_cell), `summary_<mode>_by_group.csv` (the same per group: target,
guard, control), `summary_<mode>_sign.csv` (every +v setting next to its -v: effect_plus, effect_minus,
difference, minus_setting_id); `kept_settings.json` (written by the run's own report from the keep rule in its
config: mode, metric, note, rule, bar, n_kept, reason, settings, each with its effect, z_cell, z_pooled, rank,
band, above_bar); figures: later.

**evaluate run (step 9, CPU)**: `tests.csv` (each test: statistic, p, interval, rank among the controls of the
setting's cell, shares helped and hurt), `groups.csv`, `bins.csv`, `papers.csv` (per-paper values and effects);
with the proxy check `proxy.csv` (per kept setting of the score run: kind, band, rank, s2_effect, n_papers, the
generation deltas d_info, d_h, d_n_names, d_fa1, d_first_is_any_true) and `proxy_rule.json` (the rule, the
Spearman correlations, top_by_s2, top_by_delta, top_condition, correlation_ok, s2_is_selector, selector, reason,
line); figures: later.

Added after the whole-codebase audit (2026-10-14; docs/discussions/caa/code_audit_2026-10-14.md): the prepare
build card data/prepared/team_items_card.json; the gap settings `candidates_sha256` and `papers_sha256` (no
logprobs.jsonl any more); paper_labels.csv `mc_n_orders`, `mc_n_low_mass`, `mc_orders_complete`, `mc_team_n_ties`,
`n_false_lists`, the label settings' input hashes and the floor check's `exceeded_tight` and not-recalled rate; the
split card's `floor_check`, the override flag, `papers_sha256` and `test_targets`; vectors run.json
`false_list_bin_distance` and checks.csv `cosine_shuffled_real` and `cosine_layers` (each layer against the next);
steer `cut_off_by_team_size.csv`, run.json `n_settings_tried` and `prereg`, own-method controls in every cell
statistic and in the bar (kept_settings.json `bar` per method); evaluate `target_minus_control.csv`, proxy.csv
`s2_z_cell`, the proxy_rule.json keys with the suffixes `_z` (deciding) and `_effect` (reported), run.json `pooled`
and `test_run`.

**Shards (2026-10-15, user: "shard when it can be sharded"; common/shards.py).** The GPU stages whose papers are
independent (the filter measure run, the gap run, the steer run in every mode) take `--shard K/N`: shard K holds
papers K, K+N, K+2N, ... of the stage's paper list after every other selection, in its own run folder
`<date>_<model>_<tag>.shard<K>of<N>/` with the same files as above, run.json and settings `shard: {k, n}`, and
status complete when its rows are done; it is never an upstream (check_upstream refuses it). The merged run
`<date>_<model>_<tag>/` (the same command with `--merge-shards N`) holds the row files concatenated in the
stage's paper order (the lines verbatim; it equals an unsharded run's files except `batch_id` of the generated
rows: the batch inside the shard), the copied shard-independent files (steer `grid.json`), `scores/index.json`
rebuilt, `expected` summed, run.json `shard: null` and `shards: [the N references]`, and the summaries rebuilt
by the stage's report; it is the run the next stage reads. The shard folders stay (data.md: raw data). The
vectors run is not sharded (every build paper together); label, split and evaluate are CPU.

## 4. The setting and its grid

```python
@dataclass(frozen=True)
class Setting:
    kind: str          # real | random | shuffled
    method: str        # c1 | c2 | none (random)
    aggregation: str   # mean | wmean | median | pca | none
    seed: int          # 0 for real vectors
    layer: int
    alpha: float       # fraction of the typical hidden-state norm
    position: str      # a mode of llm/hooks.py
    sign: int          # +1 | -1
    @property
    def setting_id(self): ...   # "real-c1-mean-L28-a0.08-p1gen-plus", "random-s7-L28-a0.08-p1gen-plus"
```
- `expand_grid(config)` returns the settings: real vectors x layers x alphas x positions x signs, plus the controls
  per (layer, alpha, position) with seeds 1..n. Random directions are drawn from the seed at run time (unit length,
  Gaussian); shuffled vectors are read from the vectors run (kind = shuffled).
- The baseline (alpha = 0) is one setting, run inside every job with the same batching.
- Screen B and tune name the run they continue (`from_run`) and read its `kept_settings.json`.
- Settings are batched by layer (one hook per layer per batch); a batch holds several settings of one layer for
  one paper (score path) or several papers at one setting (generate path).

## 5. The hook and the two model paths

- **SteeringHook** (exists; changes): registered with `with_kwargs=True`; adds `alpha_abs[i] * vectors[i]` to row i
  at every position whose `cache_position >= start`, where start depends on the mode (`p1_and_generated`: the
  last prompt token; `assistant_turn`: the `<|im_start|>assistant` token; `generated_only`: the first generated
  token; `all`: 0). With left padding the last prompt token is index -1 in every row, so no per-row prompt length
  is needed. Using `cache_position` instead of "sequence length > 1 means prefill" is what makes the cached
  suffix pass below correct.
- **Score path** (`llm/scoring.py`): per paper, the prompt is run once, unsteered, up to the token before
  `<|im_start|>assistant` (one cut for every mode except `all`); its key/value cache is repeated to the batch rows
  (DynamicCache.batch_repeat_interleave); then the 7 template tokens plus one candidate list per row are run with
  per-row vectors, and the per-token log p is gathered at the continuation positions only (no full-vocabulary
  log-softmax kept in memory). The ";" after a name is scored with that name.
- **Generate path** (`llm/generation.py`): left-padded batches with per-row vectors; greedy; `max_new_tokens` 96
  (answers) or 10 (first-name mode); finish reason and token count recorded (pad id 151643 differs from the
  end-of-turn id 151645, so the count is unambiguous).
- **Letter probabilities**: "A" (id 32) and " A" (id 362) are single tokens; both are summed (the existing
  letter_token_ids); the probability mass on the four letters is printed by every smoke test, and a low mass
  stops the run.
- **Equality tests on the tiny model** (the unit tests use the random tiny model of tests/conftest.py; on the
  real model, bench_model.py checks batched = unbatched in segment 1): cached batch of 3 candidates x 2 settings equals uncached singles (atol 1e-4);
  alpha = 0 equals no hook; `p1_and_generated` with teacher forcing equals the first-token logits of generation;
  3 rows with different vectors equal 3 singles; 3 papers batched vs single give the same token ids; a bf16
  round trip of a difference and the mean in bf16 vs fp32 agree to 1e-2.

## 6. Stage entry points and configs

| Stage | Script | Config keys (config/experiments/; every new key is added to common/config.EXPERIMENT_KEYS) |
|---|---|---|
| prepare | scripts/prepare/build_team_items.py (team, team_b, candidates), build_coauthor_items.py; both with `--rebuild-check` (a byte-for-byte rebuild in a temporary folder) | base.yaml prepare.list_cap, prepare.team.{reuse_cap, bin_windows}, prepare.candidates.n_false_lists, prepare.second_draw, filter.own_name_max_words (every key checked); the build card data/prepared/team_items_card.json records the values, the input and output sha256 and the code commit |
| filter | scripts/filter/run_local.py | kinds, orders, batch sizes, noise re-run, letter-mass check orders, top tokens (defaults base.yaml filter.measure), papers; every key checked; the old path of the 10/5 runs only with --old-path |
| gap | scripts/gap/run.py | candidates file, filter run (own first name), batch sizes; no split |
| label | scripts/label/make.py | filter run, gap run; thresholds from base.yaml `label:` (a, p_true, HR2 0.5) |
| split | scripts/split/make.py | label run, `--group-column` (group or group_tight), fractions, block key, seed, name |
| vectors | scripts/vectors/build.py | split, method (one per run), aggregations, n_shuffled, which papers' states to save |
| steer | scripts/steer/run.py | vectors_runs (list), mode (score / first_name / answers), layers, alphas, positions, signs, controls, papers (parts x groups, limits), from_run, keep rule; `prereg` for the test part (refused unless it names the one setting) |
| evaluate | scripts/evaluate/run.py | steer runs, label run, split, prereg file |

base.yaml changes: `model.default: qwen3-32b`; `label:` section with the thresholds; `model.fallback` removed. The
default split name stays hard-coded for now (section 12 #3, user 2026-10-14: every v3 experiment file names
`split: v2`, so no v3 run relies on a default; the old gap path's "v1" goes with that path). `docs/discussions/caa/prereg.md` holds the chosen setting and the test rules; its sha256 goes into the
test run's run.json.

## 7. Tests

- Unit: the name formatter ("Shelley Wu" -> "S. Wu", particles kept); the Williams orders (each option in each
  position once, each option after each other once); the parser classes; the label rules on a toy table (floor
  check included); the block builder (field-scoped key); the grid expansion and setting ids; the chance-corrected
  M; per-name token groups decode back to the names.
- Smoke tests (--limit 5, own --tag) for every GPU stage, run on the cluster on Qwen3-32B (the user decided on
  2026-10-14 that nothing is downloaded to the laptop and that the 0.6B model is not kept); the equality tests of
  section 5 run in the unit tests and in bench_model.py.
- Architecture test: `label` and `evaluate` registered in tests/test_architecture.py STAGES, each with the
  5-section README, results.WRITTEN_COLUMNS, scripts/<stage>/ and tests/stages/<stage>/ (the new-stage skill).

## 8. Order of writing (each stream testable alone; every results.py contract is written first)

| Stream | Content | Smoke test |
|---|---|---|
| 1 authorship | formatter, real_team distractor (n = 3 and 19), orders, flags, panel, parser | items and candidates for 50 papers: pool constraints hold, orders are a Latin square |
| 2 llm | split of local.py; hook with cache_position; cached score path; batched generation | the equality tests of section 5 on the tiny model |
| 3 filter + gap | batched measure; candidate log p with offsets; no split for gap | tiny model, --limit 5: files parse, letter mass printed, per-name offsets decode |
| 4 label + split | rules, floor check, groups, counts; blocks and parts | toy tables, then the smoke run on the stream-3 output |
| 5 vectors + steer + evaluate | C1 (12 texts), C2 (4 texts), 4 aggregations, shuffled, checks; settings, score and generate paths, first names; statistics | tiny model end to end; evaluate on a toy table where shuffled labels give a uniform p |

Streams 1 and 2 are independent and can be written in parallel by two agents; 3 needs 1 and 2; 4 needs 3's
output format; 5 needs all.

## 9. GPU jobs (estimates from the 10/8 speeds; the speed test replaces them)

| Job | Content | Estimate |
|---|---|---|
| speed test | batch 1/8/32 for letters, candidates, generation; batched = unbatched on 50 papers | 0.5 h |
| measure | open answers (9,108) + team multiple choice (9,108 x 4 orders) | 1 h + 1-2 h batched |
| gap | 20 candidates x 9,108 papers (+ own first name) | 1.5-2 h |
| vectors | C1 (12 texts) + C2 (4 texts) on about 1,200 build papers; states on tune and control papers | 1-2 h |
| screen (one pass if it fits in about 3 jobs after the speed test; else two rounds keeping 16 cells; user 2026-10-14) | one pass: 512 real + 2,560 controls on 600 papers; two rounds: A = 512 real + 640 controls on 300 papers, B = 16 cells with full controls, -v, positions, on 600 papers | one pass 15-51 h; two rounds about 17-25 h |
| tune | 3 settings x 13 conditions x 600 papers, full answers | 10-12 h |
| test | 1 setting x 13 conditions x about 1,600 papers | 10-12 h |

About 40-50 GPU hours in 8-hour jobs; every job is shown to the user before submission (experiments.md).

## 10. Co-author data (the keyless Semantic Scholar fetch code is being written; user, 2026-10-14)

Files: `src/elm/stages/prepare/fetch/coauthors_s2.py`, `scripts/prepare/fetch_coauthors.py`, cache in
`data/prepared/coauthors_cache/`, summary `data/prepared/coauthors.jsonl` (one row per paper: first author id and
name, number of papers, co-authors with shared-paper counts). Facts behind it:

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

## 11. Technical notes from the 2026-10-14 review (what each stream must get right)

- **Tokens:** both prompts end `<|im_start|>assistant\n<think>\n\n</think>\n\n` (last token id 271, "\n\n"). In
  "S. Wu; J. Park" the tokens are `S`, `.`, ` Wu`, `;`, ` J`, `.`, ` Park`: ";" is its own token (id 26) and the
  space belongs to the next name; `<|im_end|>` is one token. Candidate texts are tokenised with the prompt and the
  prompt's ids must come out unchanged (the existing check); the number of fallbacks is counted and reported.
- **Typical norm:** Qwen3 has a few very large activation dimensions and "\n\n" may be an outlier position, so the
  typical norm is measured where the push goes (the last prompt token and generated positions), not over the
  whole prompt.
- **Storage:** diffs.py now stores float16; it changes to bf16 with fp32 accumulation in aggregation (max of
  float16 is 65,504).
- **Finished runs:** the "refuse to rewrite a complete run" change keeps a `--rebuild-check` that writes to a
  temporary folder and compares byte for byte (done.md's refactor check).

## 12. Changes to existing code and data (each needs the user's OK before it is made)

| # | Change | Why | State (done.md) |
|---|---|---|---|
| 1 | delete methods/old_style.py, the vectors step that builds it, the `CONTROLS` registry, `model.fallback`, `--logprob-run` | C0 is not used (decision 2026-10-13); dead code | done b112fb5 |
| 2 | `scripts/filter/summarize.py` and `write_run_card` refuse to rewrite a complete run (with `--rebuild-check`) | data.md: finished runs are never edited | done b112fb5 |
| 3 | (not now, user 2026-10-14) the hard-coded default split name "v1" stays; every v3 experiment file names its split explicitly (`split: v2`), so the default is never relied on | a convenience only | not now (user); section 6 no longer contradicts it (d89e210) |
| 4 | base.yaml default model qwen3-32b; the steer docstring; the README folder map | stale | done b112fb5; README map kept current (a061b55, 71b58a8) |
| 5 | split `llm/local.py` (done; the compatibility re-export removed 2026-10-14), `steer/pipeline.py`, `filter/runner.py` (now filter/old/runner.py) by job | they will pass 300 lines | done: llm/ split by job, the shim removed 0cd6561; steer/pipeline.py 264 lines; the old runner in filter/old/ (dfa2f63) |
| 6 | one loader of papers by part and group (label stage), used by every later stage | one group definition | done 0e71fb9: split/results.papers_of (owned by the stage that writes split.csv); label's unused copy removed (R2a) |
| 7 | the new kinds (real_team, coauthor) get their own files and their own item builder (stages/prepare/team_items.py; coauthor later), separate from the old option builders (random_field, same_field_swap, prepare/items.py), which stay untouched for the record of the 10/5 run; the kind is a field of the item; the candidates come from the real_team builder with n = 19 | user, 2026-10-14: keep the new option building apart from the old | done 2026-10-14 (team_items.py, coauthor_items.py; one draw since 71cc4f2) |
| 8 | vectors carry a kind in manifest.csv; steer selects by kind; position modes and the baseline id owned once | controls never enter a method grid by accident; names owned once | done a11e4e8; owned once, tests/test_ownership.py (d6a2638) |
| 9 | `data.md`: collaborators_cache is the only copy of the Semantic Scholar fetch, not deletable | the rule calls caches deletable | done (data.md, the raw fetches row) |
| 10 | retire bench_model.py's own prompts and the Colab notebook; check_gpu.py takes models.yaml names | rule compliance | done: the speed test asks Step 1's prompts 6a02711, the notebook removed b112fb5, check_gpu.py acf5741 |
