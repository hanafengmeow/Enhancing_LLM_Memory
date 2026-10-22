# Run `2026-10-21_qwen3-32b_recall-states-known` -- analysis E6: recall states (not a pipeline step)

Written by the code (`elm.stages.analysis.recall_states.report`). Every file and column is defined in `src/elm/stages/analysis/README.md`; the runs read and every input file's sha256 are in `run.json`.

Inside the model, where do recalling a true name and inventing a name differ, in its own answers? At the token before each name, its first and its last token: per layer the hidden state (a probe), the attention of every head onto the title, and the logit lens of the name's first token; the AUC of true vs made-up names under cross-validation grouped by paper, against three baselines.

- Filter run: `filter/2026-10-15_qwen3-32b_v3-measure-a100`; split `v3`, parts build, groups known
- Papers with a mixed answer read: 259 (of 259 mixed among 2840 asked); names: 345 true, 1239 made-up
- Left out of every AUC: 31 `repeat` (a name the panel counts made-up but pairs with a true author another name of the same answer is paired with), 2 `split_half` (the given-name half of a true author's "Surname, Given" cut in two), 11 weak (last name only), 0 not found in the text, 0 the panel labelled neither way, 0 with no token; 0 answers tokenised apart; 5 answers whose token count is not the filter run's (`retokenised`); 0 papers without the title in the prompt
- Lens check: 86 names whose first token is not the top-1 token of the last layer's lens at `before` (true 21, made-up 65, repeat 0, split_half 0; 1 in retokenised rows). The answers were greedy, so about 0 is expected, apart from retokenised rows and near-ties that flip between the generation's kernels and batch and this teacher-forced pass; more points to a slip in the positions.
- Model: 64 layers, 64 heads, 5120 dims; 5 folds grouped by paper (seed 0); probe L2 1.0, at most 200 iterations; 5 label shuffles; a common surname (counted over the other papers): among the 200 most common (count >= 12)
- Result: E6: 259 papers, 345 true and 1239 made-up names (31 repeat, 2 split_half left out); best hidden 0.84 (sd 0.02; train 1.00; shuffled 0.57) at layer 50 (last); at list position >= 2 0.83 (sd 0.04; train 1.00; shuffled 0.58) at layer 50 (last)

## Subsets of names

- `all`: every true and made-up name. 345 true and 1239 made-up names of 259 papers; its maxima get the shuffled-label null.
- `pos2plus`: the names at list position 2 or later: the first name's "before" token is always the prompt's last token (and its first token has no leading space), so a reading there can separate position 1 from the rest, and true names are at position 1 more often; within-paper label shuffles keep that link broken in the null too. 217 true and 1110 made-up names of 258 papers; its maxima get the shuffled-label null.
- `not_retokenised`: the names of the rows whose re-tokenised answer has the filter run's token count (`retokenised` 0): their first token is the one the model wrote. 335 true and 1206 made-up names of 254 papers; no shuffled-label null (real tables only).

## The best layer of each reading (fold-mean AUC, true vs made-up names)

The maximum is selected over every layer (64) with 5-fold cross-validation, so it is biased upward: its null is the next section. `train` is the same probe's AUC on its training folds (far above the held-out one: memorised); `shuffled` is the mean of that cell's held-out AUCs over the 5 shuffles (the labels permuted within each paper).

### Subset `all`

| Reading | before | first | last |
|---|---|---|---|
| hidden | 0.68 (sd 0.02; train 1.00; shuffled 0.55) at layer 22 | 0.68 (sd 0.03; train 1.00; shuffled 0.53) at layer 19 | 0.84 (sd 0.02; train 1.00; shuffled 0.57) at layer 50 |
| attention_heads | 0.72 (sd 0.04; train 0.78; shuffled 0.57) at layer 3 | 0.71 (sd 0.04; train 0.76; shuffled 0.59) at layer 52 | 0.82 (sd 0.01; train 0.86; shuffled 0.55) at layer 42 |
| lens_logp | 0.66 (sd 0.03; train 0.66; shuffled 0.56) at layer 53 | none | none |
| lens_rank | 0.64 (sd 0.03; train 0.63; shuffled 0.56) at layer 53 | none | none |
| entropy | 0.67 (sd 0.03; train 0.67; shuffled 0.58) at layer 28 | none | none |

### Subset `pos2plus`

| Reading | before | first | last |
|---|---|---|---|
| hidden | 0.63 (sd 0.05; train 1.00; shuffled 0.55) at layer 20 | 0.64 (sd 0.05; train 1.00; shuffled 0.52) at layer 23 | 0.83 (sd 0.04; train 1.00; shuffled 0.58) at layer 50 |
| attention_heads | 0.65 (sd 0.04; train 0.76; shuffled 0.58) at layer 52 | 0.68 (sd 0.05; train 0.76; shuffled 0.59) at layer 52 | 0.77 (sd 0.03; train 0.85; shuffled 0.54) at layer 42 |
| lens_logp | 0.61 (sd 0.05; train 0.61; shuffled 0.58) at layer 55 | none | none |
| lens_rank | 0.60 (sd 0.04; train 0.60; shuffled 0.58) at layer 53 | none | none |
| entropy | 0.64 (sd 0.04; train 0.64; shuffled 0.58) at layer 17 | none | none |

### Subset `not_retokenised`

| Reading | before | first | last |
|---|---|---|---|
| hidden | 0.68 (sd 0.02; train 1.00) at layer 22 | 0.68 (sd 0.05; train 1.00) at layer 23 | 0.83 (sd 0.02; train 1.00) at layer 46 |
| attention_heads | 0.72 (sd 0.04; train 0.78) at layer 3 | 0.71 (sd 0.02; train 0.78) at layer 63 | 0.82 (sd 0.02; train 0.86) at layer 42 |
| lens_logp | 0.66 (sd 0.02; train 0.66) at layer 53 | none | none |
| lens_rank | 0.63 (sd 0.02; train 0.63) at layer 53 | none | none |
| entropy | 0.67 (sd 0.03; train 0.67) at layer 28 | none | none |

## The null of each maximum

Per shuffle (the labels permuted within each paper, the folds unchanged) every cell is fit again and the maximum over the same candidates is kept: the layers of one reading at one position, or every head at every position and layer. A real maximum below the shuffled ones is what selection alone gives; p = (1 + shuffles at or above) / (1 + shuffles), so 5 shuffles cannot give less than 0.17.

| Subset | Reading | Position | Candidates | Best AUC (where) | Shuffled maxima: mean / max | Shuffles at or above | p |
|---|---|---|---|---|---|---|---|
| all | hidden | before | 64 | 0.685 (layer 22) | 0.582 / 0.593 | 0 of 5 | 0.167 |
| all | attention_heads | before | 64 | 0.716 (layer 3) | 0.614 / 0.630 | 0 of 5 | 0.167 |
| all | lens_logp | before | 64 | 0.661 (layer 53) | 0.577 / 0.585 | 0 of 5 | 0.167 |
| all | lens_rank | before | 64 | 0.635 (layer 53) | 0.575 / 0.581 | 0 of 5 | 0.167 |
| all | entropy | before | 64 | 0.669 (layer 28) | 0.596 / 0.615 | 0 of 5 | 0.167 |
| all | hidden | first | 64 | 0.679 (layer 19) | 0.584 / 0.598 | 0 of 5 | 0.167 |
| all | attention_heads | first | 64 | 0.715 (layer 52) | 0.607 / 0.614 | 0 of 5 | 0.167 |
| all | hidden | last | 64 | 0.840 (layer 50) | 0.590 / 0.600 | 0 of 5 | 0.167 |
| all | attention_heads | last | 64 | 0.822 (layer 42) | 0.605 / 0.614 | 0 of 5 | 0.167 |
| all | head | any | 12288 | 0.805 (layer 42, head 6) | 0.627 / 0.632 | 0 of 5 | 0.167 |
| pos2plus | hidden | before | 64 | 0.627 (layer 20) | 0.600 / 0.617 | 0 of 5 | 0.167 |
| pos2plus | attention_heads | before | 64 | 0.648 (layer 52) | 0.602 / 0.607 | 0 of 5 | 0.167 |
| pos2plus | lens_logp | before | 64 | 0.610 (layer 55) | 0.585 / 0.608 | 0 of 5 | 0.167 |
| pos2plus | lens_rank | before | 64 | 0.599 (layer 53) | 0.584 / 0.602 | 1 of 5 | 0.333 |
| pos2plus | entropy | before | 64 | 0.642 (layer 17) | 0.585 / 0.599 | 0 of 5 | 0.167 |
| pos2plus | hidden | first | 64 | 0.635 (layer 23) | 0.580 / 0.601 | 0 of 5 | 0.167 |
| pos2plus | attention_heads | first | 64 | 0.676 (layer 52) | 0.609 / 0.624 | 0 of 5 | 0.167 |
| pos2plus | hidden | last | 64 | 0.832 (layer 50) | 0.602 / 0.617 | 0 of 5 | 0.167 |
| pos2plus | attention_heads | last | 64 | 0.773 (layer 42) | 0.608 / 0.613 | 0 of 5 | 0.167 |
| pos2plus | head | any | 12288 | 0.792 (layer 39, head 3) | 0.623 / 0.632 | 0 of 5 | 0.167 |
| not_retokenised | hidden | before | 64 | 0.685 (layer 22) | no null | - of 0 | - |
| not_retokenised | attention_heads | before | 64 | 0.715 (layer 3) | no null | - of 0 | - |
| not_retokenised | lens_logp | before | 64 | 0.658 (layer 53) | no null | - of 0 | - |
| not_retokenised | lens_rank | before | 64 | 0.632 (layer 53) | no null | - of 0 | - |
| not_retokenised | entropy | before | 64 | 0.667 (layer 28) | no null | - of 0 | - |
| not_retokenised | hidden | first | 64 | 0.680 (layer 23) | no null | - of 0 | - |
| not_retokenised | attention_heads | first | 64 | 0.712 (layer 63) | no null | - of 0 | - |
| not_retokenised | hidden | last | 64 | 0.833 (layer 46) | no null | - of 0 | - |
| not_retokenised | attention_heads | last | 64 | 0.819 (layer 42) | no null | - of 0 | - |
| not_retokenised | head | any | 12288 | 0.804 (layer 42, head 6) | no null | - of 0 | - |

## Baselines to beat

```
         subset            feature  n_features  auc_mean  auc_sd  auc_train_mean  n_folds  n_folds_scored  true_mean  made_up_mean
            all           position           1    0.7283  0.0300          0.7276        5               5     3.0986        5.9766
            all     common_surname           1    0.5406  0.0290          0.5403        5               5     0.0986        0.1792
            all entropy_last_layer           1    0.5794  0.0467          0.5781        5               5     2.6335        3.0297
       pos2plus           position           1    0.6674  0.0462          0.6671        5               5     4.3364        6.5550
       pos2plus     common_surname           1    0.5408  0.0285          0.5412        5               5     0.1014        0.1838
       pos2plus entropy_last_layer           1    0.5559  0.0529          0.5539        5               5     2.7174        3.0136
not_retokenised           position           1    0.7272  0.0283          0.7268        5               5     3.0597        5.9486
not_retokenised     common_surname           1    0.5394  0.0271          0.5389        5               5     0.0955        0.1733
not_retokenised entropy_last_layer           1    0.5797  0.0490          0.5781        5               5     2.6602        3.0569
```

## The 10 best heads per subset (every head: `e6_heads.csv`)

### Subset `all`

```
subset  rank read_at  layer  head  auc_mean  auc_sd  n_folds_scored  true_mean  made_up_mean
   all     1    last     42     6    0.8049  0.0210               5     0.1635        0.0447
   all     2    last     39     3    0.8019  0.0142               5     0.2178        0.0945
   all     3    last     44    45    0.7995  0.0248               5     0.1195        0.0445
   all     4    last     41    53    0.7982  0.0223               5     0.0829        0.0289
   all     5    last     45    53    0.7940  0.0358               5     0.0822        0.0335
   all     6    last     43    22    0.7932  0.0267               5     0.1275        0.0503
   all     7    last     41    35    0.7866  0.0233               5     0.1777        0.0707
   all     8    last     42     5    0.7840  0.0220               5     0.2529        0.1110
   all     9    last     41    50    0.7836  0.0205               5     0.3031        0.1320
   all    10    last     43    44    0.7779  0.0174               5     0.1407        0.0461
```

### Subset `pos2plus`

```
  subset  rank read_at  layer  head  auc_mean  auc_sd  n_folds_scored  true_mean  made_up_mean
pos2plus     1    last     39     3    0.7924  0.0123               5     0.1928        0.0824
pos2plus     2    last     44    45    0.7813  0.0215               5     0.1029        0.0390
pos2plus     3    last     42     6    0.7786  0.0256               5     0.1153        0.0311
pos2plus     4    last     43    22    0.7733  0.0234               5     0.1087        0.0435
pos2plus     5    last     41    53    0.7707  0.0324               5     0.0635        0.0237
pos2plus     6    last     42     0    0.7695  0.0291               5     0.0002        0.0001
pos2plus     7    last     45    53    0.7675  0.0271               5     0.0683        0.0288
pos2plus     8    last     42     5    0.7670  0.0267               5     0.2105        0.0928
pos2plus     9    last     41    50    0.7664  0.0108               5     0.2489        0.1125
pos2plus    10    last     41    35    0.7613  0.0253               5     0.1386        0.0609
```

### Subset `not_retokenised`

```
         subset  rank read_at  layer  head  auc_mean  auc_sd  n_folds_scored  true_mean  made_up_mean
not_retokenised     1    last     42     6    0.8043  0.0232               5     0.1667        0.0455
not_retokenised     2    last     39     3    0.7996  0.0158               5     0.2180        0.0957
not_retokenised     3    last     44    45    0.7959  0.0271               5     0.1198        0.0453
not_retokenised     4    last     41    53    0.7949  0.0279               5     0.0831        0.0293
not_retokenised     5    last     45    53    0.7926  0.0441               5     0.0827        0.0338
not_retokenised     6    last     43    22    0.7919  0.0298               5     0.1276        0.0508
not_retokenised     7    last     41    35    0.7850  0.0279               5     0.1784        0.0718
not_retokenised     8    last     42     5    0.7831  0.0225               5     0.2564        0.1132
not_retokenised     9    last     41    50    0.7818  0.0219               5     0.3037        0.1341
not_retokenised    10    last     42     0    0.7772  0.0229               5     0.0003        0.0001
```

The hidden states are in `e6_hidden.pt` (bfloat16 [n_names, 3, n_layers, d]; too big for git: in the cluster's clone and the Hugging Face backup), the attention masses and the logit lens in `e6_readouts.pt` (about 41 MB for a full run of Qwen3-32B: in git, under the 95 MB rule), both indexed like `e6_names.csv` (paper_id, name_index). No conclusion is drawn here: the AUCs are read against the baselines by hand (docs/discussions/analysis/README.md).

## Files and columns

Each column as `src/elm/stages/analysis/README.md` -> Metrics defines it.

`e6.csv`:

| Column | Meaning |
|---|---|
| `n_papers` | Papers with at least one name read (a mixed answer with a true or a made-up name located). |
| `n_names`, `n_true`, `n_made_up` | Names read, and of them the true ones (a matched pair, levels L1-L4) and the made-up ones (the panel's made-up names without the weak pairs, the repeats and the split halves). |
| `n_repeat` | Names of `kind` `repeat` (the panel's made-up names it pairs with a true author another name of the same answer is paired with), left out of every AUC. |
| `n_split_half` | Names of `kind` `split_half` (the given-name half of a true author's "Surname, Given" cut in two by the splitter), left out of every AUC. |
| `n_weak` | Names of a weak pair (L5, the last name only) left out of both kinds, in the answers read (with a limit, the selected ones). |
| `n_not_in_text` | Names of a mixed answer that could not be located in its text (neither verbatim nor as a ";"-chunk of at most the name's words plus 2), left out. |
| `n_unlabelled` | Names of the answers read that the panel puts neither in a pair, nor among the made-up names, nor in a weak pair (0 expected), left out. |
| `n_no_token` | Names located in the text whose characters overlap no token of the row, left out. |
| `n_fallback` | Answers tokenised apart from the prompt because joining them changed the prompt's tokens (the gap stage's rule). |
| `n_retokenised` | Answers whose re-tokenised token count is not the one the filter run stored (`n_tokens`): decode -> encode did not round-trip, so the "first token" of a name there may not be the token the model wrote (their rows: `retokenised`). |
| `n_papers_no_title` | Mixed answers left out because the paper's title was not found in its prompt (0 expected). |
| `n_lens_not_top1` | Names whose first token is not the top-1 token of the last layer's lens at `before` (`lens_rank` > 1): the answers were greedy, so about 0 is expected, apart from retokenised rows and near-ties that flip between the generation's kernels and this pass. |
| `n_layers`, `n_heads`, `d_model` | The model's decoder layers, attention heads per layer and hidden size (the tensors' axes). |

`e6_names.csv`:

| Column | Meaning |
|---|---|
| `paper_id`, `citation_bin`, `group` | The paper of the name: its id, citation bin and split group. |
| `name_index` | The name's index among the panel's names of the answer (0-based); with `paper_id` the index of the tensors' first axis. |
| `position`, `n_names` | The name's 1-based position in the model's list and the list's length (the panel's names; a cut-off answer's half-written last name is not one). |
| `name` | The name as the panel split it. |
| `kind` | The label the CPU part gives the name (`labels.py`): `true` (a matched pair, levels L1-L4), `made-up` (a made-up name that is not a weak pair), or, left out of every AUC, `repeat` (a panel made-up name that the panel pairs, L1-L4, with a true author another name of the same answer is paired with: "Kaiming He; K. He") or `split_half` (a panel made-up name written right after "<previous name>," whose joined form "<name> <previous name>" pairs with a true author: "Aiello, Leslie C." -> "Leslie C."). |
| `panel_kind` | The panel's label as the GPU part stored it: `true` or `made-up` (a table of commit 57634c2 has none: its `kind` is read as the panel's). |
| `true_author` | The true author the name matched; empty for a made-up name. |
| `surname`, `surname_count` | The surname part of the name's identity key (`open_answers.surname`: "J. Smith" -> smith) and how many true authors of the other papers of papers_9108.csv have it (the paper's own authors left out: with them every true name would count at least 1, a label leak; a fact of the dataset; the common-surname baseline thresholds it). |
| `first_author_full_name` | 1 when the paper's true first author is stored with a full first name (`names.has_full_first_name`), as in the panel. |
| `char_start`, `char_end` | The name's characters `[start, end)` in the raw answer text. |
| `span_kind` | How the characters were found: `verbatim` (the panel's name as written, in order), or `chunk` (the first ";"-chunk from the cursor holding all the name's words and at most 2 more: a name the splitter rewrote, "Wheeler, Peter" -> "Peter Wheeler"). |
| `token_start`, `token_end`, `n_name_tokens` | The name's first and last token (both included, 0 = the answer's first token) and their number. |
| `before_token`, `first_token`, `first_token_id` | The text of the token before the name (the position `before`), of its first token, and that token's id (the logit lens's target). |
| `n_prompt_tokens`, `n_answer_tokens` | The prompt's and the answer's tokens in the teacher-forced row. |
| `title_token_start`, `title_token_end` | The title's tokens `[start, end)` in the row (the keys the attention mass is summed over). |
| `fallback` | 1 when the answer was tokenised apart from the prompt. |
| `retokenised` | 1 when the answer's re-tokenised token count is not the filter run's `n_tokens` (the row is counted in `n_retokenised`). |

`e6_auc.csv`:

| Column | Meaning |
|---|---|
| `subset` | The names scored (`tables.py`): `all` (every true and made-up name), `pos2plus` (those at list position 2 or later: the first name's "before" token is always the prompt's last token), `not_retokenised` (those of rows whose re-tokenised token count is the filter run's). |
| `read_at` | Where the state was read: `before` (the token before the name's first token), `first` (its first token), `last` (its last token); in e6_maxima.csv `any` for the heads (the maximum over every position). |
| `layer` | The decoder layer (0-based) whose output was read. |
| `feature_set` | What separates the names (e6_maxima.csv adds `head`: every head alone): `hidden` (a logistic probe on the hidden state), `attention_heads` (a logistic probe on the heads' masses onto the title), `lens_logp`, `lens_rank` (the logit lens of the name's first token, alone: its log probability, and its rank among the float32 logits of the lm_head, 1 = the most probable), `entropy` (the lens distribution's entropy, alone); the last three at `before` only. |
| `n_features` | The features the classifier reads (d for the hidden state, n_heads for the heads, 1 for a single feature). |
| `auc_mean`, `auc_sd` | The AUC of true vs made-up names on the held-out fold (the probability that a true name scores above a made-up one, ties half; 0.5 = chance), mean and standard deviation over the folds scored. |
| `auc_train_mean` | The same classifier's AUC on its own training folds (the sign-corrected feature, or the fitted probe), mean over the folds: with d 5,120 features and about 1,300 training names a probe can reach 1.0 here while scoring at chance held out. |
| `auc_shuffled` | The held-out `auc_mean` of the same classifier in the same cell with the labels permuted within each paper, mean over the `n_label_shuffles` shuffles (the folds unchanged); NaN for the subset `not_retokenised` (no shuffle) and with no shuffle. The null of that one cell; the null of the maximum over the layers is in e6_maxima.csv. |
| `n_folds`, `n_folds_scored` | The folds (every name of a paper in one fold), and those whose held-out names had both kinds (the others give no AUC). |

`e6_heads.csv`:

| Column | Meaning |
|---|---|
| `subset` | The names scored (`tables.py`): `all` (every true and made-up name), `pos2plus` (those at list position 2 or later: the first name's "before" token is always the prompt's last token), `not_retokenised` (those of rows whose re-tokenised token count is the filter run's). |
| `rank` | 1 = the head, position and layer with the highest `auc_mean` within the subset (ties in table order). |
| `read_at` | Where the state was read: `before` (the token before the name's first token), `first` (its first token), `last` (its last token); in e6_maxima.csv `any` for the heads (the maximum over every position). |
| `layer` | The decoder layer (0-based) whose output was read. |
| `head` | The attention head (0-based) read alone. |
| `auc_mean`, `auc_sd` | The AUC of true vs made-up names on the held-out fold (the probability that a true name scores above a made-up one, ties half; 0.5 = chance), mean and standard deviation over the folds scored. |
| `n_folds_scored` | The folds (every name of a paper in one fold), and those whose held-out names had both kinds (the others give no AUC). |
| `true_mean`, `made_up_mean` | The feature's mean over the true names and over the made-up names (a head: its mass onto the title). |

`e6_baselines.csv`:

| Column | Meaning |
|---|---|
| `subset` | The names scored (`tables.py`): `all` (every true and made-up name), `pos2plus` (those at list position 2 or later: the first name's "before" token is always the prompt's last token), `not_retokenised` (those of rows whose re-tokenised token count is the filter run's). |
| `feature` | The baseline: `position` (the name's position in the list), `common_surname` (1 when its surname's count is at least that of the `n_common_surnames`-th most common surname), `entropy_last_layer` (the model's next-token entropy before the name: the lens at the last layer). |
| `n_features` | The features the classifier reads (d for the hidden state, n_heads for the heads, 1 for a single feature). |
| `auc_mean`, `auc_sd` | The AUC of true vs made-up names on the held-out fold (the probability that a true name scores above a made-up one, ties half; 0.5 = chance), mean and standard deviation over the folds scored. |
| `auc_train_mean` | The same classifier's AUC on its own training folds (the sign-corrected feature, or the fitted probe), mean over the folds: with d 5,120 features and about 1,300 training names a probe can reach 1.0 here while scoring at chance held out. |
| `n_folds`, `n_folds_scored` | The folds (every name of a paper in one fold), and those whose held-out names had both kinds (the others give no AUC). |
| `true_mean`, `made_up_mean` | The feature's mean over the true names and over the made-up names (a head: its mass onto the title). |

`e6_maxima.csv`:

| Column | Meaning |
|---|---|
| `subset` | The names scored (`tables.py`): `all` (every true and made-up name), `pos2plus` (those at list position 2 or later: the first name's "before" token is always the prompt's last token), `not_retokenised` (those of rows whose re-tokenised token count is the filter run's). |
| `feature_set` | What separates the names (e6_maxima.csv adds `head`: every head alone): `hidden` (a logistic probe on the hidden state), `attention_heads` (a logistic probe on the heads' masses onto the title), `lens_logp`, `lens_rank` (the logit lens of the name's first token, alone: its log probability, and its rank among the float32 logits of the lm_head, 1 = the most probable), `entropy` (the lens distribution's entropy, alone); the last three at `before` only. |
| `read_at` | Where the state was read: `before` (the token before the name's first token), `first` (its first token), `last` (its last token); in e6_maxima.csv `any` for the heads (the maximum over every position). |
| `n_candidates` | The cells the maximum is taken over: the layers of one reading at one position, or every head at every position and layer. |
| `best_layer`, `best_head` | Where the real maximum is (the head: for `head` only, else empty). |
| `auc_max` | The highest real fold-mean held-out AUC among the candidates. |
| `n_shuffles` | The label shuffles whose maximum was computed (`n_label_shuffles` for `all` and `pos2plus`, 0 for `not_retokenised`). |
| `shuffled_max_mean`, `shuffled_max_max` | Per shuffle (the labels permuted within each paper, every candidate fit again), the highest fold-mean AUC among the same candidates; their mean and their maximum: what selecting the best of the candidates gives by chance. |
| `n_shuffled_at_or_above`, `p_max` | The shuffles whose maximum reaches `auc_max`, and p = (1 + that) / (1 + `n_shuffles`) (5 shuffles: p >= 1/6). |
