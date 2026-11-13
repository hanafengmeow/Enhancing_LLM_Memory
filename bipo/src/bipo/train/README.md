# train: one BiPO vector at one layer

Trains the vector on the training pairs (the pairs of the build papers of the experiment file's `groups`, from CAA-2's
pairs file: every build paper, or the known ones), every epoch saves it and checks it on the eval pairs (the tune papers
of `eval_groups`: the known ones) under +v and -v, and records every step. One run = one version (verbatim
or rewritten) x one layer.

| File | What |
|---|---|
| `loss.py` | the BiPO loss as the authors compute it: the sum of the answer's token log p, `-log sigmoid(d * (reward+ - reward-))`, and `agree` |
| `vector.py` | the trainable vector (zeros at the start), added times the sign at every position of one layer's output; `freeze` |
| `batches.py` | a batch's token rows: the question, the answer, the end-of-turn token; only the answer and the end token scored |
| `pairs.py` | reading a copied pairs file and selecting a version's pairs (left-out pairs counted by reason) |
| `steps.py` | one optimizer step (reference without the vector, policy under d * v, the same batch) and the eval pass |
| `tracking.py` | the step and epoch rows to the csv files and, when the experiment file asks, to W&B |
| `pipeline.py` | `run_train`: the experiment file, the inputs, the epochs, the vectors, the resume, the run record |
| `results.py` | the files and every column (`STEP_COLUMNS`, `EPOCH_COLUMNS`), the loaders, the README |

Reads: `data/inputs/<pairs>`, `data/inputs/<eval_pairs>` (copies of CAA-2's pairs runs, manifest.csv),
`data/inputs/<caa_vector>` (CAA's mean vectors, for one cosine); the model of models.yaml.
Writes: `data/runs/train/<date>_<model>_<tag>-L<layer>/` (results.py lists every file).

## Metrics

Every column of `steps.csv` and `epochs.csv` is defined in `results.py` (`STEP_COLUMNS`, `EPOCH_COLUMNS`) and written into
each run's README. The two that need a word here:

| Column | Meaning |
|---|---|
| agree | share of a batch's pairs the push moved the way this step's d asks (d * margin > 0); higher is better under +v and -v alike (user, 2026-11-12) |
| eval_loss | mean of the eval pairs' loss under +v and under -v (the authors' held-out check, both directions); the run's `best_epoch` is the epoch with the lowest one, a pointer only: the epoch used is chosen by M in the later tune step |
| best_so_far | 1 for an epoch whose eval_loss is below every earlier one; W&B shows the same minimum in the run's summary |
| kl | KL(with the push \|\| without it) of the next-token distribution over the answers' scored tokens: how much the vector changes the model there; recorded, not part of the loss |
| rel_norm | the vector's length / the median length of the layer's unpushed states at the last question token and the answer tokens (no end token): CAA's unit (its typical norm's positions; here on the teacher-forced y+ and y- answers), so it reads next to CAA's doses |
| rel_norm_all | the vector's length / the median over every real token, where the vector is added (mostly question tokens); our own measure, not CAA's unit |
| eval_dlogp_pos_plus, eval_dlogp_neg_plus | how much +v moved log p(y+) and log p(y-) on the eval pairs: a loss can improve by lowering the model's own answer alone |

Refusals: a key of the experiment file missing or unknown, a value out of range, positions other than `all`, W&B asked
for but not installed or its key file missing, a pairs row without a needed column, a paper twice, an unknown group or
version, no pair left, a run folder holding other settings or begun with another model or chat template.
