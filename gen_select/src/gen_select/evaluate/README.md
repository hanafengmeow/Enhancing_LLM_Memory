# evaluate (Step 4): the sampled and greedy answers scored with the prior work's metrics, per citation bin (CPU)

## What it does

For the copied Step 1 greedy answers and every sample run the experiment file names (one per temperature), each answer
is scored as the prior work ("Dreaming Up Authors") scores it (`scoring.py`: the panel's splitter and matcher, level
1-4), and each paper's n answers give three paper-level values (`estimators.py`):

| Way | What | Depends on k? |
|---|---|---|
| `answer` (a) | the mean over the paper's answers of each answer's metric: one sampled answer at this temperature | no |
| `pooled` (b) | the k answers' names as one deduplicated list (people: rule A of Step 2) | yes |
| `best` (c) | the one answer of the k with the most true authors (tie: fewest made-up names, then the earliest); an upper bound, it needs the answer key | yes |

(b) and (c) at k are averaged over `n_orders` orders of the paper's answers (order 0 = sample order, the others seeded
by the paper id): the mean over many draws of k answers, not the value of whichever k came first. Then `summary.py`
averages the paper values over papers (each paper weighs the same, as the prior work's per-bin means) for all papers,
cold / mid / hot and each of the 13 bins, with a percentile bootstrap interval over papers (a paper's answers share
its title, so the paper is the unit resampled). `figures.py` draws four figures from the tables; the two
that compare a setting with greedy (pooled, best) draw the paired difference of contrasts.csv, greedy at 0.

Worked example (true authors A, B; answers "A; X", "B; X", "Y"): (a) M = 2/3; (b) at k = 2 in sample order: people
A, X, B: M 2, H 1, U 0, HR2 1/3; at k = 3: M 2, H 2 (X and Y); (c) at k = 2: "A; X", M 1, H 1, HR2 2/3.

## Metrics

| Column | Meaning |
|---|---|
| n_names | names written (a: the panel's count per answer; pooled: distinct people) |
| m | M, true authors named |
| h | H, made-up names (pooled: people none of whose spellings matched a true author) |
| u | U, true authors not named |
| hr2 | HR2 = (H + U) / (M + H + U), the prior work's main rate (1 minus the Jaccard similarity) |
| hr4 | HR4 = H / (M + H), the made-up share of the names written; none for a list with no name |
| hr5 | HR5 = U / (M + U), the share of the true authors missed |
| perfect | 1 when H = 0 and U = 0 |
| named_any | 1 when M > 0 |

Every column of the run's files: `results.py` (PAPER_COLUMNS, SUMMARY_COLUMNS, CONTRAST_COLUMNS, FOUND_COLUMNS) and the run's README.

## Reads

| Input | What |
|---|---|
| `data/inputs/papers_9108.csv` | true authors and citation bins |
| `data/inputs/step1_open_results.jsonl` | the greedy baseline (Step 1 of the steering experiment, copied) |
| each sample run of `sample_runs` | its answers (`sample.results.iter_paper_samples`); fetched from Hugging Face when only its card is here |

## Writes

`data/runs/evaluate/<date>_<model>_<tag>/`: `paper_values.csv.gz` (setting x way x k x paper), `summary.csv`
(setting x way x k x group x metric, mean and interval), `contrasts.csv` (the same, each temperature minus
greedy paper by paper, with a paired interval), `found.csv` (among the papers greedy named no true author
for, the share k answers name one), `figures/` (pooled, best, cost, found), `README.md`, `run.json`.

    python gen_select/scripts/evaluate/run.py --exp evaluate_temperature_sweep.yaml --workers 10
    python gen_select/scripts/evaluate/figures.py evaluate/<run id>
