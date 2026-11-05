# first_name: how far the true first author is from the first name the model writes (CPU)

## The question

CAA's Step 1 greedy answers write a true author first for 4.4% of the known papers (248 of 5,622 with two or more names;
`greedy_chain.csv`). A steering vector built from "the true list against the model's own greedy answer" would push every
paper the same way, so it can only flip a first name whose true alternative is already close in probability. This
analysis reads how close: for every paper, the probability of each first name the model wrote in gen-select's sampled
answers (Step 1 records each token's log p under the model's own distribution; every sample of a paper starts from the
same prompt, so the first names' probabilities compare directly), matched to the true authors, against the greedy first
name. It also answers the chain question on the greedy answers: when the first name is true, are the later names true
more often?

## What it does

| Part | Code | Reads | Writes |
|---|---|---|---|
| first names and their log p | `spans.py` (`first_name_of`: the text up to the first `;`, its tokens' log p summed, the `;` or end token included; no name, a segment that is not exactly one name, or a text cut before any `;` gives no first name) | the sample run, through `gen_select.sample.results.iter_paper_samples` inside `reading` | |
| per paper | `pipeline.paper_row` (the distinct first names, each scored by the panel against the true authors: `fa1` = the true first author, `first_is_any_true` = any true author; the greedy first name's log p when it was sampled; log10 ratios) | the papers, labels and greedy answers of `analysis/data/inputs/` | `papers.csv` |
| the chain question | `chain.py` (`later_names`, `chain_tables`: later true names = m minus first_is_any_true, capped; the shares' difference with a bootstrap interval) | the greedy answers and labels | `greedy_chain.csv`, `greedy_chain_bins.csv` |
| summary | `pipeline.summary_rows` (per group, and per group and bin: how many greedy first names are wrong, how many of those have the true first author among the sampled first names, the distribution of the log10 ratio) | `papers.csv` rows | `summary.csv` |

Every column is defined once, in `results.py`; the run's README prints them.

## Reads

| Input | What |
|---|---|
| the experiment file (`config/experiments/first_name_<what>.yaml`) | every key required: `description`, `step`, `model`, `tag`, `sample_folder` (another registered experiment), `sample_run` (`sample/<run id>` below its data/runs/), `greedy_answers`, `labels`, `papers` (files of `analysis/data/inputs/`), `n_boot`, `seed` |
| the sample run | complete, the same model, its answers file here (fetch it with core/scripts/fetch.py first), as many papers as the papers file |
| the inputs | copies of CAA's files (`analysis/data/inputs/manifest.csv` names the sources): the papers, Step 1's greedy rows (`results.GREEDY_FIELDS`), the label run's groups and bins (`results.LABEL_FIELDS`) |

## How to run

    python analysis/scripts/first_name/run.py --exp first_name_t07.yaml

The tokenizer of the model is loaded (the model is not); the run takes minutes on a laptop.
