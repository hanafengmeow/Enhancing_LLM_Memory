# Figures of `2026-11-05_qwen3-32b_direction-cosines`

`direction_cosines_bins.png`: the mean CAA (contrastive activation addition) difference of each citation bin and each group of the 3,446 build papers against the other papers' mean, cosine by layer (`e7.csv` cosine_leave_out; upper row), and at layers 24, 48 each subset's cosine next to its own random-subset null (lower row). `direction_cosines_recall.png`: mean hidden state before (at, after) a true name minus before an invented name in the model's own answers (the recall-states run, 345 true and 1,239 invented names) against the CAA (contrastive activation addition) mean vector, cosine by layer and read position (`e7_recall.csv`), each subset's shuffled-label null as a band (every name) or dotted lines (position 2+).

Drawn from the run's own tables by the stage's `figures.py` (`scripts/figures.py <run>` draws them again); the tables are the record, the figures may be redrawn by a later commit.

- Code commit that drew them: `3c8245b6a99a6a2d693a24532ac55aa91b0ee085` (uncommitted code changes when the figures were drawn)
- `figures/direction_cosines_bins.png`
- `figures/direction_cosines_recall.png`
