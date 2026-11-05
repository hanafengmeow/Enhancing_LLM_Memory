# Figures of `2026-11-05_qwen3-32b_direction-cosines`

`direction_cosines_bins.png`: each citation bin's (left) and group's (right) mean difference against the other build papers' mean, cosine by layer (`e7.csv` cosine_leave_out), the grey band the random-subset null. `direction_cosines_recall.png`: the true-minus-invented direction of the E6 states against the CAA mean vector, cosine by layer and read position (`e7_recall.csv`), the shuffled-label null as a band (every name) and dotted lines (position 2+).

Drawn from the run's own tables by the stage's `figures.py` (`scripts/figures.py <run>` draws them again); the tables are the record, the figures may be redrawn by a later commit.

- Code commit that drew them: `1fd4e4633a4184387656add0883b35867e52e1d1` (uncommitted code changes when the figures were drawn)
- `figures/direction_cosines_bins.png`
- `figures/direction_cosines_recall.png`
