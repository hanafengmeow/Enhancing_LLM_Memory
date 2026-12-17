"""Recognition of a model's own candidate answers (docs/discussions/codex/design/2026-12-16_name_selection_ab.md): the
dataset-free kernel shared by starts_choice and popqa. Scheme A (binary.py: one candidate, the Yes/No label
log-probabilities), scheme B (comparative.py: balanced windows of up to group_size candidates, the model copies the
ones it picks; grouping.py: the window schedule), and the pure selection rules (selection.py). Nothing here reads a
gold answer, a file or a dataset name; the experiments pass rendered prompts and candidates in."""
