"""caa2 (CAA-2): the steering vector read from the model's own generation instead of a multiple choice. For each build
paper the pair (x, y+, y-) = the open question, the true author list and the model's own greedy answer; later the
per-paper difference of hidden states on y+ against y-, then the mean. One sub-package per step (docs/designdoc.md):
``pairs`` (the data file both CAA-2 and BiPO read). Imports shared_core and itself only (structure.md section 6)."""
