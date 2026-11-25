"""starts_choice: forced answer starts and the model's own choice. For a question, the k most likely distinct first
answer tokens are each forced and completed greedily, and the model chooses among its own completions in a
multiple-choice question; the comparator pool is ordinary sampling. Graduated from the study experimental/routes to
confirm its tune result on the test part of split v3 (docs/designdoc.md). One sub-package per step: ``answer`` (GPU:
the pools, the forward scores, the choice questions) and ``evaluate`` (CPU: the returned answers against the true
authors). Imports shared_core and itself only (structure.md section 6)."""
