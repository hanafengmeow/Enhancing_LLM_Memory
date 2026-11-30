"""starts_choice: forced answer starts and the model's own choice. For a question, the 32 most likely distinct first
answer tokens are each forced and completed greedily; the completions that are author lists are grouped by the people
they name; and the model chooses among its own lists in a numbered question. The comparator pool is ordinary
sampling. Graduated from the study experimental/routes; run on all 9,108 papers (docs/designdoc.md). One sub-package
per step: ``answer`` (GPU: the pool's candidates and their forward scores), ``judge`` (an outside model through
OpenRouter: which candidates are author lists) and ``evaluate`` (CPU, parked: the scoring against the true authors).
The step that asks the question is not in the tree yet. Imports shared_core and itself only (structure.md section 6)."""
