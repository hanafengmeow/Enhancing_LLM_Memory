"""The choose step (GPU): per distinct question text with 2 or more options, the model is shown its options on one
line separated by "; ", without numbers, in up to n_orders seeded orders (the full run: 8), and writes the one it is sure of, or "none"
(docs/designdoc.md, choose; the prompt approved by the user on 2026-12-09). The written text is stored raw."""
