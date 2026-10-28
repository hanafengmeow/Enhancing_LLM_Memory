# gen-select: track

## Made
- Team Google Doc, Design Doc tab: Step 1, Step 2 and the Runs table (2026-10-27/28).
- gen_select/ (2026-10-28): the folder and its experiments.txt line, data/inputs/papers_9108.csv with manifest.csv,
  Step 1 `sample` (src/gen_select/sample/: sampling.py, pipeline.py, results.py; scripts/sample/run.py;
  config/experiments/sample_t07.yaml; tests), docs/designdoc.md.

## Now
- Step 1 (step answer): the first run is answer_sample_t07_qwen.yaml (0.7, top-p 0.8, top-k 20; user, 2026-10-28);
  greedy split into its own kind, not run (the baseline is the copied Step 1 greedy). Waits for code-review, then
  gpu-jobs proposes the platform and submits after the user's yes.

## Next
- Step 2 (group the answers, CPU) once Step 1's run is in; then Step 3 (the multiple choice, GPU) and the scoring.
