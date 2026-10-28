# gen-select: track

## Made
- Team Google Doc, Design Doc tab: Step 1, Step 2 and the Runs table (2026-10-27/28).
- gen_select/ (2026-10-28): the folder and its experiments.txt line, data/inputs/papers_9108.csv with manifest.csv,
  Step 1 as two steps, `sample` (src/gen_select/sample/, scripts/sample/run.py, config/experiments/sample_t07_p08_k20.yaml
  and sample_t07_nocut.yaml) and `greedy` (src/gen_select/greedy/, scripts/greedy/run.py, greedy_full.yaml), the code they
  share in src/gen_select/common/; data/inputs/step1_open_results.jsonl (the baseline); tests; docs/designdoc.md.

## Now
- Step 1 (steps sample and greedy, shared code in common/): the first run is sample_t07_p08_k20.yaml (0.7, top-p 0.8, top-k 20; user, 2026-10-28);
  greedy is its own step, not run (the baseline is the copied Step 1 greedy). Waits for code-review, then
  gpu-jobs proposes the platform and submits after the user's yes.

## Next
- Step 2 coded (group/: three ranking rules, one file each); its experiment file is written once Step 1's run
  exists (it names the run). Then Step 3 (the multiple choice, GPU) and the scoring.
