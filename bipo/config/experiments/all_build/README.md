# all_build: BiPO trained on every build paper

A separate sub-experiment of bipo/ (user, 2026-11-17: "必须和之前的实验分开来 单独一个文件夹"): the same code, inputs and
training settings as bipo/'s known-only vectors, but the vector is trained on every build paper of split v3, the groups
known, notsure and recalled (3,446 papers), not on the known ones only (2,840). Why: the known-only vectors' tune gains
did not replicate on the test part (observations/interventions.md 2026-11-17 bipo-test-all-11), and the user asked
whether training on a fairer sample changes that.

| File | Step | Run folder (bipo/data/runs/) |
|---|---|---|
| train_verbatim_all.yaml | train, verbatim, layer 24 (--layer 24); training pairs and per-epoch eval pairs of known + notsure + recalled | train/2026-11-17_qwen3-32b_all-verbatim-L24 |
| tune_verbatim_all_L24.yaml | tune: 3 epochs x 3 strengths + 4 random directions per strength, 1,833 tune papers | tune/<date>_qwen3-32b_all-verbatim-L24 |
| tune_test_verbatim_all_L24.yaml | test: epoch 20, strength 1, 20 random directions, 3,829 test papers | tune/<date>_qwen3-32b_test-all-verbatim-L24 |

The test setting is fixed before the tune answers exist (the paper's choice, and the setting of the known-only headline
test tune_test_verbatim_L24.yaml), so the two vectors are compared one to one on the same 3,829 test papers. Job specs:
bipo/jobs/all_build/. Every run folder's name starts with `all-` or `test-all-`, so no run of this sub-experiment
mixes with the known-only runs.
