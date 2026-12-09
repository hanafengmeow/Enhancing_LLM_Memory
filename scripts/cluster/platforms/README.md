# scripts/cluster/platforms/

One file per cluster, `<name>.sh`, sourced by `scripts/cluster/env.sh` for `ELM_PLATFORM=<name>` (`submit.sh --platform
<name>`; default `explorer`). Each file sets the same names: the account, the store, the conda module, the GPU and CPU
partitions with their hours, the per-user limits and `elm_gpu_args` (the list is at the top of `explorer.sh`).
Written: `explorer.sh`, `delta.sh` (NCSA Delta, the PI's ACCESS allocation: H200 only, CPU jobs on one A40 because the
account takes GPU jobs only, and a refusal when the hours asked could exceed the allocation's balance).
`aicr.sh` (AICR, the Massachusetts AI Hub's cluster, the PI's project p2026_0141_neu; 2026-12-07): two cards, each on
partitions of its own (`elm_card_partitions`, the first the default; submit.sh refuses a partition without the card):
`--gpu b200` on b200-batch, b200-fullnode or b200-devel, `--gpu rtx6000` (RTX PRO 6000) on rtx-batch or rtx-devel;
HyperQueue tasks with `--hq --gpu b200`, or `--hq --gpu rtx6000 --pool rtx`. The cards, the partitions, the workers
and what the code does and does not guarantee about which card a job lands on: docs/cluster_explorer.md d (AICR).
