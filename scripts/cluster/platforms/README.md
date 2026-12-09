# scripts/cluster/platforms/

One file per cluster, `<name>.sh`, sourced by `scripts/cluster/env.sh` for `ELM_PLATFORM=<name>` (`submit.sh --platform
<name>`; default `explorer`). Each file sets the same names: the account, the store, the conda module, the GPU and CPU
partitions with their hours, the per-user limits and `elm_gpu_args` (the list is at the top of `explorer.sh`).
Written: `explorer.sh`, `delta.sh` (NCSA Delta, the PI's ACCESS allocation: H200 only, CPU jobs on one A40 because the
account takes GPU jobs only, and a refusal when the hours asked could exceed the allocation's balance).
`aicr.sh` (AICR, the Massachusetts AI Hub's B200 cluster, the PI's project p2026_0141_neu; 2026-12-07): B200 only, on
b200-batch, b200-fullnode (a whole node of 8 cards, `--shards 8 --pack`, planned before b200-batch) or b200-devel;
HyperQueue since 2026-12-09 (`submit.sh --platform aicr --hq --gpu b200`: one card and 179 GiB; workers by hand, no
allocation queue).
