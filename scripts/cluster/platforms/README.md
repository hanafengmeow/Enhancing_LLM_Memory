# scripts/cluster/platforms/

One file per cluster, `<name>.sh`, sourced by `scripts/cluster/env.sh` for `ELM_PLATFORM=<name>` (`submit.sh --platform
<name>`; default `explorer`). Each file sets the same names: the account, the store, the conda module, the GPU and CPU
partitions with their hours, the per-user limits and `elm_gpu_args` (the list is at the top of `explorer.sh`).
Written: `explorer.sh`, `delta.sh` (NCSA Delta, the PI's ACCESS allocation: H200 only, CPU jobs on one A40 because the
account takes GPU jobs only, and a refusal when the hours asked could exceed the allocation's balance).
`aicr.sh` (AICR, the Massachusetts AI Hub's cluster, the PI's project p2026_0141_neu; 2026-12-07): two cards, each on
partitions of its own (`elm_card_partitions`, the first the default; submit.sh refuses a partition without the card).
`--gpu b200` (180 GB a card: holds Qwen2.5-72B in bf16) on b200-batch, b200-fullnode (a whole node of 8 cards,
`--shards 8 --pack`, planned before b200-batch) or b200-devel; `--gpu rtx6000` (RTX PRO 6000, 96 GB a card: Qwen3-32B
fits on one, Qwen2.5-72B does not; gres `gpu:rtx_pro_6000`, 8 a node on nodes a0001-a0017, each with 128 CPUs and
2,321,574 MB RAM, so a packed 8-card job's 384G and 32 CPUs fit; 2026-12-09) on rtx-batch (up to 24 h) or rtx-devel
(up to 4 h). HyperQueue since 2026-12-09, workers by hand, no allocation queue: `submit.sh --platform aicr --hq --gpu
b200` asks for one card and 179 GiB; `--hq --gpu rtx6000 --pool rtx` asks for one card and `pool_rtx=1`, no vram, and
`--hq --gpu rtx6000` without the pool is refused. The RTX workers declare `pool_rtx` and no vram
(docs/cluster_explorer.md d). What the code guarantees is only that pool-rtx tasks stay on RTX workers and B200 tasks
on B200 workers: a Qwen3-32B job submitted with `--gpu b200` would still run on a B200. The user's rule that the B200
is for Qwen2.5-72B only is kept by submitting every 32B job with `--gpu rtx6000 --pool rtx` (or `--gpu rtx6000`
through sbatch).
