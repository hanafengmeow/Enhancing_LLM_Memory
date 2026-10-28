# scripts/cluster/platforms/

One file per cluster, `<name>.sh`, sourced by `scripts/cluster/env.sh` for `ELM_PLATFORM=<name>` (`submit.sh --platform
<name>`; default `explorer`). Each file sets the same names: the account, the store, the conda module, the GPU and CPU
partitions with their hours, the per-user limits and `elm_gpu_args` (the list is at the top of `explorer.sh`).
Written: `explorer.sh`. NCSA Delta's file waits for its trial (job arrays, afterok, a partition for the CPU jobs).
