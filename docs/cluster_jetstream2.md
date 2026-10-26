# Jetstream2 (Indiana University, NSF ACCESS): what it is and how it fits this project

Jetstream2 is a cloud of virtual machines (VMs), not a Slurm cluster: we rent a VM with a GPU by the hour, log in
with SSH and run our scripts there. There is no queue, no login node and no time limit per job; the price is that a
running VM costs service units (SUs) every hour, busy or idle. Nothing of ours runs there yet (2026-10-22): this file
is what was checked, what it means for our runs, and what must happen before a first run. The Explorer cluster we use
now is described in docs/cluster_explorer.md.

## Our access (checked in Exosphere and the ACCESS portal, 2026-10-22 and 2026-10-26)

| | |
|---|---|
| Account | ACCESS id `hfeng6` (registered 2026-10-20; Duo at every login) |
| Allocation | CIS240885 "Generative AI for Human-Centric Data Visualizations", the PI's (Prof. Yifan Hu, `yhu10`); ACCESS Discover, 2026-07-30 to 2027-07-29; shared with the PI's other students |
| Roles (ACCESS portal, 2026-10-26) | PI Yifan Hu; Allocation Managers Hana Feng (us), Xuefeng Li, Kefan Zhou; Users Yinghui Yang, Peng Zhang. A manager can exchange credits and add users |
| ACCESS credits not yet exchanged | **360,120** (2026-10-26): they can buy time on any ACCESS resource (allocations.access-ci.org/exchange_calculator) |
| Web console | Exosphere, https://jetstream2.exosphere.app/ (Add allocation, ACCESS CI) |
| GPU SUs left | **121,601** on 2026-10-26 (the portal: about 120K of 415K, 29%), after an exchange approved on 10-21 (on 10-22 Exosphere still showed 31,969); burning **144 SU/hour** (other members' VMs: 2 x g3.xl, 1 x g3.medium running): about 35 days at that rate (estimate) |
| GPU quota | A100 **2 of 2 in use** (by other members); L40S 0 of 0; **H100 0 of 0** |
| Other quota | instances 6 of 25, cores 72 of 404, RAM 264 GB of 1.5 TB, volumes 6 of 10, **storage 820 of 1,000 GB** |
| Other members' VMs and volumes | 6 VMs, 6 volumes: never touch them (stop, shelve, delete, attach) |

So on 2026-10-22 we cannot start a full GPU at all: both A100 slots are used, and H100 is not in the quota.

## Which GPU can hold Qwen3-32B

Qwen3-32B in bf16 needs 65.5 GB for its weights (docs/experiment_design.md step 5); the A100 80GB on Explorer ran
steering at batch 128 without running out of memory.

| Flavor | GPU | GPU memory | SU/hour | For us |
|---|---|---|---|---|
| g3.medium, g3.large | a slice (vGPU) of an A100 | 10, 20 GB | 16, 32 | no: too small |
| g3.xl | 1 x A100 SXM4 | 40 GB | 64 | no: too small, and there is no multi-A100 flavor; a quantised model would not be comparable with our runs (experiments.md: same model setup) |
| g4.xl, .2xl, .4xl | 1, 2, 4 x L40S | 48, 96, 192 GB | 84, 168, 336 | not for ACCESS Discover allocations (quota 0) |
| **g5.xl** | **1 x H100 SXM** | **80 GB** | **128** | **yes** |
| g5.2xl, g5.4xl | 2, 4 x H100 | 160, 320 GB | 256, 512 | g5.2xl uses both H100 slots a Discover allocation can get |

H100 flavors are off by default: the PI asks help@jetstream-cloud.org with a reason (for us: Qwen3-32B in bf16 needs
66 GB). The quota tables give an ACCESS Discover allocation at most 2 H100 at once. Jetstream2 has 96 H100 in all;
the "Availability of Scarce Resources" dashboard (https://docs.jetstream-cloud.org/overview/status/) shows whether
one is free now.

## What it costs

| VM state | Charged | Notes |
|---|---|---|
| active (running) | 100% | busy or idle |
| suspended | 75% | never suspend a GPU VM (a known libvirt problem, GPU FAQ) |
| stopped | 50% | |
| shelved | 0% | disk kept, programs end; unshelving takes minutes and may fail when no card is free (inferred) |

Usage reaches the balance 12-24 hours late, so keep your own count.

Worked example: the H200 steering run (52 layers, 2,809 settings x 1,833 tune papers, about 5.15 million answers)
measured 0.10 s an answer on the H200 and 0.20 s on the A100 80GB (docs/runs/gpu_log.md). An H100 is in between,
about 0.13-0.15 s (estimate, not measured): 190-215 GPU hours, 24,000-27,500 SU, about 4 days on 2 H100. That is
about a fifth of the 121,601 SU left on 2026-10-26.
An idle g5.xl over a weekend costs 48 x 128 = 6,144 SU.

## How a run would differ from Explorer (not built)

| | Explorer | Jetstream2 |
|---|---|---|
| Start a run | `scripts/cluster/submit.sh` (Slurm) | SSH into our VM, start the script in tmux or screen |
| Waiting | days on partition gpu; 2-hour tasks on gpu-short | none once the VM exists; creating one needs a free card |
| Shards | one Slurm job each; the epilog kills neighbours (docs/cluster_explorer.md d) | one process per GPU with `CUDA_VISIBLE_DEVICES` on a g5.2xl |
| Model and data | course folder (hf_cache) and the clone in home | a volume: the 60 GB root disk cannot hold the 65.5 GB model; the allocation has 180 GB of storage left |
| Install | never into ~/.local; only setup_env.sh | our own VM: conda or an NGC container is fine |
| Results | git through the clone; Hugging Face backup | the same; Jetstream2 backs up nothing |

Rules that still hold: one card type per run (a Jetstream2 H100 run is its own run with its own baseline, never a
continuation of the Explorer H200 or A100 runs; experiment_design.md "This round"); results reach GitHub and Hugging
Face before a VM is deleted.

## Provider rules that touch us

- Monthly maintenance: the first Tuesday, 7 am to 7 pm Eastern; GPU VMs may be stopped. Our runs resume from their
  last setting, but a process in tmux does not restart by itself.
- Allocation end: 10 days after expiry or overdraw every VM is shelved; after 30 days everything is deleted.
- A directory with more than 10,000 files slows the shared storage (more than 100,000 can affect all users).
- Shelved over 45 days: the public IP may be taken back; over a year: the VM may be deleted.
- Joining an allocation can take up to 4 hours to reach Jetstream2.

## The PI's notes (Google Doc "NSF ACCESS computing", read only, not ours to edit)

| Step in the notes | What it does | For us |
|---|---|---|
| `ssh-keygen -t ed25519`, add the public key in Exosphere, `ssh exouser@<public IP>` | SSH login as the VM's user `exouser` | the same; Exosphere's Web Shell works without a key |
| `docker login nvcr.io`, `docker pull nvcr.io/nvidia/pytorch:23.11-py3`, `docker run --gpus all -v /home/exouser/data:/data ...` | NVIDIA's PyTorch container with a data folder mounted | possible; our pinned versions (scripts/cluster/elm.lock.txt) would need a newer image or a conda env; the NGC key is the user's to type |
| `docker ps`, `docker exec -it <id> /bin/bash` | back into the same container | |
| `screen`, Ctrl+A D, `screen -r` | keep a run going after logging out | the same as tmux |
| Exchange calculator, "add users after credits are exchanged" | how the PI moves ACCESS credits to Jetstream2 | the PI's step |

## Before a first run (the PI and the user)

1. H100 (g5) quota for CIS240885 (now 0): a request to help@jetstream-cloud.org.
2. A volume of about 150 GB for the model, the environment and data/ (180 GB left in the allocation's 1 TB).
3. A run sheet in docs/runs/ and a smoke test, as on Explorer (experiments.md).

## Sources

Jetstream2 docs, read 2026-10-22: [instance flavors](https://docs.jetstream-cloud.org/general/vmsizes/),
[hardware](https://docs.jetstream-cloud.org/overview/config/), [quotas](https://docs.jetstream-cloud.org/general/quotas/),
[ACCESS credits and charging](https://docs.jetstream-cloud.org/general/access/),
[GPU FAQ](https://docs.jetstream-cloud.org/faq/gpu/), [policies](https://docs.jetstream-cloud.org/general/policies/),
[allocations FAQ](https://docs.jetstream-cloud.org/faq/alloc/), [volumes](https://docs.jetstream-cloud.org/general/volume/),
[best practice](https://docs.jetstream-cloud.org/general/bestpractice/),
[ACCESS: Jetstream2 GPU](https://support.access-ci.org/documentation/resources/jetstream2-gpu).
Our numbers: Exosphere's overview, instance and volume pages for CIS240885, 2026-10-22.
