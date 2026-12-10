"""env.sh on a stand-in cluster (conftest.py): its code-path lists agree with the two provenance modules that name a
run's code commit (src/elm's CODE_PATHS for CAA; shared_core's code_paths for an experiment, asked in the stand-in's
own python), every registered experiment's code counts and its data/ does not, the registry's comments are skipped,
and the platform file it sources sets the cluster's values; a platform without a file is refused."""

import os
import subprocess

from elm.common import provenance

from .conftest import CODE_PATHS, EXP, EXP_CODE_PATHS


def env_sh(cluster, script: str, **extra) -> subprocess.CompletedProcess:
    """``script`` run in bash after ``source scripts/cluster/env.sh`` in the clone."""
    return subprocess.run(["bash", "-c", f"source scripts/cluster/env.sh && {script}"], cwd=cluster.clone,
                          env={**cluster.env, **extra}, capture_output=True, text=True, timeout=60)


def test_the_caa_list_is_src_elm_s_code_paths():
    """A guard of the stand-in (conftest.CODE_PATHS, which the next test compares env.sh with), not of env.sh itself:
    tests/common/test_provenance.py reads env.sh's ELM_CAA_CODE_PATHS line against src/elm's CODE_PATHS."""
    assert CODE_PATHS.split() == list(provenance.CODE_PATHS)


def test_an_experiment_s_list_is_shared_core_s_code_paths(cluster):
    shell = env_sh(cluster, f'elm_job_code_paths {EXP}; elm_job_code_paths ""')
    assert shell.returncode == 0, shell.stderr
    experiment, caa = shell.stdout.splitlines()
    assert experiment == EXP_CODE_PATHS and caa == CODE_PATHS
    asked = subprocess.run([str(cluster.store / "envs" / "elm" / "bin" / "python"), "-c",
                            "from shared_core.common import provenance; print(' '.join(provenance.code_paths()))"],
                           cwd=cluster.clone, env={**{k: v for k, v in cluster.env.items() if k != "PYTHONPATH"},
                                                   "CORE_EXPERIMENT": EXP, "PYTHONPATH": "core/src"},
                           capture_output=True, text=True, timeout=60)
    assert asked.returncode == 0, asked.stderr
    assert asked.stdout.strip() == experiment


def test_every_code_file_counts_and_no_data(cluster):
    """ELM_CODE_PATHS: CAA's code, the registry, core/ and each registered experiment, without their data/; a comment
    line of experiments.txt names no folder."""
    p = env_sh(cluster, 'echo "$ELM_EXPERIMENTS"; echo "$ELM_CODE_PATHS"')
    assert p.returncode == 0, p.stderr
    experiments, paths = p.stdout.splitlines()
    assert experiments.split() == [EXP]
    assert paths == f"{CODE_PATHS} experiments.txt core :(exclude)core/data {EXP} :(exclude){EXP}/data"
    (cluster.clone / EXP / "data" / "runs").mkdir(parents=True)
    (cluster.clone / EXP / "data" / "runs" / "r.json").write_text("{}\n", encoding="utf-8")
    (cluster.clone / "core" / "data" / "inputs" / "new.txt").write_text("1\n", encoding="utf-8")
    assert env_sh(cluster, 'git status --porcelain --untracked-files=all -- $ELM_CODE_PATHS').stdout == ""
    (cluster.clone / EXP / "src" / EXP / "step.py").write_text("A = 1\n", encoding="utf-8")
    (cluster.clone / "core" / "src" / "shared_core" / "new.py").write_text("B = 1\n", encoding="utf-8")
    changed = env_sh(cluster, 'git status --porcelain --untracked-files=all -- $ELM_CODE_PATHS').stdout.splitlines()
    assert changed == ["?? core/src/shared_core/new.py", f"?? {EXP}/src/{EXP}/step.py"]


def test_the_platform_file_sets_the_cluster_and_an_unknown_platform_is_refused(cluster):
    p = env_sh(cluster, 'echo "$ELM_PLATFORM $ELM_ACCOUNT $ELM_GPU_PARTITION $ELM_CPU_PARTITION | $ELM_GPU_PARTITIONS | '
                        '$(elm_gpu_args h200 1) | $(elm_gpu_args a100 2)"; elm_gpu_args v100 1 || echo refused')
    assert p.returncode == 0, p.stderr
    assert p.stdout.splitlines() == [
        "explorer cs7980.202710 gpu short | gpu:8 gpu-short:2 gpu-interactive:2 | --gres=gpu:h200:1 | --gres=gpu:a100:2 --constraint=a100@80g",
        "refused"]
    stray = env_sh(cluster, 'echo "${CORE_DATA_ROOT:-unset} ${CORE_EXPERIMENT:-unset}"', CORE_DATA_ROOT="/x", CORE_EXPERIMENT="y")
    assert stray.stdout == "unset unset\n"                         # job.sh sets CORE_DATA_ROOT itself, after env.sh
    delta = env_sh(cluster, 'echo "$ELM_PLATFORM $ELM_ACCOUNT $ELM_GPU_PARTITION $ELM_CPU_PARTITION | $ELM_GPU_PARTITIONS | '
                            '$ELM_CPU_ARGS | $(elm_gpu_args h200 1)"; elm_gpu_args a100 1 || echo refused', ELM_PLATFORM="delta")
    assert delta.returncode == 0, delta.stderr
    assert delta.stdout.splitlines() == [
        "delta bjkt-delta-gpu gpuH200x8 gpuA40x4 | gpuH200x8:48 | --gpus-per-node=1 --constraint=projects | "
        "--gpus-per-node=1 --constraint=projects", "refused"]
    store = env_sh(cluster, 'echo "$ELM_STORE $ELM_ENV $HF_HOME $CONDA_PKGS_DIRS | $ELM_GPU_CARDS"', ELM_PLATFORM="delta",
                   ELM_STORE="")                                 # the stand-in sets ELM_STORE; Delta's own default
    assert store.stdout == ("/projects/bjkt/tester /projects/bjkt/tester/envs/elm /projects/bjkt/tester/hf_cache "
                            "/projects/bjkt/tester/conda_pkgs | h200\n"), store.stderr
    aicr = env_sh(cluster, 'echo "$ELM_PLATFORM $ELM_ACCOUNT $ELM_GPU_PARTITION $ELM_CPU_PARTITION | $ELM_GPU_PARTITIONS | '
                           '$ELM_GPU_MAX_PER_JOB $ELM_GPU_CARDS | $(elm_gpu_args b200 8) | ${ELM_HQ:+hq} $(elm_hq_vram b200)"; '
                           'echo "$(elm_gpu_args rtx6000 2) | $ELM_HQ_POOLS | $(elm_card_partitions b200) | '
                           '$(elm_card_partitions rtx6000)"; elm_hq_vram h200 || echo refused; elm_gpu_args h200 1 || echo refused; '
                           'elm_card_partitions h200 || echo refused; elm_hq_vram rtx6000 || echo refused',
                  ELM_PLATFORM="aicr", ELM_STORE="")
    assert aicr.returncode == 0, aicr.stderr
    assert aicr.stdout.splitlines() == [
        "aicr p2026_0141_neu b200-batch cpu | b200-batch:24 b200-fullnode:24 b200-devel:4 rtx-batch:24 rtx-devel:4 | "
        "8 b200 rtx6000 | --gres=gpu:b200:8 | hq 179",
        "--gres=gpu:rtx_pro_6000:2 | rtx:rtx6000 | b200-batch b200-fullnode b200-devel | rtx-batch rtx-devel",
        "refused", "refused", "refused", "refused"]                   # rtx6000: no vram, only pool rtx (next test file)
    for platform in ("explorer", "delta", "aicr"):   # a pool's resource pool<NAME>: hq v0.27.0 refuses "_" and "-" in it
        pools = env_sh(cluster, 'for p in $ELM_HQ_POOLS; do echo "${p%%:*}"; done', ELM_PLATFORM=platform, ELM_STORE="")
        assert pools.returncode == 0 and all(n.isascii() and n.isalnum() for n in pools.stdout.split()), (platform, pools.stdout)
    other = env_sh(cluster, "echo reached", ELM_PLATFORM="nowhere")
    assert other.returncode == 2 and "reached" not in other.stdout
    assert "no platform file scripts/cluster/platforms/nowhere.sh (written: aicr delta explorer )" in other.stderr


def test_aicr_puts_the_code_snapshots_in_work_and_a_caller_s_elm_jobs_wins(cluster):
    """AICR's /home allows 500,000 files and a snapshot holds about 2,000 (249 filled it, 2026-12-09): its platform
    file puts ELM_JOBS in the project's /work folder; Explorer keeps ~/elm_jobs; an ELM_JOBS given by the caller wins."""
    jobs = 'echo "$ELM_JOBS"'
    aicr = env_sh(cluster, 'echo "$ELM_JOBS $ELM_STORE"', ELM_PLATFORM="aicr", ELM_JOBS="", ELM_STORE="")  # the stand-in sets both
    assert aicr.returncode == 0, aicr.stderr
    got_jobs, store = aicr.stdout.split()
    assert store.startswith("/work/neu/p2026_0141_neu/") and got_jobs == f"{store}/elm_jobs"
    explorer = env_sh(cluster, jobs, ELM_JOBS="")
    assert explorer.returncode == 0, explorer.stderr
    assert explorer.stdout == f"{cluster.env['HOME']}/elm_jobs\n"
    for platform in ("aicr", "explorer"):
        given = env_sh(cluster, jobs, ELM_PLATFORM=platform, ELM_JOBS="/given/jobs")
        assert given.stdout == "/given/jobs\n", (platform, given.stderr)


def test_the_stand_in_python_sees_elm_from_the_clone_and_no_shared_core(cluster):
    """As the cluster's environment: elm comes from the clone (its editable install), shared_core only when a job or
    sync.sh puts it on PYTHONPATH; nothing comes from the checkout that runs these tests."""
    python = str(cluster.store / "envs" / "elm" / "bin" / "python")
    env = {k: v for k, v in cluster.env.items() if k != "PYTHONPATH"}
    elm = subprocess.run([python, "-c", "import os, elm; print(os.path.realpath(elm.__file__))"], cwd=cluster.root,
                         env=env, capture_output=True, text=True, timeout=60)
    assert elm.returncode == 0 and elm.stdout.strip() == os.path.realpath(cluster.clone / "src" / "elm" / "__init__.py")
    for package in ("shared_core", "gen_select", EXP):     # the core, a registered experiment of this checkout, the stand-in's
        p = subprocess.run([python, "-c", f"import {package}"], cwd=cluster.root, env=env, capture_output=True,
                           text=True, timeout=60)
        assert p.returncode == 1 and f"No module named '{package}'" in p.stderr, package
