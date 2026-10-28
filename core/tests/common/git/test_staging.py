"""What git takes for a publish (shared_core.common.git.staging), on the publish tests' throwaway clones: the runs of a job
that are not complete, the files of a run folder up to the size limit (the rest listed in not_in_git.txt), and
<experiment>/data/offsite.csv staged when it is new or changed; which paths are results."""

from shared_core.common import upstream  # noqa: E402
from shared_core.common.git import staging  # noqa: E402

from ..conftest import EXP, RUNS, sh, write_run


def test_unfinished_names_the_runs_of_a_job_that_are_not_complete(repos):
    _, _, cluster = repos
    write_run(cluster, "gap/2026-10-16_m_cand")
    write_run(cluster, "steer/2026-10-16_m_screen", status="partial")
    refs = ["gap/2026-10-16_m_cand", "steer/2026-10-16_m_screen", "filter/no_such_run"]
    assert staging.unfinished(cluster, refs) == [("steer/2026-10-16_m_screen", "not complete (status 'partial')"),
                                                 ("filter/no_such_run", "no such run folder under data/runs/")]   # elm's wording, kept
    assert staging.unfinished(cluster, []) == []                         # a job that wrote no run


def test_stage_takes_a_run_s_files_up_to_the_limit_and_lists_the_rest(repos):
    _, _, cluster = repos
    run = write_run(cluster, "steer/2026-10-16_m_screen", files={"small.csv": "a\n", "scores.jsonl": "x" * 200})
    added, too_big = staging.stage(cluster, [run], max_bytes=100)
    folder = f"{RUNS}/steer/2026-10-16_m_screen"
    assert too_big == [(f"{folder}/scores.jsonl", 200)]
    assert set(added) == {f"{folder}/small.csv", f"{folder}/run.json", f"{folder}/not_in_git.txt"}
    assert set(sh(cluster, "diff", "--cached", "--name-only").splitlines()) == set(added)   # staged, nothing else
    assert upstream.files_not_in_git(run) == {"scores.jsonl": "200"}


def test_the_offsite_manifest_is_staged_when_new_or_changed(repos):
    """Review of 2026-10-21, finding 7: the backup job writes <experiment>/data/offsite.csv and its own commit can fail; a sync
    stages the file with the results (new, or changed since the last commit) and nothing when it is unchanged."""
    _, _, cluster = repos
    manifest = cluster / staging.manifest_path()
    assert staging.manifest_path() == f"{EXP}/data/offsite.csv" and staging.stage_manifest(cluster) == []   # none yet
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("path,kind,bytes,sha256,hf_path,uploaded\n", encoding="utf-8")                # the first backup
    assert staging.stage_manifest(cluster) == [f"{EXP}/data/offsite.csv"]
    assert sh(cluster, "diff", "--cached", "--name-only") == f"{EXP}/data/offsite.csv"
    sh(cluster, "commit", "-q", "-m", "manifest")
    assert staging.stage_manifest(cluster) == []                                                       # unchanged
    manifest.write_text("path,kind,bytes,sha256,hf_path,uploaded\nx,file,1,a,x,2026-10-20\n", encoding="utf-8")
    assert staging.stage_manifest(cluster) == [f"{EXP}/data/offsite.csv"]                              # a later backup


def test_results_are_the_paths_under_any_data_folder_and_the_runs_are_the_experiment_s():
    assert staging.runs_path() == RUNS
    for results in (f"{RUNS}/gap/x/run.json", f"{EXP}/data/offsite.csv", "data/INDEX.md", "data/runs/filter/y/run.json",
                    "bipo/data/runs/train/z/run.json", "core/data/inputs/manifest.csv"):
        assert staging.is_results(results), results
    for code in ("src/elm/common/runs.py", f"{EXP}/src/{EXP}/select/pipeline.py", "core/src/shared_core/common/runs.py",
                 "experiments.txt", f"{EXP}/docs/data.md", "core/tests/data/x.csv"):
        assert not staging.is_results(code), code
