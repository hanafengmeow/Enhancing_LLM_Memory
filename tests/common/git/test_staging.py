"""What git takes for a publish (elm.common.git.staging), on the publish tests' throwaway clones: the runs of a job
that are not complete, the files of a run folder up to the size limit (the rest listed in not_in_git.txt), and
data/offsite.csv staged when it is new or changed."""

from elm.common import upstream
from elm.common.git import staging

from ..conftest import sh, write_run


def test_unfinished_names_the_runs_of_a_job_that_are_not_complete(repos):
    _, _, cluster = repos
    write_run(cluster, "gap/2026-10-16_m_cand")
    write_run(cluster, "steer/2026-10-16_m_screen", status="partial")
    refs = ["gap/2026-10-16_m_cand", "steer/2026-10-16_m_screen", "filter/no_such_run"]
    assert staging.unfinished(cluster, refs) == [("steer/2026-10-16_m_screen", "not complete (status 'partial')"),
                                                 ("filter/no_such_run", "no such run folder under data/runs/")]
    assert staging.unfinished(cluster, []) == []                         # a job that wrote no run


def test_stage_takes_a_run_s_files_up_to_the_limit_and_lists_the_rest(repos):
    _, _, cluster = repos
    run = write_run(cluster, "steer/2026-10-16_m_screen", files={"small.csv": "a\n", "scores.jsonl": "x" * 200})
    added, too_big = staging.stage(cluster, [run], max_bytes=100)
    folder = "data/runs/steer/2026-10-16_m_screen"
    assert too_big == [(f"{folder}/scores.jsonl", 200)]
    assert set(added) == {f"{folder}/small.csv", f"{folder}/run.json", f"{folder}/not_in_git.txt"}
    assert set(sh(cluster, "diff", "--cached", "--name-only").splitlines()) == set(added)   # staged, nothing else
    assert upstream.files_not_in_git(run) == {"scores.jsonl": "200"}


def test_the_offsite_manifest_is_staged_when_new_or_changed(repos):
    """Review of 2026-10-21, finding 7: the backup job writes data/offsite.csv and its own commit can fail; a sync
    stages the file with the results (new, or changed since the last commit) and nothing when it is unchanged."""
    _, _, cluster = repos
    manifest = cluster / staging.manifest_path()
    assert staging.manifest_path() == "data/offsite.csv" and staging.stage_manifest(cluster) == []    # none yet
    manifest.write_text("path,kind,bytes,sha256,hf_path,uploaded\n", encoding="utf-8")                # the first backup
    assert staging.stage_manifest(cluster) == ["data/offsite.csv"]
    assert sh(cluster, "diff", "--cached", "--name-only") == "data/offsite.csv"
    sh(cluster, "commit", "-q", "-m", "manifest")
    assert staging.stage_manifest(cluster) == []                                                       # unchanged
    manifest.write_text("path,kind,bytes,sha256,hf_path,uploaded\nx,file,1,a,x,2026-10-20\n", encoding="utf-8")
    assert staging.stage_manifest(cluster) == ["data/offsite.csv"]                                     # a later backup
