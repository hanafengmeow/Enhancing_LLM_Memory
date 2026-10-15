"""Command-line pieces shared by the scripts (elm.cli): the options, the experiment file, clean exits."""

import pytest

from elm import cli
from elm.common.config import ConfigError
from elm.common.runs import FinishedRunError, RunConfigError, UpstreamError

EXP = "config/experiments/filter_cluster_full.yaml"
KEYS = {"model": "model", "tag": "tag", "limit": "papers.limit", "mc_modes": "grid.mc_modes", "n_shuffles": "grid.n_shuffles"}


def _args(*argv):
    ap = cli.parser("doc")
    cli.add_gpu_options(ap, tag_help="default x")
    ap.add_argument("--mc-modes", nargs="+", default=None)
    ap.add_argument("--n-shuffles", type=int, default=None)
    return ap.parse_args(list(argv))


def test_gpu_options_and_defaults():
    args = _args("--model", "qwen3-0.6b", "--limit", "5")
    assert (args.exp, args.model, args.tag, args.run_dir, args.split_tag, args.limit) == (None, "qwen3-0.6b", None, None, None, 5)
    assert args.accept_code_change is None                                  # the refusal of runs.check_code_commit stays
    args = _args("--run-dir", "x", "--accept-code-change", "the tensors are complete; only the tail is recomputed")
    assert args.accept_code_change == "the tensors are complete; only the tail is recomputed"
    with pytest.raises(SystemExit):                                          # a reason is required
        _args("--accept-code-change")


def test_every_gpu_script_takes_the_code_change_option():
    """scripts/filter/run_local.py builds its own options (cli.add_code_change_option); the others take add_gpu_options."""
    import subprocess
    import sys
    for script in ("scripts/filter/run_local.py", "scripts/gap/run.py", "scripts/vectors/build.py", "scripts/steer/run.py"):
        out = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, check=True).stdout
        assert "--accept-code-change REASON" in out, script


def test_flags_override_the_experiment_file():
    o = cli.options(_args("--exp", EXP), "filter", KEYS, backend="local")
    assert (o["model"], o["tag"], o["limit"], o["n_shuffles"], o["experiment"]) == ("qwen3-32b", "cluster_full", None, 2, EXP)
    assert o["mc_modes"] == ["random_field", "same_field_swap", "no_title", "collaborator_swap"]
    o = cli.options(_args("--exp", EXP, "--model", "qwen3-8b", "--tag", "other"), "filter", KEYS)
    assert (o["model"], o["tag"]) == ("qwen3-8b", "other")


def test_a_smoke_test_does_not_take_the_experiments_tag():
    o = cli.options(_args("--exp", EXP, "--model", "qwen3-0.6b", "--limit", "5"), "filter", KEYS)
    assert (o["model"], o["limit"], o["tag"]) == ("qwen3-0.6b", 5, None)        # the pipeline then uses smoke5


def test_defaults_and_wrong_files():
    o = cli.options(_args(), "gap", {"split_tag": "split"}, defaults={"split_tag": "v1"})
    assert o == {"split_tag": "v1", "experiment": None}
    with pytest.raises(ConfigError, match="'local' backend"):
        cli.options(_args("--exp", EXP), "filter", KEYS, backend="openrouter")
    with pytest.raises(ConfigError, match="not 'steer'"):
        cli.options(_args("--exp", EXP), "steer", KEYS)


@pytest.mark.parametrize("error", [RunConfigError("other settings"), FinishedRunError("other settings"),
                                   UpstreamError("other settings"), ConfigError("other settings")])
def test_clean_exit_turns_a_refused_run_into_a_message(error):
    with pytest.raises(SystemExit, match="other settings"):
        with cli.clean_exit():
            raise error
