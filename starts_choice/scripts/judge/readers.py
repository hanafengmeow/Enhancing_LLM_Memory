"""starts_choice, the judge step read by Claude subagents instead of the paid judge (judge/readers.py, added
2026-12-16 for the models added that day; no GPU, no paid call). Two commands around the readers:

    python starts_choice/scripts/judge/readers.py export --exp judge_readers_starts_all_v3_llama8b.yaml [--limit N] [--tag T]
    python starts_choice/scripts/judge/readers.py import --exp judge_readers_starts_all_v3_llama8b.yaml [--limit N] [--tag T]
        [--accept-code-change REASON]

export writes the batches to starts_choice/data/cache/judge_readers/<model>_<tag>/ (not in git); then the session
launches one subagent a batch, each writing its own labels_NNN.jsonl there; import checks every label and writes the
judge run data/runs/judge/<date>_<model>_<tag>/, read by the lists step like a paid judge run.
"""

from __future__ import annotations

import argparse

from shared_core.common.config import use_experiment

from starts_choice.judge.readers import run_export, run_import

EXPERIMENT = "starts_choice"


def main(argv=None):
    """``argv``: the command line (None: sys.argv). Returns the cache folder (export) or the run folder (import)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("export", "import"))
    ap.add_argument("--exp", required=True, help="experiment file: a path, or a name in starts_choice/config/experiments/")
    ap.add_argument("--limit", type=int, default=None, help="only the first N papers (tag <tag>-smokeN)")
    ap.add_argument("--tag", default=None, help="tag (default: the experiment file's)")
    ap.add_argument("--accept-code-change", metavar="REASON", default=None,
                    help="import: write the run although code changed since a stopped import started; recorded in run.json")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    if a.command == "export":
        return run_export(a.exp, limit=a.limit, tag=a.tag)
    return run_import(a.exp, limit=a.limit, tag=a.tag, accept_code_change=a.accept_code_change)


if __name__ == "__main__":
    main()
