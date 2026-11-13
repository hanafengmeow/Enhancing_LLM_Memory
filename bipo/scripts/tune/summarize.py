"""BiPO tune step, the summary of a complete answers run (CPU): per pushed setting and group its effect against the
unpushed baseline, into <the answers run>-summary/.

    python bipo/scripts/tune/summarize.py --run tune/2026-11-14_qwen3-32b_rewritten-L24
"""

from __future__ import annotations

import argparse

from shared_core.common.config import use_experiment

from bipo.tune.pipeline import summarize_tune

EXPERIMENT = "bipo"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the answers run's reference (tune/<run id>): whole and complete")
    a = ap.parse_args(argv)
    use_experiment(EXPERIMENT)
    summarize_tune(a.run)


if __name__ == "__main__":
    main()
