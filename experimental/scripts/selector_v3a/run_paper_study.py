"""CLI entrypoint for unified Paper CPU study (real-data fitting locked unless explicitly unlocked)."""

from __future__ import annotations

import argparse
import json

from experimental.selector_v3a.study import runner


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--views-root", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--allow-real-fit", action="store_true")
    a = ap.parse_args(argv)
    run_dir = runner.run_paper_study(a.exp, views_root=a.views_root, tag=a.tag, allow_real_fit=bool(a.allow_real_fit))
    print(json.dumps({"run": run_dir.name}))


if __name__ == "__main__":
    main()
