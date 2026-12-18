"""CLI entrypoint for Selector V3-A CPU fixture smoke run (no real-data fitting)."""

from __future__ import annotations

import argparse
import json

from experimental.selector_v3a.pipeline import run_v3a_fixture_study


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", default="selector_v3a/smoke_v3a.yaml", help="YAML config under experimental/config/")
    ap.add_argument("--tag", default=None, help="override run tag")
    a = ap.parse_args(argv)
    out = run_v3a_fixture_study(a.exp, tag=a.tag)
    print(json.dumps({"run": out.name}))


if __name__ == "__main__":
    main()
