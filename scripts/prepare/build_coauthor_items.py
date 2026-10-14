"""Step 0 (prepare; laptop, CPU): the "coauthor" multiple-choice items of plan v3.

    .venv/bin/python scripts/prepare/build_coauthor_items.py [--limit N] [--out-dir DIR]

Reads data/prepared/papers_9108.csv and data/prepared/coauthors.jsonl (unpack coauthors.jsonl.gz first) and
writes data/prepared/mc_coauthor.jsonl: per paper the true author list and three lists with one position
replaced by real co-authors of the first author (stages/prepare/coauthor_items.py), then prints a report.
"""
import argparse

from elm.stages.prepare.coauthor_items import write_coauthor_items

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--limit", type=int, default=None, help="only N papers, evenly spaced (a quick check)")
ap.add_argument("--out-dir", default=None, help="write here instead of data/prepared/")
args = ap.parse_args()
write_coauthor_items(limit=args.limit, out_dir=args.out_dir)
