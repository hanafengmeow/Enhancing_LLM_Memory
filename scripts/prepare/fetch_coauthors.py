"""Step 0 (prepare; network, no GPU): fetch the co-authors of every first author from Semantic Scholar
WITHOUT an API key, for the coauthor kind of the multiple choice. Resumable; runs on any machine.

    .venv/bin/python scripts/prepare/fetch_coauthors.py [--limit N] [--interval S] [--max-fail-streak N]
                                                       [--papers CSV] [--cache-dir DIR] [--summary FILE]

Two keyless endpoints: the paper batch (500 ids per call) gives each paper's first author id; the author
papers endpoint (1,000 per page) gives that author's papers with their authors. Every answer is cached
as one JSON file per paper and per author under --cache-dir, so the script is RESUMABLE: stop it any
time (Ctrl-C) and run the same command again; a failed call leaves no file and is asked again. The
summary (--summary, one row per fetched paper) is rebuilt from the whole cache at the end of every run,
and progress lines are appended to coauthors_fetch.log next to it. No key is read, looked for or sent.

On another machine (the user runs the full fetch in the cloud, not on the laptop): it needs only
Python 3.11+, `pip install requests` and this repo; the package is imported from src/ through PYTHONPATH,
nothing else is installed, and papers_9108.csv is in the repo. For example:

    git clone <repo> && cd Enhancing_LLM_Memory && pip install requests
    PYTHONPATH=src nohup python scripts/prepare/fetch_coauthors.py \\
        --cache-dir /some/disk/coauthors_cache --summary /some/disk/coauthors.jsonl > fetch.out 2>&1 &

About 19 batch calls plus one call per distinct first author (8,929 for all 9,108 papers, one more per
1,000 papers of a prolific author): at 1 s between calls about 3 hours if every call answers at once;
the shared keyless pool may be slower. When it ends, copy the cache folder and the summary back into
data/prepared/ on the laptop (the cache is the only copy of the fetch; keep it).
"""

import argparse
from pathlib import Path

from elm.authorship.distractors import coauthors_s2

PREPARED = Path(__file__).resolve().parents[2] / "data" / "prepared"   # config/base.yaml -> paths.prepared
PAPERS = "papers_9108.csv"            # authorship.papers.PAPERS_FILE (not imported: that module needs pandas)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="only the first N papers in file order (a test)")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between API calls (default 1.0)")
    ap.add_argument("--max-fail-streak", type=int, default=15,
                    help="stop after this many failed calls in a row (the pool is refusing us; default 15)")
    ap.add_argument("--papers", default=PREPARED / PAPERS, help=f"the papers CSV (default data/prepared/{PAPERS})")
    ap.add_argument("--cache-dir", default=PREPARED / coauthors_s2.CACHE_DIR_NAME,
                    help=f"cache folder, resumable (default data/prepared/{coauthors_s2.CACHE_DIR_NAME})")
    ap.add_argument("--summary", default=PREPARED / coauthors_s2.SUMMARY_FILE,
                    help=f"the summary file (default data/prepared/{coauthors_s2.SUMMARY_FILE}); the log goes next to it")
    args = ap.parse_args()
    coauthors_s2.run(args.papers, args.cache_dir, args.summary, limit=args.limit, interval=args.interval,
                     max_fail_streak=args.max_fail_streak)


if __name__ == "__main__":
    main()
