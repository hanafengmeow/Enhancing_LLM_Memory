"""Step 1 (filter; CPU): compare every filter run (local, Colab and OpenRouter) in one table.

    python scripts/filter/compare_models.py [--name NAME]

Reads every run folder in data/runs/filter/ that holds mc_results.jsonl and
open_results.jsonl, and prints one row per run with the group counts
(n_knows_but_cant_say is the number we care about). With --name the table is
also saved as a comparison run: data/runs/filter/<date>_compare-<name>/.
"""

from elm import cli
from elm.stages.filter import compare


def main() -> None:
    ap = cli.parser(__doc__)
    ap.add_argument("--name", default=None, help="also save the table as data/runs/filter/<date>_compare-<name>/")
    args = ap.parse_args()
    compare.compare_models(args.name)


if __name__ == "__main__":
    main()
