"""Draw (again) the figures of any run from its own tables (figures/ is the one part of a finished run that may be
redrawn, data.md; figures/README.md records the commit that drew them):

    .venv/bin/python scripts/figures.py <run reference or folder>      e.g. analysis/2026-10-22_qwen3-32b_steer-partial-full2_knr-both

Reads the run's run.json for its stage and calls that stage's figures.write_figures; prints the files written. A run
of a stage without figures, or without the tables its figures read, writes nothing.
"""

from elm import cli
from elm.common import runs
from elm.stages.analysis import figures as analysis_figures
from elm.stages.evaluate import figures as evaluate_figures

WRITERS = {"evaluate": evaluate_figures.write_figures, "analysis": analysis_figures.write_figures}   # one line per stage with figures


def main() -> None:
    ap = cli.parser(__doc__)
    ap.add_argument("run", help="the run: its reference (<stage>/<run id>) or its folder")
    args = ap.parse_args()
    with cli.clean_exit():
        run_dir = runs.resolve_run(args.run)
        card = runs.read_run_card(run_dir)
        if card is None:
            raise runs.UpstreamError(f"{args.run} is not a run ({run_dir} has no run.json)")
        stage = card.get("step")
        if stage not in WRITERS:
            raise runs.UpstreamError(f"{args.run} is a run of stage {stage!r}, which has no figures (stages with figures: {', '.join(WRITERS)})")
        files = WRITERS[stage](run_dir)
        print("\n".join(files) if files else f"[figures] nothing to draw in {run_dir} (no table the stage's figures read)")


if __name__ == "__main__":
    main()
