"""Where the step and epoch rows go: the run's own csv files (the record), and, when the experiment file asks for it, W&B
for watching the curves live (user, 2026-11-12: W&B as the viewer, the csv as the record).

W&B, as mlflow's reading of its documentation (2026-11-12) asks: the API key is read from a file into WANDB_API_KEY for
this process only (``wandb login`` would write it to ~/.netrc); the local files go to a folder outside the job's code
snapshot (job.sh deletes the snapshot); one fixed run id with resume "allow", so the tasks of a chain continue one W&B run;
metric names hold only letters, digits and "_" (results.py's columns do). Whether code, git state, system metrics,
the console output, the package list and the machine's metadata are uploaded are settings of the experiment file (the
user's to decide: none of them, 2026-11-12), never a default here. Asked for and not importable: refused, not skipped.
"""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path

from shared_core.common.config import ConfigError, check_keys

WANDB_KEYS = ("entity", "project", "mode", "key_file", "dir", "save_code", "git", "system_metrics", "console",
              "requirements", "metadata")
UPLOADS = ("save_code", "git", "system_metrics", "console", "requirements", "metadata")   # each true or false
# The run's settings W&B is given (its config panel): the training hyperparameters only, never the paths, file names,
# hashes or the key file's place that run.json records (user, 2026-11-12: only the training numbers go to W&B).
HYPERPARAMETERS = ("version", "layer", "learning_rate", "beta", "batch_size", "epochs", "warmup_steps", "weight_decay",
                   "seed")
WANDB_MODES = ("online", "offline")


def check_wandb(cfg: dict | None, where: str) -> dict | None:
    """The experiment file's ``wandb`` section: null (off) or every key of WANDB_KEYS (no default in code)."""
    if cfg is None:
        return None
    check_keys(cfg, WANDB_KEYS, f"{where}: wandb")
    missing = [k for k in WANDB_KEYS if k not in cfg]
    if missing:
        raise ConfigError(f"{where}: wandb lacks {missing} (every key is required, or wandb: null)")
    if cfg["mode"] not in WANDB_MODES:
        raise ConfigError(f"{where}: wandb.mode must be one of {WANDB_MODES}")
    bad = [k for k in UPLOADS if not isinstance(cfg[k], bool)]
    if bad:
        raise ConfigError(f"{where}: wandb {bad} must be true or false")
    return cfg


def append_rows(file: Path, columns, rows: list[dict]) -> None:
    """Append rows to a csv (the header written once); an empty value for a missing or NaN number."""
    new = not file.exists()
    with open(file, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(columns))
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None or (isinstance(r.get(c), float) and math.isnan(r[c])) else r[c])
                        for c in columns})


def keep_rows(file: Path, column: str, upto: int) -> None:
    """Drop the rows whose ``column`` is above ``upto`` (a resumed task redoes the steps after its last saved state),
    and a torn last row (a task killed in the middle of a write: the file does not end with a newline)."""
    if not file.exists():
        return
    text = file.read_text(encoding="utf-8")
    if not text.endswith("\n"):
        text = text[:text.rfind("\n") + 1]
    rows = list(csv.DictReader(text.splitlines(keepends=True)))
    header = rows[0].keys() if rows else None
    if header is None:
        return
    tmp = file.with_name(f".{file.name}.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(header))
        w.writeheader()
        w.writerows(r for r in rows if int(r[column]) <= upto)
    os.replace(tmp, file)


def upload_settings(cfg: dict) -> dict:
    """wandb.Settings fields (wandb 0.31.0's wandb_settings.py, read by mlflow 2026-11-12) for what else W&B would upload
    beside the logged numbers (the code is init's save_code): the git state, the system metrics, the console output (output.log), the installed
    packages (requirements.txt) and the machine's metadata (hostname, command, OS, Python, hardware). The user's choice
    (2026-11-12): only the training numbers, so every one of them false in the experiment files."""
    return {"disable_git": not cfg["git"], "x_disable_stats": not cfg["system_metrics"],
            "console": "auto" if cfg["console"] else "off", "x_save_requirements": cfg["requirements"],
            "x_disable_meta": not cfg["metadata"]}


class Tracker:
    """``log(kind, row)``: the row to its csv and, with W&B on, to W&B under ``<kind>/<column>`` at the row's step.
    ``config``: the run's settings, of which W&B gets HYPERPARAMETERS only."""

    def __init__(self, files: dict[str, tuple[Path, dict]], wandb_cfg: dict | None, run_id: str, config: dict,
                 wandb_module=None):
        self.files = files
        self.wandb = None
        if wandb_cfg:
            self.wandb = wandb_module if wandb_module is not None else self._import_wandb()
            key = Path(os.path.expanduser(wandb_cfg["key_file"]))
            if wandb_cfg["mode"] == "online":
                if not key.is_file():
                    raise ConfigError(f"wandb is online but the key file {key} is missing (the user writes it)")
                os.environ["WANDB_API_KEY"] = key.read_text(encoding="utf-8").strip()
            folder = Path(os.path.expanduser(wandb_cfg["dir"]))
            folder.mkdir(parents=True, exist_ok=True)
            self.wandb.init(entity=wandb_cfg["entity"], project=wandb_cfg["project"], id=run_id, name=run_id,
                            resume="allow", dir=str(folder), mode=wandb_cfg["mode"],
                            config={k: config[k] for k in HYPERPARAMETERS},
                            save_code=wandb_cfg["save_code"], settings=self.wandb.Settings(**upload_settings(wandb_cfg)))
            self.wandb.define_metric("epochs/eval_loss", summary="min")      # the run's summary shows the best epoch

    @staticmethod
    def _import_wandb():
        try:
            import wandb
        except ImportError as e:
            raise ConfigError("the experiment file asks for wandb, which is not installed in this environment "
                              "(setup_env.sh; or wandb: null)") from e
        return wandb

    def log(self, kind: str, rows: list[dict]) -> None:
        file, columns = self.files[kind]
        append_rows(file, columns, rows)
        if self.wandb is not None:
            for r in rows:
                self.wandb.log({f"{kind}/{c}": r[c] for c in columns if r.get(c) is not None and c != "step"},
                               step=int(r["step"]))

    def finish(self) -> None:
        if self.wandb is not None:
            self.wandb.finish()
