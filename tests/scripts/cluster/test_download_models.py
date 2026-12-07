"""scripts/cluster/download_models.sh takes config/models.yaml names, never Hugging Face ids: its Python block (run
here word for word, without bash, sbatch or a download) turns each name into the model's hf_id, defaults to
base.yaml model.default, and stops on an unknown name before anything is printed for the download loop."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "cluster" / "download_models.sh"


def resolve(*names: str) -> subprocess.CompletedProcess:
    """The script's heredoc (between <<'PY' and PY) run with this Python and ``names`` as its arguments."""
    block = re.search(r"<<'PY'\n(.*?)\nPY\n", SCRIPT.read_text(encoding="utf-8"), re.S).group(1)
    return subprocess.run([sys.executable, "-c", block, *names], capture_output=True, text=True, cwd=ROOT)


def test_names_become_hugging_face_ids_and_the_default_is_base_yaml():
    from elm.common.config import model_spec
    done = resolve()
    assert done.returncode == 0 and done.stdout.split() == [model_spec()["hf_id"]]          # Qwen/Qwen3-32B
    done = resolve("qwen3-8b", "qwen3-14b")
    assert done.stdout.split() == ["Qwen/Qwen3-8B", "Qwen/Qwen3-14B"]


def test_a_hugging_face_id_or_an_unknown_name_stops_before_any_download():
    done = resolve("qwen3-8b", "Qwen/Qwen3-8B")
    assert done.returncode == 1 and "download_models.sh: unknown model 'Qwen/Qwen3-8B'" in done.stderr
    text = SCRIPT.read_text(encoding="utf-8")
    assert 'HF_IDS=$(python - "$@"' in text and 'for m in $HF_IDS' in text   # set -e: a failed lookup ends the job
    assert "Qwen/" not in text                                              # no Hugging Face id written in the script


def test_a_model_only_the_core_lists_is_found_in_core_s_models_yaml():
    """qwen2.5-72b and gemma-4-31b are core/config/models.yaml keys only (starts_choice's runs; code-review, 2026-12-07:
    the script refused them, and AICR's 72B weights were fetched by hand); the file is read, shared_core not imported."""
    done = resolve("qwen2.5-72b", "gemma-4-31b")
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["Qwen/Qwen2.5-72B-Instruct", "google/gemma-4-31B-it"]
    assert not re.search(r"^\s*(from|import) shared_core", SCRIPT.read_text(encoding="utf-8"), re.M)
