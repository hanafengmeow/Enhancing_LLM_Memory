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
