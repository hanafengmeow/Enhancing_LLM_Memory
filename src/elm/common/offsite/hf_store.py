"""The private Hugging Face dataset repository that holds the data not in git (base.yaml ``offsite``;
docs/offsite_data.md). The token is read from ``offsite.token_file`` when that file exists (on the cluster:
~/.config/elm/hf_token, readable by its owner only, written by hand; never in git); otherwise huggingface_hub uses its
own login (``hf auth login``) or $HF_TOKEN. huggingface_hub is imported only here, and only when a store is made.
"""

from __future__ import annotations

from pathlib import Path

from ..config import check_keys, load_config

OFFSITE_KEYS = ("repo", "repo_type", "token_file", "snapshots")


def settings() -> dict:
    """base.yaml -> offsite, every key checked."""
    s = check_keys(load_config().get("offsite"), OFFSITE_KEYS, "base.yaml offsite")
    missing = [k for k in OFFSITE_KEYS if k not in s]
    if missing:
        raise ValueError(f"base.yaml offsite lacks {missing}")
    return s


def read_token(token_file: str) -> str | None:
    f = Path(token_file).expanduser()
    return (f.read_text(encoding="utf-8").strip() or None) if f.exists() else None


class HfStore:
    """exists / upload / download of paths in the repository ``repo`` (type ``repo_type``)."""

    def __init__(self, repo: str, repo_type: str, token_file: str):
        from huggingface_hub import HfApi, constants
        if constants.HF_HUB_OFFLINE:
            raise RuntimeError("HF_HUB_OFFLINE is set (job.sh sets it for GPU jobs): the offsite scripts set "
                               "HF_HUB_OFFLINE=0 before importing anything; run them through scripts/offsite/")
        self.repo, self.repo_type = repo, repo_type
        self.api = HfApi(token=read_token(token_file))

    def exists(self, hf_path: str) -> bool:
        return self.api.file_exists(self.repo, hf_path, repo_type=self.repo_type)

    def upload(self, local: Path, hf_path: str, message: str) -> None:
        self.api.upload_file(path_or_fileobj=str(local), path_in_repo=hf_path, repo_id=self.repo,
                             repo_type=self.repo_type, commit_message=message)

    def download(self, hf_path: str, into: Path) -> Path:
        """The file downloaded under ``into`` (a scratch folder: the caller checks it and moves it into place)."""
        return Path(self.api.hf_hub_download(self.repo, hf_path, repo_type=self.repo_type, local_dir=str(into)))


def default_store() -> HfStore:
    s = settings()
    return HfStore(s["repo"], s["repo_type"], s["token_file"])
