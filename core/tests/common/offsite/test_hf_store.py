"""The Hugging Face store (shared_core.common.offsite.hf_store): its settings, the token file, and the refusal in offline mode.
The calls to Hugging Face itself are not tested here (no network in tests); the backup and fetch logic is tested with
a fake store (test_transfer.py)."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from shared_core.common.offsite import hf_store  # noqa: E402


def test_the_settings_are_base_yaml_offsite():
    s = hf_store.settings()
    assert s["repo"] == "hanafeng/elm-data" and s["repo_type"] == "dataset" and s["snapshots"] == "snapshots"


def test_the_token_comes_from_its_file_when_there_is_one(tmp_dir):
    f = tmp_dir / "hf_token"
    assert hf_store.read_token(str(f)) is None
    f.write_text("hf_abc\n")
    assert hf_store.read_token(str(f)) == "hf_abc"
    f.write_text("  \n")
    assert hf_store.read_token(str(f)) is None


def test_the_sha256_of_an_object_comes_from_the_repository_or_from_a_download(tmp_dir, monkeypatch):
    """A fake HfApi (no network): an LFS file carries its sha256 in get_paths_info; a small file stored plain does
    not, so it is downloaded under the scratch folder, hashed and removed; a path that is not there is an error."""
    import huggingface_hub
    from huggingface_hub import constants

    class FakeApi:
        def __init__(self, token=None):
            self.token = token

        def get_paths_info(self, repo, paths, repo_type=None):
            assert repo == "hanafeng/elm-data" and repo_type == "dataset"
            info = {"big.pt": SimpleNamespace(path="big.pt", lfs={"sha256": "f" * 64, "size": 3, "pointer_size": 100}),
                    "small.json": SimpleNamespace(path="small.json", lfs=None)}
            return [info[p] for p in paths if p in info]

        def hf_hub_download(self, repo, hf_path, repo_type=None, local_dir=None):
            out = Path(local_dir) / hf_path
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"{}")
            return str(out)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    store = hf_store.HfStore("hanafeng/elm-data", "dataset", str(tmp_dir / "no_token"))
    assert store.sha256("big.pt", tmp_dir / "scratch") == "f" * 64 and not (tmp_dir / "scratch").exists()
    assert store.sha256("small.json", tmp_dir / "scratch") == hashlib.sha256(b"{}").hexdigest()
    assert not (tmp_dir / "scratch" / "small.json").exists()                  # the download is removed after the hash
    with pytest.raises(FileNotFoundError, match="none.pt is not in"):
        store.sha256("none.pt", tmp_dir / "scratch")


def test_a_store_is_refused_in_offline_mode(monkeypatch):
    from huggingface_hub import constants
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    with pytest.raises(RuntimeError, match="HF_HUB_OFFLINE"):
        hf_store.HfStore("hanafeng/elm-data", "dataset", "/nonexistent")
