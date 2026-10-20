"""The Hugging Face store (elm.common.offsite.hf_store): its settings, the token file, and the refusal in offline mode.
The calls to Hugging Face itself are not tested here (no network in tests); the backup and fetch logic is tested with
a fake store (test_transfer.py)."""

import pytest

from elm.common.offsite import hf_store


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


def test_a_store_is_refused_in_offline_mode(monkeypatch):
    from huggingface_hub import constants
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    with pytest.raises(RuntimeError, match="HF_HUB_OFFLINE"):
        hf_store.HfStore("hanafeng/elm-data", "dataset", "/nonexistent")
