"""Test setup for format_changing: offline Hugging Face mode, package-location check, local tokenizer and tiny Qwen3 model."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

os.environ["HF_HUB_OFFLINE"] = "1"

FOLDER = Path(__file__).resolve().parents[1]
EXPERIMENT = "format_changing"
REAL_INPUTS = FOLDER / "data" / "inputs"

if str(FOLDER / "src") not in sys.path:
    sys.path.insert(0, str(FOLDER / "src"))
if getattr(sys.modules.get(EXPERIMENT), "__file__", None) is None and EXPERIMENT in sys.modules:
    del sys.modules[EXPERIMENT]


@pytest.fixture(scope="session", autouse=True)
def package_comes_from_its_folder():
    import format_changing
    assert Path(format_changing.__file__).resolve().parent == FOLDER / "src" / EXPERIMENT, (
        "install it: .venv/bin/python -m pip install -e format_changing --no-deps"
    )


def _cache() -> Path | None:
    """Locate .cache/huggingface/hub holding Qwen3-8B tokenizer at or above this folder."""
    for root in (FOLDER.parent, *FOLDER.parent.parents):
        c = root / ".cache" / "huggingface" / "hub"
        if (c / "models--Qwen--Qwen3-8B").exists():
            return c
    return None


@pytest.fixture(scope="session")
def tokenizer():
    cache = _cache()
    if cache is None:
        pytest.skip("needs Qwen/Qwen3-8B tokenizer in .cache/huggingface/hub at or above the repo")
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", cache_dir=cache)
    except Exception:  # noqa: BLE001
        pytest.skip("needs transformers, jinja2, and the cached Qwen/Qwen3-8B tokenizer")


@pytest.fixture(scope="session")
def tiny_model(tokenizer):
    """Tiny random Qwen3 causal LM (2 layers) in eval mode for CPU-only tests."""
    torch = pytest.importorskip("torch")
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.for_model(
        "qwen3", vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=2048, eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg).eval()


def _use_root(monkeypatch, root: Path) -> Path:
    from shared_core.common.config import DATA_ROOT_ENV, EXPERIMENT_ENV
    monkeypatch.setenv(DATA_ROOT_ENV, str(root))
    monkeypatch.setenv(EXPERIMENT_ENV, EXPERIMENT)
    return root


@pytest.fixture(autouse=True)
def data_root(tmp_path, monkeypatch):
    """Isolate $CORE_DATA_ROOT and $CORE_EXPERIMENT per test."""
    return _use_root(monkeypatch, tmp_path / EXPERIMENT)


@pytest.fixture(scope="session")
def real_inputs() -> Path:
    """Read-only path to format_changing/data/inputs/."""
    return REAL_INPUTS


@pytest.fixture
def inputs_copy(tmp_path):
    """Copy real inputs to a temp folder for tests that mutate files."""
    def copy() -> Path:
        dst = tmp_path / "inputs_copy"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(REAL_INPUTS, dst)
        return dst
    return copy


class MockTokenizer:
    """Minimal tokenizer stub for BOS, chat template, and stop-string unit tests."""

    def __init__(self, *, bos_token_id: int | None = None, eos_token_id: int = 2,
                 pad_token_id: int = 0, bos_token: str | None = None,
                 chat_prepends_bos: bool = False, extra_special_ids: set[int] | None = None):
        self.bos_token_id = bos_token_id
        self.bos_token = bos_token or ("<s>" if bos_token_id is not None else None)
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.chat_prepends_bos = chat_prepends_bos
        self.all_special_ids = sorted(
            {i for i in (bos_token_id, eos_token_id, pad_token_id, 3) if i is not None}
            | (extra_special_ids or set())
        )
        self.added_tokens_decoder = {}
        self.name_or_path = ""
        self._str_to_id: dict[str, int] = {}
        self._id_to_str: dict[int, str] = {eos_token_id: "<|eos|>", pad_token_id: "<|pad|>", 3: "<|im_end|>"}
        if bos_token_id is not None:
            self._id_to_str[bos_token_id] = self.bos_token
        self._next_id = max(self._id_to_str) + 10

    def _tok_id(self, ch: str) -> int:
        if ch not in self._str_to_id:
            tid = self._next_id
            self._next_id += 1
            self._str_to_id[ch] = tid
            self._id_to_str[tid] = ch
        return self._str_to_id[ch]

    def __call__(self, text: str, add_special_tokens: bool = False):
        ids = []
        if add_special_tokens and self.bos_token_id is not None:
            ids.append(self.bos_token_id)
        if self.bos_token and text.startswith(self.bos_token):
            ids.append(self.bos_token_id)
            text = text[len(self.bos_token):]
        i = 0
        while i < len(text):
            if text.startswith("<|im_end|>", i):
                ids.append(3)
                i += len("<|im_end|>")
            else:
                ids.append(self._tok_id(text[i]))
                i += 1
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens: bool = False):
        special = set(self.all_special_ids)
        return "".join(
            "" if (skip_special_tokens and i in special) else self._id_to_str.get(i, "")
            for i in ids
        )

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        prefix = self.bos_token if (self.chat_prepends_bos and self.bos_token) else ""
        parts = [f"<|{m['role']}|>{m['content']}<|im_end|>" for m in messages]
        if add_generation_prompt:
            think = "<think>\n\n</think>\n\n" if not enable_thinking else ""
            parts.append(f"<|assistant|>{think}")
        return prefix + "\n".join(parts)


@pytest.fixture
def mock_bos_tokenizer():
    return MockTokenizer(bos_token_id=1, eos_token_id=2, pad_token_id=0, bos_token="<s>", chat_prepends_bos=True)


@pytest.fixture
def mock_no_bos_tokenizer():
    return MockTokenizer(bos_token_id=None, eos_token_id=2, pad_token_id=0, bos_token=None, chat_prepends_bos=False)
