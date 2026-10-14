"""A short check that the environment, the GPU and the model cache work: the versions, the GPU, the load
time (Qwen3-32B: 2.5 to 11 minutes so far) and one open answer (the project's own prompt,
authorship/questions/open.py).

    python scripts/cluster/check_gpu.py [MODEL]      (MODEL: a config/models.yaml name, default qwen3-32b;
                                                      a Hugging Face id is loaded only when the name is unknown)
"""
import argparse
import time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("model", nargs="?", default="qwen3-32b", help="a model name from config/models.yaml (default qwen3-32b)")
name = ap.parse_args().model

import torch  # noqa: E402  (after the arguments, so --help is instant)
import transformers  # noqa: E402

from elm.authorship.questions.open import open_messages  # noqa: E402
from elm.common.config import ConfigError, model_spec  # noqa: E402
from elm.llm.chat import render_chat  # noqa: E402
from elm.llm.local import generate_greedy, load_model  # noqa: E402

try:
    hf_id = model_spec(name)["hf_id"]
except ConfigError:
    hf_id = name
    print(f"{name!r} is not a name in config/models.yaml: loading it as a Hugging Face id")

print("torch", torch.__version__, "| cuda build", torch.version.cuda, "| gpu available", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", "| transformers", transformers.__version__)
t = time.time()
model, tok = load_model(hf_id)
print(f"loaded {hf_id} in {time.time() - t:.1f} s")
text = render_chat(tok, open_messages("Attention Is All You Need", 2017))
t = time.time()
print("answer:", repr(generate_greedy(model, tok, text)), f"({time.time() - t:.1f} s)")
