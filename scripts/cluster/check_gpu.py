"""One-minute check that the environment, the GPU and the model cache work.

    python scripts/cluster/check_gpu.py [MODEL]      (MODEL: a Hugging Face id, default Qwen/Qwen3-0.6B)
"""
import argparse
import time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("model", nargs="?", default="Qwen/Qwen3-0.6B", help="Hugging Face id of the model to load")
name = ap.parse_args().model

import torch  # noqa: E402  (after the arguments, so --help is instant)
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

print("torch", torch.__version__, "| cuda build", torch.version.cuda, "| gpu available", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0), "| transformers", transformers.__version__)
t = time.time()
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda")
print(f"loaded {name} in {time.time() - t:.1f} s")
msgs = [
    {"role": "system", "content": "You are a knowledgeable assistant. Answer factually and concisely. When asked for authors, return a semicolon separated list of full names only, with no additional text."},
    {"role": "user", "content": "Who are the authors of the paper titled 'Attention Is All You Need' which was published in 2017? Return a semicolon separated list of author names only."},
]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
enc = tok(text, return_tensors="pt").to("cuda")
t = time.time()
out = model.generate(**enc, max_new_tokens=96, do_sample=False)
print("answer:", repr(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)), f"({time.time() - t:.1f} s)")
