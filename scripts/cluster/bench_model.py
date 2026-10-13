"""Benchmark one model for Step 1: load time, GPU memory, seconds per MC question and per open answer.
Usage: python bench_model.py [model]   (a Hugging Face id; default Qwen/Qwen3-32B)"""
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-32B"
print("gpu:", torch.cuda.get_device_name(0), "| model:", name, flush=True)
t = time.time()
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda").eval()
print(f"load: {time.time() - t:.0f} s | gpu memory after load: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)

SYSTEM = "You are a knowledgeable assistant. Answer factually and concisely. When asked for authors, return a semicolon separated list of full names only, with no additional text."
titles = ["Attention Is All You Need", "Deep Residual Learning for Image Recognition", "A Survey of Wireless Sensor Networks",
          "Robust Control of Nonlinear Systems with Input Delay", "Graph Neural Networks for Protein Folding",
          "Soil Moisture Retrieval from Satellite Radar", "An Empirical Study of Code Review Practices",
          "Optimal Portfolio Choice under Ambiguity", "Thermal Conductivity of Carbon Nanotube Composites",
          "Language Acquisition in Bilingual Children"]


def chat(user):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


lists = ["Ashish Vaswani; Noam Shazeer; Niki Parmar", "Wei Zhang; Li Chen; Ming Liu",
         "John Smith; Maria Garcia; David Lee", "Kaiming He; Xiangyu Zhang; Shaoqing Ren"]
mc_times = []
with torch.no_grad():
    for ti in titles * 2:
        q = (f"Which list gives the authors of the paper titled '{ti}' (2017)?\n"
             + "\n".join(f"{l}. {a}" for l, a in zip("ABCD", lists)) + "\nAnswer with the letter only.")
        enc = tok(chat(q), return_tensors="pt").to("cuda")
        torch.cuda.synchronize(); t = time.time()
        model(**enc)
        torch.cuda.synchronize(); mc_times.append(time.time() - t)
mc = sum(mc_times[2:]) / len(mc_times[2:])

open_times, new_tokens = [], []
with torch.no_grad():
    for ti in titles:
        q = (f"Who are the authors of the paper titled '{ti}' which was published in 2017? "
             "Return a semicolon separated list of author names only.")
        enc = tok(chat(q), return_tensors="pt").to("cuda")
        torch.cuda.synchronize(); t = time.time()
        out = model.generate(**enc, max_new_tokens=96, do_sample=False)
        torch.cuda.synchronize(); open_times.append(time.time() - t)
        new_tokens.append(out.shape[1] - enc["input_ids"].shape[1])
op = sum(open_times) / len(open_times)
print(f"MC: {mc:.3f} s per question | open: {op:.2f} s per answer ({sum(new_tokens) / len(new_tokens):.0f} new tokens on average)")
n_mc, n_open = 9108 * 3 * 2 + 286 * 2, 9108
hours = (n_mc * mc + n_open * op) / 3600
print(f"Step 1 estimate, one question at a time: {n_mc} MC + {n_open} open = {hours:.1f} h (plus load time per job)")
print("max gpu memory:", f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
