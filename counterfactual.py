#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "torch>=2.8.0",
#     "transformers>=5.24",
#     "accelerate",
#     "numpy>=2.1.2",
#     "obspy",
#     "pendulum>=3",
# ]
# ///
"""Same dice, room temperature: what would the model have picked at T = 1?

Replays a run along its own text, the way sampler.py generated it (prompt in one
pass, then one token at a time with the cache), and at each step in a window picks
twice with the run's own random number u: at the run's temperature, which must
reproduce the run, and at T = 1. The T = 1 column only means something if every
row of the first one matches. Each step assumes the real text up to that point.

Usage:
    ./counterfactual.py RUN_DIR FIRST LAST
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sampler import DTYPE, MODEL, PROMPT, REVISION, pick

run = Path(sys.argv[1])
first, last = int(sys.argv[2]), int(sys.argv[3])
tokens = [json.loads(line) for line in (run / "tokens.jsonl").open()]

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=DTYPE).to(device).eval()
prefix = [tok.eos_token_id, *tok(PROMPT, add_special_tokens=False).input_ids]


def show(i: int) -> str:
    return repr(tok.decode([i]))


matched = 0
with torch.inference_mode():
    out = model(torch.tensor([prefix], device=device), use_cache=True)
    for step, t in enumerate(tokens[: last + 1]):
        if step >= first:
            ran = pick(out.logits[0, -1], t["u"], t["T"])["id"]
            cool = pick(out.logits[0, -1], t["u"], 1.0)["id"]
            matched += ran == t["id"]
            check = "" if ran == t["id"] else "   MISMATCH: this machine doesn't reproduce the run"
            differs = "   <-- different at T=1" if cool != t["id"] else ""
            print(f"{step:5d}  T {t['T']:.2f}  ran {show(t['id']):15s} T=1 {show(cool):15s}{differs}{check}")
        out = model(torch.tensor([[t["id"]]], device=device), cache=out.cache, use_cache=True)

print(f"\nreproduced {matched} of {last - first + 1} picks at the run's own temperature")
