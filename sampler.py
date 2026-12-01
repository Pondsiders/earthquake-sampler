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
"""An earthquake sets a language model's temperature, one token per sample.

The recording is one channel of a seismometer, 100 samples a second. Each sample
becomes one token. How far the ground has swung from rest, and which way, sets
the temperature for that token: still ground leaves the model at T = 1, a big
swing one way heats it toward T = 3, a big swing the other way cools it toward
T = 1/3. The words are drawn with ordinary seeded random numbers, so the only
thing the earthquake changes is the temperature.

Everything about the recipe is a constant below. Only where to start and stop
reading the recording is chosen on the command line.

Usage:
    ./sampler.py --start 6531 --end 11450
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pendulum
import torch
import transformers
from obspy import UTCDateTime, read
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent

# The recording: Southern California Seismic Network station HLL, east-west.
RECORDING = HERE / "data" / "CI.HLL.HH.mseed"
CHANNEL = "HHE"
SAMPLING_RATE = 100.0
ORIGIN = UTCDateTime("2026-11-28T17:30:29")  # USGS ci41581136, M5.0

# The model, pinned to the exact weights we ran.
MODEL = "allenai/Olmo-3-1025-7B"
REVISION = "a81bae42db3975be1671e27b9c9a56da1a9f980f"
DTYPE = torch.bfloat16

# The sampling.
SEED = 1
T_REST = 1.0  # still ground
T_MAX = 3.0  # the biggest swing; the opposite swing gets T_REST**2 / T_MAX = 1/3
MIN_P = 0.01  # keep tokens with at least 1% of the top token's odds

PROMPT = (HERE / "prompt.txt").read_text().rstrip("\n")


def read_swing() -> tuple[np.ndarray, np.ndarray, int]:
    """Read the recording and measure each sample's swing.

    The swing is signed and runs from -1 to 1 on a decibel scale. It's 0 for any
    sample no bigger than the largest wiggle before the quake began, and +1 or -1
    at the biggest swing in the whole recording. Rest is the recording's median.

    Returns:
        The ground motion in counts with rest removed, the swing, and the sample
        index of the quake's origin time.
    """
    stream = read(str(RECORDING)).merge(fill_value=None).select(channel=CHANNEL)
    if len(stream) != 1 or np.ma.is_masked(stream[0].data):
        raise SystemExit(f"expected one {CHANNEL} trace with no gaps")
    trace = stream[0]
    if trace.stats.sampling_rate != SAMPLING_RATE:
        raise SystemExit(f"expected {SAMPLING_RATE} samples a second")
    raw = trace.data.astype(np.int64)
    ground = raw - int(np.median(raw))
    origin = round((ORIGIN - trace.stats.starttime) * SAMPLING_RATE)

    size = np.abs(ground.astype(np.float64))
    quiet = float(size[:origin].max())
    loudest = float(size.max())
    level = np.log(np.maximum(size, quiet) / quiet) / np.log(loudest / quiet)
    return ground, np.sign(ground) * np.clip(level, 0.0, 1.0), origin


def pick(logits: torch.Tensor, u: float, temperature: float) -> dict:
    """Choose one token: land the random number u on the model's sorted odds.

    Candidates come first, from the model's honest (T = 1) odds: every token with
    at least MIN_P times the top token's odds. Temperature then reshapes the odds
    among those candidates. Sorted likeliest first and laid end to end, the odds
    make a ruler from 0 to 1, and the token wherever u lands is the pick.

    Returns:
        The token's rank (0 is the favorite), how many candidates there were, its
        odds after temperature, its honest odds, and its id.
    """
    scores = logits.float().cpu().double()
    honest = torch.softmax(scores, dim=-1)
    scores = scores.masked_fill(honest < MIN_P * honest.max(), float("-inf"))
    probs = torch.softmax(scores / temperature, dim=-1)
    p_sorted, order = torch.sort(probs, descending=True, stable=True)
    cum = torch.cumsum(p_sorted, dim=0)
    # Find where the ruler ends, computed exactly as in the original run.
    one = torch.tensor([1.0], dtype=torch.float64)
    n = min(int(torch.searchsorted(cum, one)) + 1, len(cum))
    target = torch.tensor([u * float(cum[n - 1])], dtype=torch.float64)
    rank = min(int(torch.searchsorted(cum[:n], target, right=True)), n - 1)
    token = int(order[rank])
    return {
        "rank": rank,
        "candidates": int(torch.isfinite(scores).sum()),
        "p": float(p_sorted[rank]),
        "p_honest": float(honest[token]),
        "id": token,
    }


def main() -> None:
    """Run the sampler from --start to --end and write a run folder."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--start", type=int, required=True, help="first sample to read")
    ap.add_argument("--end", type=int, required=True, help="stop before this sample")
    args = ap.parse_args()

    ground, swing, origin = read_swing()
    if not 0 <= args.start < args.end <= len(swing):
        raise SystemExit(f"need 0 <= start < end <= {len(swing)}")
    dice = np.random.default_rng(SEED).random(args.end - args.start)

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=DTYPE)
    model = model.to(device).eval()
    end_of_text = tok.eos_token_id  # also "a new document starts here"
    prefix = [end_of_text, *tok(PROMPT, add_special_tokens=False).input_ids]

    now = pendulum.now("America/Los_Angeles")
    run = HERE / "runs" / f"{now.format('YYYY-MM-DD_HHmmss')}_{args.start}-{args.end}"
    run.mkdir(parents=True)
    colophon: dict = {
        "recording": {
            "file": RECORDING.name,
            "channel": CHANNEL,
            "sampling_rate": SAMPLING_RATE,
            "origin_utc": str(ORIGIN),
            "origin_sample": origin,
        },
        "start": args.start,
        "end": args.end,
        "model": MODEL,
        "revision": REVISION,
        "dtype": "bf16",
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "machine": f"{platform.system()} {platform.machine()}",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "seed": SEED,
        "T_rest": T_REST,
        "T_max": T_MAX,
        "min_p": MIN_P,
        "prompt": PROMPT,
        "started": now.format("ddd MMM D YYYY, h:mm A"),
    }
    (run / "colophon.json").write_text(json.dumps(colophon, indent=2) + "\n")
    print(f"run folder: {run}\n", file=sys.stderr)

    ended = "end"
    count = 0
    t0 = time.perf_counter()
    with torch.inference_mode(), (run / "tokens.jsonl").open("w") as log:
        try:
            print(PROMPT, end="", flush=True)
            out = model(torch.tensor([prefix], device=device), use_cache=True)
            for step, u in enumerate(dice):
                sample = args.start + step
                temperature = T_REST * (T_MAX / T_REST) ** float(swing[sample])
                chosen = pick(out.logits[0, -1], float(u), temperature)
                text = tok.decode([chosen["id"]])
                line = {
                    "step": step,
                    "sample": sample,
                    "seconds": round((sample - origin) / SAMPLING_RATE, 2),
                    "ground": int(ground[sample]),
                    "swing": float(swing[sample]),
                    "T": temperature,
                    "u": float(u),
                    **chosen,
                    "text": text,
                }
                log.write(json.dumps(line) + "\n")
                log.flush()
                if chosen["id"] == end_of_text:
                    ended = "endoftext"
                    break
                count += 1
                print(text, end="", flush=True)
                out = model(
                    torch.tensor([[chosen["id"]]], device=device),
                    cache=out.cache,
                    use_cache=True,
                )
        except KeyboardInterrupt:
            ended = "stopped"

    colophon["tokens"] = count
    colophon["ended"] = ended
    colophon["seconds"] = round(time.perf_counter() - t0, 1)
    (run / "colophon.json").write_text(json.dumps(colophon, indent=2) + "\n")
    print(f"\n\n[{ended}] {count:,} tokens → {run}", file=sys.stderr)


if __name__ == "__main__":
    main()
