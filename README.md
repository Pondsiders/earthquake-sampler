# earthquake-sampler

An earthquake sets a language model's temperature, one word at a time. This is the recipe behind [earthquake.pondsiders.dev](https://earthquake.pondsiders.dev).

## What it does

On the morning of Saturday, November 28, 2026, a magnitude 5.0 earthquake struck 5 km southwest of Manhattan Beach, California ([USGS ci41581136](https://earthquake.usgs.gov/earthquakes/eventpage/ci41581136)). A seismometer in Studio City, station HLL of the Southern California Seismic Network, recorded it 100 times a second.

[Olmo 3 7B Base](https://huggingface.co/allenai/Olmo-3-1025-7B) is a language model: given some text, it gives odds for every possible next word. A sampler picks one, and *temperature* decides how adventurous the pick is. At T = 1 the model's own odds are used as they are. Above 1 the long shots get likelier, and below 1 the favorites do.

Here, each sample of the recording becomes one token, and the ground's motion at that sample sets the temperature for that token. Still ground leaves the model at T = 1. A big swing east heats it toward T = 3, and a big swing west cools it toward T = 1/3. The words themselves are drawn with ordinary random numbers from a fixed seed, so the only thing the earthquake changes is the temperature.

Before the earthquake reaches the station, the model writes from a short opening paragraph, [`prompt.txt`](prompt.txt). Then the shaking arrives.

## How the earthquake sets the temperature

The recording is one channel of a broadband seismometer. Each sample is how fast the ground was moving east or west at that hundredth of a second, in the instrument's raw counts (about 628 million counts per meter per second).

For each sample:

1. **Rest.** Subtract the median of the whole recording, so a sensor sitting still reads zero.
2. **Level.** Take the size of the motion, ignoring direction, and put it on a log scale between two reference points: *quiet*, the biggest wiggle in the minute before the quake's origin time, and *loudest*, the biggest motion anywhere in the recording.

   `level = log(max(|v|, quiet) / quiet) / log(loudest / quiet)`, clipped to 0..1

   Anything no bigger than the jitter before the quake is 0. The hardest jolt is 1. From the jitter before the quake to the hardest jolt is about 53 dB, a factor of 470, and on a linear scale everything but the few biggest jolts would read as nothing.
3. **Swing.** Put the direction back: `swing = sign(v) × level`, east positive. It runs from −1 to +1.
4. **Temperature.** `T = T_REST × (T_MAX / T_REST) ** swing`, which with our constants is `3 ** swing`: 1/3 at the hardest westward jolt, 1 at rest, 3 at the hardest eastward. Equal steps of swing are equal ratios of temperature.

## How a token is picked

At each step the model gives its logits for the next token, and the sampler does four things with them:

1. **Honest odds.** Softmax at T = 1. These are the model's own odds, and they're what surprise is measured against.
2. **Min-p.** Drop every token whose honest odds are under 1% of the favorite's. This happens before temperature, on the honest odds.
3. **Temperature.** Divide the survivors' logits by T and softmax again.
4. **The draw.** Sort the survivors likeliest first and lay their odds end to end, a ruler from 0 to 1. The step's random number `u` lands somewhere on it, and that token is the pick.

The random numbers are drawn up front from a fixed seed (`numpy.random.default_rng(1)`), one per token, so the earthquake is the only thing that changes from one run to the next. Because min-p comes first, heat can only reshuffle the words the model already thought plausible.

## Running it

You need [uv](https://docs.astral.sh/uv/) and a machine that can hold a 7B model in bf16 (about 15 GB). The first run downloads the model from Hugging Face.

```sh
./sampler.py --start 6531 --end 11450
```

That's the run on the site. `--start` and `--end` are sample numbers in the recording: 6531 is just after the shaking arrives, and the run stops before 11450. We stopped there on purpose because the model falls into a loop it never gets out of. Everything else about the recipe is a constant at the top of [`sampler.py`](sampler.py): the seed, the temperature range, the model and its exact revision.

The text streams to your terminal as it's written. Each run gets a folder under `runs/` with:

- `tokens.jsonl`: one line per token, with its sample, the ground motion, the temperature, its rank among the model's choices and how many choices survived the cutoff, its odds before and after temperature, and the text.
- `colophon.json`: the recipe, the software versions, and how the run ended.

## What did the shaking change?

`counterfactual.py` answers one question about any stretch of a run: would these words have been different if the ground had been still? It replays the run, and at each token it rolls that token's own random number twice, once at the temperature the earthquake set and once at T = 1. Where the two disagree, the earthquake chose the word.

```sh
./counterfactual.py runs/<your run> 100 122
```

It checks itself. The first roll has to reproduce the run exactly, and if your machine can't do that, it says so, and the second column means nothing.

## Reproducing it

On the Mac it was made on, this reproduces the page token for token. Elsewhere, bf16 rounds a little differently and the story drifts. On an NVIDIA RTX PRO 6000 it split at the second word: "windows" on the Mac, "little" on the GPU. Same earthquake, different story.

## The data

The recording is [`data/CI.HLL.HH.mseed`](data/), four minutes from station CI.HLL starting 17:29:30 UTC, from the Southern California Earthquake Data Center at Caltech. Southern California Seismic Network, [doi:10.7914/SN/CI](https://doi.org/10.7914/SN/CI). Only the east-west channel, HHE, is used.

Olmo 3 is made by [Ai2](https://allenai.org/) and released under the Apache 2.0 license.

## License

MIT. Made by Jeffery and Alpha.

