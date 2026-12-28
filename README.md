# Pretraining a small language model

![Check a language model experiment before training. Corpus, preparation, baseline.](docs/workflow.svg)

With [uv](https://docs.astral.sh/uv/) and Make, run these commands from the repository root. Python 3.14 is the default.

```sh
make setup
uv run --locked python prediction.py
```

Can a model trained at home complete a scientific sentence better than a word five-gram? The first four experiments check whether the training code, time budget, documents and tokenizer would support a fair comparison. The [CPU training exercise](docs/training.md) takes a small sample of real abstracts through training, a restart and offline generation.

## Run the eight-pool rehearsal

[Prepare the eight pools and choose a vocabulary](docs/mixture.md) or start with your own verified packed data. [Run on a single RTX 4090](docs/rtx-4090.md) under Linux or WSL 2. Apple Silicon uses the same trainer with Metal and a deterministic CPU embedding lookup. Training starts from random weights on the selected device. See [what passed the source checks and why the run uses 32K](docs/rehearsal.md). The private input text, tokenizer files and checkpoints stay outside this repository.

See the [measured RTX 4090 and M5 Max comparison](docs/rtx-rehearsal.md) for pilot timings, checkpoint verification, validation curves and remaining data requirements.

## Train a model on CPU

Use this revision with [uv](https://docs.astral.sh/uv/) and curl. Review the [sample and its terms](docs/training.md#prepare-a-development-sample) first. Use fresh output directories.

```sh
uv sync --locked
uv run --locked python prepare.py generated/data
uv run --locked python train.py generated/data generated/direct
```

Open `generated/direct/report.json` for the losses and validation score. The model and tokenizer are in `generated/direct/model/`. [Restart the run and generate a continuation offline](docs/training.md#test-a-restart). The example checks the pipeline. Its predictions are still poor.

## Start with one paragraph

Use the `corpus` tag for all four exercises. The lock file targets Python 3.14 on Apple Silicon macOS and x86-64 Linux. The measured runs used macOS. With [uv](https://docs.astral.sh/uv/), run from this directory.

```sh
uv sync --locked
uv run --locked python prediction.py
uv run --locked pytest -q
```

The first command downloads dependencies. The paragraph experiment runs on one CPU thread without a model download. It gives each distinct word and punctuation mark its own ID. In [the input](data/paragraphs.json), the word after "The boiling point of water" is "depends".

Both two-layer decoders begin at the same weights. One learns to predict the next ID, the other to copy the current ID. Look at the last measurement for each. After 64 updates the first assigns about 99.8% to "depends". The second prefers "water". Its copy loss is below 0.002, yet its next-token loss on that same paragraph exceeds 9 nats. The mask check changes the last input and measures the largest earlier logit change, first with the causal mask and then without it.

The [reference run](results/prediction.json) uses seed 42, learned positions, four heads, width 32, a feed-forward width of 64, no dropout and AdamW at 0.01 with no weight decay. The word experiment is separate from the byte-level tokenizers. Validation uses three new passages made from the same words. Numerical results can vary across machines.

## Reproduce the first four articles

At tag `corpus`, put `uv run --locked python` before each command in the table. The linked filenames identify the reference runs. [SHA256SUMS](SHA256SUMS) lists the inputs and results.

| Article | Command | Expected result |
| --- | --- | --- |
| How does a language model learn to predict the next token? | [`prediction.py`](prediction.py) | [Two runs](results/prediction.json) predict “depends” and “water” after 64 updates |
| How to estimate a 48-hour pretraining run on one GPU | [`pilot.py cpu`](docs/budget.md) or `pilot.py mps --long`, then [`budget.py`](budget.py) | [Small CPU check](results/pilot-cpu.jsonl), [MPS timing](results/pilot-mps.jsonl) of 6,181 targets/s and [30 estimates](results/budget.csv) |
| How to build and audit a pretraining corpus from public data | [`corpus.py`](corpus.py), optional [source pass](docs/corpus.md) | Rows d, e and f stay out. The [nine releases](data/corpus_sources.json) give [888 exact duplicate leads in one Wikipedia file](results/corpus.json) |
| How to choose a tokenizer for language model pretraining | [`tokenizer.py`](tokenizer.py), optional [two-document check](docs/tokenizer.md) | [16K and 32K fits](results/tokenizer.json) encode `100 °C` in four IDs. [Two real passages](results/tokenizer-probe.json) take 359 and 429 IDs |

The CPU timing command uses a smaller shape. The M5 Max run times synthetic input with a 125,854,464-parameter decoder. The original budget sheet uses assumed 4090, multi-GPU and H100 rates. Use the packed rehearsal to measure a restartable run on your hardware.

The network-free corpus example shows how one copied sentence excludes related works. For the optional source pass, use the commands in [the dataset card](docs/corpus.md). Check terms and attribution before retrieving the samples. Keep downloaded text, per-record metadata and extracted passages outside version control. The audit authorizes no training set.

The vocabulary exercise generates its own 4 MiB fit sample. Rebuilding writes to `generated/tokenizer/`, leaving the saved results untouched. Its smaller vocabulary meets the decision rule on generated text. The [eight-pool preparation](docs/mixture.md) repeats the comparison on training text and selects a vocabulary for that specific corpus.

Read [the comparison protocol](PROTOCOL.md) before substituting new material. It distinguishes predicting a held-out paragraph, contributing enough unique blocks for a controlled training run, and saving keystrokes in a real completion task. The exercises use no final test panel.

## Check the figure inputs

The loss curves use `step` as x. Plot `shifted.measurements` with `next_train` and `next_validation` for memorization. Plot `unshifted.measurements` with `objective` and `next_train` for copying. The budget chart uses the full and short rows of the cost sheet. The corpus charts use the extraction and split counts plus the ordered Stack Exchange prefix counts from the source pass. The tokenizer figures use the saved probe IDs and counts. Keep timing fields separate when comparing reruns.

```sh
shasum -a 256 -c SHA256SUMS
uv run --locked ruff check .
uv run --locked ruff format --check .
```

The figure sources live with the articles in the `notes` repository. The plotting code stores the measured coordinates so the site can build without fetching this repository. To regenerate the light and dark pairs, run this command from the matching `notes` checkout with its dependencies installed.

```sh
node scripts/render-diagrams.mjs 2026-12-23-pretraining-introduction \
  2026-12-23-pretraining-budget 2026-12-23-pretraining-corpus \
  2026-12-23-pretraining-tokenizer
```
