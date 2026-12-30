# pretraining-lab

Train a small language model from scratch on your own hardware: a laptop CPU, an Apple Silicon Mac or one RTX 4090.

The question behind this repository: can a model trained at home complete a scientific sentence better than a word
five-gram, a table that counts which word follows the last four? That comparison has not run yet. Here are the steps
before it. Each one has a saved result that you can compare with your own run.

| Step | Model | Hardware and time | State |
| --- | --- | --- | --- |
| [Four exercises](#four-exercises-before-you-train): target, time, text, tokenizer | different sizes | laptop CPU, seconds | done |
| [A complete training run](#train-a-model-on-a-cpu) with a restart and an export | 459,392 parameters | laptop CPU, seconds | done |
| [A rehearsal of the study](#rehearse-the-study-on-one-gpu) with eight kinds of text | 125,854,464 parameters | RTX 4090, 37 minutes, or M5 Max, 6 hours | done |
| [The study](PROTOCOL.md) | the same | RTX 4090, about 6 or 22 hours | [text is missing](#what-the-study-still-needs) |

## The study: when should a model read the science?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/same-text-at-another-time.dark.svg">
  <img alt="Three training schedules with 512 updates of 64 rows. A reads 8 rows of science in each update. C copies the first 384 updates of A and then reads 24 rows of science in each update. B reads 12 rows all the time. B and C read the same 6,144 rows of science." src="docs/diagrams/same-text-at-another-time.svg" width="840">
</picture>

B and C read the same rows of text. If C predicts new abstracts better than B, the reason is the order of the text and
not the text itself. A shows the result with less science.

The scores are bits per byte: how many bits the model needs to predict one byte of text that it has not seen. Lower is
better. The scores in the figure come from the rehearsal, which tests the training code and measures the time. It does
not select a schedule. [The protocol](PROTOCOL.md) fixes the rules of the study before it starts: C must beat B by more
than 2% on abstracts and lose less than 1% on general text, both at the 95% confidence bound.

## Start on a laptop

You need [uv](https://docs.astral.sh/uv/), Make and curl, on a Mac with Apple Silicon or on x86-64 Linux.

```bash
git clone https://github.com/slavadubrov/pretraining-lab
cd pretraining-lab
make setup      # downloads PyTorch: about 0.3 GB on a Mac, 3 GB on Linux
make predict    # about one second
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/two-losses-near-zero.dark.svg">
  <img alt="Two decoders read the same paragraph. The first learns the next word: its loss falls to 0.0015 and it completes the boiling point of water with depends at 99.8 percent. The second learns to copy the current word: its training loss falls to 0.0016, but its loss for the next word rises to 9.03 and it answers water." src="docs/diagrams/two-losses-near-zero.svg" width="840">
</picture>

`make predict` trains both decoders and prints their losses as JSON. The only difference is the target: the next word,
or the word that the model has just read. The second model shows what happens when training code forgets to shift the
targets by one word: the training loss alone does not reveal the mistake. The output also checks the attention mask.
When the last input word changes, no earlier prediction may change.

## Four exercises before you train

| Question | Command | Saved result |
| --- | --- | --- |
| Does the model learn the next word? | `prediction.py` | [two runs](results/prediction.json), shown above |
| How long does one update take on this machine? | [`pilot.py cpu`, `mps` or `cuda`](docs/budget.md), then `budget.py` | [6,181 targets per second](results/pilot-mps.jsonl) on an M5 Max with the large model, and [30 time and cost estimates](results/budget.csv) |
| Which documents may the model read? | [`corpus.py`](docs/corpus.md) | one reserved test sentence takes three related documents out; in a Wikipedia file, [888 of 4,596 rows](results/corpus.json) hold their opening paragraph twice |
| How large should the vocabulary be? | [`tokenizer.py`](docs/tokenizer.md) | [16,384 and 32,768 entries](results/tokenizer.json), compared on eight kinds of generated text |

Put `uv run --locked python` before each command. They download nothing; two optional checks on public data do, and the
linked pages describe them. A target is one piece of a word that the model has to predict.

The saved results come from the tag `corpus`. With this version the exercises give the same numbers; only the times
differ.

## Train a model on a CPU

```bash
make train
```

This downloads 0.5 MB of arXiv abstracts, which are in the public domain (CC0), and splits them by paper: 936 for
training, 12 for validation, 8 stay unread. Then it builds a tokenizer with 512 entries and trains a two-layer decoder.
The result is a model that Transformers loads offline from `generated/direct/model/`.

| Updates | Bits per byte on the 12 validation abstracts |
| ---: | ---: |
| 0 | 4.312 |
| 64, the default | 3.721 |
| 1,982, all the text once | 2.558 |

The model is far too small to be useful. After 1,982 updates it continues "We study" with "dermions. The De". The
exercise shows that the parts work together: a run that stops and starts again gives the same numbers as a run without
a stop. [Train, restart and reload](docs/training.md) has the commands and shows how to use your own documents.

## Rehearse the study on one GPU

| Program | What it does |
| --- | --- |
| `prepare_mix.py` | removes duplicates and reserved test sentences, chooses the vocabulary, and packs eight files of text into rows of 2,048 targets |
| `train_mix.py` | trains A, B and C; C starts from the checkpoint of A after update 384 |
| `verify_mix.py` | loads all checkpoints and compares each batch, score and hash with the schedule |
| `export.py`, `check_export.py` | write model C for Transformers and compare its output with the training model |

The text is not in this repository: the rights of each document need a review before it can be published. You prepare
eight files with your own documents, and [the input format](docs/mixture.md) says what each file needs. Then:

```bash
uv run --locked python prepare_mix.py /path/to/inputs /path/to/reserved.jsonl generated/data512
uv run --locked python train_mix.py generated/data512 generated/run \
  --device cuda --micro 4 --native-gqa
uv run --locked python verify_mix.py generated/data512 generated/run
```

On a Mac use `--device mps --micro 1` and leave out `--native-gqa`. For a short test add `--until 25`. The trainer
saves a checkpoint every 32 updates. After a stop, add `--resume`: it checks the saved state and all earlier batches
before it goes on. The [RTX 4090 guide](docs/rtx-4090.md) covers Linux and WSL 2.

The same rehearsal on two machines, with 1,152 updates in total:

| | RTX 4090 | M5 Max, 64 GB |
| --- | ---: | ---: |
| Time with validation and checkpoints | 37 min | 5 h 56 min |
| Targets per second | 67,858 | 7,069 |
| Highest GPU memory | 9.06 GiB allocated | 12.08 GiB held by the driver |

[The comparison](docs/rtx-rehearsal.md) has the measurements, the loss curves and the settings that were tried.
[The Mac rehearsal](docs/rehearsal.md) names the sources of the text and what was removed.

## What the study still needs

The time is enough. With 4,096 updates for each schedule, the study takes about 6 hours on the RTX 4090. With 16,384
updates it takes about 22 hours. The limit is 48 hours.

The text is not enough, because no row may appear twice in a schedule. Four sources are too small for 4,096 updates:

| Source | Rows available | Rows needed |
| --- | ---: | ---: |
| Open-access books (DOAB) | 6,739 | 32,768 |
| Code | 6,991 | 32,768 |
| Pressbooks lessons | 3,369 | 4,096 |
| LibreTexts lessons | 3,451 | 4,096 |

## Limits

- Results on one machine repeat exactly. Other hardware and other PyTorch versions give slightly different numbers.
- The rehearsal has one seed and three validation documents for each kind of text.
- The filters can miss paraphrases, forks and personal data. Check the source terms before you train on downloaded text.

## Development

`make check` runs Ruff, Pyrefly, Skylos and the tests, without a GPU. `shasum -a 256 -c SHA256SUMS` checks that the
saved inputs and results are unchanged. The project supports Python 3.12 and later; 3.14 is the default.

License: [MIT](LICENSE) for the code and the results in this repository. Texts that you download keep their own licenses.
