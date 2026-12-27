# Train and reload a two-layer language model

This CPU exercise checks data preparation, recovery and inference on a small sample of real abstracts. It uses 459,392 parameters and a 512-entry byte BPE. The [eight-source comparison](../PROTOCOL.md) needs its own corpus, model, schedule and evaluation.

## Prepare a development sample

Run these commands from this revision with [uv](https://docs.astral.sh/uv/), Python 3.14 and curl. Keep the output local. Every output directory must be new.

```sh
uv sync --locked
uv run --locked python prepare.py generated/data
```

[The Common Pile](https://huggingface.co/datasets/common-pile/arxiv_abstracts_filtered/tree/dc1ceab4755eb037ec61e49cf1350dab7ceee6e7) supplies the first 524,288 compressed bytes of `arxiv-abstracts-dolma-0001.json.gz`. The loader checks the hash, requires the [CC0](https://creativecommons.org/publicdomain/zero/1.0/) label in every complete record and discards author metadata. Review the source terms before use. The contact filter looks for `@`, `://` and `www.` and can miss personal data.

Of 1,002 abstracts, 46 families matched the filter. After grouping versions and duplicates, 936 documents supplied training text, 12 supplied validation text and eight stayed out. This sample overlaps the tokenizer diagnostics. Exclude the whole sample from future final tests.

To substitute a reviewed small collection, run `uv run --locked python prepare.py generated/custom --jsonl /path/to/records.jsonl`. Each UTF-8 line needs three nonempty strings, for example `{"id":"paper-7-v2","family":"paper-7","text":"We measured the response."}`. Give versions the same family and unique IDs. Supply enough families to populate validation and enough varied training text to fit 512 entries. The loader hashes the file, groups related records before splitting, keeps the smallest ID per family and fits only on training documents. Grouping and fitting still need the sample in memory.

Inspect `manifest.json` for the source, family hashes, file hashes and counts. Keep it with `validation.json`, `tokenizer.json` and `train.u16`. The trainer verifies all three files. The stream stores little-endian 16-bit IDs. ID 2 starts the stream and ends each document. Attention can cross that marker inside a training block. The older generated fixture at tag `corpus` starts with ID 1.

## Test a restart

```sh
uv run --locked python train.py generated/data generated/direct
uv run --locked python train.py generated/data generated/first --steps 32
uv run --locked python train.py generated/data generated/resumed --steps 64 \
  --resume generated/first/checkpoint.pt
cmp generated/direct/report.json generated/resumed/report.json
```

Each update predicts 256 consecutive targets in two rows of 128, starting at offset `completed_steps × 256`. The trainer uses one CPU thread, seed 42, AdamW at 0.0003 and gradient clipping at norm 1. It never wraps to the start. It saves the model, optimizer, random state, step, loss history, initial validation score, shape and manifest digest every 16 updates and at the end. A failed write leaves the previous checkpoint intact.

Use only a trusted local checkpoint and the same code and environment. Set `--steps` to the desired total. To recover a failed export, use the saved step as the total and a new output directory. If a notebook can lose its disk, keep the data and run directory on persistent storage and test a restore there.

## Try a complete pass

The default sample gives 507,397 targets. The trainer can use 3,964 whole blocks and leaves five targets unused. Resume from 64 to consume the remaining complete batches.

```sh
uv run --locked python train.py generated/data generated/pass --steps 1982 \
  --resume generated/resumed/checkpoint.pt
```

| Updates | Targets consumed | Validation bits per UTF-8 byte |
| ---: | ---: | ---: |
| 0 | 0 | 4.31203 |
| 32 | 8,192 | 3.90961 |
| [64](../results/train-cpu.json) | 16,384 | 3.72051 |
| 1,982 | 507,392 | 2.55836 |

I ran this on Apple Silicon. Both 32 → 64 and 64 → 1,982 matched independent uninterrupted runs exactly in losses, final parameters, optimizer and CPU random state. Numerical results can vary across platforms. The [tests](../tests/test_train.py) also compare the training inputs and reject an incomplete checkpoint.

Validation starts each document with ID 2, scores every text token once, includes short final windows and skips the terminal marker. Each new window takes the previous target as its first input. We divide the total negative log probability in bits by 13,666 original bytes. These 12 abstracts measure progress on this sample. We still need a separate comparison against the five-gram.

## Use the exported model offline

Each run writes standard Llama configuration, safetensors weights and a fast tokenizer under `model/`. With the environment installed, this command needs only that folder. Keep the input and continuation within 128 positions. Supply the initial ID explicitly.

```sh
HF_HUB_OFFLINE=1 uv run --locked --offline python - <<'PY'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

folder = "generated/pass/model"
reader = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
model = AutoModelForCausalLM.from_pretrained(
    folder, local_files_only=True, trust_remote_code=False, use_safetensors=True
).eval()
ids = reader.encode("We study", add_special_tokens=False)
prompt = torch.tensor([[reader.eos_token_id, *ids]])
out = model.generate(prompt, do_sample=False, max_new_tokens=12)
print(repr(reader.decode(out[0], skip_special_tokens=True)))
PY
```

My offline reload scored 2.55836 bits per byte. Its largest absolute logit difference from the training model on those windows was 0.000014 or less. The prompt above produced `'We study\ndermions. The De'`. The score improved, but the suggestion is unusable. Keep checkpoints and exports private until the source and release review is complete.
