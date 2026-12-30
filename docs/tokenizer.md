# Tokenizer card for the corpus release

**Intended use.** The two byte-level BPEs in this exercise test the selection rule in [the protocol](../PROTOCOL.md), literal control strings and block counts. They use generated text. Neither is the final vocabulary for training on publications. Do not mix a decoder checkpoint with another tokenizer, even one the same size.

## Rebuild and compare

From the repository root at tag `corpus`, run the following commands. The first takes no external data.

```bash
uv run --locked python tokenizer.py
uv run --locked pytest -q tests/test_tokenizer.py
```

The command writes `generated/tokenizer/16384.json`, `32768.json`, one little-endian uint16 file per vocabulary and pool, and `report.json`. The JSON tokenizer files contain the pre-tokenizer settings, vocabulary, complete ordered merges and decoder. Use `load_bpe` from [tokenizer.py](../tokenizer.py) to restore the runtime flag below. Keep the two JSON files and their SHA-256 digests with any derived experiment.

Compare `report.json` with [the saved run](../results/tokenizer.json). Expect identical fit and validation digests, tokenizer hashes, probe vectors, shard hashes, counts and decision with the pinned environment. Ignore host information, timing samples and rates when comparing content. The first five IDs for `The boiling point of water` are `276 338 337 272 339` in both. The smaller tokenizer's SHA-256 begins `8038c61b69bb`, the larger one's `555513e956ad`.

## What the tokenizers learned

At tag `corpus`, both use Python 3.14 and Hugging Face Tokenizers 0.22.2. The [training exercise](training.md) uses the newer locked version for Transformers export. The generated examples vary five-letter identifiers and five-digit numbers in eight templates. The split function assigns each whole synthetic family by hashing its ID with seed 42. Each document's family string seeds its own generator. The first eligible training families supply 4,096 bytes each, with 16 families per 64 KiB unit. The generator creates 24 separate validation families per pool with lengths from 4,096 to 12,928 bytes, increasing by 384. It never generates test text. Training and validation share templates, so these results measure the handling of new combinations within those templates.

Only the text enters the tokenizer. Training excludes validation, real corpus records and benchmarks. The fit hash covers all 1,024 equal-length training texts in pool and generation order. The validation hash covers the UTF-8 bytes of `json.dumps(validation)` in that same pool order.

The encoder makes no Unicode or whitespace changes. It uses the [ByteLevel regex and byte-to-character map](https://github.com/huggingface/tokenizers/blob/v0.22.2/tokenizers/src/pre_tokenizers/byte_level.rs#L11-L43) with `use_regex=True`, `add_prefix_space=False` and all 256 byte symbols. IDs 0, 1 and 2 mean padding, start and end. Restoring from the saved file requires `tok.encode_special_tokens = True` so the literal text `print('<eos>')` survives. The plain loader emits ID 2 and the default decoder loses the marker. Only the packer inserts control IDs. The probe vectors include the newline, whitespace, number, scientific, multilingual, identifier and marker cases.

## How to read the measurements

For each pool the table shows training byte units, then paired values for 16K / 32K on 204,288 validation bytes. The 95th percentile is the 23rd smallest of 24 document densities in IDs per 1,024 bytes. Overlength counts documents above 2,048 text IDs. Rates use the median of five warm sequential passes on one M5 Max, with Tokenizers parallelism off. The timed code encodes each string and reads its ID list. Disk reads, decoding, packing and model training are excluded. Other work ran on the machine. The speeds are local observations.

| Generated pool | Units | Validation IDs | Bytes/ID | p95 | Overlength | Million IDs/s | Full training blocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wiki | 14 | 52,551 / 52,153 | 3.89 / 3.92 | 264 / 263 | 13 / 13 | 1.73 / 1.54 | 114 / 112 |
| Books | 15 | 58,695 / 58,320 | 3.48 / 3.50 | 295 / 293 | 16 / 16 | 1.63 / 1.59 | 136 / 134 |
| General Q&A | 13 | 63,916 / 63,430 | 3.20 / 3.22 | 321 / 319 | 17 / 17 | 1.50 / 1.41 | 128 / 126 |
| Lessons | 2 | 55,874 / 55,475 | 3.66 / 3.68 | 280 / 279 | 15 / 15 | 1.44 / 1.25 | 17 / 17 |
| Code | 8 | 66,757 / 66,193 | 3.06 / 3.09 | 336 / 333 | 18 / 18 | 1.76 / 1.38 | 81 / 76 |
| Math | 3 | 92,977 / 92,350 | 2.20 / 2.21 | 467 / 464 | 22 / 22 | 1.91 / 1.45 | 42 / 40 |
| Papers | 6 | 54,324 / 53,929 | 3.76 / 3.79 | 273 / 271 | 14 / 14 | 1.52 / 1.09 | 50 / 49 |
| Abstracts | 3 | 52,799 / 52,362 | 3.87 / 3.90 | 265 / 263 | 13 / 13 | 1.46 / 1.11 | 24 / 23 |

The 16K tokenizer used at most 0.86% extra IDs per pool and matched all eight overlength counts. It passes the 5% rule on these generated families. At width 768 and tied weights, selecting 16K would reduce the decoder from 125,854,464 to 113,271,552 parameters. The 32K planning estimate still applies until the real comparison.

Each shard starts with one start ID. Every text ends with one end ID. A 2,049-ID slice at stride 2,048 scores each next token once. `targets` counts all possible next IDs, `blocks` counts complete slices and `dropped_tail` gives the remainder. The index reports `shortage` for 4,096 and 16,384 updates using the maximum of A and B per pool. Both sizes fall short in every pool. No generated block counts toward the real study.

## Check the two public examples

After rebuilding the fitted pair, reuse the private cache from the [source audit](corpus.md) or create one with the first two commands below. The third command fetches only the [pinned Nemotron 3 Nano tokenizer](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16/blob/e0ac9ee3dfd02be21b5479edfc2f671ed269d0a2/tokenizer.json). The script checks its SHA-256 before loading.

```bash
cache="$(mktemp -d)"
uv run --locked python corpus_sources.py "$cache"
curl --fail --location --max-time 120 --output "$cache/nano.json" \
  https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16/resolve/e0ac9ee3dfd02be21b5479edfc2f671ed269d0a2/tokenizer.json
uv run --locked python tokenizer_probe.py "$cache" "$cache/nano.json"
cmp generated/tokenizer/probe.json results/tokenizer-probe.json
```

The [probe report](../results/tokenizer-probe.json) hashes each original input and its unpadded IDs as little-endian uint32, since Nano's range exceeds uint16. Both fitted tokenizers encode the 562-byte WASP-15b lead and the 691-byte arXiv abstract as 359 and 429 IDs. Nano uses 142 and 164. The temperature expression uses four IDs in the fitted pair and five in Nano. These probes are outside fitting and the selection rule. Only counts and digests belong in this repository.
