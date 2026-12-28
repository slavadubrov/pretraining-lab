# Prepare eight pools for a rehearsal

The [study protocol](../PROTOCOL.md) compares when the model sees the same specialist text. A keeps the early mix. B keeps the average mix. C starts from A at 75% and switches to the late mix. For a first run, prepare 512 updates per endpoint. Choose one machine for all three schedules.

[See the measured data inventory and vocabulary decision](rehearsal.md).

## Input boundary

Use a private working directory. Start with reviewed, English, family-labelled documents in eight UTF-8 JSONL files. Use the [source inventory](../data/corpus_sources.json) for the upstream revisions. Its downloadable prefixes alone cannot fill the required quotas. The packer accepts prepared records. It does not retrieve the releases or determine permissions.

Each line has nonempty string fields `id`, `family`, `text`, `source` and `license`. Give records globally unique IDs. Define the stable family key before sampling. The lab hashes this key with seed 42. A provided `split` must match [the split function](../corpus.py). Retain author, revision, URL, changes, license evidence and any other required notices outside the text. Keep the mapping from IDs to those records privately. Only the text enters the tokenizer.

| File | Eligible material | Required blocks for 512 |
| --- | --- | ---: |
| wiki.jsonl | English Wikipedia prose grouped by page and revisions | 8,192 |
| books.jsonl | Alternate DOAB and Gutenberg blocks | 8,192 |
| qa.jsonl | General Stack Exchange threads, at most 20% per site | 7,168 |
| lessons.jsonl | Alternate Pressbooks and LibreTexts blocks | 1,024 |
| code.jsonl | Reviewed code from repositories with license evidence | 4,096 |
| math.jsonl | Math, MathOverflow and physics threads | 1,536 |
| papers.jsonl | Scientific bodies with matched DOI and title | 3,072 |
| abstracts.jsonl | arXiv abstract text, keeping versions in one family | 1,536 |

For books and lessons the last component of `source` is exactly `doab_filtered`, `project_gutenberg_filtered`, `pressbooks_filtered` or `libretexts_filtered`. Q&A rows also need the hostname in `site`. Keep the lists of general and specialist sites disjoint. The packer treats `writers.stackexchange.com` and `writing.stackexchange.com` as one site. At the 512-step quotas, five equal shares cannot satisfy the integer site cap. Use enough additional sites and validate the topic choices first.

Before packing, resolve editions, aliases and forks, check attribution and rights for each input, remove private data and inspect possible near copies. Keep evaluation families separate. If the same family could occur in multiple pools, resolve the overlap before generating the files. Create `reserved.jsonl` with one JSON **string** per benchmark passage or reserved sentence, including the BLiMP agreement sentences. Include the development panels you want to exclude. Supply at least two words per entry.

## Fit and pack

Run from the checkout with the locked environment. The input directory and exclusion list stay private. Allocate memory for the screened text, the vocabulary fit and the index of reserved word sequences. Preparation holds the working set in memory. For larger studies, measure the working set before increasing it.

```bash
umask 077
uv sync --locked
uv run --locked python prepare_mix.py /path/to/inputs /path/to/reserved.jsonl generated/data512
```

The program skips test families. It quarantines both sides of normalized exact duplicates. It checks the reserved list and training overlap with validation, rejecting families with a shared 13-word sequence or a shorter complete reserved sequence. This check can remove useful material such as shared code headers. It can miss paraphrases. It cannot verify relationships that the source records omit.

The fit draws exactly 64 MiB from training in the byte proportions of B. It trains 16,384 and 32,768 byte BPE vocabularies, checks control IDs and round trips and measures both on the same validation documents. Choose 16K only if every pool needs at most 5% more tokens and no pool gains a document over 2,048 tokens. See the pool counts, fit digest and selected vocabulary in `manifest.json`. Use `tokenizer.load_bpe` to restore literal marker handling. Preserve `tokenizer.json` with every shard and checkpoint.

The packer shuffles documents once with seed 42. Each stream starts with ID 2 and adds ID 2 after each document. A row is 2,049 little-endian uint16 IDs, with a stride of 2,048. Attention can cross a document separator. The packer skips repeated target blocks, drops incomplete tails and stops on a shortage. The 34,816 distinct rows provide 71,303,168 targets. B and C read identical blocks within each pool. Reusing the first 384 updates of A for C gives 1,152 scheduled physical updates, or 150,994,944 targets. The replay check repeats one additional update for verification.

## Check supply before scaling

Count the maximum demand across arms separately for each source. At 4,096 updates the union requires 278,528 blocks. Each book source must supply 32,768 and each lesson source must supply 4,096. For general Q&A, sum each site's available blocks up to the site cap. Check the B/C prefix of 53,248 blocks with a cap of 10,649 per site, then the A endpoint of 57,344 with a cap of 11,468. Preserve the same ordered prefix when extending to A.

The WSL2 inventory counted 302,039 distinct complete blocks after screening with the rehearsal tokenizer. Expanding the paper pass from four to ten shards raised the paper count from 13,144 to 27,133, clearing the 24,576 requirement. Four components still fell short at 4,096 updates.

| Component | Available | Required | Missing |
| --- | ---: | ---: | ---: |
| DOAB books | 6,739 | 32,768 | 26,029 |
| Code | 6,991 | 32,768 | 25,777 |
| Pressbooks lessons | 3,369 | 4,096 | 727 |
| LibreTexts lessons | 3,451 | 4,096 | 645 |

Sum the positive shortfalls separately. For example, the 40,739 Gutenberg blocks can supply only the Gutenberg half of the book mix. The gaps total 53,178 blocks at 4,096 updates and 812,073 at 16,384. The protocol defers training in both cases. These counts are provisional. Repeat the inventory after resolving family links, freezing the splits and selecting the study tokenizer.

Keep archived preparation workspaces private. They can contain older copies of the lab tests. Default pytest discovery starts in `tests/` so that a local archive under `generated/` cannot shadow the active test modules.

## Train on the Mac

Run on Apple Silicon with enough memory. On the tested machine a single sequence per microbatch allowed 64 accumulation passes per update. Keep Metal fallback disabled. The trainer runs the embedding lookup on CPU to allow deterministic backward on Metal. It keeps the tied output projection and the rest of the model on the GPU.

```bash
caffeinate -i uv run --locked python train_mix.py generated/data512 generated/mac --device mps --micro 1
```

Append `--resume` after a stop with a saved checkpoint. To test just a few updates of A first, add `--until 4` on a fresh output directory and omit it when resuming. Use `--export C` to export the completed C model locally. For Linux and Windows with WSL, follow [the RTX 4090 guide](rtx-4090.md).

After linear warmup for the first 2% of steps rounded down, the learning rate stays at 0.0003 until the last eighth. Cosine decay ends at 0.00003. The trainer clips gradients at 1 and uses AdamW with the [lab settings](../pilot.py). It saves state every 32 steps, checks for memory pressure and verifies the first restart by repeating update 2. At every restore and each endpoint it reconstructs the expected batch hashes from the schedule. It verifies the A/C prefix and the final B/C per-pool hashes. A seed only makes the comparison reproducible within a tested environment. Expect different numerical results across devices.

Training validation uses up to three complete documents per pool, preferring different families and sites. It scores all text tokens including the short tail, excluding the terminal marker. A full comparison needs its own frozen validation and test panels. For 4,096 or 16,384 updates, check the per-source maxima and the measured time budget first. Build a fresh directory with `prepare_mix.py --steps 4096` or `--steps 16384` and confirm the vocabulary decision and supply again. Inspected records must stay out of any final test panel.
