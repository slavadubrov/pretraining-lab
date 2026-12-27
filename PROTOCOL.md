# What would count as better scientific completion?

This is the design for a controlled run. The [eight-pool rehearsal](docs/mixture.md) checks training and recovery on real blocks before a study. The [single-source CPU run](docs/training.md), debugging paragraph, generated tokenizer fixtures, source inspections and synthetic hardware timings are separate exercises. None supplies the final evaluation panel or a winning model.

## Decide before fitting

Use the eight sources below in this order. Pin releases and log all decisions. Exclude ambiguous permissions, personal data and unresolved overlaps. Group editions, page revisions, site and thread, repository and forks, DOI and abstract aliases. Close groups transitively over shared identifiers and duplicate links before splitting. For the teaching fixture, use normalized exact matches and word trigram Jaccard at least 0.8 for near candidates. Inspect positive and missed examples. Neither rule finds every copy.

Hash the UTF-8 bytes of `42|` followed by the minimum record ID in each family with SHA-256. Read the first eight bytes as an unsigned big-endian integer modulo 100. Reserve 0 for validation and 1 for test. Train on the rest. Freeze the family index and hashes before fitting any tokenizer. A new alias can change a family ID, so never re-split an amended corpus in place. Keep attribution and metadata outside the text. Reserve [BLiMP](https://huggingface.co/datasets/nyu-mll/blimp/tree/877fba0801ffb7cbd8c39c1ff314a46f053f6036) agreement sentences for final scoring. Before training, quarantine families sharing an exact benchmark sentence or a 13-word contiguous span after NFC normalization, case folding and tokenization into Python `\w+` words. Use invented sentinels in the fixture.

Fit byte-level BPE on training text only with B's proportions measured in UTF-8 bytes. Reject candidates with a size, round-trip or reserved ID failure. Retain 32,768 unless 16,384 uses at most 5% more IDs in **every** validation pool without increasing the count of documents above 2,048 text IDs in any pool. If either candidate is invalid, resolve it and rerun before choosing. Recompute inventory and costs for the selected tokenizer.

## Match the training examples

Each row counts full blocks of 2,048 next-token targets per update. Include the document separator and exclude padding. Begin each stream with one start token. Read 2,049 IDs at stride 2,048 within a source stream. Drop a partial final block once per stream. Freeze training context policy, shuffled source order and all input hashes before launching.

| Pool | A and early C | Late C | B |
| --- | ---: | ---: | ---: |
| Wikipedia | 16 | 8 | 14 |
| Books | 16 | 12 | 15 |
| General Q&A | 14 | 10 | 13 |
| Lessons | 2 | 2 | 2 |
| Code | 8 | 8 | 8 |
| Math and science Q&A | 2 | 6 | 3 |
| Paper bodies | 4 | 12 | 6 |
| Abstracts | 2 | 6 | 3 |

Start A and B at identical random weights with seed 42. Run C from A at 75% with the optimizer, schedule, random state, packing and all eight cursors restored. Decay the learning rate after 87.5% in each run. Order blocks globally before dividing across devices. Check the A/C prefix, the first resumed batch, ordered per-source hashes for B/C and uniqueness within each arm. No restarts of a depleted source.

First rehearse 512 updates on real packed blocks with checkpoint recovery and validation. Keep this rehearsal separate from the study. Use the slowest sustained interval to estimate the schedule. Set a 48-hour limit per seed and budget 120 GiB of working space with bounded streaming. Choose 16,384 updates if all unique counts, disk, peak memory and the measured time for 2.25 runs fit. Add 15% for overhead only to training-only rates. Try 4,096 under the same conditions otherwise. Defer if neither fits. Recheck using real packed batches, including checkpoint and validation overhead once. Never infer feasibility from the synthetic rate alone. Stop for nonfinite updates, memory pressure, growing swap, contaminated data, failed restore checks or mismatched IDs. Report failures.

## Compare fixed endpoints

Use the last scheduled checkpoint in each arm. Track validation separately throughout. For final scoring reset context at each document. Condition on a common start symbol, score every text token once, include the short tail and exclude padding and the terminal marker. Sum negative natural log probabilities and divide by log(2) times the number of original UTF-8 bytes scored. Compute bits per byte (BPB) per pool. Lower is better. Reject empty panels. Report each general pool and their unweighted arithmetic mean.

The primary timing comparison uses C vs B. Require a lower 95% bound above 2% for 100 × (1 − C/B) on abstract BPB and an upper bound below 1% for 100 × (C/B − 1) on general mean BPB. Otherwise report an inconclusive result or harm. Also report C vs A and B vs A, transfer to paper bodies and math, and retention on code. For each of 10,000 paired bootstrap draws with seed 20261222, resample entire families with replacement within each pool, recomputing ratios of totals. Use percentiles 2.5 and 97.5. Report training seeds separately. A single seed quantifies document variation only.

For sentence completion, freeze one prefix per unseen abstract at a word boundary, 1,000 papers, plus a separate Wikipedia panel. Hide the next three words. Greedily decode up to three complete words. Compare with a smoothed word five-gram fit to B/C text, using shorter histories for unseen contexts. Before testing, freeze the exact word splitter, smoothing, prompt offsets, generation cap and confidence ranking on validation. Break equal scores by ascending prompt ID. Each system offers suggestions on its highest-ranked 20%. Credit an exact three-word hit with the number of characters completed including intervening spaces minus one accept keystroke. Give zero on a miss or abstention. Report hits, potential net savings per 1,000 prompts, memory and p95 full-suggestion latency on the same laptop.

Nominate C in advance. Require its lower paired 95% bound on extra savings vs the five-gram to exceed zero, its general BPB regression upper bound vs A below 1% and p95 below 150 ms. This estimates potential savings. For a live editor, freeze a score threshold on validation instead of ranking future prompts. Report actual coverage, hits, savings and latency separately. Measure acceptance with writers. For a separate sentence-ranking check, pair the actual continuation with a sentence from a different family in the same topic and length band, using the same options for all systems. Rank by conditional log probability per byte and count ties as half credit. Freeze panels before opening the test once. If results inform a redesign, retire the panel.

## Rehearse without opening an evaluation set

Run `uv run --locked pytest -q tests/test_study.py`. This unit test uses eight updates of synthetic block IDs. It compares ordered per-pool signatures, checks two and four partitions against one, and intentionally repeats a block and restarts the source cursors. A real restore must additionally verify the contents of the training checkpoint and the shard digests.

The score exercise uses an independent call for each document. Condition on the start ID, break the sequence at 2,048 targets with one ID of overlap, and keep the last incomplete block. Supply normalized per-position distributions. The exercise with a fair two-token distribution gives four bits over five UTF-8 bytes, or 0.8 BPB. Sum scores and byte counts within each family, then pass a single NumPy generator seeded with 20261222 through the pools in table order. Row zero contains the two observed rates. Subsequent rows are paired family resamples. They cannot substitute for independent training seeds.
