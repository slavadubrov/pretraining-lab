# Dataset card for the source audit

This exercise tests extraction, document grouping and sampling before training. Version `corpus` records aggregate evidence and provenance. It supplies **zero approved model-training blocks**. Fit the two teaching tokenizers on generated documents. Use the two reviewed excerpts below only as independent encoding probes.

## Reproduce the counts

Run these commands from the locked environment. The first uses six invented examples. Rows a and b are identical. Row c changes a measurement but still matches under the 0.8 rule. A reserved sentence in d also excludes e and f through a DOI and an abstract ID.

```sh
uv run --locked python corpus.py
uv run --locked python -m pytest -q tests/test_corpus.py
```

The optional source pass uses curl with byte ranges and the pinned public releases in [the manifest](../data/corpus_sources.json). Check the source terms before downloading. Use a new local directory outside version control. It contains third-party text and metadata, including usernames. Keep the directory private.

```sh
cache="$(mktemp -d)"
uv run --locked python corpus_sources.py "$cache"
cmp "$cache/report.json" results/corpus.json
```

A successful comparison prints nothing. The 54 inputs total 88,236,734 bytes. The manifest covers the 340 relevant data files at the nine pinned revisions as of 23 December 2026. Its inventory counts include all English namespace-zero Wikipedia files and all gzip data files for the other eight releases. The audit reads one entire Parquet file and 53 ordered gzip prefixes. For gzip, only complete newline-terminated objects from compressed bytes 0 through 524,287 count. The file hashes come from the publishers' Git LFS metadata. Only the Parquet checksum and the sampled prefix checksums have been independently recomputed here. Reusing the cache rechecks these sample digests.

The [reference output](../results/corpus.json) includes the four derived file checksums. Inspect them locally.

- `prefixes.json` counts source fields for each sampled gzip file. The 44 Stack Exchange samples include 1,074 math threads and zero matches for the general site list. The code samples come from files 0, 47 and 94. Their language labels are Markdown, Java and TypeScript.
- `decisions.json` records each gzip row's zero-based location, preliminary group hash, pool and reason for exclusion or further review. No label admits a row to training. A release-specific group key cannot by itself resolve editions, forks, copied text, or papers across providers.
- `wiki_index.json` contains page identifiers, lead hashes, byte lengths and family assignments for the 4,596 extractable rows. The key records revision and zero-based row. Eight more rows lack a qualifying paragraph. Only direct nonempty paragraph values in the opening Abstract section count. The 888 byte-identical abstract fields demonstrate what concatenation would duplicate. This diagnostic uses English source metadata and exact CC BY-SA 4.0 labels. It does not establish language, authorship, accuracy or reuse terms for every paragraph.
- `encoding_probes.json` contains only the two texts below. All other fields, including contributors, identifiers and licenses, stay outside each text. Keep this card with the probes.

## Attribution and permitted scope

[WASP-15b](https://en.wikipedia.org/w/index.php?oldid=1353844062) by English Wikipedia contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The extract uses the first paragraph of the Wikimedia Structured Wikipedia representation from page 17720157, row 2184. It preserves those 562 UTF-8 bytes, omitting other sections, media, links and markup. Retain the same terms for this excerpt. Verify embedded third-party material separately before any wider use.

[Identification of Absorption Features in an Extrasolar Planet Atmosphere](https://arxiv.org/abs/0704.1114) by T. S. Barman, descriptive abstract via Common Pile, row 1111. The 691-byte text includes its original leading spaces and line endings in this release. [arXiv lists abstracts as CC0 metadata](https://info.arxiv.org/help/api/tou.html). No PDF or other paper content is included.

## What the family split tests

The split follows [the protocol](../PROTOCOL.md). Use NFC and collapsed whitespace for exact comparison. For near matches, case-fold and take sets of three consecutive Unicode word tokens (Python `\w+`). Join every matching pair and every shared alias transitively. Each component uses its lexicographically smallest ID. Freeze the resulting index before sampling. The comparison retains one row per exact text, then greedily skips a distinct lead if a previously kept lead has Jaccard similarity of at least 0.8. Both variants use the same training partition. Only the deduplication experiment uses this assignment. Keep all inspected material out of final evaluation.

The 53 shared initial words of two Oman irrigation revisions survive the threshold. Conversely, two film lists for different years lose a distinct lead. Review both kinds of error. The small inverted index compares all pairs that share at least one trigram. A larger run needs scalable candidate retrieval, verified aliases, cross-provider span checks, privacy review, attribution checks and separate language verification. The tests plant an invented evaluation sentence and a 13-word overlap. This pass never opens BLiMP or a final test panel.

If a source is withdrawn or rights change, exclude the affected families, retire the affected manifests and derived files, and regenerate under a new version. Do not silently reassign previously scored examples.
