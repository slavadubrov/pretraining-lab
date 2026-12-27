# A 512-step rehearsal with eight sources

On 27 December 2026 I prepared 34,816 distinct rows with 2,048 targets each. All eight pools met their own quotas. [The manifest](../results/rehearsal-data.json) records the digests, counts, per-site block allocations and both vocabulary fits. Keep the text, token arrays, tokenizer files and model states private. The [preparation steps](mixture.md) start with screened inputs. The [4090 guide](rtx-4090.md) starts with a private copy of the packed data.

## Which tokenizer did the data select?

I used 67,108,864 UTF-8 training bytes for each fit. Both byte BPEs passed the reserved-ID and round-trip checks. I evaluated them on the same 2,602 validation documents. The 16K candidate exceeded the allowed 5% increase in six pools. I kept **32,768 entries**, giving the tied decoder 125,854,464 parameters.

| Pool | Validation documents | Extra IDs with 16K | Over 2,048 with 16K | Over 2,048 with 32K |
| --- | ---: | ---: | ---: | ---: |
| Wikipedia | 218 | 8.65% | 32 | 28 |
| Books | 12 | 6.07% | 12 | 12 |
| General Q&A | 1,140 | 4.86% | 8 | 8 |
| Lessons | 392 | 6.12% | 70 | 66 |
| Code | 189 | 6.98% | 12 | 12 |
| Math and science Q&A | 198 | 3.69% | 6 | 5 |
| Paper bodies | 11 | 5.65% | 11 | 11 |
| Abstracts | 442 | 7.61% | 0 | 0 |

## How much text passed?

I loaded 218,744 candidate records and excluded 2,821 families in the combined screen. The remaining training set had 209,184 documents in 200,027 families, totaling 641,651,166 UTF-8 bytes. The table counts eligible documents before sampling. The last column counts blocks actually packed. Each document separator is a target.

| Pool | Eligible training documents | Training families | Packed blocks |
| --- | ---: | ---: | ---: |
| Wikipedia | 21,453 | 21,453 | 8,192 |
| Books | 632 | 632 | 8,192 |
| General Q&A | 112,011 | 112,011 | 7,168 |
| Lessons | 3,472 | 63 | 1,024 |
| Code | 11,956 | 6,208 | 4,096 |
| Math and science Q&A | 18,074 | 18,074 | 1,536 |
| Paper bodies | 986 | 986 | 3,072 |
| Abstracts | 40,600 | 40,600 | 1,536 |

## What I checked

I used the [nine pinned releases](../data/corpus_sources.json). The original prefixes alone were too small. The larger selection draws on the following material.

- English Wikipedia files 82 and 83 supplied prose. I kept one eligible revision per page with revision and attribution links. I screened out biographies, disambiguation, lists, quotations, links and repeated paragraphs.
- All five DOAB files and Gutenberg file 0000 supplied books. I checked DOAB labels against printed notices and excluded 147 works with repeated signs of OCR errors. I matched Gutenberg entries to the [official catalogs](https://www.gutenberg.org/ebooks/offline_catalogs.html) and limited the selection to single authors who died by 1940. The packer alternated 4,096 blocks from each source.
- General and specialist threads came from Stack Exchange files 0001, 0002, 0003, 0006, 0007, 0042 and 0043. I checked license consistency, author fields, source URLs, personal details, signatures and duplicate text. The 14 general sites include English, English Language Learners, Cooking, Writing, History and Travel. The largest site supplied 699 of 7,168 blocks. The separate specialist pool used Mathematics, Physics and MathOverflow.
- I matched Pressbooks and LibreTexts notices on one publisher page per work and checked the supplied chapter labels. I excluded conflicting notices. Each source supplied 512 blocks.
- Stack v2 Edu files 0047 and 0048 supplied Java with Apache 2.0 notices. I checked source and repository evidence, limited each repository to six files and screened for copied, generated or sensitive content. No corpus code ran.
- I matched titles and DOIs for peS2o files 0000 and 0001 against [Crossref](https://www.crossref.org/). I required a version-of-record CC BY 4.0 label and kept article bodies apart from abstracts. This selection favors longer papers.
- The first 16 MiB of compressed arXiv abstracts in file 0000 already supplied enough examples. I kept CC0-labelled metadata text, grouped versions and excluded the earlier prefix probe.

I screened for exact normalized duplicates, overlaps with validation, the earlier extra development families, [BLiMP agreement sentences](https://huggingface.co/datasets/nyu-mll/blimp/tree/877fba0801ffb7cbd8c39c1ff314a46f053f6036) and [SciFact](https://huggingface.co/datasets/BeIR/scifact) passages and queries. The checks use normalized 13-word spans and shorter reserved sequences. I kept attribution records outside training. No final evaluation panel was scored.

## Limits

Distinct blocks can still share shorter phrases. I found two pairs of textbooks that shared passages covering 51% and 32% of the smaller work despite having no duplicate paragraphs. I removed the smaller editions and two training works that overlapped with lesson validation. I then refit both tokenizers and restarted the rehearsal from seed 42. The filters can miss aliases, forks, personal information and copied material. Review rights for individual editions, posts and third-party excerpts before any release. The US catalog label alone cannot settle rights for every jurisdiction. This run measures training and recovery. Evaluating useful scientific completion still requires the separate held-out comparison in the [protocol](../PROTOCOL.md).

A 4,096-step study needs 570,425,344 unique targets and a 16,384-step study needs 2,281,701,376. Both need new inventories. Never repeat the 512-step data to meet those totals.
