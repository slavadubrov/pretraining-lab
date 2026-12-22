"""Count two source examples with the fixture pair and the pinned Nano tokenizer."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from corpus_sources import abstract_probe, wiki_lead
from tokenizer import ROOT, SIZES, load_bpe

NANO = "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7"


def main(cache: Path, nano: Path) -> None:
    if sha256(nano.read_bytes()).hexdigest() != NANO:
        raise ValueError("unexpected Nano tokenizer")
    texts = {
        "wiki": wiki_lead(cache / "enwiki_namespace_0_85.parquet"),
        "abstract": abstract_probe(cache / "arxiv-abstracts-dolma-0000.json.gz"),
        "temperature": "100 °C",
    }
    models = {str(size): load_bpe(ROOT / f"{size}.json") for size in SIZES}
    models["nano"] = Tokenizer.from_file(str(nano))
    report = {}
    for key, text in texts.items():
        row = {"bytes": len(text.encode()), "sha256": sha256(text.encode()).hexdigest()}
        for name, tokenizer in models.items():
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if tokenizer.decode(ids) != text:
                raise ValueError(f"{name} failed to recover {key}")
            row[name] = {
                "ids": len(ids),
                "ids_u32_sha256": sha256(
                    np.asarray(ids, dtype="<u4").tobytes()
                ).hexdigest(),
            }
        report[key] = row
    (ROOT / "probe.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
