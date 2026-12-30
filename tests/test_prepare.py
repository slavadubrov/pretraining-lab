import json
import sys
from hashlib import sha256

import numpy as np
import pytest

from corpus import Record, split
from pilot import TINY
from prepare import CC0, abstract_record, local_records, main, prepare
from tokenizer import encode, fit_bpe, load_bpe, shard


def test_local_corpus_keeps_families_apart(tmp_path, monkeypatch):
    def key(part):
        return next(str(i) for i in range(1000) if split(str(i)) == part)

    train = " ".join(f"number {i}" for i in range(512)) + " <eos>"
    rows = [
        (key("train"), "training", train),
        (key("validation"), "validation", "A different example. 水"),
        (key("test"), "final", "Hidden example."),
        ("z-revision", "final", "A later revision."),
        ("z-copy", "other", train),
        ("x", "contact", "Example at person@example.org"),
        ("y", "link", "Read https://example.org"),
    ]
    source = tmp_path / "input.jsonl"
    source.write_text(
        "".join(
            json.dumps({"id": i, "family": f, "text": t}) + "\n" for i, f, t in rows
        )
    )
    output = tmp_path / "data"
    monkeypatch.setattr(
        sys, "argv", ["prepare.py", str(output), "--jsonl", str(source)]
    )
    main()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["counts"] == {
        "input_records": 7,
        "excluded_contact_families": 2,
        "other_family_members": 2,
        "train": 1,
        "validation": 1,
        "test": 1,
    }
    assert manifest["source"]["sha256"] == sha256(source.read_bytes()).hexdigest()
    for part, hashes in manifest["family_sha256"].items():
        assert hashes == [sha256(key(part).encode()).hexdigest()]
    assert manifest["sha256"] == {
        name: sha256((output / name).read_bytes()).hexdigest()
        for name in ("tokenizer.json", "train.u16", "validation.json")
    }
    assert json.loads((output / "validation.json").read_text()) == [rows[1][2]]
    tok = load_bpe(output / "tokenizer.json")
    assert tok.get_vocab() == fit_bpe([train], TINY.vocab).get_vocab()
    ids = np.fromfile(output / "train.u16", dtype="<u2").tolist()
    assert ids == [2, *encode(tok, train), 2]
    assert manifest["targets"] == len(ids) - 1
    assert (manifest["blocks"], manifest["dropped_tail"]) == divmod(
        len(ids) - 1, TINY.length
    )
    with pytest.raises(FileExistsError):
        prepare([], output)


def test_validate_inputs_before_training(tmp_path):
    row = {
        "id": "123v1",
        "metadata": {"license": CC0, "authors": ["A"]},
        "text": "Abstract.",
    }
    assert abstract_record(row) == Record("arxiv:123v1", ("arxiv:123",), "Abstract.")
    row["metadata"]["license"] = "not " + CC0
    with pytest.raises(ValueError, match="license"):
        abstract_record(row)
    with pytest.raises(ValueError, match="family"):
        local_records(b'{"id":"a","text":"hello"}')
    with pytest.raises(ValueError, match="validation"):
        prepare([Record("a", ("a",), "hello")], tmp_path / "empty")


def test_failed_encoding_preserves_previous_shard(tmp_path):
    path = tmp_path / "training.u16"
    path.write_bytes(b"existing")
    tok = fit_bpe(["ab"], 260)
    with pytest.raises(ValueError, match="reserved"):
        shard(tok, ["x", "<eos>"], path, 1)
    assert path.read_bytes() == b"existing"
