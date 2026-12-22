import json
import zlib

import pytest

from corpus import Record, cluster, example, split
from corpus_sources import (
    SOURCES,
    candidate,
    check,
    first_paragraph,
    json_lines,
    license_label,
    metadata,
    profile,
)


def test_connected_components_and_copies():
    result = example()
    assert result["a"] == result["b"]
    assert result["c"]["near"] == "a"
    assert result["c"]["exact"] == "c"
    assert all(result[id]["split"] == "quarantine" for id in "def")
    left = Record("a", ("book:1",), "café")
    right = Record("z", ("book:2",), "cafe\u0301\n")
    assert cluster([right, left]) == cluster([left, right])
    assert cluster([right, left])["z"]["family"] == "a"
    with pytest.raises(ValueError):
        cluster([left, left])


def test_split_and_thirteen_word_rule():
    reserved = "A woman waits for the train near the large station every day at noon."
    rows = [
        Record(
            "a",
            ("book:1",),
            "One woman waits for the train near the large station every day at noon.",
        ),
        Record("b", ("book:1",), "A different chapter."),
    ]
    assert cluster(rows, (reserved,))["b"]["split"] == "quarantine"
    assert (
        cluster(
            [
                Record(
                    "b",
                    ("book:1",),
                    "waits for the train near the large station every day at noon.",
                )
            ],
            (reserved,),
        )["b"]["split"]
        != "quarantine"
    )
    assert {split(str(i)) for i in range(1000)} == {"train", "validation", "test"}


def test_file_guards(tmp_path):
    assert len(SOURCES) == 9
    assert sum(len(s["samples"]) for s in SOURCES) == 54
    assert json_lines(zlib.compress(b'{"id": 1}\n{"unfinished"', wbits=31)) == [
        {"id": 1}
    ]
    path = tmp_path / "file"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError):
        check(path, SOURCES[-1]["samples"][0])
    with pytest.raises(ValueError):
        metadata({"metadata": {}, "truncated": ["text"]})


def test_source_fields_stay_out_of_text():
    section = {
        "name": "Abstract",
        "has_parts": [
            {"type": "image", "value": "photo"},
            {"type": "paragraph", "value": "hello"},
        ],
    }
    assert (
        first_paragraph(
            {"sections": json.dumps([section]), "abstract": "hello", "name": "title"}
        )
        == "hello"
    )
    assert license_label("None") == license_label(None) == "unknown"
    row = {"metadata": {"oa_license": "CCBY"}, "text": "sample"}
    assert profile("peS2o_filtered", [row])["oa_license"] == {"CCBY": 1}
    thread = {"id": 123, "metadata": {"site": "math.stackexchange.com"}}
    assert candidate("stackexchange_filtered", thread) == (
        "math",
        "math.stackexchange.com/123",
        "missing_terms",
    )
    assert (
        candidate(
            "arxiv_abstracts_filtered", {"id": "hep-th/9900001v2", "metadata": {}}
        )[1]
        == "arxiv:hep-th/9900001"
    )
