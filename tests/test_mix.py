import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from pilot import TINY
from prepare_mix import (
    NAMES,
    TARGETS,
    Document,
    Exclusions,
    checksum,
    make_blocks,
    pack,
    sample_bytes,
)
from study import EARLY, STEADY
from tokenizer import encode, fit_bpe, load_bpe
from train_mix import Runner, batch, counts, load_blocks, rate
from verify_mix import verify


def test_exclusions_and_byte_boundary():
    held = Exclusions()
    held.add("A short probe.")
    held.add(" ".join(map(str, range(16))))
    assert held.matches("Start here. A SHORT probe! Done.")
    assert held.matches("prefix A short probe within a quote")
    assert held.matches("numbers " + " ".join(map(str, range(2, 15))))
    assert not held.matches(" ".join(map(str, range(12))))
    docs = [Document("id", "books", text) for text in ("abc°", "xyz")]
    assert sample_bytes(docs, 4) == ["abc", "x"]
    with pytest.raises(ValueError):
        sample_bytes(docs, 9)


def test_packed_rows_preserve_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr("prepare_mix.BLOCK", 8)
    texts = [f"Different item number {i}, degree °" for i in range(50)]
    fit_bpe(texts, 280).save(str(tmp_path / "bpe"))
    tok = load_bpe(tmp_path / "bpe")
    rows = [Document(str(i), "wiki", s) for i, s in enumerate(texts)]
    actual = list(make_blocks(tok, rows))
    expected = [2]
    for s in texts:
        expected.extend([*encode(tok, s), 2])
    assert len(actual) == (len(expected) - 1) // 8
    for i, block in enumerate(actual):
        assert block.tolist() == expected[8 * i : 8 * i + 9]


def test_both_qa_caps_and_exhaustion(tmp_path, monkeypatch):
    monkeypatch.setattr("prepare_mix.BLOCK", 2)

    def blocks(tok, docs):
        group = int(docs[0].group)
        for i in range(40):
            yield np.array([2, group + 3, i + 3], dtype="<u2")

    monkeypatch.setattr("prepare_mix.make_blocks", blocks)
    docs = [Document(str(i), str(i), "text") for i in range(6)]
    path = tmp_path / "qa.npy"
    pack("qa", docs, None, path, 112, set())
    data = np.load(path)
    for end in (104, 112):
        assert max(np.bincount(data[:end, 1])) <= end // 5
    with pytest.raises(ValueError, match="insufficient"):
        pack("qa", docs[:5], None, tmp_path / "five.npy", 112, set())


def test_schedule():
    for steps in (512, 4096, 16384):
        assert counts("A", steps, steps) == tuple(n * steps for n in EARLY)
        assert (
            counts("C", steps, steps)
            == counts("B", steps, steps)
            == tuple(n * steps for n in STEADY)
        )
        p = 3 * steps // 4
        assert counts("A", p, steps) == counts("C", p, steps)
        assert counts("A", p + 1, steps) != counts("C", p + 1, steps)
        assert rate(steps * 7 // 8, steps) == pytest.approx(0.0003)
        assert rate(steps, steps) == pytest.approx(0.00003)


def fixture(root: Path):
    shape = replace(TINY, batch=64, length=8, layers=1, width=32, hidden=48, vocab=280)
    tok = fit_bpe([f"This is a text number {i}." for i in range(100)], shape.vocab)
    tok.save(str(root / "tokenizer.json"))
    (root / "validation.json").write_text(
        json.dumps({k: [f"{k} short text."] for k in NAMES})
    )
    rng = np.random.default_rng(42)
    for name, n in zip(NAMES, TARGETS, strict=True):
        np.save(
            root / f"{name}.npy",
            rng.integers(
                2, shape.vocab, size=(n * 8, shape.length + 1), dtype=np.uint16
            ),
        )
    meta = {
        "schema": 1,
        "steps": 8,
        "length": shape.length,
        "bpe": {"vocab": shape.vocab},
        "sha256": {p.name: checksum(p) for p in root.iterdir()},
    }
    (root / "manifest.json").write_text(json.dumps(meta))
    return shape, meta


def test_changed_stream_and_repeat(tmp_path):
    shape, meta = fixture(tmp_path)
    path = tmp_path / "wiki.npy"
    blocks = np.load(path)
    blocks[1, 1:] = blocks[0, 1:]
    np.save(path, blocks)
    with pytest.raises(ValueError, match="checksum"):
        load_blocks(tmp_path, meta, shape)
    meta["sha256"][path.name] = checksum(path)
    with pytest.raises(ValueError, match="duplicate"):
        load_blocks(tmp_path, meta, shape)


def test_train_interrupt_resume_and_branch(tmp_path, monkeypatch):
    monkeypatch.setattr("train_mix.pressure", lambda: {"swapouts": 0})
    torch.set_num_threads(1)
    shape, _ = fixture(tmp_path)
    out = tmp_path / "resumed"
    out.mkdir()

    def runner():
        r = Runner(tmp_path, out, "cpu", 8, shape)
        return r

    with pytest.raises(ValueError):
        Runner(tmp_path, out, "cpu", 7, shape)
    runner().run("A", 3)
    r = runner()
    for arm in "ABC":
        r.run(arm, 8)
    verify(r)
    path = out / "B.json"
    original = path.read_bytes()
    report = json.loads(original)
    report["streams"][2] = "incorrect"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="stream mismatch"):
        verify(r)
    path.write_bytes(original)
    state = torch.load(out / "A.pt", weights_only=True)
    assert state["cursors"] == counts("A", 8, 8)
    assert state["history"][1]["replay_ok"]
    ref = tmp_path / "direct"
    ref.mkdir()
    r.out = ref
    r.run("A", 8)
    assert state["hashes"] == r.state_hashes()
    assert np.array_equal(batch(r.streams, "A", 6, 8), batch(r.streams, "C", 6, 8))
    assert not np.array_equal(batch(r.streams, "A", 7, 8), batch(r.streams, "C", 7, 8))
    state["cursors"] = counts("A", 7, 8)
    torch.save(state, ref / "bad.pt")
    with pytest.raises(ValueError, match="position"):
        r.restore(ref / "bad.pt", "A")
    with pytest.raises(ValueError, match="wrong checkpoint"):
        r.restore(out / "B.pt", "C")


def test_family_and_validation_leakage(tmp_path):
    from corpus import split
    from prepare_mix import read_pools

    reserved = tmp_path / "reserve.jsonl"
    reserved.write_text(json.dumps("An excluded phrase."))

    def family(prefix, part):
        return next(key for i in range(10000) if split(key := f"{prefix}-{i}") == part)

    for name in NAMES:

        def record(key, text, part="train", name=name):
            return {
                "id": name + key,
                "family": family(name + key, part),
                "source": "test",
                "license": "test",
                "text": text,
                "site": name,
            }

        items = [
            record("ok", name + " training example"),
            record("val", name + " unseen example", "validation"),
        ]
        if name == "wiki":
            items.extend(
                [
                    record("same", "Repeated TEXT"),
                    record("copy", "repeated text", "validation"),
                ]
            )
            denied = record("blocked", "Prefix an EXCLUDED phrase suffix")
            items.extend(
                [
                    denied,
                    {
                        **denied,
                        "id": "another",
                        "text": "Different excerpt from that family",
                    },
                ]
            )
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(json.dumps(item) + "\n" for item in items)
        )
    train, panel, _, rejected = read_pools(tmp_path, reserved)
    assert rejected == 3
    assert [d.text for d in train["wiki"]] == ["wiki training example"]
    assert panel["wiki"] == ["wiki unseen example"]


def test_reconstructed_batch_hashes(tmp_path):
    from hashlib import sha256

    from train_mix import verify_batches

    shape, meta = fixture(tmp_path)
    streams = load_blocks(tmp_path, meta, shape)
    history = [
        {
            "batch": sha256(batch(streams, "C", i, 8)).hexdigest(),
            "lr": rate(i, 8),
            "step": i,
        }
        for i in range(1, 9)
    ]
    verify_batches(streams, "C", history, 8)
    history[6]["batch"] = history[5]["batch"]
    with pytest.raises(ValueError, match="update 7"):
        verify_batches(streams, "C", history, 8)


def test_cuda_timing_is_separate_from_update_rows(capsys, monkeypatch):
    monkeypatch.setattr("train_mix.time.monotonic", lambda: 10.5)
    runner = Runner.__new__(Runner)
    runner.device = "cuda"
    runner.timing("restore", 9.0, file="A.pt", position=1)
    assert json.loads(capsys.readouterr().out) == {
        "event": "restore",
        "file": "A.pt",
        "position": 1,
        "seconds": 1.5,
    }
    runner.device = "mps"
    runner.timing("validation", 9.0)
    assert capsys.readouterr().out == ""


def test_native_gqa_forward_and_backward():
    from pilot import Decoder

    torch.manual_seed(42)
    model = Decoder(TINY)
    ids = torch.randint(TINY.vocab, (2, 32))

    def compute(native):
        model.zero_grad(set_to_none=True)
        for layer in model.layers:
            layer.native_gqa = native
        logits = model(ids)
        logits.square().mean().backward()
        return [logits.detach(), *(p.grad for p in model.parameters())]

    for ref, actual in zip(compute(False), compute(True), strict=True):
        torch.testing.assert_close(actual, ref, rtol=1e-4, atol=1e-6)
