import json
from hashlib import sha256

import numpy as np
import pytest
import torch

from pilot import TINY, Decoder
from tokenizer import encode, fit_bpe, load_bpe
from train import run, save_checkpoint, validation_bpb


@pytest.fixture
def data(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    fit_bpe([f"example {i}" for i in range(512)], TINY.vocab).save(
        str(folder / "tokenizer.json")
    )
    (folder / "validation.json").write_text(json.dumps(["a", "water °C " * 60]))
    ids = np.arange(4 * TINY.batch * TINY.length + 1) % (TINY.vocab - 3) + 3
    ids[0] = 2
    ids.astype("<u2").tofile(folder / "train.u16")
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
    (folder / "manifest.json").write_text(json.dumps({"sha256": hashes}))
    return folder


def test_resume_reproduces_every_update_and_export(data, tmp_path, monkeypatch):
    batches = []
    forward = Decoder.forward

    def trace(self, ids):
        if self.training:
            batches.append(ids.clone())
        return forward(self, ids)

    monkeypatch.setattr(Decoder, "forward", trace)
    direct, first, resumed = (tmp_path / s for s in ("direct", "first", "resumed"))
    run(data, direct, 4)
    run(data, first, 2)
    run(data, resumed, 4, first / "checkpoint.pt")
    assert len(batches) == 8
    assert all(torch.equal(x, y) for x, y in zip(batches[:4], batches[4:], strict=True))
    a, b = [
        torch.load(d / "checkpoint.pt", weights_only=True) for d in (direct, resumed)
    ]
    assert a.pop("manifest") == b.pop("manifest")
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert a["step"] == 4 and len(a["losses"]) == 4
    assert (direct / "report.json").read_bytes() == (
        resumed / "report.json"
    ).read_bytes()
    assert (resumed / "model/model.safetensors").exists()
    recovered = tmp_path / "recovered"
    run(data, recovered, 4, resumed / "checkpoint.pt")
    assert (recovered / "report.json").read_bytes() == (
        direct / "report.json"
    ).read_bytes()
    assert (recovered / "checkpoint.pt").exists()
    assert (recovered / "model/model.safetensors").exists()
    with pytest.raises(FileExistsError):
        run(data, direct, 4)


def test_refuse_short_or_changed_inputs(data, tmp_path):
    with pytest.raises(ValueError, match="targets"):
        run(data, tmp_path / "short", 5)
    run(data, tmp_path / "start", 2)
    checkpoint = tmp_path / "start/checkpoint.pt"
    with pytest.raises(ValueError, match="step"):
        run(data, tmp_path / "earlier", 1, checkpoint)
    truncated = tmp_path / "partial.pt"
    truncated.write_bytes(checkpoint.read_bytes()[:64])
    with pytest.raises(RuntimeError):
        run(data, tmp_path / "incomplete", 3, truncated)
    assert not (tmp_path / "incomplete").exists()
    with (data / "manifest.json").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="manifest"):
        run(data, tmp_path / "changed", 2, checkpoint)
    (data / "train.u16").write_bytes(b"bad")
    with pytest.raises(ValueError, match="train.u16"):
        run(data, tmp_path / "corrupt", 2)


def test_failed_write_preserves_previous_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, {"step": 1})

    def fail(state, stream):
        stream.write(b"incomplete")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="disk full"):
        save_checkpoint(path, {"step": 2})
    assert torch.load(path, weights_only=True) == {"step": 1}


def test_score_short_tail_and_utf8_bytes(data):
    tokenizer = load_bpe(data / "tokenizer.json")
    texts = json.loads((data / "validation.json").read_text())
    windows = []

    class Uniform(torch.nn.Module):
        def forward(self, tokens):
            windows.append(tokens[0].tolist())
            return torch.zeros(*tokens.shape, TINY.vocab)

    score = validation_bpb(Uniform(), tokenizer, texts)
    expected = []
    count = 0
    for text in texts:
        ids = encode(tokenizer, text)
        count += len(ids)
        inputs = [2, *ids[:-1]]
        expected.extend(
            inputs[i : i + TINY.length] for i in range(0, len(inputs), TINY.length)
        )
    assert windows == expected
    assert score == pytest.approx(9 * count / sum(len(text.encode()) for text in texts))
