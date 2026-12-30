"""Train the two-layer decoder on one prepared stream and export a local model."""

import argparse
import json
import math
import os
from dataclasses import asdict
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from export import export_model
from pilot import TINY, Decoder, adam
from tokenizer import encode, load_bpe

TARGETS = TINY.length * TINY.batch


def check_inputs(data: Path) -> str:
    raw = (data / "manifest.json").read_bytes()
    hashes = json.loads(raw)["sha256"]
    for name in ("train.u16", "tokenizer.json", "validation.json"):
        with (data / name).open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != hashes[name]:
                raise ValueError(f"{name} differs from the prepared manifest")
    return sha256(raw).hexdigest()


@torch.no_grad()
def validation_bpb(model: Decoder, tokenizer: Tokenizer, texts: list[str]) -> float:
    nats, size = 0.0, 0
    model.eval()
    for text in texts:
        if not isinstance(text, str) or not text:
            raise ValueError("invalid validation text")
        ids = torch.tensor([2, *encode(tokenizer, text)])
        size += len(text.encode())
        for start in range(0, len(ids) - 1, TINY.length):
            window = ids[start : start + TINY.length + 1]
            logits = model(window[None, :-1])[0]
            nats += F.cross_entropy(logits, window[1:], reduction="sum").item()
    if not size or not math.isfinite(nats):
        raise ValueError("empty or nonfinite validation result")
    return nats / (math.log(2) * size)


def save_checkpoint(path: Path, state: dict) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def run(data: Path, output: Path, steps: int, resume: Path | None = None) -> None:
    manifest = check_inputs(data)
    tokenizer = load_bpe(data / "tokenizer.json")
    if tokenizer.get_vocab_size() != TINY.vocab:
        raise ValueError("wrong tokenizer size")
    texts = json.loads((data / "validation.json").read_bytes())
    if not isinstance(texts, list):
        raise TypeError("expected an array of validation documents")
    stream = np.memmap(data / "train.u16", dtype="<u2", mode="r")
    if steps < 1 or steps * TARGETS >= len(stream):
        raise ValueError(f"need {steps * TARGETS} targets, have {len(stream) - 1}")
    if stream[0] != 2 or stream.min() < 2 or stream.max() >= TINY.vocab:
        raise ValueError("invalid packed training IDs")

    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = Decoder(TINY)
    optimizer = adam(model)
    losses = []
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["manifest"] != manifest or state["shape"] != asdict(TINY):
            raise ValueError("checkpoint manifest or decoder shape changed")
        losses = state["losses"]
        if not 0 < state["step"] == len(losses) <= steps:
            raise ValueError("invalid checkpoint step or requested endpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        initial_bpb = state["initial_bpb"]
    else:
        initial_bpb = validation_bpb(model, tokenizer, texts)

    output.mkdir(parents=True)
    if resume is not None and len(losses) == steps:
        save_checkpoint(output / "checkpoint.pt", state)
    model.train()
    for step in range(len(losses) + 1, steps + 1):
        # The next offset follows exactly from completed steps in this fixed stream.
        start = (step - 1) * TARGETS
        ids = torch.from_numpy(stream[start : start + TARGETS + 1].astype(np.int64))
        x = ids[:-1].reshape(TINY.batch, TINY.length)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).flatten(0, 1), ids[1:])
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        if step % 16 == 0 or step == steps:
            save_checkpoint(
                output / "checkpoint.pt",
                {
                    "step": step,
                    "manifest": manifest,
                    "shape": asdict(TINY),
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "rng": torch.get_rng_state(),
                    "losses": losses,
                    "initial_bpb": initial_bpb,
                },
            )
            print(
                f"Step {step}, targets {step * TARGETS}, loss {loss.item():.5f}",
                flush=True,
            )

    final_bpb = validation_bpb(model, tokenizer, texts)
    report = {
        "manifest_sha256": manifest,
        "shape": asdict(TINY),
        "seed": 42,
        "steps": steps,
        "targets": steps * TARGETS,
        "losses": losses,
        "initial_validation_bpb": initial_bpb,
        "final_validation_bpb": final_bpb,
    }
    export_model(model, TINY, tokenizer, output / "model")
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(f"Validation bits per byte {initial_bpb:.5f} -> {final_bpb:.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path, help="new run directory")
    parser.add_argument(
        "--steps", type=int, default=64, help="total updates including earlier steps"
    )
    parser.add_argument("--resume", type=Path, help="trusted local checkpoint.pt")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new directory")
    run(args.data, args.output, args.steps, args.resume)
