"""Rehearse the three schedules on private, prepacked blocks on one device."""

import argparse
import json
import math
import os
import time
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pilot import Decoder, Shape, adam, pressure
from prepare_mix import NAMES, TARGETS, checksum
from study import EARLY, LATE, STEADY
from tokenizer import BLOCK, SPECIAL, encode, load_bpe
from train import save_checkpoint


def counts(arm: str, step: int, steps: int) -> tuple[int, ...]:
    if arm not in ("A", "B", "C") or not 0 <= step <= steps or steps % 8 or steps < 8:
        raise ValueError("invalid arm or step")
    early = min(step, 3 * steps // 4) if arm == "C" else step
    first = STEADY if arm == "B" else EARLY
    return tuple(
        early * a + (step - early) * b for a, b in zip(first, LATE, strict=True)
    )


def rate(step: int, steps: int) -> float:
    warmup = max(1, steps // 50)
    if step <= warmup:
        return 3e-4 * step / warmup
    progress = max(0, 8 * step / steps - 7)
    return 3e-5 + 1.35e-4 * (1 + math.cos(math.pi * progress))


def load_blocks(root: Path, meta: dict, shape: Shape) -> list[np.ndarray]:
    streams = []
    seen = set()
    for name, n in zip(NAMES, TARGETS, strict=True):
        path = root / f"{name}.npy"
        if checksum(path) != meta["sha256"][path.name]:
            raise ValueError(f"{name} checksum")
        blocks = np.load(path, mmap_mode="r", allow_pickle=False)
        if blocks.dtype != "<u2" or blocks.shape != (
            n * meta["steps"],
            shape.length + 1,
        ):
            raise ValueError(f"{name} block shape or dtype")
        if blocks.min() < 2 or blocks.max() >= shape.vocab:
            raise ValueError(f"{name} invalid ID")
        for block in blocks:
            digest = sha256(block[1:]).digest()
            if digest in seen:
                raise ValueError("duplicate block")
            seen.add(digest)
        streams.append(blocks)
    return streams


def batch(streams: list[np.ndarray], arm: str, step: int, steps: int) -> np.ndarray:
    start = counts(arm, step - 1, steps)
    stop = counts(arm, step, steps)
    rows = np.concatenate(
        [s[i:j] for s, i, j in zip(streams, start, stop, strict=True)]
    )
    if len(rows) != 64:
        raise ValueError("incomplete batch")
    return rows


class CPUEmbedding(torch.nn.Embedding):
    # Metal lacks deterministic embedding backward. Keep the tied projection on GPU.
    def forward(self, ids):
        return F.embedding(ids.cpu(), self.weight.cpu()).to(ids.device)


def digest(values) -> str:
    h = sha256()
    for t in values:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Runner:
    def __init__(
        self,
        root: Path,
        out: Path,
        device: str,
        micro: int,
        shape: Shape,
        *,
        native_gqa: bool = False,
    ):
        self.out = out
        self.device = device
        self.shape = shape
        self.micro = micro
        if micro < 1 or 64 % micro or shape.batch != 64:
            raise ValueError("microbatch must divide 64")
        raw = (root / "manifest.json").read_bytes()
        meta = json.loads(raw)
        self.steps = meta["steps"]
        if (
            meta["schema"] != 1
            or meta["length"] != shape.length
            or meta["bpe"]["vocab"] != shape.vocab
        ):
            raise ValueError("wrong manifest or shape")
        counts("C", self.steps, self.steps)
        for k in ("tokenizer.json", "validation.json"):
            if checksum(root / k) != meta["sha256"][k]:
                raise ValueError(f"{k} checksum")
        self.tok = load_bpe(root / "tokenizer.json")
        if self.tok.get_vocab_size() != shape.vocab or [
            self.tok.token_to_id(s) for s in SPECIAL
        ] != [0, 1, 2]:
            raise ValueError("invalid tokenizer")
        self.streams = load_blocks(root, meta, shape)
        panel = json.loads((root / "validation.json").read_bytes())
        self.panel = {k: [[2, *encode(self.tok, s)] for s in panel[k]] for k in NAMES}
        self.sizes = {k: sum(len(s.encode()) for s in panel[k]) for k in NAMES}
        if not all(self.sizes.values()):
            raise ValueError("empty validation pool")
        self.initial = pressure()
        self.api = None if device == "cpu" else getattr(torch, device)
        self.config = {
            "manifest": sha256(raw).hexdigest(),
            "shape": asdict(shape),
            "device": device,
            "torch": str(torch.__version__),
            "micro": micro,
            "seed": 42,
            "steps": self.steps,
            "precision": "fp32" if device == "cpu" else "bf16-mixed",
        }
        if native_gqa:
            if device != "cuda":
                raise ValueError("native GQA is only verified for CUDA")
            self.config["native_gqa"] = True
        self.guard()

    def guard(self):
        now = pressure()
        if now.get("pressure", 1) != 1 or now["swapouts"] > self.initial["swapouts"]:
            raise RuntimeError(f"memory pressure or new swapouts: {now}")

    def setup(self):
        torch.manual_seed(42)
        self.model = Decoder(self.shape).to(self.device)
        for layer in self.model.layers:
            layer.native_gqa = self.config.get("native_gqa", False)
        if self.device == "mps":
            self.model.embed = CPUEmbedding.from_pretrained(
                self.model.embed.weight, freeze=False
            )
        if self.device != "cpu":
            self.model.cos = self.model.cos.bfloat16()
            self.model.sin = self.model.sin.bfloat16()
        self.optimizer = adam(self.model)

    def loss(self, ids):
        with torch.autocast(
            self.device, dtype=torch.bfloat16, enabled=self.device != "cpu"
        ):
            logits = self.model(ids[:, :-1])
            return F.cross_entropy(
                logits.float().flatten(0, 1), ids[:, 1:].flatten(), reduction="sum"
            )

    @torch.no_grad()
    def score(self):
        start = time.monotonic()
        self.model.eval()
        result = {}
        for name, rows in self.panel.items():
            nats = 0.0
            for row in rows:
                for i in range(0, len(row) - 1, self.shape.length):
                    ids = torch.tensor(
                        [row[i : i + self.shape.length + 1]], device=self.device
                    )
                    nats += self.loss(ids).item()
            if not math.isfinite(nats):
                raise ValueError("nonfinite validation")
            result[name] = nats / (math.log(2) * self.sizes[name])
        self.model.train()
        self.timing("validation", start)
        return result

    def timing(self, event, start, **fields):
        if self.device == "cuda":
            print(
                json.dumps(
                    {"event": event, "seconds": time.monotonic() - start, **fields}
                ),
                flush=True,
            )

    def update(self, arm: str, n: int):
        self.guard()
        start = time.monotonic()
        raw = batch(self.streams, arm, n, self.steps)
        ids = torch.from_numpy(raw.astype(np.int64)).to(self.device)
        input_seconds = time.monotonic() - start
        lr = rate(n, self.steps)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=self.device)
        for part in ids.split(self.micro):
            loss = self.loss(part) / (64 * self.shape.length)
            loss.backward()
            total += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 1, error_if_nonfinite=True
        )
        if not math.isfinite(total.item()):
            raise ValueError("nonfinite loss")
        self.optimizer.step()
        if self.api:
            self.api.synchronize()
        secs = time.monotonic() - start
        memory = 0
        if self.device == "cuda":
            memory = torch.cuda.max_memory_allocated()
        if self.device == "mps":
            memory = torch.mps.driver_allocated_memory()
        return {
            "step": n,
            "batch": sha256(raw).hexdigest(),
            "lr": lr,
            "loss": total.item(),
            "norm": norm.item(),
            "seconds": secs,
            "memory_bytes": memory,
            "input_seconds": input_seconds,
            "reserved_bytes": torch.cuda.max_memory_reserved()
            if self.device == "cuda"
            else None,
        }

    def state_hashes(self):
        opt = self.optimizer
        return digest(self.model.parameters()), digest(
            v
            for s in opt.state.values()
            for v in s.values()
            if isinstance(v, torch.Tensor)
        )

    def save(self, path: Path, arm: str, history: list, scores: dict):
        start = time.monotonic()
        n = len(history)
        save_checkpoint(
            path,
            {
                "config": self.config,
                "arm": arm,
                "step": n,
                "cursors": counts(arm, n, self.steps),
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "rng": torch.get_rng_state(),
                "device_rng": self.api.get_rng_state() if self.api else None,
                "history": history,
                "scores": scores,
                "hashes": self.state_hashes(),
            },
        )

        self.timing("save", start, file=path.name, position=n)

    def restore(self, path: Path, arm: str):
        start = time.monotonic()
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        n = state["step"]
        branch = arm == "C" and state["arm"] == "A" and n == 3 * self.steps // 4
        if state["config"] != self.config or (state["arm"] != arm and not branch):
            raise ValueError("wrong checkpoint or configuration")
        if (
            not n
            or n != len(state["history"])
            or state["cursors"] != counts(arm, n, self.steps)
        ):
            raise ValueError("invalid checkpoint position")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if self.api:
            self.api.set_rng_state(state["device_rng"])
        if self.state_hashes() != state["hashes"]:
            raise ValueError("checkpoint failed verification")
        verify_batches(self.streams, arm, state["history"], self.steps)
        self.timing("restore", start, file=path.name, position=n)
        return state["history"], state["scores"]

    def run(self, arm: str, until: int):
        self.setup()
        prefix = 3 * self.steps // 4
        path = self.out / f"{arm}.pt"
        parent = self.out / "parent.pt"
        if path.exists() or arm == "C":
            history, scores = self.restore(path if path.exists() else parent, arm)
        else:
            history, scores = [], {0: self.score()}
        if len(history) > until:
            raise ValueError("checkpoint past requested stop")
        for n in range(len(history) + 1, until + 1):
            row = self.update(arm, n)
            if arm == "A" and n == 2:
                expected = self.state_hashes()
                history, scores = self.restore(path, arm)
                replay = self.update(arm, n)
                if self.state_hashes() != expected or any(
                    row[k] != replay[k] for k in ("batch", "lr", "loss", "norm")
                ):
                    raise ValueError("restart did not reproduce update 2")
                row["replay_ok"] = True
            history.append(row)
            if n in (prefix, self.steps):
                scores[n] = self.score()
            if arm == "A" and n == prefix:
                self.save(parent, arm, history, scores)
            if n % 32 == 0 or n in (1, until, prefix):
                self.save(path, arm, history, scores)
            print(json.dumps({"arm": arm, **row}), flush=True)
        self.guard()
        if until == self.steps:
            verify_batches(self.streams, arm, history, self.steps)
            end = counts(arm, until, self.steps)
            report = {
                "config": self.config,
                "arm": arm,
                "cursors": end,
                "validation_bytes": self.sizes,
                "validation": scores,
                "updates": history,
                "hashes": self.state_hashes(),
                "streams": [
                    sha256(stream[:n]).hexdigest()
                    for stream, n in zip(self.streams, end, strict=True)
                ],
            }
            (self.out / f"{arm}.json").write_text(json.dumps(report, indent=2) + "\n")


def verify_batches(streams, arm, history, steps):
    offsets = [0] * len(streams)
    for i, record in enumerate(history):
        quotas = (
            STEADY
            if arm == "B"
            else LATE
            if arm == "C" and i >= steps * 3 // 4
            else EARLY
        )
        h = sha256()
        for k, n in enumerate(quotas):
            h.update(streams[k][offsets[k] : offsets[k] + n])
            offsets[k] += n
        if (
            record["step"] != i + 1
            or record["batch"] != h.hexdigest()
            or record["lr"] != rate(i + 1, steps)
        ):
            raise ValueError(
                f"{arm} update {i + 1} differs from scheduled blocks or rate"
            )
    if tuple(offsets) != counts(arm, len(history), steps):
        raise ValueError("cursor mismatch")


def compare(out: Path):
    a, b, c = [json.loads((out / f"{arm}.json").read_bytes()) for arm in "ABC"]
    prefix = 3 * a["config"]["steps"] // 4
    if a["config"] != b["config"] or a["config"] != c["config"]:
        raise ValueError("configuration changed")
    if a["updates"][:prefix] != c["updates"][:prefix] or b["streams"] != c["streams"]:
        raise ValueError("source order mismatch")
    if not a["updates"][1].get("replay_ok"):
        raise ValueError("missing replay")
    print(
        "Verified A/C prefix, exact update 2 replay and B/C ordered streams.",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=["cuda", "mps"], required=True)
    parser.add_argument("--micro", type=int, default=1)
    parser.add_argument(
        "--native-gqa",
        action="store_true",
        help="use CUDA SDPA grouped-query attention",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--until", type=int, help="stop after this many A updates for a pilot"
    )
    parser.add_argument(
        "--export", choices=list("ABC"), help="export one completed arm locally"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA with BF16 required")
    else:
        if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            raise RuntimeError("disable Metal fallback")
        torch.mps.set_per_process_memory_fraction(0.40)
    torch.use_deterministic_algorithms(True)
    meta = json.loads((args.data / "manifest.json").read_bytes())
    if meta["steps"] not in (512, 4096, 16384) or meta["bpe"]["vocab"] not in (
        16384,
        32768,
    ):
        raise ValueError("unsupported experiment")
    shape = replace(Shape(), vocab=meta["bpe"]["vocab"], length=BLOCK)
    runner = Runner(
        args.data, args.out, args.device, args.micro, shape, native_gqa=args.native_gqa
    )
    if args.export:
        from export import export_model

        runner.setup()
        history, _ = runner.restore(args.out / f"{args.export}.pt", args.export)
        if len(history) != runner.steps:
            raise ValueError("incomplete run")
        export_model(
            runner.model.cpu(), shape, runner.tok, args.out / f"model-{args.export}"
        )
        return
    if args.until is not None and not 1 <= args.until <= runner.steps:
        raise ValueError("invalid stop")
    if args.resume:
        if not (args.out / "A.pt").is_file():
            raise ValueError("missing checkpoint")
    else:
        args.out.mkdir(parents=True)
    print(json.dumps(runner.config), flush=True)
    if args.until:
        runner.run("A", args.until)
    else:
        for arm in "ABC":
            runner.run(arm, runner.steps)
        compare(args.out)


if __name__ == "__main__":
    main()
