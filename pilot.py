"""One-device pretraining timing probe. Generated IDs only, no corpus or model downloads."""

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class Shape:
    layers: int = 16
    width: int = 768
    query: int = 12
    kv: int = 4
    hidden: int = 2048
    vocab: int = 32768
    length: int = 2048
    batch: int = 64

    @property
    def parameters(self) -> int:
        w = self.width
        attention = 2 * w * (w + self.kv * (w // self.query))
        return (self.vocab + 1) * w + self.layers * (
            attention + 3 * self.hidden * w + 2 * w
        )


TINY = Shape(2, 128, 4, 2, 384, 512, 128, 2)


def rotate(x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    a, b = x.chunk(2, -1)
    return x * cosine + torch.cat((-b, a), -1) * sine


class Layer(nn.Module):
    def __init__(self, c: Shape):
        super().__init__()
        w = c.width
        self.dim = w // c.query
        self.groups = c.query // c.kv
        self.native_gqa = False
        self.sizes = (w, c.kv * self.dim, c.kv * self.dim)
        self.pre = nn.RMSNorm(w, eps=1e-5)
        self.qkv = nn.Linear(w, sum(self.sizes), bias=False)
        self.out = nn.Linear(w, w, bias=False)
        self.post = nn.RMSNorm(w, eps=1e-5)
        self.up = nn.Linear(w, 2 * c.hidden, bias=False)
        self.down = nn.Linear(c.hidden, w, bias=False)

    def forward(self, x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
        b, t, w = x.shape
        q, k, v = (
            z.view(b, t, -1, self.dim).transpose(1, 2)
            for z in self.qkv(self.pre(x)).split(self.sizes, dim=-1)
        )
        q = rotate(q, cosine, sine)
        k = rotate(k, cosine, sine)
        if not self.native_gqa:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)
        attn = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=self.native_gqa
        )
        x = x + self.out(attn.transpose(1, 2).reshape(b, t, w))
        gate, value = self.up(self.post(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * value)


class Decoder(nn.Module):
    def __init__(self, c: Shape):
        super().__init__()
        self.shape = c
        self.embed = nn.Embedding(c.vocab, c.width)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.layers))
        self.norm = nn.RMSNorm(c.width, eps=1e-5)
        dim = c.width // c.query
        angles = torch.outer(
            torch.arange(c.length), 10000 ** (-torch.arange(0, dim, 2) / dim)
        )
        self.register_buffer("cos", angles.cos().repeat(1, 2), persistent=False)
        self.register_buffer("sin", angles.sin().repeat(1, 2), persistent=False)
        assert sum(p.numel() for p in self.parameters()) == c.parameters

    def forward(self, ids: Tensor) -> Tensor:
        if ids.ndim != 2 or not 1 <= ids.size(1) <= self.shape.length:
            raise ValueError(f"expected batches with length 1 to {self.shape.length}")
        length = ids.size(1)
        cosine, sine = self.cos[:length], self.sin[:length]
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x, cosine, sine)
        return F.linear(self.norm(x), self.embed.weight)


def adam(model: Decoder) -> torch.optim.AdamW:
    groups = [
        {
            "params": [p for p in model.parameters() if p.ndim == ndim],
            "weight_decay": decay,
        }
        for ndim, decay in ((1, 0), (2, 0.1))
    ]
    return torch.optim.AdamW(groups, lr=3e-4, betas=(0.9, 0.95), foreach=False)


def check_update(device: str) -> dict:
    torch.manual_seed(42)
    ids = torch.randint(TINY.vocab, (TINY.batch, TINY.length + 1))
    model = Decoder(TINY)
    reference = []
    errors = {}
    for where in ("cpu", device):
        clone = Decoder(TINY)
        clone.load_state_dict(model.state_dict())
        clone.to(where)
        opt = adam(clone)
        logits = clone(ids[:, :-1].to(where))
        F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].to(where).flatten()).backward()
        grad = clone.embed.weight.grad.detach().cpu().clone()
        opt.step()
        outputs = (logits.detach().cpu(), grad, clone.embed.weight.detach().cpu())
        if not reference:
            reference.extend(outputs)
        else:
            for name, result, ref in zip(
                ("logits", "grad", "embedding"), outputs, reference, strict=True
            ):
                error = (result - ref).abs().max().item()
                errors[name] = error
                torch.testing.assert_close(result, ref, rtol=2e-4, atol=1e-4)
    return errors


def command(*args: str) -> str:
    return subprocess.check_output(args, timeout=5, text=True).strip()


def pressure() -> dict:
    if platform.system() == "Darwin":
        swaps = int(command("vm_stat").split("Swapouts:")[1].split(".")[0])
        return {
            "swapouts": swaps,
            "pressure": int(
                command("sysctl", "-n", "kern.memorystatus_vm_pressure_level")
            ),
        }
    with open("/proc/vmstat") as f:
        return {"swapouts": int(dict(line.split() for line in f)["pswpout"])}


def log(**fields) -> None:
    print(json.dumps(fields), flush=True)


def pilot(device: str, micro: int, long: bool) -> None:
    c = TINY if device == "cpu" else Shape()
    if micro < 1 or c.batch % micro:
        raise ValueError(f"microbatch must be a positive divisor of {c.batch}")
    if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        raise RuntimeError("Disable CPU fallback for an MPS measurement")
    api = getattr(torch, device)
    if not api.is_available():
        raise RuntimeError(f"{device} unavailable")
    if shutil.disk_usage(tempfile.gettempdir()).free < 4 * 2**30:
        raise RuntimeError("reserve 4 GiB free scratch")
    torch.set_num_threads(1)
    inventory = {}
    if platform.system() == "Darwin":
        inventory = {
            "chip": command("sysctl", "-n", "machdep.cpu.brand_string"),
            "memory": int(command("sysctl", "-n", "hw.memsize")),
            "macOS": platform.mac_ver()[0],
        }
    if device == "mps":
        torch.mps.set_per_process_memory_fraction(0.35)
        inventory["recommended_bytes"] = torch.mps.recommended_max_memory()
    if device == "cuda":
        inventory["gpu"] = torch.cuda.get_device_name()
    initial = pressure()
    deadline = time.monotonic() + (1200 if long else 360)

    def guard() -> dict:
        info = pressure()
        if info["swapouts"] > initial["swapouts"] or info.get("pressure", 1) != 1:
            raise RuntimeError(f"memory pressure or new swapouts: {info}")
        if time.monotonic() > deadline:
            raise TimeoutError("pilot time limit")
        return info

    log(
        device=device,
        torch=torch.__version__,
        python=platform.python_version(),
        **inventory,
        shape=asdict(c),
        parameters=c.parameters,
        microbatch=micro,
        dtype="float32",
        synthetic=True,
        compile=False,
        mps_fallback=False,
        seed=42,
        **guard(),
    )
    log(tiny_max_abs_error=check_update(device))
    torch.manual_seed(42)
    model = Decoder(c).to(device)
    assert all(p.device.type == device for p in model.parameters())
    opt = adam(model)
    ids = torch.randint(c.vocab, (c.batch, c.length + 1))
    peak = {"allocated": 0, "driver": 0}

    def sample() -> None:
        if device == "mps":
            peak["allocated"] = max(peak["allocated"], api.current_allocated_memory())
            peak["driver"] = max(peak["driver"], api.driver_allocated_memory())
        elif device == "cuda":
            peak["allocated"] = api.max_memory_allocated()
            peak["reserved"] = api.max_memory_reserved()

    api.synchronize()
    for window in range(4):
        start = time.perf_counter()
        for step in range(1, 257):
            opt.zero_grad(set_to_none=True)
            total = torch.zeros((), device=device)
            for batch in ids.split(micro):
                x = batch.to(device)
                logits = model(x[:, :-1])
                loss = F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten()) * (
                    micro / c.batch
                )
                sample()
                loss.backward()
                total += loss.detach()
                del loss, logits
            norm = nn.utils.clip_grad_norm_(
                model.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            api.synchronize()
            elapsed = time.perf_counter() - start
            sample()
            info = guard()
            if not math.isfinite(total.item()):
                raise FloatingPointError("nonfinite loss")
            if not long or window == 0 or elapsed >= 300:
                break
        log(
            phase="timed" if window else "warmup",
            window=window,
            updates=step,
            seconds=elapsed,
            targets_s=c.batch * c.length * step / elapsed,
            final_loss=total.item(),
            grad_norm=norm.item(),
            sampled_max_bytes=peak,
            **info,
        )
    guard()
    with tempfile.TemporaryFile() as f:
        start = time.perf_counter()
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict()}, f)
        f.flush()
        os.fsync(f.fileno())
        log(
            snapshot_bytes=f.tell(), save_seconds=time.perf_counter() - start, **guard()
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--micro", type=int, default=1)
    parser.add_argument(
        "--long", action="store_true", help="time three five-minute windows"
    )
    args = parser.parse_args()
    pilot(args.device, args.micro, args.long)
