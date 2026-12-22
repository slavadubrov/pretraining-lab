"""Fit one paragraph twice, with a correct shift and a copy objective."""

import hashlib
import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

FIXTURE = Path(__file__).parent / "data/paragraphs.json"
SEED = 42
STEPS = (0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64)


class Decoder(nn.Module):
    def __init__(self, vocab: int, length: int) -> None:
        super().__init__()
        self.token = nn.Embedding(vocab, 32)
        self.position = nn.Embedding(length, 32)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(32, 4, 64, dropout=0, batch_first=True)
            for _ in range(2)
        )
        self.output = nn.Linear(32, vocab)

    def forward(self, x: Tensor, *, causal: bool = True) -> Tensor:
        length = x.size(1)
        h = self.token(x) + self.position(torch.arange(length))
        blocked = torch.ones(length, length, dtype=torch.bool).triu(1)
        for layer in self.layers:
            h = layer(h, src_mask=blocked if causal else None)
        return self.output(h)


def examples() -> tuple[list[str], Tensor, list[Tensor]]:
    texts = json.loads(FIXTURE.read_text(encoding="utf-8"))
    vocab = ["<eos>", *sorted(set(texts["train"].split()))]

    def encode(text: str) -> Tensor:
        return torch.tensor([[vocab.index(t) for t in text.split()] + [0]])

    return vocab, encode(texts["train"]), [encode(t) for t in texts["validation"]]


def loss(model: Decoder, ids: Tensor, copy: bool = False) -> Tensor:
    x = ids[:, :-1]
    y = x if copy else ids[:, 1:]
    return F.cross_entropy(model(x)[0], y[0], reduction="sum")


@torch.no_grad()
def check_mask(model: Decoder, x: Tensor) -> dict[str, float]:
    changed = x.clone()
    changed[0, -1] = 0
    deltas = {}
    for causal in (True, False):
        diff = model(x, causal=causal) - model(changed, causal=causal)
        deltas["causal" if causal else "unmasked"] = float(diff[:, :-1].abs().max())
    if deltas["causal"] > 1e-6 or deltas["unmasked"] <= 1e-6:
        raise ValueError(f"Future-token perturbation check failed: {deltas}")
    return deltas


def run(copy: bool) -> dict:
    torch.manual_seed(SEED)
    vocab, train, validation = examples()
    n = train.numel() - 1
    count = sum(t.numel() - 1 for t in validation)
    model = Decoder(len(vocab), n)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0)
    prefix = train[:, :5]
    result = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_targets": n,
        "validation_targets": count,
        "mask_max_delta": check_mask(model, prefix),
        "measurements": [],
    }
    for step in range(STEPS[-1] + 1):
        objective = loss(model, train, copy) / n
        if not torch.isfinite(objective):
            raise ValueError(f"Nonfinite loss at update {step}")
        if step in STEPS:
            with torch.no_grad():
                probs = model(prefix)[0, -1].softmax(-1)
                result["measurements"].append(
                    {
                        "step": step,
                        "objective": float(objective),
                        "next_train": float(loss(model, train) / n),
                        "next_validation": float(
                            sum(loss(model, t) for t in validation) / count
                        ),
                        "p_depends": float(probs[vocab.index("depends")]),
                        "top": vocab[int(probs.argmax())],
                    }
                )
        if step < STEPS[-1]:
            opt.zero_grad()
            objective.backward()
            opt.step()
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = {
        "torch": torch.__version__,
        "seed": SEED,
        "fixture_sha256": hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
        "vocab": examples()[0],
        "shifted": run(False),
        "unshifted": run(True),
    }
    print(json.dumps(report, indent=2))
