"""Check a local C export against FP32 training weights on CPU, offline."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pilot import Decoder, Shape
from prepare_mix import NAMES, checksum
from tokenizer import PROBES, encode, load_bpe
from train_mix import digest


@torch.no_grad()
def check(data: Path, run: Path):
    state = torch.load(run / "C.pt", map_location="cpu", weights_only=True, mmap=True)
    config = state["config"]
    shape = Shape(**config["shape"])
    if state["arm"] != "C" or state["step"] != config["steps"]:
        raise ValueError("incomplete C checkpoint")
    if checksum(data / "manifest.json") != config["manifest"]:
        raise ValueError("wrong data")
    hashes = json.loads((data / "manifest.json").read_bytes())["sha256"]
    for name in ("validation.json", "tokenizer.json"):
        if checksum(data / name) != hashes[name]:
            raise ValueError(f"{name} checksum")
    ref = Decoder(shape).eval()
    ref.load_state_dict(state["model"])
    if digest(ref.parameters()) != state["hashes"][0]:
        raise ValueError("model digest mismatch")
    tok = load_bpe(data / "tokenizer.json")
    folder = run / "model-C"
    reader = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False, use_safetensors=True
    ).eval()
    if (reader.pad_token_id, reader.bos_token_id, reader.eos_token_id) != (0, 1, 2):
        raise ValueError("control IDs")
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise ValueError("untied output projection")
    for text in PROBES:
        ids = reader.encode(text, add_special_tokens=False)
        if (
            ids != encode(tok, text)
            or reader.decode(ids, clean_up_tokenization_spaces=False) != text
        ):
            raise ValueError("tokenizer mismatch")
    panel = json.loads((data / "validation.json").read_bytes())
    errors = {}
    for pool in NAMES:
        ids = torch.tensor([[2, *encode(tok, panel[pool][0])[:63]]])
        logits = model(ids, use_cache=False).logits
        expected = ref(ids)
        torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-4)
        errors[pool] = (logits - expected).abs().max().item()
    print(json.dumps({"probes": len(PROBES), "max_absolute_logit_error": errors}))
    for prompt in (
        "We estimate the diffusion coefficient by",
        "In the limit of low temperature, the",
        "The spectrum of a distant galaxy",
    ):
        ids = torch.tensor([[2, *reader.encode(prompt, add_special_tokens=False)]])
        generated = model.generate(
            ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=24
        )
        print(repr(reader.decode(generated[0], skip_special_tokens=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    check(args.data, args.run)
