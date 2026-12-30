from dataclasses import replace

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from export import export_model
from pilot import TINY, Decoder
from tokenizer import PROBES, encode, fit_bpe


@torch.no_grad()
def test_short_inputs_are_causal():
    torch.manual_seed(42)
    model = Decoder(TINY)
    ids = torch.randint(TINY.vocab, (2, TINY.length))
    logits = model(ids)
    for n in (1, 7, TINY.length - 1):
        torch.testing.assert_close(model(ids[:, :n]), logits[:, :n])
    for n in (0, TINY.length + 1):
        with pytest.raises(ValueError, match="length"):
            model(torch.zeros((1, n), dtype=torch.long))


@torch.no_grad()
def test_offline_export_and_cached_generation(tmp_path):
    torch.manual_seed(42)
    model = Decoder(TINY)
    tok = fit_bpe([f"example {i}" for i in range(512)], TINY.vocab)
    tok.encode_special_tokens = True
    folder = tmp_path / "export"
    with pytest.raises(ValueError, match="shape"):
        export_model(model, replace(TINY, length=64), tok, folder)
    with pytest.raises(ValueError, match="vocabulary"):
        export_model(model, TINY, fit_bpe(["ab"], 260), folder)
    export_model(model, TINY, tok, folder)
    with pytest.raises(FileExistsError):
        export_model(model, TINY, tok, folder)

    reader = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    assert (reader.pad_token_id, reader.bos_token_id, reader.eos_token_id) == (0, 1, 2)
    for text in PROBES:
        ids = reader.encode(text, add_special_tokens=False)
        assert ids == encode(tok, text)
        assert (
            reader.decode(
                ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            == text
        )

    restored = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False, use_safetensors=True
    ).eval()
    assert restored.lm_head.weight is restored.model.embed_tokens.weight
    assert sum(p.numel() for p in restored.parameters()) == TINY.parameters
    # The continuous stream uses EOS as its document boundary. BOS stays reserved.
    prompt = torch.tensor(
        [[reader.eos_token_id, *reader.encode("example 42", add_special_tokens=False)]]
    )
    full = torch.randint(TINY.vocab, (1, TINY.length))
    for ids in (prompt, full):
        torch.testing.assert_close(
            restored(ids, use_cache=False).logits, model(ids), rtol=1e-4, atol=1e-4
        )
    actual = restored.generate(
        prompt, use_cache=True, do_sample=False, max_new_tokens=5
    )
    expected = prompt
    for _ in range(5):
        token = model(expected)[:, -1].argmax(-1, keepdim=True)
        expected = torch.cat((expected, token), dim=1)
        if token.item() == reader.eos_token_id:
            break
    assert torch.equal(actual, expected)
