"""Export a lab decoder and byte BPE for offline use with Transformers."""

from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from pilot import Decoder, Shape
from tokenizer import SPECIAL


@torch.no_grad()
def export_model(
    model: Decoder, shape: Shape, tokenizer: Tokenizer, destination: Path
) -> None:
    if model.shape != shape:
        raise ValueError("decoder shape does not match export configuration")
    if tokenizer.get_vocab_size() != shape.vocab or [
        tokenizer.token_to_id(piece) for piece in SPECIAL
    ] != [0, 1, 2]:
        raise ValueError("unexpected vocabulary size or control IDs")
    destination.mkdir(parents=True)
    config = LlamaConfig(
        vocab_size=shape.vocab,
        hidden_size=shape.width,
        intermediate_size=shape.hidden,
        num_hidden_layers=shape.layers,
        num_attention_heads=shape.query,
        num_key_value_heads=shape.kv,
        max_position_embeddings=shape.length,
        rms_norm_eps=1e-5,
        tie_word_embeddings=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    exported = LlamaForCausalLM(config)
    exported.model.embed_tokens.weight.copy_(model.embed.weight)
    exported.model.norm.weight.copy_(model.norm.weight)
    for src, dst in zip(model.layers, exported.model.layers, strict=True):
        dst.input_layernorm.weight.copy_(src.pre.weight)
        dst.post_attention_layernorm.weight.copy_(src.post.weight)
        q, k, v = src.qkv.weight.split(src.sizes)
        dst.self_attn.q_proj.weight.copy_(q)
        dst.self_attn.k_proj.weight.copy_(k)
        dst.self_attn.v_proj.weight.copy_(v)
        dst.self_attn.o_proj.weight.copy_(src.out.weight)
        gate, value = src.up.weight.chunk(2)
        dst.mlp.gate_proj.weight.copy_(gate)
        dst.mlp.up_proj.weight.copy_(value)
        dst.mlp.down_proj.weight.copy_(src.down.weight)
    exported.save_pretrained(destination, safe_serialization=True)
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        split_special_tokens=True,
        pad_token=SPECIAL[0],
        bos_token=SPECIAL[1],
        eos_token=SPECIAL[2],
        model_max_length=shape.length,
    ).save_pretrained(destination)
