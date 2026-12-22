"""Architecture-independent KV fake-quantization through the Hugging Face attention interface.

`register()` adds the attention implementation "tenzo_kv" to `ALL_ATTENTION_FUNCTIONS`. Models that route attention
through that registry (Llama, Mistral, Qwen2, OLMo2, Gemma and others) call it with post-RoPE Q, K and V, so no
model-specific code is needed. It is also registered in `ALL_MASK_ATTENTION_FUNCTIONS` with the eager mask: without
that second registration transformers builds no mask at all and attention silently stops being causal.

The KV state lives on the attention modules (`module._tenzo_kv`), so it is per model. Without a hook the function
computes exactly what HF's eager attention computes.

Rotations are applied to K and V, never to Q: K_hat = Q(K H) H^T, and H is orthogonal.
"""
from __future__ import annotations

import dataclasses
from typing import Callable

import torch
import torch.nn.functional as F

ATTN_NAME = "tenzo_kv"


@dataclasses.dataclass
class KVState:
    hook: Callable | None = None      # hook(k, v, layer) -> (k_hat, v_hat) or dict with alt tensors (see schemes)
    masks: list | None = None         # per-sequence alt masks (character-budget window)
    idx: int = 0                      # index of the sequence being processed, into `masks`
    observe: Callable | None = None   # optional diagnostic observer(module, q, k, k_hat, v_hat); no effect when None


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, n_kv, slen, head_dim = x.shape
    if n_rep == 1:
        return x
    x = x[:, :, None, :, :].expand(batch, n_kv, n_rep, slen, head_dim)
    return x.reshape(batch, n_kv * n_rep, slen, head_dim)


def attention_forward(module, query, key, value, attention_mask, dropout: float = 0.0, scaling=None, softcap=None,
                      sliding_window=None, **kwargs):
    """query [B,H,T,D], key/value [B,Hkv,S,D] (post-RoPE). `sliding_window` needs no code here: it is in the mask."""
    assert not dropout, "tenzo_kv attention is for evaluation only"
    if scaling is None:
        scaling = module.head_dim ** -0.5
    state: KVState | None = getattr(module, "_tenzo_kv", None)
    hook = None if state is None else state.hook
    n_rep = module.num_key_value_groups

    def scores(k):
        s = torch.matmul(query, k.transpose(2, 3)) * scaling
        if softcap is not None:
            s = torch.tanh(s / softcap) * softcap
        return s

    def softmax(s, key_len):
        if attention_mask is not None:
            s = s + attention_mask[:, :, :, :key_len]
        return F.softmax(s, dim=-1, dtype=torch.float32).to(query.dtype)

    if hook is None:
        k, v = repeat_kv(key, n_rep), repeat_kv(value, n_rep)
        p = softmax(scores(k), k.shape[-2])
        return torch.matmul(p, v).transpose(1, 2).contiguous(), p

    # recent / sink / group masks are relative to the query position, so queries and keys must cover the same tokens
    assert query.shape[2] == key.shape[2], "KV schemes need a full forward (no KV cache)"
    res = hook(key.float(), value.float(), module.layer_idx)
    if state is not None and state.observe is not None:
        if isinstance(res, dict):
            state.observe(module, query.float(), key.float(), res["k"].float(), res["v"].float())
        else:
            state.observe(module, query.float(), key.float(), res[0].float(), res[1].float())
    dt = query.dtype
    if isinstance(res, dict):
        k_main, v_main = repeat_kv(res["k"].to(dt), n_rep), repeat_kv(res["v"].to(dt), n_rep)
        k_alt, v_alt = repeat_kv(res["k_alt"].to(dt), n_rep), repeat_kv(res["v_alt"].to(dt), n_rep)
        m = res["alt_mask"][None, None]
        sc = scores(k_main)
        sc_alt = scores(k_alt)
        p = softmax(torch.where(m, sc_alt, sc), k_main.shape[-2])
        mf = m.to(p.dtype)
        out = torch.matmul(p * (1.0 - mf), v_main) + torch.matmul(p * mf, v_alt)
        return out.transpose(1, 2).contiguous(), p

    kh, vh = repeat_kv(res[0].to(dt), n_rep), repeat_kv(res[1].to(dt), n_rep)
    p = softmax(scores(kh), kh.shape[-2])
    return torch.matmul(p, vh).transpose(1, 2).contiguous(), p


def register() -> None:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS.register(ATTN_NAME, attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(ATTN_NAME, eager_mask)


def attention_modules(model) -> list:
    return [m for m in model.modules()
            if m.__class__.__name__.endswith("Attention") and hasattr(m, "layer_idx")]


def attach(model, state: KVState) -> None:
    """Point every attention layer of `model` at `state` and switch the model to the tenzo_kv implementation."""
    register()
    mods = attention_modules(model)
    n_layers = model.config.get_text_config().num_hidden_layers
    assert len(mods) == n_layers, f"expected {n_layers} self-attention layers, found {len(mods)}"
    for m in mods:
        m._tenzo_kv = state
    model.set_attn_implementation(ATTN_NAME)
    assert model.config.get_text_config()._attn_implementation == ATTN_NAME, "the model did not accept tenzo_kv"
