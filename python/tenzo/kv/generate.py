"""Autoregressive generation with compressed KV caches using the tenzo.kv u<L> grid.

`QuantizedKVCache` is a Hugging Face `DynamicCache` whose `update` quantizes only the *new*
key/value tokens once and stores the already quantized (dequantized) tensors.  Subsequent
decode steps append new quantized tokens to that stored cache and never re-quantize the saved
tokens.  The attention path is the ordinary tenzo_kv attention with `state.hook = None`, so it
reads exactly the tensors returned by the cache.

The u<L> quantizer is the same operation as `scripts/bits_measure.py::MainHook._u`:
per-token, per-head randomized Hadamard rotation (seed 0), groups of 32 channels, asymmetric
uniform grid with L levels (min and scale not compressed), inverse rotation.  Weights and
activations follow the HFRunner regime passed by the caller.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
from transformers.cache_utils import DynamicCache

from . import schemes

G = 32


class UQuantizer:
    """u<L> quantizer applied independently to each new K/V token, in fp32."""

    def __init__(self, levels: int):
        assert levels >= 2
        self.levels = int(levels)
        self.n = float(levels - 1)
        self.calls = 0
        self.tokens = 0

    def _q(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        xf = x.float()
        R = schemes.hadamard_like(xf)
        y = xf @ R
        shp = y.shape
        d = shp[-1]
        assert d % G == 0, f"head dim {d} is not a multiple of {G}"
        yg = y.reshape(*shp[:-1], d // G, G)
        lo = yg.amin(-1, keepdim=True)
        hi = yg.amax(-1, keepdim=True)
        s = ((hi - lo) / self.n).clamp(min=1e-8)
        q = torch.minimum(torch.round((yg - lo) / s).clamp(min=0), torch.tensor(self.n, device=yg.device, dtype=yg.dtype)) * s + lo
        return (q.reshape(shp) @ R.T).to(orig)

    def __call__(self, k: torch.Tensor, v: torch.Tensor, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        self.calls += 1
        self.tokens += int(k.shape[-2])
        return self._q(k), self._q(v)


def make_quantizer(scheme: str):
    """None for uncompressed generation; UQuantizer for 'u<L>' schemes of bits_measure.py."""
    if scheme in ("fp", "fp32", "eager", "none", None):
        return None
    if scheme.startswith("u") and scheme[1:].isdigit():
        return UQuantizer(int(scheme[1:]))
    raise ValueError(f"generation supports fp and u<L> schemes, got {scheme!r}")


class QuantizedKVCache(DynamicCache):
    """DynamicCache that quantizes each newly appended key/value token exactly once."""

    def __init__(self, config=None, quantizer=None):
        super().__init__(config=config)
        self.quantizer = quantizer
        self.updates: list[int] = []

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if self.quantizer is not None:
            key_states, value_states = self.quantizer(key_states, value_states, layer_idx)
        self.updates.append(int(key_states.shape[-2]))
        return super().update(key_states, value_states, layer_idx, cache_kwargs)


def ensure_tenzo_attention(model) -> None:
    """Switch the model to tenzo_kv attention with no hook (the cache owns quantization)."""
    from .attention import ATTN_NAME, KVState, attach, attention_modules

    mods = attention_modules(model)
    if not mods or not hasattr(mods[0], "_tenzo_kv") or mods[0]._tenzo_kv is None:
        attach(model, KVState(hook=None))
    for m in mods:
        if getattr(m, "_tenzo_kv", None) is None:
            m._tenzo_kv = KVState(hook=None)
        m._tenzo_kv.hook = None
        m._tenzo_kv.masks = None
    model.set_attn_implementation(ATTN_NAME)


def left_pad_batch(seqs: list[list[int]], pad_id: int, device=None):
    """Left-pad a batch of token id lists; returns (input_ids, attention_mask, position_ids)."""
    B = len(seqs)
    T = max(len(s) for s in seqs)
    ids = torch.full((B, T), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((B, T), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = torch.tensor(s, dtype=torch.long, device=device)
        mask[i, T - len(s):] = 1
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    return ids, mask, pos


@torch.no_grad()
def prefill_logits(runner, input_ids: torch.Tensor, scheme: str = "fp", attention_mask=None, position_ids=None):
    """Teacher-forced prefill of one batch with a quantized cache; returns (logits, cache).

    Logits are computed through `runner.logits` (the same fp32 chunked LM head as bits_measure.py).
    """
    ensure_tenzo_attention(runner.model)
    q = make_quantizer(scheme)
    cache = QuantizedKVCache(config=runner.config, quantizer=q)
    out = runner.inner(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                       past_key_values=cache, use_cache=True)
    h = out.last_hidden_state
    logits = runner.logits(h)
    return logits, cache


def decode_step(runner, token_ids: torch.Tensor, cache, attention_mask=None, position_ids=None):
    """One cached decode step for token_ids [B, 1]; returns last-position logits [B, V]."""
    ensure_tenzo_attention(runner.model)
    out = runner.inner(input_ids=token_ids, attention_mask=attention_mask, position_ids=position_ids,
                       past_key_values=cache, use_cache=True)
    return runner.logits(out.last_hidden_state[:, -1:, :])[:, 0, :]


def _newline_token_ids(tokenizer, tokenizer_enc) -> set[int]:
    """All vocabulary ids whose single-token decoded form contains a newline (incl. '\n\n', '.\n')."""
    ids = set()
    try:
        vocab = tokenizer.get_vocab()
    except Exception:
        vocab = {}
    for tok, tid in vocab.items():
        if "\n" in tok or "Ċ" in tok or "<0x0A>" in tok:
            ids.add(int(tid))
    # also test common newline fragments through the tokenizer itself
    for frag in ("\n", "\n\n", ".\n", ":\n", "!\n", "?\n", "\n ", " \n"):
        try:
            for tid in tokenizer_enc(frag, add_special_tokens=False):
                if tokenizer is not None and "\n" in tokenizer.decode([tid], skip_special_tokens=False):
                    ids.add(int(tid))
        except Exception:
            pass
    return ids


@torch.no_grad()
def generate_batch(runner, tokenizer, prompts: list[list[int]], scheme: str = "fp",
                   max_new_tokens: int = 256, batch_size: int = 1,
                   stop_on_newline: bool = True, eos_token_ids: Iterable[int] | None = None,
                   pad_id: int | None = None):
    """Batched greedy generation with `scheme`; returns a list of per-prompt result dicts.

    Each prompt is a list of token ids (BOS already included if the model expects it).  The
    loop stops on EOS, on a newline (when `stop_on_newline`), or at `max_new_tokens` tokens.
    The returned ids include a generated stop token if one was produced; `text` is decoded raw
    generated tokens with any trailing newline removed.  `truncated` is true when the limit,
    not a stop token, ended generation.
    """
    if eos_token_ids is None:
        eos_token_ids = []
    if isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]
    eos = set(int(x) for x in eos_token_ids if x is not None)
    if not eos and tokenizer is not None and tokenizer.eos_token_id is not None:
        eos.add(int(tokenizer.eos_token_id))
    if pad_id is None:
        pad_id = tokenizer.pad_token_id if tokenizer is not None and tokenizer.pad_token_id is not None else (
            tokenizer.eos_token_id if tokenizer is not None and tokenizer.eos_token_id is not None else 0)
    nl_cache: dict[int, bool] = {}
    def has_newline(tok: int) -> bool:
        if not stop_on_newline or tokenizer is None:
            return False
        if tok in nl_cache:
            return nl_cache[tok]
        try:
            v = "\n" in tokenizer.decode([tok], skip_special_tokens=False)
        except Exception:
            v = False
        nl_cache[tok] = v
        return v
    results = []
    for b0 in range(0, len(prompts), batch_size):
        batch = [list(p) for p in prompts[b0:b0 + batch_size]]
        B = len(batch)
        ids, mask, pos = left_pad_batch(batch, pad_id, device=runner.device)
        q = make_quantizer(scheme)
        cache = QuantizedKVCache(config=runner.config, quantizer=q)
        ensure_tenzo_attention(runner.model)
        out = runner.inner(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True)
        logits = runner.logits(out.last_hidden_state[:, -1:, :])[:, 0, :]
        gen_ids = [[] for _ in range(B)]
        stopped = [False] * B
        stop_reason = ["max"] * B
        for step in range(max_new_tokens):
            nxt = logits.argmax(-1)
            # pick the token for each row; finished rows use pad
            for i in range(B):
                if stopped[i]:
                    continue
                tok = int(nxt[i].item())
                gen_ids[i].append(tok)
                if tok in eos:
                    stopped[i] = True
                    stop_reason[i] = "eos"
                elif has_newline(tok):
                    stopped[i] = True
                    stop_reason[i] = "newline"
            if all(stopped):
                break
            if step == max_new_tokens - 1:
                break
            tok_tensor = torch.tensor([[gen_ids[i][-1] if gen_ids[i] else pad_id] for i in range(B)],
                                      dtype=torch.long, device=runner.device)
            mask = torch.cat([mask, torch.ones((B, 1), dtype=mask.dtype, device=mask.device)], dim=1)
            # position of the token just fed as input = number of real prompt tokens + step
            next_pos = mask.sum(-1, keepdim=True) - 1
            out = runner.inner(input_ids=tok_tensor, attention_mask=mask, position_ids=next_pos,
                               past_key_values=cache, use_cache=True)
            logits = runner.logits(out.last_hidden_state[:, -1:, :])[:, 0, :]
        for i in range(B):
            raw_ids = gen_ids[i]
            raw_text = tokenizer.decode(raw_ids, skip_special_tokens=True) if tokenizer is not None else ""
            text = raw_text.split("\n")[0] if stop_on_newline else raw_text
            results.append(dict(ids=raw_ids, text=text, raw_text=raw_text,
                                truncated=stop_reason[i] == "max", stop=stop_reason[i]))
    return results


def newline_or_eos(ids, eos, nl_ids, stop_on_newline):
    if not ids:
        return "none"
    last = ids[-1]
    if last in eos:
        return "eos"
    if stop_on_newline and nl_ids and last in nl_ids:
        return "newline"
    return "max"
