"""The KV-cache storage formats of llama.cpp as `tenzo.kv` schemes (T54 bridge; PLAN: results/2026-12-19_ggmlbridge/PLAN.md).

Importing this module registers, with `schemes.register`, the names

    ggml:<K>:<V>[:rot][:prerope][:norm]     K, V in {f16, q8_0, q4_0}
    cmp:uint4:f16                           comparator: K INT4 asymmetric min-max (the quantizer of S9), V rounded through fp16

The primitives follow ggml at the pinned commit 7b923e60af99239b876f33c192b736623ab573cf, operation for operation in fp32:

  q4_0  quantize_row_q4_0_ref  (ggml/src/ggml-quants.c:110): blocks of 32 along the last dimension; d = max / -8 where max is the
        SIGNED element with the largest magnitude (first one on ties); id = d ? 1/d : 0; the scale is stored as fp16; code
        min(15, trunc(x * id + 8.5)); dequantization (q - 8) * fp16(d).
  q8_0  the x86 routine of ggml-cpu (ggml/src/ggml-cpu/arch/x86/quants.c:302), which is what the CPU KV cache write calls:
        d = max|x| / 127 stored as fp16; id = 127 / max|x| (NOT 1/d); code = round-half-to-even(x * id); dequantization code * fp16(d).
        (The portable quantize_row_q8_0_ref, ggml-quants.c:273, uses 1/d and half away from zero.)
  f16   round through fp16 (round to nearest even), as ggml_set_rows into an F16 cache.

Flags (K only): `rot` quantizes in the randomized Hadamard basis of S3 (K_hat = Q(K R) R^T); `norm` permutes the channels of a head to the
llama.cpp NORM-rope order before blocking (new channel 2i = HF channel i, 2i+1 = HF channel i + D/2: the order of the cache of the
`llama` architecture, whose converter permutes k_proj; Qwen2 uses NEOX, no permutation); `prerope` quantizes K before RoPE through a forward hook
on k_proj (installed by HFRunner.set_scheme). `rot` and `norm` are not combined.

All functions take any float tensor whose last dimension is a multiple of 32, compute in fp32 and return fp32.
"""
from __future__ import annotations

import itertools

import torch

from . import schemes

QK = 32
TYPES = ("f16", "q8_0", "q4_0")


def _blocks(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    assert d % QK == 0, f"last dimension {d} is not a multiple of {QK}"
    return x.reshape(*x.shape[:-1], d // QK, QK)


def _fp16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.float16).to(torch.float32)


def ggml_f16(x: torch.Tensor) -> torch.Tensor:
    return _fp16(x.float())


def ggml_q4_0(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    b = _blocks(x)
    idx = b.abs().argmax(-1, keepdim=True)  # first element of the largest magnitude (torch returns the first on ties)
    mx = b.gather(-1, idx)  # signed
    d = mx / -8.0
    inv = torch.where(d != 0, d.new_full(d.shape, 1.0) / d, torch.zeros_like(d))  # one fp32 division 1.0f / d
    q = torch.trunc(b * inv + 8.5).clamp(max=15.0)  # (int8_t)(x*id + 8.5f), MIN(15, .); the argument is >= 0.5
    return ((q - 8.0) * _fp16(d)).reshape(x.shape)


def ggml_q8_0(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    b = _blocks(x)
    mx = b.abs().amax(-1, keepdim=True)
    d = mx / 127.0
    # NOT `127.0 / mx`: Tensor.__rtruediv__ computes reciprocal(mx) * 127 (two roundings); C computes one fp32 division 127.f / max
    inv = torch.where(mx != 0, mx.new_full(mx.shape, 127.0) / mx, torch.zeros_like(mx))
    q = torch.round(b * inv)  # round half to even (_MM_ROUND_NEAREST)
    return (q * _fp16(d)).reshape(x.shape)


QUANT = {"f16": ggml_f16, "q8_0": ggml_q8_0, "q4_0": ggml_q4_0}


def norm_perm(d: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(perm, inverse) of the llama.cpp NORM-rope channel order of one head: perm[2i] = i, perm[2i+1] = i + d/2."""
    assert d % 2 == 0
    perm = torch.stack([torch.arange(d // 2), torch.arange(d // 2) + d // 2], dim=1).reshape(-1)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(d)
    return perm, inv


def k_function(ktype: str, rot: bool = False, norm: bool = False):
    assert not (rot and norm), "rot and norm are not combined (PLAN section 2)"
    q = QUANT[ktype]
    if rot:
        return lambda k: schemes.rotated(q, k.float())
    if norm:
        def f(k):
            k = k.float()
            perm, inv = norm_perm(k.shape[-1])
            perm, inv = perm.to(k.device), inv.to(k.device)
            return q(k[..., perm])[..., inv]

        return f
    return lambda k: q(k.float())


# names whose K is quantized by a k_proj forward hook (before RoPE) instead of by the attention hook: name -> function on [..., D]
_PREROPE: dict = {}


def prerope_fn(scheme: str):
    return _PREROPE.get(scheme)


def parse(scheme: str):
    """`ggml:q4_0:f16:rot` -> (ktype, vtype, flags set) or None if it is not a ggml scheme."""
    p = scheme.split(":")
    if len(p) < 3 or p[0] != "ggml":
        return None
    assert p[1] in TYPES and p[2] in TYPES, scheme
    return p[1], p[2], set(p[3:])


def _register_all() -> None:
    for kt, vt in itertools.product(TYPES, TYPES):
        for flags in ((), ("rot",), ("prerope",), ("norm",), ("rot", "prerope"), ("prerope", "norm")):
            name = ":".join(("ggml", kt, vt) + flags)
            kf = k_function(kt, rot="rot" in flags, norm="norm" in flags)
            vf = QUANT[vt]
            desc = f"llama.cpp cache types K={kt} V={vt}" + "".join(f" +{f}" for f in flags)
            if "prerope" in flags:
                _PREROPE[name] = kf
                schemes.register(name, (None, vf, False, 0, 0, desc))  # K left to the k_proj hook
            else:
                schemes.register(name, (kf, vf, False, 0, 0, desc))
    schemes.register("cmp:uint4:f16", (schemes.int4_g32, ggml_f16, False, 0, 0, "K INT4 asymmetric min-max g=32 (S9's quantizer), V f16"))

    def _uint4_norm(k):  # the same quantizer on the blocks of the llama.cpp cache of a NORM-rope architecture (amendment B-A2)
        k = k.float()
        perm, inv = norm_perm(k.shape[-1])
        perm, inv = perm.to(k.device), inv.to(k.device)
        return schemes.int4_g32(k[..., perm])[..., inv]

    schemes.register("cmp:uint4:f16:norm", (_uint4_norm, ggml_f16, False, 0, 0, "K INT4 asymmetric min-max g=32 on the NORM-permuted channel order, V f16"))


_register_all()
