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

  hada  (amendment B-A3) the attention rotation that the pinned engine applies by default to a QUANTIZED cache (src/llama-kv-cache.cpp:302-345, src/llama-graph.cpp:3549-3556,
        :3598-3600; the op is the FWHT of ggml/src/ggml-cpu/ops.cpp:12839-12913: x * (1.0f/sqrtf(n)), then butterflies len = 1, 2, 4, ..., (u+v, u-v), in fp32, on consecutive
        chunks of n channels): K with n = n_rot_k(head_dim) (64, doubled while head_dim % (2n) == 0), V with n = 64; each only if its type is q8_0/q4_0.

Flags (K only unless said): `rot` quantizes in the randomized Hadamard basis of S3 (K_hat = Q(K R) R^T); `norm` permutes the channels of a head to the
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
TYPES = ("f16", "q8_0", "q4_0", "q5_0")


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


def ggml_q5_0(x: torch.Tensor) -> torch.Tensor:
    """quantize_row_q5_0_ref: q4_0 with 32 levels (d = max / -16, code min(31, trunc(x * id + 16.5)))."""
    x = x.float()
    b = _blocks(x)
    d = b.gather(-1, b.abs().argmax(-1, keepdim=True)) / -16.0
    inv = torch.where(d != 0, d.new_full(d.shape, 1.0) / d, torch.zeros_like(d))
    q = torch.trunc(b * inv + 16.5).clamp(max=31.0)
    return ((q - 16.0) * _fp16(d)).reshape(x.shape)


def ggml_q8_0(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    b = _blocks(x)
    mx = b.abs().amax(-1, keepdim=True)
    d = mx / 127.0
    # NOT `127.0 / mx`: Tensor.__rtruediv__ computes reciprocal(mx) * 127 (two roundings); C computes one fp32 division 127.f / max
    inv = torch.where(mx != 0, mx.new_full(mx.shape, 127.0) / mx, torch.zeros_like(mx))
    q = torch.round(b * inv)  # round half to even (_MM_ROUND_NEAREST)
    return (q * _fp16(d)).reshape(x.shape)


QUANT = {"f16": ggml_f16, "q8_0": ggml_q8_0, "q4_0": ggml_q4_0, "q5_0": ggml_q5_0}


def norm_perm(d: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(perm, inverse) of the llama.cpp NORM-rope channel order of one head: perm[2i] = i, perm[2i+1] = i + d/2."""
    assert d % 2 == 0
    perm = torch.stack([torch.arange(d // 2), torch.arange(d // 2) + d // 2], dim=1).reshape(-1)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(d)
    return perm, inv


def fwht(x: torch.Tensor, n: int) -> torch.Tensor:
    """ggml's CPU Walsh-Hadamard transform (ggml_compute_forward_fwht_impl, ops.cpp:12839) on consecutive chunks of n channels of the last dimension, fp32.
    Same operations in the same order, so the result is bit-identical (each butterfly stage is elementwise)."""
    assert n >= 2 and n & (n - 1) == 0 and x.shape[-1] % n == 0
    shp = x.shape
    y = x.float().reshape(-1, n)
    scale = torch.tensor(1.0, dtype=torch.float32, device=x.device) / torch.sqrt(torch.tensor(float(n), dtype=torch.float32, device=x.device))  # 1.0f / sqrtf((float) n)
    y = y * scale
    ln = 1
    while ln < n:
        y = y.reshape(-1, n // (2 * ln), 2, ln)
        u, v = y[:, :, 0, :], y[:, :, 1, :]
        y = torch.stack((u + v, u - v), dim=2)
        ln *= 2
    return y.reshape(shp)


def n_rot_k(head_dim: int) -> int:
    """llama-kv-cache.cpp:311-335: 0 unless head_dim % 64 == 0, else 64 doubled while head_dim % (2n) == 0."""
    if head_dim % 64:
        return 0
    n = 64
    while head_dim % (2 * n) == 0:
        n *= 2
    return n


def n_rot_v(head_dim: int) -> int:
    """llama-kv-cache.cpp:322-343: 64 if head_dim % 64 == 0 (the doubling loop for V is commented out in the pin)."""
    return 64 if head_dim % 64 == 0 else 0


def _hada_quant(q, x: torch.Tensor, n: int) -> torch.Tensor:
    return fwht(q(fwht(x, n)), n) if n else q(x)


def k_function(ktype: str, rot: bool = False, norm: bool = False, hada: bool = False):
    assert not (rot and norm), "rot and norm are not combined (PLAN section 2)"
    assert not (hada and rot), "hada and rot are not combined (B-A3)"
    q = QUANT[ktype]
    if hada:
        quantized = ktype != "f16"  # the engine rotates only a quantized cache (llama-kv-cache.cpp:314)

        def fh(k):
            k = k.float()
            n = n_rot_k(k.shape[-1]) if quantized else 0
            if norm:
                perm, inv = norm_perm(k.shape[-1])
                perm, inv = perm.to(k.device), inv.to(k.device)
                return _hada_quant(q, k[..., perm], n)[..., inv]
            return _hada_quant(q, k, n)

        return fh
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


def v_function(vtype: str, hada: bool = False):
    q = QUANT[vtype]
    if hada and vtype != "f16":
        return lambda v: _hada_quant(q, v.float(), n_rot_v(v.shape[-1]))
    return q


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
    for kt, vt in itertools.product(TYPES, TYPES):  # amendment B-A3: the engine's attention rotation
        for flags in (("hada",), ("hada", "norm")):
            name = ":".join(("ggml", kt, vt) + flags)
            desc = f"llama.cpp cache types K={kt} V={vt} + the engine's attention rotation (Hadamard)" + (" + norm order" if "norm" in flags else "")
            schemes.register(name, (k_function(kt, norm="norm" in flags, hada=True), v_function(vt, hada=True), False, 0, 0, desc))
    schemes.register("cmp:uint4:f16", (schemes.int4_g32, ggml_f16, False, 0, 0, "K INT4 asymmetric min-max g=32 (S9's quantizer), V f16"))

    def _uint4_norm(k):  # the same quantizer on the blocks of the llama.cpp cache of a NORM-rope architecture (amendment B-A2)
        k = k.float()
        perm, inv = norm_perm(k.shape[-1])
        perm, inv = perm.to(k.device), inv.to(k.device)
        return schemes.int4_g32(k[..., perm])[..., inv]

    schemes.register("cmp:uint4:f16:norm", (_uint4_norm, ggml_f16, False, 0, 0, "K INT4 asymmetric min-max g=32 on the NORM-permuted channel order, V f16"))


_register_all()
