#!/usr/bin/env python3
"""CPU check: tenzo.kv.generate.UQuantizer and bits_measure.MainHook._u quantize identically.

Own analysis script for the D-A17 prefill KL investigation; does not modify production code.
Both paths are called on the same post-RoPE K/V-shaped tensor [1, 8 kv heads, T, 128].
"""
from __future__ import annotations

import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

import bits_measure as BM  # noqa: E402
from tenzo.kv import generate as GEN  # noqa: E402


def main():
    torch.manual_seed(0)
    ok = True
    for scheme in ("u16", "u8"):
        levels = int(scheme[1:])
        hook = BM.MainHook([scheme], "cpu")
        quant = GEN.UQuantizer(levels)
        for t in (17, 509, 1012):
            for dtype in (torch.float32, torch.bfloat16):
                for kind in ("k", "v"):
                    x = torch.randn(1, 8, t, 128, dtype=dtype)
                    # Hook path receives key.float() from attention_forward; cache path gets the model-dtype tensor.
                    ref = hook._u(x.float()) if dtype == torch.float32 else hook._u(x.float()).to(dtype)
                    got = quant._q(x)
                    diff = float((ref.float() - got.float()).abs().max())
                    same = torch.equal(ref, got)
                    print(f"{scheme} T={t:4d} {str(dtype):15s} {kind} equal={same} maxdiff={diff:.3e}")
                    ok = ok and same
    print("PASS: MainHook._u and UQuantizer._q are bitwise identical on CPU" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
