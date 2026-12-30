#!/usr/bin/env python3
"""Run bits_measure.py with a diagnostic ULP perturbation of the u<L> grid step.

Variants:
  original  unchanged schemes.uniform_levels
  plus      grid step s multiplied by (1 + 2^-23) (one fp32 ULP above 1)
  minus     grid step s multiplied by (1 - 2^-23) (one fp32 ULP below 1)
  alt       per-group step multiplied by (1 +/- 2^-23), signs alternating in a
            random permutation of groups with seed 0 (exactly half + and half -)

The perturbation is applied only in the local process; production files are not changed.
Usage: python ulp_perturb_run.py VARIANT [bits_measure.py args...]
"""
from __future__ import annotations

import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import bits_measure as BM  # noqa: E402


def make_uniform(variant: str):
    if variant == "original":
        return BM.schemes.uniform_levels
    assert variant in ("plus", "minus", "alt"), variant
    ulp = 2.0 ** -23

    def uniform_levels(x, n):
        lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
        s = ((hi - lo) / n).clamp(min=1e-8)
        if variant == "plus":
            factor = torch.tensor(1.0 + ulp, dtype=s.dtype, device=s.device)
            s = s * factor
        elif variant == "minus":
            factor = torch.tensor(1.0 - ulp, dtype=s.dtype, device=s.device)
            s = s * factor
        else:
            shape = s.shape
            numel = s.numel()
            g = torch.Generator(device="cpu").manual_seed(0)
            perm = torch.randperm(numel, generator=g)
            alt = torch.tensor([1.0 if k % 2 == 0 else -1.0 for k in range(numel)], dtype=s.dtype)
            signs = torch.empty(numel, dtype=s.dtype)
            signs[perm] = alt
            factor = (1.0 + signs.view(shape).to(s.device) * ulp).to(s.dtype)
            s = s * factor
        return torch.minimum(torch.round((x - lo) / s).clamp(min=0), n) * s + lo

    return uniform_levels


def main():
    variant = sys.argv[1]
    BM.uniform_levels = make_uniform(variant)
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    BM.main()


if __name__ == "__main__":
    main()
