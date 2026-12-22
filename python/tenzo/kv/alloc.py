"""Bits of the KV cache per layer: choose a level for K and V of every layer under a memory budget.

Pure numpy, no model. An element is (layer, "K" | "V"); its cost table kl[element][option] is measured elsewhere
(scripts/kv_alloc_measure.py). `allocate` minimizes the sum of the tables exactly, by dynamic programming over the total
number of bits, which works because every price is a multiple of `unit`.
"""
from __future__ import annotations

import math

import numpy as np

GROUP = 32
OVERHEAD = 32 / GROUP            # min and scale, fp16 each, per group of 32 elements
LEVELS = (2, 4, 8, 16, 32, 64, 256)
MEASURED = (2, 4, 8, 16, 64)


def price(level: int) -> float:
    """Stored bits per element of `u<level>` with groups of 32, overhead included."""
    return math.log2(level) + OVERHEAD


def monotone(kl: np.ndarray) -> np.ndarray:
    """KL not increasing with the level: running minimum along the last axis (levels ascending)."""
    return np.minimum.accumulate(np.asarray(kl, float), axis=-1)


def complete(kl: np.ndarray, measured=MEASURED, levels=LEVELS) -> np.ndarray:
    """Tables at `levels` from the measured ones: linear in log KL over log(L - 1), slope -2 beyond the last measured level."""
    x, y = np.log(np.asarray(measured, float) - 1), np.log(np.maximum(np.asarray(kl, float), 1e-300))
    out = np.empty(y.shape[:-1] + (len(levels),))
    for j, level in enumerate(levels):
        t = math.log(level - 1) if level > 1 else -math.inf
        if level in measured:
            out[..., j] = y[..., measured.index(level)]
        elif t > x[-1]:
            out[..., j] = y[..., -1] - 2 * (t - x[-1])
        else:
            i = int(np.searchsorted(x, t)) - 1
            out[..., j] = y[..., i] + (t - x[i]) * (y[..., i + 1] - y[..., i]) / (x[i + 1] - x[i])
    return np.exp(out)


def allocate(kl: np.ndarray, prices, budget: float, unit: float = 1.0) -> list[int]:
    """Option index of every element: minimal sum of kl[e, option] with mean price <= budget.

    Ties: the cheaper plan, then the lexicographically smaller one."""
    kl = np.asarray(kl, float)
    n, m = kl.shape
    assert np.isfinite(kl).all() and len(prices) == m
    p = np.array([round(x / unit) for x in prices])
    assert np.allclose(p * unit, prices), "prices must be multiples of `unit`"
    cap = int(math.floor(budget * n / unit + 1e-9))
    if p.min() * n > cap:
        raise ValueError(f"budget {budget} is below the cheapest option ({min(prices)} bits per element)")
    # best[e][c]: minimal sum of the elements e.. with exactly c units; the backward order gives the lexicographic tie-break
    best = np.full((n + 1, cap + 1), np.inf)
    best[n, 0] = 0.0
    for e in range(n - 1, -1, -1):
        for j in range(m):
            if p[j] <= cap:
                best[e, p[j]:] = np.minimum(best[e, p[j]:], kl[e, j] + best[e + 1, :cap + 1 - p[j]])
    c = int(np.argmin(best[0]))          # first minimum = cheapest
    plan = []
    for e in range(n):
        j = next(j for j in range(m) if p[j] <= c and kl[e, j] + best[e + 1, c - p[j]] == best[e, c])
        plan.append(j)
        c -= int(p[j])
    return plan


def split_plan(kl: np.ndarray, prices, budget: float) -> list[int]:
    """Baseline: one option for K and one for V in all layers. Elements are ordered K0..K(n-1), V0..V(n-1)."""
    kl = np.asarray(kl, float)
    n = len(kl) // 2
    k, v = kl[:n].sum(0), kl[n:].sum(0)
    ok = [(k[a] + v[b], prices[a] + prices[b], a, b) for a in range(len(prices)) for b in range(len(prices))
          if prices[a] + prices[b] <= 2 * budget + 1e-9]
    if not ok:
        raise ValueError(f"budget {budget} is below the cheapest option ({min(prices)} bits per element)")
    _, _, a, b = min(ok)
    return [a] * n + [b] * n


def mean_price(plan, prices) -> float:
    return float(np.mean([prices[j] for j in plan]))
