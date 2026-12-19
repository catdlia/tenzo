"""Statistics of PLAN section 5, identical to T53 (scripts/analyze_realkv.py): pooled relative NLL increase over windows,
95% percentile interval of 10 000 paired bootstrap resamples of window indices, `np.random.default_rng(0)`, one index
matrix per corpus (per number of windows), shared by every configuration and language of that corpus."""
from __future__ import annotations

import pathlib

import numpy as np

BOOT = 10_000


def boot_idx(n: int, boot: int = BOOT, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(boot, n))


def read_score(path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Score file of tenzo.kv / llamacpp_score -> (scored tokens per window, window NLL, header key=value dict)."""
    ntok, nll, hdr = {}, {}, {}
    for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if ln.startswith("# "):
            import re
            hdr = {m.group(1): m.group(2).strip('"') for m in re.finditer(r'(\w+)=("[^"]*"|\S+)', ln[2:])}
        elif ln.startswith("w "):
            _, w, n, x = ln.split()[:4]
            ntok[int(w)], nll[int(w)] = int(n), float(x)
    ws = sorted(nll)
    assert ws == list(range(len(ws))), f"{path}: windows are not 0..n-1"
    return np.array([ntok[w] for w in ws]), np.array([nll[w] for w in ws]), hdr


def _ci(x: np.ndarray, scale: float = 1.0):
    return scale * np.percentile(x, 2.5), scale * np.percentile(x, 97.5)


def rel_boot(base: np.ndarray, nll: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Per-resample pooled relative increase, in percent."""
    return 100.0 * (nll[idx].sum(1) - base[idx].sum(1)) / base[idx].sum(1)


def rel_stats(base, nll, idx):
    """(point, lo, hi) of rel in percent."""
    pt = 100.0 * (nll.sum() - base.sum()) / base.sum()
    lo, hi = _ci(rel_boot(base, nll, idx))
    return float(pt), float(lo), float(hi)


def dnll_char_stats(base, nll, chars, idx):
    """(point, lo, hi) of (sum NLL(c) - sum NLL(base)) / characters, nat per Unicode character."""
    chars = np.asarray(chars, float)
    pt = (nll.sum() - base.sum()) / chars.sum()
    b = (nll[idx].sum(1) - base[idx].sum(1)) / chars[idx].sum(1)
    lo, hi = _ci(b)
    return float(pt), float(lo), float(hi)


def gap_stats(base_l, nll_l, base_en, nll_en, idx):
    """R_L = rel_L - rel_EN in percentage points; EN and L windows are parallel (same index set)."""
    pt = rel_stats(base_l, nll_l, idx)[0] - 100.0 * (nll_en.sum() - base_en.sum()) / base_en.sum()
    b = rel_boot(base_l, nll_l, idx) - rel_boot(base_en, nll_en, idx)
    lo, hi = _ci(b)
    return float(pt), float(lo), float(hi)
