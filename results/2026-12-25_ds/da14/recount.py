#!/usr/bin/env python3
"""Independent recount of D-A14 from raw cache measurements.

The script reads raw data directly from pinned git commits:
  - Occiglot-7B (8 languages, NTREX/WMT24++): claude/2026-12-19-colab @ 0c5605f6
  - Bielik-7B and LeoLM-7B (ready per-window tables): claude/2026-12-22-bits @ 559c2a5f
It does not import or call any script of core or critic.

Method (PLAN.md sections 15 and 18):
  delta(model, lang, corpus) = bits at which the language KL/token equals the
  model's English KL/token at u16 (=4 bits), minus 4.  KL/token is averaged over
  all 32 windows (sum KL / sum tokens), and log(KL) is interpolated linearly in
  bits between adjacent levels u8, u11, u16, u23, u32, u64.
  M1 = mean over PL and DE of the Bielik-vs-LeoLM sibling effect,
       where effect(PL) = delta_LeoLM(PL)-delta_Bielik(PL) and
             effect(DE) = delta_Bielik(DE)-delta_LeoLM(DE).
  M2 = the same contrast with Occiglot replacing LeoLM (Bielik vs Occiglot).
  M0 = M2 - M1 = the difference between the two German adaptations.
  Intervals: percentile bootstrap over the 32 parallel windows (paired across
  models), 10,000 draws, seed 0 (as PLAN.md).  Target outside the grid extends
  the extreme segment; extrapolation further than 1 bit beyond the grid is NaN.
"""
import csv, io, json, math, subprocess, sys
from pathlib import Path
import numpy as np

REPO = Path(subprocess.check_output(['git', 'rev-parse', '--show-toplevel']).decode().strip())
COL_COMMIT = '0c5605f6'
BITS_COMMIT = '559c2a5f'
LEVELS = {'u8': 3.0, 'u11': math.log2(11), 'u16': 4.0,
          'u23': math.log2(23), 'u32': 5.0, 'u64': 6.0}
LANGS = ['eng', 'ukr', 'deu', 'pol', 'ces', 'bul', 'tur', 'ell']
CORPORA = ['ntrex', 'wmt24pp']
B = 10000
SEED = 0

def git_show(commit, path):
    out = subprocess.check_output(['git', 'show', f'{commit}:{path}'], cwd=REPO)
    return out.decode('utf-8')

def load_support(model):
    path = f'results/2026-12-22_support/data/{model}.legacy32/windows.csv'
    text = git_show(BITS_COMMIT, path)
    data = {}
    for r in csv.DictReader(io.StringIO(text)):
        if r['variant'] != 'a' or r['scheme'] not in LEVELS:
            continue
        key = (r['corpus'], r['lang'], int(r['window']))
        data.setdefault(key, {})[r['scheme']] = (int(r['n']), float(r['kl']))
    return data

def load_occiglot():
    data = {}
    base = 'results/2026-12-22_req/core_da14/bits/occiglot-7b.legacy32'
    for lang in LANGS:
        for corpus in CORPORA:
            path = f'{base}/{corpus}_{lang}.csv'
            text = git_show(COL_COMMIT, path)
            for r in csv.DictReader(io.StringIO(text)):
                if r['scheme'] not in LEVELS:
                    continue
                key = (corpus, lang, int(r['window']))
                data.setdefault(key, {})[r['scheme']] = (int(r['n']), float(r['kl_sum']))
    return data

def to_arrays(data):
    arr = {}
    for corpus in CORPORA:
        arr[corpus] = {}
        for lang in LANGS:
            arr[corpus][lang] = {}
            for s in LEVELS:
                ns = np.zeros(32)
                ks = np.zeros(32)
                for w in range(32):
                    d = data.get((corpus, lang, w), {})
                    if s in d:
                        ns[w], ks[w] = d[s]
                arr[corpus][lang][s] = (ns, ks)
    return arr

def _crossing(b0, k0, b1, k1, target):
    """Linear interpolation of b at target on the segment (b0,k0)-(b1,k1)."""
    t = (math.log(target) - math.log(k0)) / (math.log(k1) - math.log(k0))
    return b0 + t * (b1 - b0)

def aggregate_delta(arr_lang, target_kl, bits):
    """delta from aggregate KL/token over all 32 windows.

    PLAN (bits, section 4): points (log2 L, log KL), linear interpolation
    in log KL vs bits; b_lang is the last (largest b) crossing of the target
    from above to below; target outside the curve extends the extreme segment,
    and extrapolation further than 1 bit beyond the grid edge is NaN.
    """
    curve = []
    for s, b in sorted(bits.items(), key=lambda x: x[1]):
        ns, ks = arr_lang[s]
        n = ns.sum(); k = ks.sum() / n if n else float('nan')
        if k > 0:
            curve.append((b, k))
    curve.sort()
    if len(curve) < 2:
        return float('nan'), False
    # largest-b crossing from above (k0 >= target) to below (k1 <= target)
    found = None
    for (b0, k0), (b1, k1) in zip(curve, curve[1:]):
        if k0 >= target_kl >= k1 and k0 != k1:
            found = _crossing(b0, k0, b1, k1, target_kl)
    if found is not None:
        return found - 4.0, False
    # target outside the curve: extend the extreme segment
    if target_kl > curve[0][1]:
        b0, k0 = curve[0]; b1, k1 = curve[1]
        b = _crossing(b0, k0, b1, k1, target_kl)
        if abs(b - b0) > 1.0:
            return float('nan'), True
        return b - 4.0, True
    if target_kl < curve[-1][1]:
        b0, k0 = curve[-2]; b1, k1 = curve[-1]
        b = _crossing(b0, k0, b1, k1, target_kl)
        if abs(b - b1) > 1.0:
            return float('nan'), True
        return b - 4.0, True
    # target equals an endpoint exactly
    if target_kl == curve[0][1]:
        return curve[0][0] - 4.0, False
    if target_kl == curve[-1][1]:
        return curve[-1][0] - 4.0, False
    return float('nan'), False

def boot_delta(arr_model_corpus_lang, inds, target):
    bits = np.array([LEVELS[s] for s in sorted(LEVELS, key=lambda s: LEVELS[s])])
    order = sorted(LEVELS, key=lambda s: LEVELS[s])
    kcurve = np.zeros((inds.shape[0], len(bits)))
    for j, s in enumerate(order):
        ns, ks = arr_model_corpus_lang[s]
        ntot = ns[inds].sum(axis=1)
        ktot = ks[inds].sum(axis=1)
        kcurve[:, j] = ktot / ntot
    lk = np.log(kcurve)
    lt = np.log(target)
    out = np.full(inds.shape[0], np.nan)
    # largest-b crossing from above to below: iterate intervals from high b down
    for i in range(len(bits) - 2, -1, -1):
        k0 = kcurve[:, i]; k1 = kcurve[:, i + 1]
        mask = (np.isnan(out) & (k0 > 0) & (k1 > 0) &
                (k0 >= target) & (target >= k1) & (k0 != k1))
        if mask.any():
            t = (lt[mask] - lk[mask, i]) / (lk[mask, i + 1] - lk[mask, i])
            out[mask] = bits[i] + t * (bits[i + 1] - bits[i])
    # extrapolate the extreme segment; beyond 1 bit stays NaN
    kmin = kcurve[:, 0]; kfirst = kcurve[:, 1]
    mask = np.isnan(out) & (kcurve[:, 0] > 0) & (kfirst > 0) & (target > kmin)
    if mask.any():
        t = (lt[mask] - lk[mask, 0]) / (lk[mask, 1] - lk[mask, 0])
        b = bits[0] + t * (bits[1] - bits[0])
        ok = np.abs(b - bits[0]) <= 1.0
        idx = np.where(mask)[0][ok]
        out[idx] = b[ok]
    kmax = kcurve[:, -1]; kprev = kcurve[:, -2]
    mask = np.isnan(out) & (kcurve[:, -1] > 0) & (kprev > 0) & (target < kmax)
    if mask.any():
        t = (lt[mask] - lk[mask, -2]) / (lk[mask, -1] - lk[mask, -2])
        b = bits[-2] + t * (bits[-1] - bits[-2])
        ok = np.abs(b - bits[-1]) <= 1.0
        idx = np.where(mask)[0][ok]
        out[idx] = b[ok]
    return out - 4.0

def summarize(x):
    x = np.asarray(x, dtype=float)
    good = x[~np.isnan(x)]
    return {
        'point': float(np.mean(x)) if len(good) else None,
        'lo': float(np.percentile(good, 2.5)) if len(good) else None,
        'hi': float(np.percentile(good, 97.5)) if len(good) else None,
        'nan': int(np.isnan(x).sum()),
    }

def compute():
    models = {
        'bielik-7b': to_arrays(load_support('bielik-7b')),
        'leolm-7b': to_arrays(load_support('leolm-7b')),
        'occiglot-7b': to_arrays(load_occiglot()),
    }
    rng = np.random.default_rng(SEED)
    inds = rng.integers(0, 32, size=(B, 32))
    result = {'seed': SEED, 'bootstrap_draws': B, 'commits': {
        'occiglot': COL_COMMIT, 'support': BITS_COMMIT}}
    for corpus in CORPORA:
        # point deltas from full 32-window data
        point = {}
        for m, arr in models.items():
            point[m] = {}
            e_n, e_k = arr[corpus]['eng']['u16']
            target = e_k.sum() / e_n.sum()
            for lang in LANGS:
                if lang == 'eng':
                    point[m][lang] = 0.0
                else:
                    point[m][lang], _ = aggregate_delta(arr[corpus][lang], target, LEVELS)
        # bootstrap deltas
        boot = {}
        for m, arr in models.items():
            boot[m] = {}
            e_n, e_k = arr[corpus]['eng']['u16']
            target_b = e_k[inds].sum(axis=1) / e_n[inds].sum(axis=1)
            for lang in LANGS:
                if lang == 'eng':
                    boot[m][lang] = np.zeros(B)
                else:
                    boot[m][lang] = boot_delta(arr[corpus][lang], inds, target_b)
        # full-sample contrasts
        def contrast(a, b, lang_a, lang_b):
            # a and b are model names; lang_a taught in a, lang_b taught in b
            v = 0.5 * ((point[b][lang_a] - point[a][lang_a]) +
                       (point[a][lang_b] - point[b][lang_b]))
            return v
        M1_pt = contrast('bielik-7b', 'leolm-7b', 'pol', 'deu')
        M2_pt = contrast('bielik-7b', 'occiglot-7b', 'pol', 'deu')
        M0_pt = M2_pt - M1_pt
        # bootstrap contrasts
        def bcontrast(a, b, lang_a, lang_b):
            return 0.5 * ((boot[b][lang_a] - boot[a][lang_a]) +
                          (boot[a][lang_b] - boot[b][lang_b]))
        m1_pol = boot['leolm-7b']['pol'] - boot['bielik-7b']['pol']
        m1_deu = boot['bielik-7b']['deu'] - boot['leolm-7b']['deu']
        m1 = (m1_pol + m1_deu) / 2.0
        m2_pol = boot['occiglot-7b']['pol'] - boot['bielik-7b']['pol']
        m2_deu = boot['bielik-7b']['deu'] - boot['occiglot-7b']['deu']
        m2 = (m2_pol + m2_deu) / 2.0
        m0 = m2 - m1
        m1_pol_pt = point['leolm-7b']['pol'] - point['bielik-7b']['pol']
        m1_deu_pt = point['bielik-7b']['deu'] - point['leolm-7b']['deu']
        m2_pol_pt = point['occiglot-7b']['pol'] - point['bielik-7b']['pol']
        m2_deu_pt = point['bielik-7b']['deu'] - point['occiglot-7b']['deu']
        # untaught contrast UK-TR in Bielik/LeoLM (context threshold 0.45)
        ukr_b = point['bielik-7b']['ukr'] - point['leolm-7b']['ukr']
        tur_b = point['bielik-7b']['tur'] - point['leolm-7b']['tur']
        untaught_uk_tr = abs(ukr_b - tur_b) / 2.0
        # verdicts
        # M2 per PLAN section 15/18
        m2_verdict = 'невизначено'
        m2_sum = summarize(m2)
        m2_pol_s = summarize(m2_pol)
        m2_deu_s = summarize(m2_deu)
        # summaries used for interval checks below
        if m2_sum['hi'] is not None and m2_sum['hi'] < 0.12:
            m2_verdict = 'не повторено'
        elif (m2_pol_s['lo'] is not None and m2_deu_s['lo'] is not None and
              m2_pol_s['lo'] > 0 and m2_deu_s['lo'] > 0):
            m2_verdict = 'повторено'
        # M0 size grades (PLAN 18 after review)
        q = 0.25 * M1_pt
        m0_sum = summarize(m0)
        lo, hi = m0_sum['lo'], m0_sum['hi']
        if lo is not None and hi is not None and lo > -q and hi < q:
            grade = 'мало'
        elif lo is not None and hi is not None and lo > -0.45 and hi < 0.45:
            grade = 'помірно'
        elif lo is not None and hi is not None and (lo > 0.45 or hi < -0.45):
            grade = 'сильно'
        else:
            grade = 'не розрізнено'
        def with_point(summary, pt):
            return {'point': round(pt, 6), 'lo': summary['lo'], 'hi': summary['hi'], 'nan': summary['nan']}
        result[corpus] = {
            'point_deltas': {m: {l: (None if math.isnan(point[m][l]) else round(point[m][l], 6))
                                 for l in LANGS} for m in models},
            'M1': {'mean': round(M1_pt, 6), 'mean_boot': with_point(summarize(m1), M1_pt),
                   'pol': with_point(summarize(m1_pol), m1_pol_pt),
                   'deu': with_point(summarize(m1_deu), m1_deu_pt)},
            'M2': {'mean': round(M2_pt, 6), 'mean_boot': with_point(summarize(m2), M2_pt),
                   'pol': with_point(summarize(m2_pol), m2_pol_pt),
                   'deu': with_point(summarize(m2_deu), m2_deu_pt),
                   'verdict': m2_verdict},
            'M0': {'mean': round(M0_pt, 6), 'bootstrap': with_point(summarize(m0), M0_pt),
                   'quarter_M1': round(q, 6),
                   'within_quarter': bool(lo > -q and hi < q) if lo is not None else None,
                   'within_045': bool(lo > -0.45 and hi < 0.45) if lo is not None else None,
                   'outside_045': bool(lo > 0.45 or hi < -0.45) if lo is not None else None,
                   'abs_ratio_M0_M1': round(abs(M0_pt) / abs(M1_pt), 6),
                   'grade': grade},
            'untaught_UK_TR_contrast': round(untaught_uk_tr, 6),
        }
    return result

if __name__ == '__main__':
    res = compute()
    print(json.dumps(res, ensure_ascii=False, indent=2))
