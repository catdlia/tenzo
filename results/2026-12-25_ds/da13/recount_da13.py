#!/usr/bin/env python3
"""Independent recount of D-A13 from raw cache/weights tables.

Inputs (pinned git commits, raw CSVs only; no code or result JSON of core/critic):
  - core_da13 raw bits and wq: claude/2026-12-19-colab @ dc3e9819
  - ready tables (support data and wq_siblings): claude/2026-12-22-bits @ 4a629e91

Rule: PLAN.md section 17 (with the review amendments, commit 74e6e4d3/DA13_REVIEW):
  delta = bits where the language KL curve equals English KL at 16 levels (4 bits),
  minus 4; points (log2 L, log KL), linear interpolation, largest crossing from above
  to below, extreme-segment continuation up to 1 bit, else NaN.
  per_token: KL per token = sum KL / sum n over windows.
  same_text: sum KL over windows (used for tokenizer-changed pairs such as BgGPT).
  Llama-2 pair (Qra-7b PL / LeoLM-Llama2 DE) and third language on Mistral
  (BgGPT-7B BG against Bielik PL and LeoLM DE): 95% percentile bootstrap over 32
  paired windows, 10,000 draws, seed 0.
"""
import csv, io, json, math, subprocess, sys
from pathlib import Path
import numpy as np

REPO = Path(subprocess.check_output(['git', 'rev-parse', '--show-toplevel']).decode().strip())
COL_COMMIT = 'dc3e9819'
BITS_COMMIT = '4a629e91'
LEVELS_BITS = {'u8': 3.0, 'u11': math.log2(11), 'u16': 4.0,
               'u23': math.log2(23), 'u32': 5.0, 'u64': 6.0}
LEVELS_WQ = {'w8': 3.0, 'w11': math.log2(11), 'w16': 4.0,
             'w23': math.log2(23), 'w32': 5.0, 'w64': 6.0}
B = 10000
SEED = 0

def git_show(commit, path):
    return subprocess.check_output(['git', 'show', f'{commit}:{path}'], cwd=REPO).decode('utf-8')

def git_ls(commit, path):
    out = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', commit, path], cwd=REPO).decode()
    return [x for x in out.splitlines() if x.endswith('.csv')]

def parse_rows(text, levels, corpus_map=None):
    data = {}
    for r in csv.DictReader(io.StringIO(text)):
        if r.get('variant', 'a') != 'a':
            continue
        if r['scheme'] not in levels:
            continue
        corpus = r['corpus']
        if corpus_map:
            corpus = corpus_map.get(corpus, corpus)
        key = (corpus, r['lang'], int(r['window']))
        data.setdefault(key, {})[r['scheme']] = (int(r['n']), float(r.get('kl_sum', r.get('kl'))))
    return data

def load_support_bits(model):
    path = f'results/2026-12-22_support/data/{model}.legacy32/windows.csv'
    return parse_rows(git_show(BITS_COMMIT, path), LEVELS_BITS)

def load_raw_bits(model):
    base = f'results/2026-12-22_req/core_da13/bits/{model}.legacy32/'
    data = {}
    for f in git_ls(COL_COMMIT, base):
        name = f.split('/')[-1][:-4]
        corpus, lang = name.split('_', 1)
        text = git_show(COL_COMMIT, f)
        d = parse_rows(text, LEVELS_BITS)
        data.update(d)
    return data

def load_raw_wq(model):
    base = f'results/2026-12-22_req/core_da13/wq/{model}.legacy32/'
    data = {}
    for f in git_ls(COL_COMMIT, base):
        lang = f.split('/')[-1][:-4].split('_', 1)[1]
        text = git_show(COL_COMMIT, f)
        data.update(parse_rows(text, LEVELS_WQ, {'ntrexwq': 'ntrex'}))
    return data

def load_ready_wq(model):
    base = f'results/2026-12-22_support/wq_siblings/{model}.legacy32/'
    data = {}
    for f in git_ls(BITS_COMMIT, base):
        if f.endswith('meta.json'):
            continue
        text = git_show(BITS_COMMIT, f)
        data.update(parse_rows(text, LEVELS_WQ, {'ntrexwq': 'ntrex'}))
    return data

def load_bits(model):
    if model == 'llama-2-7b':
        return load_raw_bits(model)
    if model in ('bielik-7b', 'leolm-7b', 'mistral-7b'):
        return load_support_bits(model)
    return load_raw_bits(model)

def load_wq(model):
    if model in ('bielik-7b', 'leolm-7b'):
        data = load_ready_wq(model)
        data.update(load_raw_wq(model))   # overlay the new Bulgarian columns
        return data
    return load_raw_wq(model)

def to_arrays(data, levels):
    corpora = sorted(set(k[0] for k in data))
    langs = sorted(set(k[1] for k in data))
    arr = {}
    for c in corpora:
        arr[c] = {}
        for l in langs:
            arr[c][l] = {}
            for s in levels:
                ns = np.zeros(32); ks = np.zeros(32)
                for w in range(32):
                    d = data.get((c, l, w), {})
                    if s in d:
                        ns[w], ks[w] = d[s]
                arr[c][l][s] = (ns, ks)
    return arr

def delta_point(arr_lang, target, mode, levels):
    order = sorted(levels.items(), key=lambda x: x[1])
    curve = []
    for s, b in order:
        ns, ks = arr_lang[s]
        n = ns.sum(); ksum = ks.sum()
        val = (ksum / n) if mode == 'per_token' else ksum
        if n > 0 and val > 0:
            curve.append((b, val))
    if len(curve) < 2:
        return float('nan')
    curve.sort()
    found = None
    for (b0, k0), (b1, k1) in zip(curve, curve[1:]):
        if k0 >= target >= k1 and k0 != k1:
            t = (math.log(target) - math.log(k0)) / (math.log(k1) - math.log(k0))
            found = b0 + t * (b1 - b0)
    if found is None:
        if target > curve[0][1]:
            b0, k0 = curve[0]; b1, k1 = curve[1]
            t = (math.log(target) - math.log(k0)) / (math.log(k1) - math.log(k0))
            b = b0 + t * (b1 - b0)
            found = b if abs(b - b0) <= 1.0 else None
        elif target < curve[-1][1]:
            b0, k0 = curve[-2]; b1, k1 = curve[-1]
            t = (math.log(target) - math.log(k0)) / (math.log(k1) - math.log(k0))
            b = b0 + t * (b1 - b0)
            found = b if abs(b - b1) <= 1.0 else None
        elif target == curve[0][1]:
            found = curve[0][0]
        elif target == curve[-1][1]:
            found = curve[-1][0]
    return float('nan') if found is None else found - 4.0

def target_point(arr, mode, levels):
    s = [k for k in levels if levels[k] == 4.0][0]
    ns, ks = arr[s]
    n = ns.sum()
    if mode == 'per_token':
        return ks.sum() / n
    return ks.sum()

def boot_delta(arr_lang, inds, target, mode, levels):
    order = sorted(levels.items(), key=lambda x: x[1])
    bits = np.array([b for _, b in order])
    kcurve = np.zeros((inds.shape[0], len(bits)))
    for j, (s, _) in enumerate(order):
        ns, ks = arr_lang[s]
        ktot = ks[inds].sum(axis=1)
        if mode == 'per_token':
            ntot = ns[inds].sum(axis=1)
            kcurve[:, j] = ktot / ntot
        else:
            kcurve[:, j] = ktot
    lk = np.log(kcurve)
    lt = np.log(target)
    out = np.full(inds.shape[0], np.nan)
    for i in range(len(bits) - 2, -1, -1):
        k0 = kcurve[:, i]; k1 = kcurve[:, i + 1]
        mask = (np.isnan(out) & (k0 > 0) & (k1 > 0) &
                (k0 >= target) & (target >= k1) & (k0 != k1))
        if mask.any():
            t = (lt[mask] - lk[mask, i]) / (lk[mask, i + 1] - lk[mask, i])
            out[mask] = bits[i] + t * (bits[i + 1] - bits[i])
    # extreme-segment continuation, max 1 bit beyond the grid
    mask = np.isnan(out) & (kcurve[:, 0] > 0) & (kcurve[:, 1] > 0) & (target > kcurve[:, 0])
    if mask.any():
        t = (lt[mask] - lk[mask, 0]) / (lk[mask, 1] - lk[mask, 0])
        b = bits[0] + t * (bits[1] - bits[0])
        ok = np.abs(b - bits[0]) <= 1.0
        idx = np.where(mask)[0][ok]
        out[idx] = b[ok]
    mask = np.isnan(out) & (kcurve[:, -1] > 0) & (kcurve[:, -2] > 0) & (target < kcurve[:, -1])
    if mask.any():
        t = (lt[mask] - lk[mask, -2]) / (lk[mask, -1] - lk[mask, -2])
        b = bits[-2] + t * (bits[-1] - bits[-2])
        ok = np.abs(b - bits[-1]) <= 1.0
        idx = np.where(mask)[0][ok]
        out[idx] = b[ok]
    return out - 4.0

def summarize(x, point):
    x = np.asarray(x, dtype=float)
    good = x[~np.isnan(x)]
    return {'point': round(float(point), 6) if point is not None and not math.isnan(point) else None,
            'lo': round(float(np.percentile(good, 2.5)), 6) if len(good) else None,
            'hi': round(float(np.percentile(good, 97.5)), 6) if len(good) else None,
            'nan': int(np.isnan(x).sum())}

class Counter:
    def __init__(self, models, levels, kind, inds):
        self.models = models
        self.levels = levels
        self.kind = kind
        self.inds = inds
        self.arr = {m: to_arrays(d, levels) for m, d in models.items()}
        self._pd = {}
        self._bd = {}
        self._kl16 = {}
        self._kl16_boot = {}

    def langs(self, m, corpus):
        return set(self.arr[m].get(corpus, {}).keys())

    def point_delta(self, m, corpus, lang, mode):
        key = (m, corpus, lang, mode)
        if key in self._pd:
            return self._pd[key]
        if lang == 'eng':
            val = 0.0
        else:
            arr = self.arr[m][corpus]
            target = target_point(arr['eng'], mode, self.levels)
            val = delta_point(arr[lang], target, mode, self.levels)
        self._pd[key] = val
        return val

    def boot_delta(self, m, corpus, lang, mode):
        key = (m, corpus, lang, mode)
        if key in self._bd:
            return self._bd[key]
        arr = self.arr[m][corpus]
        if lang == 'eng':
            val = np.zeros(self.inds.shape[0])
        else:
            s16 = [s for s in self.levels if self.levels[s] == 4.0][0]
            e_n, e_k = arr['eng'][s16]
            if mode == 'per_token':
                target = e_k[self.inds].sum(axis=1) / e_n[self.inds].sum(axis=1)
            else:
                target = e_k[self.inds].sum(axis=1)
            val = boot_delta(arr[lang], self.inds, target, mode, self.levels)
        self._bd[key] = val
        return val

    def effect(self, mA, mB, langA, langB, corpus, mode):
        """A teaches langA, B teaches langB. Positive means taught language cheaper in its model."""
        eA_pt = self.point_delta(mB, corpus, langA, mode) - self.point_delta(mA, corpus, langA, mode)
        eB_pt = self.point_delta(mA, corpus, langB, mode) - self.point_delta(mB, corpus, langB, mode)
        eA_b = self.boot_delta(mB, corpus, langA, mode) - self.boot_delta(mA, corpus, langA, mode)
        eB_b = self.boot_delta(mA, corpus, langB, mode) - self.boot_delta(mB, corpus, langB, mode)
        mean_pt = (eA_pt + eB_pt) / 2.0
        mean_b = (eA_b + eB_b) / 2.0
        return {
            'langA': {langA: summarize(eA_b, eA_pt)},
            'langB': {langB: summarize(eB_b, eB_pt)},
            'mean': summarize(mean_b, mean_pt),
            'boot': {'langA': eA_b, 'langB': eB_b, 'mean': mean_b},
        }

    def kl16_point(self, m, corpus, lang):
        key = (m, corpus, lang)
        if key in self._kl16:
            return self._kl16[key]
        s16 = [s for s in self.levels if self.levels[s] == 4.0][0]
        ns, ks = self.arr[m][corpus][lang][s16]
        val = ks.sum() / ns.sum()
        self._kl16[key] = val
        return val

    def kl16_sum_point(self, m, corpus, lang):
        s16 = [s for s in self.levels if self.levels[s] == 4.0][0]
        ns, ks = self.arr[m][corpus][lang][s16]
        return ks.sum()

    def kl16_boot(self, m, corpus, lang, sum_mode=False):
        key = (m, corpus, lang, sum_mode)
        if key in self._kl16_boot:
            return self._kl16_boot[key]
        s16 = [s for s in self.levels if self.levels[s] == 4.0][0]
        ns, ks = self.arr[m][corpus][lang][s16]
        ktot = ks[self.inds].sum(axis=1)
        if sum_mode:
            val = ktot
        else:
            val = ktot / ns[self.inds].sum(axis=1)
        self._kl16_boot[key] = val
        return val

def verdict_pair(eff, langA, langB):
    mean = eff['mean']
    la = eff['langA'][langA]
    lb = eff['langB'][langB]
    if mean['hi'] is not None and mean['hi'] < 0.12:
        return 'не повторено'
    if la['lo'] is not None and lb['lo'] is not None and la['lo'] > 0 and lb['lo'] > 0:
        return 'повторено'
    return 'невизначено'

def fmt_eff(eff, langA, langB):
    d = {langA: eff['langA'][langA], langB: eff['langB'][langB], 'mean': eff['mean']}
    return d

def main():
    rng = np.random.default_rng(SEED)
    inds = {c: rng.integers(0, 32, size=(B, 32)) for c in ('ntrex', 'wmt24pp')}

    # ---------- cache ----------
    cache_models = {m: load_bits(m) for m in
                    ['qra-7b', 'leolm-llama2-7b', 'llama-2-7b', 'bggpt-7b',
                     'bielik-7b', 'leolm-7b', 'mistral-7b']}
    out = {'cache': {}, 'weights': {}}
    # Llama-2 cache: NTREX and WMT24++
    q = Counter({m: cache_models[m] for m in
                 ['qra-7b', 'leolm-llama2-7b', 'llama-2-7b', 'bggpt-7b',
                  'bielik-7b', 'leolm-7b', 'mistral-7b']}, LEVELS_BITS, 'cache', None)
    for corpus in ['ntrex', 'wmt24pp']:
        q.inds = inds[corpus]
        sec = {}
        for mode in ('per_token', 'same_text'):
            eff = q.effect('qra-7b', 'leolm-llama2-7b', 'pol', 'deu', corpus, mode)
            sec[mode] = {
                'pol': eff['langA']['pol'],
                'deu': eff['langB']['deu'],
                'mean': eff['mean'],
            }
            sec[mode]['verdict'] = verdict_pair(eff, 'pol', 'deu')
            # without English, u16 ratio (same orientation)
            if mode == 'per_token':
                def we_point(m_model, lang):
                    return q.kl16_point(m_model, corpus, lang)
            else:
                def we_point(m_model, lang):
                    return q.kl16_sum_point(m_model, corpus, lang)
            weA_pt = 0.5 * math.log2(we_point('leolm-llama2-7b', 'pol') / we_point('qra-7b', 'pol'))
            weB_pt = 0.5 * math.log2(we_point('qra-7b', 'deu') / we_point('leolm-llama2-7b', 'deu'))
            def we_boot(m_model, lang):
                return q.kl16_boot(m_model, corpus, lang, sum_mode=(mode == 'same_text'))
            weA_b = 0.5 * np.log2(we_boot('leolm-llama2-7b', 'pol') / we_boot('qra-7b', 'pol'))
            weB_b = 0.5 * np.log2(we_boot('qra-7b', 'deu') / we_boot('leolm-llama2-7b', 'deu'))
            we_mean = (weA_b + weB_b) / 2.0
            sec[mode]['without_english'] = {
                'pol': summarize(weA_b, weA_pt), 'deu': summarize(weB_b, weB_pt),
                'mean': summarize(we_mean, (weA_pt + weB_pt) / 2.0)}
        # against base Llama-2-7B (per_token)
        ab = {}
        for lang, model in (('pol', 'qra-7b'), ('deu', 'leolm-llama2-7b')):
            pt = q.point_delta('llama-2-7b', corpus, lang, 'per_token') - q.point_delta(model, corpus, lang, 'per_token')
            bt = q.boot_delta('llama-2-7b', corpus, lang, 'per_token') - q.boot_delta(model, corpus, lang, 'per_token')
            s = summarize(bt, pt)
            if s['lo'] is not None and s['lo'] > 0:
                v = 'подешевшала'
            elif s['hi'] is not None and s['hi'] < 0:
                v = 'подорожчала'
            else:
                v = 'не встановлено'
            s['verdict'] = v
            ab[lang] = s
        # decomposition at u16, KL per token
        tails = [('pol', 'qra-7b', 'leolm-llama2-7b'),
                 ('deu', 'leolm-llama2-7b', 'qra-7b')]
        own_pt = 0.5 * sum(0.5 * math.log2(q.kl16_point('llama-2-7b', corpus, X) /
                                             q.kl16_point(model, corpus, X))
                           for X, model, sib in tails)
        dear_pt = 0.5 * sum(0.5 * math.log2(q.kl16_point(sib, corpus, X) /
                                              q.kl16_point('llama-2-7b', corpus, X))
                            for X, model, sib in tails)
        own_b = np.zeros(B); dear_b = np.zeros(B)
        for X, model, sib in tails:
            kb = q.kl16_boot('llama-2-7b', corpus, X)
            km = q.kl16_boot(model, corpus, X)
            ks = q.kl16_boot(sib, corpus, X)
            own_b += 0.5 * 0.5 * np.log2(kb / km)
            dear_b += 0.5 * 0.5 * np.log2(ks / kb)
        diff_pt = dear_pt - own_pt
        diff_b = dear_b - own_b
        sdiff = summarize(diff_b, diff_pt)
        if sdiff['lo'] is not None and sdiff['lo'] > 0:
            mostly = 'подорожчання в «браті»'
        elif sdiff['hi'] is not None and sdiff['hi'] < 0:
            mostly = 'здешевлення навченої'
        else:
            mostly = 'не розрізнено'
        ab['own_language_cheaper'] = summarize(own_b, own_pt)
        ab['same_language_dearer_in_the_sibling'] = summarize(dear_b, dear_pt)
        ab['difference'] = sdiff
        ab['mostly'] = mostly
        sec['against_base'] = ab
        # untaught languages (per_token)
        unt = {}
        for l in sorted(q.langs('qra-7b', corpus) & q.langs('leolm-llama2-7b', corpus)):
            if l in ('eng', 'pol', 'deu'):
                continue
            pt = q.point_delta('leolm-llama2-7b', corpus, l, 'per_token') - q.point_delta('qra-7b', corpus, l, 'per_token')
            bt = q.boot_delta('leolm-llama2-7b', corpus, l, 'per_token') - q.boot_delta('qra-7b', corpus, l, 'per_token')
            unt[l] = summarize(bt, pt)
        sec['untaught_per_token'] = unt
        out['cache'][f'{corpus} | llama2'] = sec

        # Mistral third language: BgGPT/Bielik and BgGPT/LeoLM
        pair_specs = [('mistral bul/pol', 'bggpt-7b', 'bielik-7b', 'bul', 'pol'),
                      ('mistral bul/deu', 'bggpt-7b', 'leolm-7b', 'bul', 'deu')]
        pair_verdicts = {}
        for label, mA, mB, lA, lB in pair_specs:
            psec = {}
            for mode in ('same_text', 'per_token'):
                eff = q.effect(mA, mB, lA, lB, corpus, mode)
                psec[mode] = {
                    lA: eff['langA'][lA], lB: eff['langB'][lB],
                    'mean': eff['mean'], 'verdict': verdict_pair(eff, lA, lB),
                    'models': [mA, mB],
                }
                if mode == 'per_token':
                    def wp(m_model, lang):
                        return q.kl16_point(m_model, corpus, lang)
                else:
                    def wp(m_model, lang):
                        return q.kl16_sum_point(m_model, corpus, lang)
                wA_pt = 0.5 * math.log2(wp(mB, lA) / wp(mA, lA))
                wB_pt = 0.5 * math.log2(wp(mA, lB) / wp(mB, lB))
                def wb(m_model, lang):
                    return q.kl16_boot(m_model, corpus, lang, sum_mode=(mode == 'same_text'))
                wA_b = 0.5 * np.log2(wb(mB, lA) / wb(mA, lA))
                wB_b = 0.5 * np.log2(wb(mA, lB) / wb(mB, lB))
                psec[mode]['without_english'] = {
                    lA: summarize(wA_b, wA_pt), lB: summarize(wB_b, wB_pt),
                    'mean': summarize((wA_b + wB_b) / 2.0, (wA_pt + wB_pt) / 2.0)}
            # verdict in rule unit same_text, with Bulgarian also > 0 per_token
            same = psec['same_text']; tok = psec['per_token']
            if same['mean']['hi'] is not None and same['mean']['hi'] < 0.12:
                v = 'не повторено'
            elif (same[lA]['lo'] > 0 and same[lB]['lo'] > 0 and tok[lA]['lo'] > 0):
                v = 'повторено'
            else:
                v = 'невизначено'
            psec['unit'] = 'same_text'
            psec['verdict'] = v
            pair_verdicts[label] = v
            # untaught, same_text (unit)
            unt = {}
            common = sorted(q.langs(mA, corpus) & q.langs(mB, corpus))
            for l in common:
                if l in ('eng', lA, lB):
                    continue
                pt = q.point_delta(mB, corpus, l, 'same_text') - q.point_delta(mA, corpus, l, 'same_text')
                bt = q.boot_delta(mB, corpus, l, 'same_text') - q.boot_delta(mA, corpus, l, 'same_text')
                unt[l] = summarize(bt, pt)
            psec['untaught_same_text'] = unt
            # tokens_bits new tokenizer vs base Mistral (BgGPT only, both pair sections share)
            if mA == 'bggpt-7b':
                s16 = [s for s in LEVELS_BITS if LEVELS_BITS[s] == 4.0][0]
                def total_n(m_model, lang):
                    arr = q.arr[m_model][corpus][lang][s16]
                    return float(arr[0].sum())
                tb = {}
                for l in (lA, lB):
                    n_new = total_n('bggpt-7b', l)
                    n_base = total_n('mistral-7b', l)
                    tb[l] = round(0.5 * math.log2(n_base / n_new), 6)
                psec['tokens_bits'] = tb
            out['cache'][f'{corpus} | {label}'] = psec
        if all(v == 'повторено' for v in pair_verdicts.values()):
            out['cache'][f'{corpus} | third language on Mistral'] = {'verdict': 'узгоджується'}
        elif any(v == 'не повторено' for v in pair_verdicts.values()):
            out['cache'][f'{corpus} | third language on Mistral'] = {'verdict': 'не повторено'}
        else:
            out['cache'][f'{corpus} | third language on Mistral'] = {'verdict': 'невизначено'}

    # ---------- weights (NTREX only) ----------
    w_models = {m: load_wq(m) for m in
                ['qra-7b', 'leolm-llama2-7b', 'bggpt-7b', 'bielik-7b', 'leolm-7b']}
    qw = Counter(w_models, LEVELS_WQ, 'weights', inds['ntrex'])
    sec = {}
    for mode in ('per_token', 'same_text'):
        eff = qw.effect('qra-7b', 'leolm-llama2-7b', 'pol', 'deu', 'ntrex', mode)
        sec[mode] = {'pol': eff['langA']['pol'], 'deu': eff['langB']['deu'], 'mean': eff['mean']}
        sec[mode]['verdict'] = verdict_pair(eff, 'pol', 'deu')
        def wp(m_model, lang):
            return qw.kl16_point(m_model, 'ntrex', lang) if mode == 'per_token' else qw.kl16_sum_point(m_model, 'ntrex', lang)
        wA_pt = 0.5 * math.log2(wp('leolm-llama2-7b', 'pol') / wp('qra-7b', 'pol'))
        wB_pt = 0.5 * math.log2(wp('qra-7b', 'deu') / wp('leolm-llama2-7b', 'deu'))
        def wb(m_model, lang):
            return qw.kl16_boot(m_model, 'ntrex', lang, sum_mode=(mode == 'same_text'))
        wA_b = 0.5 * np.log2(wb('leolm-llama2-7b', 'pol') / wb('qra-7b', 'pol'))
        wB_b = 0.5 * np.log2(wb('qra-7b', 'deu') / wb('leolm-llama2-7b', 'deu'))
        sec[mode]['without_english'] = {
            'pol': summarize(wA_b, wA_pt), 'deu': summarize(wB_b, wB_pt),
            'mean': summarize((wA_b + wB_b) / 2.0, (wA_pt + wB_pt) / 2.0)}
    unt = {}
    common = sorted(qw.langs('qra-7b', 'ntrex') & qw.langs('leolm-llama2-7b', 'ntrex'))
    for l in common:
        if l in ('eng', 'pol', 'deu'):
            continue
        pt = qw.point_delta('leolm-llama2-7b', 'ntrex', l, 'per_token') - qw.point_delta('qra-7b', 'ntrex', l, 'per_token')
        bt = qw.boot_delta('leolm-llama2-7b', 'ntrex', l, 'per_token') - qw.boot_delta('qra-7b', 'ntrex', l, 'per_token')
        unt[l] = summarize(bt, pt)
    sec['untaught_per_token'] = unt
    out['weights']['ntrex | llama2'] = sec

    pair_specs = [('mistral bul/pol', 'bggpt-7b', 'bielik-7b', 'bul', 'pol'),
                  ('mistral bul/deu', 'bggpt-7b', 'leolm-7b', 'bul', 'deu')]
    pair_verdicts = {}
    for label, mA, mB, lA, lB in pair_specs:
        psec = {}
        for mode in ('same_text', 'per_token'):
            eff = qw.effect(mA, mB, lA, lB, 'ntrex', mode)
            psec[mode] = {lA: eff['langA'][lA], lB: eff['langB'][lB],
                          'mean': eff['mean'], 'verdict': verdict_pair(eff, lA, lB),
                          'models': [mA, mB]}
            def wp(m_model, lang):
                return qw.kl16_point(m_model, 'ntrex', lang) if mode == 'per_token' else qw.kl16_sum_point(m_model, 'ntrex', lang)
            wA_pt = 0.5 * math.log2(wp(mB, lA) / wp(mA, lA))
            wB_pt = 0.5 * math.log2(wp(mA, lB) / wp(mB, lB))
            def wb(m_model, lang):
                return qw.kl16_boot(m_model, 'ntrex', lang, sum_mode=(mode == 'same_text'))
            wA_b = 0.5 * np.log2(wb(mB, lA) / wb(mA, lA))
            wB_b = 0.5 * np.log2(wb(mA, lB) / wb(mB, lB))
            psec[mode]['without_english'] = {
                lA: summarize(wA_b, wA_pt), lB: summarize(wB_b, wB_pt),
                'mean': summarize((wA_b + wB_b) / 2.0, (wA_pt + wB_pt) / 2.0)}
        same = psec['same_text']; tok = psec['per_token']
        if same['mean']['hi'] is not None and same['mean']['hi'] < 0.12:
            v = 'не повторено'
        elif (same[lA]['lo'] > 0 and same[lB]['lo'] > 0 and tok[lA]['lo'] > 0):
            v = 'повторено'
        else:
            v = 'невизначено'
        psec['unit'] = 'same_text'
        psec['verdict'] = v
        pair_verdicts[label] = v
        unt = {}
        common = sorted(qw.langs(mA, 'ntrex') & qw.langs(mB, 'ntrex'))
        for l in common:
            if l in ('eng', lA, lB):
                continue
            pt = qw.point_delta(mB, 'ntrex', l, 'same_text') - qw.point_delta(mA, 'ntrex', l, 'same_text')
            bt = qw.boot_delta(mB, 'ntrex', l, 'same_text') - qw.boot_delta(mA, 'ntrex', l, 'same_text')
            unt[l] = summarize(bt, pt)
        psec['untaught_same_text'] = unt
        out['weights'][f'ntrex | {label}'] = psec
    if all(v == 'повторено' for v in pair_verdicts.values()):
        out['weights']['ntrex | third language on Mistral'] = {'verdict': 'узгоджується'}
    elif any(v == 'не повторено' for v in pair_verdicts.values()):
        out['weights']['ntrex | third language on Mistral'] = {'verdict': 'не повторено'}
    else:
        out['weights']['ntrex | third language on Mistral'] = {'verdict': 'невизначено'}

    out['seed'] = SEED
    out['boot'] = B
    out['commits'] = {'raw': COL_COMMIT, 'support': BITS_COMMIT}
    return out

if __name__ == '__main__':
    print(json.dumps(main(), ensure_ascii=False, indent=2))
