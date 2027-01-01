#!/usr/bin/env python3
"""Independent CPU recount of the D-A17 Llama-2 probe power (core ds_core_68, 01.01 08:45).

Own implementation: does not import scripts/bits_da17.py. Reads raw FLORES dev references and the
probe outputs.jsonl cells (verified against manifest.sha256), computes sacrebleu chrF++ per-sentence
sufficient statistics, and runs the paired sentence bootstrap power simulation for target n=1012 sentences.
Also reports a descriptive 95% paired-bootstrap interval for the loss chrF++ per language and scheme.

Power definition used here (as reviewed for D-A17):
  * sibling model loss: compressed probe outputs on an independent n=1012 draw from the 992 probe sentences;
  * own model loss: compressed output on a random half of sentences, fp output on the other half;
  * effect = sibling loss - own loss (expectation = half of sibling loss);
  * an inner paired sentence bootstrap of the 1012 target positions gives a 95% percentile lower bound
    for each language; a draw passes iff both language lower bounds are > 0 simultaneously;
  * power = fraction of passing outer draws; threshold 0.8.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys

import numpy as np

LANGS = ("pol", "deu")
SCHEMES = ("u16", "u8")
PROMPT_EXAMPLES = 5
N_PROBE = 992
N_TARGET = 1012
THRESHOLD = 0.8


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_refs(flores_dir: pathlib.Path, lang: str) -> list[str]:
    code = {"pol": "pol_Latn", "deu": "deu_Latn"}[lang]
    p = flores_dir / "dev" / f"{code}.dev"
    lines = p.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 997, (lang, len(lines))
    return lines[PROMPT_EXAMPLES:]


def load_cells(data_root: pathlib.Path, model: str, langs):
    base = data_root / "dev" / model
    out = {}
    for lang in langs:
        for sch in ("fp",) + SCHEMES:
            p = base / sch / lang / "outputs.jsonl"
            rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
            assert len(rows) == N_PROBE, (p, len(rows))
            assert [r["index"] for r in rows] == list(range(PROMPT_EXAMPLES, PROMPT_EXAMPLES + N_PROBE)), p
            out[lang, sch] = rows
    return out


def check_rows(rows, refs, lang):
    for row, ref in zip(rows, refs):
        assert row["ref_sha256"] == sha256_text(ref), (lang, row["index"])
    return True


def chrf_metric():
    from sacrebleu.metrics import CHRF
    import sacrebleu
    return CHRF(word_order=2), sacrebleu.__version__


def sentence_stats(hyps, refs, metric):
    ref_cache = metric._cache_references([refs])
    stats = np.empty((len(hyps), 3 * metric.order), dtype=np.float64)
    for i, hyp in enumerate(hyps):
        stats[i] = metric._compute_segment_statistics(metric._preprocess_segment(hyp), ref_cache[i])
    return stats


def chrf_from_stats(stats, order):
    """Vectorized chrF++ score (0..100) from summed segment statistics [..., 3*order]."""
    stats = np.asarray(stats, dtype=np.float64)
    beta = 2.0
    b2 = beta * beta
    eps = 1e-16
    avg_p = np.zeros(stats.shape[:-1], dtype=np.float64)
    avg_r = np.zeros(stats.shape[:-1], dtype=np.float64)
    for i in range(order):
        n_hyp = stats[..., 3 * i]
        n_ref = stats[..., 3 * i + 1]
        n_match = stats[..., 3 * i + 2]
        prec = np.where(n_hyp > 0, n_match / np.maximum(n_hyp, 1.0), eps)
        rec = np.where(n_ref > 0, n_match / np.maximum(n_ref, 1.0), eps)
        denom = b2 * prec + rec
        avg_p += prec
        avg_r += rec
    if stats.ndim > 1:
        eff = np.zeros(stats.shape[:-1], dtype=np.float64)
        for i in range(order):
            eff += ((stats[..., 3 * i] > 0) & (stats[..., 3 * i + 1] > 0)).astype(np.float64)
        avg_p = np.where(eff > 0, avg_p / np.maximum(eff, 1.0), 0.0)
        avg_r = np.where(eff > 0, avg_r / np.maximum(eff, 1.0), 0.0)
    else:
        eff = 0
        for i in range(order):
            if stats[3 * i] > 0 and stats[3 * i + 1] > 0:
                eff += 1
        if eff > 0:
            avg_p /= eff
            avg_r /= eff
        else:
            avg_p[:] = 0.0
            avg_r[:] = 0.0
    denom = b2 * avg_p + avg_r
    return 100.0 * np.where(denom > 0, (1.0 + b2) * avg_p * avg_r / np.maximum(denom, eps), 0.0)


def paired_power(stats, langs, scheme, seed, b_outer, b_inner, order, n_probe=N_PROBE, n_target=N_TARGET):
    """Run the reviewed probe-power simulation; return power diagnostics for one scheme."""
    rng = np.random.default_rng(seed)
    point_loss = {}
    spread = {}
    for lang in langs:
        s_fp, s_cm = stats[lang, "fp"], stats[lang, scheme]
        score_fp = float(chrf_from_stats(s_fp.sum(axis=0), order))
        score_cm = float(chrf_from_stats(s_cm.sum(axis=0), order))
        point_loss[lang] = score_fp - score_cm
        sent_diff = chrf_from_stats(s_fp, order) - chrf_from_stats(s_cm, order)
        spread[lang] = {
            "mean": float(sent_diff.mean()),
            "sd": float(sent_diff.std(ddof=1)),
            "median": float(np.median(sent_diff)),
            "loss_corpus": float(score_fp - score_cm),
        }

    passes = 0
    per_lang_pass = {lang: 0 for lang in langs}
    se_eff = {lang: [] for lang in langs}
    eff_mean = {lang: [] for lang in langs}
    for _ in range(b_outer):
        idx_sib = rng.integers(0, n_probe, size=n_target)
        idx_own = rng.integers(0, n_probe, size=n_target)
        inner_idx = rng.integers(0, n_target, size=(b_inner, n_target))
        M = np.zeros((b_inner, n_target), dtype=np.float64)
        rows = np.repeat(np.arange(b_inner), n_target)
        np.add.at(M, (rows, inner_idx.ravel()), 1.0)
        ok = True
        for lang in langs:
            s_fp, s_cm = stats[lang, "fp"], stats[lang, scheme]
            mask = rng.random(n_target) < 0.5
            loss_sib = chrf_from_stats(M @ s_fp[idx_sib], order) - chrf_from_stats(M @ s_cm[idx_sib], order)
            own_stats = np.where(mask[:, None], s_cm[idx_own], s_fp[idx_own])
            loss_own = chrf_from_stats(M @ s_fp[idx_own], order) - chrf_from_stats(M @ own_stats, order)
            effect = loss_sib - loss_own
            lo = float(np.percentile(effect, 2.5))
            good = lo > 0.0
            per_lang_pass[lang] += int(good)
            ok = ok and good
            se_eff[lang].append(float(effect.std(ddof=1)))
            eff_mean[lang].append(float(effect.mean()))
        passes += int(ok)

    n_needed = {}
    for lang in langs:
        mean_eff = 0.5 * point_loss[lang]
        se = float(np.mean(se_eff[lang])) if se_eff[lang] else float("nan")
        if mean_eff > 0 and math.isfinite(se) and se > 0:
            # 3.21 ~ 1.96 + 1.25? shared-error joint threshold used in the reviewed probe analysis
            n_needed[lang] = int(math.ceil(n_target * (3.21 * se / mean_eff) ** 2))
        else:
            n_needed[lang] = None
    return {
        "probability": passes / b_outer,
        "threshold": THRESHOLD,
        "pass_": bool(passes / b_outer >= THRESHOLD),
        "n_pass": passes,
        "b_outer": b_outer,
        "b_inner": b_inner,
        "per_language": {lang: per_lang_pass[lang] / b_outer for lang in langs},
        "n_needed_joint": max([v for v in n_needed.values() if v is not None], default=None),
        "n_needed": n_needed,
        "mean_effect": {lang: float(np.mean(eff_mean[lang])) for lang in langs},
        "mean_se_effect": {lang: float(np.mean(se_eff[lang])) for lang in langs},
        "loss": point_loss,
        "sentence_spread": spread,
    }


def loss_ci(stats, langs, scheme, seed, b_boot, order, n_probe=N_PROBE):
    """Descriptive 95% percentile interval of corpus loss chrF++ by paired sentence bootstrap."""
    rng = np.random.default_rng(seed)
    out = {}
    for lang in langs:
        s_fp, s_cm = stats[lang, "fp"], stats[lang, scheme]
        point = float(chrf_from_stats(s_fp.sum(axis=0), order) - chrf_from_stats(s_cm.sum(axis=0), order))
        draws = np.empty(b_boot, dtype=np.float64)
        for b in range(b_boot):
            idx = rng.integers(0, n_probe, size=n_probe)
            a = chrf_from_stats(s_fp[idx].sum(axis=0), order)
            c = chrf_from_stats(s_cm[idx].sum(axis=0), order)
            draws[b] = a - c
        lo, hi = np.percentile(draws, [2.5, 97.5])
        out[lang] = dict(loss=point, lo=float(lo), hi=float(hi),
                         se=float(draws.std(ddof=1)), b_boot=b_boot, seed=seed)
    return out


def selftest():
    metric, version = chrf_metric()
    from sacrebleu import corpus_chrf
    hyps = ["Привіт, світе!", "Це короткий тест перекладу.", ""]
    refs = ["Привіт, світ!", "Це короткий тест.", "Щось"]
    st = sentence_stats(hyps, refs, metric)
    a = float(chrf_from_stats(st.sum(axis=0), metric.order))
    b = float(corpus_chrf(hyps, [refs], word_order=2).score)
    assert abs(a - b) < 1e-9, (a, b)
    assert version
    print(f"selftest ok: chrF++ stats matches corpus_chrf ({a:.6f} vs {b:.6f}, sacrebleu {version})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=pathlib.Path)
    ap.add_argument("--flores", type=pathlib.Path)
    ap.add_argument("--model", default="llama-2-7b")
    ap.add_argument("--langs", default="pol,deu")
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--b-outer", type=int, default=1000)
    ap.add_argument("--b-inner", type=int, default=1000)
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.data_root or not args.flores:
        ap.error("--data-root and --flores are required")
    langs = tuple(args.langs.split(","))
    metric, version = chrf_metric()
    refs = {lang: load_refs(args.flores, lang) for lang in langs}
    cells = load_cells(args.data_root, args.model, langs)
    for lang in langs:
        for sch in ("fp",) + SCHEMES:
            check_rows(cells[lang, sch], refs[lang], lang)
    stats = {}
    for lang in langs:
        for sch in ("fp",) + SCHEMES:
            stats[lang, sch] = sentence_stats([r["hyp"] for r in cells[lang, sch]], refs[lang], metric)
    result = {
        "pair": "llama2",
        "model": args.model,
        "langs": list(langs),
        "n_probe": N_PROBE,
        "n_target": N_TARGET,
        "prompt_examples": PROMPT_EXAMPLES,
        "signature": f"chrF++ (sacrebleu {version}, word_order=2, beta=2)",
        "seed": args.seed,
        "b_outer": args.b_outer,
        "b_inner": args.b_inner,
        "threshold": THRESHOLD,
        "loss_ci_95": {},
        "power": {},
    }
    for i, sch in enumerate(SCHEMES):
        # Separate deterministic stream per scheme, independent from the reference implementation's stream.
        res = paired_power(stats, langs, sch, args.seed + 1009 * i, args.b_outer, args.b_inner, metric.order)
        result["power"][sch] = res
        ci = loss_ci(stats, langs, sch, args.seed + 7919 + 101 * i, 2000, metric.order)
        result["loss_ci_95"][sch] = ci
        print(
            f"{sch}: loss={res['loss']} power={res['probability']:.4f} ({res['n_pass']}/{res['b_outer']}) "
            f"per_lang={res['per_language']} n_needed={res['n_needed_joint']} ci={ci['pol']['lo']:.4f}..{ci['pol']['hi']:.4f}/{ci['deu']['lo']:.4f}..{ci['deu']['hi']:.4f}",
            flush=True,
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
