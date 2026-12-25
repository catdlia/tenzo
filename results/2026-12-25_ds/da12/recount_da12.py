#!/usr/bin/env python3
"""Independent recount of D-A12 (Q4_K_M sibling effect) from pinned raw CSVs (6b384dbf).

Own code: no bits_da12.py and no JSON verdict files are imported or read. Bootstrap windows are the second
default_rng(0) draw of bits_support.py/B=10000 over 32 NTREX windows (the first draw is consumed as in D-A7);
half-log is clipped to [-1, 2] as in D-A7; rule: not repeated first (hi(M)<0.12), repeated if both lo>0.
"""
import csv
import io
import json
import pathlib
import subprocess

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
COMMIT = "6b384dbfb911db26d3fd23abeb8b9fc57b3cccb0"
B, NW, SEED = 10000, 32, 0
PAIRS = {
    "4b": ("mamaylm-4b", "ukr", "bggpt-4b", "bul"),
    "9b": ("mamaylm-9b", "ukr", "bggpt-9b", "bul"),
    "7b": ("bielik-7b", "pol", "leolm-7b", "deu"),
}
LANGS = ("eng", "ukr", "bul", "pol", "deu", "tur")


def git_show(path):
    p = subprocess.run(["git", "show", f"{COMMIT}:{path}"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode:
        raise FileNotFoundError(path)
    return p.stdout.decode("utf-8")


def load_model(model):
    out = {}
    for lang in LANGS:
        text = git_show(f"results/2026-12-22_support/gguf_da12/{model}.cuda/ntrexgguf_{lang}.csv")
        rows = [r for r in csv.DictReader(io.StringIO(text)) if r["scheme"] == "Q4_K_M"]
        rows.sort(key=lambda r: int(r["window"]))
        assert len(rows) == NW and [int(r["window"]) for r in rows] == list(range(NW)), (model, lang)
        out[lang] = dict(kl=np.array([float(r["kl_sum"]) for r in rows]), n=np.array([float(r["n"]) for r in rows]))
    return out


def draws():
    rng = np.random.default_rng(SEED)
    def one():
        idx = rng.integers(0, NW, (B, NW))
        C = np.zeros((B + 1, NW))
        C[0] = 1
        np.add.at(C, (np.repeat(np.arange(1, B + 1), NW), idx.ravel()), 1)
        return C
    one()
    return one()


def ci(arr):
    arr = np.asarray(arr, float)
    good = arr[1:][np.isfinite(arr[1:])]
    return dict(point=float(arr[0]), lo=float(np.percentile(good, 2.5)), hi=float(np.percentile(good, 97.5)))


def half_log(num, den):
    return np.clip(0.5 * np.log2(num / den), -1.0, 2.0)


def main():
    C = draws()
    res = {"commit": COMMIT, "b": B, "seed": SEED, "pairs": {}}
    for pid, (mA, lA, mB, lB) in PAIRS.items():
        models = {mA: load_model(mA), mB: load_model(mB)}
        for lang in LANGS:
            ns = {m: models[m][lang]["n"] for m in (mA, mB)}
            assert np.array_equal(ns[mA], ns[mB]), (pid, lang, "tokens differ")
        D = {}
        clipped = 0
        clipped_boot = 0
        for m in (mA, mB):
            D[m] = {}
            for lang in LANGS:
                kl = (C @ models[m][lang]["kl"]) / (C @ models[m][lang]["n"])
                keng = (C @ models[m]["eng"]["kl"]) / (C @ models[m]["eng"]["n"])
                raw = 0.5 * np.log2(kl / keng)
                clipped += int(np.sum((raw[0] < -1) | (raw[0] > 2)))
                clipped_boot += int(np.sum((raw[1:] < -1) | (raw[1:] > 2)))
                D[m][lang] = half_log(kl, keng)
        dA = D[mB][lA] - D[mA][lA]
        dB = D[mA][lB] - D[mB][lB]
        M = 0.5 * (dA + dB)
        qA, qB, qM = ci(dA), ci(dB), ci(M)
        verdict = ("не повторено" if qM["hi"] < 0.12 else
                   "повторено" if qA["lo"] > 0 and qB["lo"] > 0 else "невизначено")
        res["pairs"][pid] = dict(models=[mA, mB], langs=[lA, lB], first=qA, second=qB, mean=qM,
                                 verdict=verdict, clipped_point_cells=clipped,
                                 clipped_boot_cells=clipped_boot)
        # untaught signed differences and placebo max over pairs of untaught langs
        untaught = [x for x in LANGS if x not in ("eng", lA, lB)]
        signed = {x: float((D[mB][x] - D[mA][x])[0]) for x in untaught}
        plac = {}
        for i in range(len(untaught)):
            for j in range(i + 1, len(untaught)):
                x, y = untaught[i], untaught[j]
                plac[f"{x}-{y}"] = float(np.abs((D[mB][x] - D[mA][x] - D[mB][y] + D[mA][y]))[0] / 2)
        res["pairs"][pid]["untaught_signed"] = signed
        res["pairs"][pid]["placebo_max"] = max(plac.values()) if plac else None
        res["pairs"][pid]["placebo_pairs"] = plac
    out = ROOT / "results/2026-12-25_ds/da12/recount_result.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    for pid, r in res["pairs"].items():
        print(pid, r["verdict"],
              f"first {r['first']['point']:+.4f} [{r['first']['lo']:+.4f}, {r['first']['hi']:+.4f}]",
              f"second {r['second']['point']:+.4f} [{r['second']['lo']:+.4f}, {r['second']['hi']:+.4f}]",
              f"mean {r['mean']['point']:+.4f} [{r['mean']['lo']:+.4f}, {r['mean']['hi']:+.4f}]",
              "clipped", r["clipped_point_cells"], r["clipped_boot_cells"], "placebo_max", r["placebo_max"])
    return res


if __name__ == "__main__":
    main()
