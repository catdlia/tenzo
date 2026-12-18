#!/usr/bin/env python3
"""K3: parity of the same run on two devices (rules in results/2026-12-18_kvlib/PLAN.md).

    python scripts/kvlib_compare_devices.py --ref smoke/cpu/qwen2.5-0.5b --got smoke/t4/qwen2.5-0.5b --out parity.json
"""
import argparse
import json
import pathlib

BASE_TOL, QUANT_TOL, REL_TOL_PP = 1e-3, 0.05, 0.02


def read(path):
    header, rows, cur = None, {}, None
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("#"):
            header = ln
        elif ln.startswith("w "):
            _, wid, n, nll = ln.split()
            cur = int(wid)
            rows[cur] = [int(n), float(nll)]
        elif ln.startswith("lp "):
            rows[cur].append([float(x) for x in ln.split()[1:]])
    return header, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--got", required=True)
    ap.add_argument("--base", default="fp")
    ap.add_argument("--scheme", default="S3_s4r32")
    ap.add_argument("--langs", default="en,uk")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    ref, got = pathlib.Path(a.ref), pathlib.Path(a.got)
    rep = {"ref": a.ref, "got": a.got, "files": {}, "rel_pp": {}}
    base_ok = quant_ok = True
    nll = {}
    for name in (a.base, a.scheme):
        for lang in a.langs.split(","):
            (hr, r), (hg, g) = read(ref / f"{name}_{lang}.txt"), read(got / f"{name}_{lang}.txt")
            assert hr == hg, (hr, hg)
            assert sorted(r) == sorted(g) and all(r[w][0] == g[w][0] for w in r), f"{name}_{lang}: windows differ"
            dnll = max(abs(r[w][1] - g[w][1]) for w in r)
            dlp = max(abs(x - y) for w in r for x, y in zip(r[w][2], g[w][2]))
            tol = BASE_TOL if name == a.base else QUANT_TOL
            rep["files"][f"{name}_{lang}"] = dict(windows=len(r), max_abs_dnll=dnll, max_abs_dlp=dlp, tol=tol,
                                                  ok=dnll <= tol)
            nll[(name, lang)] = (sum(r[w][1] for w in r), sum(g[w][1] for w in g))
    for lang in a.langs.split(","):
        rel = [100 * (nll[(a.scheme, lang)][i] - nll[(a.base, lang)][i]) / nll[(a.base, lang)][i] for i in (0, 1)]
        rep["rel_pp"][lang] = dict(ref=rel[0], got=rel[1], diff=rel[1] - rel[0], ok=abs(rel[1] - rel[0]) <= REL_TOL_PP)
    base_ok = all(v["ok"] for k, v in rep["files"].items() if k.startswith(a.base + "_"))
    quant_ok = all(v["ok"] for k, v in rep["files"].items() if k.startswith(a.scheme + "_")) and \
        all(v["ok"] for v in rep["rel_pp"].values())
    rep["baseline_pass"], rep["quantized_pass"] = base_ok, quant_ok
    text = json.dumps(rep, indent=1)
    print(text)
    if a.out:
        pathlib.Path(a.out).write_text(text + "\n", encoding="utf-8")
    return 0 if base_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
