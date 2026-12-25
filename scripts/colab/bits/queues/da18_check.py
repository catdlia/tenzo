#!/usr/bin/env python3
"""D-A18 / D-A19 gate checks on the VM (cloud), run from the clone at core's commit; core's bits_da18_da19.py is not changed and
its verdicts are not run here (core opens them). Only gate results are printed, no KL or effect numbers.

  da18_check.py model DIR ROT     one measurement: rotation and ids group in meta, eager < 1e-3, GPU name, every language with
                                  fp and u8..u64 in 32 windows, KL falling with the number of levels
  da18_check.py a18 OUT           the four D-A18 models together: same card and versions, same tokens, the NLL gate on WMT24++
  da18_check.py rot PAIR OUT19 [OUT18]  the rot 1 and 2 runs of a pair: same card and versions, same tokens (9b: also as rot 0)
  da18_check.py forecast FIRST_S SPENT_S LIM_S UNITS   D-A18 after its first model: 4 models like the first; exit 3 when over
  da18_check.py selftest
"""
import csv
import json
import pathlib
import sys

sys.path[:0] = ["scripts", "python"]

LEVELS = (8, 11, 16, 23, 32, 64)
MODELS18 = ("gemma-2-9b", "gemma-2-9b-it", "mamaylm-9b", "bggpt-9b")
TAUGHT = {"mamaylm-9b": ("ukr", "bggpt-9b"), "bggpt-9b": ("bul", "mamaylm-9b")}
PAIRS = {"9b": ("mamaylm-9b", "bggpt-9b"), "7b": ("bielik-7b", "leolm-7b")}
GROUP = {"gemma-2-9b": "gemma2", "gemma-2-9b-it": "gemma2", "mamaylm-9b": "gemma2", "bggpt-9b": "gemma2",
         "bielik-7b": "mistral", "leolm-7b": "mistral"}


def meta(d):
    return json.loads((pathlib.Path(d) / "meta.json").read_text(encoding="utf-8"))


def windows(d):
    """{(corpus, lang): {scheme: {window: (n, kl, lp)}}} of a windows.csv written by bits_da16.measure_model."""
    out = {}
    with open(pathlib.Path(d) / "windows.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault((r["corpus"], r["lang"]), {}).setdefault(r["scheme"], {})[int(r["window"])] = (
                int(r["n"]), float(r["kl_sum"]), float(r["lp_fp_sum"]))
    return out


def hw(m):
    info = m.get("info", {})
    return (tuple(info.get("gpus") or [info.get("device")]), m.get("gpu_name"), info.get("torch"), info.get("transformers"))


def tokens(w):
    return {k: tuple(v["fp"][i][0] for i in sorted(v["fp"])) for k, v in w.items()}


def nll(w, lang):
    cells = w[("wmt24pp", lang)]["fp"].values()
    return -sum(c[2] for c in cells) / sum(c[0] for c in cells)


def done(label, bad, extra=""):
    print(f"DA18GATE {label}: {'PASS' if not bad else 'FAIL ' + str(sorted(set(bad)))[:600]}{extra}", flush=True)
    sys.exit(1 if bad else 0)


def check_model(d, rot):
    m, w, bad = meta(d), windows(d), []
    name = m.get("run")
    if (m.get("rot_pre"), m.get("rot_seed")) != (int(rot), 0):
        bad.append(f"rotation {m.get('rot_pre')}/{m.get('rot_seed')}")
    if m.get("ids_group") != GROUP.get(name):
        bad.append(f"ids_group {m.get('ids_group')} for {name}")
    eager = m.get("eager_max_abs_dlp")
    if not (isinstance(eager, (int, float)) and eager < 1e-3 and m.get("n_eager_windows", 0) > 0):
        bad.append(f"eager {eager}")
    if not m.get("gpu_name"):
        bad.append("no GPU name")
    for corpus, langs in m.get("corpora", {}).items():
        for lang in langs:
            cell = w.get((corpus, lang), {})
            if any(len(cell.get(s, {})) != 32 for s in ["fp"] + [f"u{L}" for L in LEVELS]):
                bad.append(f"{corpus}/{lang}: schemes or windows missing")
                continue
            sums = [sum(v[1] for v in cell[f"u{L}"].values()) for L in LEVELS]
            if not all(b < a for a, b in zip(sums, sums[1:])):
                bad.append(f"{corpus}/{lang}: KL not falling")
    done(f"{name} rot{rot}", bad, f" (eager max |dlp| {eager:.1e})" if isinstance(eager, float) else "")


def check_a18(out):
    out, bad = pathlib.Path(out), []
    ms = {n: meta(out / n) for n in MODELS18}
    ws = {n: windows(out / n) for n in MODELS18}
    if len({hw(m) for m in ms.values()}) != 1:
        bad.append("different card or versions")
    ref = tokens(ws["gemma-2-9b"])
    bad += [f"tokens of {n} differ from the base" for n in MODELS18 if tokens(ws[n]) != ref]
    base, inst = ws["gemma-2-9b"], ws["gemma-2-9b-it"]
    if not nll(base, "eng") < nll(inst, "eng"):
        bad.append("NLL: pretrained English not lower than instruct")
    for m, (lang, sib) in TAUGHT.items():
        if not nll(ws[m], lang) < nll(inst, lang):
            bad.append(f"NLL: {m} {lang} not lower than instruct")
        if not nll(ws[m], lang) < nll(ws[sib], lang):
            bad.append(f"NLL: {m} {lang} not lower than the sibling")
    done("four models", bad)


def check_rot(pair, out19, out18=None):
    out19, bad = pathlib.Path(out19), []
    dirs = {(m, k): out19 / m / f"rot{k}" for m in PAIRS[pair] for k in (1, 2)}
    if out18:
        dirs.update({(m, 0): pathlib.Path(out18) / m for m in PAIRS[pair]})
    ms = {k: meta(d) for k, d in dirs.items()}
    ts = {k: tokens(windows(d)) for k, d in dirs.items()}
    if len({hw(m) for m in ms.values()}) != 1:
        bad.append("different card or versions")
    first = ts[(PAIRS[pair][0], 1)]
    for k, t in ts.items():
        if any(t.get(cell) != v for cell, v in first.items() if cell in t) or not set(first) & set(t):
            bad.append(f"tokens of {k[0]} rot{k[1]} differ")
    done(f"pair {pair} rotations", bad)


def forecast(first, spent, lim, units):
    total = spent + 3 * first * 1.05
    print(f"DA18FORECAST first model {first:.0f} s; D-A18 {total * units / lim:.1f} of {units:.0f} units ({total:.0f} s of {lim:.0f}): "
          f"{'fits' if total <= lim else 'OVER'}", flush=True)
    sys.exit(0 if total <= lim else 3)


def selftest():
    import contextlib
    import io
    import tempfile
    ok = []

    def rc(fn, *a):
        o = io.StringIO()
        try:
            with contextlib.redirect_stdout(o):
                fn(*a)
        except SystemExit as e:
            return e.code
        return None

    def make(d, name, rot=0, gpu="NVIDIA A100-SXM4-40GB", eager=1e-5, lp=-200.0, n=100, rise=False, group=None):
        d.mkdir(parents=True, exist_ok=True)
        langs = ["eng", "ukr", "bul"]
        (d / "meta.json").write_text(json.dumps(dict(run=name, rot_pre=rot, rot_seed=0, ids_group=group or GROUP[name],
            eager_max_abs_dlp=eager, n_eager_windows=4, gpu_name=gpu, info=dict(gpus=[gpu], torch="2", transformers="5"),
            corpora={"wmt24pp": langs})))
        with open(d / "windows.csv", "w") as f:
            f.write("corpus,lang,scheme,window,n,kl_sum,lp_fp_sum,p2_sum\n")
            for lang in langs:
                for wi in range(32):
                    f.write(f"wmt24pp,{lang},fp,{wi},{n},0,{lp if not isinstance(lp, dict) else lp[lang]},1\n")
                    for i, L in enumerate(LEVELS):
                        f.write(f"wmt24pp,{lang},u{L},{wi},{n},{(i + 1) if rise else (10 - i)},0,1\n")

    good = {"gemma-2-9b": dict(eng=-100, ukr=-300, bul=-300), "gemma-2-9b-it": dict(eng=-150, ukr=-250, bul=-250),
            "mamaylm-9b": dict(eng=-160, ukr=-150, bul=-260), "bggpt-9b": dict(eng=-160, ukr=-260, bul=-150)}
    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t)
        for name in MODELS18:
            make(t / "a" / name, name, lp=good[name])
        ok.append(rc(check_model, t / "a" / "bggpt-9b", 0) == 0)
        ok.append(rc(check_a18, t / "a") == 0)
        make(t / "x", "bggpt-9b", eager=2e-3)
        ok.append(rc(check_model, t / "x", 0) == 1)
        make(t / "x", "bggpt-9b", rise=True)
        ok.append(rc(check_model, t / "x", 0) == 1)
        make(t / "x", "bggpt-9b", rot=1)
        ok.append(rc(check_model, t / "x", 2) == 1)
        make(t / "x", "bggpt-9b", group="llama3")
        ok.append(rc(check_model, t / "x", 0) == 1)
        for m in PAIRS["9b"]:
            for k in (1, 2):
                make(t / "r" / m / f"rot{k}", m, rot=k, lp=good[m])
        ok.append(rc(check_rot, "9b", t / "r", t / "a") == 0)
        make(t / "r" / "bggpt-9b" / "rot2", "bggpt-9b", rot=2, lp=good["bggpt-9b"], n=99)
        ok.append(rc(check_rot, "9b", t / "r", t / "a") == 1)
        make(t / "r" / "bggpt-9b" / "rot2", "bggpt-9b", rot=2, lp=good["bggpt-9b"], gpu="NVIDIA L4")
        ok.append(rc(check_rot, "9b", t / "r", t / "a") == 1)
        make(t / "a" / "mamaylm-9b", "mamaylm-9b", lp=dict(eng=-160, ukr=-270, bul=-260))
        ok.append(rc(check_a18, t / "a") == 1)
        ok.append(rc(forecast, 3000.0, 3500.0, 16893.0, 45.0) == 0 and rc(forecast, 5000.0, 5500.0, 16893.0, 45.0) == 3)
    print(f"da18_check selftest: {'PASS' if all(ok) else 'FAIL ' + str(ok)} ({sum(ok)}/{len(ok)})")
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "model":
        check_model(a[0], a[1])
    elif cmd == "a18":
        check_a18(a[0])
    elif cmd == "rot":
        check_rot(*a)
    elif cmd == "forecast":
        forecast(*map(float, a))
    elif cmd == "selftest":
        selftest()
    else:
        sys.exit(f"unknown command {cmd}")
