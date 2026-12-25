#!/usr/bin/env python3
"""D-A12 checks. Prints gate values and relative differences only, never a KL value.
  da12_gates.py smoke <out/model.cuda>              gates of a smoke run
  da12_gates.py cmp <dir A> <dir B>                 two smoke runs: same n, NLL within 1e-5, KL of every window within 0.1 %
  da12_gates.py full <out/model.cuda> <model>       gates of a real run and its six csv files
  da12_gates.py pair <9b|7b|4b> <elapsed> <limit> <dir>   exit 3 when both models of the pair do not fit into the rest
  da12_gates.py forecast <log.txt> <eng.ids> <elapsed> <T9> <T4> <limit>   exit 3 when the whole order would pass the limit"""
import csv
import json
import math
import pathlib
import re
import sys

LANGS = "eng ukr bul pol deu tur".split()


def rows(f):
    return {(r["scheme"], r["window"]): r for r in csv.DictReader(open(f))}


def short(G):
    bad = [x for x, ok in G.get("kl_above_self_100x", {}).items() if not ok]
    nll = max(map(abs, G.get("nll_against_hf", {}).values()), default=None)
    return (f"pass={G.get('pass')} finite={G.get('finite')} same_tokens={G.get('same_tokens')} self={G.get('self_kl_per_token')} "
            f"nll_hf_max={nll} bpw={G.get('bpw')} bpw_ok={G.get('bpw_in_range')} above_self_bad={bad} numpy={G.get('numpy_kl_window0_relative')}")


if sys.argv[1] == "pair":          # pair elapsed limit dir: core 25 Dec 19:27, a pair with one model gives no verdict
    p, el, lim, d = sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), pathlib.Path(sys.argv[5])
    fc = json.loads((d / "pairs.json").read_text())
    done = [d.parent / f"da12.time.{m}" for m in ("bggpt-9b", "mamaylm-9b")]
    r = 1.0                        # the measured 9B pair over its forecast without the margin
    if p != "9b" and all(f.exists() for f in done):
        r = max(0.8, sum(float(f.read_text()) for f in done) / (fc["9b"] / 1.1))   # floor: caution
    est = fc[p] * r
    print(f"DA12PAIR {p}: forecast {est:.0f} s (measured/forecast {r:.2f}), left {lim - el:.0f} s: {'start' if el + est <= lim else 'not started'}")
    sys.exit(0 if el + est <= lim else 3)
if sys.argv[1] == "forecast":      # log ids elapsed T9 T4 limit: T9, T4 = seconds of the smoke runs (conversion and quantization)
    log, ids = open(sys.argv[2], errors="replace").read(), open(sys.argv[3]).read().splitlines()
    el, t9, t4, lim = map(float, sys.argv[4:8])
    nw, sec = re.findall(r"\[llamacpp_kl\] eng: (\d+) windows, \d+ tokens, ([\d.]+) s", log)[-1]
    k9 = float(sec) / sum(math.ceil(len(l.split()) / 256) for l in ids[:int(nw)]) * 318      # 318 chunk passes of a 9B model
    rest = (t9 + k9) + k9 + 2 * 0.8 * (t9 + k9) + (t4 + 0.5 * k9) + 0.5 * k9      # bggpt-9b, mamaylm-9b, two 7B, two 4B
    total = el + 1.1 * rest
    pairs = {"9b": 1.1 * ((t9 + k9) + k9), "7b": 1.1 * 1.6 * (t9 + k9), "4b": 1.1 * ((t4 + 0.5 * k9) + 0.5 * k9)}
    if len(sys.argv) > 8:
        pathlib.Path(sys.argv[8], "pairs.json").write_text(json.dumps(pairs))
    print("DA12FORECAST pairs " + " ".join(f"{a} {b:.0f} s" for a, b in pairs.items()))
    print(f"DA12FORECAST one 9B pass {k9:.0f} s, preparation 9B {t9:.0f} s 4B {t4:.0f} s: whole order {total:.0f} s of {lim:.0f} allowed")
    sys.exit(0 if total <= lim else 3)
if sys.argv[1] == "cmp":
    a, b = (next(pathlib.Path(d).glob("ntrexgguf_*.csv")) for d in sys.argv[2:4])
    p, q = rows(a), rows(b)
    assert p.keys() == q.keys()
    n = all(p[k]["n"] == q[k]["n"] for k in p)
    nll = max(abs(float(q[k]["nfp"]) / float(p[k]["nfp"]) - 1) for k in p)
    kl = max(abs(float(q[k]["kl_sum"]) / float(p[k]["kl_sum"]) - 1) for k in p if k[0] == "Q4_K_M")
    ok = n and nll <= 1e-5 and kl <= 1e-3
    print(f"DA12CMP {'PASS' if ok else 'FAIL'} byte_identical={a.read_bytes() == b.read_bytes()} n_same={n} nfp_rel={nll:.1e} q4_kl_rel={kl:.1e}")
    sys.exit(0 if ok else 1)
d = pathlib.Path(sys.argv[2])
meta = json.loads((d / "meta.json").read_text())
G = meta["gates"]
if sys.argv[1] == "smoke":
    print("DA12SMOKE", d.parent.name, meta["model"], "PASS" if G["pass"] else "FAIL", short(G))
    sys.exit(0 if G["pass"] else 1)
model = sys.argv[3]
err = []
if meta["model"] != model or list(meta["formats"]) != ["F16", "Q4_K_M"]:
    err.append(f"meta: {meta['model']} {list(meta['formats'])}")
for x in LANGS:
    f = d / f"ntrexgguf_{x}.csv"
    if not f.exists():
        err.append(f"no {f.name}")
        continue
    r = rows(f)
    q4, own = ([k[1] for k in r if k[0] == s] for s in ("Q4_K_M", "self"))
    if len(q4) != 32 or not own or not all(math.isfinite(float(v[c])) for v in r.values() for c in ("kl_sum", "nfp", "nq")):
        err.append(f"{f.name}: {len(q4)} windows, self {len(own)}, or not finite")
if not G["pass"]:
    err.append("gates of the script")
print("DA12GATE", model, "FAIL " + "; ".join(err) if err else "PASS", short(G))
sys.exit(1 if err else 0)
