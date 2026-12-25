#!/usr/bin/env python3
"""D-A12 checks. Prints gate values and relative differences only, never a KL value.
  da12_gates.py smoke <out/model.cuda>              gates of a smoke run
  da12_gates.py cmp <dir A> <dir B>                 two smoke runs: same n, NLL within 1e-5, KL of every window within 0.1 %
  da12_gates.py full <out/model.cuda> <model>       gates of a real run and its six csv files
  da12_gates.py forecast <log.txt> <eng.ids> <elapsed s>   exit 1 when the whole order would take more than 13100 s of L4"""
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


if sys.argv[1] == "forecast":
    log, ids, el = open(sys.argv[2], errors="replace").read(), open(sys.argv[3]).read().splitlines(), float(sys.argv[4])
    nw, sec = re.findall(r"\[llamacpp_kl\] eng: (\d+) windows, \d+ tokens, ([\d.]+) s", log)[-1]
    per = float(sec) / sum(math.ceil(len(l.split()) / 256) for l in ids[:int(nw)])
    total = el + 2 * per * 318 + 600 + 4 * 900       # 318 chunk passes per 9B model; one more 9B conversion; four smaller models
    print(f"DA12FORECAST {per:.1f} s per chunk, one 9B {per * 318:.0f} s, whole order {total / 3600:.1f} h = {total * 2.73 / 3600:.1f} units")
    sys.exit(0 if total <= 13100 else 1)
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
