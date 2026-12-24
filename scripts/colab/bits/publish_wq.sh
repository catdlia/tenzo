#!/bin/bash
# Mirror (~/tenzo-refs/bits-raw/_colab/bits/<dir>) -> git: csv and meta.json only, gates, sha256 of every npz, commit, push.
# Order core_3 (stage wq, weights quantized): own mirror, own directory in git, gate = KL falls with L in every language.
#   publish_wq.sh <dir, e.g. granite-3.3-2b.legacy32> "<commit message>" [_colab_wq_siblings core_9]
cd "$(dirname "$0")/../../.." || exit 3
D=$1; A=~/tenzo-refs/bits-raw/${3:-_colab_wq}/bits/$D; R=results/2026-12-22_req/${4:-core_3}/$D
python3 - "$A" "$R" <<'P' || exit 4
import csv, hashlib, json, pathlib, shutil, sys
a, r = map(pathlib.Path, sys.argv[1:])
m = json.loads((a / "meta.json").read_text()); r.mkdir(parents=True, exist_ok=True)
for k, v in m["runs"].items():
    assert hashlib.sha256((a / f"{k}.npz").read_bytes()).hexdigest() == v["npz_sha256"], k
    n = {}
    for x in csv.DictReader(open(a / f"{k}.csv")):
        n.setdefault(x["scheme"], []).append(int(x["n"]))
    assert len({tuple(t) for t in n.values()}) == 1 and all(len(t) == v["windows"] for t in n.values()), (k, "rows")
    new, old = a / f"{k}.csv", r / f"{k}.csv"
    assert new.stat().st_size < 5 * 2 ** 20 and (not old.exists() or old.read_bytes() == new.read_bytes()), (k, "differs from git")
    shutil.copy2(new, old)
shutil.copy2(a / "meta.json", r / "meta.json")
print(len(m["runs"]), "runs, sha ok:", " ".join(m["runs"]), "| minutes", round(sum(v["seconds"] for v in m["runs"].values()) / 60, 1))
P
python3 - "$R" <<'P'
import collections, csv, pathlib, sys
bad = []
for f in sorted(pathlib.Path(sys.argv[1]).glob("*.csv")):
    k = collections.Counter(); n = collections.Counter()
    for r in csv.DictReader(open(f)):
        k[r["scheme"]] += float(r["kl_sum"]); n[r["scheme"]] += int(r["n"])
    ls = sorted((int(s[1:]), s) for s in k if s[0] == "w")
    c = [k[s] / n[s] for _, s in ls]
    print(f.stem, " ".join(f"{s}={x:.4g}" for (_, s), x in zip(ls, c)))
    if len(ls) != 6 or any(a <= b for a, b in zip(c, c[1:])): bad.append(f.stem)
print("GATE", "PASS" if not bad else f"FAIL {bad}")
P
git add "$R" && git commit -qm "$2" && git push -q origin HEAD; git log -1 --oneline | cut -c1-90; git status -sb | head -1
