#!/bin/bash
# Mirror (~/tenzo-refs/bits-raw/_colab/bits/<dir>) -> git: csv and meta.json only, gates, sha256 of every npz, commit, push.
#   publish.sh <dir, e.g. mistral-7b.legacy32> "<commit message>"
cd "$(dirname "$0")/../../.." || exit 3
D=$1; A=~/tenzo-refs/bits-raw/_colab/bits/$D; R=results/2026-12-22_bits_colab/bits/$D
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
python3 $W/gates_check_bits.py --dir "$R" 2>/dev/null || python3 scripts/colab/bits/gates_check_bits.py --dir "$R"
git add "$R" && git commit -qm "$2" && git push -q origin HEAD; git log -1 --oneline | cut -c1-90; git status -sb | head -1
