#!/bin/bash
# Order D-A11: check one model on the laptop mirror with the same gates as on the VM, then csv and meta.json only to git
# (npz and ids stay out: text can be rebuilt from them). Prints no KL value.   publish_da11.sh <model.regime> "<message>"
cd "$(dirname "$0")/../../.." || exit 3
D=$1; A=~/tenzo-refs/bits-raw/_colab_da11/bits; R=results/2026-12-22_req/core_da11/$D
python3 -I scripts/colab/bits/queues/da11_gates.py "$A" "${D%.*}" || exit 4
mkdir -p "$R" && cp "$A/$D"/*.csv "$A/$D/meta.json" "$R/" || exit 5
[ -z "$(find "$R" -size +5M)" ] || { echo "a file over 5 MB"; exit 6; }
git add "$R" && git commit -qm "$2" && git push -q origin HEAD; git log -1 --format=%h; git status -sb | head -1
