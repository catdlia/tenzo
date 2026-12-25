#!/bin/bash
# Order D-A17: to git go only the meta.json of the six cells of a model, or a pair's power_<pair>.json. Translations
# (outputs.jsonl) stay outside git.   publish_da17.sh meta <dev|devtest> <model> | publish_da17.sh power <pair>
cd "$(dirname "$0")/../../.." || exit 3
A=$HOME/tenzo-refs/bits-raw/_colab_da17/out; R=results/2026-12-22_req/core_da17
if [ "$1" = meta ]; then
  src=(); for f in "$A/$2/$3"/{fp,u16,u8}/*/meta.json; do [ -f "$f" ] && src+=("$f"); done
  [ ${#src[@]} = 6 ] || exit 4
  msg="data(bits-colab): order D-A17, $3 $2 meta, Colab L4, a4fe01c1"
else
  src=("$A/power_$2.json"); [ -f "${src[0]}" ] || exit 4
  msg="data(bits-colab): order D-A17, probe power of pair $2"
fi
exec 9>/tmp/tenzo-colab-scratch/git.lock; flock 9
dst=(); for f in "${src[@]}"; do d=$R/${f#"$A"/}; mkdir -p "${d%/*}"; cp "$f" "$d" || exit 5; dst+=("$d"); done
git add "${dst[@]}" && git commit -qm "$msg" -- "${dst[@]}" && git push -q origin HEAD; git log -1 --format=%h
