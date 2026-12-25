#!/bin/bash
# Order D-A17: to git go only the meta.json of the six cells of a model, or a pair's power_<pair>.json. Translations
# (outputs.jsonl) stay outside git.   publish_da17.sh meta <dev|devtest> <model> | publish_da17.sh power <pair>
# | publish_da17.sh step1   (the meta.json of core's six 4-sentence gate cells, under step1/)
cd "$(dirname "$0")/../../.." || exit 3
A=$HOME/tenzo-refs/bits-raw/_colab_da17/out; R=results/2026-12-22_req/core_da17
B=$A
# core 26 Dec: the generation batch of a pair (not in meta.json) goes into the commit of every cell
pairof() { case $1 in mistral-7b|bielik-7b|leolm-7b) echo 7b;; gemma-2-9b-it|mamaylm-9b|bggpt-9b) echo 9b;;
  gemma-3-4b-pt|mamaylm-4b|bggpt-4b) echo 4b;; llama-2-7b|qra-7b|leolm-llama2-7b) echo llama2;; *) echo "$1";; esac; }
batch() { local f=$A/../batch.$(pairof $1); [ -s "$f" ] || return 1; cat "$f"; }
if [ "$1" = step1 ]; then
  B=$HOME/tenzo-refs/bits-raw/_colab_da17; src=(); for f in "$B"/step1/dev/gemma-2-9b-it/{fp,u16,u8}/*/meta.json; do [ -f "$f" ] && src+=("$f"); done
  [ ${#src[@]} = 6 ] || exit 4
  msg="data(bits-colab): order D-A17, step 1 bf16 gates of gemma-2-9b-it, batch 1, Colab A100, 1cb5ff03"
elif [ "$1" = meta ]; then
  src=(); for f in "$A/$2/$3"/{fp,u16,u8}/*/meta.json; do [ -f "$f" ] && src+=("$f"); done
  [ ${#src[@]} = 6 ] || exit 4
  bs=$(batch "$3") || exit 6
  msg="data(bits-colab): order D-A17, $3 $2 meta, batch $bs, Colab A100, bf16, 1cb5ff03"
else
  src=("$A/power_$2.json"); [ -f "${src[0]}" ] || exit 4
  bs=$(batch "$2") || exit 6
  msg="data(bits-colab): order D-A17, probe power of pair $2, batch $bs"
fi
exec 9>/tmp/tenzo-colab-scratch/git.lock; flock 9
dst=(); for f in "${src[@]}"; do d=$R/${f#"$B"/}; mkdir -p "${d%/*}"; cp "$f" "$d" || exit 5; dst+=("$d"); done
git add "${dst[@]}" && git commit -qm "$msg" -- "${dst[@]}" && git push -q origin HEAD; git log -1 --format=%h
