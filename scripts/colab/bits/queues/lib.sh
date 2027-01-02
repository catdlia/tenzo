# functions for the plan lines (plan_runner.sh sources this before every line)
B=b551507d6ee74450305530b76934a45b98acfc6c      # claude/2026-12-22-bits; the ntrex and wmt24pp stages measure the same as at 7639d9c / 67e7914
pkill -CONT -f 'pkill -[S]TOP'      # 23 Dec 17:36: my own paused command held the notebook kernel
export HF_HOME=/content/hf OUT=/content/bits PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=python
G="--no-lstar --levels 8,11,16,23,32,64"
LG=eng,ukr,deu,pol,ces,bul,tur,ell
at() { # at COMMIT NAME: own clone per order, cd into it
  [ -d /content/$2/.git ] || git clone -q --filter=blob:none https://github.com/catdlia/tenzo.git /content/$2
  git -C /content/$2 fetch -q origin; git -C /content/$2 checkout -q $1 && cd /content/$2 && [ "$(git rev-parse HEAD)" = "$1" ]; }
clean() { rm -rf $HF_HOME/hub/models--*; }
# run TAG args...: with ROWS (default 9), after a failure once more with --rows 5 (finished pairs are skipped)
run() {
  at $B tenzo || return 9
  local tag=$1; shift
  python scripts/bits_measure.py --out $OUT --rows ${ROWS:-9} "$@"; local rc=$?
  if [ $rc -ne 0 ]; then echo "RETRY rows 5: $tag rc=$rc"; python scripts/bits_measure.py --out $OUT --rows 5 "$@"; rc=$?; fi
  echo "rc=$rc $tag" > /content/bits_markers/$tag.done; return $rc
}
ntrex() { run $1-ntrex --model $1 --stage ntrex $G --extra noq,q4_0 --langs $LG; local r=$?; clean; return $r; }
wmt() { ROWS=5 run $1-wmt --model $1 --stage wmt24pp $G --extra noq --langs $LG; local r=$?; clean; return $r; }
trio() { ROWS=5 run $1-trio --model $1 --stage ntrex,wmt24pp $G --extra noq,q4_0 --langs $LG; local r=$?; clean; return $r; }      # order core_4
wq() { OUT=/content/wq run $1-wq --model $1 --stage wq --eager-windows 0 $G --langs $LG "${@:2}"; local r=$?; clean; return $r; }      # order core_3
rotpre() { run $1-rotpre1 --model $1 --stage ntrex --no-lstar --levels 8,16,32 --extra noq --eager-windows 0 --rot-pre 1 --langs $LG; local r=$?; clean; return $r; }   # order core_2
flores() { run $1-flores --model $1 --stage flores $G --extra noq,q4_0 --langs $LG; local r=$?; clean; return $r; }
fix() { # fix COMMIT MODEL SECONDS: order fix_3; exit 3 = time is up, 4 = stopped at G2
  at $1 tenzo_fix || return 9
  KV_DEADLINE=$(($(date +%s)+$3)) python scripts/kv_alloc_run.py --model $2 --out /content/fix; local r=$?; clean
  echo "rc=$r fix $2" > /content/bits_markers/fix-$2.done; return $r; }
compat() { # gate of a new card type: 0.03 bit; a failure ends the whole plan
  at $B tenzo || return 9
  python scripts/bits_measure.py --model llama-3.2-3b --langs eng,ukr --stage ntrex --no-lstar --levels 8,16,32 --extra noq --out /content/compat
  COMPAT_DIR=/content/compat python /content/queues/compat_check.py; local r=$?; clean
  [ $r -eq 0 ] || { echo "COMPAT FAILED: nothing is measured on this card"; touch /content/plan.stop; }; return $r; }
L=88c9b45c0d353205845a15599ff0f3b6478836f9      # claude/2026-12-22-long, order long_4
LM=5c03e84b7038387dd19878b804f37b371b0f10f5      # long_5, the main part
needle() { # needle MODEL: screening; waits for the background build (needle_build.sh)
  while pgrep -f 'long_engine.py.*--stage build' >/dev/null; do sleep 20; done
  while [ ! -e /content/w/gguf/$1-q8_0.gguf ] && pgrep -f cpu_builds.sh >/dev/null; do sleep 10; done
  at $L tenzo_long || return 9
  python scripts/long_engine.py --work /content/w --out /content/needle --model $1 --set screen --conds f16; local r=$?
  echo "rc=$r needle $1" > /content/bits_markers/needle-$1.done; return $r; }
longctx() { at $L tenzo_long || return 9; python scripts/long_measure.py --model $1 --ntrex /content/ntrex --out /content/long; local r=$?; clean; return $r; }   # L4 or A100 only (TF32)
needlemain() { # needlemain MODEL COND [extra args]: one condition per plan line, so other orders can go between them
  while [ ! -e /content/w/gguf/$1-q8_0.gguf ] && pgrep -f cpu_builds.sh >/dev/null; do sleep 10; done
  at $LM tenzo_longm || return 9
  python scripts/long_engine.py --work /content/w --out /content/needle --model $1 --set main --conds $2 "${@:3}"; }
CR=4246d27fd4cc0f581db04315d8e36634e3dbd138      # claude/2026-12-22-critic, order critic_1 (allowed by the coordinator, 23 Dec 00:55)
NM=results/2026-12-22_critic/code/noise_measure.py
noise0() { # step 0: tinyllama, two windows, against the CPU numbers committed by the critic; 10 % or nothing runs
  at $CR tenzo_critic || return 9
  python $NM --model tinyllama-1.1b --modes out,inj --windows 2 --langs eng,ukr --out /content/noise_check && python - <<'P' && touch /content/noise.ok
import csv
def mean(p, k):
    r = list(csv.DictReader(open(p))); return sum(float(x[k]) for x in r) / sum(int(x["n"]) for x in r)
bad = 0
for l in ("eng", "ukr"):
    for k in ("n4_2", "n3_2"):
        new, ref = (mean(f"{d}/tinyllama-1.1b/ntrex_{l}.csv", k) for d in ("/content/noise_check", "results/2026-12-22_critic/noise_test"))
        rel = new / ref - 1; bad += not abs(rel) <= 0.10
        print(f"NOISE0 {l} {k}: card {new:.5f} cpu {ref:.5f} rel {rel:+.4f}")
print("NOISE0", "FAIL" if bad else "PASS"); raise SystemExit(bool(bad))
P
}
noise() { # noise MODEL SEED
  [ -e /content/noise.ok ] || { echo "noise: step 0 has not passed, $1 skipped"; return 8; }
  at $CR tenzo_critic || return 9
  python $NM --model $1 --modes inj --seed $2 --out /content/noise/seed$2; local r=$?; clean
  echo "NOISE $1 seed $2 rc=$r files $(ls /content/noise/seed$2/$1/ntrex_*.csv | wc -l)"; return $r; }
GK=2bc5b369bcf0924d9755187c92a24226fa3ed170      # claude/2026-12-22-bits, orders core_5, 6, 11, 12, 16 (real llama.cpp formats; since b218050 only gguf_kl.py changed)
ggufrun() { # MODEL GROUPS [f32]: one model within what is left of the 6 h ceiling (orders core_13, core_15, core_16; the T4)
  at $GK tenzo_gguf || return 9
  local t=$SECONDS left=$((21600 - $(cat /content/gguf.used 2>/dev/null || echo 0))) o=/content/gguf_kl2 r g
  [ "$3" = f32 ] && o=/content/gguf_f32
  [ $left -gt 300 ] || { echo "GGUF6H ceiling reached, $1 not run"; return 7; }
  PYTHONPATH=$PWD/scripts:$PWD/python timeout $left python scripts/gguf_kl.py run --work /content/wg --model $1 --out $o --cuda --groups ${2:-2} --keep --cublas-compute ${3:-auto}; r=$?
  echo $((21600 - left + SECONDS - t)) > /content/gguf.used; clean; echo "GGUFKL $1 ${3:-auto} rc=$r used $(cat /content/gguf.used) s"
  python -c "import json,sys; m=json.load(open('$o/$1.cuda/meta.json')); g=m['gates']; print('GGUFGATE', 'PASS' if g['pass'] is True else 'FAIL', '$1', m['cublas_compute'], g); sys.exit(0 if g['pass'] is True else 1 if g['finite'] else 3)"; g=$?
  if [ $g -eq 3 ] && [ "$3" != f32 ]; then echo "GGUFNAN $1: once more with f32 arithmetic, own directory (order core_16)"; ggufrun $1 $2 f32; return $?; fi
  rm -rf /content/wg/$1
  [ $g -eq 0 ] || { rm -f /content/gguf.ok; return 1; }      # order core_12: any other failed gate stops the rest
  return $r; }
ggufpilot() { # build + tinyllama; the other five run only if the gates pass and the forecast fits 4 h
  at $GK tenzo_gguf || return 9
  while [ ! -e /content/gguf.built ] && pgrep -f cpu_builds.sh >/dev/null; do sleep 5; done
  local t=$SECONDS
  PYTHONPATH=$PWD/scripts:$PWD/python python scripts/gguf_kl.py build --work /content/wg --cuda || return 1
  echo $(($(cat /content/gguf.used 2>/dev/null || echo 0) + SECONDS - t)) > /content/gguf.used
  ggufrun tinyllama-1.1b || return 1
  python - <<'P' && touch /content/gguf.ok
import json
m = json.load(open("/content/gguf_kl2/tinyllama-1.1b.cuda/meta.json")); s = m["seconds"]; used = int(open("/content/gguf.used").read())
need = used + 5 * s["kl"] + 5 * 2.5 * s["files"]      # core: kl x 5; files: five models about 2.5 times larger
ok = m["gates"]["pass"] is True and need <= 14400
print("GGUFPILOT", "PASS" if ok else "FAIL", "gates", m["gates"]["pass"], "seconds", s, "forecast", round(need)); raise SystemExit(not ok)
P
}
ggufkl() { [ -e /content/gguf.ok ] || { echo "ggufkl: the pilot has not passed, $1 skipped"; return 8; }
  while [ ! -e /content/gguf.built ] && pgrep -f "cpu_builds.sh|gguf_build.sh" >/dev/null; do sleep 5; done; ggufrun $1 $2 $3; }
ggufpassed() { echo $1 > /content/gguf.used; touch /content/gguf.ok; }      # the pilot passed on n2 (23 Dec 04:23, L4, db7e0ad); $1 = seconds of the 4 h ceiling already used
nine() { # MODEL STAGES: 9B on one L4 (order core_7); less memory after every failure, finished pairs are skipped; only the batching changes
  at $B tenzo || return 9
  local r=1 c
  for c in "5 64" "4 32" "3 32" "2 16"; do set -- $1 $2 $c
    python scripts/bits_measure.py --out $OUT --model $1 --stage $2 $G --extra $([ $2 = wmt24pp ] && echo noq || echo noq,q4_0) --langs eng,ukr,bul,deu,pol,ces,tur,ell --rows $3 --chunk $4; r=$?
    [ $r -eq 0 ] && break; echo "RETRY after rows $3 chunk $4: $1 $2 rc=$r"; done
  echo "rc=$r $1-$2" > /content/bits_markers/$1-$2.done; return $r; }
nine2() { nine $1 ntrex; nine $1 wmt24pp; local r=$?; clean; return $r; }
wqsib() { B=ea584b1742cc55aff45f887a9444fcbbf77714f0 OUT=/content/wq_siblings run $1-wqsib --model $1 --stage wq --eager-windows 0 $G --langs $LG; local r=$?; clean; return $r; }      # orders core_9, core_14 (only the image encoder is left out), own directory
LC=2d6f307d7ab0ec7c6058f7218e46e544ee679c92      # claude/2026-12-22-long, order long_7 (engine with per-layer cache types)
cure() { # cure CONDITION: Qwen3-4B, in the order of the letter; q4_0 before any plan-*
  cureresume
  while [ ! -e /content/cure.built ] && pgrep -f cpu_builds.sh >/dev/null; do sleep 5; done
  at $LC tenzo_cure || return 9
  python scripts/long_engine.py --plan-engine --work /content/w --out /content/cure --model qwen3-4b --set main --conds $1; local r=$?; clean
  echo "CURE $1 rc=$r"; return $r; }
fill() { # fill MODEL COND: main needle work while the formats build is not ready; gives the card back at once, finished languages stay
  setsid bash -c ". /content/queues/lib.sh; needlemain $1 $2" & local p=$!
  while kill -0 $p 2>/dev/null && [ ! -e /content/gguf.built ]; do sleep 3; done
  kill -0 $p 2>/dev/null || { wait $p; return $?; }
  kill -TERM -- -$p; sleep 5; kill -KILL -- -$p 2>/dev/null
  python - $1 $2 <<'P'      # an answer file of an interrupted language must not look finished
import glob, json, os, sys
for d in glob.glob(f"/content/needle/{sys.argv[1]}.main.*/"):
    runs = json.load(open(d + "run.json"))["runs"] if os.path.exists(d + "run.json") else {}
    for f in glob.glob(d + f"raw/*_{sys.argv[2]}.tsv"):
        k = os.path.basename(f)[:-4]
        if not k.startswith("repeat") and k not in runs: os.remove(f); print("FILL removed the unfinished", k)
    print("FILL finished languages kept:", sorted(runs))
P
}
cureresume() { pkill -CONT -f 'build_plan|plan-engine|llama.cpp_plan'; echo "cure build resumed"; }      # it was paused so that D-A7 has both cores
prep() { # prep MODEL...: makes the GGUF files of the next D-A7 models on the CPU beside the GPU work, by the order's own functions and paths
  setsid nohup bash /content/queues/prep.sh "$@" > /content/prep.log 2>&1 & sleep 1; echo "prep started: $*"; }
prep2() { # prep2 MODEL...: the same after the running prep has ended
  setsid nohup bash /content/queues/prep2.sh "$@" > /content/prep2.log 2>&1 & sleep 1; echo "prep2 started: $*"; }
until_ready() { # until_ready MODEL COMMAND...: other work on the card until the files of MODEL are ready, then the card is given back
  local m=$1; shift
  busy() { [ ! -e /content/wg/$m/ready ] && [ -e /content/gguf.ok ] && pgrep -f queues/prep >/dev/null; }
  busy || { echo "until_ready: no need to wait for $m"; return 0; }
  setsid bash -c '. /content/queues/lib.sh; "$@"' _ "$@" & local p=$!
  while kill -0 $p 2>/dev/null && busy; do sleep 3; done
  if kill -0 $p 2>/dev/null; then kill -TERM -- -$p; sleep 5; kill -KILL -- -$p 2>/dev/null; echo "until_ready: $m is ready, stopped: $*"
  else wait $p; echo "until_ready: rc=$? $*"; while busy; do sleep 3; done; fi; }

# ---- order D-A11 (core, 24 Dec; cloud_7_da11): its own clone, because the windows are built there and are not in git
DA=0cc6404ed18fa725c83afe57d57c38435b9451f7
da11win() { # the windows once; the card is not used unless they equal the committed hashes
  at $DA tenzo_da11 || { touch /content/plan.stop; return 9; }
  pip install -q sacrebleu transformers==5.14.1 || { touch /content/plan.stop; return 9; }
  python scripts/bits_make_wmtrev.py > /content/da11_windows.log 2>&1; local r=$?
  grep -v '^Downloading' /content/da11_windows.log | tail -9 | cut -c1-240
  if [ $r -eq 0 ] && [ "$(tail -1 /content/da11_windows.log)" = "windows equal the committed hashes" ]; then touch /content/da11.windows; echo "DA11 WINDOWS PASS"
  else echo "DA11 WINDOWS FAIL rc=$r"; touch /content/plan.stop; return 1; fi; }
da11() { # da11 MODEL [ARGS...]: core's command; tinyllama is the trial, the other five need its gates
  local m=$1; shift
  [ -e /content/da11.windows ] || { echo "DA11 $m skipped: no windows"; return 8; }
  [ $m = tinyllama-1.1b ] || [ -e /content/da11.trial ] || { echo "DA11 $m skipped: the trial has not passed"; return 8; }
  at $DA tenzo_da11 || return 9
  local c="python scripts/bits_measure.py --model $m --device cuda --stage wmtrev --levels 8,11,16,23,32,64 --out /content/da11/bits"
  $c --extra "" "$@"; local r=$?
  [ $r -eq 0 ] || { echo "RETRY the same command: $m rc=$r"; $c --extra "" "$@"; r=$?; }
  clean
  python /content/queues/da11_gates.py /content/da11/bits $m; local g=$?
  [ $m = tinyllama-1.1b ] && { if [ $g -eq 0 ] && [ $r -eq 0 ]; then touch /content/da11.trial; else touch /content/plan.stop; fi; }
  echo "DA11 $m rc=$r gates=$g"; return $((r + g)); }

# ---- order D-A13 (core, 24 Dec; cloud_8_da13): one L4 for the whole study; its own clone
DB=74e6e4d30f3e17ff278a43acbee44511790746c6
da13() { # da13 MODEL ntrex|wmt24pp|wq LANGS: core's command. No new part after 18 units (23736 s of L4); a failed gate stops the model.
  local m=$1 st=$2 langs=$3 rows=5 corpus=$2 out=/content/da13/bits kv="--no-lstar --extra=" r g
  [ -e /content/da13.t0 ] || date +%s > /content/da13.t0
  [ $(( $(date +%s) - $(cat /content/da13.t0) )) -lt 23736 ] || { echo "DA13 $m $st skipped: 18 units reached"; return 7; }
  [ -e /content/da13.stop.$m ] && { echo "DA13 $m $st skipped: a gate of this model failed"; return 8; }
  case $m in qra-7b|leolm-llama2-7b|llama-2-7b) rows=4;; esac
  [ $st = wq ] && { out=/content/da13/wq; corpus=ntrexwq; kv=""; }
  at $DB tenzo_da13 || return 9
  [ $(df --output=avail -BG /content | tail -1 | tr -dc 0-9) -ge 60 ] || clean
  if [ $m = leolm-llama2-7b ]; then python - <<'P' || { touch /content/da13.stop.leolm-llama2-7b; echo "DA13 leolm-llama2-7b FAIL: rope config"; return 1; }
import sys
sys.path.insert(0, "scripts")
from transformers import AutoConfig
from bits_measure import MODELS
repo, rev = MODELS["leolm-llama2-7b"][:2]
c = AutoConfig.from_pretrained(repo, revision=rev)
rp = getattr(c, "rope_parameters", None) or c.rope_scaling
print("LeoLM rope:", rp)
assert rp.get("rope_type", rp.get("type")) == "linear" and float(rp["factor"]) == 2.0
P
  fi
  local cmd="python scripts/bits_measure.py --model $m --device cuda --stage $st --levels 8,11,16,23,32,64 --langs $langs $kv --out $out"
  timeout $((26374 - ($(date +%s) - $(cat /content/da13.t0)))) $cmd --rows $rows; r=$?      # 26374 s = 20 units of L4
  if [ $r -ne 0 ] && [ $r -ne 124 ]; then rows=$((rows-1)); echo "RETRY rows $rows: $m $st rc=$r"; timeout $((26374 - ($(date +%s) - $(cat /content/da13.t0)))) $cmd --rows $rows; r=$?; fi
  python /content/queues/da13_gates.py $out $m $corpus $langs /content/da13/bits /content/tenzo_da13/results/2026-12-22_support/data; g=$?
  if [ $g -ne 0 ] || [ $r -ne 0 ]; then touch /content/da13.stop.$m; [ "$m $st $langs" = "qra-7b ntrex eng" ] && touch /content/plan.stop; fi
  [ $st = wmt24pp ] && [ $m = llama-2-7b ] && rm -rf $HF_HOME/hub/models--NousResearch*      # not needed for the weights
  echo "DA13 $m $st rc=$r gates=$g elapsed $(( $(date +%s) - $(cat /content/da13.t0) )) s"; return $((r + g)); }
da13est() { # after the trial (core): the forecast for the whole order; above 20 units nothing goes on without core
  python - <<'P'
import json
S = json.load(open("/content/da13/bits/qra-7b.legacy32/meta.json"))["runs"]["ntrex_eng"]["seconds"]
h = 0.75 + S / 110 * 4.62      # 0.75 h of loading; 4.62 h of pairs at 110 s for this trial (core's ratios between the parts)
print(f"DA13EST trial {S:.0f} s, forecast {h:.1f} h = {h * 2.73:.1f} units")
if h * 2.73 > 20:
    open("/content/plan.stop", "w").close()
    print("DA13EST above 20 units: stopped, write core")
P
}

# ---- order D-A14 (core, 24 Dec; cloud_9_da14): the same L4 after D-A13; its own clone (occiglot-7b added to bits_measure.py)
DC=917b95857ba5bd64b4143a63c6239ae67f91d691
da14() { # one model, cache on NTREX and WMT24++, 8 languages; at most 6 units = 7900 s of L4
  date +%s > /content/da14.t0
  at $DC tenzo_da14 || return 9
  clean; echo "DA14 disk: $(df --output=avail -BG /content | tail -1 | tr -d ' ') free"
  local cmd="python scripts/bits_measure.py --model occiglot-7b --device cuda --stage ntrex,wmt24pp --no-lstar --extra= --levels 8,11,16,23,32,64 --langs $LG --out /content/da14/bits" r g1 g2
  # DA14T: what is left of the 6 units after an earlier session. Resumed run (core, 24.12 20:56): another torch or transformers than
  # in the restored meta.json means that wmt24pp_eng is computed again here and compared before anything new
  local old=/content/da14/bits/occiglot-7b.legacy32
  if [ -f $old/meta.json ] && ! python /content/queues/da14_card.py same $old/meta.json; then
    timeout ${DA14T:-7900} python scripts/bits_measure.py --model occiglot-7b --device cuda --stage wmt24pp --no-lstar --extra= --levels 8,11,16,23,32,64 --langs eng --out /content/da14/card --rows 5
    python /content/queues/da14_card.py cell $old /content/da14/card/occiglot-7b.legacy32 wmt24pp_eng || { echo "DA14 rc=card: the remaining pairs are not computed"; clean; return 8; }
  fi
  timeout $((${DA14T:-7900} - ($(date +%s) - $(cat /content/da14.t0)))) $cmd --rows 5; r=$?
  if [ $r -ne 0 ] && [ $r -ne 124 ]; then echo "RETRY rows 4: occiglot-7b rc=$r"; timeout $((${DA14T:-7900} - ($(date +%s) - $(cat /content/da14.t0)))) $cmd --rows 4; r=$?; fi
  clean
  python /content/queues/da13_gates.py /content/da14/bits occiglot-7b ntrex $LG; g1=$?
  python /content/queues/da13_gates.py /content/da14/bits occiglot-7b wmt24pp $LG; g2=$?
  echo "DA14 rc=$r gates=$g1,$g2 seconds $(( $(date +%s) - $(cat /content/da14.t0) ))"; return $((r + g1 + g2)); }

# ---- order D-A12 (core, 25 Dec 13:15): six sibling models in real GGUF Q4_K_M, all on ONE A100, --gpus 0, no unified memory; agy 1a0dc533.
# The limit is 25 units (core 19:27; was 12), in seconds by the price of the card (/content/queues/lim). A new pair starts only if it fits.
# A red gate or a failure stops the plan (core: stop and write).
DD=1a0dc5330545b5c2d8e1024b9d3de79fdcfae920
da12lim() { cat /content/queues/lim 2>/dev/null || echo 3600; }
da12el() { echo $(($(date +%s) - $(cat /content/da12.t0))); }
da12py() { local left=$(($(da12lim) - $(da12el))); [ $left -gt 0 ] || return 124; PYTHONPATH=$PWD/scripts:$PWD/python timeout $left python "$@"; }
da12stop() { echo "DA12 FAIL $*"; touch /content/plan.stop; return 1; }
da12at() { at $DD tenzo_da12; }
da12run() { da12py scripts/gguf_kl.py run --work /content/w12 --cuda --cublas-compute f32 --gpus 0 --formats Q4_K_M "$@"; }
da12build() {
  echo $(($(date +%s) - 240)) > /content/da12.t0
  da12at || { da12stop checkout; return; }
  git rev-parse HEAD; pip list 2>/dev/null | grep -iE '^(torch|transformers|sentencepiece|huggingface.hub) '; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; nproc; df -h /content | tail -1
  local f b; da12py /content/queues/da12_prep.py all > /content/da12_prefetch.log 2>&1 & f=$!
  da12py scripts/gguf_kl.py build --work /content/w12 --cuda; b=$?
  echo "DA12 build rc=$b at $(da12el) s"
  [ $b -eq 0 ] || { kill $f; tail -c 2000 /content/w12/build.log; da12stop build; return; }
  wait $f || { tail -c 1500 /content/da12_prefetch.log; da12stop prefetch; return; }
  grep -a DA12PREP /content/da12_prefetch.log; echo "DA12 BUILD ok, weights here, elapsed $(da12el) s of $(da12lim)"; }
da12vocab() {
  da12at || { da12stop checkout; return; }
  da12py /content/queues/da12_prep.py vocab && da12py scripts/gguf_kl.py vocab --work /content/w12 --da12 || { da12stop vocab; return; }
  echo "DA12 VOCAB ok, elapsed $(da12el) s"; }
da12smoke() { # MODEL NAME: two synthetic windows; f16 and Q4 are kept for the real run
  local m=$1 o=/content/da12/$2 s r t
  da12at || { da12stop checkout; return; }
  t=$(da12el)
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > /tmp/da12.mem & s=$!
  da12run --model $m --out $o --smoke-text --keep; r=$?
  kill $s; echo "DA12MEM $m gpu peak $(sort -n /tmp/da12.mem | tail -1) MiB, RAM $(free -g | awk 'NR==2{print $3"/"$2}') GB"
  echo $(($(da12el) - t)) > /content/da12.$2; clean
  [ $r -eq 0 ] && python /content/queues/da12_gates.py smoke $o/$m.cuda || { da12stop "smoke $m rc=$r"; return; }
  echo "DA12 SMOKE ok $m in $(cat /content/da12.$2) s, elapsed $(da12el) s"; }
da12forecast() { # four English windows of MamayLM-9B give the seconds per chunk on this card
  local o=/content/da12/timing
  da12at || { da12stop checkout; return; }
  da12run --model mamaylm-9b --out $o --langs eng --max-windows 4 --keep || { da12stop "timing run"; return; }
  clean
  python /content/queues/da12_gates.py smoke $o/mamaylm-9b.cuda || { da12stop "timing gates"; return; }
  local ids=results/2026-12-22_support/ids/ntrex_gemma2_eng.ids; [ -f $ids ] || ids=results/2026-12-22_bits/ids/ntrex_gemma2_eng.ids
  python /content/queues/da12_gates.py forecast $o/mamaylm-9b.cuda/log.txt $ids $(da12el) $(cat /content/da12.smoke9) $(cat /content/da12.smoke4) $(da12lim) /content/da12
  case $? in 0) ;; 3) echo "DA12 FORECAST over the limit: models run in order until the limit, write core" ;; *) da12stop "forecast script" ;; esac; }
da12() { # MODEL: NTREX, six languages; one retry, as agy's Kaggle wrapper does
  local m=$1 p r g t a
  case $m in *-9b) p=9b ;; *-7b) p=7b ;; *) p=4b ;; esac
  [ -e /content/da12.no.$p ] && { echo "DA12 $m skipped: pair $p not started"; return 0; }
  if [ ! -e /content/da12.go.$p ]; then # a new pair starts only if both its models fit into the rest of the limit (core 19:27)
    python /content/queues/da12_gates.py pair $p $(da12el) $(da12lim) /content/da12
    case $? in 0) touch /content/da12.go.$p ;; 3) touch /content/da12.no.$p; echo "DA12 $m skipped: pair $p does not fit"; return 0 ;; *) da12stop "pair forecast"; return ;; esac
  fi
  da12at || return 9
  t=$(da12el)
  for a in 1 2; do
    da12py /content/queues/da12_prep.py hf $m && da12run --model $m --out /content/da12/gguf --langs eng,ukr,bul,pol,deu,tur; r=$?
    [ $r -eq 0 ] || [ $r -eq 124 ] && break
    echo "RETRY $m rc=$r"
  done
  clean
  [ $r -eq 0 ] || { echo "DA12 $m crashed rc=$r, elapsed $(da12el) s"; da12stop "$m crashed"; return $r; }
  echo $(($(da12el) - t)) > /content/da12.time.$m
  da12py /content/queues/da12_prep.py note $m /content/da12/gguf/$m.cuda/meta.json
  python /content/queues/da12_gates.py full /content/da12/gguf/$m.cuda $m; g=$?
  echo "DA12 $m rc=$r gates=$g model $(($(da12el) - t)) s, elapsed $(da12el) s"
  [ $g -eq 0 ] || da12stop "red gate of $m: write core"; return $g; }

# ---- order D-A17 in bf16 (core, 26 Dec 01:26; replaces the letters of 25 Dec): translation with a compressed KV cache, four
# sibling pairs, agent2/2026-12-25-ds 1cb5ff03 (core 26 Dec 01:59; agy 31eaf3d9; from 9dc48dd6 only generate.py differs: last-position logits). A100 only, 35 units in all, no new model
# after the 32nd. Step 1 (gemma-2-9b-it, 4 sentences) checks the bf16 gates: red stops the whole order. Then every probe model is
# timed, and a forecast over 35 units stops the order before the probes. A red gate later stops its pair only. It starts only when
# D-A16 of the first base has all its main measurements (here it follows D-A16 in the same session). One batch size per pair, chosen
# by a memory test on its longest prompts (meta.json does not hold it: it goes into the letter).
A17=1cb5ff0325a40ad6b771da01031d7927213ec242
W17=/content/da17
da17lim() { cat /content/queues/da17.lim 2>/dev/null || cat /content/queues/lim 2>/dev/null || echo 3600; }
da17el() { echo $(($(date +%s) - $(cat $W17/t0))); }
da17max() { echo $(($(da17lim) * 32 / 35)); }
da17py() { local left=$(($(da17lim) - $(da17el))); [ $left -gt 0 ] || return 124; PYTHONUNBUFFERED=1 PYTHONPATH=$PWD/scripts:$PWD/python timeout $left python "$@"; }
da17at() { at $A17 tenzo_da17; }
da17on() { [ ! -e /content/da17.stop ]; }
da17halt() { echo "DA17 FAIL $*"; touch /content/da17.stop; return 1; }   # stops D-A17, not the plan
da17nochrf() { sed -u 's/, chrF++ [0-9.]*//'; }
da17langs() { case $1 in 7b|llama2) echo pol,deu;; *) echo ukr,bul;; esac; }
da17probemodel() { case $1 in 7b) echo mistral-7b;; 9b) echo gemma-2-9b-it;; 4b) echo gemma-3-4b-pt;; llama2) echo llama-2-7b;; esac; }
da17models() { case $1 in 7b) echo bielik-7b leolm-7b;; 9b) echo mamaylm-9b bggpt-9b;; 4b) echo mamaylm-4b bggpt-4b;; llama2) echo qra-7b leolm-llama2-7b;; esac; }
da17clean() { [ $(df -BG --output=avail /content | tail -1 | tr -dc 0-9) -gt 70 ] || clean; }   # keep downloaded models while there is room
da17d16() { local r; for r in UK-1 UK-2 BG-1 BG-2; do [ -e /content/da16out/measure/main/$r/done ] && [ -e /content/da16out/measure/main/${r}_wq/done ] || return 1; done; }
da17setup() {
  da17on || return 0
  local off=0
  if [ -d /content/da16 ]; then da17d16 || { da17halt "D-A16 is not complete: D-A17 waits for core"; return; }; else off=300; fi
  mkdir -p $W17/out; [ -f $W17/t0 ] || echo $(($(date +%s) - off)) > $W17/t0
  nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100 || { da17halt "not an A100: core's order is A100"; return; }
  da17at || { da17halt checkout; return; }
  pip install -q sacrebleu==2.6.0 || { da17halt "pip sacrebleu"; return; }
  git rev-parse HEAD; pip list 2>/dev/null | grep -iE '^(torch|transformers|sacrebleu|numpy) '; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  [ "$(sha256sum /content/flores/flores200_dataset.tar.gz | cut -c1-64)" = b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6 ] || { da17halt "FLORES archive differs from the laptop's"; return; }
  da17py scripts/bits_da17.py selftest > $W17/selftest.log 2>&1; local r=$?
  grep -a "selftest RESULT" $W17/selftest.log
  [ $r -eq 0 ] && grep -qaF "selftest RESULT: PASS (80/80 checks)" $W17/selftest.log || { grep -a FAIL $W17/selftest.log | head -5; tail -3 $W17/selftest.log; da17halt "selftest rc=$r"; return; }
  echo "DA17 SELFTEST ok 80/80, elapsed $(da17el) s of $(da17lim)"; }
da17step1() { # core: the first GPU cells are gemma-2-9b-it, dev, 4 sentences; a red bf16 gate stops the whole order
  da17on || return 0
  da17at || return 9
  local s r t=$(da17el)
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > $W17/step1.mem & s=$!
  da17py scripts/bits_da17.py run --model gemma-2-9b-it --langs ukr,bul --split dev --limit 4 --schemes fp,u16,u8 --regime bf16 --flores-dir /content/flores --out $W17/step1 2>&1 | da17nochrf > $W17/step1.log; r=${PIPESTATUS[0]}
  kill $s
  echo "DA17STEP1 run rc=$r in $(($(da17el) - t)) s, gpu peak $(sort -n $W17/step1.mem | tail -1) MiB, elapsed $(da17el) s"
  [ $r -eq 0 ] || { grep -aE 'gate|Error' $W17/step1.log | tail -3 | cut -c1-500; da17halt "step 1: red gate or run failure, the whole order stops"; return; }
  da17py /content/queues/da17_check.py step1 $W17/step1 || { da17halt "step 1: gate numbers out of bounds, the whole order stops"; return; }; }
da17time() { # PAIR: batch size and forecast, on the longest prompts of its probe model
  da17on || return 0
  da17at || return 9
  local t=$(da17el) r
  da17py /content/queues/da17_check.py time $1 $(da17lim) 35 > $W17/time_$1.log 2>&1; r=$?
  grep -a "^DA17TIME" $W17/time_$1.log
  [ $r -eq 0 ] || { tail -3 $W17/time_$1.log | cut -c1-300; echo "DA17 FAIL memory/timing of pair $1 rc=$r"; }
  echo "DA17 timing $1 took $(($(da17el) - t)) s, elapsed $(da17el) s"; return $r; }
da17forecast() { # core: a forecast over 35 units stops the order before the probes
  da17on || return 0
  da17py /content/queues/da17_check.py total $(da17lim) $(da17el) 35 || { da17halt "forecast over 35 units: letter to core before the probes"; return; }; }
da17run() { # MODEL LANGS SPLIT BATCH
  local t=$(da17el) r s
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > $W17/run_$1_$3.mem & s=$!
  da17py scripts/bits_da17.py run --model $1 --langs $2 --split $3 --schemes fp,u16,u8 --regime bf16 --flores-dir /content/flores --out $W17/out --batch-size $4 2>&1 | da17nochrf | tee $W17/run_$1_$3.log | grep --line-buffered -aE '^  (saved|skip)|^  gate|Error|out of memory' | sed -u -E 's/^(.{200}).*/\1/'
  r=${PIPESTATUS[0]}; kill $s
  echo "DA17 run $1 $3 batch $4 rc=$r in $(($(da17el) - t)) s, gpu peak $(sort -n $W17/run_$1_$3.mem | tail -1) MiB, elapsed $(da17el) s"; return $r; }
da17probe() { # PAIR: probe on dev, its power, the decision. One pair = one session with its probe, so it starts only if it fits whole
  da17on || return 0
  local p=$1 b probe main left
  [ -s $W17/batch.$p ] || { echo "DA17 SKIP $p: no batch size"; return 3; }
  read probe main < $W17/fc.$p; left=$(($(da17lim) - $(da17el)))
  [ $((probe + main)) -le $left ] || { echo "DA17 SKIP $p: forecast probe $probe + main $main s, left $left s of the 35 units"; return 4; }
  [ $(da17el) -lt $(da17max) ] || { echo "DA17 SKIP $p: 32 units reached, no new model"; return 4; }
  da17at || return 9
  b=$(cat $W17/batch.$p)
  da17run $(da17probemodel $p) $(da17langs $p) dev $b || { echo "DA17 FAIL $p: probe run"; grep -a "gate failed" $W17/run_$(da17probemodel $p)_dev.log | tail -1 | cut -c1-400; da17clean; return 1; }
  da17py scripts/bits_da17.py power --pair $p --probe-root $W17/out --flores-dir /content/flores --out $W17/out/power_$p.json --b-outer 500 --b-inner 1000 > $W17/power_$p.log 2>&1 \
    || { grep -aE '^[A-Za-z]*Error' $W17/power_$p.log | tail -2 | cut -c1-600; echo "DA17 FAIL $p: power (probe gates)"; return 1; }
  da17clean
  if da17py /content/queues/da17_check.py power $W17/out/power_$p.json; then touch $W17/go.$p; echo "DA17 $p GO, elapsed $(da17el) s"
  else echo "DA17 $p STOP by the power rule, elapsed $(da17el) s"; fi; }
da17main() { # PAIR: devtest of both models, if the probe said go
  da17on || return 0
  local p=$1 m b
  [ -e $W17/go.$p ] || return 0
  b=$(cat $W17/batch.$p)
  for m in $(da17models $p); do
    [ $(da17el) -lt $(da17max) ] || { echo "DA17 SKIP $m: 32 units reached"; return 7; }
    da17at || return 9
    da17run $m $(da17langs $p) devtest $b || { echo "DA17 FAIL $p: main run of $m"; grep -a "gate failed" $W17/run_${m}_devtest.log | tail -1 | cut -c1-400; da17clean; return 1; }
    da17clean
    da17py /content/queues/da17_check.py cells $m $(da17langs $p) || { echo "DA17 FAIL $p: red gate in the cells of $m"; return 1; }
    echo "DA17 $m done, elapsed $(da17el) s"
  done; }
# ---- order D-A16 (core, 25 Dec 17:38): controlled adaptation of Llama-3.2-1B, agent2/2026-12-25-ds f1e8c442. One A100 (chosen before the start)
# for all five training runs and all measurements; 150 units (core 22:01); probe first, main only if did(50M) >= 0.10 and the forecast fits. A red gate stops.
# Data and weights stay on the VM (W16); the laptop collects only O16 (windows, meta, loss curves, hashes).
A16=f1e8c44236799fd2c349a8a5f8b046f34f4ecd69
FW2=af9c13333eb981300149d5ca60a8e9d659b276b9     # HuggingFaceFW/fineweb-2 as of 25 Dec, pinned before prepare
W16=/content/da16; O16=/content/da16out
da16lim() { cat /content/queues/lim 2>/dev/null || echo 3600; }
da16el() { echo $(($(date +%s) - $(cat $W16/t0))); }
da16py() { local left=$(($(da16lim) - $(da16el))); [ $left -gt 0 ] || return 124; PYTHONUNBUFFERED=1 PYTHONPATH=$PWD/scripts:$PWD/python timeout $left python "$@"; }
da16at() { at $A16 tenzo_da16; }
da16halt() { echo "DA16 FAIL $*"; touch /content/plan.stop; return 1; }
da16setup() {
  mkdir -p $W16 $O16; [ -f $W16/t0 ] || echo $(($(date +%s) - 300)) > $W16/t0
  da16at || { da16halt checkout; return; }
  pip install -q datasets || { da16halt "pip datasets"; return; }
  { git rev-parse HEAD; pip list 2>/dev/null | grep -iE '^(torch|transformers|datasets|numpy|huggingface.hub) '; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; echo "fineweb2 $FW2"; } | tee $O16/versions.txt
  da16py scripts/bits_da16.py selftest > $O16/selftest.log 2>&1; local r=$?
  grep -a "selftest RESULT" $O16/selftest.log
  [ $r -eq 0 ] && grep -qaF "selftest RESULT: PASS (25/25 checks)" $O16/selftest.log || { grep -a FAIL $O16/selftest.log | head -5; tail -3 $O16/selftest.log; da16halt "selftest rc=$r"; return; }
  python /content/queues/da16_check.py selftest | tail -1
  da16py -c "from huggingface_hub import snapshot_download as s; s('unsloth/Llama-3.2-1B', revision='9535bd9b1d1dea6acafbdc4813b728796aeb28da', local_dir='$W16/base')" || { da16halt "base download"; return; }
  touch $O16/setup.done; echo "DA16 SETUP ok, elapsed $(da16el) s of $(da16lim)"; }
da16prepare() {
  da16at || { da16halt checkout; return; }
  [ -e $W16/data/meta.json ] && [ -e $O16/prepare.done ] && { echo "DA16 data is there"; return 0; }
  local t=$(da16el)
  da16py scripts/bits_da16.py prepare --out $W16/data --model-dir $W16/base --fineweb2-revision $FW2 2>&1 | grep --line-buffered -aE '^prepare |^\{|Error|error' | sed -u -E 's/^(.{300}).*/\1/'
  [ ${PIPESTATUS[0]} -eq 0 ] && [ -e $W16/data/meta.json ] || { da16halt prepare; return; }
  python /content/queues/da16_check.py prepared $W16/data $O16 $FW2 || { da16halt "prepare summary or overlap"; return; }
  touch $O16/prepare.done; echo "DA16 PREPARE ok in $(($(da16el) - t)) s, elapsed $(da16el) s"; }
da16train() { # RUN
  local run=$1 d=$W16/train/$1 res="" t
  da16at || { da16halt checkout; return; }
  if [ ! -e $d/train_meta.json ]; then
    [ -e $d/latest/checkpoint.pt ] && res="--resume $d/latest/checkpoint.pt"
    t=$(da16el)
    da16py scripts/bits_da16.py train --run $run --data-dir $W16/data --out $W16/train --model-dir $W16/base --micro-batch 8 $res 2>&1 | grep --line-buffered -aE '^\[D-A16\]|^  step [0-9]*(1|01)/|Error|out of memory' | sed -u -E 's/^(.{200}).*/\1/'
    [ ${PIPESTATUS[0]} -eq 0 ] && [ -e $d/train_meta.json ] || { da16halt "train $run, elapsed $(da16el) s"; return; }
    rm -f $d/latest/checkpoint.pt $d/final/checkpoint.pt      # 7 GB each; the save_pretrained weights stay for the measurement
    echo "DA16 TRAINED $run in $(($(da16el) - t)) s, elapsed $(da16el) s"
  fi
  mkdir -p $O16/train/$run; cp $d/train_meta.json $d/train_log.jsonl $O16/train/$run/; touch $O16/train/$run/done; }
da16measure() { # KIND(probe|main) NAME MODELDIR STAGE(cache|wq)
  local k=$1 n=$2 dir=$3 st=$4 o c t p
  o=$W16/measure/$k/$n; [ $st = wq ] && o=${o}_wq
  case $k$st in
    probecache) c=flores:eng,ukr,deu,pol,ces,bul,tur,ell;;
    maincache) c="ntrex:eng,ukr,deu,pol,ces,bul,tur,ell;wmt24pp:eng,ukr,bul,pol";;
    mainwq) c=ntrex:eng,ukr,bul,pol;;
    *) da16halt "measure $k $st"; return;; esac
  da16at || { da16halt checkout; return; }
  if [ ! -e $o/meta.json ]; then
    t=$(da16el)
    da16py scripts/bits_da16.py measure --model-dir $dir --out $o --run-name $n --stage $st --corpora "$c" 2>&1 | grep --line-buffered -aE 'eager|Error|out of memory|^measure .* (eng|ukr) 32' | sed -u -E 's/^(.{200}).*/\1/'
    [ ${PIPESTATUS[0]} -eq 0 ] && [ -e $o/meta.json ] || { da16halt "measure $k $n $st"; return; }
    echo $(($(da16el) - t)) > $o/seconds
    echo "DA16 MEASURED $k $n $st in $(cat $o/seconds) s, elapsed $(da16el) s"
  fi
  python /content/queues/da16_check.py eager $o/meta.json || { da16halt "eager gate of $k $n $st"; return; }
  p=$O16/measure/$k/${o##*/}; mkdir -p $p; cp $o/windows.csv $o/meta.json $p/
  [ -f $(dirname $dir)/train_meta.json ] && cp $(dirname $dir)/train_meta.json $p/      # the verdict looks for it beside the windows
  touch $p/done; }
da16probe() {
  local m=$W16/measure/probe
  da16at || { da16halt checkout; return; }
  da16py scripts/bits_da16.py probe-verdict --base-dir $m/base --checkpoints 12.5M=$m/12.5M,25M=$m/25M,50M=$m/50M --out $O16/probe_verdict.json > $O16/probe.log 2>&1
  [ -e $O16/probe_verdict.json ] || { tail -3 $O16/probe.log; da16halt "probe-verdict"; return; }
  python /content/queues/da16_check.py probe $O16/probe_verdict.json; local r=$?
  touch $O16/probe.done
  case $r in 0) ;; 3) da16halt "the probe rule says stop: write core and coordinator"; return;; *) da16halt "probe gates"; return;; esac
  python /content/queues/da16_check.py forecast $W16/train/UK-0/train_log.jsonl $(da16el) $(da16lim) $(cat $m/base/seconds) || { da16halt "the main runs do not fit the limit: write core"; return; }; }
# ---- order D-A18 and D-A19 (core, 25 Dec 17:38; on an A100 the limits are 45 and 26 units, core 25 Dec 19:27), agent2/2026-12-25-ds
# f1e8c442 (agy core_agy_20, selftest 31/31). D-A18: four Gemma-2-9B models on one A100 in one session (the analysis wants the same
# card and versions); the order named an L4 probe first with the A100 as the way out, plan §25 puts them on the A100, so no L4 probe.
# D-A19, 9B: mamaylm-9b and bggpt-9b under --rot-pre 1 and 2 in the same session (rot 0 = their D-A18 runs). D-A19, 7B: the code
# demands an exact L4 for bielik-7b and leolm-7b, so its own session (plan_da19_7b.txt); 19 of the 26 units for 9B, 7 left for 7B.
# A red gate stops D-A18 and D-A19 (/content/da18.stop), not the rest of the plan. verdict and verdict-rot are core's to run.
A18=f1e8c44236799fd2c349a8a5f8b046f34f4ecd69
W18=/content/da18; O18=/content/da18out; O19=/content/da19out
da18on() { [ ! -e /content/da18.stop ]; }
da18lim() { cat /content/queues/da18.lim 2>/dev/null || echo 16893; }      # 45 units at 9.59/h
da19lim() { cat /content/queues/da19.lim 2>/dev/null || echo 7133; }       # 19 units at 9.59/h
da18halt() { echo "DA18 FAIL $*"; touch /content/da18.stop; return 1; }
da18at() { at $A18 tenzo_da18; }
da18py() { local left=$(($(cat $W18/deadline) - $(date +%s))); [ $left -gt 0 ] || return 124; PYTHONUNBUFFERED=1 PYTHONPATH=$PWD/scripts:$PWD/python timeout $left python "$@"; }
da18check() { PYTHONPATH=$PWD/scripts:$PWD/python python /content/queues/da18_check.py "$@"; }
da18repo() { case $1 in
  gemma-2-9b) echo unsloth/gemma-2-9b 9145841c83add11c48155cd7bb87d8656703f997;;
  gemma-2-9b-it) echo unsloth/gemma-2-9b-it fc7d4737cda11c3a19af2b722319e846670b4d89;;
  mamaylm-9b) echo INSAIT-Institute/MamayLM-Gemma-2-9B-IT-v0.1 c6f0a6d999c433b2a2d727e95c288255c157c303;;
  bggpt-9b) echo INSAIT-Institute/BgGPT-Gemma-2-9B-IT-v1.0 ce97d72567883ef36a5c3effcfa6b17b5840c6e5;;
  bielik-7b) echo speakleash/Bielik-7B-v0.1 ac6440afc74b8184953716e909563efd987607c8;;
  leolm-7b) echo LeoLM/leo-mistral-hessianai-7b 1912201933c0def04742efb5760ddc490474a503;;
  esac; }
da18get() { # MODEL: snapshot at the pinned revision into its own directory (the script loads it with local_files_only)
  [ -e $W18/got.$1 ] && return 0
  local r; r=($(da18repo $1))
  da18py -c "from huggingface_hub import snapshot_download as s; s('${r[0]}', revision='${r[1]}', local_dir='$W18/models/$1', ignore_patterns=['*.pth','*.gguf','original/*'])" >/dev/null 2>&1 && touch $W18/got.$1; }
da18start() { # LIMIT_S: clone, clock, versions, selftest
  mkdir -p $W18/models; echo $(($(date +%s) + $1)) > $W18/deadline; [ -f $W18/t0 ] || date +%s > $W18/t0
  da18at || { da18halt checkout; return; }
  clean      # models left in the HF cache by the orders before
  { git rev-parse HEAD; pip list 2>/dev/null | grep -iE '^(torch|transformers|numpy|huggingface.hub) '; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; } | tee $W18/versions.txt
  da18py scripts/bits_da18_da19.py selftest > $W18/selftest.log 2>&1; local r=$?
  grep -a "selftest RESULT" $W18/selftest.log
  [ $r -eq 0 ] && grep -qaF "selftest RESULT: PASS (31/31 checks)" $W18/selftest.log || { grep -a FAIL $W18/selftest.log | head -5; tail -3 $W18/selftest.log; da18halt "selftest rc=$r"; return; }
  da18check selftest | tail -1; }
da18setup() {
  da18on || return 0
  [ ! -d /content/da16 ] || da17d16 || { da18halt "D-A16 is not complete"; return; }
  mkdir -p $O18; nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100 || { da18halt "not an A100"; return; }
  da18start $(da18lim) || return
  da18on || return 0
  cp $W18/versions.txt $W18/selftest.log $O18/; touch $O18/setup.done; echo "DA18 SETUP ok"; }
da18run() { # OUT LABEL ARGS...: one measurement, then its gates
  local o=$1 lab=$2 t=$(date +%s); shift 2
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 5 > $W18/$$.mem & local s=$!
  da18py scripts/bits_da18_da19.py measure --out $o "$@" 2>&1 | tee $W18/$lab.log | grep --line-buffered -aE 'eager|Error|out of memory| (eng|ukr|pol) 32/32' | sed -u -E 's/^(.{200}).*/\1/'
  local r=${PIPESTATUS[0]}; kill $s 2>/dev/null
  [ $r -eq 0 ] && [ -e $o/meta.json ] || { da18halt "measure $lab rc=$r, gpu peak $(sort -n $W18/$$.mem | tail -1) MiB"; return; }
  echo $(($(date +%s) - t)) > $o/seconds
  echo "DA18 MEASURED $lab in $(cat $o/seconds) s, gpu peak $(sort -n $W18/$$.mem | tail -1) MiB, $(($(date +%s) - $(cat $W18/t0))) s since D-A18 began"; }
da18measure() { # MODEL (rot 0, NTREX and WMT24++, 8 languages)
  da18on || return 0
  local m=$1 o=$O18/$1
  da18at || { da18halt checkout; return; }
  da18get $m || { da18halt "download of $m"; return; }
  da18run $o $m --model-dir $W18/models/$m --run-name $m || return
  da18check model $o 0 || { da18halt "gates of $m"; return; }
  touch $o/done
  case $m in gemma-2-9b|gemma-2-9b-it) rm -rf $W18/models/$m;; esac      # mamaylm-9b and bggpt-9b stay for D-A19
  [ $m != gemma-2-9b ] || da18check forecast $(cat $o/seconds) $(($(date +%s) - $(cat $W18/t0))) $(da18lim) 45 || { da18halt "D-A18 forecast over 45 units: letter to core"; return; }; }
da18gates() { # the four models together: same card, same tokens, the NLL gate
  da18on || return 0
  da18at || { da18halt checkout; return; }
  da18check a18 $O18 || { da18halt "gates of the four models"; return; }
  touch $O18/gates.done; }
da19start9() { da18on || return 0; mkdir -p $O19; echo $(($(date +%s) + $(da19lim))) > $W18/deadline; echo "DA19 start, 9B"; }
da19setup7() { # the 7B pair: its own session on an exact L4
  da18on || return 0
  mkdir -p $O19; [ "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = "NVIDIA L4" ] || { da18halt "not exactly an NVIDIA L4: the 7B rotations need it"; return; }
  da18start $(cat /content/queues/da19.lim 2>/dev/null || cat /content/queues/lim 2>/dev/null || echo 9230) || return
  da18on || return 0
  cp $W18/versions.txt $O19/versions_7b.txt; touch $O19/setup.done; echo "DA19 SETUP 7b ok"; }
da19measure() { # MODEL ROT (eng and the pair's two languages)
  da18on || return 0
  local m=$1 k=$2 o=$O19/$1/rot$2 l
  case $m in mamaylm-9b|bggpt-9b) l=eng,ukr,bul;; *) l=eng,pol,deu;; esac
  da18at || { da18halt checkout; return; }
  da18get $m || { da18halt "download of $m"; return; }
  da18run $o ${m}_rot$k --model-dir $W18/models/$m --run-name $m --corpora "ntrex:$l;wmt24pp:$l" --rot-pre $k --rot-seed 0 || return
  da18check model $o $k || { da18halt "gates of $m rot$k"; return; }
  touch $o/done; }
da19gates() { # PAIR
  da18on || return 0
  da18at || { da18halt checkout; return; }
  if [ $1 = 9b ]; then da18check rot 9b $O19 $O18; else da18check rot 7b $O19; fi || { da18halt "gates of the $1 rotations"; return; }
  touch $O19/gates_$1.done; }
# ---- order D-A16b (core, 26 Dec 02:00): the second base Qwen3-1.7B, agent2/2026-12-25-ds 1cb5ff03 (agy 31eaf3d9); limit 199.7 units
# (core 26 Dec 10:04: 165 + what D-A17 left). One A100 for all five runs and measurements. Probe first (did(50M) >= 0.10), then cost-plan
# decides what is cut: weights, then BG-2, or probe only. Its decision is in $W16B/decision; lines of the cut parts skip themselves.
# 27 Dec 07:04 (cloud_agy_1): the fix of ds for repeats of already-taken prior documents, agy agrees; its selftest has 39 checks.
A16B=538fbe40a43097087d9ccde1d522889848f622fb
# 27 Dec 04:28: the balance fell to 200.00 with no session, so the limit is 179, not 199.7 (the reserve of 20 stays whole).
# 27 Dec 07:02 (cloud_req_core_30): after the stop at prepare, watchdog UNITS=165 and cost-plan 159; A16B waits for the fix of ds.
# 27 Dec 18:58 (cloud_req_core_33): cost-plan limit 164, watchdog stays 165: only the weights are to be cut, BG-2 stays.
L16B=164
W16B=/content/da16b; O16B=/content/da16bout
da16blim() { cat /content/queues/lim 2>/dev/null || echo 3600; }
da16bel() { echo $(($(date +%s) - $(cat $W16B/t0))); }
da16bpy() { local left=$(($(da16blim) - $(da16bel))); [ $left -gt 0 ] || return 124; PYTHONUNBUFFERED=1 PYTHONPATH=$PWD/scripts:$PWD/python timeout $left python "$@"; }
da16bat() { at $A16B tenzo_da16b; }
da16bhalt() { echo "DA16 FAIL D-A16b $*"; touch /content/plan.stop; return 1; }
da16bcut() { # NAME STAGE KIND: true when cost-plan has cut this part
  local d; d=$(cat $W16B/decision 2>/dev/null) || return 1
  case $d in
    full) return 1;;
    noweights) [ "$2" = wq ];;
    nobg2) [ "$2" = wq ] || [ "$1" = BG-2 ];;
    probeonly) [ "$3" != probe ];;
    *) return 1;;
  esac; }
da16bsetup() {
  mkdir -p $W16B $O16B; [ -f $W16B/t0 ] || echo $(($(date +%s) - 300)) > $W16B/t0
  nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100 || { da16bhalt "not an A100"; return; }
  [ "$(sha256sum $W16B/prior/docs_sha256.json | cut -c1-64)" = 09d459265fc53a963a8397b4e49ea640a6eb2d741f6283dfc2453f796f8a2758 ] || { da16bhalt "the first base's document list is missing or differs"; return; }
  da16bat || { da16bhalt checkout; return; }
  pip install -q datasets || { da16bhalt "pip datasets"; return; }
  { git rev-parse HEAD; pip list 2>/dev/null | grep -iE '^(torch|transformers|datasets|numpy|huggingface.hub) '; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; echo "fineweb2 $FW2"; } | tee $O16B/versions.txt
  da16bpy scripts/bits_da16.py selftest > $O16B/selftest.log 2>&1; local r=$?
  grep -a "selftest RESULT" $O16B/selftest.log
  [ $r -eq 0 ] && grep -qaF "selftest RESULT: PASS (39/39 checks)" $O16B/selftest.log || { grep -a FAIL $O16B/selftest.log | head -5; tail -3 $O16B/selftest.log; da16bhalt "selftest rc=$r"; return; }
  python /content/queues/da16_check.py selftest | tail -1
  da16bpy -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-1.7B-Base', revision='ea980cb0a6c2ae4b936e82123acc929f1cec04c1', local_dir='$W16B/base')" || { da16bhalt "base download"; return; }
  touch $O16B/setup.done; echo "DA16 SETUP ok (D-A16b), elapsed $(da16bel) s of $(da16blim)"; }
# datasets streaming can hang while python shuts down (27 Dec: the A100 idled 58 min after an error), so run the script and leave
# without teardown: the exit code always reaches the queue.
HARDEXIT='import os, runpy, sys, traceback
sys.argv = sys.argv[1:]
rc = 1
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
    rc = 0
except SystemExit as e:
    if isinstance(e.code, str): print(e.code, file=sys.stderr)
    rc = e.code if isinstance(e.code, int) else int(e.code is not None)
except BaseException:
    traceback.print_exc()
sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)'
da16bprepare() {
  da16bat || { da16bhalt checkout; return; }
  [ -e $W16B/data/meta.json ] && [ -e $O16B/prepare.done ] && { echo "DA16 data is there"; return 0; }
  local t=$(da16bel)
  da16bpy -c "$HARDEXIT" scripts/bits_da16.py prepare --base qwen3-1.7b --prior-docs $W16B/prior --out $W16B/data --model-dir $W16B/base --fineweb2-revision $FW2 2>&1 | grep --line-buffered -aE '^prepare |^\{|Error|error' | sed -u -E 's/^(.{300}).*/\1/'
  [ ${PIPESTATUS[0]} -eq 0 ] && [ -e $W16B/data/meta.json ] || { da16bhalt prepare; return; }
  python /content/queues/da16_check.py prepared $W16B/data $O16B $FW2 || { da16bhalt "prepare summary or overlap"; return; }
  python /content/queues/da16_check.py gate $W16B/data || { da16bhalt "prepare gate of cloud_req_core_32: write core"; return; }
  touch $O16B/prepare.done; echo "DA16 PREPARE ok in $(($(da16bel) - t)) s, elapsed $(da16bel) s"; }
da16btrain() { # RUN: micro_batch 8; if UK-0 runs out of memory, 4 for all five runs (global batch 64 either way)
  local run=$1 d=$W16B/train/$1 res t mb r
  da16bcut $run cache main && [ $run != UK-0 ] && { echo "DA16 data: $run is cut by cost-plan"; return 0; }
  da16bat || { da16bhalt checkout; return; }
  if [ ! -e $d/train_meta.json ]; then
    mb=$(cat $W16B/mb 2>/dev/null || echo 8); res=""
    [ -e $d/latest/checkpoint.pt ] && res="--resume $d/latest/checkpoint.pt"
    t=$(da16bel)
    da16bpy scripts/bits_da16.py train --base qwen3-1.7b --run $run --data-dir $W16B/data --out $W16B/train --model-dir $W16B/base --micro-batch $mb $res 2>&1 | tee $W16B/train_$run.log | grep --line-buffered -aE '^\[D-A16\]|^  step [0-9]*(1|01)/|Error|out of memory' | sed -u -E 's/^(.{200}).*/\1/'
    r=${PIPESTATUS[0]}
    if [ $r -ne 0 ] && [ $run = UK-0 ] && [ $mb = 8 ] && grep -qa 'out of memory' $W16B/train_$run.log; then
      echo 4 > $W16B/mb; rm -rf $d; echo "DA16 data: out of memory at micro_batch 8, all five runs take 4"; da16btrain $run; return; fi
    [ $r -eq 0 ] && [ -e $d/train_meta.json ] || { da16bhalt "train $run rc=$r, elapsed $(da16bel) s"; return; }
    echo $mb > $W16B/mb
    rm -f $d/latest/checkpoint.pt $d/final/checkpoint.pt      # large; the save_pretrained weights stay for the measurement
    echo "DA16 TRAINED $run in $(($(da16bel) - t)) s, micro_batch $mb, elapsed $(da16bel) s"
  fi
  mkdir -p $O16B/train/$run; cp $d/train_meta.json $d/train_log.jsonl $O16B/train/$run/; touch $O16B/train/$run/done; }
da16bmeasure() { # KIND(probe|main) NAME MODELDIR STAGE(cache|wq)
  local k=$1 n=$2 dir=$3 st=$4 o c t p
  da16bcut $n $st $k && { echo "DA16 data: measure $k $n $st is cut by cost-plan"; return 0; }
  o=$W16B/measure/$k/$n; [ $st = wq ] && o=${o}_wq
  case $k$st in
    probecache) c=flores:eng,ukr,deu,pol,ces,bul,tur,ell;;
    maincache) c="ntrex:eng,ukr,deu,pol,ces,bul,tur,ell;wmt24pp:eng,ukr,bul,pol";;
    mainwq) c=ntrex:eng,ukr,bul,pol;;
    *) da16bhalt "measure $k $st"; return;; esac
  da16bat || { da16bhalt checkout; return; }
  if [ ! -e $o/meta.json ]; then
    t=$(da16bel)
    da16bpy scripts/bits_da16.py measure --base qwen3-1.7b --model-dir $dir --out $o --run-name $n --stage $st --corpora "$c" 2>&1 | grep --line-buffered -aE 'eager|Error|out of memory|^measure .* (eng|ukr) 32' | sed -u -E 's/^(.{200}).*/\1/'
    [ ${PIPESTATUS[0]} -eq 0 ] && [ -e $o/meta.json ] || { da16bhalt "measure $k $n $st"; return; }
    echo $(($(da16bel) - t)) > $o/seconds
    echo "DA16 MEASURED $k $n $st in $(cat $o/seconds) s, elapsed $(da16bel) s"
  fi
  python /content/queues/da16_check.py eager $o/meta.json || { da16bhalt "eager gate of $k $n $st"; return; }
  p=$O16B/measure/$k/${o##*/}; mkdir -p $p; cp $o/windows.csv $o/meta.json $p/
  [ -f $(dirname $dir)/train_meta.json ] && cp $(dirname $dir)/train_meta.json $p/
  touch $p/done; }
da16bprobe() {
  local m=$W16B/measure/probe
  da16bat || { da16bhalt checkout; return; }
  da16bpy scripts/bits_da16.py probe-verdict --base-dir $m/base --checkpoints 12.5M=$m/12.5M,25M=$m/25M,50M=$m/50M --out $O16B/probe_verdict.json > $O16B/probe.log 2>&1
  [ -e $O16B/probe_verdict.json ] || { tail -3 $O16B/probe.log; da16bhalt "probe-verdict"; return; }
  python /content/queues/da16_check.py probe $O16B/probe_verdict.json; local r=$?
  touch $O16B/probe.done
  case $r in 0) ;; 3) da16bhalt "the probe rule says stop: write core and coordinator"; return;; *) da16bhalt "probe gates"; return;; esac; }
da16bcost() { # the order: cost-plan at the measured speed decides; do exactly what it says
  local rate d
  da16bat || { da16bhalt checkout; return; }
  rate=$(python /content/queues/da16_check.py rate $W16B/train/UK-0/train_log.jsonl) || { da16bhalt "speed of UK-0"; return; }
  da16bpy scripts/bits_da16.py cost-plan --rate $rate --units-per-hour 9.59 --limit $L16B --out $O16B/cost_plan.json > $O16B/cost.log 2>&1 || { tail -3 $O16B/cost.log; da16bhalt "cost-plan"; return; }
  d=$(python /content/queues/da16_check.py decision $O16B/cost_plan.json) || { da16bhalt "unknown cost-plan decision"; return; }
  echo "${d%% *}" > $W16B/decision; touch $O16B/cost.done
  echo "DA16 COST rate $rate tok/s: $d; spent $(da16bel) s of $(da16blim)"; }

# ---- order D-A17 (core, 29 Dec; cloud_req_core_34, _35): pairs 4B (L4), 9B (A100), Llama-2 in legacy32, code ac96cf3e; limits
# 50, 96, 95 units, 140 together, 20 stay; the rules are in queues/da17c.py, state and outputs in /content/da17c (mirrored to the laptop)
# cloud_req_core_42, _44: the queue restarts from the beginning on each new code; now 99907ecc (gate: harm equivalence)
A17C=00ad1fe7d78e7e5bb09acdbf944b1f5dec0e84f3      # core 71: the prefill grid fix; 135/135
dc17() { mkdir -p /content/da17c; at $A17C tenzo_da17c || { echo "DA17C FAIL checkout"; return 9; }
  pip install -q sacrebleu==2.6.0 || { echo "DA17C FAIL pip sacrebleu"; return 9; }
  DA17C_CODE=$A17C DA17C_SELFTEST="selftest RESULT: PASS (135/135 checks)" DA17C_PLAN="A100=9b" DA17C_TOTAL=102.75 \
  DA17C_LIMIT_7B=118 PYTHONPATH=$PWD/scripts:$PWD/python python -u /content/queues/da17c.py run; }
A17P=b376c6763279ebaf385b9fd972d86f00eac57f0d      # core 46: the preflight of every start gate, nine models (no run)
dpf() { mkdir -p /content/da17p; at $A17P tenzo_preflight || { echo "PF FAIL checkout"; return 9; }
  pip install -q sacrebleu==2.6.0 || { echo "PF FAIL pip sacrebleu"; return 9; }
  PYTHONPATH=$PWD/scripts:$PWD/python python -u /content/queues/preflight_da17.py run; }
A17G=2259e6a42b4df6f576c0e6bd0cb93988dff19ca3      # core 56: the 7B start gates with the pooled prefill gate (no run)
dg7() { mkdir -p /content/da17g7; at $A17G tenzo_gates7 || { echo "PF FAIL checkout"; return 9; }
  pip install -q sacrebleu==2.6.0 || { echo "PF FAIL pip sacrebleu"; return 9; }
  DA17P_SET=7b DA17P_OUT=/content/da17g7 PYTHONPATH=$PWD/scripts:$PWD/python python -u /content/queues/preflight_da17.py run; }
A22=ac83fb95d785e77e93064d34b2c1e4d5a1927023      # core 78: D-A22 probe A (Global-MMLU, Mistral-7B base); agy PASS on this commit
# D-A22 forecast stop: after the first cell and after the first u16 cell the whole run's price is forecast from the time since the
# watchdog was armed; over DA22_LIMIT units (6) the probe is ended. /content/queues/lim = the seconds that DA22_SET units (5.8)
# buy on this card. DA22_SLOW: assumed cost of a compressed cell against the fp cell, until the first u16 cell is measured.
da22watch() { # da22watch PID meta.json
  python -u - "$1" "$2" <<'PY'
import json, os, signal, sys, time
pid, meta = int(sys.argv[1]), sys.argv[2]
T = float(open(os.environ.get("DA22_LIM", "/content/queues/lim")).read())
arm = os.path.getmtime(os.environ.get("DA22_ARM", "/content/vm_watchdog.log"))
limit, sset, slow = (float(os.environ.get(k, d)) for k, d in (("DA22_LIMIT", 6), ("DA22_SET", 5.8), ("DA22_SLOW", 1.2)))
def alive():
    try:
        return open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False
seen = set()
while alive():
    try:
        runs = json.load(open(meta)).get("runs", {})
    except (OSError, ValueError):
        runs = {}
    for key, r in runs.items():
        if "cell " + key not in seen and r.get("computed"):
            seen.add("cell " + key)
            print(f"DA22 cell {key}: {r['elapsed_s'] / r['computed']:.3f} s per pass ({r['computed']} passes)", flush=True)
    for key, cells in (("pol_fp", 1 + 4 * slow), ("pol_u16", 3 * 1.05)):      # cells still to come, in units of this one
        if key in runs and key not in seen:
            seen.add(key)
            s = time.time() - arm + cells * runs[key]["elapsed_s"] + 300
            u = s * sset / T
            print(f"DA22 forecast after {key}: whole session {s / 3600:.2f} h = {u:.2f} units (limit {limit:g})", flush=True)
            if u > limit:
                print("DA22 STOP: forecast over the limit", flush=True)
                os.kill(pid, signal.SIGTERM)
    time.sleep(float(os.environ.get("DA22_POLL", "20")))
PY
}
da22run() { # da22run SUBDIR [extra arguments of `run`]
  at $A22 tenzo_da22 || { echo "DA22 FAIL checkout"; return 9; }
  local d=/content/da22/$1; shift; mkdir -p $d/mistral-7b
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee $d/card.txt
  python -u scripts/bits_da22_mmlu.py selftest > $d/selftest.log 2>&1 || { echo "DA22 SELFTEST FAILED"; tail -n 20 $d/selftest.log; return 1; }
  echo "DA22 selftest PASS"
  python -u scripts/bits_da22_mmlu.py run --mode probe --model mistral-7b --device cuda "$@" --out $d/mistral-7b > >(tee -a $d/run.log) 2>&1 &
  local p=$!
  da22watch $p $d/mistral-7b/meta.json
  wait $p; local r=$?
  if [ $r -eq 0 ]; then python scripts/bits_da22_mmlu.py probe-report --dir $d/mistral-7b --out $d/PROBE.json > $d/probe_report.log 2>&1; r=$?; fi
  echo "DA22 END rc=$r" | tee -a $d/run.log; echo "rc=$r da22" > /content/bits_markers/da22.done; return $r; }
da22() { da22run probe; }
da22wcost() { # the script rewrites and fsyncs the whole cell file after every batch: its cost at the probe's and at main's row counts
  mkdir -p /content/wtest; python -u - <<'PY'
import pathlib, sys, time
sys.path[:0] = ["scripts", "python"]
import bits_da22_mmlu as S
for n in (3000, 11180):
    ids = [f"subject_name/test/{i}" for i in range(n)]
    rows = {q: dict(id=q, answer="A", logp_A=-1.234567890123, logp_B=-2.345678901234, logp_C=-3.456789012345, logp_D=-4.567890123456) for q in ids}
    t = time.time()
    for _ in range(20):
        S.atomic_write_jsonl(pathlib.Path("/content/wtest/x.jsonl"), rows, ids)
    print(f"DA22 write cost: {n} rows, {(time.time() - t) / 20 * 1000:.1f} ms per rewrite", flush=True)
PY
}
da22b1() { export DA22_LIMIT=9 DA22_SET=8.8 DA22_SLOW=1.15; da22run probe_b1 --batch-size 1; local r=$?      # core 80: batch 1, 9 units
  [ $r -eq 0 ] && da22wcost 2>&1 | tee -a /content/da22/probe_b1/run.log; return $r; }
A22F=f3765268a18588e75ce6f9fc435c0d23067fca79      # ds: layer-by-layer scoring, appended results (agy core_agy_81 PASS)
da22gate() { # core 83: the layer-group gate of A22F on the card, 1.5 units at most (the whole step is cut at 1900 s)
  at $A22F tenzo_da22f || { echo "DA22G FAIL checkout"; return 9; }
  local d=/content/da22/layer_gate; mkdir -p $d/mistral-7b
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee $d/card.txt
  timeout -k 30 $((1900-SECONDS)) python -u scripts/bits_da22_mmlu.py selftest > $d/selftest.log 2>&1 || { echo "DA22G SELFTEST FAILED"; tail -n 30 $d/selftest.log; return 1; }
  echo "DA22G selftest PASS"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $d/mem.txt & local m=$!
  timeout -k 30 $((1900-SECONDS)) python -u scripts/bits_da22_mmlu.py run --mode main --model mistral-7b --langs pol,deu --schemes fp,u8 \
    --question-count 200 --gate-questions 200 --batch-size 1 --layer-group 64 --device cuda --out $d/mistral-7b 2>&1 | tee -a $d/run.log
  local r=${PIPESTATUS[0]}
  kill $m
  echo "DA22G peak memory MiB: $(sort -n $d/mem.txt | tail -n 1)" | tee -a $d/run.log
  echo "DA22G END rc=$r after ${SECONDS} s" | tee -a $d/run.log; echo "rc=$r da22gate" > /content/bits_markers/da22gate.done; return $r; }
da22lg() { # --layer-group by core 84: 64 if the card gate gave exactly 0 for fp and u8, 0 if it gave anything else, nothing without a gate
  python - <<'PY'
import json
g = json.load(open("/content/da22/layer_gate/mistral-7b/meta.json")).get("layer_group_gate")
if g:
    s = g["schemes"]
    print(64 if g["passed"] and all(s[k]["max_abs_dlogp"] == 0 and s[k]["questions"] == 400 for k in ("fp", "u8")) else 0)
PY
}
da22check() { # core 84: fp accuracy check (2000 questions) of the four Colab models, both models of a pair on this card
  at $A22F tenzo_da22f || { echo "DA22C FAIL checkout"; return 9; }
  local lg=$(da22lg); [ -n "$lg" ] || { echo "DA22C STOP: no card gate result"; return 3; }
  local d=/content/da22/check m r; mkdir -p $d; echo "DA22C layer-group $lg"; df -h /content | tail -n 1
  for m in bielik-7b leolm-7b qra-7b leolm-llama2-7b; do
    local t0=$SECONDS
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > /content/da22mem_$m.txt & local mp=$!
    timeout -k 30 2400 python -u scripts/bits_da22_mmlu.py run --mode check --model $m --langs pol,deu --batch-size 1 --layer-group $lg \
      --device cuda --out $d/$m 2>&1 | tee -a $d/run_$m.log
    r=${PIPESTATUS[0]}
    kill $mp
    echo "DA22C $m rc=$r, $((SECONDS-t0)) s with download and gate, peak memory MiB: $(sort -n /content/da22mem_$m.txt | tail -n 1)" | tee -a $d/run_$m.log
    [ $r -eq 0 ] || break
  done
  echo "DA22C END rc=$r after ${SECONDS} s"; echo "rc=$r da22check" > /content/bits_markers/da22check.done; return $r; }
da22main() { # da22main MODEL...: core 84: fp and u8 on all 11180 questions, fp of the check reused; only after A_CHECK.json and the forecast
  at $A22F tenzo_da22f || { echo "DA22M FAIL checkout"; return 9; }
  local lg=$(da22lg); [ -n "$lg" ] || { echo "DA22M STOP: no card gate result"; return 3; }
  local d=/content/da22/main m r=0; mkdir -p $d
  for m in "$@"; do
    [ -s /content/da22/check/$m/meta.json ] || { echo "DA22M STOP: no check results of $m"; r=3; break; }
    local t0=$SECONDS
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > /content/da22mem_main_$m.txt & local mp=$!
    python -u scripts/bits_da22_mmlu.py run --mode main --model $m --langs pol,deu --batch-size 1 --layer-group $lg \
      --device cuda --out $d/$m --reuse-fp /content/da22/check/$m 2>&1 | tee -a $d/run_$m.log
    r=${PIPESTATUS[0]}
    kill $mp
    echo "DA22M $m rc=$r, $((SECONDS-t0)) s, peak memory MiB: $(sort -n /content/da22mem_main_$m.txt | tail -n 1)" | tee -a $d/run_$m.log
    [ $r -eq 0 ] || break
  done
  echo "DA22M END rc=$r $* after ${SECONDS} s"; echo "rc=$r da22main $*" >> /content/bits_markers/da22main.done; return $r; }
da22go() { # core 85: fp check of the two Colab pairs; only if both are eligible and the whole fits 80 units, main of both at once
  at $A22F tenzo_da22f || { echo "DA22GO FAIL checkout"; return 9; }
  DA22_ROOT=/content/da22 python -u - <<'PY' || { echo "DA22GO: main not started"; return 1; }
import json, os, pathlib, sys, time
sys.path[:0] = ["scripts", "python"]
import bits_da22_mmlu as S
root = pathlib.Path(os.environ["DA22_ROOT"])
a = S.analyze_a_check(root / "check", pairs=S.A_PAIRS[:2])      # the command itself fails on the absent files of D-A20
(root / "A_CHECK_colab.json").write_text(json.dumps(a, ensure_ascii=False, indent=1) + "\n")
sec = 0.0
for m in ("bielik-7b", "leolm-7b", "qra-7b", "leolm-llama2-7b"):
    runs = json.loads((root / "check" / m / "meta.json").read_text())["runs"]
    s = (runs["pol_fp"]["seconds_per_pass"] + runs["deu_fp"]["seconds_per_pass"]) / 2
    t = (18360 + 22360 + 800) * s + 1600 * 0.47 + 240      # main's new-path passes and layer gate, its package gate, the load
    sec += t
    print(f"DA22GO {m}: check {s:.3f} s per pass, main forecast {t / 3600:.2f} h")
h, mi, se = map(int, open(os.environ.get("DA22_ARMLOG", "/content/vm_watchdog.log")).readline().split()[0].split(":"))
now = time.gmtime()
gone = (now.tm_hour * 3600 + now.tm_min * 60 + now.tm_sec - (h * 3600 + mi * 60 + se)) % 86400
spent = 1.1 + gone * 2.73 / 3600      # 1.0 of the first probe, 0.1 of this session before its watchdog
total = spent + sec * 2.73 / 3600
go = all(t in a["eligible_pairs"] for t in ("Mistral-7B", "Llama-2-7B")) and total <= 80
print(f"DA22GO eligible={a['eligible_pairs']}; spent {spent:.1f} units, main {sec / 3600:.1f} h = {sec * 2.73 / 3600:.1f} units, "
      f"total {total:.1f} of 80 -> {'GO' if go else 'NO'}")
sys.exit(0 if go else 1)
PY
  da22main bielik-7b leolm-7b && da22main qra-7b leolm-llama2-7b || return $?
  touch /content/plan.stop; }
