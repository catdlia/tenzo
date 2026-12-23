#!/bin/bash
# tenzo-l4 from an empty disk: environment of fix, compatibility check. Results of earlier machines are copied to ~/fix/out from the laptop.
set -eu; cd ~/fix; say(){ echo "$(date -u +%F_%T) $*" | tee -a queue.log; }
say setup start; mkdir -p out logs
[ -d tenzo ] || git clone -q --filter=blob:none -b claude/2026-12-22-fix https://github.com/catdlia/tenzo.git tenzo
[ -x venv/bin/python ] || python3 -m venv venv
venv/bin/python -m pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
venv/bin/python -m pip install -q transformers==5.14.1 numpy accelerate sentencepiece pytest
say "$(venv/bin/python -c 'import torch, transformers, numpy; print(torch.__version__, transformers.__version__, numpy.__version__, torch.cuda.is_available())')"
export PYTHONPATH=$HOME/fix/tenzo/python HF_HOME=$HOME/fix/hf PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
venv/bin/python tenzo/scripts/bits_measure.py --model llama-3.2-3b --langs eng,ukr --stage ntrex --no-lstar --levels 8,16,32 --extra noq --rows 5 --out ~/fix/compat > logs/compat_run.txt 2>&1
COMPAT_DIR=~/fix/compat venv/bin/python tenzo/results/2026-12-22_fix/vm/compat_check.py > compat.txt 2>&1 && touch compat.pass
say "$(tail -1 compat.txt)"; say SETUP DONE
