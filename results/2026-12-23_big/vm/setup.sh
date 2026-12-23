#!/bin/bash
# tenzo-big: environment. The repository comes as an archive from the laptop (~/tenzo), no tokens are needed. Known traps: queue/sent/long_fix_1.txt.
set -e
cd ~
sudo -n shutdown -P +825 >/dev/null 2>&1 || true        # second line of defence: power off 13 h 45 min after the setup
[ -d venv ] || python3 -m venv --system-site-packages --without-pip venv
P="python3 -m pip --python venv/bin/python install -q"
$P transformers==5.14.1 huggingface_hub hf_xet
venv/bin/python -c "import torchaudio" 2>/dev/null || $P --no-deps --ignore-installed torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu129 || $P --no-deps --ignore-installed torchaudio==2.9.1
[ -f /swap ] || { sudo fallocate -l 40G /swap && sudo chmod 600 /swap && sudo mkswap -q /swap && sudo swapon /swap; }   # loading a 27B model needs more than 48 GB for a moment
venv/bin/python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(0)); from transformers import AutoModelForCausalLM"
cp -n ~/tenzo/results/2026-12-23_big/vm/queue.txt ~/queue.txt; tmux has -t watch 2>/dev/null || tmux new -d -s watch "bash ~/tenzo/results/2026-12-23_big/vm/idle_watch.sh live"
free -g | head -3; df -h / | tail -1; uptime -s
