# C2 noise controls (results/2026-12-22_critic/PLAN.md): runs noise_measure.py for the models of CONFIG, one after another. Filled by push_noise.py.
CONFIG = None
import glob, os, shutil, subprocess, sys, time
T0 = time.time(); SRC = "/tmp/tenzo"; OUT = "/kaggle/working/noise"
subprocess.run(["git", "clone", "-q", "--filter=blob:none", "https://github.com/catdlia/tenzo.git", SRC], check=True)
subprocess.run(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.14.1"], check=True)
print("cpus", os.cpu_count(), subprocess.run("free -g | sed -n 2p; nvidia-smi -L", shell=True, capture_output=True, text=True).stdout, flush=True)
bad = 0
for name in CONFIG["models"]:
    cmd = [sys.executable, f"{SRC}/results/2026-12-22_critic/code/noise_measure.py", "--model", name, "--out", OUT, *CONFIG["args"]]
    if name == "eurollm-1.7b":
        cmd += ["--model-dir", os.path.dirname(sorted(glob.glob("/kaggle/input/**/config.json", recursive=True))[0])]
    env = dict(os.environ, HF_HOME="/tmp/hf", OMP_NUM_THREADS=str(os.cpu_count()), HF_HUB_DISABLE_PROGRESS_BARS="1")
    rc = subprocess.run(cmd, env=env).returncode; bad += rc != 0
    print(f"[{time.time() - T0:.0f}s]", name, "exit", rc, flush=True)
    shutil.rmtree("/tmp/hf", ignore_errors=True)
sys.exit(bad)
