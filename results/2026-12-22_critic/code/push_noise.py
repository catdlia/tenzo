"""python push_noise.py SLUG SCRATCH_DIR "model,model" "extra args" : push a private CPU kernel at the current HEAD (must be on origin)."""
import json, pathlib, subprocess, sys
slug, d, models, args = sys.argv[1:5]; H = pathlib.Path(__file__).parent; d = pathlib.Path(d) / slug; d.mkdir(parents=True, exist_ok=True); models = models.split(",")
c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=H, capture_output=True, text=True, check=True).stdout.strip()
assert subprocess.run(["git", "branch", "-r", "--contains", c], cwd=H, capture_output=True, text=True).stdout.strip(), "push first"
t = (H / "kaggle_noise.py").read_text(); assert t.count("CONFIG = None") == 1
(d / "k.py").write_text(t.replace("CONFIG = None", "CONFIG = " + repr(dict(commit=c, models=models, args=args.split()))))
(d / "kernel-metadata.json").write_text(json.dumps(dict(id=f"catdlia/{slug}", title=slug, code_file="k.py", language="python", kernel_type="script", is_private="true", enable_gpu="false", enable_tpu="false",
    enable_internet="true", dataset_sources=["catdlia/tenzo-e13-eurollm"] if "eurollm-1.7b" in models else [], competition_sources=[], kernel_sources=[], model_sources=[])))
sys.exit(subprocess.run(["kaggle", "kernels", "push", "-p", str(d), "-t", "41400"]).returncode)
