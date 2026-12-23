while pgrep -f "queues/prep.sh" >/dev/null; do sleep 10; done
# files of the next D-A7 models (order core_12), made beside the GPU work exactly as gguf_kl.py run makes them (it skips files that exist)
. /content/queues/lib.sh
at $GK tenzo_gguf || exit 9
for m in "$@"; do
  while [ $(df --output=avail -BG /content | tail -1 | tr -dc 0-9) -lt 40 ]; do sleep 20; done
  [ -e /content/gguf.ok ] || { echo "gate failed, prep stops"; exit 1; }
  PYTHONPATH=$PWD/scripts:$PWD/python nice -n 3 python - $m <<'P' || exit 1
import os, pathlib, shutil, sys
from gguf_kl import FORMATS, TOKENIZER, fetch, say, sh
m = sys.argv[1]; work = pathlib.Path("/content/wg"); w = work / m; ll = work / "llama.cpp"; log = pathlib.Path(f"/content/prep_{m}.log")
w.mkdir(parents=True, exist_ok=True)
f16 = w / "f16.gguf"
if not f16.exists():
    fetch(m, w / "hf", ["*.safetensors", *TOKENIZER])
    sh([sys.executable, ll / "convert_hf_to_gguf.py", w / "hf", "--outtype", "f16", "--outfile", w / "tmp.gguf"], log)
    (w / "tmp.gguf").rename(f16)
    shutil.rmtree(w / "hf")
for q in FORMATS:
    if not (w / f"{q}.gguf").exists():
        sh([work / "b_q/bin/llama-quantize", f16, w / "tmp.gguf", q, os.cpu_count()], log)
        (w / "tmp.gguf").rename(w / f"{q}.gguf")
(w / "ready").touch(); say("PREP ready", m)
P
done
