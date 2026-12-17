#!/usr/bin/env python3
"""Block E: same-condition end-to-end comparison, Tenzo vs bitnet.cpp (llama-bench), on this laptop.

Conditions for both engines: 4 threads pinned to cpus 0-3 (Tenzo: dev container, cpuset 0-3, OMP_PLACES=cores spread;
bitnet.cpp: host taskset -c 0-3 -t 4), prompt lengths {16,128,512}, 128 generated tokens, greedy, 5 repetitions, MEDIAN reported.
Nothing else heavy may run meanwhile. All numbers come from the rows this script writes to --out (CSV).

Metrics per (engine, kv, prompt_len):
  pp_tps        prompt tokens / prefill seconds        (Tenzo: token-by-token prefill; llama.cpp: one batch)
  tg_tps        generated tokens / decode seconds      (Tenzo: decode AFTER the prompt; llama-bench -n: decode from an EMPTY context)
  pg_tps        (prompt+gen tokens) / total seconds    (the only like-for-like number: Tenzo measured, llama-bench -pg measured)
  rss_mb        peak resident set of the process (Tenzo: VmHWM at exit; llama-bench: wait4 ru_maxrss)
"""
import argparse, csv, json, os, re, shlex, statistics, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "BitNet/build/bin/llama-bench"
GGUF = ROOT / "BitNet/models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf"
FIELDS = ["engine", "kv", "prompt_len", "gen_len", "rep", "pp_tps", "tg_tps", "pg_tps", "rss_mb", "threads", "cpus", "governor", "load1", "note"]
BENCH_IN_CONTAINER = False
TENZO_CMD_PREFIX = None
TENZO_BIN = "/app/cmake-build-debug/tenzo-inference"
LLAMA_CMD_PREFIX = None
MODEL_ABS = False
THREADS = 4
CPUS = "0-3"


def governor():
    try: return Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except Exception: return "unknown"


def run_tenzo(kv, pp, tg, ids_file, ctx, model="models/bitnet-1.58b"):
    m_arg = model if MODEL_ABS else ("/app/" + model)
    i_arg = str(ids_file) if MODEL_ABS else ("/app/" + str(ids_file))
    if TENZO_CMD_PREFIX:
        cmd = shlex.split(TENZO_CMD_PREFIX) + [
            "env", f"OMP_NUM_THREADS={THREADS}", "OMP_PLACES=cores", "OMP_PROC_BIND=spread",
            TENZO_BIN, "-m", m_arg, "--kv-quant", kv, "-c", str(ctx),
            "--ids-file", i_arg, "--bench-pp", str(pp), "--bench-tg", str(tg),
        ]
    else:
        cmd = ["docker", "compose", "-f", str(ROOT / "docker-compose.yml"), "run", "--rm", "-e", "OMP_PLACES=cores", "-e", "OMP_PROC_BIND=spread", "dev",
               TENZO_BIN, "-m", m_arg, "--kv-quant", kv, "-c", str(ctx),
               "--ids-file", i_arg, "--bench-pp", str(pp), "--bench-tg", str(tg)]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout
    m = re.search(r"BENCH_FAIR,(.*)", out)
    if not m: raise RuntimeError("no BENCH_FAIR line:\n" + out[-400:])
    d = dict(kv.split("=") for kv in m.group(1).split(","))
    pp_ms, tg_ms = float(d["pp_ms"]), float(d["tg_ms"])
    return {"pp_tps": pp / (pp_ms / 1e3), "tg_tps": tg / (tg_ms / 1e3), "pg_tps": (pp + tg) / ((pp_ms + tg_ms) / 1e3), "rss_mb": float(d["hwm_kb"]) / 1024}


def run_llama(kind, pp, tg, ctk, extra):
    env = dict(os.environ, LD_LIBRARY_PATH=str(BENCH.parent))
    if LLAMA_CMD_PREFIX:
        wrapper = (
            "import resource,subprocess,sys;"
            "p=subprocess.run(sys.argv[1:],capture_output=True,text=True);"
            "sys.stdout.write(p.stdout);"
            "sys.stderr.write(p.stderr+f'\\nLLAMA_RSS_KB={resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}\\n');"
            "sys.exit(p.returncode)"
        )
        args = shlex.split(LLAMA_CMD_PREFIX) + [
            "python3", "-c", wrapper, str(BENCH), "-m", str(GGUF), "-t", str(THREADS), "-r", "1", "-o", "json", "-ctk", ctk, "-ctv", ctk
        ] + extra
    elif BENCH_IN_CONTAINER:  # binary built inside the dev container (e.g. ~/tenzo-refs/BitNet): run it there, cpuset 0-3
        refs = str(BENCH).split("/BitNet/")[0]
        bench = "/refs/BitNet/" + str(BENCH).split("/BitNet/")[1]
        args = ["docker", "compose", "-f", str(ROOT / "docker-compose.yml"), "run", "--rm", "-v", refs + ":/refs", "dev", bench,
                "-m", "/app/BitNet/models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf", "-t", str(THREADS), "-r", "1", "-o", "json", "-ctk", ctk, "-ctv", ctk] + extra
    else:
        args = ["taskset", "-c", CPUS, str(BENCH), "-m", str(GGUF), "-t", str(THREADS), "-r", "1", "-o", "json", "-ctk", ctk, "-ctv", ctk] + extra
    if kind == "pp": args += ["-p", str(pp), "-n", "0"]
    elif kind == "tg": args += ["-p", "0", "-n", str(tg)]
    else: args += ["-p", "0", "-n", "0", "-pg", f"{pp},{tg}"]
    import tempfile
    with tempfile.TemporaryFile("w+") as fo, tempfile.TemporaryFile("w+") as fe:
        p = subprocess.Popen(args, stdout=fo, stderr=fe, env=env, text=True)
        hwm = 0.0
        while p.poll() is None:                       # VmHWM is a monotonic peak: the last successful read before exit is the peak
            try:
                for line in open(f"/proc/{p.pid}/status"):
                    if line.startswith("VmHWM:"): hwm = max(hwm, float(line.split()[1]) / 1024)
            except OSError: pass
            time.sleep(0.2)
        fo.seek(0); fe.seek(0); out, err = fo.read(), fe.read()
    rss = hwm if (hwm > 0 and not BENCH_IN_CONTAINER and not LLAMA_CMD_PREFIX) else None  # in-container: hwm would be the docker CLI's
    if LLAMA_CMD_PREFIX:
        rm = re.search(r"LLAMA_RSS_KB=(\d+)", err)
        if rm: rss = float(rm.group(1)) / 1024.0
    if p.returncode != 0: raise RuntimeError(f"llama-bench failed ({p.returncode}): {err[-300:]}")
    rows = json.loads(out[out.index("["):]) if (BENCH_IN_CONTAINER or LLAMA_CMD_PREFIX) else json.loads(out)
    return rows[0]["avg_ts"], rss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=5); ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--prompts", default="16,128,512"); ap.add_argument("--ids-file", default="results/2026-11-18_overnight/e2e_ids.txt")
    ap.add_argument("--tenzo-kv", default="fp32,int8_fused,tl1_fused"); ap.add_argument("--skip-llama", action="store_true")
    ap.add_argument("--model", default="models/bitnet-1.58b", help="Tenzo model dir (relative to repo)")
    ap.add_argument("--llama-prompts", default=None, help="prompt lengths for bitnet.cpp (default: same as --prompts)")
    ap.add_argument("--llama-ctk", default="f16,q8_0", help="bitnet.cpp KV types")
    ap.add_argument("--bench", default=None, help="llama-bench binary (default BitNet/build/bin/llama-bench)")
    ap.add_argument("--bench-in-container", action="store_true", help="run --bench inside the dev container (RSS then not measured)")
    ap.add_argument("--tenzo-cmd-prefix", default=None, help="custom prefix to invoke tenzo-inference")
    ap.add_argument("--tenzo-bin", default="/app/cmake-build-debug/tenzo-inference")
    ap.add_argument("--llama-cmd-prefix", default=None, help="custom prefix to invoke llama-bench")
    ap.add_argument("--gguf", default=None, help="override GGUF path")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cpus", default="0-3")
    ap.add_argument("--model-abs", action="store_true", help="treat --model and --ids-file as verbatim paths without /app/ prefix")
    a = ap.parse_args()
    global BENCH, GGUF, BENCH_IN_CONTAINER, TENZO_CMD_PREFIX, TENZO_BIN, LLAMA_CMD_PREFIX, MODEL_ABS, THREADS, CPUS
    if a.bench: BENCH = Path(os.path.expanduser(a.bench))
    if a.gguf: GGUF = Path(os.path.expanduser(a.gguf))
    BENCH_IN_CONTAINER = a.bench_in_container
    TENZO_CMD_PREFIX = a.tenzo_cmd_prefix
    TENZO_BIN = a.tenzo_bin
    LLAMA_CMD_PREFIX = a.llama_cmd_prefix
    MODEL_ABS = a.model_abs
    THREADS = a.threads
    CPUS = a.cpus
    gov = governor(); rows = []
    prompts = [int(x) for x in a.prompts.split(",")]
    w = csv.DictWriter(open(a.out, "w", newline=""), fieldnames=FIELDS); w.writeheader()
    def emit(r):
        r.update(threads=THREADS, cpus=CPUS, governor=gov, load1=open("/proc/loadavg").read().split()[0]); w.writerow(r); sys.stdout.flush()
    for pp in prompts:
        for kv in [k for k in a.tenzo_kv.split(",") if k]:
            for rep in range(a.reps):
                m = run_tenzo(kv, pp, a.gen, a.ids_file, 1024, a.model)
                emit({"engine": "tenzo", "kv": kv, "prompt_len": pp, "gen_len": a.gen, "rep": rep, **m, "note": "token-by-token prefill; tg after the prompt"})
        if a.skip_llama: continue
        if a.llama_prompts is not None and pp not in [int(x) for x in a.llama_prompts.split(",")]: continue
        for ctk in a.llama_ctk.split(","):
            extra = [] if ctk == "f16" else ["-fa", "1"]
            for rep in range(a.reps):
                try:
                    pps, rss = run_llama("pp", pp, a.gen, ctk, extra); tgs, _ = run_llama("tg", pp, a.gen, ctk, extra); pgs, _ = run_llama("pg", pp, a.gen, ctk, extra)
                except RuntimeError as e:
                    emit({"engine": "bitnet.cpp", "kv": ctk, "prompt_len": pp, "gen_len": a.gen, "rep": rep, "note": "UNSUPPORTED: " + str(e)[:120]}); break
                emit({"engine": "bitnet.cpp", "kv": ctk, "prompt_len": pp, "gen_len": a.gen, "rep": rep, "pp_tps": pps, "tg_tps": tgs, "pg_tps": pgs, "rss_mb": rss,
                      "note": "tg_tps measured from an EMPTY context (llama-bench -n); pg_tps = llama-bench -pg"})


if __name__ == "__main__":
    main()
