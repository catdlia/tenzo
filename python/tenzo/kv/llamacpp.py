"""Backend `llamacpp`: score windows with the real KV cache types of llama.cpp (`-ctk` / `-ctv`), not a simulation.

    from tenzo.kv import LlamaCppRunner, score_windows
    runner = LlamaCppRunner("model-q8_0.gguf", wtype="Q8_0")
    score_windows(runner, {"en": "en.ids", "uk": "uk.ids"}, ["fp", "lcpp:q8_0:q8_0", "lcpp:q4_0:q8_0"], "out", model_name="m")

It drives `tools/llamacpp_score` (build: see results/2026-12-19_realkv/PLAN.md section 1) in a subprocess: the windows of a
call are written to a temporary ids file, the binary scores them (flash attention forced on, one batch per window, log-softmax
in double over the whole GGUF vocabulary) and the log-probabilities are read back from its score file. Nothing of the
simulator is involved: `masks` (character windows) are not supported, and the schemes of `tenzo.kv.schemes` are not either.

Schemes: `fp` (= `lcpp:f16:f16`, the base) and `lcpp:<K>:<V>` with ggml types `f16`, `q8_0`, `q5_1`, `q4_0` (and `iq4_nl` on the
CPU backend; the CUDA build of the scorer only has the combinations it was configured with). The result files are named
`lcpp_<K>_<V>_<lang>.txt`, in the format of every other `tenzo.kv` score file.

A call loads the model again (the cost is the model load, a few seconds for 1-2B at Q8_0), so give the runner long chunks
(`score_windows(..., chunk=32)`).
"""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import tempfile

KV_TYPES = ("f16", "q8_0", "q5_1", "q4_0", "iq4_nl")
DEFAULT_BINARY = pathlib.Path("~/tenzo-refs/llamacpp-build-cpu/llamacpp_score").expanduser()


def parse_scheme(scheme: str) -> tuple[str, str]:
    """`fp` -> (f16, f16); `lcpp:q4_0:q8_0` -> (q4_0, q8_0)."""
    if scheme == "fp":
        return "f16", "f16"
    m = re.fullmatch(r"lcpp:([a-z0-9_]+):([a-z0-9_]+)", scheme)
    if not m or m.group(1) not in KV_TYPES or m.group(2) not in KV_TYPES:
        raise ValueError(f"unknown scheme {scheme!r}: expected fp or lcpp:<K>:<V> with types in {KV_TYPES}")
    return m.group(1), m.group(2)


def read_header(path) -> dict:
    first = pathlib.Path(path).open(encoding="utf-8").readline()
    return {m.group(1): m.group(2).strip('"') for m in re.finditer(r'(\w+)=("[^"]*"|\S+)', first.lstrip("# "))}


class LlamaCppRunner:
    regime = "llamacpp"

    def __init__(self, gguf, binary=None, threads: int = 0, n_gpu_layers: int = 0, wtype: str = "", backend: str = "cpu",
                 name: str = "model", env: dict | None = None):
        self.gguf = str(pathlib.Path(gguf).expanduser())
        self.binary = str(pathlib.Path(binary or os.environ.get("LLAMACPP_SCORE") or DEFAULT_BINARY).expanduser())
        for p in (self.gguf, self.binary):
            if not pathlib.Path(p).exists():
                raise FileNotFoundError(p)
        self.threads, self.n_gpu_layers, self.wtype, self.backend, self.name = threads, n_gpu_layers, wtype, backend, name
        self.env = dict(os.environ, **(env or {}))
        self.k, self.v = "f16", "f16"
        self.last_header: dict = {}

    def set_scheme(self, scheme: str) -> None:
        self.k, self.v = parse_scheme(scheme)

    def score_seqs(self, seqs: list[list[int]], seq_masks: list | None = None) -> list[list[float]]:
        if seq_masks is not None:
            raise NotImplementedError("llamacpp backend: character-window masks are a simulator feature")
        with tempfile.TemporaryDirectory(prefix="tenzo_lcpp_") as d:
            ids = pathlib.Path(d) / "w.ids"
            ids.write_text("".join(" ".join(map(str, s)) + "\n" for s in seqs), encoding="utf-8")
            cmd = [self.binary, "--model", self.gguf, "--name", self.name, "--out", d, "--ids", f"w={ids}", "--kv", f"{self.k}/{self.v}",
                   "--threads", str(self.threads or os.cpu_count() or 1), "--n-gpu-layers", str(self.n_gpu_layers),
                   "--backend", self.backend]
            if self.wtype:
                cmd += ["--wtype", self.wtype]
            r = subprocess.run(cmd, env=self.env, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"llamacpp_score exit {r.returncode}:\n{r.stderr[-1500:]}")
            out = pathlib.Path(d) / f"{self.k}_{self.v}_w.txt"
            hdr = read_header(out)
            assert hdr["type_k"] == self.k and hdr["type_v"] == self.v and hdr["fa"] == "1", hdr
            self.last_header = hdr
            lps: dict[int, list[float]] = {}
            cur = None
            for ln in out.read_text(encoding="utf-8").splitlines():
                if ln.startswith("w "):
                    cur = int(ln.split()[1])
                elif ln.startswith("lp ") and cur is not None:
                    lps[cur] = [float(x) for x in ln.split()[1:]]
            assert sorted(lps) == list(range(len(seqs))), "the scorer did not return every window"
            return [lps[i] for i in range(len(seqs))]

    def info(self) -> dict:
        h = self.last_header
        return dict(model=self.gguf, runner="llamacpp_score", engine=h.get("engine", "llama.cpp"), commit=h.get("commit"),
                    backend=self.backend, wtype=self.wtype, regime="llamacpp", threads=self.threads, cpu=h.get("cpu"))
