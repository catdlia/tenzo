#!/usr/bin/env python3
"""`tenzo.kv.schemes` must give byte-identical tensors to tools/reference/kv_ptq.py@0ae487c on CPU fp32 (check R2).

Usage: python python/tests/test_schemes_match_kv_ptq.py
"""
import importlib.util
import pathlib
import subprocess
import sys
import tempfile

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from tenzo.kv import schemes as new  # noqa: E402

REF_COMMIT = "0ae487c"


def load_reference():
    src = subprocess.run(["git", "-C", str(ROOT), "show", f"{REF_COMMIT}:tools/reference/kv_ptq.py"],
                         check=True, capture_output=True, text=True).stdout
    path = pathlib.Path(tempfile.mkdtemp()) / "kv_ptq_ref.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("kv_ptq_ref", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def outputs(mod, name, k, v):
    hook, desc = mod.make_hook(name)
    out = hook(k.clone(), v.clone(), 0)
    if isinstance(out, dict):
        return [out[key] for key in ("k", "v", "k_alt", "v_alt", "alt_mask")], desc
    return list(out), desc


def main():
    old = load_reference()
    torch.manual_seed(0)
    assert list(old.SCHEMES) == list(new.SCHEMES), "scheme lists differ"
    names = list(old.SCHEMES)
    names += [n + "+s4r32" for n in old.SCHEMES if n != "fp32"]
    names += ["K8V:S3+s4r32", "KV8:S3+s4r32", "S3+s4r128", "K8V:S3V4+s4r32"]
    fails, compared = 0, 0
    for d in (64, 128):
        for t in (7, 64, 100):
            k = torch.randn(1, 5, t, d) * torch.linspace(0.2, 3.0, d)
            v = torch.randn(1, 5, t, d)
            for name in names:
                (a, da), (b, db) = outputs(old, name, k, v), outputs(new, name, k, v)
                compared += 1
                same = len(a) == len(b) and all(x.dtype == y.dtype and torch.equal(x, y) for x, y in zip(a, b))
                if not same or da != db:
                    print(f"FAIL output differs: {name} d={d} T={t}")
                    fails += 1
        for name in names:
            for ctx in (None, 64, 512, 1024, 2048):
                if old.bits(name, ctx, d=d) != new.bits(name, ctx, d=d):
                    print(f"FAIL bits differ: {name} ctx={ctx} d={d}")
                    fails += 1
    print(f"compared {compared} (scheme, head dim, length) cases, {len(names)} schemes, bits at 5 contexts x 2 head dims")
    print("RESULT:", "PASS" if fails == 0 else f"FAIL ({fails})")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
