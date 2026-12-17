#!/usr/bin/env python3
"""Regression test for the head-dim parametrization of kv_ptq (coordinator, 2026-12-02).

1. D = 128: every scheme of the previous kv_ptq (commit 6a1ef22, read with `git show`, or --old PATH) gives
   byte-identical K/V outputs and identical bits() on seeded random tensors, with and without INT8 windows.
2. D = 64 (SmolLM2): the Hadamard matrix is orthonormal, every scheme runs, rotation is undone exactly for the
   identity quantizer, and the INT8 scale overhead is 16/64 bits.
3. The T51 V-bits family (S3V2/S3V3/S3V4) has the expected asymptotic bits.

This does not replace the end-to-end check in the agent prompt (golden BitNet S3+s4r32 on 4 FLORES-32 windows must
give byte-identical score files); it only makes that check very likely to pass.
Usage: python3 tools/reference/test_kv_ptq_head_dim.py [--old path/to/old_kv_ptq.py]
"""
import argparse, importlib.util, pathlib, subprocess, sys, tempfile
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD_COMMIT = "6a1ef22"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def old_module(old_path):
    if old_path is None:
        src = subprocess.run(["git", "-C", str(ROOT), "show", f"{OLD_COMMIT}:tools/reference/kv_ptq.py"],
                             check=True, capture_output=True, text=True).stdout
        tmp = pathlib.Path(tempfile.mkdtemp()) / "kv_ptq_old.py"
        tmp.write_text(src)
        old_path = tmp
    return load(old_path, "kv_ptq_old")


def run_hook(mod, name, k, v):
    hook, _ = mod.make_hook(name)
    out = hook(k.clone(), v.clone(), 0)
    if isinstance(out, dict):
        return [out["k"], out["v"], out["k_alt"], out["v_alt"], out["alt_mask"]]
    return list(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default=None)
    a = ap.parse_args()
    new = load(HERE / "kv_ptq.py", "kv_ptq_new")
    old = old_module(a.old)
    torch.manual_seed(0)
    fails = 0

    # 1. D = 128 byte-identical to the old module
    names = list(old.SCHEMES)
    names += [n + "+s4r32" for n in old.SCHEMES if n not in ("fp32",)] + ["K8V:S3+s4r32", "KV8:S3+s4r32", "S3+s4r128"]
    for T in (7, 64, 100):
        k = torch.randn(1, 5, T, 128) * torch.linspace(0.2, 3.0, 128)
        v = torch.randn(1, 5, T, 128)
        for n in names:
            a_out, b_out = run_hook(old, n, k, v), run_hook(new, n, k, v)
            same = len(a_out) == len(b_out) and all(torch.equal(x, y) for x, y in zip(a_out, b_out))
            if not same:
                print("FAIL D=128 output differs:", n, "T", T); fails += 1
    for n in names:
        for ctx in (None, 64, 512, 1024, 2048):
            if old.bits(n, ctx) != new.bits(n, ctx):
                print("FAIL bits differ:", n, ctx, old.bits(n, ctx), new.bits(n, ctx)); fails += 1
    print("D=128: %d schemes x 3 lengths compared, bits at 5 contexts" % len(names))

    # 2. D = 64
    R = new.hadamard(d=64)
    if not torch.allclose(R @ R.T, torch.eye(64), atol=1e-6):
        print("FAIL D=64 Hadamard not orthonormal"); fails += 1
    if not torch.equal(new.hadamard(d=128), old.hadamard()):
        print("FAIL D=128 Hadamard differs from old"); fails += 1
    x = torch.randn(1, 32, 50, 64)
    if not torch.allclose(new.rotated(lambda y: y, x), x, atol=1e-5):
        print("FAIL D=64 rotation not undone"); fails += 1
    for n in list(new.SCHEMES) + ["S3+s4r32", "S3V4+s4r32", "S13+s4r32", "tenzo_int8"]:
        try:
            out = run_hook(new, n, x, x * 0.5)
            assert out[0].shape == x.shape and torch.isfinite(out[0]).all() and torch.isfinite(out[1]).all()
        except Exception as e:  # noqa: BLE001
            print("FAIL D=64 scheme", n, repr(e)); fails += 1
    if abs(new.bits("tenzo_int8", None, d=64) - 8.25) > 1e-12:
        print("FAIL D=64 int8 bits"); fails += 1
    print("D=64: Hadamard, rotation and all schemes OK" if not fails else "")

    # 3. V-bits family, asymptotic bits (K ternary g32 = 2.5; V asym g32: 2/3/4 bits + 1 bit of scale and zero point)
    for n, want in (("S3V2", (2.5 + 3) / 2), ("S3V3", (2.5 + 4) / 2), ("S3V4", (2.5 + 5) / 2)):
        if abs(new.bits(n) - want) > 1e-12:
            print("FAIL bits", n, new.bits(n), want); fails += 1
    for n in ("S3", "S3V2+s4r32", "S3V3+s4r32", "S3V4+s4r32", "S13+s4r32"):
        print("  bits %-12s asym %.3f  @512 %.3f  @1024 %.3f" % (n, new.bits(n), new.bits(n, 512), new.bits(n, 1024)))
    print("RESULT:", "PASS" if fails == 0 else "FAIL (%d)" % fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
