#!/usr/bin/env python3
"""T0 of results/2026-12-19_ggmlbridge/PLAN.md section 3: the `ggml:*` primitives of tenzo.kv against the REAL ggml of the pinned llama.cpp.

The reference is `tools/ggml_quant_ref` (build: see its CMakeLists.txt; default binary ~/tenzo-refs/ggml-quant-ref-build/ggml_quant_ref, or
$GGML_QUANT_REF): `cpu` = ggml_get_type_traits_cpu(t)->from_float (what ggml_set_rows calls for the cache), `ref` = the portable *_ref routine.

Checks:
  * q4_0 against `cpu` and `ref`, q8_0 against `cpu`: dequantized arrays must be IDENTICAL (values; -0.0 == +0.0) on every input;
    q8_0 against `ref` and f16 against ggml_fp32_to_fp16 are reported;
  * the `norm` permutation equals the permutation that conversion/llama.py:177 applies to k_proj rows (copied code, cited);
  * block axis: quantizing a [B, H, T, D] tensor equals quantizing each (b, h, t) row on its own;
  * T0b (amendment B-A3): the FWHT of the simulator equals the real FWHT op of ggml (tools/ggml_quant_ref/ggml_hadamard_ref, hint GGML_HINT_SRC0_IS_HADAMARD) bit for bit for n in
    {64, 128, 256} on every distribution, and the K / V paths of the `hada` schemes equal the chain assembled from the real ops (FWHT, q4_0 / q8_0 `cpu`, FWHT) bit for bit;
    the distance between the FWHT path and the dense matmul path of ggml is reported; n_rot_k / n_rot_v follow llama-kv-cache.cpp:311-343;
  * the registered schemes exist, and `prerope` fires a forward hook on every k_proj of a tiny Qwen2 and changes the output only through K.

Usage: python python/tests/test_ggml_quant.py [--out results/2026-12-19_ggmlbridge/t0/t0_ggml_quant.json]
Exit code 1 if T0 or T0b fails (q4_0 vs cpu/ref, q8_0 vs cpu, or the FWHT / hada paths not identical).
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tenzo.kv import ggml_quant as G  # noqa: E402
from tenzo.kv import schemes  # noqa: E402

BIN = pathlib.Path(os.environ.get("GGML_QUANT_REF", "~/tenzo-refs/ggml-quant-ref-build/ggml_quant_ref")).expanduser()
HBIN = pathlib.Path(os.environ.get("GGML_HADAMARD_REF", "~/tenzo-refs/ggml-quant-ref-build/ggml_hadamard_ref")).expanduser()
N = 2_097_152  # elements per distribution (65 536 blocks)


def inputs():
    rng = np.random.default_rng(0)
    out = {}
    out["normal"] = rng.standard_normal(N).astype(np.float32)
    out["student_t2"] = rng.standard_t(2, N).astype(np.float32)
    q = rng.standard_normal(N).astype(np.float32).reshape(-1, 128)
    for r in range(q.shape[0]):  # a few outlier channels per 128-channel head, like the K of Qwen2.5
        ch = rng.choice(128, 3, replace=False)
        q[r, ch] *= rng.uniform(30, 300, 3).astype(np.float32)
    out["qwen_like"] = q.reshape(-1)
    z = np.zeros(N, np.float32)
    out["zeros"] = z
    c = np.repeat(rng.standard_normal(N // 32).astype(np.float32), 32)
    out["constant_blocks"] = c
    b = rng.standard_normal(N).astype(np.float32).reshape(-1, 32)
    sgn = rng.integers(0, 2, b.shape[0]) * 2 - 1
    pos = rng.integers(0, 32, b.shape[0])
    b[np.arange(b.shape[0]), pos] = sgn * (np.abs(b).max(1) + 1.0)  # the largest element has a known sign
    out["max_sign_forced"] = b.reshape(-1)
    t = rng.standard_normal(N).astype(np.float32).reshape(-1, 32)
    m = np.abs(t).max(1)
    i, j = rng.integers(0, 16, t.shape[0]), rng.integers(16, 32, t.shape[0])
    s2 = rng.integers(0, 2, t.shape[0]) * 2 - 1
    t[np.arange(t.shape[0]), i] = (m + 1)
    t[np.arange(t.shape[0]), j] = s2 * (m + 1)  # two elements of equal magnitude (equal or opposite sign)
    out["max_ties"] = t.reshape(-1)
    # exact code boundaries. q4_0: first element -8 -> d = 1, id = 1; the others m + 0.5 (x*id + 8.5 is an integer) and one ulp either side.
    # q8_0: first element 127 -> d = 1, id = 1; the others m + 0.5 (ties for round-half-even) and one ulp either side.
    rows = []
    for base_first, grid in ((-8.0, np.arange(-8, 8) + 0.5), (127.0, np.arange(-127, 127) + 0.5)):
        for _ in range(4096):
            v = rng.choice(grid, 31)
            k = rng.integers(0, 3, 31)
            v = np.where(k == 1, np.nextafter(v, np.float32(1e9)), np.where(k == 2, np.nextafter(v, np.float32(-1e9)), v))
            rows.append(np.concatenate([[base_first], v]).astype(np.float32))
    out["code_boundaries"] = np.concatenate(rows)
    sub = (rng.standard_normal(N) * np.repeat(10.0 ** rng.uniform(-9, -4, N // 32), 32)).astype(np.float32)
    out["tiny_subnormal_scales"] = sub
    out["wide_dynamic_range"] = (rng.standard_normal(N) * np.repeat(10.0 ** rng.uniform(-3, 4, N // 32), 32)).astype(np.float32)
    return out


def run_ref(kind, path, x):
    with tempfile.TemporaryDirectory() as d:
        fi, fo = pathlib.Path(d) / "in.f32", pathlib.Path(d) / "out.f32"
        x.astype(np.float32).tofile(fi)
        r = subprocess.run([str(BIN), kind, path, str(fi), str(fo)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return np.fromfile(fo, dtype=np.float32)


def compare(name, kind, path, x, fn):
    ref = run_ref(kind, path, x)
    mine = fn(torch.from_numpy(x)).numpy()
    diff = ~(mine == ref)
    nd = int(diff.sum())
    return dict(distribution=name, type=kind, path=path, elements=int(x.size), mismatches=nd, rate=nd / x.size,
                max_abs_diff=float(np.abs(mine - ref).max()) if nd else 0.0)


def run_had(n, x, dense=False):
    """The real ggml op of llama_mul_mat_hadamard on rows of n floats: (FWHT path, dense path or None)."""
    with tempfile.TemporaryDirectory() as d:
        fi, fo, fd = (pathlib.Path(d) / f for f in ("in.f32", "fwht.f32", "dense.f32"))
        x.astype(np.float32).tofile(fi)
        cmd = [str(HBIN), str(n), str(fi), str(fo)] + ([str(fd)] if dense else [])
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return np.fromfile(fo, dtype=np.float32), (np.fromfile(fd, dtype=np.float32) if dense else None)


def t0b(X):
    rows, ok = [], True
    for name, x in X.items():
        for n in (64, 128, 256):
            real, dense = run_had(n, x, dense=True)
            mine = G.fwht(torch.from_numpy(x).reshape(-1, n), n).numpy().reshape(-1)
            nd = int((~(mine == real)).sum())
            ok &= nd == 0
            rows.append(dict(distribution=name, test="fwht_vs_real_fwht", n=n, mismatches=nd, elements=int(x.size),
                             max_abs_diff_fwht_path_vs_dense_path=float(np.abs(real - dense).max()),
                             max_rel_diff_fwht_path_vs_dense_path=float(np.abs(real - dense).max() / max(np.abs(real).max(), 1e-30))))
        # the K and V paths of the `hada` schemes against the chain of the real ops (K: head 128 -> n 128; head 64 -> n 64; V: head 128 -> n 64)
        for t in ("q4_0", "q8_0"):
            for head, n_expect in ((128, 128), (64, 64)):
                a = run_had(n_expect, run_ref(t, "cpu", run_had(n_expect, x)[0]))[0]
                kf = G.k_function(t, hada=True)
                mine = kf(torch.from_numpy(x).reshape(-1, head)).numpy().reshape(-1)
                nd = int((~(mine == a)).sum())
                ok &= nd == 0
                rows.append(dict(distribution=name, test=f"K_path_{t}_head{head}", n=n_expect, mismatches=nd, elements=int(x.size)))
            a = run_had(64, run_ref(t, "cpu", run_had(64, x)[0]))[0]
            vf = G.v_function(t, hada=True)
            mine = vf(torch.from_numpy(x).reshape(-1, 128)).numpy().reshape(-1)
            nd = int((~(mine == a)).sum())
            ok &= nd == 0
            rows.append(dict(distribution=name, test=f"V_path_{t}_head128", n=64, mismatches=nd, elements=int(x.size)))
        # hada + norm: the permutation is outside the chain
        perm, inv = G.norm_perm(128)
        xp = x.reshape(-1, 128)[:, perm.numpy()].reshape(-1)
        a = run_had(128, run_ref("q4_0", "cpu", run_had(128, xp)[0]))[0].reshape(-1, 128)[:, inv.numpy()].reshape(-1)
        mine = G.k_function("q4_0", norm=True, hada=True)(torch.from_numpy(x).reshape(-1, 128)).numpy().reshape(-1)
        nd = int((~(mine == a)).sum())
        ok &= nd == 0
        rows.append(dict(distribution=name, test="K_path_q4_0_head128_norm", n=128, mismatches=nd, elements=int(x.size)))
    table = {d: (G.n_rot_k(d), G.n_rot_v(d)) for d in (32, 64, 96, 128, 192, 256, 512)}
    expect = {32: (0, 0), 64: (64, 64), 96: (0, 0), 128: (128, 64), 192: (64, 64), 256: (256, 64), 512: (512, 64)}  # llama-kv-cache.cpp:311-343 read by hand
    ok &= table == expect
    return dict(T0b_passed=bool(ok), rows=rows, n_rot_table_k_v=table, n_rot_table_expected=expect)


def perm_check():
    """conversion/llama.py:177 of the pin, copied: permute(weights, n_head, n_head_kv) on a k_proj weight of shape [n_head_kv*D, hidden]."""
    def permute(weights, n_head, n_head_kv):  # noqa: ANN001
        if n_head_kv is not None and n_head != n_head_kv:
            n_head = n_head_kv
        return (weights.reshape(n_head, 2, weights.shape[0] // n_head // 2, *weights.shape[1:]).swapaxes(1, 2).reshape(weights.shape))

    out = {}
    for hkv, d in ((2, 64), (8, 128)):
        w = np.arange(hkv * d * 3, dtype=np.float32).reshape(hkv * d, 3)  # row r is channel r of head r // d
        pw = permute(w, 4 * hkv, hkv)
        perm, inv = G.norm_perm(d)
        want = np.concatenate([w[h * d:(h + 1) * d][perm.numpy()] for h in range(hkv)])
        out[f"hkv{hkv}_d{d}"] = bool(np.array_equal(pw, want)) and bool(np.array_equal(np.arange(d)[perm.numpy()][inv.numpy()], np.arange(d)))
    return out


def block_axis_check():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 3, 5, 128, generator=g) * 7
    res = {}
    for t in ("q4_0", "q8_0"):
        f = G.QUANT[t]
        full = f(x)
        rows = torch.stack([f(x[b, h, s]) for b in range(2) for h in range(3) for s in range(5)]).reshape(x.shape)
        res[t] = bool(torch.equal(full, rows))
    return res


def hook_check():
    import transformers

    from tenzo.kv import HFRunner  # noqa: F401  (the import registers nothing else)

    cfg = transformers.Qwen2Config(vocab_size=200, hidden_size=128, intermediate_size=192, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=256, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    torch.manual_seed(0)
    m = transformers.Qwen2ForCausalLM(cfg).eval()
    with tempfile.TemporaryDirectory() as d:
        m.save_pretrained(d)
        r = HFRunner(d, device="cpu", dtype="legacy32", local_files_only=True, log=lambda *a: None)
        seq = [1] + list(range(5, 45))
        names = ("fp", "ggml:f16:f16", "ggml:q4_0:f16", "ggml:q4_0:f16:prerope", "ggml:q4_0:f16:rot", "ggml:f16:q4_0", "ggml:q4_0:f16", "fp")
        res = {}
        for n in names:
            r.set_scheme(n)
            res.setdefault(n, []).append(r.score_seqs([seq])[0])
        calls = {"n": 0}
        r.set_scheme("ggml:f16:f16:prerope")
        hs = list(r._prerope_handles)
        out = dict(n_prerope_hooks_installed=len(hs), n_k_proj=sum(1 for n, mod in r.model.named_modules() if n.endswith("k_proj")))
        r.set_scheme("fp")
        out["hooks_removed_by_next_scheme"] = len(r._prerope_handles) == 0
        # repeated scheme names give identical scores; schemes differ from the base and from each other
        out["repeat_identical"] = res["ggml:q4_0:f16"][0] == res["ggml:q4_0:f16"][1] and res["fp"][0] == res["fp"][1]
        base = res["ggml:f16:f16"][0]
        out["max_dlp_vs_base"] = {n: max(abs(a - b) for a, b in zip(res[n][0], base)) for n in res if n != "ggml:f16:f16"}
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    assert BIN.exists() and HBIN.exists(), f"build tools/ggml_quant_ref first ({BIN}, {HBIN})"
    X = inputs()
    rows = []
    for name, x in X.items():
        rows.append(compare(name, "q4_0", "cpu", x, G.ggml_q4_0))
        rows.append(compare(name, "q4_0", "ref", x, G.ggml_q4_0))
        rows.append(compare(name, "q8_0", "cpu", x, G.ggml_q8_0))
        rows.append(compare(name, "q8_0", "ref", x, G.ggml_q8_0))
        rows.append(compare(name, "f16", "cpu", x, G.ggml_f16))
    gate = [r for r in rows if (r["type"] == "q4_0") or (r["type"] == "q8_0" and r["path"] == "cpu")]
    t0 = all(r["mismatches"] == 0 for r in gate)
    tb = t0b(X)
    res = dict(binary=str(BIN).replace(str(pathlib.Path.home()), "~"), hadamard_binary=str(HBIN).replace(str(pathlib.Path.home()), "~"), elements_per_distribution=N, T0_passed=bool(t0), T0b=tb, rows=rows,
               norm_permutation_equals_conversion=perm_check(), block_axis=block_axis_check(), schemes_registered=sum(1 for n in schemes.SCHEMES if n.startswith(("ggml:", "cmp:"))),
               hooks=hook_check())
    for r in rows:
        if r["mismatches"] or r["path"] == "ref" and r["type"] == "q8_0":
            print("DIFF", r)
    for r in tb["rows"]:
        if r["mismatches"]:
            print("DIFF-T0b", r)
    print("T0b", "PASSED" if tb["T0b_passed"] else "FAILED", "| max dense-vs-fwht rel diff", max((r.get("max_rel_diff_fwht_path_vs_dense_path", 0.0) for r in tb["rows"]), default=0.0))
    print("T0", "PASSED" if t0 else "FAILED", "| perm", res["norm_permutation_equals_conversion"], "| block axis", res["block_axis"],
          "| schemes", res["schemes_registered"], "| hooks", res["hooks"])
    if a.out:
        p = pathlib.Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=1) + "\n")
    return 0 if t0 and tb["T0b_passed"] and all(res["norm_permutation_equals_conversion"].values()) and all(res["block_axis"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
