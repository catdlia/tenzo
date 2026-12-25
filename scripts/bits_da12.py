#!/usr/bin/env python3
"""Amendment D-A12: sibling comparison under real llama.cpp GGUF Q4_K_M weights.

Usage:
    python scripts/bits_da12.py GGUF_DIR [cuda|cpu] [--out OUT.json]
    python scripts/bits_da12.py selftest

Implements all rules from results/2026-12-24_agy/PLAN_DA12.md and core's nine conditions:
  - Uses exact D-A7 NTREX window draws: bits_gguf.windows() (second draw from default_rng(0)).
  - Uses bits_gguf.half_log(num, den) (clipped to [-1, 2]) and reports any clipped cell.
  - Opens numbers ONLY when all 6 models are present; if any model of a pair fails a gate,
    prints that pair as "не виміряно" with the reason and prints ZERO numbers for it.
  - Verbatim sibling rule (c387046 / ef3ff65c): "не повторено" first if hi(mean) < 0.12,
    else "повторено" if both lo > 0, else "невизначено".
  - Prints placebo (3 untaught pairs) and anchor-free diagnostic alongside.
  - For 7B (bielik-7b / leolm-7b), prints Polish-NBSP control on windows 23..31 (no verdict).
"""
import argparse
import csv
import io
import json
import pathlib
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import bits_gguf as BG
import gguf_kl as GK

MAIN_FORMAT = "Q4_K_M"
LANGS = ("eng", "ukr", "bul", "pol", "deu", "tur")
PAIRS = (
    ("4b", "mamaylm-4b", "bggpt-4b", "ukr", "bul", ("0",)),
    ("9b", "mamaylm-9b", "bggpt-9b", "ukr", "bul", ("0", "0,1")),
    ("7b", "bielik-7b", "leolm-7b", "pol", "deu", ("0", "0,1")),
)
ALL_MODELS = tuple(m for _, ma, mb, _, _, _ in PAIRS for m in (ma, mb))


def _ci(v: np.ndarray) -> dict:
    return dict(
        point=float(v[0]),
        lo=float(np.nanpercentile(v[1:], 2.5)),
        hi=float(np.nanpercentile(v[1:], 97.5)),
    )


def _load_model_sums(model_dir: pathlib.Path) -> dict:
    out = {}
    for lang in LANGS:
        rows = {}
        with open(model_dir / f"ntrexgguf_{lang}.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["scheme"] == MAIN_FORMAT:
                    rows[int(r["window"])] = (float(r["kl_sum"]), float(r["n"]))
        assert sorted(rows) == list(range(32)), f"{model_dir} {lang}: expected 32 windows, got {len(rows)}"
        out[lang] = np.array([rows[i] for i in range(32)], dtype=float).T  # (2, 32): [kl_sum, n]
    return out


def _sibling_verdict(u: np.ndarray, v: np.ndarray, mean: np.ndarray) -> str:
    # Verbatim order from c387046 / ef3ff65c: check "не повторено" FIRST.
    if float(np.nanpercentile(mean[1:], 97.5)) < 0.12:
        return "не повторено"
    if float(np.nanpercentile(u[1:], 2.5)) > 0.0 and float(np.nanpercentile(v[1:], 2.5)) > 0.0:
        return "повторено"
    return "невизначено"


def _failed_reason(meta: dict) -> str:
    g = meta.get("gates", {})
    if g.get("failure_reason"):
        return str(g["failure_reason"])
    reasons = []
    if not g.get("finite", False):
        reasons.append("non-finite")
    if not g.get("same_tokens", False):
        reasons.append("same_tokens")
    if g.get("self_kl_per_token", 1.0) > (1e-6 if meta.get("device") == "cuda" else 0.0):
        reasons.append(f"self_kl={g.get('self_kl_per_token')}")
    nll = g.get("nll_against_hf", {})
    if not nll or max(abs(v) for v in nll.values()) > 0.005:
        reasons.append("nll_against_hf")
    if abs(g.get("numpy_kl_window0_relative", 1.0)) > 1e-6:
        reasons.append("numpy_kl_window0_relative")
    if not g.get("bpw_in_range", False):
        reasons.append(f"bpw={g.get('bpw')}")
    if not all(g.get("kl_above_self_100x", {}).values()):
        reasons.append("kl_above_self_100x")
    return ", ".join(reasons) if reasons else "gates.pass=false"


def _pair_stats(s_a: dict, s_b: dict, la: str, lb: str, weights: np.ndarray, ma: str, mb: str):
    kl = lambda s, l, w: (w @ s[l][0]) / (w @ s[l][1])
    delta = {}
    clipped_point = []
    clipped_boot = []
    for name, s in ((ma, s_a), (mb, s_b)):
        delta[name] = {}
        e_kl = kl(s, "eng", weights)
        for l in LANGS:
            if l == "eng":
                continue
            raw = 0.5 * np.log2(kl(s, l, weights) / e_kl)
            if raw[0] <= -1.0 or raw[0] >= 2.0:
                clipped_point.append(f"{name}:{l}")
            if bool(((raw[1:] <= -1.0) | (raw[1:] >= 2.0)).any()):
                clipped_boot.append(f"{name}:{l}")
            delta[name][l] = BG.half_log(kl(s, l, weights), e_kl)
    d = {l: delta[mb][l] - delta[ma][l] for l in LANGS if l != "eng"}
    u, v = d[la], -d[lb]
    mean = (u + v) / 2.0
    untaught = [l for l in LANGS if l not in ("eng", la, lb)]
    placebo_pairs = {
        f"{x}-{y}": float(abs(d[x][0] - d[y][0]) / 2.0)
        for i, x in enumerate(untaught)
        for y in untaught[i + 1 :]
    }
    anchor_free = {
        la: _ci(0.5 * np.log2(kl(s_b, la, weights) / kl(s_a, la, weights))),
        lb: _ci(0.5 * np.log2(kl(s_a, lb, weights) / kl(s_b, lb, weights))),
    }
    return dict(
        first=_ci(u),
        second=_ci(v),
        mean=_ci(mean),
        verdict=_sibling_verdict(u, v, mean),
        any_clipped=bool(clipped_point or clipped_boot),
        clipped_point=clipped_point,
        clipped_boot=clipped_boot,
        untaught_signed={l: float(d[l][0]) for l in untaught},
        placebo_pairs=placebo_pairs,
        placebo_max=max(placebo_pairs.values()),
        anchor_free=anchor_free,
    )


def analyze(root: pathlib.Path, dev: str = "cuda", out_json: pathlib.Path | None = None, out_stream=None) -> dict:
    stream = sys.stdout if out_stream is None else out_stream
    present = {}
    missing = []
    for m in ALL_MODELS:
        mp = root / f"{m}.{dev}" / "meta.json"
        if mp.is_file():
            present[m] = json.loads(mp.read_text(encoding="utf-8"))
        else:
            missing.append(m)

    if missing:
        msg = dict(status="waiting", present_count=len(present), expected_count=len(ALL_MODELS), missing=missing)
        print(f"WAITING: only {len(present)}/{len(ALL_MODELS)} models present (missing: {', '.join(missing)}); no numbers opened", file=stream)
        return msg

    C = BG.windows()  # Exact D-A7 NTREX window draws: SECOND draw from default_rng(0).
    results = dict(status="opened", device=dev, format=MAIN_FORMAT, pairs={})
    for tag, ma, mb, la, lb, allowed_gpus in PAIRS:
        meta_a, meta_b = present[ma], present[mb]
        fail_parts = []
        if not meta_a.get("gates", {}).get("pass", False):
            fail_parts.append(f"{ma}: {_failed_reason(meta_a)}")
        if not meta_b.get("gates", {}).get("pass", False):
            fail_parts.append(f"{mb}: {_failed_reason(meta_b)}")
        if dev == "cuda":
            ga, gb = str(meta_a.get("gpus")), str(meta_b.get("gpus"))
            if ga != gb:
                fail_parts.append(f"gpu_mismatch: {ma}={ga} vs {mb}={gb}")
            elif ga not in allowed_gpus:
                fail_parts.append(f"unexpected_gpus: {ga} (allowed {','.join(allowed_gpus)})")
            na, nb = meta_a.get("gpu_names"), meta_b.get("gpu_names")
            if na and nb and na != nb:
                fail_parts.append(f"gpu_model_mismatch: {ma}={na} vs {mb}={nb}")
        if fail_parts:
            reason = "; ".join(fail_parts)
            results["pairs"][tag] = dict(models=[ma, mb], langs=[la, lb], verdict="не виміряно", reason=reason)
            print(f"[{tag}] {ma} vs {mb}: не виміряно ({reason})", file=stream)
            continue

        s_a = _load_model_sums(root / f"{ma}.{dev}")
        s_b = _load_model_sums(root / f"{mb}.{dev}")
        st = _pair_stats(s_a, s_b, la, lb, C, ma, mb)
        st["models"] = [ma, mb]
        st["langs"] = [la, lb]
        st["bpw"] = {ma: meta_a["formats"][MAIN_FORMAT]["bits_per_weight"], mb: meta_b["formats"][MAIN_FORMAT]["bits_per_weight"]}
        if tag == "7b":
            # Polish NBSP control: windows 0..22 contain 626 NBSP in NTREX Polish; describe windows 23..31 separately.
            idx = np.arange(23, 32)
            s_a_sub = {l: arr[:, idx] for l, arr in s_a.items()}
            s_b_sub = {l: arr[:, idx] for l, arr in s_b.items()}
            rng_sub = np.random.default_rng(0)
            n_sub = len(idx)
            w_sub = np.vstack([np.ones(n_sub), rng_sub.multinomial(n_sub, np.ones(n_sub) / n_sub, 10000).astype(float)])
            sub = _pair_stats(s_a_sub, s_b_sub, la, lb, w_sub, ma, mb)
            st["windows_23_31_description_no_verdict"] = dict(
                first=sub["first"], second=sub["second"], mean=sub["mean"], any_clipped=sub["any_clipped"]
            )
        results["pairs"][tag] = st
        clip_note = f" CLIPPED(point={st['clipped_point']}, boot={st['clipped_boot']})" if st["any_clipped"] else " clipped=none"
        print(
            f"[{tag}] {ma} ({la}) vs {mb} ({lb}): {st['verdict']} | "
            f"{la} {st['first']['point']:+.3f} [{st['first']['lo']:+.3f}, {st['first']['hi']:+.3f}] | "
            f"{lb} {st['second']['point']:+.3f} [{st['second']['lo']:+.3f}, {st['second']['hi']:+.3f}] | "
            f"mean {st['mean']['point']:+.3f} [{st['mean']['lo']:+.3f}, {st['mean']['hi']:+.3f}] | "
            f"placebo_max={st['placebo_max']:.3f}{clip_note}",
            file=stream,
        )
        if tag == "7b":
            w23 = st["windows_23_31_description_no_verdict"]
            print(
                f"  [7b windows 23..31, description only] {la} {w23['first']['point']:+.3f} | "
                f"{lb} {w23['second']['point']:+.3f} | mean {w23['mean']['point']:+.3f} [{w23['mean']['lo']:+.3f}, {w23['mean']['hi']:+.3f}]",
                file=stream,
            )

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return results


def _write_synth_model(root: pathlib.Path, model: str, gpus: str, effect: float, taught: str, gate_pass: bool = True, extreme_lang: str | None = None, rng=None, gpu_names: list[str] | None = None):
    d = root / f"{model}.cuda"
    d.mkdir(parents=True, exist_ok=True)
    for lang in LANGS:
        # Base KL per token ~0.02; apply target effect (in half-log2 bits, so factor 4**delta)
        delta = -effect if lang == taught else (0.0 if lang == "eng" else 0.0)
        if lang == extreme_lang:
            delta = 2.5
        base_rate = 0.02 * (4.0 ** delta)
        with open(d / f"ntrexgguf_{lang}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["scheme", "window", "n", "kl_sum", "nfp", "nq", "top1"])
            for i in range(32):
                n = 250
                noise = float(rng.lognormal(0.0, 0.05))
                w.writerow([MAIN_FORMAT, i, n, f"{n * base_rate * noise:.12g}", "500.0", "505.0", "120"])
    meta = dict(
        model=model,
        device="cuda",
        gpus=gpus,
        formats={MAIN_FORMAT: dict(bits_per_weight=4.85, types={"Q4_K": 100}, tied=False)},
        gates=dict(
            pass_=None,
            finite=True,
            same_tokens=gate_pass,
            self_kl_per_token=1e-8,
            nll_against_hf={l: 0.001 for l in LANGS},
            numpy_kl_window0_relative=1e-8,
            bpw_in_range=True,
            bpw=4.85,
            kl_above_self_100x={l: True for l in LANGS},
        ),
    )
    if gpu_names is not None:
        meta["gpu_names"] = gpu_names
    meta["gates"]["pass"] = gate_pass
    del meta["gates"]["pass_"]
    (d / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


def selftest() -> int:
    rng = np.random.default_rng(123)
    with tempfile.TemporaryDirectory(prefix="da12_selftest_") as td:
        root = pathlib.Path(td)

        # Case A: synthetic effect 0.4 on all 3 pairs -> all "повторено", no clip
        da = root / "case_a"
        for _, ma, mb, la, lb, allowed_gpus in PAIRS:
            gpus = allowed_gpus[-1]
            _write_synth_model(da, ma, gpus, 0.4, la, True, rng=rng)
            _write_synth_model(da, mb, gpus, 0.4, lb, True, rng=rng)
        buf_a = io.StringIO()
        ra = analyze(da, "cuda", out_stream=buf_a)
        for tag, *_ in PAIRS:
            assert ra["pairs"][tag]["verdict"] == "повторено", (tag, ra["pairs"][tag])
            assert not ra["pairs"][tag]["any_clipped"], ra["pairs"][tag]
        assert "windows_23_31_description_no_verdict" in ra["pairs"]["7b"]

        # Case B: synthetic effect 0.0 on all 3 pairs -> all "не повторено"
        db = root / "case_b"
        for _, ma, mb, la, lb, allowed_gpus in PAIRS:
            gpus = allowed_gpus[-1]
            _write_synth_model(db, ma, gpus, 0.0, la, True, rng=rng)
            _write_synth_model(db, mb, gpus, 0.0, lb, True, rng=rng)
        buf_b = io.StringIO()
        rb = analyze(db, "cuda", out_stream=buf_b)
        for tag, *_ in PAIRS:
            assert rb["pairs"][tag]["verdict"] == "не повторено", (tag, rb["pairs"][tag])

        # Case C: failed gate on 9B model -> 9B "не виміряно" and ZERO numeric values printed for 9B
        dc = root / "case_c"
        for tag, ma, mb, la, lb, allowed_gpus in PAIRS:
            gpus = allowed_gpus[-1]
            _write_synth_model(dc, ma, gpus, 0.4, la, gate_pass=(tag != "9b"), rng=rng)
            _write_synth_model(dc, mb, gpus, 0.4, lb, gate_pass=True, rng=rng)
        buf_c = io.StringIO()
        rc = analyze(dc, "cuda", out_stream=buf_c)
        assert rc["pairs"]["9b"]["verdict"] == "не виміряно"
        assert "mean" not in rc["pairs"]["9b"]
        line_9b = next(ln for ln in buf_c.getvalue().splitlines() if ln.startswith("[9b]"))
        assert "не виміряно" in line_9b and "same_tokens" in line_9b
        assert "mean" not in line_9b and "placebo_max" not in line_9b, line_9b
        assert rc["pairs"]["4b"]["verdict"] == "повторено"
        assert rc["pairs"]["7b"]["verdict"] == "повторено"

        # Case D: only 5 of 6 models present -> no numbers opened at all
        dd = root / "case_d"
        for _, ma, mb, la, lb, allowed_gpus in PAIRS:
            gpus = allowed_gpus[-1]
            _write_synth_model(dd, ma, gpus, 0.4, la, True, rng=rng)
            if mb != "leolm-7b":
                _write_synth_model(dd, mb, gpus, 0.4, lb, True, rng=rng)
        buf_d = io.StringIO()
        rd = analyze(dd, "cuda", out_stream=buf_d)
        assert rd["status"] == "waiting" and rd["present_count"] == 5
        assert "WAITING:" in buf_d.getvalue() and "pairs" not in rd

        # Case E: extreme ratio triggers clip boundary flag
        de = root / "case_e"
        for tag, ma, mb, la, lb, allowed_gpus in PAIRS:
            gpus = allowed_gpus[-1]
            _write_synth_model(de, ma, gpus, 0.4, la, True, rng=rng)
            _write_synth_model(de, mb, gpus, 0.4, lb, True, extreme_lang=("tur" if tag == "4b" else None), rng=rng)
        re_res = analyze(de, "cuda", out_stream=io.StringIO())
        assert re_res["pairs"]["4b"]["any_clipped"], re_res["pairs"]["4b"]

        # Case F: gguf_kl.compute_gates single-format Q4_K_M gates (bpw and kl >= 100*self)
        s_ok = {l: {"self": {0: dict(n=100, kl_sum=1e-7, nfp=100.0, nq=100.0, top1=50)}, "Q4_K_M": {0: dict(n=100, kl_sum=1.0, nfp=100.0, nq=101.0, top1=49)}} for l in LANGS}
        ref_n = {(l, 0): 100 for l in LANGS}
        ref = {(l, 0): 100.0 for l in LANGS}
        g_ok = GK.compute_gates(s_ok, list(LANGS), ("Q4_K_M",), {"Q4_K_M": {"bits_per_weight": 4.85}}, ref_n, ref, 1e-8, cuda=True)
        assert g_ok["pass"] and g_ok["bpw_in_range"] and all(g_ok["kl_above_self_100x"].values()), g_ok
        g_bpw = GK.compute_gates(s_ok, list(LANGS), ("Q4_K_M",), {"Q4_K_M": {"bits_per_weight": 3.9}}, ref_n, ref, 1e-8, cuda=True)
        assert not g_bpw["pass"] and not g_bpw["bpw_in_range"], g_bpw
        s_low = {l: {"self": {0: dict(n=100, kl_sum=1e-5, nfp=100.0, nq=100.0, top1=50)}, "Q4_K_M": {0: dict(n=100, kl_sum=5e-4, nfp=100.0, nq=100.0, top1=50)}} for l in LANGS}
        g_low = GK.compute_gates(s_low, list(LANGS), ("Q4_K_M",), {"Q4_K_M": {"bits_per_weight": 4.85}}, ref_n, ref, 1e-8, cuda=True)
        assert not g_low["pass"] and not any(g_low["kl_above_self_100x"].values()), g_low

        # Case G: explicit failure meta.json written when a model crashes before reaching gates (core note 14:27)
        dg = root / "case_g"
        for tag, ma, mb, la, lb, allowed_gpus in PAIRS:
            gpus = allowed_gpus[-1]
            _write_synth_model(dg, ma, gpus, 0.4, la, True, rng=rng)
            if mb == "bggpt-9b":
                d_fail = dg / f"{mb}.cuda"
                d_fail.mkdir(parents=True, exist_ok=True)
                (d_fail / "meta.json").write_text(json.dumps(dict(
                    model=mb, device="cuda", gpus=gpus, failed_before_meta=True, attempts=2,
                    gates={"pass": False, "failure_reason": "crashed before meta.json (exit=137) after 2 attempts"},
                )), encoding="utf-8")
            else:
                _write_synth_model(dg, mb, gpus, 0.4, lb, True, rng=rng)
        buf_g = io.StringIO()
        rg = analyze(dg, "cuda", out_stream=buf_g)
        assert rg["status"] == "opened"
        assert rg["pairs"]["9b"]["verdict"] == "не виміряно" and "exit=137" in rg["pairs"]["9b"]["reason"]
        assert "mean" not in rg["pairs"]["9b"]
        assert rg["pairs"]["4b"]["verdict"] == "повторено" and rg["pairs"]["7b"]["verdict"] == "повторено"

        # Case H: single-GPU Colab runs ("0") allowed when matching, mismatched gpus or gpu_names rejected
        dh_ok = root / "case_h_ok"
        names_by_tag = {
            "4b": ["NVIDIA L4"],
            "7b": ["NVIDIA L4"],
            "9b": ["NVIDIA A100-SXM4-40GB"],
        }
        for tag, ma, mb, la, lb, _ in PAIRS:
            _write_synth_model(dh_ok, ma, "0", 0.4, la, True, rng=rng, gpu_names=names_by_tag[tag])
            _write_synth_model(dh_ok, mb, "0", 0.4, lb, True, rng=rng, gpu_names=names_by_tag[tag])
        rh_ok = analyze(dh_ok, "cuda", out_stream=io.StringIO())
        for tag, *_ in PAIRS:
            assert rh_ok["pairs"][tag]["verdict"] == "повторено", (tag, rh_ok["pairs"][tag])

        dh_mismatch = root / "case_h_mismatch"
        for tag, ma, mb, la, lb, _ in PAIRS:
            ga, gb = ("0", "0,1") if tag == "9b" else ("0", "0")
            na = ["NVIDIA L4"]
            nb = ["NVIDIA A100-SXM4-40GB"] if tag == "7b" else ["NVIDIA L4"]
            _write_synth_model(dh_mismatch, ma, ga, 0.4, la, True, rng=rng, gpu_names=na)
            _write_synth_model(dh_mismatch, mb, gb, 0.4, lb, True, rng=rng, gpu_names=nb)
        buf_hm = io.StringIO()
        rh_m = analyze(dh_mismatch, "cuda", out_stream=buf_hm)
        assert rh_m["pairs"]["4b"]["verdict"] == "повторено"
        assert rh_m["pairs"]["9b"]["verdict"] == "не виміряно" and "gpu_mismatch" in rh_m["pairs"]["9b"]["reason"]
        assert "mean" not in rh_m["pairs"]["9b"]
        line_h9 = next(ln for ln in buf_hm.getvalue().splitlines() if ln.startswith("[9b]"))
        assert "mean" not in line_h9 and "placebo_max" not in line_h9, line_h9
        assert rh_m["pairs"]["7b"]["verdict"] == "не виміряно" and "gpu_model_mismatch" in rh_m["pairs"]["7b"]["reason"]
        assert "mean" not in rh_m["pairs"]["7b"]
        line_h7 = next(ln for ln in buf_hm.getvalue().splitlines() if ln.startswith("[7b]"))
        assert "mean" not in line_h7 and "placebo_max" not in line_h7, line_h7

    print("PASS: bits_da12 selftest (8/8 cases ok: effect=0.4 REPEATED, effect=0.0 NOT REPEATED, failed gate suppressed, 5/6 held back, clip flagged, Q4_K_M gates, crash meta.json, single-GPU Colab & GPU-match checks)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("args", nargs="+")
    ap.add_argument("--out", type=pathlib.Path)
    a = ap.parse_args()
    if a.args[0] == "selftest":
        return selftest()
    root = pathlib.Path(a.args[0])
    dev = a.args[1] if len(a.args) > 1 else "cuda"
    res = analyze(root, dev, out_json=a.out)
    return 0 if res.get("status") in ("opened", "waiting") else 1


if __name__ == "__main__":
    raise SystemExit(main())
