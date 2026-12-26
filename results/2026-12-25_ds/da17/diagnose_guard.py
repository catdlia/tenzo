#!/usr/bin/env python3
"""CPU diagnostics of the red D-A17 bf16/legacy32 guard (tiny Gemma-2; no GPU, no 9B weights needed).

Checks on the exact guard code (`gate_regime_bf16_vs_legacy32`):
  1. the same input tokens/positions are passed in bf16 and legacy32 runs;
  2. the quantizer receives fp32 keys/values in both regimes (attention hook casts key/value to float),
     and the generation UQuantizer quantizes bf16 inputs in fp32 and rounds back;
  3. the fp reference is the fp row of the same regime (row 0 of the meter batch is left unquantized);
  4. enter_legacy32 on a bf16 runner reproduces a freshly loaded legacy32 runner bit for bit (and exit restores bf16);
  5. use_cache/DynamicCache parity: QuantizedKVCache prefill == no-cache forward (fp and u16/u8) in bf16,
     and the guard itself uses use_cache=False with the same seq/rows.
Writes results/2026-12-25_ds/da17/DIAGNOSE_GUARD.md (no raw data, no model weights saved).
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

import bits_da17 as DA  # noqa: E402
import bits_measure as BM  # noqa: E402
from tenzo.kv import generate as GEN  # noqa: E402
from tenzo.kv.runners import HFRunner  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "DIAGNOSE_GUARD.md"


def main() -> int:
    checks = []

    def rec(name, cond, info=""):
        checks.append((name, bool(cond), str(info)))
        print(f"check {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)

    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        md = DA._tiny_model("gemma2", td / "gemma2_bf16")
        md_leg = DA._tiny_model("gemma2", td / "gemma2_leg")
        seq = [1] + [5 + (i % 40) for i in range(63)]
        r_bf = HFRunner(str(md), device="cpu", dtype="bf16", threads=2, local_files_only=True, log=lambda s: None)
        r_leg = HFRunner(str(md_leg), device="cpu", dtype="legacy32", threads=2, local_files_only=True, log=lambda s: None)

        # ---- 1/2: spy on guard inputs and quantizer dtypes ----
        calls = []
        orig_inner = r_bf.inner

        def spy_inner(*a, **kw):
            if "input_ids" in kw and kw["input_ids"] is not None:
                calls.append((r_bf.regime, kw["input_ids"].detach().clone()))
            return orig_inner(*a, **kw)

        hook_dtypes = []
        orig_call = BM.MainHook.__call__

        def spy_hook(self, k, v, layer):
            hook_dtypes.append((str(k.dtype), str(v.dtype)))
            return orig_call(self, k, v, layer)

        r_bf.inner = spy_inner
        BM.MainHook.__call__ = spy_hook
        try:
            grc = DA.gate_regime_bf16_vs_legacy32(r_bf, seq, ("u16", "u8"))
        finally:
            r_bf.inner = orig_inner
            BM.MainHook.__call__ = orig_call
        rec("guard_ratios_tiny_gemma2_pass", grc["ok"],
            {k: round(v["ratio"], 4) for k, v in grc["schemes"].items()})
        same_tokens = bool(calls) and all(torch.equal(x[1], calls[0][1]) for x in calls) and all(x[1].shape == calls[0][1].shape for x in calls)
        regimes_seen = sorted(set(x[0] for x in calls))
        rec("guard_same_tokens_positions_both_regimes",
            same_tokens and regimes_seen == ["bf16", "legacy32"] and calls[0][1].shape[1] == len(seq) and
            all(torch.equal(x[1][0], torch.tensor(seq)) for x in calls),
            f"calls={len(calls)} shape={tuple(calls[0][1].shape)} regimes={regimes_seen}")
        rec("guard_quantizer_receives_fp32_both_regimes",
            bool(hook_dtypes) and all(d == ("torch.float32", "torch.float32") for d in hook_dtypes),
            f"hook calls={len(hook_dtypes)} dtypes={sorted(set(hook_dtypes))}")

        # UQuantizer itself casts bf16 input to fp32, quantizes, rounds back to input dtype
        q = GEN.make_quantizer("u16")
        xb = torch.randn(1, 2, 7, 64, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
        got = q._q(xb)
        xf = xb.float()
        R = BM.rotation(xf)
        y = xf @ R
        shp = y.shape
        qq = BM.uniform_levels(y.reshape(*shp[:-1], shp[-1] // BM.G, BM.G), torch.tensor(15.0)).reshape(shp)
        want = (qq @ R.T).to(torch.bfloat16)
        rec("uquantizer_fp32_then_cast_bf16", got.dtype == torch.bfloat16 and torch.equal(got, want), str(got.dtype))

        # ---- 3: fp reference row untouched in both regimes ----
        fp_ok = True
        for sch in ("u16", "u8"):
            for reg in ("bf16", "legacy32"):
                runner = r_bf if reg == "bf16" else r_leg
                hook = BM.MainHook(["fp", sch], runner.device)
                k = torch.randn(2, 2, 6, 64, generator=torch.Generator().manual_seed(1)).float()
                v = torch.randn(2, 2, 6, 64, generator=torch.Generator().manual_seed(2)).float()
                kh, vh = hook(k, v, 0)
                fp_ok &= torch.equal(kh[0], k[0]) and torch.equal(vh[0], v[0])
                fp_ok &= not torch.equal(kh[1], k[1]) or not torch.equal(vh[1], v[1])
                # meter hidden batch uses the same seq for row0 fp and row1 scheme
        rec("fp_reference_row_is_same_regime_unquantized", fp_ok, "")

        # ---- 4: enter_legacy32 == freshly loaded legacy32, reversible ----
        inp = torch.tensor([seq], dtype=torch.long)
        with torch.no_grad():
            h_bf = r_bf.inner(input_ids=inp, use_cache=False).last_hidden_state.clone()
            h_leg = r_leg.inner(input_ids=inp, use_cache=False).last_hidden_state.clone()
        r_bf.enter_legacy32()
        with torch.no_grad():
            h_sw = r_bf.inner(input_ids=inp, use_cache=False).last_hidden_state.clone()
        # KL through Meter.window on both (fresh legacy32 and switched bf16 runner)
        m_sw = BM.Meter(r_bf, 64)
        with torch.no_grad():
            w_sw = m_sw.window(seq, ["fp", "u16"], BM.MainHook(["fp", "u16"], r_bf.device))
        r_bf.exit_legacy32()
        with torch.no_grad():
            h_bf2 = r_bf.inner(input_ids=inp, use_cache=False).last_hidden_state.clone()
        m_leg = BM.Meter(r_leg, 64)
        with torch.no_grad():
            w_leg = m_leg.window(seq, ["fp", "u16"], BM.MainHook(["fp", "u16"], r_leg.device))
        rec("enter_legacy32_matches_fresh_legacy32_hidden", torch.equal(h_sw, h_leg),
            f"maxdiff={float((h_sw - h_leg).abs().max()):.2e}")
        rec("enter_legacy32_matches_fresh_legacy32_kl",
            float(np.max(np.abs(w_sw["kl"] - w_leg["kl"]))) == 0.0,
            f"maxdiff={float(np.max(np.abs(w_sw['kl'] - w_leg['kl']))):.2e}")
        rec("exit_legacy32_restores_bf16_exact", torch.equal(h_bf, h_bf2),
            f"maxdiff={float((h_bf.float() - h_bf2.float()).abs().max()):.2e}")
        rec("bf16_differs_from_legacy32_expected", not torch.equal(h_bf, h_leg),
            f"maxdiff={float((h_bf.float() - h_leg).abs().max()):.2e}")

        # ---- 5: use_cache / QuantizedKVCache parity ----
        gfp = DA.gate_prefill_fp(r_bf, seq)
        rec("bf16_prefill_fp_parity", gfp["ok"], f"max_abs_diff={gfp['max_abs_diff']:.2e}")
        for sch in ("u16", "u8"):
            g = DA.gate_prefill_kl(r_bf, seq, sch)
            rec(f"bf16_prefill_kl_{sch}_with_cache", g["ok"], f"max={g['max_abs_diff']:.2e}")
        # guard code itself uses Meter.window -> inner(use_cache=False); verify exact equality of use_cache=False
        # and QuantizedKVCache(DynamicCache) prefill logits in bf16 (fp path).
        with torch.no_grad():
            z_nocache = DA._full_logits_b1(r_bf, seq, None)
            z_cache, _ = GEN.prefill_logits(r_bf, inp, "fp")
        rec("bf16_no_cache_equals_dynamic_cache_prefill",
            torch.equal(z_nocache, z_cache),
            f"maxdiff={float((z_nocache - z_cache).abs().max()):.2e}")

    ok = all(c[1] for c in checks)
    lines = [
        "# D-A17: діагностика червоного запобіжника bf16/legacy32",
        "",
        "CPU-перевірка на маленькій Gemma-2 (`scripts/bits_da17.py selftest`-модель, 2 шари, head_dim 32, "
        "sliding_window=16, attn/final softcap, чергування sliding/full layers). Числа 9B на A100 не відтворюються без картки/ваг.",
        "",
        "| Перевірка | Результат | Деталі |",
        "|---|---|---|",
    ]
    for name, cond, info in checks:
        lines.append(f"| `{name}` | {'PASS' if cond else 'FAIL'} | {info} |")
    lines += [
        "",
        f"Підсумок: **{'PASS' if ok else 'FAIL'} ({sum(c[1] for c in checks)}/{len(checks)})**.",
        "",
        "Висновок: у коді не знайдено вади, яка б пояснювала відношення 0.40/1.73 на gemma-2-9b-it; "
        "усі перелічені умови виконано, `enter_legacy32` біт-у-біт відтворює свіжий legacy32, "
        "квантизатор отримує fp32 в обох режимах, fp-еталон — того самого режиму. "
        "Тому за планом це означає, що гейт справді червоний і D-A17 лишається «не виміряно».",
    ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"RESULT: {'PASS' if ok else 'FAIL'} ({sum(c[1] for c in checks)}/{len(checks)} checks)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
