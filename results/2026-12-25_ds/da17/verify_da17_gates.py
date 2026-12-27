#!/usr/bin/env python3
"""Blind gate verifier for D-A17 (siblings on translation, FLORES-200 chrF++).

Usage:
  python3 verify_da17_gates.py --root DIR --pair {7b,9b,4b,llama2} [--split devtest]
                               --flores-dir DIR [--power PATH]
  python3 verify_da17_gates.py --probe-root DIR --pair {7b,9b,4b,llama2} --flores-dir DIR
  python3 verify_da17_gates.py selftest   (or --selftest)

Main mode checks `root/<split>/<model>/<scheme>/<lang>/{outputs.jsonl,meta.json}` for both models of the pair,
both pair languages and schemes fp/u16/u8. Probe mode checks `probe_root/dev/<probe_model>/<scheme>/<lang>/...`
for the pair's probe model and both probe languages.
Gates (no KL/did/ratio/chrF numbers are printed): cells, rows (count, n=1012 devtest / 992 dev, contiguous
indices), outcomes (<2% truncated, <1% empty, <1% refusal/wrong-script for instruct models), chrf_fp (>=20),
gates (recorded fp_prefill/fp_parity/batch_repro/prefill_kl_u16/no_double_quant_u16/prefill_kl_u8/
no_double_quant_u8, plus regime_check for bf16/bf16_kv32; prefill reference_batch==1), regime (same valid regime),
hardware (same GPU/torch/transformers and GPU name), hashes (same sentence_set_sha256 per language),
refs (row index and ref_sha256 against FLORES-200), optional power (--power: power.json has u8 pass_ true,
both u16/u8 entries). Prints PASS/FAIL, REASONS, exit 0/1. Never opens any real D-A17 data unless pointed
at it; selftest uses synthetic dirs only.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import pathlib
import sys
import tarfile
import tempfile

PAIRS = {
    "7b": dict(models={"bielik-7b": "pol", "leolm-7b": "deu"}, probe_model="mistral-7b",
               probe_langs=("deu", "pol"), pair_langs=("pol", "deu")),
    "9b": dict(models={"mamaylm-9b": "ukr", "bggpt-9b": "bul"}, probe_model="gemma-2-9b-it",
               probe_langs=("ukr", "bul"), pair_langs=("ukr", "bul")),
    "4b": dict(models={"mamaylm-4b": "ukr", "bggpt-4b": "bul"}, probe_model="gemma-3-4b-pt",
               probe_langs=("ukr", "bul"), pair_langs=("ukr", "bul")),
    "llama2": dict(models={"qra-7b": "pol", "leolm-llama2-7b": "deu"}, probe_model="llama-2-7b",
                   probe_langs=("pol", "deu"), pair_langs=("pol", "deu")),
}
INSTRUCT = {"mamaylm-9b", "bggpt-9b", "mamaylm-4b", "bggpt-4b", "gemma-2-9b-it"}
LANG_CODES = dict(eng="eng_Latn", ukr="ukr_Cyrl", bul="bul_Cyrl", pol="pol_Latn", deu="deu_Latn")
SCHEMES = ("fp", "u16", "u8")
REQUIRED_GATES = ("fp_prefill", "fp_parity", "batch_repro", "prefill_kl_u16",
                  "no_double_quant_u16", "prefill_kl_u8", "no_double_quant_u8")
PREFILL_GATES = ("fp_prefill", "prefill_kl_u16", "prefill_kl_u8")
BASE_GATES = ("cells", "rows", "outcomes", "chrf_fp", "gates", "regime", "hardware", "hashes", "refs")


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_flores_lines(flores_dir: pathlib.Path, split: str, lang: str) -> list[str]:
    code = LANG_CODES[lang]
    p = flores_dir / f"{code}.{split}"
    if p.exists():
        return p.read_text(encoding="utf-8").splitlines()
    tgz = flores_dir / "flores200_dataset.tar.gz"
    if tgz.exists():
        with tarfile.open(tgz) as tf:
            members = [m for m in tf.getmembers()
                       if m.name.endswith(f"/{split}/{code}.{split}") or m.name.endswith(f"/{code}.{split}")]
            if members:
                return tf.extractfile(members[0]).read().decode("utf-8").splitlines()
    raise FileNotFoundError(f"missing FLORES {code}.{split} in {flores_dir}")


def load_cell(d: pathlib.Path):
    rows = []
    with open(d / "outputs.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return rows, meta


def verify_gates(pair: str, *, root: str | None = None, probe_root: str | None = None,
                 split: str = "devtest", flores_dir: str | None = None,
                 power_path: str | None = None, out=None) -> int:
    out = out if out is not None else sys.stdout
    gates = list(BASE_GATES) + (["power"] if power_path is not None else [])
    reasons: dict[str, list[str]] = {g: [] for g in gates}
    if pair not in PAIRS:
        reasons["cells"].append("unknown pair")
        _print(out, gates, reasons)
        return 1
    if (root is None) == (probe_root is None):
        reasons["cells"].append("give exactly one of --root (main) or --probe-root")
        _print(out, gates, reasons)
        return 1
    if flores_dir is None:
        reasons["refs"].append("--flores-dir is required for the FLORES ref hash gate")
    spec = PAIRS[pair]
    probe_mode = probe_root is not None
    if probe_mode:
        root_path = pathlib.Path(probe_root)
        split = "dev"
        models = [spec["probe_model"]]
        langs = list(spec["probe_langs"])
        n_expected = 992
        idx_start = 5
    else:
        root_path = pathlib.Path(root)
        models = list(spec["models"])
        langs = list(spec["pair_langs"])
        n_expected = 992 if split == "dev" else 1012
        idx_start = 5 if split == "dev" else 0

    # load all expected cells
    cells: dict[tuple[str, str, str], tuple[list, dict]] = {}
    for model in models:
        for sch in SCHEMES:
            for lang in langs:
                d = root_path / split / model / sch / lang
                try:
                    rows, meta = load_cell(d)
                except Exception as e:
                    reasons["cells"].append(f"cannot read cell {model}/{sch}/{lang}")
                    continue
                cells[model, sch, lang] = (rows, meta)
                if meta.get("model") != model:
                    reasons["cells"].append(f"meta.model mismatch in {model}/{sch}/{lang}")
                if meta.get("scheme") != sch:
                    reasons["cells"].append(f"meta.scheme mismatch in {model}/{sch}/{lang}")
                if meta.get("lang") != lang:
                    reasons["cells"].append(f"meta.lang mismatch in {model}/{sch}/{lang}")
                if meta.get("split") != split:
                    reasons["cells"].append(f"meta.split mismatch in {model}/{sch}/{lang}")

    # per-cell checks
    for key, (rows, meta) in cells.items():
        model, sch, lang = key
        n = len(rows)
        if meta.get("n_sentences") != n or n <= 0:
            reasons["rows"].append(f"{model}/{sch}/{lang}: n_sentences does not match rows")
        if n != n_expected:
            reasons["rows"].append(f"{model}/{sch}/{lang}: unexpected sentence count")
        try:
            idx = [int(r["index"]) for r in rows]
            if idx != list(range(idx_start, idx_start + n)):
                reasons["rows"].append(f"{model}/{sch}/{lang}: indices are not contiguous")
        except Exception:
            reasons["rows"].append(f"{model}/{sch}/{lang}: missing/invalid row index")
        try:
            tr = sum(bool(r.get("truncated")) for r in rows) / max(n, 1)
            em = sum(bool(r.get("empty")) for r in rows) / max(n, 1)
            if tr >= 0.02:
                reasons["outcomes"].append(f"{model}/{sch}/{lang}: truncated fraction >= 2%")
            if em >= 0.01:
                reasons["outcomes"].append(f"{model}/{sch}/{lang}: empty fraction >= 1%")
            if model in INSTRUCT:
                bad = sum(bool(r.get("refusal")) or bool(r.get("wrong_script")) for r in rows) / max(n, 1)
                if bad >= 0.01:
                    reasons["outcomes"].append(f"{model}/{sch}/{lang}: refusal/wrong-script fraction >= 1%")
        except Exception:
            reasons["outcomes"].append(f"{model}/{sch}/{lang}: invalid outcome flags")
        if sch == "fp":
            try:
                cf = float(meta.get("chrf_fp"))
                if not math.isfinite(cf) or cf < 20.0:
                    reasons["chrf_fp"].append(f"{model}/{lang}: chrf_fp below 20 or not finite")
            except Exception:
                reasons["chrf_fp"].append(f"{model}/{lang}: chrf_fp missing/not numeric")

        # recorded run gates
        gmeta = meta.get("gates")
        if not isinstance(gmeta, dict):
            reasons["gates"].append(f"{model}/{sch}/{lang}: missing gates in meta")
        else:
            reg = meta.get("regime")
            req = list(REQUIRED_GATES) + (["regime_check"] if reg in ("bf16", "bf16_kv32") else [])
            for k in req:
                g = gmeta.get(k)
                if not isinstance(g, dict) or g.get("ok") is not True:
                    reasons["gates"].append(f"{model}/{sch}/{lang}: gate {k} not passed")
            for k in PREFILL_GATES:
                g = gmeta.get(k)
                if isinstance(g, dict) and "reference_batch" in g and g.get("reference_batch") != 1:
                    reasons["gates"].append(f"{model}/{sch}/{lang}: gate {k} reference_batch != 1")
        if meta.get("sentence_set_sha256") in (None, ""):
            reasons["hashes"].append(f"{model}/{sch}/{lang}: missing sentence_set_sha256")

    # regime, hardware
    regimes = set()
    hwset = set()
    gpu_names = set()
    for key, (rows, meta) in cells.items():
        label = "/".join(key)
        reg = meta.get("regime")
        if reg not in ("bf16", "bf16_kv32", "legacy32", "fp32"):
            reasons["regime"].append(f"{label}: missing/invalid regime")
        else:
            regimes.add(reg)
        info = meta.get("runner_info") or meta.get("hardware")
        if not isinstance(info, dict):
            reasons["hardware"].append(f"{label}: missing runner_info/hardware")
            continue
        if not info.get("torch") or not info.get("transformers") or not (info.get("gpus") or info.get("device")):
            reasons["hardware"].append(f"{label}: incomplete hardware fields")
            continue
        gpu = tuple(info.get("gpus") or [info["device"]])
        hwset.add((gpu, info.get("torch"), info.get("transformers")))
        gpu_names.add(tuple([meta.get("gpu_name")]) if meta.get("gpu_name") else gpu)
    if len(regimes) > 1:
        reasons["regime"].append("different regimes across cells")
    if len(hwset) > 1:
        reasons["hardware"].append("different GPU/torch/transformers across cells")
    if len(gpu_names) > 1:
        reasons["hardware"].append("different GPU names across cells")

    # sentence hashes same for a language across models and schemes
    for lang in langs:
        hs = {meta.get("sentence_set_sha256") for (m, s, l), (_, meta) in cells.items() if l == lang and meta.get("sentence_set_sha256")}
        if len(hs) > 1:
            reasons["hashes"].append(f"different sentence_set_sha256 for {lang}")

    # refs against FLORES-200
    flines = {}
    if flores_dir is not None:
        for lang in langs:
            try:
                flines[lang] = load_flores_lines(pathlib.Path(flores_dir).expanduser(), split, lang)
            except Exception:
                reasons["refs"].append(f"cannot load FLORES lines for {lang}/{split}")
    if flines:
        for key, (rows, meta) in cells.items():
            model, sch, lang = key
            if lang not in flines:
                continue
            lines = flines[lang]
            for r in rows:
                try:
                    i = int(r["index"])
                    if not (0 <= i < len(lines)):
                        reasons["refs"].append(f"{model}/{sch}/{lang}: row index outside FLORES split")
                        break
                    if r.get("ref_sha256") != sha256_text(lines[i]):
                        reasons["refs"].append(f"{model}/{sch}/{lang}: ref_sha256 mismatch")
                        break
                except Exception:
                    reasons["refs"].append(f"{model}/{sch}/{lang}: missing ref_sha256/index")
                    break

    # optional power json (main run start criterion: 3-bit u8 power pass_; u16 may be false)
    if power_path is not None:
        try:
            pw = json.loads(pathlib.Path(power_path).read_text(encoding="utf-8"))
            if not isinstance(pw, dict) or not isinstance(pw.get("power"), dict):
                reasons["power"].append("power json missing power block")
            else:
                if "pair" in pw and pw.get("pair") != pair:
                    reasons["power"].append("power json pair differs")
                p = pw["power"]
                for s in ("u16", "u8"):
                    if not isinstance(p.get(s), dict) or not isinstance(p[s].get("pass_"), bool):
                        reasons["power"].append(f"power json missing {s} entry")
                if isinstance(p.get("u8"), dict) and p["u8"].get("pass_") is not True:
                    reasons["power"].append("power u8 below 0.8")
        except Exception:
            reasons["power"].append("cannot read power json")

    _print(out, gates, reasons)
    return 1 if any(reasons[g] for g in gates) else 0


def _print(out, gates, reasons: dict) -> None:
    failed = False
    for g in gates:
        st = "FAIL" if reasons[g] else "PASS"
        if st == "FAIL":
            failed = True
        print(f"{st} {g}", file=out)
    if failed:
        print("REASONS:", file=out)
        for g in gates:
            for r in reasons[g]:
                print(f"- {g}: {r}", file=out)
    print(f"RESULT: {'FAIL' if failed else 'PASS'}", file=out)


# ---------------------------------------------------------------- synthetic selftest
def _make_flores(dir_: pathlib.Path, splits=("dev", "devtest"), nlines=1100):
    dir_.mkdir(parents=True, exist_ok=True)
    for lang, code in LANG_CODES.items():
        for split in splits:
            lines = [f"{lang} {split} sentence {i}" for i in range(nlines)]
            (dir_ / f"{code}.{split}").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_cell(base: pathlib.Path, split: str, model: str, sch: str, lang: str, flores_dir: pathlib.Path,
                *, n: int, start: int, regime="bf16", gpu="NVIDIA A100-SXM4-40GB", torch_v="2.5.1",
                tf_v="4.49.0", chrf_fp=37.25, bad_gate=None, prefill_batch=1, hash_override=None,
                row_override=None, nll_ok=True, sentence_hash=None):
    d = base / split / model / sch / lang
    d.mkdir(parents=True, exist_ok=True)
    lines = load_flores_lines(flores_dir, split, lang)
    rows = []
    for j in range(n):
        idx = start + j
        row = dict(index=idx, src_sha256=sha256_text(f"src-{lang}-{idx}"),
                   ref_sha256=sha256_text(lines[idx]), prompt_sha256=sha256_text(f"prompt-{lang}-{idx}"),
                   hyp="a b c", raw_text="a b c", ids=[1, 2, 3], truncated=False, empty=False,
                   refusal=False, wrong_script=False, stop="newline")
        if row_override:
            row.update(row_override(j, idx))
        rows.append(row)
    (d / "outputs.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    gates = {k: dict(ok=True) for k in REQUIRED_GATES}
    for k in PREFILL_GATES:
        gates[k]["reference_batch"] = prefill_batch
    if regime in ("bf16", "bf16_kv32"):
        gates["regime_check"] = dict(ok=True)
    if bad_gate:
        gates[bad_gate] = dict(gates.get(bad_gate, {}), ok=False)
    meta = dict(experiment="D-A17", model=model, scheme=sch, lang=lang, split=split, regime=regime,
                device="cuda", max_new_tokens=256, prompt_examples=5, n_sentences=n,
                sentence_set_sha256=hash_override or sentence_hash or sha256_text(f"sent-{split}-{lang}"),
                flores_hashes={}, gates=gates, chrF_signature="chrF++ (test)",
                prompt_template="test", counts=dict(truncated=sum(r["truncated"] for r in rows),
                                                   empty=sum(r["empty"] for r in rows),
                                                   refusal=sum(r["refusal"] for r in rows),
                                                   wrong_script=sum(r["wrong_script"] for r in rows)),
                runner_info=dict(device="cuda", gpus=[gpu], torch=torch_v, transformers=tf_v),
                gpu_name=gpu, seconds=1.0)
    if sch == "fp":
        meta["chrf_fp"] = chrf_fp
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    return d


def _write_pair(base: pathlib.Path, split: str, pair: str, flores_dir: pathlib.Path, **kw):
    spec = PAIRS[pair]
    n = 992 if split == "dev" else 1012
    start = 5 if split == "dev" else 0
    for model in spec["models"]:
        for sch in SCHEMES:
            for lang in spec["pair_langs"]:
                _write_cell(base, split, model, sch, lang, flores_dir, n=n, start=start, **kw)


def _write_probe(base: pathlib.Path, pair: str, flores_dir: pathlib.Path, **kw):
    spec = PAIRS[pair]
    for sch in SCHEMES:
        for lang in spec["probe_langs"]:
            _write_cell(base, "dev", spec["probe_model"], sch, lang, flores_dir, n=992, start=5, **kw)


def selftest() -> int:
    checks = []

    def rec(name, cond, info=""):
        checks.append((name, bool(cond), info))
        print(f"selftest {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)

    def run(**kw):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = verify_gates(out=buf, **kw)
        return rc, buf.getvalue()

    with tempfile.TemporaryDirectory(prefix="da17_gates_") as td0:
        td = pathlib.Path(td0)
        fl = td / "flores"
        _make_flores(fl)

        main = td / "main7"
        _write_pair(main, "devtest", "7b", fl)
        rc, out = run(pair="7b", root=str(main), split="devtest", flores_dir=str(fl))
        rec("main_7b_pass", rc == 0 and "RESULT: PASS" in out and all(f"PASS {g}" in out for g in BASE_GATES))
        rec("no_metric_values_printed", "37.25" not in out and "did" not in out.lower() and "ratio" not in out.lower())

        # main 4b (instruct refusal/wrong-script gate)
        main4 = td / "main4"
        _write_pair(main4, "devtest", "4b", fl)
        rc, out = run(pair="4b", root=str(main4), flores_dir=str(fl))
        rec("main_4b_instruct_pass", rc == 0 and "RESULT: PASS" in out)

        # probe 7b and probe 9b
        probe7 = td / "probe7"
        _write_probe(probe7, "7b", fl)
        rc, out = run(pair="7b", probe_root=str(probe7), flores_dir=str(fl))
        rec("probe_7b_pass", rc == 0 and "RESULT: PASS" in out)
        probe9 = td / "probe9"
        _write_probe(probe9, "9b", fl)
        rc, out = run(pair="9b", probe_root=str(probe9), flores_dir=str(fl))
        rec("probe_9b_pass", rc == 0 and "RESULT: PASS" in out)

        # power json optional gate
        pwr = td / "power7.json"
        pwr.write_text(json.dumps(dict(pair="7b", power={"u16": {"pass_": False}, "u8": {"pass_": True}})))
        rc, out = run(pair="7b", root=str(main), flores_dir=str(fl), power_path=str(pwr))
        rec("power_pass_with_u8_only", rc == 0 and "PASS power" in out)
        pwr.write_text(json.dumps(dict(pair="7b", power={"u16": {"pass_": True}, "u8": {"pass_": False}})))
        rc, out = run(pair="7b", root=str(main), flores_dir=str(fl), power_path=str(pwr))
        rec("power_u8_fail_caught", rc == 1 and "FAIL power" in out)

        # corruptions
        _write_cell(main, "devtest", "bielik-7b", "fp", "pol", fl, n=1012, start=0, chrf_fp=10.0)
        rc, out = run(pair="7b", root=str(main), flores_dir=str(fl))
        rec("chrf_fp_caught", rc == 1 and "FAIL chrf_fp" in out)
        _write_cell(main, "devtest", "bielik-7b", "fp", "pol", fl, n=1012, start=0)
        _write_cell(main, "devtest", "bielik-7b", "u16", "deu", fl, n=1012, start=0, bad_gate="prefill_kl_u8")
        rc, out = run(pair="7b", root=str(main), flores_dir=str(fl))
        rec("run_gate_false_caught", rc == 1 and "FAIL gates" in out)
        _write_cell(main, "devtest", "bielik-7b", "u16", "deu", fl, n=1012, start=0)
        _write_cell(main, "devtest", "leolm-7b", "u8", "pol", fl, n=1012, start=0, prefill_batch=2)
        rc, out = run(pair="7b", root=str(main), flores_dir=str(fl))
        rec("prefill_reference_batch_caught", rc == 1 and "FAIL gates" in out)
        _write_cell(main, "devtest", "leolm-7b", "u8", "pol", fl, n=1012, start=0)
        _write_cell(main, "devtest", "leolm-7b", "u8", "pol", fl, n=1012, start=0, regime="bf16",
                    row_override=lambda j, idx: dict(truncated=(j < 21)), )  # 21/1012 >= 2%
        rc, out = run(pair="7b", root=str(main), flores_dir=str(fl))
        rec("truncated_caught", rc == 1 and "FAIL outcomes" in out)
        _write_cell(main, "devtest", "leolm-7b", "u8", "pol", fl, n=1012, start=0)
        _write_cell(main, "devtest", "leolm-7b", "u8", "deu", fl, n=1012, start=0,
                    row_override=lambda j, idx: dict(empty=(j == 0), refusal=False))
        rc, out = run(pair="7b", root=str(main), flores_dir=str(fl))
        rec("outcomes_empty_below_threshold_pass", rc == 0 and "RESULT: PASS" in out)
        _write_cell(main, "devtest", "leolm-7b", "u8", "deu", fl, n=1012, start=0,
                    row_override=lambda j, idx: dict(empty=(j < 11)))  # 11/1012 >= 1%
        rc, out = run(pair="7b", root=str(main), flores_dir=str(fl))
        rec("empty_caught", rc == 1 and "FAIL outcomes" in out)
        _write_cell(main, "devtest", "leolm-7b", "u8", "deu", fl, n=1012, start=0)
        _write_cell(main, "devtest", "leolm-7b", "u8", "deu", fl, n=1012, start=0, hash_override="diff-hash")
        rc, out = run(pair="7b", root=str(main), flores_dir=str(fl))
        rec("sentence_hash_caught", rc == 1 and "FAIL hashes" in out)
        _write_cell(main, "devtest", "leolm-7b", "u8", "deu", fl, n=1012, start=0)
        _write_cell(main, "devtest", "leolm-7b", "u8", "deu", fl, n=1012, start=0,
                    row_override=lambda j, idx: dict(ref_sha256="bad") if j == 7 else {})
        rc, out = run(pair="7b", root=str(main), flores_dir=str(fl))
        rec("ref_hash_caught", rc == 1 and "FAIL refs" in out)
        _write_cell(main, "devtest", "leolm-7b", "u8", "deu", fl, n=1012, start=0)
        _write_cell(main, "devtest", "leolm-7b", "u8", "deu", fl, n=992, start=0)  # wrong count/index
        rc, out = run(pair="7b", root=str(main), flores_dir=str(fl))
        rec("wrong_sentence_count_caught", rc == 1 and "FAIL rows" in out)
        _write_cell(main, "devtest", "leolm-7b", "u8", "deu", fl, n=1012, start=0)
        _write_cell(main, "devtest", "leolm-7b", "u8", "deu", fl, n=1012, start=0, gpu="NVIDIA L4")
        rc, out = run(pair="7b", root=str(main), flores_dir=str(fl))
        rec("different_gpu_caught", rc == 1 and "FAIL hardware" in out)
        _write_cell(main, "devtest", "leolm-7b", "u8", "deu", fl, n=1012, start=0)
        _write_cell(main, "devtest", "leolm-7b", "u8", "deu", fl, n=1012, start=0, torch_v="9.9")
        rc, out = run(pair="7b", root=str(main), flores_dir=str(fl))
        rec("different_torch_caught", rc == 1 and "FAIL hardware" in out)
        _write_cell(main, "devtest", "leolm-7b", "u8", "deu", fl, n=1012, start=0)
        _write_cell(main, "devtest", "leolm-7b", "u8", "deu", fl, n=1012, start=0, regime="legacy32")
        rc, out = run(pair="7b", root=str(main), flores_dir=str(fl))
        rec("regime_mismatch_caught", rc == 1 and "FAIL regime" in out)
        _write_cell(main, "devtest", "leolm-7b", "u8", "deu", fl, n=1012, start=0)
        _write_cell(main, "devtest", "leolm-7b", "u8", "deu", fl, n=1012, start=0, regime="bf16",
                    bad_gate="regime_check")
        rc, out = run(pair="7b", root=str(main), flores_dir=str(fl))
        rec("regime_check_false_caught", rc == 1 and "FAIL gates" in out)
        _write_cell(main, "devtest", "leolm-7b", "u8", "deu", fl, n=1012, start=0)
        rc, out = run(pair="7b", root=str(main), flores_dir=str(fl))
        rec("restored_main_pass", rc == 0 and "RESULT: PASS" in out)

        # 4b instruct refusal gate
        _write_cell(main4, "devtest", "mamaylm-4b", "u8", "ukr", fl, n=1012, start=0,
                    row_override=lambda j, idx: dict(refusal=(j < 11)))  # 11/1012 >= 1%
        rc, out = run(pair="4b", root=str(main4), flores_dir=str(fl))
        rec("instruct_refusal_caught", rc == 1 and "FAIL outcomes" in out)

        # missing cell / meta naming mismatch
        _write_cell(main4, "devtest", "mamaylm-4b", "u8", "ukr", fl, n=1012, start=0)
        (main4 / "devtest" / "mamaylm-4b" / "u8" / "ukr" / "meta.json").unlink()
        rc, out = run(pair="4b", root=str(main4), flores_dir=str(fl))
        rec("missing_cell_caught", rc == 1 and "FAIL cells" in out)

        # missing flores dir -> refs fail
        _write_cell(main4, "devtest", "mamaylm-4b", "u8", "ukr", fl, n=1012, start=0)
        rc, out = run(pair="4b", root=str(main4), flores_dir=str(td / "no_flores"))
        rec("missing_flores_caught", rc == 1 and "FAIL refs" in out)

        # probe dev indices must start at 5, not 0
        _write_probe(probe9, "9b", fl)
        _write_cell(probe9, "dev", "gemma-2-9b-it", "fp", "ukr", fl, n=992, start=0)
        rc, out = run(pair="9b", probe_root=str(probe9), flores_dir=str(fl))
        rec("probe_wrong_index_start_caught", rc == 1 and "FAIL rows" in out)

    ok = all(c[1] for c in checks)
    print(f"selftest RESULT: {'PASS' if ok else 'FAIL'} ({sum(c[1] for c in checks)}/{len(checks)} checks)")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root")
    ap.add_argument("--probe-root")
    ap.add_argument("--pair", choices=tuple(PAIRS))
    ap.add_argument("--split", default="devtest")
    ap.add_argument("--flores-dir")
    ap.add_argument("--power")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("selftest_word", nargs="?")
    a = ap.parse_args()
    if a.selftest or a.selftest_word == "selftest":
        return selftest()
    if not a.pair:
        ap.error("--pair is required unless selftest is given")
    return verify_gates(a.pair, root=a.root, probe_root=a.probe_root, split=a.split,
                        flores_dir=a.flores_dir, power_path=a.power)


if __name__ == "__main__":
    sys.exit(main())
