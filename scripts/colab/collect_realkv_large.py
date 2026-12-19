#!/usr/bin/env python3
"""C5 (results/2026-12-19_realkv_large/PLAN.md): put the zip of one model, unpacked into a NEW directory, into the result tree and
rebuild `validation/v2_status.json` from the committed validation files.

    collect_realkv_large.py --src <unpacked dir with <model>/ and build_meta.json> --model qwen2.5-14b [--run results/2026-12-19_realkv_large]
    collect_realkv_large.py --rotoff --src <dir with <model>-rotoff/ and build_meta.json> --model qwen2.5-14b      (Amendment C5-A1)

--rotoff: the zip holds `<model>-rotoff/` (backend label `cuda-a100-rotoff`); files go to `<run>/rotoff/` (default run = the C5 directory), V2 was not
repeated, so `rotoff/validation/v2_status.json` takes the status of the C5 (rot on) run of the same model, labelled `<status> (inherited, rot on)`.

Corpora of a model on which V2 was not run get a separate key `<model>.cuda-a100.q8_0@<corpus>` = `not_run` (read by v2s() in the analysis script).
Status rule (PLAN section 6): the status of a model is the outcome of the planned HF reference (`legacy`) on the corpus it was run on;
`legacy32` (T53 amendment A4) is recorded next to it as `a4_diagnostic`; a model without V2 files is `not_run`. V1 failed -> `v1_failed`.
Only copies files; nothing is deleted or overwritten in the source.
"""
import argparse
import json
import pathlib
import shutil

BACKEND = "cuda-a100"


def v2_outcome(p: pathlib.Path):
    if not p.exists():
        return None
    j = json.loads(p.read_text())
    corpus = pathlib.PurePosixPath(j["a"]).parts[-3]  # .../scores/<corpus>/<model>.<backend>.<wtype>/f16_f16
    return dict(passed=bool(j.get("passed")), pooled_ratio={k: round(v["pooled_ratio"], 5) for k, v in j["langs"].items()},
                evidence=str(p.name), corpus=corpus)


def collect_rotoff(src: pathlib.Path, c5: pathlib.Path, m: str) -> int:
    run = c5 / "rotoff"
    ms = src / f"{m}-rotoff"
    assert ms.is_dir(), ms
    for d in sorted((ms / "scores").glob("*/*")):
        assert d.name.endswith(f".{BACKEND}-rotoff.q8_0"), d
        dst = run / "scores" / d.parent.name / d.name
        assert not dst.exists(), f"{dst} exists: refusing to overwrite"
        shutil.copytree(d, dst)
    vdst = run / "validation" / m
    assert not vdst.exists(), f"{vdst} exists: refusing to overwrite"
    shutil.copytree(ms / "validation", vdst)
    meta = json.loads((ms / "meta.json").read_text())
    if (ms.parent / m / "download.json").exists() and "download" not in meta:
        meta["download"] = json.loads((ms.parent / m / "download.json").read_text())
    (run / "meta").mkdir(parents=True, exist_ok=True)
    (run / "meta" / f"{m}.json").write_text(json.dumps(meta, indent=1) + "\n")
    if (src / "build_meta.json").exists() and not (run / "build_meta.json").exists():
        shutil.copy2(src / "build_meta.json", run / "build_meta.json")
    # V2 status: inherited from the C5 (rot on) run of every model collected so far
    c5s = json.loads((c5 / "validation" / "v2_status.json").read_text())
    status = {"_comment": "V2 was NOT repeated for the rot-off runs (Amendment C5-A1: V2 uses f16/f16, where no rotation is applied). The status of a row is the one of the "
                          "rot-on run of the same model (validation/v2_status.json of the C5 directory), labelled `(inherited, rot on)`; `not_run` stays `not_run`."}
    for mp in sorted((run / "meta").glob("*.json")):
        name = mp.stem
        for k, v in c5s.items():
            if k.startswith("_") or k.split("@")[0] != f"{name}.{BACKEND}.q8_0":
                continue
            nk = k.replace(f".{BACKEND}.q8_0", f".{BACKEND}-rotoff.q8_0")
            st = v["status"]
            status[nk] = dict(status=st if st == "not_run" else f"{st} (inherited, rot on)", inherited_from=k)
    (run / "validation").mkdir(exist_ok=True)
    (run / "validation" / "v2_status.json").write_text(json.dumps(status, indent=1) + "\n")
    print({k: v["status"] for k, v in status.items() if not k.startswith("_")})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", default="results/2026-12-19_realkv_large")
    ap.add_argument("--rotoff", action="store_true")
    a = ap.parse_args()
    src, run, m = pathlib.Path(a.src), pathlib.Path(a.run), a.model
    if a.rotoff:
        return collect_rotoff(src, run, m)
    ms = src / m
    assert ms.is_dir(), ms
    # scores
    for d in sorted((ms / "scores").glob("*/*")):
        dst = run / "scores" / d.parent.name / d.name
        assert not dst.exists(), f"{dst} exists: refusing to overwrite"
        shutil.copytree(d, dst)
    # validation (everything except the weights, which are not in the zip anyway)
    vdst = run / "validation" / m
    assert not vdst.exists(), f"{vdst} exists: refusing to overwrite"
    shutil.copytree(ms / "validation", vdst)
    # meta
    meta = json.loads((ms / "meta.json").read_text())
    if (ms / "download.json").exists():
        meta["download"] = json.loads((ms / "download.json").read_text())
    (run / "meta").mkdir(exist_ok=True)
    (run / "meta" / f"{m}.json").write_text(json.dumps(meta, indent=1) + "\n")
    if (src / "build_meta.json").exists() and not (run / "build_meta.json").exists():
        shutil.copy2(src / "build_meta.json", run / "build_meta.json")
    # V2 status of every model collected so far
    status = {"_comment": "V2 status of every run <model>.cuda-a100.q8_0 (PLAN.md section 6), read by scripts/analyze_realkv_large.py. "
                          "passed | failed | not_run | v1_failed. `a4_diagnostic` = legacy32 (T53 A4), recorded next to the planned legacy reference."}
    for mp in sorted((run / "meta").glob("*.json")):
        name = mp.stem
        vd = run / "validation" / name
        key = f"{name}.{BACKEND}.q8_0"
        v1 = [json.loads(p.read_text()) for p in sorted(vd.glob("v1_*.json"))]
        legacy, legacy32 = v2_outcome(vd / "v2_legacy.json"), v2_outcome(vd / "v2_legacy32.json")
        entry = dict(rule="[0.99, 1.01], HF legacy reference (T53 amendment A2), the corpus it was run on")
        if not v1:
            entry["status"] = "v1_failed"
        elif legacy is None:
            entry["status"] = "not_run"
        else:
            entry["status"] = "passed" if legacy["passed"] else "failed"
            entry["legacy"] = legacy
            if not legacy["passed"] and legacy32 is not None and legacy32["passed"] and name == "qwen2.5-7b":
                # owner's decision of 19 Dec 2026 (after C5): the 7B anchor is counted with this label; the planned `legacy` outcome stays in `legacy`
                entry["legacy_status"] = "failed"
                entry["status"] = "V2 за A4 (постфактум); V4 пройдено"
                entry["owner_decision"] = "counted with this label (owner, 19 Dec 2026, answer to question 2 of the C5 report)"
        if legacy32 is not None:
            entry["a4_diagnostic"] = dict(status="passed" if legacy32["passed"] else "failed", **legacy32)
        status[key] = entry
        # V2 is run on one corpus only (PLAN section 6: Gemma on flores11); the rows of the model's other corpora are `not_run`
        if legacy is not None:
            for cdir in sorted((run / "scores").glob("*")):
                if cdir.name != legacy["corpus"] and (cdir / key).is_dir():
                    status[f"{key}@{cdir.name}"] = dict(status="not_run", rule=f"V2 was run on {legacy['corpus']} only (PLAN.md section 6)")
    (run / "validation" / "v2_status.json").write_text(json.dumps(status, indent=1) + "\n")
    print({k: v["status"] for k, v in status.items() if not k.startswith("_")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
