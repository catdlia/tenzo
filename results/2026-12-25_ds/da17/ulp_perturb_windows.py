#!/usr/bin/env python3
"""Per-window ULP perturbation runner (PLAN §27 @d6223d6e).

One forward per (language, window, level) with all 7 rows in one batch: shared fp
plus original and five step_alt variants (seeds 0..4) of that level.  Levels are
u16 for the CPU runs and 8,11,16,23,32,64 for the 4B GPU runs; the same seed uses
the same sign pattern at all levels.  Records for every package: variant, n,
kl_sum, NLL_fp (sum over the same scored positions as windows.csv, skip = off
from read_ids).  Saves atomically after every package; a window is complete only
when all levels and variants are present; resumes completed packages from the
existing CSV.  The sign cache of MultiHook is cleared after every package/window.

Usage:
  python ulp_perturb_windows.py --model mamaylm-4b --model-dir DIR --out OUT \
      --corpus ntrex --langs eng,ukr,bul --device cuda --regime legacy32 \
      --windows 0-31 --seeds 0,1,2,3,4 --threads 2
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(HERE))
import bits_measure as BM  # noqa: E402
from tenzo.kv.runners import HFRunner  # noqa: E402
from ulp_perturb_multi import MultiHook  # noqa: E402


def parse_windows(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    if not out or any(w < 0 for w in out):
        raise ValueError(f"bad windows spec: {spec}")
    return sorted(set(out))


def parse_levels(levels_arg: str, scheme_arg: str) -> list[int]:
    """Levels from --levels 8,11,16,... or legacy --scheme u16."""
    if levels_arg:
        out = [int(x) for x in levels_arg.split(",") if x.strip()]
    elif scheme_arg:
        out = [int(x.strip().lstrip("u")) for x in scheme_arg.split(",") if x.strip()]
    else:
        out = [16]
    if not out or any(L < 2 for L in out):
        raise ValueError(f"bad levels: {levels_arg!r} / {scheme_arg!r}")
    return sorted(set(out))


def make_specs(seeds: list[int], level: int = 16):
    """(output variant name, hook spec tuple) for orig + step_alt seeds at one level; n=L-1."""
    n = level - 1
    specs = [("orig", (f"orig_u{level}", "orig", "orig", 0, n))]
    for seed in seeds:
        specs.append((f"step_alt_s{seed}", (f"step_alt_s{seed}_u{level}", "step", "alt", seed, n)))
    return specs


def measure_window(seq, specs, runner, meter, skip: int, chunk: int = 64):
    """Return (n_scored, {variant: kl_sum}, nll_fp_sum) for one sequence/window."""
    names = [s[0] for s in specs]
    n = len(seq) - 1
    if n <= skip:
        raise ValueError(f"sequence too short: len={len(seq)} skip={skip}")
    with torch.no_grad():
        inp = torch.tensor([seq] * (len(names) + 1), dtype=torch.long, device=runner.device)
        hook = MultiHook([("fp", "orig", "orig", 0, 0)] + list(specs), runner.device)
        st = runner.state
        st.hook, st.masks = hook, None
        h = runner.inner(input_ids=inp, use_cache=False).last_hidden_state[:, :-1].float()
        del inp
        tgt = torch.tensor(seq[1:], dtype=torch.long, device=runner.device)
        acc_kl = torch.zeros(len(names), dtype=torch.float64, device=runner.device)
        nll_fp = torch.zeros((), dtype=torch.float64, device=runner.device)
        for s in range(skip, n, chunk):
            e = min(s + chunk, n)
            z0 = meter.logits(h[0, s:e])
            lp0 = torch.log_softmax(z0, -1)
            p0 = lp0.exp()
            nll_fp += -lp0.gather(1, tgt[s:e, None])[:, 0].sum().double()
            for j in range(1, len(names) + 1):
                z = meter.logits(h[j, s:e])
                lp = torch.log_softmax(z, -1)
                acc_kl[j - 1] += (p0 * (lp0 - lp)).sum(-1).sum().double()
                del z, lp
            del z0, lp0, p0
        del h, tgt
        st.hook = None
        hook.cache.clear()
    vals = {names[i]: float(acc_kl[i]) for i in range(len(names))}
    return n - skip, vals, float(nll_fp)


def atomic_csv(path: pathlib.Path, rows: list[dict], fields: list[str]):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json(path: pathlib.Path, obj):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=sorted(BM.MODELS))
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--corpus", default="ntrex")
    ap.add_argument("--langs", default="eng,ukr,bul")
    ap.add_argument("--windows", default="0-31")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--levels", default="", help="comma list of levels, e.g. 8,11,16,23,32,64")
    ap.add_argument("--scheme", default="", help="legacy single/comma scheme(s), e.g. u16")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--regime", default="legacy32")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--fresh", action="store_true", help="ignore existing CSV and start over")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    levels = parse_levels(a.levels, a.scheme)
    schemes = [f"u{L}" for L in levels]
    repo, rev, group, family, pool = BM.MODELS[a.model]
    langs = [x.strip() for x in a.langs.split(",") if x.strip()]
    seeds = [int(x) for x in a.seeds.split(",")]
    windows = parse_windows(a.windows)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "windows_ulp.csv"
    meta_path = out / "meta.json"
    variant_specs_by_level = {L: make_specs(seeds, L) for L in levels}
    variants = [v for v, _ in variant_specs_by_level[levels[0]]]
    fields = ["model", "corpus", "lang", "scheme", "window", "variant", "n", "kl_sum", "nll_fp"]
    meta = dict(model=a.model, repo=repo, revision=rev, group=group, family=family,
                regime=a.regime, device=a.device, corpus=a.corpus, langs=langs,
                scheme=",".join(schemes), schemes=schemes, levels=levels,
                windows=windows, seeds=seeds, variants=variants,
                skip_by_lang={}, rows=len(variants) + 1, packages="one per (lang, window, level); fp shared in each batch",
                sign_cache="cleared every package/window")
    if csv_path.exists() and not a.fresh:
        with open(csv_path, newline="") as f:
            old_rows = list(csv.DictReader(f))
        if meta_path.exists():
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for k in ("model", "corpus", "levels", "seeds", "langs"):
                if old_meta.get(k) != meta.get(k):
                    raise RuntimeError(f"existing output {out} has different {k}: "
                                       f"{old_meta.get(k)!r} != {meta.get(k)!r}; use --fresh")
        rows = old_rows
    else:
        rows = []
    # keep only complete packages (lang, window, level) with all expected variants
    by_pkg = {}
    for r in rows:
        if (r.get("model") == a.model and r.get("corpus") == a.corpus
                and r.get("scheme") in schemes):
            by_pkg.setdefault((r["lang"], int(r["window"]), r["scheme"]), []).append(r)
    done_pkgs = {(l, w, sch) for (l, w, sch), rs in by_pkg.items()
                 if sorted(r["variant"] for r in rs) == sorted(variants)}
    rows = [r for (l, w, sch), rs in by_pkg.items() if (l, w, sch) in done_pkgs for r in rs]
    done_windows = {(l, w) for l in langs for w in windows
                    if all((l, w, sch) in done_pkgs for sch in schemes)}
    print(f"{a.model} {a.corpus}: {len(done_pkgs)}/{len(langs) * len(windows) * len(schemes)} packages, "
          f"{len(done_windows)}/{len(langs) * len(windows)} windows already done; "
          f"levels={levels} device={a.device} regime={a.regime}", flush=True)
    runner = HFRunner(a.model_dir, a.device, a.regime, a.threads or None,
                      revision=None, local_files_only=True)
    meter = BM.Meter(runner, 64)
    t0 = time.time()
    for lang in langs:
        seqs, off = BM.read_ids(a.corpus, group, lang, None)
        meta["skip_by_lang"][lang] = int(off)
        for wi in windows:
            if wi >= len(seqs):
                raise ValueError(f"window {wi} missing for {a.model} {a.corpus} {lang}")
            seq = seqs[wi]
            for L in levels:
                sch = f"u{L}"
                if (lang, wi, sch) in done_pkgs:
                    continue
                specs = [s for _, s in variant_specs_by_level[L]]
                n_scored, kls, nll_fp = measure_window(seq, specs, runner, meter, skip=off, chunk=a.chunk)
                for v in variants:
                    rows.append(dict(model=a.model, corpus=a.corpus, lang=lang, scheme=sch,
                                     window=wi, variant=v, n=n_scored,
                                     kl_sum=f"{kls[v]:.12g}", nll_fp=f"{nll_fp:.12g}"))
                done_pkgs.add((lang, wi, sch))
                atomic_csv(csv_path, rows, fields)
                meta["complete_windows"] = len({(l, w) for l in langs for w in windows
                                                if all((l, w, f"u{L2}") in done_pkgs for L2 in levels)})
                atomic_json(meta_path, meta)
                print(f"{a.model} {a.corpus} {lang} w{wi} {sch} n={n_scored} "
                      f"orig_kl={kls['orig']:.6g} nll_fp={nll_fp:.6g} "
                      f"pkg={len(done_pkgs)}/{len(langs) * len(windows) * len(schemes)} "
                      f"elapsed={time.time() - t0:.1f}s", flush=True)
            done_windows.add((lang, wi))
    meta["complete"] = len(done_pkgs) == len(langs) * len(windows) * len(schemes)
    meta["seconds"] = round(time.time() - t0, 1)
    atomic_json(meta_path, meta)
    print(json.dumps({"model": a.model, "corpus": a.corpus, "complete": meta["complete"],
                      "packages_done": len(done_pkgs), "windows_done": len(done_windows),
                      "seconds": meta["seconds"]}))


if __name__ == "__main__":
    main()
