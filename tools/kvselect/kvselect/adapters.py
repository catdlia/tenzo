"""Adapters from existing committed tables to the section-6 format."""
from __future__ import annotations

import csv
import re

from .core import FIELDS


def _rot_off_backend(backend: str) -> bool:
    return (backend or "").lower().endswith(("-norot", ".norot", "norot"))


def from_realkv_table(path, rot: str = "auto", source: str = "T53", device: str = "backend") -> list[dict]:
    """results/2026-12-19_realkv/table_realkv.csv and the same 36-column survey table (T53).
    One T53 row holds EN and L (rel_en_pp, rel_l_pp, R_pp); it becomes two section-6 rows. Columns T53 does not have stay empty.
    v1 = pass for every committed row (V1 was a precondition of the table); v2lite = the row's v2_status.
    rot = "auto" reads the backend label (a `-norot` suffix is rotation off); device strips that suffix so on/off stay one device."""
    out = []
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        backend = r["backend"]
        off = _rot_off_backend(backend)
        rr = ("off" if off else "on") if rot == "auto" else rot
        dev = backend
        if device == "backend":
            dev = re.sub(r"[-.]?norot$", "", backend, flags=re.I)
        else:
            dev = device
        base = {k: "" for k in FIELDS}
        quant = (r["type_k"], r["type_v"]) != ("f16", "f16")
        base.update(source=source, model=r["model"], weights=r["wtype"], device=dev,
                    engine_commit=r["commit"], rot=rr if quant else "na", K=r["type_k"], V=r["type_v"], n_windows=r["windows"],
                    bytes_per_token=r["kv_bytes_per_token"], v1="pass",
                    v2lite="pass" if r["v2_status"] == "passed" else r["v2_status"],
                    n_ctx=r.get("n_ctx", ""))
        out.append({**base, "lang": "en", "n_tokens": r["scored_tokens_en"], "rel": r["rel_en_pp"], "rel_lo": r["rel_en_pp_lo"],
                    "rel_hi": r["rel_en_pp_hi"], "R": "0", "R_lo": "0", "R_hi": "0", "_corpus": r["corpus"]})
        out.append({**base, "lang": r["language"], "n_tokens": r["scored_tokens_l"], "rel": r["rel_l_pp"], "rel_lo": r["rel_l_pp_lo"],
                    "rel_hi": r["rel_l_pp_hi"], "R": r["R_pp"], "R_lo": r["R_pp_lo"], "R_hi": r["R_pp_hi"],
                    "_corpus": r["corpus"]})
    # the same EN row appears once per language of a corpus; keep one (model, weights, corpus, config) EN row
    seen, uniq = set(), []
    for r in out:
        k = (r["model"], r["weights"], r["device"], r["rot"], r["K"], r["V"], r["lang"], r["_corpus"])
        if k not in seen:
            seen.add(k)
            uniq.append({kk: vv for kk, vv in r.items() if kk != "_corpus"} | {"source": f"{source}:{r['_corpus']}"})
    return uniq


def write_csv(rows, path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
