"""D-A17 probes, descriptive: 95% intervals of the chrF++ loss (dev, 992 sentences) and KL per token of the probe models.

Statistics and bootstrap are imported from recount_power_7b.py (branch agent2/2026-12-25-ds, commit b8569fea);
put it on PYTHONPATH. Full outputs are needed (check manifest.sha256): the copies in git have some rows redacted.

PYTHONPATH=<dir with recount_power_7b.py> python results/2026-12-22_support/da17_probe/probe_loss.py \
  --flores <flores200_dataset> --root-4b <4b_2259e6a4 full> --root-7b <7b_00ad1fe7 full> --root-9b <9b_00ad1fe7 full> --root-llama2 <da17c_00ad1fe7/llama2 full>

A pair whose root is not given keeps its rows of probe_loss.csv as they are.
"""
import argparse, csv, pathlib
import pandas as pd
import recount_power_7b as r

HERE = pathlib.Path(__file__).resolve().parent
CODE = {"ukr": "ukr_Cyrl", "bul": "bul_Cyrl", "deu": "deu_Latn", "pol": "pol_Latn"}
PROBES = [("4b", "gemma-3-4b-pt", ("ukr", "bul"), 20261230), ("7b", "mistral-7b", ("deu", "pol"), 20261231),
          ("9b", "gemma-2-9b-it", ("ukr", "bul"), 20270101),
          ("llama2", "llama-2-7b", ("deu", "pol"), 20270102)]
BINS = {"gemma-3-4b-pt": "2026-12-22_bits", "mistral-7b": "2026-12-22_support", "gemma-2-9b-it": "2026-12-22_bits",
        "llama-2-7b": "2026-12-22_support"}

ap = argparse.ArgumentParser()
ap.add_argument("--flores", type=pathlib.Path, required=True)
ap.add_argument("--root-4b", type=pathlib.Path)
ap.add_argument("--root-7b", type=pathlib.Path)
ap.add_argument("--root-9b", type=pathlib.Path)
ap.add_argument("--root-llama2", type=pathlib.Path)
a = ap.parse_args()
metric, _ = r.chrf_metric()
with open(HERE / "probe_loss.csv") as f:
    old = list(csv.reader(f))[1:]
with open(HERE / "probe_loss.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow("pair,model,scheme,lang,chrf_fp,loss,lo,hi,n,b_boot,seed".split(","))
    for pair, model, langs, seed in PROBES:
        if getattr(a, f"root_{pair}") is None:
            w.writerows(x for x in old if x[0] == pair)
            continue
        cells = r.load_cells(getattr(a, f"root_{pair}"), model, langs)
        st = {}
        for l in langs:
            ref = (a.flores / "dev" / f"{CODE[l]}.dev").read_text(encoding="utf-8").splitlines()[r.PROMPT_EXAMPLES:]
            for s in ("fp", "u16", "u8"):
                r.check_rows(cells[l, s], ref, l)
                st[l, s] = r.sentence_stats([x["hyp"] for x in cells[l, s]], ref, metric)
        for i, s in enumerate(("u16", "u8")):
            for l, c in r.loss_ci(st, langs, s, seed + 7919 + 101 * i, 2000, metric.order).items():
                fp = float(r.chrf_from_stats(st[l, "fp"].sum(axis=0), metric.order))
                w.writerow([pair, model, s, l, f"{fp:.2f}", f"{c['loss']:.4f}", f"{c['lo']:.4f}", f"{c['hi']:.4f}", r.N_PROBE, c["b_boot"], c["seed"]])
out = []
for model, d in BINS.items():
    b = pd.read_csv(HERE.parents[1] / d / "data" / f"{model}.legacy32" / "windows.csv", keep_default_na=False)
    b = b[(b.corpus == "ntrex") & (b.variant == "a") & (b.partner == "") & b.scheme.isin(["u8", "u16"]) & b.lang.isin(["eng", "ukr"])]
    g = b.groupby(["scheme", "lang"])[["kl", "n"]].sum()
    out += [dict(model=model, corpus="ntrex", scheme=k[0], lang=k[1], kl_per_token=round(v.kl / v.n, 5)) for k, v in g.iterrows()]
pd.DataFrame(out).to_csv(HERE / "probe_kl.csv", index=False)
