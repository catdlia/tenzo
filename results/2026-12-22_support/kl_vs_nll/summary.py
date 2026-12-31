"""KL against the NLL increase, pool A: robust summary beside the pool means of ds (f239008b). Description only.
Run from the repository root: python results/2026-12-22_support/kl_vs_nll/summary.py
Reads windows.csv only (variant a, rotation 0). R = sum(nq - nfp) / sum(kl)."""
import glob, pathlib
import pandas as pd

FAM = {"eurollm-1.7b": "EuroLLM", "falcon3-3b": "Falcon3", "gemma-2-2b-it": "Gemma-2", "gemma-2-9b-it": "Gemma-2",
       "gemma-3-12b-pt": "Gemma-3", "gemma-3-4b-it": "Gemma-3", "gemma-3-4b-pt": "Gemma-3", "granite-3.3-2b": "Granite",
       "llama-3.1-8b": "Llama-3", "llama-3.2-1b": "Llama-3", "llama-3.2-3b": "Llama-3", "mistral-7b": "Mistral",
       "olmo-2-1b": "OLMo-2", "phi-4-mini": "Phi", "qwen3-1.7b": "Qwen3", "qwen3-14b": "Qwen3",
       "salamandra-2b": "Salamandra", "smollm3-3b": "SmolLM3", "tinyllama-1.1b": "TinyLlama"}
rows = []
for f in sorted(glob.glob("results/2026-12-22_*/data/*/windows.csv")):
    name = f.split("/")[-2]
    model = name.removesuffix(".legacy32").removesuffix(".fp32")
    if model not in FAM:
        continue
    d = pd.read_csv(f)
    d = d[(d.variant == "a") & d.scheme.isin(["u8", "u16"]) & d.partner.isna()]
    g = d.assign(d=d.nq - d.nfp).groupby(["corpus", "scheme", "lang"])[["n", "kl", "d"]].sum().reset_index()
    rows.append(g.assign(model=model, family=FAM[model]))
o = pd.concat(rows)
assert o.model.nunique() == 19 and not o.duplicated(["model", "corpus", "scheme", "lang"]).any()
e = o[o.lang == "eng"]
x = o[o.lang != "eng"].merge(e[["model", "corpus", "scheme", "n", "kl", "d"]], on=["model", "corpus", "scheme"], suffixes=("", "_e"))
x = x.assign(R=x.d / x.kl, dn=x.d - x.d_e, dk=x.kl - x.kl_e, up=x.d / x.n > x.d_e / x.n_e)
out = []
for (c, s), g in x.groupby(["corpus", "scheme"]):
    r = e[(e.corpus == c) & (e.scheme == s)]
    m = g.groupby(["family", "model"])[["dn", "dk"]].mean()
    fam = m.groupby("family").mean().sort_values("dn", ascending=False)
    out.append(dict(corpus=c, scheme=s, models=len(m), families=len(fam), cells=len(g), R_median=g.R.median(),
                    R_q25=g.R.quantile(.25), R_q75=g.R.quantile(.75), R_median_eng=(r.d / r.kl).median(),
                    cells_dnll_positive=(g.dn > 0).sum(), cells_per_token_above_eng=g.up.sum(), models_dnll_positive=(m.dn > 0).sum(),
                    dnll_family_mean=fam.dn.mean(), dnll_family_median=fam.dn.median(), dkl_family_median=fam.dk.median(),
                    largest_family=fam.index[0], dnll_largest_family=fam.dn.iloc[0]))
t = pd.DataFrame(out).round(3)
t.to_csv(pathlib.Path(__file__).parent / "summary.csv", index=False)
print(t.T.to_string())
