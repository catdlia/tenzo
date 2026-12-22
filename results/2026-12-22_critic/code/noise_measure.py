#!/usr/bin/env python3
"""C2: is "worse predicted -> dearer" produced by noise that knows nothing about the cache? (results/2026-12-22_critic/PLAN.md)

    python noise_measure.py --model granite-3.3-2b --modes out,inj --out OUT [--model-dir DIR] [--langs eng,ukr] [--windows 32]

out: one forward pass. N1 = 1 - sum p^2; N2 = first-order KL of isotropic noise on the last hidden state (after the final norm), plus a check with finite noise.
inj: N3 = noise on the output of layer n//2, N4 = noise on K and V after RoPE; four strengths, calibrated on English to KL_EN(L=16) of the real cache.
Independent of python/tenzo/kv and scripts/bits_*: only the ids files and the model table (repo, revision) are shared.
"""
import argparse, csv, json, math, pathlib, sys, time
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

RES = pathlib.Path(__file__).resolve().parents[2]
LANGS = ("eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell")
# repo, revision, ids group, bos, folder of ids
T = {
 "granite-3.3-2b": ("ibm-granite/granite-3.3-2b-base", "c15dc681f4b2aeb4e576cdaae5434edfc17ed14d", "granite", "support"),
 "phi-4-mini": ("microsoft/Phi-4-mini-instruct", "cfbefacb99257ffa30c83adab238a50856ac3083", "phi4mini", "support"),
 "salamandra-2b": ("BSC-LT/salamandra-2b", "f3a6092c93948fea08ab618388d7b78c40ad63df", "salamandra", "support"),
 "falcon3-3b": ("tiiuae/Falcon3-3B-Base", "092c29e3114ff551bd06b93b85424cdb525d227c", "falcon3", "support"),
 "tinyllama-1.1b": ("TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T", "59f6f375b26bde864a6ca194a9a3044570490064", "llama2", "support"),
 "gemma-2-2b-it": ("unsloth/gemma-2-2b-it", "457f2e15bf550c227ce6ad86e2ec108d3e42c106", "gemma2", "bits"),
 "olmo-2-1b": ("allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf", "olmo2", "bits"),
 "eurollm-1.7b": ("utter-project/EuroLLM-1.7B", None, "eurollm", "bits"),
 "qwen3-1.7b": ("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1", "qwen_nobos", "bits"),
 "llama-3.2-1b": ("unsloth/Llama-3.2-1B", "9535bd9b1d1dea6acafbdc4813b728796aeb28da", "llama3", "bits"),
 "llama-3.2-3b": ("unsloth/Llama-3.2-3B", "d4446454d87d51aa42e1fb174f25acc5f8762331", "llama3", "bits"),
 "smollm3-3b": ("HuggingFaceTB/SmolLM3-3B-Base", "d78a42f79198603e614095753484a04c10c2b940", "smollm3", "bits"),
 "gemma-3-4b-pt": ("unsloth/gemma-3-4b-pt", "52aba93981c6ad7712b030eb6dd496ece1d279d6", "gemma3", "bits"),
}
NOBOS = {"granite", "falcon3", "qwen_nobos"}
STATE = dict(kv=None, mid=None, gen=None, ek=1.0, ev=1.0)   # kv strength is in units of the real error at L = 16: 1 = as strong as u16 on English


def noisy(x, s, gen, skip_first):
    """x [R, ..., T, d]; s [R] relative strength; the same eps in every row. Noise norm = s * |x| of each vector (in expectation)."""
    eps = torch.randn(x.shape[1:], generator=gen, device=gen.device, dtype=torch.float32).to(x.device)
    n = x.float().norm(dim=-1, keepdim=True) / math.sqrt(x.shape[-1])
    e = eps[None] * n * s.view(-1, *[1] * (x.dim() - 1)).to(x.device)
    if skip_first:
        e[..., 0, :] = 0
    return x + e.to(x.dtype)


def attention(module, query, key, value, attention_mask, **kw):
    assert attention_mask is not None, "no causal mask"
    if STATE["kv"] is not None:
        key = noisy(key, STATE["kv"] * STATE["ek"], STATE["gen"], False)
        value = noisy(value, STATE["kv"] * STATE["ev"], STATE["gen"], False)
    return sys.modules[type(module).__module__].eager_attention_forward(module, query, key, value, attention_mask, **kw)


def mid_hook(_m, _i, out):
    if STATE["mid"] is None:
        return out
    h = out[0] if isinstance(out, tuple) else out
    h = noisy(h, STATE["mid"], STATE["gen"], True)
    return (h, *out[1:]) if isinstance(out, tuple) else h


def linear32(self, x):
    return F.linear(x, self.weight.float(), None if self.bias is None else self.bias.float())


def load(name, a):
    repo, rev, group, where = T[name]
    ALL_ATTENTION_FUNCTIONS.register("critic", attention)      # register(): class-wide; item assignment stays local and the mask is silently dropped
    ALL_MASK_ATTENTION_FUNCTIONS.register("critic", ALL_MASK_ATTENTION_FUNCTIONS["eager"])
    src, kw = (a.model_dir, {}) if a.model_dir else (repo, dict(revision=rev))
    dt = torch.bfloat16 if a.device == "cuda" else torch.float32
    m = AutoModelForCausalLM.from_pretrained(src, dtype=dt, attn_implementation="critic", low_cpu_mem_usage=True, **kw).eval()
    if a.device == "cuda":   # weights stay bf16, every operation in fp32
        for mod in m.modules():
            if isinstance(mod, torch.nn.Linear):
                mod.forward = linear32.__get__(mod)
            else:
                for k, p in mod._parameters.items():
                    if p is not None:          # a tied head becomes fp32 with the embedding
                        p.data = p.data.float()
        m.to("cuda")
    dec = m.get_decoder() if hasattr(m, "get_decoder") else m.model
    dec = getattr(dec, "language_model", dec)
    dec.layers[len(dec.layers) // 2].register_forward_hook(mid_hook)
    cfg = getattr(m.config, "text_config", m.config) or m.config
    return m, dec, m.get_output_embeddings().weight, dict(scale=float(getattr(cfg, "logits_scaling", 1.0) or 1.0), cap=getattr(cfg, "final_logit_softcapping", None)), group, where


def head(h, W, o):
    z = (h.float() @ W.float().T) / o["scale"]
    if o["cap"]:
        z = torch.tanh(z / o["cap"]) * o["cap"]
    return z


def lsm(z):
    return torch.log_softmax(z.double(), -1)


@torch.no_grad()
def hidden(dec, ids, rows):
    x = torch.tensor([ids] * rows, device=next(dec.parameters()).device)
    return dec(input_ids=x, use_cache=False).last_hidden_state


def windows(where, group, lang, n):
    p = RES / f"2026-12-22_{where}/ids/ntrex_{group}_{lang}.ids"
    return [list(map(int, l.split())) for l in p.read_text().splitlines()][:n]


def scored(ids, group):
    """positions whose context has >= 1 text token and whose target is a text token"""
    return range(0 if group in NOBOS else 1, len(ids) - 1)


@torch.no_grad()
def out_stats(h, tgt, W, o, w2, chunk=64):
    r = {k: [] for k in ("lp_fp", "ent", "p2", "n2_rel", "n2_abs", "h2")}
    for i in range(0, len(h), chunk):
        hh, t = h[i:i + chunk], tgt[i:i + chunk]
        z = head(hh, W, o)
        lp = lsm(z); p = lp.exp()
        g = 1 - (z.double() / o["cap"]) ** 2 if o["cap"] else torch.ones_like(p)
        pg = p * g
        mean = (pg.float() @ W.float()).double() / o["scale"]
        v = (pg * g) @ w2 / o["scale"] ** 2 - mean.pow(2).sum(-1)        # Var_p(dz) for unit noise per coordinate
        h2 = hh.double().pow(2).sum(-1)
        r["lp_fp"].append(lp.gather(1, t[:, None])[:, 0]); r["ent"].append(-(p * lp).sum(-1)); r["p2"].append((p * p).sum(-1))
        r["n2_rel"].append(0.5 * v * h2 / hh.shape[1]); r["n2_abs"].append(0.5 * v); r["h2"].append(h2)
    return {k: torch.cat(v).cpu().numpy() for k, v in r.items()}


@torch.no_grad()
def kl_rows(H, W, o, chunk=48):
    """H [R, T, d], row 0 = fp -> KL [R - 1, T]"""
    out = []
    for i in range(0, H.shape[1], chunk):
        lp = lsm(head(H[0, i:i + chunk], W, o)); p = lp.exp()
        out.append(torch.stack([(p * (lp - lsm(head(H[r, i:i + chunk], W, o)))).sum(-1) for r in range(1, len(H))]).cpu())
    return torch.cat(out, 1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--modes", default="out"); ap.add_argument("--out", required=True)
    ap.add_argument("--model-dir"); ap.add_argument("--langs", default=",".join(LANGS)); ap.add_argument("--windows", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    m, dec, W, o, group, where = load(a.model, a)
    w2 = torch.cat([W[i:i + 8192].double().pow(2).sum(1) for i in range(0, len(W), 8192)])
    out = pathlib.Path(a.out) / a.model; out.mkdir(parents=True, exist_ok=True)
    kl16 = {r["model"]: float(r["kl16_eng"]) for r in csv.DictReader(open(RES / "2026-12-22_support/delta.csv")) if r["corpus"] == "ntrex"}[a.model]
    meta = dict(model=a.model, kl16_eng=kl16, head=o, seed=a.seed, windows=a.windows, torch=torch.__version__, device=a.device, strengths={}, gates={}, seconds={})
    for f in RES.glob(f"2026-12-22_*/data/{a.model}.*32/windows.csv"):
        e = [r for r in csv.DictReader(open(f)) if (r["corpus"], r["variant"], r["lang"], r["scheme"]) == ("ntrex", "a", "eng", "u16")]
        if e: STATE["ek"], STATE["ev"] = (math.sqrt(sum(float(r[k]) for r in e) / sum(float(r["n"]) for r in e)) for k in ("ek", "ev"))
    meta["rms_error_u16_eng"] = [STATE["ek"], STATE["ev"]]; assert STATE["ek"] < 1
    modes = a.modes.split(","); langs = a.langs.split(","); assert langs[0] == "eng"
    dev = next(dec.parameters()).device; f8 = torch.zeros(1, device=dev)

    def kl_inject(ids, kv, mid, w):
        s = lambda v: None if v is None else torch.tensor([0.0] + list(v), device=dev, dtype=torch.float32)
        STATE.update(kv=s(kv), mid=s(mid), gen=torch.Generator(device="cpu").manual_seed(a.seed * 100003 + w))
        H = hidden(dec, ids, 1 + len(kv or mid)); STATE.update(kv=None, mid=None)
        k = scored(ids, group)
        return kl_rows(H[:, k.start:k.stop], W, o)

    if "inj" in modes:                    # strength at which the mean KL of the first 4 English windows equals KL_EN(L=16)
        en = windows(where, group, "eng", 4)
        for kind in ("kv", "mid"):
            grid = np.geomspace(0.003, 0.8, 9) if kind == "mid" else np.geomspace(0.1, 8, 9)
            y = np.concatenate([kl_inject(x, list(grid) if kind == "kv" else None, list(grid) if kind == "mid" else None, 900 + i) for i, x in enumerate(en)], 1).mean(1)
            s = float(np.exp(np.interp(math.log(kl16), np.log(np.maximum.accumulate(y)), np.log(grid))))
            meta["strengths"][kind] = [s * f for f in (0.25, 0.5, 1.0, 2.0)]; meta["strengths"][kind + "_pilot"] = [list(map(float, grid)), list(map(float, y))]
            print(kind, "strength", s, "pilot", np.round(y, 5), flush=True)
    for lang in langs:
        t0 = time.time(); acc = {}
        H0 = []
        for w, ids in enumerate(windows(where, group, lang, a.windows)):
            k = scored(ids, group); tgt = torch.tensor(ids, device=dev)[k.start + 1:k.stop + 1]
            add = lambda q, v: acc.setdefault(q, []).append(np.asarray(v))
            add("window", np.full(len(k), w)); add("pos", np.arange(len(k)))
            if "out" in modes:
                h = hidden(dec, ids, 1)[0, k.start:k.stop]; H0.append(h)
                for q, v in out_stats(h, tgt, W, o, w2).items(): add(q, v)
            if "inj" in modes:
                add("n4", kl_inject(ids, meta["strengths"]["kv"], None, w).T); add("n3", kl_inject(ids, None, meta["strengths"]["mid"], w).T)
        r = {q: np.concatenate(v) for q, v in acc.items()}
        if "out" in modes:                # finite noise on the last hidden state at strengths around KL_EN(L=16)
            if lang == "eng":
                s = math.sqrt(kl16 / r["n2_rel"].mean()); meta["strengths"]["last"] = [s * f for f in (0.25, 1.0, 2.0)]
            fin = []
            for w, h in enumerate(H0):
                g = torch.Generator(device="cpu").manual_seed(a.seed * 100003 + 5000 + w)
                S = torch.tensor([0.0] + meta["strengths"]["last"], device=dev)
                fin.append(kl_rows(noisy(h[None].expand(4, -1, -1), S, g, False), W, o).T)
            r["n2_fin"] = np.concatenate(fin)
            meta["gates"][lang] = dict(first_order_vs_finite=[float(r["n2_fin"][:, j].mean() / (s_ ** 2 * r["n2_rel"].mean())) for j, s_ in enumerate(meta["strengths"]["last"])])
        np.savez_compressed(out / f"ntrex_{lang}.npz", **r)
        cols = [(q, r[q]) if r[q].ndim == 1 else None for q in r if q not in ("window", "pos")]
        flat = {q: v for c in cols if c for q, v in [c]}
        for q in ("n2_fin", "n3", "n4"):
            if q in r: flat.update({f"{q}_{j}": r[q][:, j] for j in range(r[q].shape[1])})
        with open(out / f"ntrex_{lang}.csv", "w", newline="") as f:
            wr = csv.writer(f); wr.writerow(["model", "lang", "window", "n", *flat])
            for w in range(a.windows):
                q = r["window"] == w
                wr.writerow([a.model, lang, w, int(q.sum()), *[f"{v[q].sum():.10g}" for v in flat.values()]])
        meta["seconds"][lang] = round(time.time() - t0, 1)
        if a.device == "cuda": meta["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        print(a.model, lang, len(r["window"]), "tokens", meta["seconds"][lang], "s", meta["gates"].get(lang), {q: round(float(v.mean()), 6) for q, v in flat.items()}, flush=True)


if __name__ == "__main__":
    main()
