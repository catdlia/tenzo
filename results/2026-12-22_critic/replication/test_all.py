import json, math, os, subprocess, sys, tempfile
import numpy as np, torch
import kernel as K, analyze as A
from transformers import LlamaConfig, Olmo2Config, AutoModelForCausalLM, DynamicCache
torch.set_num_threads(2)

# --- quantizer: hand-computed values
x = torch.zeros(1, 1, 1, 64); x[..., :32] = torch.linspace(0, 31, 32); x[..., 32:] = 5.0
q = K.quantize(x, torch.tensor([[[[3.]]]]), 32)[0, 0, 0]          # grid 0, 15.5, 31; constant group kept
assert q[:32].tolist() == [0.] * 8 + [15.5] * 16 + [31.] * 8, q[:32].tolist()
assert (q[32:] == 5).all()
def naive_group(v, L):
    lo, hi = min(v), max(v); st = (hi - lo) / (L - 1)
    return [min((lo + i * st for i in range(L)), key=lambda g: abs(g - a)) for a in v]
torch.manual_seed(0); y = torch.randn(2, 1, 1, 64)
qq = K.quantize(y, torch.tensor([8., 16.]).view(-1, 1, 1, 1), 32)
for r, L in enumerate((8, 16)):
    v = y[r, 0, 0].double().tolist()
    assert np.allclose(naive_group(v[:32], L) + naive_group(v[32:], L), qq[r, 0, 0].numpy(), atol=1e-5)
    assert len(set(np.round(qq[r, 0, 0, :32].numpy(), 5))) <= L
u = torch.rand(2000, 1, 1, 32); e = (K.quantize(u, torch.tensor([64.]).view(1, 1, 1, 1), 32) - u).pow(2).mean()
st2 = ((u.amax(-1) - u.amin(-1)) / 63).pow(2).mean() / 12 * 30 / 32
print("quantizer mse / (step^2/12, 30 inner points): %.4f" % (e / st2)); assert abs(e / st2 - 1) < .03
# --- rotation: element-wise definition S_ij = (-1)^popcount(i&j), signs scale columns
s = K.SIGNS_A[64]; H = K.rotation(s)
assert all(abs(H[i, j].item() - (-1) ** bin(i & j).count("1") * s[j] / 8) < 1e-7 for i in range(64) for j in range(64))
for d in (64, 128): assert K.SIGNS_A[d] == json.load(open("signs_%d.json" % d))
# --- delta
f = lambda c, k: {L: c * L ** -k for L in (8, 16, 32, 64)}
for n in ([8, 16, 32], [8, 16, 32, 64]):
    d, ex = A.delta(f(1, 2), f(1.5, 2), n, 16); assert abs(d - math.log2(1.5) / 2) < 1e-12 and not ex
    d, ex = A.delta(f(1, 2), f(1, 2), n, 16); assert d == 0 and not ex
    d, ex = A.delta(f(1, 2), f(.5, 2), n, 8); assert abs(d + .5) < 1e-12 and ex
d, ex = A.delta(f(1, 2), f(9, 2), [8, 16, 32], 16); assert abs(d - math.log2(9) / 2) < 1e-12 and ex
assert A.crossing([0, 1, 2, 3], [2, 0, 2, 0], 1) == (2.5, False)
assert A.crossing([0, 1, 2], [2, 0, .5], 1) == (.5, False)
assert math.isnan(A.crossing([0, 1], [1, 2], 5)[0])
print("quantizer, rotation, delta: ok")

# --- independent reference: token-by-token decoding, KV quantized by a plain loop when written to the cache
class QCache(DynamicCache):
    def update(self, k, v, layer_idx, *a, **kw):
        def f(x):
            o = x.clone()
            for h in range(x.shape[1]):
                for t in range(x.shape[2]):
                    r = (x[0, h, t].double() @ self.H).tolist(); g = []
                    for i in range(0, len(r), 32): g += naive_group(r[i:i + 32], self.L)
                    o[0, h, t] = (torch.tensor(g, dtype=torch.float64) @ self.H.T).float()
            return o
        return super().update(f(k), f(v), layer_idx, *a, **kw)

tmp = tempfile.mkdtemp(dir=".")
for name, C, hd, key in (("llama", LlamaConfig, 64, "eurollm"), ("olmo2", Olmo2Config, 128, "olmo2")):
    torch.manual_seed(1)
    c = C(vocab_size=500, hidden_size=4 * hd, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
          num_key_value_heads=2, max_position_embeddings=1024, bos_token_id=1, eos_token_id=2, pad_token_id=None,
          tie_word_embeddings=False)
    m = AutoModelForCausalLM.from_config(c).float()
    for p in m.parameters():
        if p.dim() == 2: p.mul_(8)          # sharper outputs than at init
    path = os.path.join(tmp, name); m.save_pretrained(path)
    out = os.path.join(tmp, "out_" + name)
    env = dict(os.environ, KVBLIND_OVERRIDE=json.dumps(dict(model=key, path=path, ids_mod=500, max_windows=4, out=out)))
    r = subprocess.run([sys.executable, "kernel.py"], env=env, capture_output=True, text=True)
    print(r.stdout); print(r.stderr[-1500:] if r.returncode else ""); assert r.returncode == 0
    z = np.load(os.path.join(out, "tokens_%s_eng.npz" % key))
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="eager")
    K.CONFIG.update(model=key, ids_mod=500, max_windows=4); ids = K.load_ids("eng")[0]
    assert ids[2:] == z["target"][z["window"] == 0].tolist(); ids = ids[:40]
    fp = torch.log_softmax(m(input_ids=torch.tensor([ids])).logits[0].double(), -1)
    for run, sg in (("A", z["signs_a"]), ("B", z["signs_b"])):
        for L in (8, 64):
            cache = QCache(); cache.H = K.rotation(sg.tolist()).double(); cache.L = L
            lg = torch.cat([m(input_ids=torch.tensor([[t]]), past_key_values=cache, use_cache=True).logits[0] for t in ids])
            lq = torch.log_softmax(lg.double(), -1); kl = (fp.exp() * (fp - lq)).sum(-1)[1:-1].numpy()
            mine = z["kl"][list(z["schemes"]).index("%s_u%d" % (run, L))][:len(kl)]
            rel = np.abs(mine / kl - 1).max(); print(name, run, L, "max rel. diff of KL vs token-by-token: %.2e  (KL %.2e)" % (rel, kl.mean()))
            assert rel < 2e-2 and abs(mine.sum() / kl.sum() - 1) < 2e-3
    r = subprocess.run([sys.executable, "analyze.py", out, "--csv", os.path.join(out, "delta.csv")], capture_output=True, text=True)
    print(r.stdout[-900:], r.stderr); assert r.returncode == 0
import shutil; shutil.rmtree(tmp)
print("ALL OK")
