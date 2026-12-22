"""Tiny random models: gates of noise_measure.py. python selftest_noise.py SCRATCH model[,model]"""
import sys, pathlib, json, math, numpy as np, torch, subprocess
import noise_measure as N
from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig, Gemma2Config, GraniteConfig, Olmo2Config, Qwen3Config
D = pathlib.Path(sys.argv[1]); torch.set_num_threads(1)
V = 300; base = dict(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
C = {"granite-3.3-2b": GraniteConfig(**base, logits_scaling=8.0, attention_multiplier=0.015), "gemma-2-2b-it": Gemma2Config(**base, head_dim=16, final_logit_softcapping=30.0, query_pre_attn_scalar=16),
     "olmo-2-1b": Olmo2Config(**base), "qwen3-1.7b": Qwen3Config(**base, head_dim=16), "tinyllama-1.1b": LlamaConfig(**base)}
real, args = N.windows, sys.argv[2]
N.windows = lambda where, g, l, n: [[i % V for i in x][:60 + 5 * k] for k, x in enumerate(real(where, g, l, n))]
for name in args.split(","):
    c = C[name]
    torch.manual_seed(1); m = AutoModelForCausalLM.from_config(c)
    for p in m.parameters(): p.data *= 3 if p.dim() > 1 else 1
    m = m.eval(); d = D / name; m.save_pretrained(d)
    sys.argv = ["x", "--model", name, "--modes", "out,inj", "--out", str(D / "out"), "--model-dir", str(d), "--langs", "eng,ukr", "--windows", "3", "--device", "cpu"]
    N.main()
    ids = N.windows(N.T[name][3], N.T[name][2], "eng", 3)[2]; k = N.scored(ids, N.T[name][2])
    e = AutoModelForCausalLM.from_pretrained(d, attn_implementation="eager", dtype=torch.float32).eval()
    with torch.no_grad(): lp = torch.log_softmax(e(torch.tensor([ids])).logits[0].double(), -1)
    ref = lp[list(k)].gather(1, torch.tensor(ids)[k.start + 1:k.stop + 1, None])[:, 0].numpy()
    z = np.load(D / f"out/{name}/ntrex_eng.npz"); q = z["window"] == 2
    print(name, "max|dlp| vs own forward", np.abs(z["lp_fp"][q] - ref).max(), "n3", z["n3"].mean(0), "n4", z["n4"].mean(0), "min KL", z["n4"].min())
