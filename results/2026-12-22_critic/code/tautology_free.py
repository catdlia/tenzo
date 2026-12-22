"""C2, checks on existing data: T1 (dh_rel, ek, ev parts), T2 (disjoint windows), T3 (one permutation of the languages for all models). python tautology_free.py -> ../tautology_free.json"""
import itertools, json
import numpy as np
import crit as K
from variants import table, delta, preds
def main(nb=10000):
    T = table(); C = K.draws(nb); R = {}
    nll, tok = preds(T, K.NEW); D = delta(T, K.NEW, C)[0]
    s, loo = K.slope(D, [nll, tok], K.NEW); R["D6"] = dict(slope=s.tolist(), loo=loo, by=list(K.NEW))
    D12 = delta(T, K.LEVEL12, C)[0]; R["level12"] = K.fam_boot(D12.mean(1), K.LEVEL12); R["level6"] = K.fam_boot(D.mean(1), K.NEW)
    # T1: half log2 of the ratio of the mean relative error, language against English, at L = 16
    for f in ("kl", "dh", "ek", "ev"):
        def part(ms):
            g = lambda m, l: (C @ T[m]["a", l, "", "u16"][f]) / (C @ T[m]["a", l, "", "u16"]["n"])
            return np.stack([[0.5 * np.log2(g(m, l) / g(m, "eng")) for l in K.LANGS] for m in ms])
        P6, P12 = part(K.NEW), part(K.LEVEL12)
        R["T1_" + f] = dict(slope=K.slope(P6, [nll, tok], K.NEW)[0].tolist(), slope_language=K.slope(P6, [nll, tok], K.NEW, True)[0].tolist(), level12=K.fam_boot(P12.mean(1), K.LEVEL12), level6=K.fam_boot(P6.mean(1), K.NEW))
    # T2: NLL (and tokens) from one half of the windows, delta from the other
    odd, even = np.arange(1, 32, 2), np.arange(0, 32, 2); h = []
    for a, b in ((odd, even), (even, odd)):
        n2, t2 = preds(T, K.NEW, windows=a); h.append(K.slope(delta(T, K.NEW, K.draws(nb, keep=b, seed=0))[0], [n2, t2], K.NEW, full=True)[:, 0])
    m = (h[0] + h[1]) / 2; R["T2_halves"] = dict(points=[float(h[0][0]), float(h[1][0])], mean=[float(m[0]), *map(float, np.percentile(m[1:], [2.5, 97.5]))])
    # T3
    Z = np.stack([nll, tok], -1); Z = Z - Z.mean(1, keepdims=True); A = np.linalg.inv(np.einsum("mli,mlj->ij", Z, Z)); Y = D[..., 0] - D[..., 0].mean(1, keepdims=True)
    f = lambda y: float((np.einsum("mli,ml->i", Z, y) @ A)[0])
    p = np.array([f(Y[:, list(q)]) for q in itertools.permutations(range(7))])
    R["T3"] = dict(slope=f(Y), p=float((p >= f(Y) - 1e-12).mean()), n=len(p))
    (K.HERE / "tautology_free.json").write_text(json.dumps(R, indent=1)); print(json.dumps(R, indent=1))
if __name__ == "__main__":
    main()
