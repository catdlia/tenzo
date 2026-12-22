"""The whole chain sensitivities -> plans -> verdicts on six synthetic models whose truth is known: KL = sum a_e / (L - 1)^2 per token."""
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[2] / x) for x in ("scripts", "python")]
import kv_alloc_plans as P  # noqa: E402
import kv_alloc_verdicts as V  # noqa: E402

HEAD = "corpus,lang,scheme,window,n,kl_sum,n_eq,kl_sum_eq\n"


def world(root, language_effect, seed=0):
    rng = np.random.default_rng(seed)
    names = list(V.P.LANGS)
    for m in range(6):
        d = root / f"m{m}"
        d.mkdir()
        common = rng.normal(0, 1.5, 24)
        a = {x: np.exp(common + language_effect * rng.normal(0, 1, 24)) * (1 if x == "eng" else 1.4) for x in names}
        kl = lambda x, lv: float((a[x] / (np.asarray(lv, float) - 1) ** 2).sum())
        noise = lambda: rng.lognormal(0, 0.03)
        for x in names:
            rows = [f"ntrex,{x},{'KV'[e // 12]}{e % 12}:{lv},{w},100,{100 * v},50,{50 * v}" for w in range(16) for e in range(24) for lv in P.alloc.MEASURED
                    for v in [a[x][e] / (lv - 1) ** 2 * noise()]]
            (d / f"sens_ntrex_{x}.csv").write_text(HEAD + "\n".join(rows) + "\n")
        plans = P.build(*({x: P.load(d / f"sens_ntrex_{x}.csv", eq) for x in names} for eq in (False, True)))
        for x in names:
            for tag, corpus, wins in (("cal", "ntrex", 1), ("test", "ntrex", 2), ("test", "flores", 2)):
                rows = [f"{corpus},{x},{k},{w},100,{100 * kl(x, p['K'] + p['V'])},50,1" for k, p in {**plans["*"], **plans[x]}.items() for w in range(wins)]
                (d / f"{tag}_{corpus}_{x}.csv").write_text(HEAD + "\n".join(rows) + "\n")


def run(root, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["v", "--data", str(root / "d"), "--out", str(root / "v.json")])
    V.main()
    return json.loads((root / "v.json").read_text())


@pytest.mark.parametrize("effect,m2,m4", [(0.0, "english is enough", "confirmed"), (1.0, "confirmed", "refuted")])
def test_known_worlds(tmp_path, monkeypatch, effect, m2, m4):
    (tmp_path / "d").mkdir()
    world(tmp_path / "d", effect)
    r = run(tmp_path, monkeypatch)
    assert r["final"]
    for b in ("3", "4"):
        assert r["budgets"][b]["all"]["M1"] == "confirmed"
        assert r["budgets"][b]["all"]["M2"] == m2
        g = r["numbers"]["m0"][b]["pairs"]["ukr"]["G"]
        assert g["X"] > g["R0"] and g["X"] > 0
        assert 0 < r["numbers"]["m0"][b]["pairs"]["ukr"]["premium_bits"] < 6
    assert r["M4"]["all"]["verdict"] == m4
    rows = (tmp_path / "G.csv").read_text().splitlines()
    assert len(rows) == 1 + 6 * 3 * 7 * 7 and "m0,ukr,5,E," in "\n".join(rows)
