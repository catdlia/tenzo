import pathlib
import sys

import numpy as np

sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[2] / x) for x in ("scripts", "python")]
import kv_alloc_plans as p  # noqa: E402


def fake(rng, hot):
    s = np.full(12, 0.01)
    s[hot] = 1.0
    return rng.lognormal(0, 0.05, (16, 12, 1)) * s[None, :, None] * 100 * np.array([(x - 1.0) ** -2 for x in p.alloc.MEASURED]), np.full(16, 100.0)


def test_own_plan_protects_the_own_layer():
    rng = np.random.default_rng(0)
    out = p.build({x: fake(rng, 0 if x == "eng" else 5) for x in p.LANGS})
    assert out["*"]["E@4"]["K"][0] == max(out["*"]["E@4"]["K"])
    assert out["ukr"]["X@4"]["K"][5] == max(out["ukr"]["X@4"]["K"]) > out["*"]["E@4"]["K"][5]
    assert out["*"]["uni@3"]["K"] == [4] * 6 and out["*"]["uni@4"]["V"] == [8] * 6


def test_random_plans_keep_the_budget():
    for b in p.BUDGETS:
        for q in p.random_plans(56, b):
            assert np.mean([p.PRICES[j] for j in q]) == b
