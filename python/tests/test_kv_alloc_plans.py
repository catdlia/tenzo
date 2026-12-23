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
    sens = {x: fake(rng, 0 if x == "eng" else 5) for x in p.LANGS}
    out = p.build(sens, sens)
    assert out["*"]["E@4"]["K"][0] == max(out["*"]["E@4"]["K"])
    assert out["ukr"]["X@4"]["K"][5] == max(out["ukr"]["X@4"]["K"]) > out["*"]["E@4"]["K"][5]
    assert out["*"]["uni@3"]["K"] == [4] * 6 and out["*"]["uni@4"]["V"] == [8] * 6


def test_random_plans_keep_the_budget():
    for b in p.BUDGETS:
        for q in p.random_plans(56, b):
            assert np.mean([p.PRICES[j] for j in q]) == b


def write(path, base):
    """Additive truth a_e / (L - 1)^2 with one costly element (K1)."""
    a = np.array([0.1, 9.0, 0.13, 0.37, 0.05, 0.6])      # distinct: ties would be decided by rounding
    f = lambda e, level: a[e] / (level - 1) ** 2
    total = sum(f(e, base) for e in range(6)) if base else 0
    rows = ["corpus,lang,scheme,window,n,kl_sum,n_eq,kl_sum_eq"]
    for w in range(16):
        if base:
            rows.append(f"ntrex,eng,base,{w},10,{total * 10},5,{total * 5}")
        for e in range(6):
            for level in (p.alloc.LEVELS if base else p.alloc.MEASURED):
                if level != base:
                    v = total - (f(e, base) if base else 0) + f(e, level)
                    rows.append(f"ntrex,eng,{'KV'[e // 3]}{e % 3}:{level},{w},10,{v * 10},5,{v * 5}")
    path.write_text("\n".join(rows) + "\n")


def test_fallback_from_a_uniform_base_finds_the_same_plan(tmp_path):
    write(tmp_path / "a.csv", 0)
    write(tmp_path / "b.csv", 8)
    plans = [p.alloc.allocate(p.table(*p.load(tmp_path / f, eq, base), range(16)), p.PRICES, 4) for f, base in (("a.csv", 0), ("b.csv", 8)) for eq in (False, True)]
    assert plans[0] == plans[1] == plans[2] == plans[3]
    assert plans[0][1] > p.PRICES.index(4)


def test_first_stage_has_the_same_plans_as_the_full_one():
    rng = np.random.default_rng(1)
    sens = {x: fake(rng, i) for i, x in enumerate(p.LANGS)}
    full, first = p.build(sens, sens), p.build_first(sens, sens)
    for x, group in first.items():
        for name, plan in group.items():
            assert plan == full[x][name], (x, name)


def test_simple_baseline_keeps_the_budget():
    s = p.build_simple(fake(np.random.default_rng(3), 0))["*"]
    price = dict(zip(p.alloc.LEVELS, p.PRICES))
    for name, plan in s.items():
        assert np.mean([price[x] for x in plan["K"] + plan["V"]]) <= p.REMEDY + 1e-9, name
    assert s["K0@5"]["K"][0] == max(p.alloc.LEVELS)


def test_mix_plans_have_equal_volume_and_leave_the_target_out():
    rng = np.random.default_rng(4)
    eq = {x: fake(rng, i) for i, x in enumerate(p.FIRST)}
    a = p.build_mix(eq)
    eq["ukr"] = (eq["ukr"][0] * rng.lognormal(0, 1, eq["ukr"][0].shape), eq["ukr"][1])
    b = p.build_mix(eq)
    assert a["*"]["E@5"] == b["*"]["E@5"] and a["ukr"]["Nq@5"] == b["ukr"]["Nq@5"] and a["ukr"]["N@5"] == b["ukr"]["N@5"]
    assert a["ukr"]["Xq@5"] != b["ukr"]["Xq@5"]
    same = p.build_mix({x: eq["eng"] for x in p.FIRST})
    assert same["*"]["Mq@5"] == same["*"]["E@5"] == same["ukr"]["Nq@5"]


def test_far_plans_use_no_slavic_language():
    rng = np.random.default_rng(5)
    eq = {x: fake(rng, i) for i, x in enumerate(p.LANGS)}
    a = p.build_far(eq)
    assert a["*"]["E@5"] == p.build_mix(eq)["*"]["E@5"] and a["ukr"] == {"Xq@5": p.build_mix(eq)["ukr"]["Xq@5"]}
    for x in ("ukr", "pol", "ces", "bul"):
        eq[x] = eq["eng"]
    assert p.build_far(eq)["*"] == a["*"]


def test_low_plan_is_not_larger_than_the_recipe():
    import kv_alloc_low as low

    t = np.ones((8, 3)) * [0.02, 0.01, 0.001]
    t[0] = [1.0, 0.9, 0.0]
    plan, promise = low.choose(t)                 # everything is in the keys of layer 0 and only q8_0 repairs them: the recipe itself
    assert plan == dict(K=["q8_0", "q4_0", "q4_0", "q4_0"], V=["q4_0"] * 4) and abs(promise) < 1e-12
    t[0] = [1.0, 0.1, 0.09]                       # q5_0 is nearly as good: three more elements for the same bytes
    plan, promise = low.choose(t)
    assert sorted(plan["K"] + plan["V"]) == ["q4_0"] * 4 + ["q5_0"] * 4 and plan["K"][0] == "q5_0" and promise > 0
