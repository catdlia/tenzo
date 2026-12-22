import itertools

import numpy as np
import pytest

from tenzo.kv import alloc

PRICES = [alloc.price(x) for x in alloc.LEVELS]


def test_prices_include_overhead():
    assert PRICES == [2, 3, 4, 5, 6, 7, 9]


@pytest.mark.parametrize("seed", range(20))
def test_allocate_equals_brute_force(seed):
    rng = np.random.default_rng(seed)
    n, prices = 5, [2, 3, 4, 5, 7]
    kl = np.sort(rng.lognormal(0, 2, (n, len(prices))), axis=1)[:, ::-1]
    budget = rng.choice([2, 2.6, 3, 4, 4.4, 7])
    plans = [q for q in itertools.product(range(len(prices)), repeat=n) if sum(prices[j] for j in q) <= budget * n + 1e-9]
    want = min(sum(kl[e, j] for e, j in enumerate(q)) for q in plans)
    got = alloc.allocate(kl, prices, budget)
    assert alloc.mean_price(got, prices) <= budget + 1e-9
    assert sum(kl[e, j] for e, j in enumerate(got)) == pytest.approx(want, rel=1e-12)


def test_non_integer_prices_of_the_engine():
    kl = np.array([[9.0, 5.0, 0.1], [1.0, 0.9, 0.8], [1.0, 0.9, 0.8], [1.0, 0.9, 0.8]])
    plan = alloc.allocate(kl, [4.5, 5.5, 8.5], 5.5, unit=0.5)
    assert plan == [2, 0, 0, 0]


def test_ties_prefer_the_cheaper_plan():
    assert alloc.allocate(np.ones((3, 2)), [2, 3], 3) == [0, 0, 0]


def test_impossible_budget_is_refused():
    with pytest.raises(ValueError, match="cheapest option"):
        alloc.allocate(np.ones((4, 2)), [4.5, 8.5], 4, unit=0.5)


def test_complete_is_exact_on_a_power_law():
    law = lambda ls: np.array([[3.0 * (x - 1) ** -2.0 for x in ls]])
    assert np.allclose(alloc.complete(law(alloc.MEASURED)), law(alloc.LEVELS))


def test_split_plan_respects_the_budget():
    kl = np.vstack([np.tile([8, 4, 1, .1], (3, 1)), np.tile([.4, .3, .2, .1], (3, 1))])
    plan = alloc.split_plan(kl, [2, 3, 4, 5], 3)
    assert plan == [2] * 3 + [0] * 3
