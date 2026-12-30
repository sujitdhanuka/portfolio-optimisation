import numpy as np
import pandas as pd
import pytest

from portopt.backtest import sharpe_diff_ci, summary, walk_forward


@pytest.fixture
def returns():
    idx = pd.bdate_range("2020-01-01", periods=400)
    return pd.DataFrame(np.random.default_rng(0).normal(0.0005, 0.01, (400, 3)), idx, list("abc"))


def momentum(window):
    return np.eye(3)[window.sum().to_numpy().argmax()]


def test_no_lookahead(returns):
    a, _, _ = walk_forward(returns, momentum, lookback=100)
    changed = returns.copy()
    changed.iloc[300:] *= -3
    b, _, _ = walk_forward(changed, momentum, lookback=100)
    pd.testing.assert_series_equal(a.iloc[:200], b.iloc[:200])


def test_single_asset_matches_buy_and_hold(returns):
    r, _, turnover = walk_forward(returns, lambda w: np.array([1, 0, 0]), lookback=100, cost_bps=0)
    assert np.allclose(r, returns["a"].iloc[100:])
    assert turnover.iloc[1:].sum() == pytest.approx(0)


def test_costs_reduce_returns(returns):
    free, _, _ = walk_forward(returns, momentum, lookback=100, cost_bps=0)
    paid, _, _ = walk_forward(returns, momentum, lookback=100, cost_bps=50)
    assert (1 + paid).prod() < (1 + free).prod()


def test_summary_and_ci(returns):
    assert summary(pd.Series([-0.5, 1.0, 0.0]))["max_drawdown"] == pytest.approx(-0.5)
    assert sharpe_diff_ci(returns["a"], returns["a"], n_boot=50) == pytest.approx((0, 0))
