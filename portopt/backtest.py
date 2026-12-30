"""Walk-forward backtest with drifting weights and trading costs."""
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

DAYS = 252


def estimate(window: pd.DataFrame):
    """Annualised mean and Ledoit-Wolf shrunk covariance."""
    return window.mean().to_numpy() * DAYS, LedoitWolf().fit(window).covariance_ * DAYS


def walk_forward(returns: pd.DataFrame, strategy, lookback=504, cost_bps=10):
    """Rebalance on the first trading day of each month using only earlier data.

    `strategy(window)` returns target weights. Cost is charged per unit traded.
    Returns daily net returns, target weights and turnover at each rebalance.
    """
    if len(returns) <= lookback:
        raise ValueError("not enough history for the lookback window")
    R = returns.to_numpy()
    months = returns.index.to_period("M")
    held = np.zeros(R.shape[1])
    net, weights, turnover = [], {}, {}
    for t in range(lookback, len(R)):
        cost = 0.0
        if t == lookback or months[t] != months[t - 1]:
            target = np.asarray(strategy(returns.iloc[t - lookback:t]))
            traded = np.abs(target - held).sum()
            cost = traded * cost_bps / 1e4
            held = target
            weights[returns.index[t]], turnover[returns.index[t]] = target, traded
        gross = held @ R[t]
        net.append((1 - cost) * (1 + gross) - 1)
        held = held * (1 + R[t]) / (1 + gross)
    return (pd.Series(net, index=returns.index[lookback:]),
            pd.DataFrame(weights, index=returns.columns).T, pd.Series(turnover))


def summary(r: pd.Series, turnover: pd.Series | None = None):
    wealth = (1 + r).cumprod()
    peak = wealth.cummax().clip(lower=1.0)
    out = {"cagr": wealth.iloc[-1] ** (DAYS / len(r)) - 1, "vol": r.std() * DAYS**0.5,
           "sharpe_rf0": r.mean() / r.std() * DAYS**0.5, "max_drawdown": (wealth / peak - 1).min()}
    if turnover is not None:
        out["annual_turnover"] = turnover.iloc[1:].sum() / (len(r) / DAYS)
    return out


def sharpe_diff_ci(a: pd.Series, b: pd.Series, n_boot=2000, block=21, seed=0):
    """95% block-bootstrap interval for the annualised Sharpe of a minus b."""
    x = np.column_stack([a, b])
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(x) - block + 1, (n_boot, len(x) // block))
    diffs = []
    for s in starts:
        y = x[(s[:, None] + np.arange(block)).ravel()]
        sr = y.mean(0) / y.std(0, ddof=1) * DAYS**0.5
        diffs.append(sr[0] - sr[1])
    return tuple(np.quantile(diffs, [0.025, 0.975]))
