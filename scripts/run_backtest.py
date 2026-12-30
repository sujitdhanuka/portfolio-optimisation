"""Compare allocation methods out of sample on nine liquid ETFs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from portopt import optimizers as opt
from portopt.backtest import estimate, sharpe_diff_ci, summary, walk_forward
from portopt.black_litterman import implied_returns, posterior_returns

ROOT = Path(__file__).resolve().parents[1]
# Illustrative policy mix used as the Black-Litterman prior, not true market weights.
POLICY = {"SPY": .30, "EFA": .15, "EEM": .10, "TLT": .05, "IEF": .15,
          "LQD": .10, "GLD": .05, "VNQ": .05, "DBC": .05}
CAP = 0.40


def plain(fn, **kw):
    return lambda window: fn(*estimate(window), **kw)


def black_litterman(window):
    """Views: each asset's trailing-year return, held with 25% confidence."""
    _, cov = estimate(window)
    prior = implied_returns(cov, np.array([POLICY[c] for c in window.columns]))
    view = window.iloc[-252:].mean().to_numpy() * 252
    mu = posterior_returns(cov, prior, np.eye(len(cov)), view, 0.25)
    return opt.mean_variance(mu, cov, max_weight=CAP)


STRATEGIES = {
    "Equal weight": plain(opt.equal_weight),
    "Min variance": plain(opt.min_variance, max_weight=CAP),
    "Max Sharpe": plain(opt.max_sharpe, max_weight=CAP),
    "Risk parity": plain(opt.risk_parity),
    "HRP": plain(opt.hierarchical_risk_parity),
    "Black-Litterman": black_litterman,
}


def load(csv):
    if csv:
        return pd.read_csv(csv, index_col=0, parse_dates=True)[list(POLICY)]
    import yfinance as yf
    px = yf.download(list(POLICY), start="2007-01-01", end="2025-12-31", auto_adjust=True, progress=False)
    return px["Close"][list(POLICY)].dropna()


ap = argparse.ArgumentParser()
ap.add_argument("--csv", help="use local prices instead of downloading")
ap.add_argument("--cost-bps", type=float, default=10)
args = ap.parse_args()

returns = load(args.csv).pct_change().dropna()
runs = {k: walk_forward(returns, f, cost_bps=args.cost_bps) for k, f in STRATEGIES.items()}
base = runs["Equal weight"][0]
rows = []
for name, (r, _, turnover) in runs.items():
    row = {"strategy": name, **summary(r, turnover)}
    if name != "Equal weight":
        row["sharpe_diff_low"], row["sharpe_diff_high"] = sharpe_diff_ci(r, base)
    rows.append(row)
table = pd.DataFrame(rows).round(3)
table.to_csv(ROOT / "results/backtest.csv", index=False)
print(f"{base.index[0].date()} to {base.index[-1].date()}\n{table.to_string(index=False)}")

COLORS = ["#6b7280", "#2a78d6", "#d9592c", "#1a9a6c", "#8a5cd1", "#c79a10"]
fig, ax = plt.subplots(figsize=(10, 5))
for (name, (r, _, _)), color in zip(runs.items(), COLORS):
    ax.plot((1 + r).cumprod(), label=name, color=color, lw=1.4)
ax.set_yscale("log")
ax.set_yticks([1, 1.5, 2, 3], ["1.0", "1.5", "2.0", "3.0"])
ax.minorticks_off()
ax.set(title="Growth of 1, net of costs (log scale)")
ax.legend(frameon=False, ncol=3)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "results/growth.png", dpi=130)
