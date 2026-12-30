"""Long-only, fully invested portfolio construction. Every function returns weights."""
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform


def _solve(objective, n, max_weight, jac=None):
    if max_weight * n < 1:
        raise ValueError("max_weight is too small for the weights to sum to 1")
    res = minimize(objective, np.full(n, 1 / n), jac=jac, method="SLSQP",
                   bounds=[(0, max_weight)] * n,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   options={"maxiter": 500, "ftol": 1e-10})
    if not res.success:
        raise RuntimeError(f"optimiser failed: {res.message}")
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def equal_weight(mu, cov, **_):
    return np.full(len(cov), 1 / len(cov))


def min_variance(mu, cov, max_weight=1.0):
    scale = np.trace(cov) / len(cov)  # keeps the objective near 1 for the solver
    c = cov / scale
    return _solve(lambda w: w @ c @ w, len(c), max_weight, lambda w: 2 * c @ w)


def max_sharpe(mu, cov, max_weight=1.0, rf=0.0):
    if np.max(mu) <= rf:  # no asset beats cash, so the ratio is not meaningful
        return min_variance(mu, cov, max_weight)
    return _solve(lambda w: -(w @ mu - rf) / np.sqrt(w @ cov @ w), len(cov), max_weight)


def mean_variance(mu, cov, risk_aversion=2.5, max_weight=1.0):
    return _solve(lambda w: 0.5 * risk_aversion * w @ cov @ w - w @ mu, len(cov), max_weight,
                  lambda w: risk_aversion * cov @ w - mu)


def risk_contributions(w, cov):
    """Share of portfolio variance from each asset; sums to 1."""
    return w * (cov @ w) / (w @ cov @ w)


def risk_parity(mu, cov, **_):
    """Equal risk contribution via the convex problem min 0.5 x'Cx - mean(log x)."""
    n = len(cov)
    c = cov / (np.trace(cov) / n)
    res = minimize(lambda x: 0.5 * x @ c @ x - np.log(x).mean(), 1 / np.sqrt(np.diag(c)),
                   jac=lambda x: c @ x - 1 / (n * x), method="L-BFGS-B",
                   bounds=[(1e-8, None)] * n, options={"ftol": 1e-14, "gtol": 1e-9})
    return res.x / res.x.sum()


def hierarchical_risk_parity(mu, cov, **_):
    """Lopez de Prado (2016): cluster, order by similarity, split risk recursively."""
    sd = np.sqrt(np.diag(cov))
    corr = np.clip(cov / np.outer(sd, sd), -1, 1)
    dist = np.sqrt(0.5 * (1 - corr))
    # Cluster on distances between columns of the distance matrix, as in the paper.
    d2 = np.sqrt(((dist[:, :, None] - dist[:, None, :]) ** 2).sum(axis=0))
    np.fill_diagonal(d2, 0)
    order = leaves_list(linkage(squareform(d2, checks=False), "single"))

    def cluster_var(idx):
        c = cov[np.ix_(idx, idx)]
        ivp = 1 / np.diag(c)
        ivp /= ivp.sum()
        return ivp @ c @ ivp

    w, stack = np.ones(len(cov)), [order]
    while stack:
        items = stack.pop()
        if len(items) < 2:
            continue
        left, right = items[:len(items) // 2], items[len(items) // 2:]
        vl, vr = cluster_var(left), cluster_var(right)
        w[left] *= vr / (vl + vr)
        w[right] *= vl / (vl + vr)
        stack += [left, right]
    return w / w.sum()
