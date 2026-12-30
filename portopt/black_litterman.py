"""Black-Litterman: blend equilibrium returns with uncertain views."""
import numpy as np


def implied_returns(cov, market_weights, risk_aversion=2.5):
    """Returns at which `market_weights` would be the optimal portfolio."""
    return risk_aversion * cov @ market_weights


def posterior_returns(cov, prior, P, q, confidence, tau=0.05):
    """Posterior mean for views P mu = q.

    `confidence` is per view in (0, 1]. Omega = (1/c - 1) * diag(P tau C P'), so a
    single view at 1 is matched exactly and one near 0 is ignored (Idzorek style).
    """
    P, q = np.atleast_2d(P), np.atleast_1d(q)
    c = np.broadcast_to(np.asarray(confidence, float), q.shape)
    if np.any((c <= 0) | (c > 1)):
        raise ValueError("confidence must be in (0, 1]")
    tc = tau * cov
    view_var = P @ tc @ P.T
    omega = np.diag((1 / c - 1) * np.diag(view_var))
    return prior + tc @ P.T @ np.linalg.solve(view_var + omega, q - P @ prior)
