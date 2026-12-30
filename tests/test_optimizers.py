import numpy as np
import pytest

from portopt import optimizers as opt
from portopt.black_litterman import implied_returns, posterior_returns


@pytest.fixture
def problem():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(60, 6)) * np.linspace(0.05, 0.3, 6)
    return rng.uniform(0.02, 0.12, 6), np.cov(a.T)


ALL = [opt.equal_weight, opt.min_variance, opt.max_sharpe, opt.risk_parity,
       opt.hierarchical_risk_parity, opt.mean_variance]


@pytest.mark.parametrize("fn", ALL)
def test_weights_valid(fn, problem):
    w = fn(*problem)
    assert w.sum() == pytest.approx(1)
    assert (w >= 0).all()


def test_two_asset_min_variance_closed_form():
    cov = np.array([[0.04, 0.006], [0.006, 0.09]])
    expected = (0.09 - 0.006) / (0.04 + 0.09 - 0.012)
    assert opt.min_variance(None, cov)[0] == pytest.approx(expected, abs=1e-5)


def test_optimisers_beat_random_portfolios(problem):
    mu, cov = problem
    rand = np.random.default_rng(1).dirichlet(np.ones(6), 5000)
    var = np.einsum("ij,jk,ik->i", rand, cov, rand)
    w = opt.min_variance(mu, cov)
    assert w @ cov @ w <= var.min() + 1e-9
    s = opt.max_sharpe(mu, cov)
    assert s @ mu / np.sqrt(s @ cov @ s) >= (rand @ mu / np.sqrt(var)).max() - 1e-6


def test_risk_parity_equalises_risk(problem):
    mu, cov = problem
    rc = opt.risk_contributions(opt.risk_parity(mu, cov), cov)
    assert rc == pytest.approx(np.full(6, 1 / 6), abs=1e-4)


def test_hrp_is_inverse_variance_for_two_assets():
    w = opt.hierarchical_risk_parity(None, np.diag([0.01, 0.04]))
    assert w == pytest.approx([0.8, 0.2])


def test_weight_cap(problem):
    assert opt.max_sharpe(*problem, max_weight=0.25).max() <= 0.25 + 1e-6
    with pytest.raises(ValueError):
        opt.min_variance(*problem, max_weight=0.1)


def test_black_litterman(problem):
    _, cov = problem
    mkt = np.array([.3, .2, .2, .1, .1, .1])
    prior = implied_returns(cov, mkt)
    assert opt.mean_variance(prior, cov) == pytest.approx(mkt, abs=1e-3)
    P = np.eye(6)[:1]
    q = [prior[0] + 0.05]
    assert posterior_returns(cov, prior, P, q, 1.0)[0] == pytest.approx(q[0])
    assert posterior_returns(cov, prior, P, q, 0.5)[0] == pytest.approx(prior[0] + 0.025)
    assert posterior_returns(cov, prior, P, prior[:1], 0.5) == pytest.approx(prior)
