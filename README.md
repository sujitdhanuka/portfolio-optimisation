# Portfolio Optimisation

[![tests](https://github.com/sujitdhanuka/portfolio-optimisation/actions/workflows/tests.yml/badge.svg)](https://github.com/sujitdhanuka/portfolio-optimisation/actions/workflows/tests.yml)

Six ways to allocate a portfolio, compared **out of sample and after trading costs**: equal weight, minimum variance, maximum Sharpe, risk parity, hierarchical risk parity (HRP) and Black-Litterman.

![Growth of 1](results/growth.png)

## Results

Nine ETFs across equities, bonds, gold, property and commodities, January 2009 to December 2025. Monthly rebalancing, two-year lookback, 10 bps cost per unit traded.

| Strategy | CAGR | Volatility | Sharpe (rf = 0) | Max drawdown | Turnover / year | Sharpe minus equal weight, 95% CI |
|---|---|---|---|---|---|---|
| Equal weight | 7.0% | 10.2% | 0.72 | -20.6% | 0.3 | |
| Min variance | 4.8% | 6.2% | 0.79 | -17.1% | 0.5 | -0.21 to 0.34 |
| Max Sharpe | 7.4% | 8.6% | 0.87 | -19.8% | 2.2 | -0.21 to 0.50 |
| Risk parity | 5.4% | 7.3% | 0.75 | -20.5% | 0.3 | -0.17 to 0.22 |
| HRP | 4.6% | 6.8% | 0.70 | -20.8% | 0.7 | -0.33 to 0.26 |
| Black-Litterman | 5.1% | 12.1% | 0.47 | -23.4% | 4.6 | -0.69 to 0.13 |

**No method reliably beat equal weight.** Every interval includes zero, even with 17 years of data. What optimisation did deliver was lower risk: minimum variance cut volatility by about 40%, at the price of a lower return. Black-Litterman did worst here because its views simply chase the past year's returns; the result says more about those views than about the method.

## Run it

```sh
pip install -r requirements.txt
pytest
export PYTHONPATH=.
python scripts/run_backtest.py --csv data/etf_prices.csv   # reproduces the table above
python scripts/run_backtest.py                             # downloads fresh prices
```

## Notebook

[portfolio_optimisation_walkthrough](Notebook/portfolio_optimisation_walkthrough.ipynb) goes step by step through correlations, what each method holds and where its risk sits, the efficient frontier, a Black-Litterman view, the backtest and the effect of trading costs. It runs on the included prices.

[CML_portfolio_rebalancing_old](Notebook/CML_portfolio_rebalancing_old.ipynb) is an earlier exploratory notebook that rebalances Indian equity holdings to the maximum Sharpe portfolio using FinQuant. It reads `data/sample_holdings.xlsx`, which contains made-up positions, and `data/master_data.csv`, a snapshot of about 200 NSE companies. Outputs are cleared. Running it also needs FinQuant. To use your own broker export, save it as `data/holdings.xlsx`, which git ignores, and change the path in the notebook.

## How it works

| Path | Contents |
|---|---|
| `portopt/optimizers.py` | Long-only optimisers, risk parity and HRP |
| `portopt/black_litterman.py` | Implied returns and posterior with per-view confidence |
| `portopt/backtest.py` | Walk-forward engine, shrunk covariance, block bootstrap |

The tests check the maths against closed-form answers and random portfolios, and confirm that changing future prices never alters past results.

## Limitations

- The ETFs were chosen with hindsight as ones that survived and stayed liquid.
- The Black-Litterman prior is an illustrative policy mix, not true market weights.
- Taxes, bid-ask spreads and market impact are not modelled beyond the flat cost.
- Yahoo prices are revised over time, so reruns may differ slightly.

## References

- Black and Litterman (1992), *Global Portfolio Optimization*
- Ledoit and Wolf (2004), *Honey, I Shrunk the Sample Covariance Matrix*
- López de Prado (2016), *Building Diversified Portfolios that Outperform Out of Sample*

## Related

[Financial-Models](https://github.com/sujitdhanuka/Financial-Models) · [explainable-ai-credit-risk](https://github.com/sujitdhanuka/explainable-ai-credit-risk)

For education and research. Not investment advice.
