# Conditional Volatility Targeting

**Does cutting exposure when volatility is high improve risk-adjusted returns, and does
option-implied volatility do it better than realized volatility?**

This repository replicates Bongaerts, Kang and van Dijk (2020), tests the strategy on up to 45
years of data before and 7 years after the paper's sample, and then replaces its realized-volatility signal
with the VIX.

| Question | Answer |
|---|---|
| Do the published results replicate? | Yes. All 12 changes in Sharpe ratio have the published sign, with a mean absolute difference of 0.017. |
| Does the US market result hold out of sample? | No. The Sharpe gain is +0.14 in the paper's sample, −0.01 before it and −0.11 after it. |
| Is VIX a better signal? | It forecasts volatility better and cuts turnover by a third, but the strategy's Sharpe ratio falls from 0.63 to 0.53. |

![US market: wealth, drawdown, rolling volatility and exposure](results/figures/market_overview.png)

## Background

Volatility clusters, so last month's volatility says something about next month's. Expected returns
do not seem to rise in proportion, which suggests scaling exposure by inverse volatility. Moreira and
Muir (2017) report large gains from doing so, but they set the overall scale with full-sample
information.

[Bongaerts, Kang and van Dijk (2020)](https://doi.org/10.1080/0015198X.2020.1790853) build a version
that could have been traded and find that *conventional* targeting, which rescales every month, has
high turnover and often overshoots its volatility target. Their *conditional* strategy only acts in
extreme volatility states and otherwise holds the asset unscaled.

## Method

At the end of month $t-1$, three quantities are computed from daily excess returns $r_d$:

$$\hat\sigma_{t-1} = \mathrm{std}\lbrace r_d : d \in \text{month } t-1,\ \text{excluding its last day}\rbrace$$

$$\sigma^{\ast}_{t-1} = \mathrm{std}\lbrace r_d : d \le \text{end of month } t-1\rbrace$$

$$I_t = 1 \text{ if } \hat\sigma_{t-1} \text{ is in the top or bottom quintile of } \lbrace\hat\sigma_1,\dots,\hat\sigma_{t-1}\rbrace, \text{ otherwise } 0$$

They set the exposure held through month $t$:

$$w_t = I_t \cdot \min\left(\frac{\sigma^{\ast}_{t-1}}{\hat\sigma_{t-1}},\ L_{\max}\right) + (1 - I_t), \qquad L_{\max} = 2$$

Here $\hat\sigma$ is the volatility forecast, $\sigma^{\ast}$ the long-run target and $I_t$ the
extreme-state indicator. Conventional targeting uses $`w_t = \sigma^{\ast}_{t-1}/\hat\sigma_{t-1}`$ in
every month. All windows expand through time, so no estimate uses future data.

| | |
|---|---|
| **Assets** | US market excess return; large-cap size, value, profitability, investment and momentum factors |
| **Data** | Daily, Kenneth R. French Data Library; VIX from Cboe |
| **Evaluation** | Jan 1982 (market) or Jul 1973 (factors) to Mar 2019, after a 10-year warm-up |
| **Trading costs** | Market: 5 bps per unit traded, 3 bps from 2000. Factors: 25 bps |
| **Factor rebalancing** | 100 bps a year for momentum, 50 bps for the others |
| **Statistics** | Monthly net excess returns, annualized with $\sqrt{12}$; one-way turnover |
| **Uncertainty** | Paired 6-month block bootstrap of the Sharpe difference, 5,000 draws |

## Replication

Results for the two assets where the paper reports a benefit, over its sample:

| | Return | Volatility | Sharpe | Sortino | Max drawdown | Turnover / yr | Leverage, avg / max |
|---|---:|---:|---:|---:|---:|---:|---:|
| **US market**, unmanaged | 8.3% | 15.1% | 0.55 | 0.81 | −54.1% | – | 1.00 / 1.0 |
| Conventional | 11.8% | 17.0% | 0.69 | 1.09 | −43.3% | 2.3x | 1.30 / 4.1 |
| Conditional | 10.2% | 14.7% | 0.69 | 1.07 | −41.5% | 1.6x | 1.09 / 2.0 |
| **Momentum**, unmanaged | 3.0% | 16.9% | 0.18 | 0.25 | −53.2% | – | 1.00 / 1.0 |
| Conventional | 4.9% | 16.3% | 0.30 | 0.46 | −40.3% | 2.1x | 1.27 / 4.1 |
| Conditional | 3.8% | 13.7% | 0.28 | 0.42 | −38.3% | 1.1x | 1.01 / 2.0 |

![Published and replicated changes in Sharpe ratio](results/figures/replication.png)

Turnover is within 0.2x of the published figures throughout. The largest miss is conditional momentum
(+0.10 against a published +0.17). Likely reasons are later revisions to the French library and, for
the market, the use of the CRSP index in place of S&P 500 futures. Every published number is compared
in [`paper_comparison.csv`](results/paper_comparison.csv).

The evidence is also weaker than the point estimates suggest. The 95% intervals for the conditional
strategy's Sharpe gain are [−0.01, 0.30] for the market and [−0.03, 0.24] for momentum, so both
include zero. The paper reports both as significant, using a different test.

## Out of sample

The rules were applied unchanged to the years the paper did not use.

![Change in Sharpe ratio before, in and after the paper's sample](results/figures/out_of_sample.png)

- **US market:** the gain is absent in both outside periods. After March 2019 the strategy still had
  a smaller drawdown (−21% against −25%), but a lower Sharpe ratio (0.64 against 0.76).
- **Momentum:** the gain is positive in all three periods, though never statistically clear. This fits
  the economics: momentum loses money after high-volatility months, while the market does not.
- **An expanding target is fragile:** in 1936–1981 the target still carried the volatility of the
  Great Depression. Conventional targeting ran at 2.2x average leverage and lost 84% at its worst.

## Extension: implied volatility as the signal

The paper suggests implied volatility as a more efficient forecast but does not test it. Here VIX
replaces $\hat\sigma$ for the US market, with everything else unchanged. VIX on average exceeds the
volatility that follows (the variance risk premium), so it is scaled by the average past ratio of
realized to implied volatility, using only completed months. Both signals start in 1990 and are
evaluated from January 2000 to October 2026.

![Forecast error and strategy performance of each signal](results/figures/implied_vs_realized.png)

| Signal | Forecast error (QLIKE) | Sharpe | Max drawdown | Turnover / yr |
|---|---:|---:|---:|---:|
| Unmanaged | – | 0.47 | −54.1% | – |
| Realized volatility | 0.50 | **0.63** | −42.8% | 1.7x |
| VIX, bias-adjusted | **0.33** | 0.53 | −47.0% | 1.1x |

**A better volatility forecast did not make a better strategy.** The difference in Sharpe ratio is
−0.11, with a 95% interval of [−0.21, 0.00]. It is spread over 19 of 27 calendar years, so it is not
the product of one crisis.

One plausible reading is that timing pays only when risk rises *without* matching compensation. VIX
contains a premium that tends to be high when expected returns are high, so it can cut exposure just
when risk is well paid. This is a hypothesis: neither signal has a measurable correlation with next
month's return here, and after March 2019 the ranking flips (0.70 for VIX, 0.64 for realized).

## Robustness and limitations

![Sensitivity to band width and leverage cap](results/figures/sensitivity.png)

The gain in the paper's sample does not hinge on the chosen quintile or leverage cap, and it survives
a one-day execution delay (market +0.11, momentum +0.09). Other limits matter more:

- **Leverage does much of the work.** Capped at 1x, the market gain falls from +0.14 to +0.06.
- **Factor costs are decisive.** At five times the assumed trading cost, momentum's gain turns negative.
- **This is an academic backtest.** It ignores margin, financing spreads and stock-borrow fees, and
  assumes exposure is reset to $w_t$ daily at no cost within the month. The French momentum portfolios
  are rebuilt daily, which would cost more than the paper's 100 bps a year.
- **Not covered:** the paper's nine non-US equity markets and regional momentum factors. The market
  data behind the former is not freely available.

## Reproduce

Python 3.11 or later. No API keys; the first run downloads about 5 MB.

```bash
pip install -e .
python -m condvol
```

This rebuilds every table and figure in `results/` in about a minute. The data libraries revise
history, so later downloads can shift results slightly; [`data_vintage.json`](results/data_vintage.json)
records the release used here, and `requirements-lock.txt` the package versions.

```bash
pip install -e ".[dev]"
pytest                                # synthetic data, no downloads
python validation/check_reference.py  # compare with the reference implementation
```

| Path | Content |
|---|---|
| `src/condvol/strategy.py` | Volatility estimates, state classification, exposure, costs |
| `src/condvol/backtest.py` | Replication, out-of-sample and robustness tables |
| `src/condvol/implied.py` | VIX extension |
| `notebooks/research.ipynb` | Why the results look the way they do |

## Attribution

**Paper:** D. Bongaerts, X. Kang and M. van Dijk (2020), "Conditional Volatility Targeting",
*Financial Analysts Journal* 76(4). Related: A. Moreira and T. Muir (2017), "Volatility-Managed
Portfolios", *Journal of Finance* 72(4).

**Reference implementation:** the signal and cost logic in `strategy.py` is adapted from task T18 of
[QuantCodeEval](https://huggingface.co/datasets/quantcodeeval/task_data) (CC BY 4.0). The large-cap
factor construction, conventional strategy, comparison with the published tables, out-of-sample tests
and VIX extension are additions. [`NOTICE.md`](NOTICE.md) lists the origin of each component.

`strategy.py` passes the benchmark's 18 checks and matches the reference's daily returns, except for
one issue fixed here: the reference omits the first trade's cost when the warm-up ends mid-month. The
check also turned up a bug in the reference's 12-asset portfolio. Its start-date rule treats missing
values as live positions (`NaN != 0`), so the portfolio starts in 1965 instead of 2002. This changes
its reported Sharpe ratio from 0.76 to 0.67 and does not affect the results above.

**Data:** Kenneth R. French Data Library and Cboe. Neither is redistributed here.

Code is released under the [MIT License](LICENSE). Nothing here is investment advice.
