# Attribution

The MIT license in this repository covers its original code. The components below come from
others and keep their own terms.

## Reference implementation

`src/condvol/strategy.py` is adapted from `tasks/T18/golden_ref.py` in
[QuantCodeEval](https://huggingface.co/datasets/quantcodeeval/task_data) (anonymous authors,
revision `9bdacc4`), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Component | Origin |
|---|---|
| `compute_past_month_volatility`, `compute_target_volatility`, `classify_volatility_state`, `compute_scaled_weight` | Reused; lightly refactored, band width made a parameter |
| `hold_weights`, `run_strategy` | Adapted; costs, carry and delay made parameters, entry trade always charged |
| `compute_weights` (unmanaged and conventional schemes) | New |
| `data.py`, `metrics.py`, `backtest.py`, `implied.py`, `figures.py`, tests, notebook | New |
| `validation/check_reference.py` | New; downloads and runs the benchmark's own checkers, which are not included here |

## Paper

Bongaerts, D., Kang, X. and van Dijk, M. (2020), "Conditional Volatility Targeting", *Financial
Analysts Journal* 76(4), [doi:10.1080/0015198X.2020.1790853](https://doi.org/10.1080/0015198X.2020.1790853).
`reference/paper_tables.csv` transcribes summary statistics from Tables 1 and 3 for comparison.
The authors are not affiliated with this repository.

## Data

No market data is included. The code downloads it from the providers, whose terms apply:

- [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html),
  copyright Eugene F. Fama and Kenneth R. French
- [Cboe VIX historical data](https://www.cboe.com/tradable_products/vix/vix_historical_data/),
  copyright Cboe Global Markets
