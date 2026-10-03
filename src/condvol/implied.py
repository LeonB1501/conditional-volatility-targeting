"""Extension: replace lagged realized volatility with VIX-implied volatility.

The paper notes that implied volatility may be a more efficient forecast but does not test
it. Here only the volatility signal changes; target, state rule, leverage cap, costs and
evaluation are identical for both signals, and both start from the first VIX print in 1990.

VIX is a risk-neutral one-month volatility and on average exceeds subsequent realized
volatility (the variance risk premium). It is mapped to a physical forecast with

    sigma_hat_t = b_t * VIX_t / (100 * sqrt(252)),   b_t = mean_{s <= t} RV_s / IV_{s-1}

where b_t uses completed months only, so the correction is walk-forward.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from condvol.backtest import ASSETS, DATA_END, PAPER_END, POST_START, to_frame, to_monthly
from condvol.metrics import sharpe_difference_ci, summarize
from condvol.strategy import (
    TRADING_DAYS,
    classify_volatility_state,
    compute_past_month_volatility,
    compute_scaled_weight,
    compute_target_volatility,
    compute_weights,
    hold_weights,
)

HISTORY_START = "1990-01"
EVAL_START = "2000-01"
MIN_BIAS_MONTHS = 12


def implied_signal(market: pd.Series, vix: pd.Series) -> pd.DataFrame:
    """Month-end DataFrame[date, realized, implied_raw, implied] in daily volatility units.

    VIX is read on the second-to-last trading day, matching the one-day lag that the paper
    imposes on realized volatility.
    """
    realized = compute_past_month_volatility(to_frame(market))
    aligned = vix.reindex(market.index).ffill()
    month_end = aligned.groupby(aligned.index.to_period("M")).apply(lambda s: s.iloc[-2])
    raw = month_end.to_numpy() / 100.0 / np.sqrt(TRADING_DAYS)
    out = realized.rename(columns={"sigma_hat": "realized"}).assign(implied_raw=raw)
    bias = (out["realized"] / out["implied_raw"].shift(1)).expanding(MIN_BIAS_MONTHS).mean()
    return out.assign(implied=bias * out["implied_raw"])


def signal_runs(market: pd.Series, vix: pd.Series) -> dict[str, pd.DataFrame]:
    """Monthly returns and exposures for unmanaged, realized- and implied-vol strategies."""
    frame = to_frame(market)
    signal = implied_signal(market, vix)
    target = compute_target_volatility(frame)
    forecast = signal[["date", "implied"]].rename(columns={"implied": "sigma_hat"})
    # States use the raw VIX so that they do not depend on the drifting bias estimate.
    state = classify_volatility_state(
        signal[["date", "implied_raw"]].rename(columns={"implied_raw": "sigma_hat"})
    )
    always = state.assign(I_t=1)
    weights = {
        "unmanaged": compute_weights(frame, "unmanaged"),
        "conventional (realized)": compute_weights(frame, "conventional"),
        "conventional (implied)": compute_scaled_weight(forecast, target, always, L_max=np.inf),
        "conditional (realized)": compute_weights(frame, "conditional"),
        "conditional (implied)": compute_scaled_weight(forecast, target, state),
    }
    cost = ASSETS[0].cost_bps
    return {
        name: to_monthly(hold_weights(frame, w, cost)).loc[EVAL_START:DATA_END]
        for name, w in weights.items()
    }


def signal_table(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Performance of each signal over the full, in-paper and post-paper windows."""
    rows = []
    windows = {
        "full": (EVAL_START, DATA_END),
        "to 2019-03": (EVAL_START, PAPER_END),
        "from 2019-04": (POST_START, DATA_END),
    }
    for period, (start, end) in windows.items():
        for name, run in runs.items():
            cut = run.loc[start:end]
            rows.append(
                {"period": period, "strategy": name, **summarize(cut["ret"], cut["weight"])}
            )
    return pd.DataFrame(rows)


def signal_tests(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Bootstrap intervals for the Sharpe differences of interest, full window."""
    pairs = [
        ("unmanaged", "conditional (realized)"),
        ("unmanaged", "conditional (implied)"),
        ("conditional (realized)", "conditional (implied)"),
        ("conventional (realized)", "conventional (implied)"),
    ]
    rows = [(a, b, *sharpe_difference_ci(runs[a]["ret"], runs[b]["ret"])) for a, b in pairs]
    return pd.DataFrame(rows, columns=["base", "other", "sharpe_diff", "ci_low", "ci_high"])


def forecast_table(market: pd.Series, vix: pd.Series) -> pd.DataFrame:
    """Accuracy of each signal as a forecast of next month's realized volatility.

    QLIKE = mean(x - log x - 1) with x = RV^2 / forecast^2; zero is a perfect forecast.
    `return_corr` is the correlation of the signal with next month's market excess return.
    """
    signal = implied_signal(market, vix).set_index("date")
    signal.index = signal.index.to_period("M")
    monthly = (1.0 + market).groupby(market.index.to_period("M")).prod() - 1.0
    outcome = signal["realized"].loc[EVAL_START:DATA_END]
    labels = {
        "realized": "lagged realized vol",
        "implied_raw": "VIX, unadjusted",
        "implied": "VIX, bias-adjusted",
    }
    rows = []
    for column, label in labels.items():
        forecast = signal[column].shift(1).reindex(outcome.index)
        x = outcome**2 / forecast**2
        rows.append(
            {
                "signal": label,
                "qlike": float((x - np.log(x) - 1.0).mean()),
                "log_corr": float(np.corrcoef(np.log(outcome), np.log(forecast))[0, 1]),
                "return_corr": float(np.corrcoef(monthly.reindex(outcome.index), forecast)[0, 1]),
            }
        )
    return pd.DataFrame(rows)
