"""Performance statistics on monthly excess returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

MONTHS = 12


def sharpe(r: pd.Series | np.ndarray) -> float:
    """Annualized Sharpe ratio. Inputs are excess returns, so no risk-free rate is deducted."""
    r = np.asarray(r, dtype=float)
    return float(r.mean() / r.std(ddof=1) * np.sqrt(MONTHS))


def max_drawdown(r: pd.Series) -> float:
    """Largest peak-to-trough loss of compounded monthly returns, as a negative number."""
    wealth = (1.0 + r).cumprod()
    return float((wealth / wealth.cummax().clip(lower=1.0) - 1.0).min())


def summarize(r: pd.Series, weight: pd.Series) -> dict[str, float]:
    """Headline statistics for monthly net returns `r` and monthly exposures `weight`.

    Return is the arithmetic annualized mean, so that return / vol equals the Sharpe ratio.
    Turnover is one-way: half the sum of absolute exposure changes, per year.
    Expected shortfall is the mean of months at or below the first percentile.
    """
    downside = np.sqrt((np.minimum(r, 0.0) ** 2).mean() * MONTHS)
    return {
        "ann_return": float(r.mean() * MONTHS),
        "ann_vol": float(r.std(ddof=1) * np.sqrt(MONTHS)),
        "sharpe": sharpe(r),
        "sortino": float(r.mean() * MONTHS / downside),
        "max_drawdown": max_drawdown(r),
        "expected_shortfall_99": float(r[r <= r.quantile(0.01)].mean()),
        "turnover": float(weight.diff().abs().sum() / 2.0 / (len(weight) / MONTHS)),
        "avg_leverage": float(weight.mean()),
        "max_leverage": float(weight.max()),
        "months": len(r),
    }


def sharpe_difference_ci(
    base: pd.Series,
    other: pd.Series,
    block: int = 6,
    draws: int = 5000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Sharpe(other) - Sharpe(base) with a paired circular block-bootstrap percentile interval.

    Resampling the same months for both series keeps their (high) correlation; blocks keep
    short-range dependence in volatility.
    """
    pair = np.column_stack([base.to_numpy(float), other.to_numpy(float)])
    n = len(pair)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, int(np.ceil(n / block))))
    index = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    sample = pair[index]
    ratios = sample.mean(axis=1) / sample.std(axis=1, ddof=1) * np.sqrt(MONTHS)
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(ratios[:, 1] - ratios[:, 0], [tail, 1.0 - tail])
    return sharpe(other) - sharpe(base), float(low), float(high)
