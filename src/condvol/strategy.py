"""Signal construction for conditional volatility targeting.

Implements Eq. 3 of Bongaerts, Kang & van Dijk (2020, Financial Analysts Journal):

    r_t^scaled = I_t * r_t * min(sigma_target / sigma_hat_{t-1}, L_max) + (1 - I_t) * r_t

Adapted from the T18 reference implementation in QuantCodeEval (CC BY 4.0); see NOTICE.md.
The four estimator functions and the timing/cost logic are reused. Changes: the state-band
width, cost level, carry and execution delay are parameters instead of constants, and the
unmanaged and conventional (Eq. 2) weighting schemes were added. Defaults reproduce the
reference's daily returns, except that the entry trade is always charged; the reference omits
that cost when the warm-up ends mid-month (see validation/check_reference.py).

Timing convention: every value stamped month-end M uses data up to M only and sizes the
position held during month M+1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

L_MAX = 2.0
STATE_TAIL = 0.20  # extreme states are the top and bottom expanding quintiles
WARMUP_YEARS = 10
MIN_HISTORY_MONTHS = 120
COST_BPS = (5.0, 3.0)  # index futures: before / after COST_CUTOFF
COST_CUTOFF = pd.Timestamp("1999-12-31")
TRADING_DAYS = 252

SCHEMES = ("unmanaged", "conventional", "conditional")


def _daily(returns_df: pd.DataFrame) -> pd.DataFrame:
    """Sorted copy of [date, ret] with a calendar-month key."""
    df = returns_df[["date", "ret"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["ym"] = df["date"].values.astype("datetime64[M]")
    return df


def _month_end(ym: pd.Series) -> pd.Series:
    return ym.astype("datetime64[ns]") + pd.offsets.MonthEnd(0)


def compute_past_month_volatility(returns_df: pd.DataFrame) -> pd.DataFrame:
    """sigma_hat: equally weighted std of daily returns within each calendar month.

    The last trading day is excluded so the estimate is known one day before rebalancing.
    Returns DataFrame[date, sigma_hat] at month-ends, in daily units.
    """
    df = _daily(returns_df)
    rank_from_end = df.groupby("ym")["date"].rank(method="first", ascending=False)
    vol = df[rank_from_end > 1].groupby("ym")["ret"].std(ddof=0).reset_index()
    vol.columns = ["ym", "sigma_hat"]
    vol["date"] = _month_end(vol["ym"])
    return vol[["date", "sigma_hat"]].sort_values("date").reset_index(drop=True)


def compute_target_volatility(returns_df: pd.DataFrame) -> pd.DataFrame:
    """sigma_target: expanding std of all daily returns up to and including each month.

    Returns DataFrame[date, sigma_target] at month-ends, in daily units.
    """
    df = _daily(returns_df)
    df["sigma_target"] = df["ret"].expanding(min_periods=2).std(ddof=0)
    out = df.groupby("ym").tail(1).copy()
    out["date"] = _month_end(out["ym"])
    return out[["date", "sigma_target"]].sort_values("date").reset_index(drop=True)


def classify_volatility_state(
    realized_vol_df: pd.DataFrame, tail: float = STATE_TAIL
) -> pd.DataFrame:
    """I_t = 1 if sigma_hat lies in the top or bottom `tail` of its own history to date.

    Cutoffs are expanding-window quantiles; months with under 10 years of history get I_t = 0.
    Returns DataFrame[date, I_t]; the value at M is the state predicted for month M+1.
    """
    df = realized_vol_df[["date", "sigma_hat"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    vals = df["sigma_hat"].to_numpy()
    state = np.zeros(len(vals), dtype=int)
    for i in range(MIN_HISTORY_MONTHS - 1, len(vals)):
        if np.isnan(vals[i]):
            continue
        history = vals[: i + 1]
        history = history[~np.isnan(history)]
        low, high = np.quantile(history, [tail, 1.0 - tail])
        state[i] = int(vals[i] <= low or vals[i] >= high)
    df["I_t"] = state
    return df[["date", "I_t"]]


def compute_scaled_weight(
    realized_vol_df: pd.DataFrame,
    target_vol_df: pd.DataFrame,
    state_df: pd.DataFrame,
    L_max: float = L_MAX,
) -> pd.DataFrame:
    """Eq. 3 exposure: I_t * min(sigma_target / sigma_hat, L_max) + (1 - I_t)."""
    df = (
        realized_vol_df[["date", "sigma_hat"]]
        .merge(target_vol_df[["date", "sigma_target"]], on="date")
        .merge(state_df[["date", "I_t"]], on="date")
        .sort_values("date")
        .reset_index(drop=True)
    )
    scale = np.minimum(df["sigma_target"] / df["sigma_hat"], L_max)
    df["weight"] = df["I_t"] * scale + (1.0 - df["I_t"])
    return df[["date", "weight"]]


def compute_weights(
    returns_df: pd.DataFrame,
    scheme: str = "conditional",
    L_max: float = L_MAX,
    tail: float = STATE_TAIL,
) -> pd.DataFrame:
    """Month-end exposures for one of SCHEMES.

    `conventional` is the paper's Eq. 2: sigma_target / sigma_hat in every month, uncapped.
    """
    realized = compute_past_month_volatility(returns_df)
    if scheme == "unmanaged":
        return realized[["date"]].assign(weight=1.0)
    target = compute_target_volatility(returns_df)
    if scheme == "conventional":
        always = realized[["date"]].assign(I_t=1)
        return compute_scaled_weight(realized, target, always, L_max=np.inf)
    if scheme == "conditional":
        state = classify_volatility_state(realized, tail=tail)
        return compute_scaled_weight(realized, target, state, L_max=L_max)
    raise ValueError(f"unknown scheme {scheme!r}; expected one of {SCHEMES}")


def hold_weights(
    returns_df: pd.DataFrame,
    weights: pd.DataFrame,
    cost_bps: tuple[float, float] = COST_BPS,
    annual_carry: float = 0.0,
    delay_days: int = 0,
) -> pd.DataFrame:
    """Hold each month-end weight through the following month, net of costs.

    net_t = w_t * (r_t - annual_carry / 252) - |w_t - w_{t-1}| * cost

    `annual_carry` is the cost of rebalancing the underlying long-short factor itself.
    Exposure is zero during the 10-year warm-up, so the first trade pays full entry cost.
    Returns daily DataFrame[date, weight, net_ret].
    """
    df = _daily(returns_df)
    live_from = df["date"].iloc[0] + pd.DateOffset(years=WARMUP_YEARS)

    applies_to = (weights["date"] + pd.offsets.MonthEnd(1)).values.astype("datetime64[M]")
    schedule = pd.Series(weights["weight"].to_numpy(), index=applies_to)
    weight = df["ym"].map(schedule).astype(float)
    weight = weight.where(df["date"] >= live_from, 0.0).fillna(0.0)
    df["weight"] = weight.shift(delay_days, fill_value=0.0)

    turnover = df["weight"].diff().abs().fillna(0.0)
    cost = np.where(df["date"] >= COST_CUTOFF, cost_bps[1], cost_bps[0]) / 1e4
    df["net_ret"] = df["weight"] * (df["ret"] - annual_carry / TRADING_DAYS) - turnover * cost
    return df[["date", "weight", "net_ret"]]


def run_strategy(
    returns_df: pd.DataFrame, L_max: float = L_MAX, apply_txcost: bool = True
) -> pd.DataFrame:
    """Conditional strategy with the reference implementation's interface and defaults.

    Kept so that the benchmark checkers, which stub the estimators, can run on this module.
    """
    realized = compute_past_month_volatility(returns_df)
    target = compute_target_volatility(returns_df)
    state = classify_volatility_state(realized)
    weights = compute_scaled_weight(realized, target, state, L_max=L_max)
    held = hold_weights(returns_df, weights, cost_bps=COST_BPS if apply_txcost else (0.0, 0.0))
    return held[["date", "net_ret"]].rename(columns={"net_ret": "scaled_ret"})
