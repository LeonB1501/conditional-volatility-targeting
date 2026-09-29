"""Backtests behind the replication, out-of-sample and robustness tables."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from condvol.metrics import sharpe, sharpe_difference_ci, summarize
from condvol.strategy import (
    COST_BPS,
    SCHEMES,
    classify_volatility_state,
    compute_past_month_volatility,
    compute_weights,
    hold_weights,
)

PAPER_END = "2019-03"
POST_START = "2019-04"
DATA_END = "2026-10"  # fixed so that later library releases leave the windows unchanged
PRE_START = "1936-12"
FACTOR_COST_BPS = (25.0, 25.0)


@dataclass(frozen=True)
class Asset:
    """Sample start and cost assumptions from the paper's 'Data and Methods' section."""

    name: str
    history_start: str
    eval_start: str  # history_start plus the 10-year warm-up
    cost_bps: tuple[float, float]
    annual_carry: float  # cost of rebalancing the factor portfolio itself
    pre_end: str | None  # last month before the paper's evaluation; None if data start in 1963


ASSETS = (
    Asset("US market", "1972-01", "1982-01", COST_BPS, 0.0, "1981-12"),
    Asset("Size", "1963-07", "1973-07", FACTOR_COST_BPS, 0.005, "1973-06"),
    Asset("Value", "1963-07", "1973-07", FACTOR_COST_BPS, 0.005, "1973-06"),
    Asset("Profitability", "1963-07", "1973-07", FACTOR_COST_BPS, 0.005, None),
    Asset("Investment", "1963-07", "1973-07", FACTOR_COST_BPS, 0.005, None),
    Asset("Momentum", "1963-07", "1973-07", FACTOR_COST_BPS, 0.010, "1973-06"),
)
FOCUS = tuple(a for a in ASSETS if a.name in ("US market", "Momentum"))


def to_frame(returns: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"date": returns.index, "ret": returns.to_numpy()})


def to_monthly(held: pd.DataFrame) -> pd.DataFrame:
    """Compound daily net returns by month; exposure is the month's closing weight."""
    month = held["date"].dt.to_period("M")
    return pd.DataFrame(
        {
            "ret": (1.0 + held["net_ret"]).groupby(month).prod() - 1.0,
            "weight": held.groupby(month)["weight"].last(),
        }
    )


def backtest(
    returns: pd.Series,
    asset: Asset,
    scheme: str,
    L_max: float = 2.0,
    tail: float = 0.20,
    delay_days: int = 0,
    cost_bps: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Monthly net returns and exposures of one scheme on one asset's full history."""
    frame = to_frame(returns)
    weights = compute_weights(frame, scheme, L_max=L_max, tail=tail)
    costs = asset.cost_bps if cost_bps is None else cost_bps
    return to_monthly(hold_weights(frame, weights, costs, asset.annual_carry, delay_days))


def compare_schemes(
    returns: pd.Series, asset: Asset, start: str, end: str
) -> dict[str, pd.DataFrame]:
    return {s: backtest(returns, asset, s).loc[start:end] for s in SCHEMES}


def performance_table(assets: dict[str, pd.Series]) -> pd.DataFrame:
    """All schemes, assets and periods, with bootstrap intervals on the Sharpe change.

    'paper' and 'post' share the paper's history start. 'pre' estimates from 1926 and stops
    where the paper's evaluation begins.
    """
    rows = []
    for asset in ASSETS:
        series = assets[asset.name]
        windows = [
            ("paper", asset.history_start, asset.eval_start, PAPER_END),
            ("post", asset.history_start, POST_START, DATA_END),
        ]
        if asset.pre_end:
            windows.insert(0, ("pre", "1926-07", PRE_START, asset.pre_end))
        for period, history, start, end in windows:
            runs = compare_schemes(series.loc[history:], asset, start, end)
            base = runs["unmanaged"]["ret"]
            base_vol = summarize(base, runs["unmanaged"]["weight"])["ann_vol"]
            for scheme, run in runs.items():
                diff, low, high = sharpe_difference_ci(base, run["ret"])
                stats = summarize(run["ret"], run["weight"])
                rows.append(
                    {
                        "asset": asset.name,
                        "period": period,
                        "start": start,
                        "end": end,
                        "scheme": scheme,
                        **stats,
                        "vol_ratio": stats["ann_vol"] / base_vol,
                        "sharpe_diff": diff,
                        "sharpe_diff_lo": low,
                        "sharpe_diff_hi": high,
                    }
                )
    return pd.DataFrame(rows)


def compare_to_paper(performance: pd.DataFrame, published: pd.DataFrame) -> pd.DataFrame:
    """Replicated statistics next to Tables 1 and 3 of the paper, in the paper's units."""
    ours = performance.query("period == 'paper'").set_index(["asset", "scheme"])
    rows = []
    for target in published.itertuples():
        run, base = ours.loc[(target.asset, target.scheme)], ours.loc[(target.asset, "unmanaged")]
        values = {
            "sharpe": run["sharpe"],
            "max_drawdown": -100 * run["max_drawdown"],
            "expected_shortfall_99": 100 * run["expected_shortfall_99"],
            "sharpe_change": run["sharpe"] - base["sharpe"],
            "drawdown_change": -100 * (run["max_drawdown"] - base["max_drawdown"]),
            "turnover": run["turnover"],
            "vol_ratio": run["vol_ratio"],
        }
        rows.append(
            {
                "asset": target.asset,
                "scheme": target.scheme,
                "statistic": target.statistic,
                "paper": target.value,
                "replicated": values[target.statistic],
            }
        )
    out = pd.DataFrame(rows)
    out["difference"] = out["replicated"] - out["paper"]
    return out


def state_table(assets: dict[str, pd.Series]) -> pd.DataFrame:
    """Unmanaged performance in months following a low, medium or high volatility reading."""
    rows = []
    for asset in ASSETS:
        series = assets[asset.name].loc[asset.history_start :]
        vol = compute_past_month_volatility(to_frame(series))
        extreme = classify_volatility_state(vol)["I_t"].to_numpy() == 1
        above = (vol["sigma_hat"] >= vol["sigma_hat"].expanding().median()).to_numpy()
        label = np.where(~extreme, "medium", np.where(above, "high", "low"))
        predicted = pd.Series(label, index=pd.PeriodIndex(vol["date"], freq="M") + 1)
        run = backtest(series, asset, "unmanaged").loc[asset.eval_start : PAPER_END, "ret"]
        for state in ("low", "medium", "high"):
            r = run[predicted.reindex(run.index) == state]
            rows.append(
                {
                    "asset": asset.name,
                    "state": state,
                    "months": len(r),
                    "ann_return": r.mean() * 12,
                    "ann_vol": r.std() * np.sqrt(12),
                    "sharpe": sharpe(r),
                }
            )
    return pd.DataFrame(rows)


def sensitivity_table(assets: dict[str, pd.Series]) -> pd.DataFrame:
    """Sharpe change versus unmanaged across state-band widths and leverage caps."""
    rows = []
    for asset in FOCUS:
        series = assets[asset.name].loc[asset.history_start :]
        window = slice(asset.eval_start, PAPER_END)
        base = sharpe(backtest(series, asset, "unmanaged").loc[window, "ret"])
        for tail in (0.10, 0.20, 0.30, 0.40):
            for cap in (1.0, 1.5, 2.0, 3.0):
                run = backtest(series, asset, "conditional", L_max=cap, tail=tail).loc[window]
                rows.append((asset.name, tail, cap, sharpe(run["ret"]) - base))
    return pd.DataFrame(rows, columns=["asset", "tail", "L_max", "sharpe_change"])


def execution_table(assets: dict[str, pd.Series]) -> pd.DataFrame:
    """Conditional strategy under harsher execution assumptions, paper sample."""
    rows = []
    for asset in FOCUS:
        series = assets[asset.name].loc[asset.history_start :]
        window = slice(asset.eval_start, PAPER_END)
        early, late = asset.cost_bps
        cases = {
            "baseline": {},
            "one-day execution delay": {"delay_days": 1},
            "five times trading cost": {"cost_bps": (5 * early, 5 * late)},
            "no leverage (L_max = 1)": {"L_max": 1.0},
        }
        base = sharpe(backtest(series, asset, "unmanaged").loc[window, "ret"])
        for case, options in cases.items():
            run = backtest(series, asset, "conditional", **options).loc[window]
            rows.append((asset.name, case, sharpe(run["ret"]), sharpe(run["ret"]) - base))
    return pd.DataFrame(rows, columns=["asset", "case", "sharpe", "sharpe_change"])
