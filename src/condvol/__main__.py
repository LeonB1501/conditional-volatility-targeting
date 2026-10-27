"""Run the full study: `python -m condvol`. Writes tables and figures to results/."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from condvol import backtest as bt
from condvol import data, figures, implied
from condvol.strategy import SCHEMES, compute_weights, hold_weights

ROOT = Path(__file__).resolve().parents[2]


def rolling_volatility(returns: pd.Series, asset: bt.Asset, window: int = 252) -> pd.DataFrame:
    """Rolling annualized volatility of each scheme's daily net returns."""
    frame = bt.to_frame(returns)
    out = {}
    for scheme in SCHEMES:
        held = hold_weights(frame, compute_weights(frame, scheme), asset.cost_bps)
        daily = held.set_index("date")["net_ret"].loc[asset.eval_start : bt.DATA_END]
        out[scheme] = daily.rolling(window).std() * np.sqrt(252)
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser(prog="condvol", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--refresh", action="store_true", help="re-download source data")
    args = parser.parse_args()

    out, fig_dir = args.results_dir, args.results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    data.fetch(args.data_dir, refresh=args.refresh)
    data.write_vintage(args.data_dir, out / "data_vintage.json")
    assets = {k: v.loc[: bt.DATA_END] for k, v in data.load_assets(args.data_dir).items()}

    performance = bt.performance_table(assets)
    published = pd.read_csv(ROOT / "reference" / "paper_tables.csv")
    comparison = bt.compare_to_paper(performance, published)
    sensitivity = bt.sensitivity_table(assets)

    market = assets["US market"].loc[implied.HISTORY_START :]
    vix = data.load_vix(args.data_dir)
    runs = implied.signal_runs(market, vix)
    forecasts = implied.forecast_table(market, vix)

    tables = {
        "performance": performance,
        "paper_comparison": comparison,
        "volatility_states": bt.state_table(assets),
        "sensitivity": sensitivity,
        "execution": bt.execution_table(assets),
        "implied_performance": implied.signal_table(runs),
        "implied_sharpe_tests": implied.signal_tests(runs),
        "implied_forecasts": forecasts,
    }
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.4f", lineterminator="\n")

    matplotlib.use("Agg")
    matplotlib.rcParams.update(figures.STYLE)
    asset = bt.ASSETS[0]
    series = assets[asset.name].loc[asset.history_start :]
    schemes = bt.compare_schemes(series, asset, asset.eval_start, bt.DATA_END)
    figures.market_overview(
        schemes, rolling_volatility(series, asset), fig_dir / "market_overview.png"
    )
    figures.replication(comparison, fig_dir / "replication.png")
    figures.out_of_sample(performance, fig_dir / "out_of_sample.png")
    figures.implied_vs_realized(runs, forecasts, fig_dir / "implied_vs_realized.png")
    figures.sensitivity(sensitivity, fig_dir / "sensitivity.png")

    changes = comparison[comparison["statistic"] == "sharpe_change"]
    same_sign = (np.sign(changes["paper"]) == np.sign(changes["replicated"])).sum()
    print(f"Sharpe changes with the published sign: {same_sign} of {len(changes)}")
    print(f"mean absolute difference: {changes['difference'].abs().mean():.3f}")
    print(f"tables and figures written to {out}")


if __name__ == "__main__":
    main()
