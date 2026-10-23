"""Figures for the README and notebook."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter, PercentFormatter

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = {"unmanaged": "#8c8c8c", "conventional": "#f47230", "conditional": "#257de0"}
IMPLIED = "#00b894"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])

STYLE = {
    "figure.dpi": 100,
    "savefig.dpi": 160,
    "savefig.facecolor": "white",
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": "#bdbdbd",
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
}


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def _wealth(r: pd.Series) -> pd.Series:
    wealth = (1.0 + r).cumprod()
    wealth.index = wealth.index.to_timestamp("M")
    return wealth


def _log_dollars(ax: plt.Axes, ticks: list[float]) -> None:
    ax.set_yscale("log")
    ax.set_yticks(ticks)
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))


def market_overview(runs: dict[str, pd.DataFrame], rolling_vol: pd.DataFrame, path: Path) -> None:
    """Wealth, drawdown, rolling volatility and exposure for the US market."""
    fig, axes = plt.subplots(
        4, 1, figsize=(10, 11), sharex=True, gridspec_kw={"height_ratios": [2.6, 1.3, 1.3, 1.3]}
    )
    fig.subplots_adjust(hspace=0.26)
    for name, run in runs.items():
        color = COLORS[name]
        wealth = _wealth(run["ret"])
        axes[0].plot(wealth, color=color, lw=1.8, label=name.capitalize())
        axes[1].plot(wealth / wealth.cummax().clip(lower=1.0) - 1.0, color=color, lw=1.2)
        axes[2].plot(rolling_vol[name], color=color, lw=1.2)
        if name != "unmanaged":
            start = run.index.to_timestamp()
            axes[3].step(start, run["weight"].to_numpy(), where="post", color=color, lw=1.1)
    _log_dollars(axes[0], [1, 2, 5, 10, 20, 50, 100])
    axes[0].set_title("US market: growth of \\$1 in excess returns, net of costs (log scale)")
    axes[0].legend(loc="upper left")
    axes[1].set_title("Drawdown")
    axes[2].set_title("Rolling 12-month volatility of daily returns (annualized)")
    for ax in axes[1:3]:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[3].set_title("Exposure")
    axes[3].axhline(1.0, color=COLORS["unmanaged"], lw=1.2)
    axes[3].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
    end = runs["unmanaged"].index[-1].to_timestamp("M")
    for ax in axes:
        ax.axvspan(pd.Timestamp("2019-04-01"), end, color="#f1f1f1", zorder=0, lw=0)
        ax.margins(x=0.01)
    axes[0].annotate(
        "after paper\nsample", (pd.Timestamp("2019-08-01"), 1.05), color=MUTED, fontsize=9
    )
    _save(fig, path)


def replication(comparison: pd.DataFrame, path: Path) -> None:
    """Published against replicated change in Sharpe ratio."""
    data = comparison.query("statistic == 'sharpe_change'")
    names = list(dict.fromkeys(data["asset"]))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, sharex=True)
    for ax, scheme in zip(axes, ("conventional", "conditional")):
        rows = data[data["scheme"] == scheme].set_index("asset").loc[names]
        y = np.arange(len(names))
        ax.hlines(y, rows["paper"], rows["replicated"], color="#bdbdbd", lw=2, zorder=1)
        ax.scatter(
            rows["paper"],
            y,
            s=75,
            facecolor="none",
            edgecolor=INK,
            lw=1.6,
            zorder=3,
            label="Published",
        )
        ax.scatter(rows["replicated"], y, s=50, color=COLORS[scheme], zorder=2, label="Replicated")
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks(y, names)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{scheme.capitalize()} targeting")
        ax.set_xlabel("Change in Sharpe ratio vs. unmanaged")
        ax.legend(loc="center right", fontsize=9)
    _save(fig, path)


def out_of_sample(performance: pd.DataFrame, path: Path) -> None:
    """Sharpe change of the conditional strategy before, in and after the paper's sample."""
    data = performance.query("scheme == 'conditional'")
    names = list(dict.fromkeys(data["asset"]))[::-1]
    titles = {
        "pre": "Before the paper's sample\n(from Dec 1936)",
        "paper": "Paper's sample\n(to Mar 2019)",
        "post": "After the paper's sample\n(Apr 2019 – Oct 2026)",
    }
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), sharex=True, sharey=True)
    for ax, (period, title) in zip(axes, titles.items()):
        rows = data[data["period"] == period].set_index("asset").reindex(names)
        y = np.arange(len(names))
        ax.axvline(0, color=MUTED, lw=1)
        ax.hlines(y, rows["sharpe_diff_lo"], rows["sharpe_diff_hi"], color="#9dc8f7", lw=4)
        ax.scatter(rows["sharpe_diff"], y, s=55, color=COLORS["conditional"], zorder=3)
        for i in np.flatnonzero(rows["sharpe_diff"].isna()):
            ax.text(0.03, i, "data start in 1963", color=MUTED, fontsize=8, va="center")
        ax.set_yticks(y, names)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=10)
    axes[1].set_xlabel("Change in Sharpe ratio vs. unmanaged, with 95% block-bootstrap interval")
    _save(fig, path)


def implied_vs_realized(runs: dict[str, pd.DataFrame], forecasts: pd.DataFrame, path: Path) -> None:
    """Forecast loss of each signal next to the strategy it produces."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1, 2.1]})
    fig.subplots_adjust(wspace=0.18)
    loss = forecasts.set_index("signal")["qlike"]
    values = [loss["lagged realized vol"], loss["VIX, bias-adjusted"]]
    labels = ["Lagged\nrealized vol", "VIX,\nbias-adjusted"]
    axes[0].bar(labels, values, width=0.5, color=[COLORS["conditional"], IMPLIED])
    for i, value in enumerate(values):
        axes[0].text(i, value + 0.008, f"{value:.2f}", ha="center")
    axes[0].set_ylim(0, 0.6)
    axes[0].set_title("Volatility forecast error\n(QLIKE, lower is better)")
    axes[0].grid(axis="x", visible=False)
    styles = {
        "unmanaged": ("Unmanaged", COLORS["unmanaged"]),
        "conditional (realized)": ("Conditional, realized vol", COLORS["conditional"]),
        "conditional (implied)": ("Conditional, VIX", IMPLIED),
    }
    for name, (label, color) in styles.items():
        axes[1].plot(_wealth(runs[name]["ret"]), color=color, lw=1.8, label=label)
    _log_dollars(axes[1], [0.5, 1, 2, 5, 10])
    axes[1].set_title("US market: growth of \\$1 in excess returns,\nnet of costs (log scale)")
    axes[1].legend(loc="upper left")
    _save(fig, path)


def sensitivity(table: pd.DataFrame, path: Path) -> None:
    """Heatmap of the Sharpe change over band width and leverage cap."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    fig.subplots_adjust(wspace=0.25)
    limit = table["sharpe_change"].abs().max()
    for ax, (name, rows) in zip(axes, table.groupby("asset", sort=False)):
        grid = rows.pivot(index="tail", columns="L_max", values="sharpe_change")
        ax.imshow(grid, cmap=DIVERGING, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
        for (i, j), value in np.ndenumerate(grid.to_numpy()):
            baseline = grid.index[i] == 0.2 and grid.columns[j] == 2.0
            ink = "white" if abs(value) > 0.7 * limit else INK
            weight = "bold" if baseline else "normal"
            ax.text(j, i, f"{value:+.2f}", ha="center", va="center", color=ink, weight=weight)
            if baseline:
                box = plt.Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, ec=INK, lw=1.8)
                ax.add_patch(box)
        ax.set_xticks(range(grid.shape[1]), [f"{c:g}x" for c in grid.columns])
        ax.set_yticks(range(grid.shape[0]), [f"{t:.0%}" for t in grid.index])
        ax.set_xlabel("Leverage cap")
        ax.set_ylabel("Extreme-state band (each tail)")
        ax.set_title(f"{name}: change in Sharpe ratio")
        ax.grid(False)
        ax.spines[:].set_visible(False)
    _save(fig, path)
