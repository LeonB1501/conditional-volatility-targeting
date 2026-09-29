import numpy as np
import pandas as pd
import pytest

from condvol.data import parse_french
from condvol.metrics import max_drawdown, sharpe_difference_ci, summarize


def test_max_drawdown_counts_losses_from_the_start():
    assert max_drawdown(pd.Series([-0.10, 0.05, 0.10])) == pytest.approx(-0.10)
    assert max_drawdown(pd.Series([0.10, -0.20, -0.10, 0.50])) == pytest.approx(-0.28)


def test_turnover_is_one_way_and_annualized():
    weight = pd.Series([1.0, 2.0] * 6)  # eleven unit changes in one year
    returns = pd.Series(np.linspace(-0.01, 0.02, 12))
    assert summarize(returns, weight)["turnover"] == pytest.approx(5.5)


def test_sharpe_difference_ci():
    rng = np.random.default_rng(0)
    base = pd.Series(rng.normal(0.005, 0.04, 400))
    assert sharpe_difference_ci(base, 2 * base) == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)
    diff, low, high = sharpe_difference_ci(base, base + 0.02)
    assert 0 < low < diff < high


def test_parse_french_reads_only_the_first_table():
    text = (
        "Preamble created using the 202610 CRSP database.\n\n"
        "  Average Value Weighted Returns -- Daily\n"
        ",BIG LoBM,BIG HiBM\n"
        "20200102,   1.00,  -0.50\n"
        "20200103, -99.99,   0.25\n"
        "\n  Average Equal Weighted Returns -- Daily\n"
        ",BIG LoBM,BIG HiBM\n"
        "20200102,   9.00,   9.00\n"
    )
    frame = parse_french(text)
    assert frame.shape == (2, 2)
    assert frame.loc["2020-01-02", "BIG LoBM"] == pytest.approx(0.01)
    assert np.isnan(frame.loc["2020-01-03", "BIG LoBM"])
