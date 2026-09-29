"""Tests on synthetic returns; no market data or network access needed."""

import numpy as np
import pandas as pd
import pytest

from condvol import strategy as st
from condvol.backtest import to_frame
from condvol.implied import implied_signal


@pytest.fixture(scope="module")
def returns() -> pd.DataFrame:
    """Fifteen years of daily returns with persistent volatility."""
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2000-01-03", "2014-12-31")
    log_vol = np.zeros(len(dates))
    for i in range(1, len(dates)):
        log_vol[i] = 0.98 * log_vol[i - 1] + 0.1 * rng.normal()
    return pd.DataFrame(
        {"date": dates, "ret": 0.0003 + 0.01 * np.exp(log_vol) * rng.normal(size=len(dates))}
    )


def test_realized_vol_excludes_last_trading_day():
    dates = pd.bdate_range("2020-01-01", "2020-01-31")
    ret = np.tile([0.01, -0.01], len(dates))[: len(dates)]
    ret[-1] = 0.50
    vol = st.compute_past_month_volatility(pd.DataFrame({"date": dates, "ret": ret}))
    assert vol["sigma_hat"].item() == pytest.approx(np.std(ret[:-1]))


def test_target_vol_is_expanding(returns):
    target = st.compute_target_volatility(returns).set_index("date")["sigma_target"]
    history = returns.loc[returns["date"] <= "2007-06-30", "ret"]
    assert target["2007-06-30"] == pytest.approx(history.std(ddof=0))


def test_scaled_weight_follows_equation_3():
    dates = pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"])
    realized = pd.DataFrame({"date": dates, "sigma_hat": [0.02, 0.02, 0.002]})
    target = pd.DataFrame({"date": dates, "sigma_target": 0.01})
    state = pd.DataFrame({"date": dates, "I_t": [1, 0, 1]})
    weight = st.compute_scaled_weight(realized, target, state)["weight"]
    # De-levered in the extreme high state, untouched in the middle, capped in the low state.
    assert weight.tolist() == pytest.approx([0.5, 1.0, 2.0])


@pytest.mark.parametrize("scheme", st.SCHEMES)
def test_no_look_ahead(returns, scheme):
    """Changing returns after a mid-month date must leave earlier strategy returns unchanged."""
    cutoff = pd.Timestamp("2012-05-15")
    shocked = returns.copy()
    shocked.loc[shocked["date"] > cutoff, "ret"] *= -5.0
    before, after = (
        st.hold_weights(r, st.compute_weights(r, scheme)).set_index("date")["net_ret"]
        for r in (returns, shocked)
    )
    pd.testing.assert_series_equal(before[:cutoff], after[:cutoff])
    assert not np.allclose(before[cutoff:].iloc[1:], after[cutoff:].iloc[1:])


def test_reference_interface_matches_study_code_path(returns):
    """The benchmark checks run_strategy; the study uses compute_weights and hold_weights."""
    study = st.hold_weights(returns, st.compute_weights(returns, "conditional"))["net_ret"]
    np.testing.assert_array_equal(st.run_strategy(returns)["scaled_ret"], study)


def test_weight_uses_previous_month_and_is_constant_within_month(returns):
    weights = st.compute_weights(returns, "conventional")
    held = st.hold_weights(returns, weights).set_index("date")["weight"]
    expected = weights.set_index("date")["weight"]["2012-03-31"]
    april = held["2012-04"]
    assert april.nunique() == 1
    assert april.iloc[0] == pytest.approx(expected)


def test_transaction_cost_and_carry():
    """Unmanaged position: entry cost on the first live day, then carry only."""
    dates = pd.bdate_range("2000-01-03", "2010-12-31")
    flat = pd.DataFrame({"date": dates, "ret": 0.0})
    held = st.hold_weights(
        flat, st.compute_weights(flat, "unmanaged"), cost_bps=(5.0, 3.0), annual_carry=0.0252
    )
    live = held[held["weight"] > 0]["net_ret"]
    assert live.iloc[0] == pytest.approx(-0.0001 - 0.0003)
    assert live.iloc[1:].to_numpy() == pytest.approx(-0.0001)


def test_no_position_during_warm_up(returns):
    held = st.hold_weights(returns, st.compute_weights(returns, "conditional"))
    assert (held.loc[held["date"] < "2010-01-03", "weight"] == 0).all()
    assert (held.loc[held["date"] >= "2010-01-03", "weight"] > 0).all()


def test_implied_bias_correction_is_walk_forward(returns):
    """If VIX is always twice realized vol, the correction halves it, using past data only."""
    market = returns.set_index("date")["ret"]
    vix = pd.Series(25.0, index=market.index)
    full = implied_signal(market, vix)
    truncated = implied_signal(market[:"2010-06-30"], vix)
    pd.testing.assert_frame_equal(full.iloc[: len(truncated)], truncated)

    realized = st.compute_past_month_volatility(to_frame(market))["sigma_hat"]
    ratio = realized.iloc[1:].mean() / (0.25 / np.sqrt(252))
    assert full["implied"].iloc[-1] == pytest.approx(ratio * full["implied_raw"].iloc[-1])
