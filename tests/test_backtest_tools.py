"""Checks of backtest_tools.py against values worked out by hand.

Run from the repository root with:

    python3 -m pytest

These tests use small hand-made Series only, so they need no data files.
"""

import math

import numpy as np
import pandas as pd
import pytest

import backtest_tools as bt

HAND_PRICES = [10, 11, 12, 11, 13, 12, 11, 10, 11, 12, 14, 13.0]
HAND_SIGNAL = [0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1]


def business_days(n, start="2026-03-02"):
    return pd.bdate_range(start, periods=n)


def hand_prices():
    return pd.Series(HAND_PRICES, index=business_days(len(HAND_PRICES)))


def toy_prices():
    """Four tickers, month-end style dates, for the momentum window tests.

    Formation: 28 Jan to 28 Feb 2025 (1 month). Holding: 28 Feb to 28 Mar.
    Formation returns: A +50%, B +10%, C -10%, D -40%.
    Holding returns:   A +20%, B  0%,  C +5%,  D -10%.
    """
    index = pd.to_datetime(["2025-01-28", "2025-02-14", "2025-02-28",
                            "2025-03-14", "2025-03-28"])
    return pd.DataFrame({
        "A": [100.0, 120.0, 150.0, 160.0, 180.0],
        "B": [100.0, 105.0, 110.0, 108.0, 110.0],
        "C": [100.0, 95.0, 90.0, 92.0, 94.5],
        "D": [100.0, 80.0, 60.0, 57.0, 54.0],
    }, index=index)


# --- returns and equity ----------------------------------------------------

def test_equity_curve_known_value():
    equity = bt.equity_curve(pd.Series([0.1, -0.5, 1.0]))
    assert equity.iloc[-1] == pytest.approx(1.1)
    assert bt.equity_curve(pd.Series([0.1, -0.5, 1.0]), start_value=200).iloc[-1] == pytest.approx(220)


def test_equity_curve_treats_missing_as_zero():
    equity = bt.equity_curve(pd.Series([np.nan, 0.1]))
    assert equity.tolist() == pytest.approx([1.0, 1.1])


def test_simple_and_log_returns_keep_first_row():
    prices = pd.Series([100.0, 110.0, 99.0])
    simple = bt.simple_returns(prices)
    log = bt.log_returns(prices)
    assert len(simple) == 3 and len(log) == 3
    assert math.isnan(simple.iloc[0]) and math.isnan(log.iloc[0])
    assert simple.iloc[1:].tolist() == pytest.approx([0.10, -0.10])
    assert np.exp(log.sum()) - 1 == pytest.approx(99 / 100 - 1)
    assert bt.total_return(simple) == pytest.approx(-0.01)


def test_total_return_of_a_dataframe_is_by_column():
    returns = pd.DataFrame({"a": [0.1, 0.1], "b": [-0.5, 1.0]})
    result = bt.total_return(returns)
    assert result["a"] == pytest.approx(0.21)
    assert result["b"] == pytest.approx(0.0)


# --- signal backtest -------------------------------------------------------

def test_breakout_signal_hand_example():
    signal = bt.breakout_signal(hand_prices(), entry_window=3, exit_window=2)
    assert signal.tolist() == HAND_SIGNAL
    assert signal.name == "signal"
    assert signal.index.equals(hand_prices().index)


def test_breakout_signal_bad_input():
    prices = hand_prices()
    with pytest.raises(ValueError):
        bt.breakout_signal(prices.to_frame("x"))
    with pytest.raises(ValueError):
        bt.breakout_signal(prices.where(prices != 13))
    with pytest.raises(ValueError):
        bt.breakout_signal(prices, entry_window=0)
    with pytest.raises(ValueError):
        bt.breakout_signal(prices, exit_window=0)


def test_signal_to_position_lag():
    signal = pd.Series(HAND_SIGNAL, index=business_days(12), dtype=float)
    with pytest.raises(ValueError, match="lag must be at least 1"):
        bt.signal_to_position(signal, lag=0)
    with pytest.raises(ValueError):
        bt.signal_to_position(signal, lag=-1)
    position = bt.signal_to_position(signal, lag=1)
    assert position.name == "position"
    assert position.iloc[0] == 0.0
    assert position.iloc[1:].tolist() == signal.iloc[:-1].tolist()
    position_2 = bt.signal_to_position(signal, lag=2)
    assert position_2.iloc[:2].tolist() == [0.0, 0.0]
    assert position_2.iloc[2:].tolist() == signal.iloc[:-2].tolist()


def test_count_trades():
    assert bt.count_trades(pd.Series([0, 1, 1, 0, 1])) == 3
    assert bt.count_trades(pd.Series([1, 1, 1])) == 1
    assert bt.count_trades(pd.Series([0.0, 0.0])) == 0


def test_backtest_columns_and_hand_values():
    prices = hand_prices()
    signal = bt.breakout_signal(prices, 3, 2)
    result = bt.backtest_signal(prices, signal)
    assert list(result.columns) == ["price", "asset_return", "signal", "position", "trade",
                                    "cost", "strategy_return", "equity", "buy_hold_equity"]
    assert result["position"].tolist() == [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1]
    assert result["asset_return"].iloc[0] == 0.0
    assert result["trade"].iloc[0] == 0.0
    # long over 13->12, 12->11, 12->14 and 14->13
    expected = (12 / 13) * (11 / 12) * (14 / 12) * (13 / 14)
    assert result["equity"].iloc[-1] == pytest.approx(expected)
    assert bt.total_return(result["strategy_return"]) == pytest.approx(expected - 1)
    assert result["buy_hold_equity"].iloc[-1] == pytest.approx(1.3)
    assert bt.count_trades(result["position"]) == 3


def test_always_long_reproduces_buy_and_hold_and_cash_earns_nothing():
    prices = hand_prices()
    always_long = pd.Series(1.0, index=prices.index)
    result = bt.backtest_signal(prices, always_long)
    # the position starts on the second day, which is the first day with a return
    assert result["position"].tolist() == [0.0] + [1.0] * 11
    assert result["strategy_return"].iloc[1:].tolist() == pytest.approx(
        result["asset_return"].iloc[1:].tolist())
    assert np.allclose(result["equity"], result["buy_hold_equity"])
    always_cash = pd.Series(0.0, index=prices.index)
    cash = bt.backtest_signal(prices, always_cash)
    assert bt.total_return(cash["strategy_return"]) == 0.0
    assert bt.count_trades(cash["position"]) == 0


def test_backtest_costs():
    prices = hand_prices()
    signal = bt.breakout_signal(prices, 3, 2)
    free = bt.backtest_signal(prices, signal)
    costly = bt.backtest_signal(prices, signal, cost_bps=10)
    assert costly["cost"].sum() == pytest.approx(3 * 0.001)
    # the cost falls on the first day each new position is held
    assert costly["cost"].to_numpy().nonzero()[0].tolist() == [5, 7, 10]
    assert bt.total_return(costly["strategy_return"]) < bt.total_return(free["strategy_return"])
    zero = bt.backtest_signal(prices, signal, cost_bps=0)
    assert zero["equity"].equals(free["equity"])


def test_backtest_bad_input():
    prices = hand_prices()
    signal = bt.breakout_signal(prices, 3, 2)
    with pytest.raises(ValueError):
        bt.backtest_signal(prices, signal.iloc[1:])
    with pytest.raises(ValueError):
        bt.backtest_signal(prices, signal, cost_bps=-1)
    with pytest.raises(ValueError):
        bt.backtest_signal(prices, signal, lag=0)
    with_gap = prices.copy()
    with_gap.iloc[3] = np.nan
    with pytest.raises(ValueError):
        bt.backtest_signal(with_gap, signal)


def test_plot_trades_returns_axes_with_markers():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prices = hand_prices()
    result = bt.backtest_signal(prices, bt.breakout_signal(prices, 3, 2))
    ax = bt.plot_trades(result)
    buys, sells = ax.collections[0], ax.collections[1]
    # closes traded: buys on days 4 and 9, sell on day 6
    assert len(buys.get_offsets()) == 2
    assert len(sells.get_offsets()) == 1
    assert buys.get_offsets()[:, 1].tolist() == [13.0, 12.0]
    assert sells.get_offsets()[:, 1].tolist() == [11.0]
    fig, own_ax = plt.subplots()
    assert bt.plot_trades(result, ax=own_ax, start=prices.index[5]) is own_ax
    plt.close("all")


# --- performance -----------------------------------------------------------

def drawdown_example_returns():
    return pd.Series([100, 120, 90, 108, 60, 75.0]).pct_change()


def test_max_drawdown_known_values():
    assert bt.max_drawdown(drawdown_example_returns()) == pytest.approx(-0.5)
    assert bt.max_drawdown(pd.Series([0.01, 0.02, 0.01])) == 0.0
    # a fall from the starting value counts, although no later peak precedes it
    assert bt.max_drawdown(pd.Series([-0.1, 0.05])) == pytest.approx(-0.1)


def test_drawdown_series():
    result = bt.drawdown(drawdown_example_returns())
    assert result.tolist() == pytest.approx([0, 0, -0.25, -0.10, -0.5, -0.375])
    assert (result <= 0).all()


def test_cagr_doubling_over_two_years():
    doubling = pd.Series([2 ** (1 / 504) - 1] * 504)
    assert bt.cagr(doubling) == pytest.approx(2 ** 0.5 - 1)
    monthly = pd.Series([2 ** (1 / 24) - 1] * 24)
    assert bt.cagr(monthly, periods_per_year=12) == pytest.approx(2 ** 0.5 - 1)


def test_cagr_edge_cases():
    with pytest.raises(ValueError):
        bt.cagr(pd.Series([np.nan, np.nan]))
    assert bt.cagr(pd.Series([0.1, -1.0, 0.2])) == -1.0
    # a leading NaN is not counted as a period
    assert bt.cagr(pd.Series([np.nan, 0.1]), periods_per_year=1) == pytest.approx(0.1)


def test_volatility_and_sharpe():
    returns = pd.Series([0.01, -0.005, 0.004, 0.002, -0.003])
    volatility = bt.annualised_volatility(returns)
    assert volatility == pytest.approx(returns.std(ddof=1) * math.sqrt(252))
    assert bt.sharpe_ratio(returns) == pytest.approx(returns.mean() * 252 / volatility)
    assert bt.sharpe_ratio(returns, risk_free_rate=0.02) == pytest.approx(
        (returns.mean() * 252 - 0.02) / volatility)
    assert bt.sharpe_ratio(returns, 0.02) == pytest.approx(
        bt.sharpe_ratio(returns) - 0.02 / volatility)


def test_sharpe_of_constant_returns_is_nan():
    assert math.isnan(bt.sharpe_ratio(pd.Series([0.01] * 10)))
    assert math.isnan(bt.sharpe_ratio(pd.Series([0.0] * 10)))


def test_performance_summary():
    returns = drawdown_example_returns().rename("example")
    summary = bt.performance_summary(returns)
    assert list(summary.columns) == ["total_return", "cagr", "volatility", "sharpe", "max_drawdown"]
    assert list(summary.index) == ["example"]
    assert summary.loc["example", "total_return"] == pytest.approx(-0.25)
    assert summary.loc["example", "max_drawdown"] == pytest.approx(-0.5)
    unnamed = bt.performance_summary(pd.Series([0.01, 0.02]))
    assert list(unnamed.index) == ["strategy"]
    two = bt.performance_summary(pd.DataFrame({"a": [0.01, 0.02], "b": [0.0, -0.01]}))
    assert list(two.index) == ["a", "b"]
    assert two.loc["a", "total_return"] == pytest.approx(1.01 * 1.02 - 1)


def test_break_even_cost():
    prices = pd.Series([10, 11, 12, 11, 13, 15, 17, 16, 18, 20, 19, 22.0],
                       index=business_days(12))
    signal = bt.breakout_signal(prices, 3, 2)
    gross = bt.total_return(bt.backtest_signal(prices, signal)["strategy_return"])
    assert gross > 0
    cost = bt.break_even_cost_bps(prices, signal, upper_bps=5000)
    net = bt.total_return(bt.backtest_signal(prices, signal, cost_bps=cost)["strategy_return"])
    assert abs(net) < 1e-6
    with pytest.raises(ValueError):          # root outside the bracket
        bt.break_even_cost_bps(prices, signal, upper_bps=1.0)
    losing = hand_prices()
    with pytest.raises(ValueError):          # gross return not positive
        bt.break_even_cost_bps(losing, bt.breakout_signal(losing, 3, 2))


# --- cross-sectional momentum ---------------------------------------------

def test_trading_day_on_or_before():
    index = pd.to_datetime(["2020-01-23", "2020-01-24", "2020-01-28"])
    assert bt.trading_day_on_or_before(index, "2020-01-26") == pd.Timestamp("2020-01-24")
    assert bt.trading_day_on_or_before(index, pd.Timestamp("2020-01-28")) == pd.Timestamp("2020-01-28")
    with pytest.raises(ValueError):
        bt.trading_day_on_or_before(index, "2020-01-01")


def test_window_dates():
    index = pd.bdate_range("2020-01-01", "2021-12-31")
    dates = bt.window_dates(index, "2020-10-31", 6, 12, skip_months=1)   # a Saturday
    assert dates["formation_end"] == pd.Timestamp("2020-10-30")
    assert dates["formation_start"] == pd.Timestamp("2020-04-30")
    assert dates["signal_end"] == pd.Timestamp("2020-09-30")
    assert dates["holding_end"] == pd.Timestamp("2021-10-29")            # 30 Oct 2021 is a Saturday
    no_skip = bt.window_dates(index, "2020-10-30", 6, 12)
    assert no_skip["signal_end"] == no_skip["formation_end"]


def test_window_dates_incomplete_windows_raise():
    index = pd.bdate_range("2020-01-01", "2021-12-31")
    with pytest.raises(ValueError, match="incomplete window.*after the last date"):
        bt.window_dates(index, "2021-06-30", 6, 12)
    with pytest.raises(ValueError, match="incomplete window.*before the first date"):
        bt.window_dates(index, "2020-03-31", 6, 12)
    with pytest.raises(ValueError):
        bt.window_dates(index, "2020-10-30", 6, 12, skip_months=6)


def test_eligible_tickers_and_formation_returns():
    prices = toy_prices()
    prices.loc[prices.index[0], "D"] = np.nan
    assert bt.eligible_tickers(prices, "2025-01-28", "2025-02-28") == ["A", "B", "C"]
    assert bt.eligible_tickers(prices, "2025-02-14", "2025-03-28") == ["A", "B", "C", "D"]
    ranked = bt.formation_returns(toy_prices(), "2025-01-28", "2025-02-28")
    assert list(ranked.index) == ["A", "B", "C", "D"]
    assert ranked.tolist() == pytest.approx([0.5, 0.1, -0.1, -0.4])
    assert list(bt.formation_returns(prices, "2025-01-28", "2025-02-28").index) == ["A", "B", "C"]


def test_pick_winners_losers():
    ranked = pd.Series({"A": 0.5, "B": 0.1, "C": -0.1, "D": -0.4})
    assert bt.pick_winners_losers(ranked, 1) == (["A"], ["D"])
    assert bt.pick_winners_losers(ranked, 2) == (["A", "B"], ["D", "C"])
    with pytest.raises(ValueError):
        bt.pick_winners_losers(ranked, 3)
    with pytest.raises(ValueError):
        bt.pick_winners_losers(ranked, 0)


def test_buy_and_hold_values():
    prices = toy_prices()
    values = bt.buy_and_hold_values(prices, ["A", "D"], "2025-02-28", "2025-03-28", capital=1000)
    assert list(values.columns) == ["A", "D", "total"]
    assert values["total"].iloc[0] == pytest.approx(1000)
    assert values["A"].iloc[-1] == pytest.approx(600)        # 500 * 180 / 150
    assert values["D"].iloc[-1] == pytest.approx(450)        # 500 * 54 / 60
    prices.loc[prices.index[3], "A"] = np.nan
    with pytest.raises(ValueError):
        bt.buy_and_hold_values(prices, ["A", "D"], "2025-02-28", "2025-03-28")


def test_momentum_window_toy_example():
    window = bt.momentum_window(toy_prices(), "2025-02-28", formation_months=1,
                                holding_months=1, n=1)
    assert window["dates"]["formation_start"] == pd.Timestamp("2025-01-28")
    assert window["dates"]["holding_end"] == pd.Timestamp("2025-03-28")
    assert window["universe"] == ["A", "B", "C", "D"]
    assert window["winners"] == ["A"]
    assert window["losers"] == ["D"]
    assert window["long_return"] == pytest.approx(0.20)
    assert window["losers_return"] == pytest.approx(-0.10)
    assert window["universe_return"] == pytest.approx((0.20 + 0.0 + 0.05 - 0.10) / 4)
    assert window["long_short_return"] == pytest.approx(0.30)
    assert window["long_values"].iloc[0] == pytest.approx(1.0)
    assert len(window["long_values"]) == 3
    two = bt.momentum_window(toy_prices(), "2025-02-28", 1, 1, n=2)
    assert two["winners"] == ["A", "B"] and two["losers"] == ["D", "C"]
    assert two["long_short_return"] == pytest.approx(0.10 - (-0.025))
    with_cost = bt.momentum_window(toy_prices(), "2025-02-28", 1, 1, n=1, cost_bps=10)
    assert with_cost["long_short_return"] == pytest.approx(0.30 - 0.004)
    with pytest.raises(ValueError):
        bt.momentum_window(toy_prices(), "2025-02-28", 1, 1, n=3)
    with pytest.raises(ValueError, match="incomplete window"):
        bt.momentum_window(toy_prices(), "2025-03-14", 1, 1, n=1)


def synthetic_prices(n_days=700, n_tickers=12, seed=42):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2019-01-01", periods=n_days)
    steps = rng.normal(0.0005, 0.02, size=(n_days, n_tickers))
    prices = pd.DataFrame(100 * np.exp(np.cumsum(steps, axis=0)), index=index,
                          columns=[f"T{i:02d}" for i in range(n_tickers)])
    prices.iloc[:150, 0] = np.nan           # one late starter
    return prices


def test_repeated_windows_agrees_with_momentum_window():
    prices = synthetic_prices()
    results = bt.repeated_windows(prices, formation_months=3, holding_months=6, n=2,
                                  skip_months=1, cost_bps=5)
    assert results.index.name == "formation_end"
    assert list(results.columns) == ["holding_end", "n_universe", "long_return",
                                     "losers_return", "universe_return", "long_short_return"]
    assert results.index.is_monotonic_increasing and results.index.is_unique
    # every valid day and no other
    first, last = results.index[0], results.index[-1]
    assert first - pd.DateOffset(months=3) >= prices.index[0]
    assert last + pd.DateOffset(months=6) <= prices.index[-1]
    position = prices.index.get_loc(last)
    assert prices.index[position + 1] + pd.DateOffset(months=6) > prices.index[-1]
    assert set(results["n_universe"]) == {11, 12}
    for formation_end in [results.index[0], results.index[len(results) // 2], results.index[-1]]:
        window = bt.momentum_window(prices, formation_end, 3, 6, n=2, skip_months=1, cost_bps=5)
        row = results.loc[formation_end]
        assert row["holding_end"] == window["dates"]["holding_end"]
        assert row["n_universe"] == len(window["universe"])
        for key in ["long_return", "losers_return", "universe_return", "long_short_return"]:
            assert row[key] == pytest.approx(window[key], abs=1e-12)


def test_repeated_windows_explicit_ends():
    prices = synthetic_prices()
    ends = ["2019-12-31", "2020-06-30"]
    results = bt.repeated_windows(prices, 3, 6, n=2, formation_ends=ends)
    assert len(results) == 2
    assert np.allclose(results["long_short_return"],
                       results["long_return"] - results["losers_return"])
    with pytest.raises(ValueError, match="incomplete window"):
        bt.repeated_windows(prices, 3, 6, n=2, formation_ends=["2019-12-31", "2021-08-31"])


def test_chained_windows():
    prices = synthetic_prices()
    daily, windows = bt.chained_windows(prices, "2019-07-31", formation_months=3,
                                        holding_months=6, n=2)
    assert list(daily.columns) == ["winners", "losers", "universe", "long_short"]
    assert list(windows.columns) == ["holding_end", "n_universe", "long_return",
                                     "losers_return", "universe_return", "long_short_return"]
    assert daily.index.is_monotonic_increasing and daily.index.is_unique
    assert not daily.isna().any().any()
    # each window starts where the previous one ended
    assert windows.index[1:].tolist() == windows["holding_end"].iloc[:-1].tolist()
    assert daily.index[-1] == windows["holding_end"].iloc[-1]
    # one more window would not fit
    assert windows["holding_end"].iloc[-1] + pd.DateOffset(months=6) > prices.index[-1]
    assert np.allclose(daily["long_short"], daily["winners"] - daily["losers"])
    # compounding the daily returns inside a window reproduces the window's return
    for formation_end, row in windows.iterrows():
        inside = daily.loc[(daily.index > formation_end) & (daily.index <= row["holding_end"])]
        assert bt.total_return(inside["winners"]) == pytest.approx(row["long_return"])
        assert bt.total_return(inside["losers"]) == pytest.approx(row["losers_return"])
        assert bt.total_return(inside["universe"]) == pytest.approx(row["universe_return"])
    with pytest.raises(ValueError, match="incomplete window"):
        bt.chained_windows(prices, "2019-01-31", 3, 6, n=2)


# --- regression ------------------------------------------------------------

def test_alpha_beta_recovers_a_known_line():
    rng = np.random.default_rng(42)
    market = pd.Series(rng.normal(0.0004, 0.01, 250), index=business_days(250))
    fit = bt.alpha_beta(1.5 * market + 0.001, market)
    assert list(fit.index) == ["alpha", "alpha_annual", "alpha_se", "alpha_t", "beta",
                               "beta_se", "beta_t", "r_squared", "n_obs"]
    assert fit["beta"] == pytest.approx(1.5)
    assert fit["alpha"] == pytest.approx(0.001)
    assert fit["alpha_annual"] == pytest.approx(0.252)
    assert fit["r_squared"] == pytest.approx(1.0)
    assert fit["n_obs"] == 250
    levered = bt.alpha_beta(1.5 * market, market)
    assert levered["beta"] == pytest.approx(1.5, abs=1e-12)
    assert levered["alpha"] == pytest.approx(0.0, abs=1e-12)


def test_alpha_beta_matches_cov_over_var_and_joins_on_dates():
    rng = np.random.default_rng(7)
    market = pd.Series(rng.normal(0, 0.01, 300), index=business_days(300))
    strategy = 0.6 * market + pd.Series(rng.normal(0.0002, 0.005, 300), index=market.index)
    strategy = strategy.iloc[20:]               # different start
    market.iloc[100] = np.nan                   # one missing day
    fit = bt.alpha_beta(strategy, market, periods_per_year=12)
    both = pd.concat([strategy, market], axis=1, join="inner").dropna()
    assert fit["n_obs"] == len(both) == 279
    assert fit["beta"] == pytest.approx(both.iloc[:, 0].cov(both.iloc[:, 1]) / both.iloc[:, 1].var())
    assert fit["alpha_annual"] == pytest.approx(fit["alpha"] * 12)
    assert fit["alpha_t"] == pytest.approx(fit["alpha"] / fit["alpha_se"])
    assert fit["beta_t"] == pytest.approx(fit["beta"] / fit["beta_se"])


def test_alpha_beta_bad_input():
    index = business_days(5)
    market = pd.Series([0.01, -0.01, 0.02, 0.0, 0.01], index=index)
    with pytest.raises(ValueError):
        bt.alpha_beta(market.iloc[:2], market)
    with pytest.raises(ValueError):
        bt.alpha_beta(market, pd.Series(0.01, index=index))


# --- loaders ---------------------------------------------------------------

def test_load_prices_rejects_unknown_names():
    with pytest.raises(ValueError, match="asx_prices"):
        bt.load_prices("not_a_file")


def test_constants():
    assert bt.TRADING_DAYS == 252
    assert bt.DATA_DIR.endswith("data")
