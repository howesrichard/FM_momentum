"""Checks that the committed data files and data/check_values.json agree
with backtest_tools.py.

Run from the repository root with:

    python3 -m pytest

If these fail after a data rebuild, rerun tools/make_check_values.py and
re-execute the notebooks (tools/run_notebooks.py): the numbers they quote have changed.
"""

import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest

import backtest_tools as bt

TOLERANCE = 1e-6


@pytest.fixture(scope="module")
def check():
    with open(os.path.join(bt.DATA_DIR, "check_values.json")) as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def asx():
    return bt.load_prices("asx_prices")


@pytest.fixture(scope="module")
def ndx():
    return bt.load_prices("ndx_prices")


def is_clean_index(frame):
    return (isinstance(frame.index, pd.DatetimeIndex) and frame.index.is_monotonic_increasing
            and frame.index.is_unique and frame.index.name == "Date")


# --- the files load and have the recorded shape -----------------------------

def test_check_values_has_the_fixed_keys(check):
    expected = ["meta", "asx", "cba_breakout", "ndx", "single_window", "survivorship",
                "original_loop", "repeated", "non_overlapping", "chained", "regression",
                "factors", "crash_2009"]
    for key in expected:
        assert key in check, key
    # one level down: the groups the notebooks quote from
    second_level = {
        "cba_breakout": ["total_return", "buy_hold_total_return", "trades", "entries", "exits",
                         "time_in_market", "total_return_no_lag", "break_even_cost_bps"],
        "single_window": ["dates", "winners", "losers", "long_end", "losers_end", "universe_end",
                          "qqq_end", "qqew_end", "long_short_profit"],
        "survivorship": ["ew_universe_cagr", "qqew_cagr", "qqq_cagr", "ndx_cagr"],
        "original_loop": ["start_dates", "exact_zeros", "truncated_holding",
                          "truncated_formation"],
        "repeated": ["n_windows", "mean_long_short", "std_long_short", "naive_t",
                     "lag1_autocorrelation"],
        "chained": ["n_windows", "n_days", "total_return", "cagr", "volatility", "sharpe",
                    "max_drawdown", "windows"],
        "factors": ["rows", "mom_mean", "mom_t", "mom_months", "worst_months", "mom_beta_full"],
        "crash_2009": ["table", "cum_mar_may", "cum_jul08_feb09", "mom_beta_2009", "mom_1932"],
    }
    for group, keys in second_level.items():
        for key in keys:
            assert key in check[group], (group, key)
    for name, fit in check["regression"].items():
        assert sorted(fit) == ["alpha_annual", "alpha_t", "beta", "beta_se", "n_obs",
                               "r_squared"], name
    assert len(check["non_overlapping"]) == 4


def test_asx_file(asx, check):
    assert is_clean_index(asx)
    assert list(asx.columns) == ["BHP.AX", "CBA.AX", "CSL.AX", "WES.AX", "WOW.AX", "STW.AX"]
    assert len(asx) == check["asx"]["rows"]
    assert str(asx.index[0].date()) == check["asx"]["first_date"]
    assert str(asx.index[-1].date()) == check["asx"]["last_date"]
    assert (asx.min() > 0).all()


def test_loader_contract_nothing_is_filled(asx, ndx, check):
    assert bt.load_prices("asx_prices").index.name == "Date"
    assert asx.isna().sum().to_dict() == check["asx"]["missing"]
    assert asx["CBA.AX"].notna().all()
    # in the Nasdaq file the only gaps are before a ticker's first price
    for ticker in ndx.columns:
        after_first = ndx[ticker].loc[ndx[ticker].first_valid_index():]
        assert after_first.notna().all(), ticker


def test_amd_file():
    amd = bt.load_prices("amd_prices")
    assert is_clean_index(amd)
    assert list(amd.columns) == ["AMD"]
    assert amd["AMD"].notna().all() and (amd["AMD"] > 0).all()
    assert len(amd.loc["2020-01-01":"2021-12-31"]) == 505


def test_ndx_files(ndx, check):
    benchmarks = bt.load_prices("ndx_benchmarks")
    constituents = bt.load_constituents()
    assert is_clean_index(ndx) and is_clean_index(benchmarks)
    assert len(constituents) == 101 and len(set(constituents)) == 101
    assert ndx.shape == (check["ndx"]["rows"], check["ndx"]["columns"])
    assert ndx.dropna(axis=1).shape[1] == check["ndx"]["complete_columns"]
    assert sorted(set(constituents) - set(ndx.columns)) == check["ndx"]["no_data"]
    assert set(ndx.columns) <= set(constituents)
    assert list(benchmarks.columns) == ["QQQ", "QQEW", "^NDX"]
    assert benchmarks.index.equals(ndx.index)
    assert benchmarks.notna().all().all()
    late = {t: str(ndx[t].first_valid_index().date()) for t in ndx.columns
            if ndx[t].first_valid_index() != ndx.index[0]}
    assert late == check["ndx"]["late_starters"]


def test_factor_file(check):
    factors = bt.load_factors()
    assert is_clean_index(factors)
    assert list(factors.columns) == ["mkt_rf", "rf", "mom", "losers", "winners"]
    assert len(factors) == check["factors"]["rows"]
    assert str(factors.index[0].date()) == check["factors"]["first_month"]
    assert str(factors.index[-1].date()) == check["factors"]["last_month"]
    assert factors.notna().all().all()
    months = factors.index.to_period("M")
    assert all((later - earlier).n == 1 for earlier, later in zip(months[:-1], months[1:]))
    assert factors.abs().max().max() < 2          # decimals, not per cent
    assert factors["mom"].mean() == pytest.approx(check["factors"]["mom_mean"]["full"], abs=TOLERANCE)


def test_load_prices_options(asx):
    two = bt.load_prices("asx_prices", tickers=["CBA.AX", "BHP.AX"], start="2020-02-20",
                         end="2020-03-23")
    assert list(two.columns) == ["CBA.AX", "BHP.AX"]
    assert two.index[0] == pd.Timestamp("2020-02-20") and two.index[-1] == pd.Timestamp("2020-03-23")
    assert isinstance(bt.load_prices("asx_prices", tickers=["CBA.AX"]), pd.DataFrame)
    with pytest.raises(KeyError, match="XYZ.AX"):
        bt.load_prices("asx_prices", tickers=["XYZ.AX"])
    with pytest.raises(ValueError):
        bt.load_prices("asx_prices", start="2030-01-01")
    with pytest.raises(ValueError):
        bt.load_prices("prices")


# --- canonical values are reproduced by the module ---------------------------

def test_cba_breakout(asx, check):
    expected = check["cba_breakout"]
    close = asx["CBA.AX"]
    signal = bt.breakout_signal(close, 20, 10)
    result = bt.backtest_signal(close, signal)
    assert set(signal.unique()) == {0.0, 1.0}
    assert bt.total_return(result["strategy_return"]) == pytest.approx(
        expected["total_return"], abs=TOLERANCE)
    assert result["buy_hold_equity"].iloc[-1] - 1 == pytest.approx(
        expected["buy_hold_total_return"], abs=TOLERANCE)
    assert bt.count_trades(result["position"]) == expected["trades"]
    changes = result["position"].diff()
    entries = int((changes > 0).sum())
    exits = int((changes < 0).sum())
    assert entries == expected["entries"]
    assert exits == expected["exits"]
    assert entries + exits == bt.count_trades(result["position"])
    assert entries - exits in (0, 1)
    assert result["position"].mean() == pytest.approx(expected["time_in_market"], abs=TOLERANCE)
    assert bt.total_return(signal * result["asset_return"]) == pytest.approx(
        expected["total_return_no_lag"], abs=TOLERANCE)
    assert expected["total_return_no_lag"] > expected["total_return"]
    assert bt.max_drawdown(result["strategy_return"]) == pytest.approx(
        expected["max_drawdown"], abs=TOLERANCE)
    assert bt.sharpe_ratio(result["asset_return"]) == pytest.approx(
        expected["buy_hold_sharpe"], abs=TOLERANCE)
    assert (close > close.rolling(20).max()).sum() == expected["never_true_without_shift"] == 0
    assert len(close.loc["2020-01-01":"2020-01-31"]) == expected["january_2020_rows"]


def test_break_even_cost(asx, check):
    close = asx["CBA.AX"]
    signal = bt.breakout_signal(close, 20, 10)
    cost = bt.break_even_cost_bps(close, signal)
    assert cost == pytest.approx(check["cba_breakout"]["break_even_cost_bps"], abs=1e-4)
    net = bt.total_return(bt.backtest_signal(close, signal, cost_bps=cost)["strategy_return"])
    assert abs(net) < 1e-6


def test_single_window(ndx, check):
    expected = check["single_window"]
    prices_full = ndx.dropna(axis=1)
    window = bt.momentum_window(prices_full, "2016-06-30", formation_months=12,
                                holding_months=24, n=5)
    assert {k: str(v.date()) for k, v in window["dates"].items()} == expected["dates"]
    assert len(window["universe"]) == expected["n_universe_full"]
    assert window["winners"] == expected["winners"]
    assert window["losers"] == expected["losers"]
    assert not set(window["winners"]) & set(window["losers"])
    assert window["long_values"].iloc[-1] == pytest.approx(expected["long_end"], abs=TOLERANCE)
    assert window["losers_values"].iloc[-1] == pytest.approx(expected["losers_end"], abs=TOLERANCE)
    assert window["long_short_return"] == pytest.approx(expected["long_short_profit"], abs=TOLERANCE)
    by_window_rule = bt.momentum_window(ndx, "2016-06-30", 12, 24, n=5)
    assert len(by_window_rule["universe"]) == expected["n_universe_window"]
    assert len(by_window_rule["universe"]) >= prices_full.shape[1]


def test_repeated_windows(ndx, check):
    expected = check["repeated"]
    prices_full = ndx.dropna(axis=1)
    results = bt.repeated_windows(prices_full)
    assert len(results) == expected["n_windows"]
    assert str(results.index[0].date()) == expected["first_end"]
    assert str(results.index[-1].date()) == expected["last_end"]
    assert results["holding_end"].isin(prices_full.index).all()
    assert (results["long_short_return"] != 0).all()
    assert results.index[-1] + pd.DateOffset(months=12) <= prices_full.index[-1]
    assert results["long_short_return"].mean() == pytest.approx(
        expected["mean_long_short"], abs=TOLERANCE)
    assert results["long_return"].mean() == pytest.approx(expected["mean_winners"], abs=TOLERANCE)
    assert np.allclose(results["long_short_return"],
                       results["long_return"] - results["losers_return"])
    # one row agrees with the single-window function
    day = results.index[1000]
    one = bt.momentum_window(prices_full, day, formation_months=6, holding_months=12, n=10)
    assert results.loc[day, "long_short_return"] == pytest.approx(one["long_short_return"], abs=1e-12)
    # the non-overlapping samples
    for sample in check["non_overlapping"]:
        ends = pd.to_datetime(sample["ends"])
        values = results.loc[ends, "long_short_return"]
        assert len(values) == sample["n"]
        assert values.mean() == pytest.approx(sample["mean"], abs=TOLERANCE)
        assert values.std() == pytest.approx(sample["std"], abs=TOLERANCE)
        standard_error = values.std() / np.sqrt(len(values))
        assert values.mean() / standard_error == pytest.approx(sample["t"], abs=TOLERANCE)
        # the windows of one sample do not overlap
        holding_ends = results.loc[ends, "holding_end"]
        assert (holding_ends.to_numpy()[:-1] <= ends.to_numpy()[1:]).all()
    long_short = results["long_short_return"]
    assert long_short.std() == pytest.approx(expected["std_long_short"], abs=TOLERANCE)
    naive_t = long_short.mean() / (long_short.std() / np.sqrt(len(long_short)))
    assert naive_t == pytest.approx(expected["naive_t"], abs=TOLERANCE)
    assert long_short.autocorr(1) == pytest.approx(expected["lag1_autocorrelation"], abs=TOLERANCE)


def test_chained_windows(ndx, check):
    expected = check["chained"]
    prices_full = ndx.dropna(axis=1)
    daily, windows = bt.chained_windows(prices_full, "2011-01-31")
    assert len(windows) == expected["n_windows"]
    assert str(windows.index[0].date()) == expected["first_end"]
    assert str(windows["holding_end"].iloc[-1].date()) == expected["last_holding_end"]
    assert daily.index.is_monotonic_increasing and daily.index.is_unique
    first = windows.iloc[0]
    inside = daily.loc[:first["holding_end"], "winners"]
    assert bt.total_return(inside) == pytest.approx(first["long_return"])
    for column in ["winners", "losers", "universe", "long_short"]:
        assert bt.cagr(daily[column]) == pytest.approx(expected["cagr"][column], abs=TOLERANCE)
    # every chained window is also a row of the repeated-window table
    results = bt.repeated_windows(prices_full, formation_ends=list(windows.index))
    assert np.allclose(results["long_return"], windows["long_return"])
    assert np.allclose(results["losers_return"], windows["losers_return"])


def test_regressions(asx, check):
    expected = check["regression"]
    returns = bt.simple_returns(asx)
    fit = bt.alpha_beta(returns["CBA.AX"], returns["STW.AX"])
    assert fit["beta"] == pytest.approx(expected["cba_on_stw"]["beta"], abs=TOLERANCE)
    assert fit["alpha_annual"] == pytest.approx(expected["cba_on_stw"]["alpha_annual"], abs=TOLERANCE)
    assert fit["n_obs"] == expected["cba_on_stw"]["n_obs"]
    both = returns[["CBA.AX", "STW.AX"]].dropna()
    assert fit["beta"] == pytest.approx(both["CBA.AX"].cov(both["STW.AX"]) / both["STW.AX"].var())
    levered = bt.alpha_beta(1.5 * returns["STW.AX"], returns["STW.AX"])
    assert levered["beta"] == pytest.approx(1.5, abs=1e-12)
    assert levered["alpha"] == pytest.approx(0.0, abs=1e-12)


FIT_KEYS = ["alpha_annual", "alpha_t", "beta", "beta_se", "r_squared", "n_obs"]


def assert_fit_matches(fit, expected, name):
    for key in FIT_KEYS:
        assert fit[key] == pytest.approx(expected[key], abs=TOLERANCE), (name, key)


def test_every_regression_entry(asx, ndx, check):
    expected = check["regression"]
    asx_returns = bt.simple_returns(asx)
    market = asx_returns["STW.AX"]
    close = asx["CBA.AX"]
    strategy = bt.backtest_signal(close, bt.breakout_signal(close, 20, 10))["strategy_return"]
    prices_full = ndx.dropna(axis=1)
    qqq = bt.load_prices("ndx_benchmarks")["QQQ"].pct_change()
    window = bt.momentum_window(prices_full, "2016-06-30", formation_months=12,
                                holding_months=24, n=5)
    window_winner_returns = window["long_values"].pct_change().dropna()
    daily, _ = bt.chained_windows(prices_full, "2011-01-31")
    fits = {
        "cba_on_stw": bt.alpha_beta(asx_returns["CBA.AX"], market),
        "bhp_on_stw": bt.alpha_beta(asx_returns["BHP.AX"], market),
        "breakout_on_stw": bt.alpha_beta(strategy, market),
        "breakout_on_cba": bt.alpha_beta(strategy, asx_returns["CBA.AX"]),
        "window_winners_on_qqq": bt.alpha_beta(window_winner_returns, qqq),
        "chained_winners_on_qqq": bt.alpha_beta(daily["winners"], qqq),
        "chained_losers_on_qqq": bt.alpha_beta(daily["losers"], qqq),
        "chained_universe_on_qqq": bt.alpha_beta(daily["universe"], qqq),
        "chained_long_short_on_qqq": bt.alpha_beta(daily["long_short"], qqq),
        "levered_market": bt.alpha_beta(1.5 * market, market),
    }
    assert sorted(fits) == sorted(expected)
    for name, fit in fits.items():
        assert_fit_matches(fit, expected[name], name)
    # beta is covariance over variance, worked without the module
    both = pd.concat([strategy, market], axis=1, join="inner").dropna()
    by_hand = both.iloc[:, 0].cov(both.iloc[:, 1]) / both.iloc[:, 1].var()
    assert by_hand == pytest.approx(expected["breakout_on_stw"]["beta"], abs=TOLERANCE)


def test_survivorship(ndx, check):
    expected = check["survivorship"]
    prices_full = ndx.dropna(axis=1)
    benchmarks = bt.load_prices("ndx_benchmarks")
    equal_weight = prices_full.pct_change().mean(axis=1)
    assert bt.cagr(equal_weight) == pytest.approx(expected["ew_universe_cagr"], abs=TOLERANCE)
    for column, key in [("QQEW", "qqew_cagr"), ("QQQ", "qqq_cagr"), ("^NDX", "ndx_cagr")]:
        assert bt.cagr(benchmarks[column].pct_change()) == pytest.approx(
            expected[key], abs=TOLERANCE)
        # CAGR worked from the first and last price, without the module:
        # the series has one return fewer than it has prices
        price = benchmarks[column]
        by_hand = (price.iloc[-1] / price.iloc[0]) ** (252 / (len(price) - 1)) - 1
        assert by_hand == pytest.approx(expected[key], abs=TOLERANCE)
    # the survivor universe beats every benchmark you could have held
    assert expected["ew_universe_cagr"] > max(expected["qqew_cagr"], expected["qqq_cagr"])


def test_original_loop_counts_are_consistent(ndx, check):
    # The loop itself lives in tools/make_check_values.py and in notebook 5.
    # These checks tie its recorded counts to the price file.
    expected = check["original_loop"]
    prices_full = ndx.dropna(axis=1)
    assert expected["start_dates"] == len(prices_full) - 12
    last_date = prices_full.index[-1]
    starts = prices_full.index[:-12]
    intended_signal_ends = [start + pd.DateOffset(months=6) - pd.DateOffset(days=1)
                            for start in starts]
    truncated_formation = sum(end > last_date for end in intended_signal_ends)
    assert truncated_formation == expected["truncated_formation"]
    assert expected["exact_zeros"] == expected["one_row_holding"] == expected["near_zeros"]
    assert expected["truncated_holding"] > expected["truncated_formation"]


def test_original_loop_is_reproduced(ndx, check):
    # Run the old loop itself (kept in tools/make_check_values.py, bug
    # included) and compare what it produces with the recorded values.
    tool_path = os.path.join(os.path.dirname(bt.DATA_DIR), "tools", "make_check_values.py")
    spec = importlib.util.spec_from_file_location("make_check_values", tool_path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    expected = check["original_loop"]
    prices_full = ndx.dropna(axis=1)
    old = tool.original_loop(prices_full)
    last_date = prices_full.index[-1]

    assert len(old) == expected["start_dates"]
    assert int((old["outcome"] == 0).sum()) == expected["exact_zeros"]
    assert int((old["outcome"].abs() < 0.01).sum()) == expected["near_zeros"]
    assert int((old["holding_rows"] == 1).sum()) == expected["one_row_holding"]
    assert int((old["intended_holding_end"] > last_date).sum()) == expected["truncated_holding"]
    assert int((old["intended_signal_end"] > last_date).sum()) == expected["truncated_formation"]
    assert int(old["signal_rows"].iloc[-1]) == expected["last_start_signal_rows"]
    assert int(old["holding_rows"].iloc[-1]) == expected["last_start_holding_rows"]
    assert np.isclose(old["outcome"].mean(), expected["mean_dollars"], rtol=1e-9, atol=1e-4)
    assert np.isclose(old["outcome"].std(), expected["std_dollars"], rtol=1e-9, atol=1e-4)


def test_factor_statistics(check):
    expected = check["factors"]
    mom = bt.load_factors()["mom"]
    periods = {
        "full": mom,
        "1927_1989": mom.loc[:"1989-12"],
        "1990_on": mom.loc["1990-01":],
        "2000_on": mom.loc["2000-01":],
        "2010_07_2021_06": mom.loc["2010-07":"2021-06"],
    }
    for name, series in periods.items():
        assert len(series) == expected["mom_months"][name], name
        assert series.mean() == pytest.approx(expected["mom_mean"][name], abs=TOLERANCE), name
        t_statistic = series.mean() / (series.std() / np.sqrt(len(series)))
        assert t_statistic == pytest.approx(expected["mom_t"][name], abs=TOLERANCE), name
    worst = mom.nsmallest(len(expected["worst_months"]))
    assert [str(month.date()) for month in worst.index] == [
        row["month"] for row in expected["worst_months"]]
    assert np.allclose(worst.to_numpy(), [row["mom"] for row in expected["worst_months"]],
                       atol=TOLERANCE)


def test_crash_2009(check):
    factors = bt.load_factors()
    spring = factors.loc["2009-03":"2009-05"]
    assert bt.total_return(spring["mom"]) == pytest.approx(
        check["crash_2009"]["cum_mar_may"]["mom"], abs=TOLERANCE)
    assert check["crash_2009"]["cum_mar_may"]["mom"] < 0
    assert len(check["crash_2009"]["table"]) == 16
    columns = ["mkt_rf", "losers", "winners", "mom"]
    table = factors.loc["2008-09":"2009-12", columns]
    assert [month.strftime("%Y-%m") for month in table.index] == list(check["crash_2009"]["table"])
    for month, row in table.iterrows():
        recorded = check["crash_2009"]["table"][month.strftime("%Y-%m")]
        for column in columns:
            assert row[column] == pytest.approx(recorded[column], abs=TOLERANCE), (month, column)
    for label, first, last in [("cum_mar_may", "2009-03", "2009-05"),
                               ("cum_jul08_feb09", "2008-07", "2009-02")]:
        part = factors.loc[first:last]
        recorded = check["crash_2009"][label]
        assert bt.total_return(part["mkt_rf"] + part["rf"]) == pytest.approx(
            recorded["market"], abs=TOLERANCE)
        for column in ["losers", "winners", "mom"]:
            assert (1 + part[column]).prod() - 1 == pytest.approx(recorded[column], abs=TOLERANCE)
    year = factors.loc["2009-01":"2009-12"]
    fit_2009 = bt.alpha_beta(year["mom"], year["mkt_rf"], periods_per_year=12)
    assert fit_2009["beta"] == pytest.approx(check["crash_2009"]["mom_beta_2009"], abs=TOLERANCE)
    assert fit_2009["beta_se"] == pytest.approx(
        check["crash_2009"]["mom_beta_2009_se"], abs=TOLERANCE)
    fit = bt.alpha_beta(factors["mom"], factors["mkt_rf"], periods_per_year=12)
    assert fit["beta"] == pytest.approx(check["factors"]["mom_beta_full"], abs=TOLERANCE)
