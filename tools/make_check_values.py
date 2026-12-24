"""Write data/check_values.json: the canonical numbers the notebooks quote.

For maintainers only. Run from the repository root after tools/build_data.py:

    python3 tools/make_check_values.py

Every number is computed from the committed files in data/ with the
functions in backtest_tools.py. The notebooks compute the same numbers in
their own cells; tests/test_snapshot.py checks most of them. Floats are
rounded to 6 decimals. The "notes" entry says how each group is defined.
"""

import json
import math
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import backtest_tools as bt  # noqa: E402

# The shared constants of the week's notebooks.
TICKER = "CBA.AX"
MARKET = "STW.AX"
ENTRY_WINDOW = 20
EXIT_WINDOW = 10
COST_BPS = 10
FORMATION_END = "2016-06-30"
FORMATION_MONTHS = 6
HOLDING_MONTHS = 12
N_POSITIONS = 10
FIRST_FORMATION_END = "2011-01-31"
NON_OVERLAPPING_FIRST_ENDS = ["2011-01-31", "2011-04-30", "2011-07-31", "2011-10-31"]

NOTES = {
    "general": "Decimals unless a key says otherwise (0.05 is 5%). Dates are YYYY-MM-DD. "
               "Built by tools/make_check_values.py from the files in data/.",
    "cba_breakout": "close = bt.load_prices('asx_prices')['CBA.AX']; signal = "
                    "bt.breakout_signal(close, 20, 10); result = bt.backtest_signal(close, signal). "
                    "Strategy measures use result['strategy_return'] and buy-and-hold measures "
                    "use result['asset_return'] (first row 0.0), risk-free rate 0. "
                    "total_return_no_lag is the deliberately wrong signal * asset_return. "
                    "time_in_market is result['position'].mean(). "
                    "never_true_without_shift is (close > close.rolling(20).max()).sum(). "
                    "january_2020_rows is len(close.loc['2020-01-01':'2020-01-31']).",
    "single_window": "prices_full = prices.dropna(axis=1). bt.momentum_window(prices_full, "
                     "'2016-06-30', formation_months=12, holding_months=24, n=5). long_end, "
                     "losers_end and universe_end are end values per 1.0 invested; "
                     "universe_window_end is the same call on prices (the window-by-window "
                     "universe, n_universe_window names). qqq_end, qqew_end and ndx_end are the "
                     "benchmarks rebased to 1.0 at the formation end. long_short_profit is per "
                     "1.0 a side (multiply by CAPITAL for dollars). nvda_final_weight is NVDA's "
                     "share of the winners' value on the last holding day. The skip1 entries use "
                     "skip_months=1.",
    "survivorship": "CAGR over the whole file. ew_universe_cagr is bt.cagr of "
                    "prices_full.pct_change().mean(axis=1) (equal dollars, rebalanced daily); "
                    "the others are bt.cagr of each benchmark's pct_change().",
    "original_loop": "The loop of the old rolling_window.ipynb, kept as original_loop() in "
                     "tools/make_check_values.py: start dates prices_full.index[0:-12]; signal "
                     "window prices_full[start : start + 6 months - 1 day]; ten highest and ten "
                     "lowest on last row over first row; holding window prices_full[signal_end : "
                     "signal_end + 12 months - 1 day]; outcome = long value - short value on "
                     "the last row, in dollars, with 1,000,000 a side. exact_zeros counts "
                     "outcomes == 0; near_zeros counts abs(outcome) < 0.01 dollars (floating "
                     "point can leave a one-row window a tiny fraction of a cent from zero); "
                     "one_row_holding counts holding windows of a single row. truncated_holding: "
                     "the intended holding end is after the last date in the data. "
                     "truncated_formation: the intended signal end is after the last date.",
    "repeated": "results = bt.repeated_windows(prices_full) (6 months, 12 months, n=10). "
                "std is the sample standard deviation. naive_t = mean / (std / sqrt(n)). "
                "lag1_autocorrelation = results['long_short_return'].autocorr(lag=1). "
                "mean_qqew_12m and mean_qqq_12m: the mean over the same windows of the "
                "benchmark's return from formation_end to holding_end. month_end_windows: "
                "formation ends that are the last trading day of their month in the price index.",
    "non_overlapping": "For each first formation end F in 2011-01-31, 2011-04-30, 2011-07-31, "
                       "2011-10-31: ends = [bt.trading_day_on_or_before(index, F + "
                       "pd.DateOffset(months=12 * k)) for k = 0, 1, ...] while the end is in "
                       "results.index; then the long_short_return of results.loc[ends].",
    "chained": "daily, windows = bt.chained_windows(prices_full, '2011-01-31'). Measures are "
               "bt.performance_summary(daily), by column, risk-free rate 0.",
    "regression": "Each entry is bt.alpha_beta(strategy, market). ASX: returns = "
                  "bt.simple_returns(bt.load_prices('asx_prices')); market is returns['STW.AX'] "
                  "or returns['CBA.AX']; the breakout series is result['strategy_return']. "
                  "levered_market is 1.5 * returns['STW.AX'] on returns['STW.AX'] (a perfect "
                  "fit, so alpha is zero to rounding error and its t-statistic means "
                  "nothing). window_winners_on_qqq: daily "
                  "pct_change of the single window's long_values on QQQ's pct_change. "
                  "chained_*: columns of daily on QQQ's pct_change. alpha_annual = alpha * 252.",
    "factors": "factors = bt.load_factors(). Sub-periods: full; 1927_1989 = "
               ".loc[:'1989-12']; 1990_on = .loc['1990-01':]; 2000_on = .loc['2000-01':]; "
               "2010_07_2021_06 = .loc['2010-07':'2021-06']. mom_mean is per month; mom_t = "
               "mean / (std / sqrt(n)). mom_alpha_full and mom_beta_full: bt.alpha_beta("
               "factors['mom'], factors['mkt_rf'], periods_per_year=12); alpha is per month. "
               "mom_max_drawdown_since_2000: bt.max_drawdown(factors['mom'].loc['2000-01':]).",
    "crash_2009": "table: factors.loc['2008-09':'2009-12'] as decimals. Cumulative returns "
                  "compound the monthly returns; 'market' is mkt_rf + rf (the market's total "
                  "return). mom_beta_2009: bt.alpha_beta on the twelve months of 2009.",
}


def tidy(value):
    """Make a value safe for JSON: round floats, turn NaN into None, dates into text."""
    if isinstance(value, dict):
        return {str(tidy_key(k)): tidy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [tidy(v) for v in value]
    if isinstance(value, pd.Series):
        return tidy(value.to_dict())
    if isinstance(value, pd.Timestamp):
        return str(value.date())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if math.isnan(value) or math.isinf(value):
            return None
        return round(float(value), 6)
    return value


def tidy_key(key):
    return str(key.date()) if isinstance(key, pd.Timestamp) else key


def fit_summary(fit):
    keys = ["alpha_annual", "alpha_t", "beta", "beta_se", "r_squared", "n_obs"]
    summary = {key: fit[key] for key in keys}
    summary["n_obs"] = int(fit["n_obs"])
    return summary


def original_loop(prices_full, num_positions=10, signal_months=6, trading_months=12,
                  portfolio_size=1_000_000):
    """The loop the old rolling_window.ipynb contained, bug included.

    Returns a DataFrame indexed by start date with the dollar outcome and the
    lengths and intended ends of the two windows.
    """
    rows = []
    for start in prices_full.index[0:-trading_months]:
        intended_signal_end = start + pd.DateOffset(months=signal_months) - pd.DateOffset(days=1)
        signal_window = prices_full[start:intended_signal_end]
        rebased = signal_window / signal_window.iloc[0]
        top = rebased.iloc[-1].nlargest(num_positions).index
        bottom = rebased.iloc[-1].nsmallest(num_positions).index
        signal_end = signal_window.index[-1]
        long_shares = portfolio_size / num_positions / signal_window.iloc[-1][top]
        short_shares = portfolio_size / num_positions / signal_window.iloc[-1][bottom]
        intended_holding_end = (signal_end + pd.DateOffset(months=trading_months)
                                - pd.DateOffset(days=1))
        holding_window = prices_full[signal_end:intended_holding_end]
        long_value = (holding_window[top] * long_shares).sum(axis=1).iloc[-1]
        short_value = (holding_window[bottom] * short_shares).sum(axis=1).iloc[-1]
        rows.append({
            "start": start,
            "outcome": long_value - short_value,
            "signal_rows": len(signal_window),
            "holding_rows": len(holding_window),
            "intended_signal_end": intended_signal_end,
            "intended_holding_end": intended_holding_end,
        })
    return pd.DataFrame(rows).set_index("start")


def keep_built_date(tidy_values, path):
    """Keep the recorded "built" date when nothing but that date would change.

    Without this, running the script on another day changes one line of the
    JSON although no number has changed.
    """
    if not os.path.exists(path):
        return tidy_values
    with open(path) as handle:
        recorded = json.load(handle)
    recorded_built = recorded.get("meta", {}).get("built")
    trial = json.loads(json.dumps(tidy_values))
    trial["meta"]["built"] = recorded_built
    if trial == recorded:
        tidy_values["meta"]["built"] = recorded_built
    return tidy_values


def main():
    values = {"notes": NOTES}

    try:
        import yfinance
        yfinance_version = yfinance.__version__
    except ImportError:
        yfinance_version = None
    values["meta"] = {
        "built": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d"),
        "yfinance_version": yfinance_version,
        "pandas_version": pd.__version__,
    }

    # --- ASX file and the CBA breakout -------------------------------------
    asx = bt.load_prices("asx_prices")
    values["asx"] = {
        "rows": len(asx),
        "first_date": asx.index[0],
        "last_date": asx.index[-1],
        "missing": {ticker: int(n) for ticker, n in asx.isna().sum().items()},
    }
    close = asx[TICKER]
    signal = bt.breakout_signal(close, ENTRY_WINDOW, EXIT_WINDOW)
    result = bt.backtest_signal(close, signal)
    strategy, buy_hold = result["strategy_return"], result["asset_return"]
    changes = result["position"].diff().fillna(result["position"].iloc[0])
    values["cba_breakout"] = {
        "total_return": bt.total_return(strategy),
        "buy_hold_total_return": close.iloc[-1] / close.iloc[0] - 1,
        "trades": bt.count_trades(result["position"]),
        "entries": int((changes > 0).sum()),
        "exits": int((changes < 0).sum()),
        "time_in_market": result["position"].mean(),
        "total_return_no_lag": bt.total_return(signal * buy_hold),
        "total_return_lag2": bt.total_return(
            bt.backtest_signal(close, signal, lag=2)["strategy_return"]),
        "total_return_cost10": bt.total_return(
            bt.backtest_signal(close, signal, cost_bps=COST_BPS)["strategy_return"]),
        "cagr": bt.cagr(strategy),
        "buy_hold_cagr": bt.cagr(buy_hold),
        "volatility": bt.annualised_volatility(strategy),
        "buy_hold_volatility": bt.annualised_volatility(buy_hold),
        "sharpe": bt.sharpe_ratio(strategy),
        "buy_hold_sharpe": bt.sharpe_ratio(buy_hold),
        "max_drawdown": bt.max_drawdown(strategy),
        "buy_hold_max_drawdown": bt.max_drawdown(buy_hold),
        "break_even_cost_bps": bt.break_even_cost_bps(close, signal),
        "never_true_without_shift": int((close > close.rolling(ENTRY_WINDOW).max()).sum()),
        "january_2020_rows": len(close.loc["2020-01-01":"2020-01-31"]),
    }

    # --- Nasdaq-100 file ---------------------------------------------------
    prices = bt.load_prices("ndx_prices")
    benchmarks = bt.load_prices("ndx_benchmarks")
    constituents = bt.load_constituents()
    prices_full = prices.dropna(axis=1)
    first_dates = {ticker: prices[ticker].first_valid_index() for ticker in prices.columns}
    values["ndx"] = {
        "rows": len(prices),
        "columns": prices.shape[1],
        "complete_columns": prices_full.shape[1],
        "no_data": sorted(set(constituents) - set(prices.columns)),
        "late_starters": {ticker: date for ticker, date in first_dates.items()
                          if date != prices.index[0]},
    }

    # --- single window (notebook 4) ----------------------------------------
    window = bt.momentum_window(prices_full, FORMATION_END, formation_months=12,
                                holding_months=24, n=5)
    window_all = bt.momentum_window(prices, FORMATION_END, formation_months=12,
                                    holding_months=24, n=5)
    skip = bt.momentum_window(prices_full, FORMATION_END, formation_months=12,
                              holding_months=24, n=5, skip_months=1)
    dates = window["dates"]
    start, end = dates["formation_end"], dates["holding_end"]
    rebased = benchmarks.loc[start:end] / benchmarks.loc[start]
    winner_values = bt.buy_and_hold_values(prices_full, window["winners"], start, end)
    chosen = window["winners"] + window["losers"]
    values["single_window"] = {
        "dates": dates,
        "n_universe_full": len(window["universe"]),
        "n_universe_window": len(window_all["universe"]),
        "winners": window["winners"],
        "losers": window["losers"],
        "formation_returns": window["formation_returns"][chosen],
        "long_end": window["long_values"].iloc[-1],
        "losers_end": window["losers_values"].iloc[-1],
        "universe_end": window["universe_values"].iloc[-1],
        "universe_window_end": window_all["universe_values"].iloc[-1],
        "qqq_end": rebased["QQQ"].iloc[-1],
        "qqew_end": rebased["QQEW"].iloc[-1],
        "ndx_end": rebased["^NDX"].iloc[-1],
        "long_short_profit": window["long_return"] - window["losers_return"],
        "winners_skip1": skip["winners"],
        "losers_skip1": skip["losers"],
        "long_end_skip1": skip["long_values"].iloc[-1],
        "losers_end_skip1": skip["losers_values"].iloc[-1],
        "nvda_adjusted_price": prices_full.loc[start, "NVDA"],
        "nvda_final_weight": winner_values["NVDA"].iloc[-1] / winner_values["total"].iloc[-1],
    }

    values["survivorship"] = {
        "ew_universe_cagr": bt.cagr(prices_full.pct_change().mean(axis=1)),
        "qqew_cagr": bt.cagr(benchmarks["QQEW"].pct_change()),
        "qqq_cagr": bt.cagr(benchmarks["QQQ"].pct_change()),
        "ndx_cagr": bt.cagr(benchmarks["^NDX"].pct_change()),
    }

    # --- the original loop (notebook 5 section 2) --------------------------
    old = original_loop(prices_full)
    last_date = prices_full.index[-1]
    values["original_loop"] = {
        "start_dates": len(old),
        "exact_zeros": int((old["outcome"] == 0).sum()),
        "near_zeros": int((old["outcome"].abs() < 0.01).sum()),
        "one_row_holding": int((old["holding_rows"] == 1).sum()),
        "truncated_holding": int((old["intended_holding_end"] > last_date).sum()),
        "truncated_formation": int((old["intended_signal_end"] > last_date).sum()),
        "mean_dollars": old["outcome"].mean(),
        "std_dollars": old["outcome"].std(),
        "last_start_signal_rows": int(old["signal_rows"].iloc[-1]),
        "last_start_holding_rows": int(old["holding_rows"].iloc[-1]),
    }

    # --- repeated windows (notebook 5) -------------------------------------
    results = bt.repeated_windows(prices_full, FORMATION_MONTHS, HOLDING_MONTHS, N_POSITIONS)
    long_short = results["long_short_return"]
    n_windows = len(results)
    benchmark_12m = (benchmarks.loc[results["holding_end"]].to_numpy()
                     / benchmarks.loc[results.index].to_numpy() - 1)
    benchmark_12m = pd.DataFrame(benchmark_12m, index=results.index, columns=benchmarks.columns)
    index = prices_full.index
    # the last trading day of each month in the price index
    month_ends = pd.Series(index, index=index).groupby(index.to_period("M")).max()
    at_month_end = results.index.isin(month_ends)
    values["repeated"] = {
        "n_windows": n_windows,
        "first_end": results.index[0],
        "last_end": results.index[-1],
        "mean_winners": results["long_return"].mean(),
        "mean_losers": results["losers_return"].mean(),
        "mean_universe": results["universe_return"].mean(),
        "mean_long_short": long_short.mean(),
        "median_long_short": long_short.median(),
        "std_long_short": long_short.std(),
        "share_positive": (long_short > 0).mean(),
        "naive_t": long_short.mean() / (long_short.std() / np.sqrt(n_windows)),
        "lag1_autocorrelation": long_short.autocorr(lag=1),
        "mean_qqew_12m": benchmark_12m["QQEW"].mean(),
        "mean_qqq_12m": benchmark_12m["QQQ"].mean(),
        "month_end_windows": int(at_month_end.sum()),
        "month_end_mean_long_short": long_short[at_month_end].mean(),
    }

    non_overlapping = []
    for first in NON_OVERLAPPING_FIRST_ENDS:
        ends = []
        k = 0
        while True:
            day = bt.trading_day_on_or_before(index, pd.Timestamp(first)
                                              + pd.DateOffset(months=12 * k))
            if day not in results.index:
                break
            ends.append(day)
            k += 1
        sample = long_short.loc[ends]
        non_overlapping.append({
            "first_end": ends[0],
            "n": len(sample),
            "mean": sample.mean(),
            "std": sample.std(),
            "t": sample.mean() / (sample.std() / np.sqrt(len(sample))),
            "ends": ends,
        })
    values["non_overlapping"] = non_overlapping

    # --- chained windows (notebooks 5, 6, 7) -------------------------------
    daily, windows = bt.chained_windows(prices_full, FIRST_FORMATION_END, FORMATION_MONTHS,
                                        HOLDING_MONTHS, N_POSITIONS)
    summary = bt.performance_summary(daily)
    values["chained"] = {
        "first_end": windows.index[0],
        "last_formation_end": windows.index[-1],
        "last_holding_end": windows["holding_end"].iloc[-1],
        "n_windows": len(windows),
        "n_days": len(daily),
        "total_return": summary["total_return"],
        "cagr": summary["cagr"],
        "volatility": summary["volatility"],
        "sharpe": summary["sharpe"],
        "max_drawdown": summary["max_drawdown"],
        "windows": [
            {"formation_end": formation_end, "holding_end": row["holding_end"],
             "long_return": row["long_return"], "losers_return": row["losers_return"],
             "universe_return": row["universe_return"]}
            for formation_end, row in windows.iterrows()
        ],
    }

    # --- regressions (notebook 7) ------------------------------------------
    asx_returns = bt.simple_returns(asx)
    market = asx_returns[MARKET]
    qqq = benchmarks["QQQ"].pct_change()
    window_winner_returns = window["long_values"].pct_change().dropna()
    values["regression"] = {
        "cba_on_stw": fit_summary(bt.alpha_beta(asx_returns[TICKER], market)),
        "bhp_on_stw": fit_summary(bt.alpha_beta(asx_returns["BHP.AX"], market)),
        "breakout_on_stw": fit_summary(bt.alpha_beta(strategy, market)),
        "breakout_on_cba": fit_summary(bt.alpha_beta(strategy, asx_returns[TICKER])),
        "window_winners_on_qqq": fit_summary(bt.alpha_beta(window_winner_returns, qqq)),
        "chained_winners_on_qqq": fit_summary(bt.alpha_beta(daily["winners"], qqq)),
        "chained_losers_on_qqq": fit_summary(bt.alpha_beta(daily["losers"], qqq)),
        "chained_universe_on_qqq": fit_summary(bt.alpha_beta(daily["universe"], qqq)),
        "chained_long_short_on_qqq": fit_summary(bt.alpha_beta(daily["long_short"], qqq)),
        "levered_market": fit_summary(bt.alpha_beta(1.5 * market, market)),
    }

    # --- French factors (notebooks 3 and 7) --------------------------------
    factors = bt.load_factors()
    mom = factors["mom"]
    periods = {
        "full": mom,
        "1927_1989": mom.loc[:"1989-12"],
        "1990_on": mom.loc["1990-01":],
        "2000_on": mom.loc["2000-01":],
        "2010_07_2021_06": mom.loc["2010-07":"2021-06"],
    }
    full_fit = bt.alpha_beta(mom, factors["mkt_rf"], periods_per_year=12)
    since_2000 = mom.loc["2000-01":]
    drawdown_since_2000 = bt.drawdown(since_2000)
    trough = drawdown_since_2000.idxmin()
    equity_since_2000 = bt.equity_curve(since_2000)
    peak = equity_since_2000.loc[:trough].idxmax()
    recovered = bool((equity_since_2000.loc[trough:] >= equity_since_2000.loc[peak]).any())
    values["factors"] = {
        "rows": len(factors),
        "first_month": factors.index[0],
        "last_month": factors.index[-1],
        "mom_mean": {name: series.mean() for name, series in periods.items()},
        "mom_t": {name: series.mean() / (series.std() / np.sqrt(len(series)))
                  for name, series in periods.items()},
        "mom_months": {name: len(series) for name, series in periods.items()},
        "worst_months": [{"month": month, "mom": value}
                         for month, value in mom.nsmallest(8).items()],
        "mom_beta_full": full_fit["beta"],
        "mom_beta_full_se": full_fit["beta_se"],
        "mom_alpha_full": full_fit["alpha"],
        "mom_alpha_full_se": full_fit["alpha_se"],
        "mom_volatility": bt.annualised_volatility(mom, periods_per_year=12),
        "mom_max_drawdown_since_2000": bt.max_drawdown(since_2000),
        "mom_max_drawdown_since_2000_trough": trough,
        "mom_max_drawdown_since_2000_peak": peak,
        "mom_max_drawdown_since_2000_recovered": recovered,
    }

    def cumulative(first, last):
        part = factors.loc[first:last]
        return {
            "market": bt.total_return(part["mkt_rf"] + part["rf"]),
            "losers": bt.total_return(part["losers"]),
            "winners": bt.total_return(part["winners"]),
            "mom": bt.total_return(part["mom"]),
        }

    table = factors.loc["2008-09":"2009-12", ["mkt_rf", "losers", "winners", "mom"]]
    fit_2009 = bt.alpha_beta(factors.loc["2009-01":"2009-12", "mom"],
                             factors.loc["2009-01":"2009-12", "mkt_rf"], periods_per_year=12)
    values["crash_2009"] = {
        "table": {month.strftime("%Y-%m"): row.to_dict() for month, row in table.iterrows()},
        "cum_mar_may": cumulative("2009-03", "2009-05"),
        "cum_jul08_feb09": cumulative("2008-07", "2009-02"),
        "mom_beta_2009": fit_2009["beta"],
        "mom_beta_2009_se": fit_2009["beta_se"],
        "mom_1932": {month.strftime("%Y-%m"): value
                     for month, value in mom.loc["1932-07":"1932-08"].items()},
    }

    path = os.path.join(bt.DATA_DIR, "check_values.json")
    tidy_values = keep_built_date(tidy(values), path)
    with open(path, "w") as handle:
        json.dump(tidy_values, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
