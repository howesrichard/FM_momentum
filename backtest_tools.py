"""Backtesting helper functions for week 4 (FM_momentum).

This module is a plain Python file that sits in the same folder as the
notebooks. Each function is first written step by step in a notebook and then
saved here, so that later notebooks can import it:

    import backtest_tools as bt

    prices = bt.load_prices("asx_prices")
    signal = bt.breakout_signal(prices["CBA.AX"])
    result = bt.backtest_signal(prices["CBA.AX"], signal)

Conventions used throughout the week:

- Returns are simple returns written as decimals (0.01 is 1%), unless a name
  says "log".
- A signal is what the rule says at the close of a day: 1.0 for long, 0.0 for
  cash. A position is the signal moved forward by at least one day.
- Annual figures use 252 trading days a year for daily data and 12 for
  monthly data.
- Dates can be given as text ("2016-06-30") or as a pandas Timestamp.

Where each group of functions is taught:

    loading data                  notebook 1 section 1, notebook 3, notebook 4
    returns and equity curves     notebook 1 sections 3 and 9
    the signal backtest           notebook 2
    cross-sectional momentum      notebooks 4 and 5
    performance measures, costs   notebook 6
    alpha and beta                notebook 7
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

TRADING_DAYS = 252
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

PRICE_FILES = ["asx_prices", "amd_prices", "ndx_prices", "ndx_benchmarks"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_prices(name, tickers=None, start=None, end=None):
    """Load one of the committed price files from the data folder.

    The data folder is found relative to this module, so the function works
    from any working directory. Missing values are returned as NaN and are
    never filled.

    Parameters
    ----------
    name : which file, without ".csv": "asx_prices", "amd_prices",
        "ndx_prices" or "ndx_benchmarks"
    tickers : optional list of column names to keep, in that order,
        e.g. ["CBA.AX", "BHP.AX"]. None keeps every column.
    start, end : optional first and last dates to keep, as text or
        Timestamps. Both ends are included.

    Returns
    -------
    A DataFrame of closing prices with one column per ticker and a
    DatetimeIndex named "Date". Always a DataFrame: select one Series with
    square brackets, e.g. load_prices("asx_prices")["CBA.AX"].

    Raises
    ------
    ValueError if name is not one of the four files, or if no rows are left
    after slicing. KeyError if a ticker is not a column of the file.

    Example
    -------
    >>> close = load_prices("asx_prices", start="2020-01-01")["CBA.AX"]
    """
    if name not in PRICE_FILES:
        raise ValueError(f"name must be one of {PRICE_FILES}, not {name!r}")
    path = os.path.join(DATA_DIR, name + ".csv")
    prices = pd.read_csv(path, index_col="Date", parse_dates=True)
    prices.index.name = "Date"
    if tickers is not None:
        if isinstance(tickers, str):
            tickers = [tickers]
        for ticker in tickers:
            if ticker not in prices.columns:
                raise KeyError(f"{ticker!r} is not a column of {name}.csv")
        prices = prices[list(tickers)]
    if start is not None or end is not None:
        prices = prices.loc[start:end]
    if len(prices) == 0:
        raise ValueError(f"no rows of {name}.csv between {start} and {end}")
    return prices


def load_constituents():
    """The Nasdaq-100 tickers in data/ndx_constituents.csv, in file order.

    This is the index as listed in December 2025 (101 tickers, because one
    company has two share classes). Applying it to earlier years is the
    survivorship bias that notebook 4 measures.

    Returns
    -------
    A list of ticker strings.

    Example
    -------
    >>> len(load_constituents())
    101
    """
    path = os.path.join(DATA_DIR, "ndx_constituents.csv")
    return pd.read_csv(path)["ticker"].tolist()


def load_factors():
    """Load the Ken French monthly factor file, data/ff_momentum_monthly.csv.

    Returns
    -------
    A DataFrame with a month-end DatetimeIndex named "Date" and five columns,
    each a decimal return for one month:

        mkt_rf   the US share market's return above the risk-free return
        rf       the one-month risk-free return (a monthly return, not an
                 annual rate)
        mom      the momentum factor (past winners minus past losers)
        losers   the tenth of shares with the lowest prior return
        winners  the tenth of shares with the highest prior return

    Example
    -------
    >>> factors = load_factors()
    >>> factors["mom"].mean() * 12      # average return a year
    """
    path = os.path.join(DATA_DIR, "ff_momentum_monthly.csv")
    factors = pd.read_csv(path, index_col="Date", parse_dates=True)
    factors.index.name = "Date"
    return factors


def download_prices(tickers, start, end):
    """Download adjusted closing prices from Yahoo Finance (needs the internet).

    The live alternative to load_prices. Results from a live download differ
    a little from the committed files, because Yahoo re-adjusts past prices
    after every dividend.

    Parameters
    ----------
    tickers : one Yahoo ticker as text, or a list of them. ASX tickers need
        the suffix, e.g. "CBA.AX".
    start, end : first date wanted and the day after the last date wanted,
        e.g. "2010-01-01" and "2026-01-01". The end date itself is not
        included (this is how yfinance works).

    Returns
    -------
    A DataFrame of closes adjusted for dividends and splits, one column per
    ticker that returned data, with a DatetimeIndex named "Date".

    Raises
    ------
    RuntimeError if Yahoo returns no data at all.

    Example
    -------
    >>> live = download_prices(["CBA.AX", "BHP.AX"], "2024-01-01", "2025-01-01")
    """
    import yfinance as yf      # imported here so the module also works offline

    if isinstance(tickers, str):
        tickers = [tickers]
    tickers = list(tickers)
    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if data is None or len(data) == 0:
        raise RuntimeError(f"Yahoo returned no data for {tickers} from {start} to {end}")
    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    close = close.dropna(axis=1, how="all")
    if close.shape[1] == 0 or len(close) == 0:
        raise RuntimeError(f"Yahoo returned no data for {tickers} from {start} to {end}")
    close.index = pd.DatetimeIndex(close.index).tz_localize(None)
    close.index.name = "Date"
    close.columns.name = None
    return close


# ---------------------------------------------------------------------------
# Returns and equity curves
# ---------------------------------------------------------------------------

def simple_returns(prices):
    """Simple returns, keeping the empty first row (week 5's version drops it).

    The return on a day is that day's price over the previous day's price,
    minus 1. The first row has no previous price, so it is NaN. It is kept so
    that the returns line up row for row with the prices.

    Parameters
    ----------
    prices : a Series of prices, or a DataFrame with one column per ticker

    Returns
    -------
    Returns as decimals, the same shape as prices.

    Example
    -------
    >>> simple_returns(pd.Series([100.0, 102.0, 101.0])).round(4).tolist()
    [nan, 0.02, -0.0098]
    """
    return prices.pct_change()


def log_returns(prices):
    """Log returns, keeping the empty first row (week 5's version drops it).

    The log return on a day is the natural logarithm of that day's price over
    the previous day's price. Log returns add up over time; simple returns
    compound.

    Parameters
    ----------
    prices : a Series of prices, or a DataFrame with one column per ticker

    Returns
    -------
    Log returns as decimals, the same shape as prices; the first row is NaN.

    Example
    -------
    >>> log_returns(pd.Series([100.0, 102.0])).round(4).tolist()
    [nan, 0.0198]
    """
    return np.log(prices / prices.shift(1))


def equity_curve(returns, start_value=1.0):
    """The value through time of start_value invested in a stream of returns.

    Missing returns are treated as zero, so a leading NaN leaves the value at
    start_value on the first day.

    Parameters
    ----------
    returns : simple returns as decimals (Series, or DataFrame by column)
    start_value : the amount invested at the start, e.g. 1.0 or 1_000_000

    Returns
    -------
    The value on each date, the same shape as returns.

    Example
    -------
    >>> equity_curve(pd.Series([0.1, -0.5, 1.0])).round(2).tolist()
    [1.1, 0.55, 1.1]
    """
    return start_value * (1 + returns.fillna(0)).cumprod()


def total_return(returns):
    """The compounded return over the whole period, as a decimal.

    Parameters
    ----------
    returns : simple returns as decimals. Missing values count as zero.

    Returns
    -------
    A float for a Series (0.25 means the investment grew by 25%). For a
    DataFrame, a Series with one value per column.

    Example
    -------
    >>> round(total_return(pd.Series([0.1, -0.5, 1.0])), 4)
    0.1
    """
    result = (1 + returns.fillna(0)).prod() - 1
    if isinstance(result, pd.Series):
        return result
    return float(result)


# ---------------------------------------------------------------------------
# Signal backtest (notebook 2)
# ---------------------------------------------------------------------------

def breakout_signal(prices, entry_window=20, exit_window=10):
    """Channel breakout rule: long after a new high, cash after a new low.

    Go long at the first close above the highest close of the previous
    entry_window trading days. Go to cash at the first later close below the
    lowest close of the previous exit_window trading days. Otherwise keep
    yesterday's state. The signal is 0.0 before the first entry.

    The signal on a day uses closes up to and including that day. It is not
    yet a position: see signal_to_position.

    Parameters
    ----------
    prices : a Series of closing prices with no missing values
    entry_window : number of previous trading days for the high, e.g. 20
    exit_window : number of previous trading days for the low, e.g. 10

    Returns
    -------
    A Series named "signal" on the same index: 1.0 for long, 0.0 for cash.

    Raises
    ------
    ValueError if prices is not a Series, has missing values, or a window is
    below 1.

    Example
    -------
    >>> closes = pd.Series([10, 11, 12, 11, 13, 12, 11, 10, 11, 12, 14, 13.0])
    >>> breakout_signal(closes, entry_window=3, exit_window=2).tolist()
    [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    """
    if not isinstance(prices, pd.Series):
        raise ValueError("prices must be a pandas Series of closing prices")
    if prices.isna().any():
        raise ValueError("prices has missing values: drop or slice them out first")
    if entry_window < 1 or exit_window < 1:
        raise ValueError("entry_window and exit_window must be at least 1")
    upper = prices.rolling(entry_window).max().shift(1)
    lower = prices.rolling(exit_window).min().shift(1)
    signal = pd.Series(np.nan, index=prices.index)
    signal[prices > upper] = 1.0
    signal[prices < lower] = 0.0
    signal = signal.ffill().fillna(0.0)
    return signal.rename("signal")


def signal_to_position(signal, lag=1):
    """Turn a signal into the position actually held, by moving it forward.

    The signal on day t uses the close of day t, so the earliest return it
    can earn is the one from the close of t to the close of t + 1.

        lag=1   trade at the close of the signal day (the course default)
        lag=2   trade one day later, at the next day's close

    Parameters
    ----------
    signal : a Series of 1.0 (long) and 0.0 (cash)
    lag : whole number of trading days between signal and position, at least 1

    Returns
    -------
    A Series named "position" on the same index. The first lag values are 0.0.

    Raises
    ------
    ValueError if lag is below 1: that would let a position use a signal from
    the same day's close or later, which is look-ahead bias.

    Example
    -------
    >>> signal_to_position(pd.Series([0.0, 1.0, 1.0, 0.0])).tolist()
    [0.0, 0.0, 1.0, 1.0]
    """
    if lag != int(lag):
        raise ValueError("lag must be a whole number of trading days")
    if lag < 1:
        raise ValueError("lag must be at least 1: a position cannot use a signal "
                         "from the same day's close or later")
    return signal.shift(int(lag)).fillna(0.0).rename("position")


def count_trades(position):
    """Number of trades: how many times the position changes.

    A trade is one change of position (a buy or a sell). For a position of
    0s and 1s this is entries plus exits. A position still open at the end is
    not counted as a sale.

    Parameters
    ----------
    position : a Series of positions, e.g. 0.0 and 1.0

    Returns
    -------
    An int.

    Example
    -------
    >>> count_trades(pd.Series([0, 1, 1, 0, 1]))
    3
    """
    changes = position.diff().abs().fillna(abs(position.iloc[0]))
    return int(round(changes.sum()))


def backtest_signal(prices, signal, lag=1, cost_bps=0.0):
    """Backtest a long-or-cash signal on one price series.

    Assumptions: the position is the signal moved forward by lag days; cash
    earns nothing; each trade costs cost_bps of the value traded, charged on
    the first day the new position is held.

    Parameters
    ----------
    prices : a Series of closing prices with no missing values
    signal : a Series of 1.0 and 0.0 on the same index as prices
    lag : trading days between signal and position (see signal_to_position)
    cost_bps : cost of trading in basis points of the value traded
        (10 means 0.10%)

    Returns
    -------
    A DataFrame on the same index with the columns, in order:

        price            the closes
        asset_return     simple return of the asset (first row 0.0)
        signal           the signal as given
        position         the position held over the day's return
        trade            absolute change in position (first row 0.0)
        cost             trade * cost_bps / 10_000
        strategy_return  position * asset_return - cost
        equity           growth of 1 following the strategy
        buy_hold_equity  growth of 1 holding the asset: price / first price

    Raises
    ------
    ValueError if prices is not a Series, the two indexes differ, prices has
    missing values, or cost_bps is negative.

    Example
    -------
    >>> closes = pd.Series([10, 11, 12, 11, 13, 12, 11, 10, 11, 12, 14, 13.0])
    >>> result = backtest_signal(closes, breakout_signal(closes, 3, 2))
    >>> round(result["equity"].iloc[-1], 4)
    0.8566
    """
    if not isinstance(prices, pd.Series):
        raise ValueError("prices must be a pandas Series of closing prices")
    if not prices.index.equals(signal.index):
        raise ValueError("prices and signal must have the same index")
    if prices.isna().any():
        raise ValueError("prices has missing values: drop or slice them out first")
    if cost_bps < 0:
        raise ValueError("cost_bps cannot be negative")
    result = pd.DataFrame(index=prices.index)
    result["price"] = prices
    result["asset_return"] = prices.pct_change().fillna(0.0)
    result["signal"] = signal
    result["position"] = signal_to_position(signal, lag=lag)
    result["trade"] = result["position"].diff().abs().fillna(0.0)
    result["cost"] = result["trade"] * cost_bps / 10_000
    result["strategy_return"] = result["position"] * result["asset_return"] - result["cost"]
    result["equity"] = equity_curve(result["strategy_return"])
    result["buy_hold_equity"] = prices / prices.iloc[0]
    return result


def plot_trades(result, ax=None, start=None, end=None):
    """Draw the price with a marker on each day whose close was traded.

    A green upward triangle marks a buy and a red downward triangle a sell.
    The marker sits on the day whose close was traded, which is the day
    before the new position first appears in the "position" column.

    Parameters
    ----------
    result : the DataFrame returned by backtest_signal
    ax : a Matplotlib axes to draw on; None creates a new 9 by 4 inch figure
    start, end : optional first and last dates to show (both included)

    Returns
    -------
    The axes, so that a title and labels can be added.

    Example
    -------
    >>> ax = plot_trades(result, start="2020-01-01", end="2020-12-31")
    >>> ax.set_title("CBA: breakout trades in 2020")
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 4))
    change = result["position"].shift(-1).diff()
    buys = change > 0
    sells = change < 0
    shown = result.loc[start:end]
    price = shown["price"]
    ax.plot(price.index, price, color="tab:blue", linewidth=1, label="Close")
    ax.scatter(price.index[buys.loc[shown.index]], price[buys.loc[shown.index]],
               marker="^", color="tab:green", s=60, zorder=3, label="Buy")
    ax.scatter(price.index[sells.loc[shown.index]], price[sells.loc[shown.index]],
               marker="v", color="tab:red", s=60, zorder=3, label="Sell")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend()
    return ax


# ---------------------------------------------------------------------------
# Performance measures (notebook 6)
# ---------------------------------------------------------------------------

def _by_column(function, returns, *args, **kwargs):
    """Apply a Series function to each column of a DataFrame."""
    return pd.Series({column: function(returns[column], *args, **kwargs)
                      for column in returns.columns})


def cagr(returns, periods_per_year=TRADING_DAYS):
    """Compound annual growth rate: the constant yearly return that gives the
    same end value.

    (1 + total return) ** (periods_per_year / n) - 1, where n is the number
    of non-missing returns.

    Parameters
    ----------
    returns : simple returns as decimals (a Series; a DataFrame gives one
        value per column)
    periods_per_year : 252 for daily returns, 12 for monthly

    Returns
    -------
    A float, e.g. 0.08 for 8% a year. Returns -1.0 if the equity reaches zero
    or below.

    Raises
    ------
    ValueError if there are no returns.

    Example
    -------
    A doubling over 504 trading days is two years, so about 41.42% a year:

    >>> doubling = pd.Series([2 ** (1 / 504) - 1] * 504)
    >>> round(cagr(doubling), 4)
    0.4142
    """
    if isinstance(returns, pd.DataFrame):
        return _by_column(cagr, returns, periods_per_year)
    clean = returns.dropna()
    n = len(clean)
    if n == 0:
        raise ValueError("no returns to compute a growth rate from")
    growth = float((1 + clean).prod())
    if growth <= 0:
        return -1.0
    return growth ** (periods_per_year / n) - 1


def annualised_volatility(returns, periods_per_year=TRADING_DAYS):
    """Annualised volatility: the standard deviation of returns, scaled to a year.

    returns.std() * sqrt(periods_per_year), using the sample standard
    deviation. Missing values are ignored.

    Parameters
    ----------
    returns : simple returns as decimals (a Series; a DataFrame gives one
        value per column)
    periods_per_year : 252 for daily returns, 12 for monthly

    Returns
    -------
    A float, e.g. 0.20 for 20% a year.

    Example
    -------
    >>> round(annualised_volatility(pd.Series([0.01, -0.01, 0.01, -0.01])), 4)
    0.1833
    """
    if isinstance(returns, pd.DataFrame):
        return _by_column(annualised_volatility, returns, periods_per_year)
    return float(returns.std() * np.sqrt(periods_per_year))


def sharpe_ratio(returns, risk_free_rate=0.0, periods_per_year=TRADING_DAYS):
    """Sharpe ratio of a series of realised returns.

    (mean return * periods_per_year - risk_free_rate) / annualised volatility.
    The mean is the arithmetic mean, and the standard deviation is the sample
    standard deviation. A long/short return is self-financing, so leave
    risk_free_rate at 0.0 for it.

    Parameters
    ----------
    returns : simple returns as decimals (a Series; a DataFrame gives one
        value per column)
    risk_free_rate : risk-free rate as a decimal per year, e.g. 0.02
    periods_per_year : 252 for daily returns, 12 for monthly

    Returns
    -------
    A float. nan when the volatility is zero.

    Example
    -------
    >>> daily = pd.Series([0.01, -0.005, 0.004, 0.002, -0.003])
    >>> round(sharpe_ratio(daily), 2)
    4.26
    """
    if isinstance(returns, pd.DataFrame):
        return _by_column(sharpe_ratio, returns, risk_free_rate, periods_per_year)
    volatility = annualised_volatility(returns, periods_per_year)
    if not volatility > 1e-12:
        return float("nan")
    return float((returns.mean() * periods_per_year - risk_free_rate) / volatility)


def drawdown(returns):
    """How far the equity curve sits below its previous peak, day by day.

    equity / peak - 1, where equity is the growth of 1 and peak is the
    highest value so far, counting the starting value of 1.

    Parameters
    ----------
    returns : simple returns as decimals (Series, or DataFrame by column)

    Returns
    -------
    Drawdowns as decimals, the same shape as returns. Every value is zero or
    negative: -0.25 means 25% below the peak.

    Example
    -------
    >>> equity = pd.Series([100, 120, 90, 108, 60, 75.0])
    >>> drawdown(equity.pct_change()).round(2).tolist()
    [0.0, 0.0, -0.25, -0.1, -0.5, -0.38]
    """
    equity = equity_curve(returns)
    peak = equity.cummax().clip(lower=1.0)
    return equity / peak - 1


def max_drawdown(returns):
    """The largest fall of the equity curve below its previous peak.

    Parameters
    ----------
    returns : simple returns as decimals (a Series; a DataFrame gives one
        value per column). A leading NaN is treated as zero.

    Returns
    -------
    A negative float, or 0.0 if the equity never falls below a previous peak:
    -0.5 means the strategy at some point lost half its value from a peak.

    Example
    -------
    >>> equity = pd.Series([100, 120, 90, 108, 60, 75.0])
    >>> round(max_drawdown(equity.pct_change()), 6)
    -0.5
    """
    worst = drawdown(returns).min()
    if isinstance(worst, pd.Series):
        return worst
    return float(worst)


def performance_summary(returns, risk_free_rate=0.0, periods_per_year=TRADING_DAYS):
    """One table of the standard performance measures.

    Parameters
    ----------
    returns : simple returns as decimals. A DataFrame with one strategy per
        column, or a Series (which becomes one row labelled with its name, or
        "strategy" if it has none).
    risk_free_rate : risk-free rate as a decimal per year, for the Sharpe ratio
    periods_per_year : 252 for daily returns, 12 for monthly

    Returns
    -------
    A DataFrame with one row per strategy and the columns total_return, cagr,
    volatility, sharpe and max_drawdown, all decimals.

    Example
    -------
    >>> performance_summary(result[["strategy_return", "asset_return"]])
    """
    if isinstance(returns, pd.Series):
        returns = returns.to_frame(returns.name if returns.name is not None else "strategy")
    rows = {}
    for column in returns.columns:
        series = returns[column]
        rows[column] = {
            "total_return": total_return(series),
            "cagr": cagr(series, periods_per_year),
            "volatility": annualised_volatility(series, periods_per_year),
            "sharpe": sharpe_ratio(series, risk_free_rate, periods_per_year),
            "max_drawdown": max_drawdown(series),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def break_even_cost_bps(prices, signal, lag=1, upper_bps=500.0):
    """The trading cost at which a signal's net total return is exactly zero.

    Found with scipy.optimize.brentq, the root finder from week 3: the net
    total return is a function of one unknown (the cost) that is positive at
    a cost of zero and negative at a high enough cost.

    Parameters
    ----------
    prices, signal, lag : as for backtest_signal
    upper_bps : the highest cost to search, in basis points

    Returns
    -------
    A float: the cost in basis points of the value traded.

    Raises
    ------
    ValueError if the total return before costs is not positive (there is
    nothing to break even on), or if the net return is still positive at
    upper_bps.

    Example
    -------
    >>> break_even_cost_bps(close, bt.breakout_signal(close))
    """
    def net_total_return(cost_bps):
        result = backtest_signal(prices, signal, lag=lag, cost_bps=cost_bps)
        return total_return(result["strategy_return"])

    gross = net_total_return(0.0)
    if gross <= 0:
        raise ValueError("the total return before costs is not positive, "
                         "so there is no break-even cost")
    if net_total_return(upper_bps) > 0:
        raise ValueError(f"the net return is still positive at {upper_bps} basis "
                         "points: raise upper_bps")
    return float(optimize.brentq(net_total_return, 0.0, upper_bps))


# ---------------------------------------------------------------------------
# Cross-sectional momentum (notebooks 4 and 5)
# ---------------------------------------------------------------------------

def trading_day_on_or_before(index, date):
    """The last date in index that is not after date.

    Parameters
    ----------
    index : a sorted DatetimeIndex of trading days, e.g. prices.index
    date : a date as text or a Timestamp; it need not be a trading day

    Returns
    -------
    A Timestamp from index.

    Raises
    ------
    ValueError if every date in index is after date.

    Example
    -------
    26 January 2020 was a Sunday, so the answer is the Friday before:

    >>> trading_day_on_or_before(close.index, "2020-01-26")
    Timestamp('2020-01-24 00:00:00')
    """
    date = pd.Timestamp(date)
    location = index.searchsorted(date, side="right") - 1
    if location < 0:
        raise ValueError(f"no trading day on or before {date.date()}: "
                         f"the data starts on {index[0].date()}")
    return index[location]


def window_dates(index, formation_end, formation_months, holding_months, skip_months=0):
    """The four dates of one formation and holding window.

    Each date is the last trading day on or before a calendar date:

        formation_end    the requested date; portfolios are formed at its close
        formation_start  formation_end minus formation_months
        signal_end       formation_end minus skip_months (the ranking return
                         runs from formation_start to signal_end)
        holding_end      formation_end plus holding_months

    Parameters
    ----------
    index : a sorted DatetimeIndex of trading days, e.g. prices.index
    formation_end : the date the portfolios are formed, as text or a Timestamp
    formation_months : months of past return used for ranking, e.g. 12
    holding_months : months the portfolios are held, e.g. 12
    skip_months : months left out between the ranking return and the
        formation date, e.g. 1; 0 for none

    Returns
    -------
    A dict with the keys formation_start, signal_end, formation_end and
    holding_end, each a Timestamp.

    Raises
    ------
    ValueError("incomplete window: ...") if the formation months start before
    the first date or the holding months end after the last date. A window
    is never silently shortened. Also ValueError if skip_months is negative
    or not smaller than formation_months.

    Example
    -------
    >>> window_dates(prices.index, "2016-06-30", 12, 24)["holding_end"]
    Timestamp('2018-06-29 00:00:00')
    """
    if formation_months < 1 or holding_months < 1:
        raise ValueError("formation_months and holding_months must be at least 1")
    if skip_months < 0 or skip_months >= formation_months:
        raise ValueError("skip_months must be at least 0 and less than formation_months")
    try:
        end = trading_day_on_or_before(index, formation_end)
    except ValueError:
        raise ValueError(f"incomplete window: the formation end "
                         f"{pd.Timestamp(formation_end).date()} is before the first "
                         f"date in the data, {index[0].date()}") from None
    wanted_start = end - pd.DateOffset(months=formation_months)
    wanted_holding_end = end + pd.DateOffset(months=holding_months)
    if wanted_start < index[0]:
        raise ValueError(f"incomplete window: the formation period would start on "
                         f"{wanted_start.date()}, before the first date in the data, "
                         f"{index[0].date()}")
    if wanted_holding_end > index[-1]:
        raise ValueError(f"incomplete window: the holding period would end on "
                         f"{wanted_holding_end.date()}, after the last date in the data, "
                         f"{index[-1].date()}")
    return {
        "formation_start": trading_day_on_or_before(index, wanted_start),
        "signal_end": trading_day_on_or_before(index, end - pd.DateOffset(months=skip_months)),
        "formation_end": end,
        "holding_end": trading_day_on_or_before(index, wanted_holding_end),
    }


def eligible_tickers(prices, start, end):
    """Tickers with a price on every day from start to end.

    Parameters
    ----------
    prices : a DataFrame of prices, one column per ticker
    start, end : first and last dates of the period (both included)

    Returns
    -------
    A list of column names, in column order.

    Example
    -------
    >>> len(eligible_tickers(prices, "2015-06-30", "2016-06-30"))
    """
    window = prices.loc[start:end]
    return window.columns[window.notna().all()].tolist()


def formation_returns(prices, formation_start, signal_end):
    """Each ticker's return over the formation period, highest first.

    price at signal_end / price at formation_start - 1. Tickers with a
    missing price on either date are dropped.

    Parameters
    ----------
    prices : a DataFrame of prices, one column per ticker
    formation_start, signal_end : two trading days in prices.index

    Returns
    -------
    A Series of decimal returns indexed by ticker, sorted from the highest
    to the lowest.

    Example
    -------
    >>> dates = window_dates(prices.index, "2016-06-30", 12, 24)
    >>> formation_returns(prices, dates["formation_start"], dates["signal_end"]).head()
    """
    ratio = prices.loc[pd.Timestamp(signal_end)] / prices.loc[pd.Timestamp(formation_start)] - 1
    return ratio.dropna().sort_values(ascending=False, kind="stable")


def pick_winners_losers(formation_ret, n):
    """The n tickers with the highest and the n with the lowest formation return.

    Parameters
    ----------
    formation_ret : a Series of formation returns indexed by ticker
    n : number of tickers in each group

    Returns
    -------
    A tuple (winners, losers) of two lists of n tickers. Winners are ordered
    from the highest return down, losers from the lowest return up.

    Raises
    ------
    ValueError if n is below 1 or 2 * n is more than the number of tickers
    (the two groups would overlap).

    Example
    -------
    >>> ranked = pd.Series({"A": 0.5, "B": 0.2, "C": -0.1, "D": -0.4})
    >>> pick_winners_losers(ranked, 1)
    (['A'], ['D'])
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if 2 * n > len(formation_ret):
        raise ValueError(f"cannot pick {n} winners and {n} losers from "
                         f"{len(formation_ret)} tickers")
    winners = formation_ret.nlargest(n).index.tolist()
    losers = formation_ret.nsmallest(n).index.tolist()
    return winners, losers


def buy_and_hold_values(prices, tickers, start, end, capital=1.0):
    """Value through time of capital split equally across tickers and held.

    Equal dollars go into each ticker at the start close. Nothing is traded
    afterwards, so the weights drift as prices move.

    Parameters
    ----------
    prices : a DataFrame of prices, one column per ticker
    tickers : list of the tickers to hold
    start, end : first and last dates of the holding period (both included);
        start should be a trading day
    capital : total amount invested at the start, e.g. 1.0 or 1_000_000

    Returns
    -------
    A DataFrame with one column per ticker (the value of that holding) and a
    column "total". The first-row total equals capital.

    Raises
    ------
    ValueError if tickers is empty, there are no rows between start and end,
    or a price is missing inside the window.

    Example
    -------
    >>> values = buy_and_hold_values(prices, ["NVDA", "AMD"], "2016-06-30", "2018-06-29")
    >>> values["total"].iloc[-1] - 1        # the return of the pair
    """
    tickers = list(tickers)
    if len(tickers) == 0:
        raise ValueError("tickers is empty")
    window = prices.loc[start:end, tickers]
    if len(window) == 0:
        raise ValueError(f"no prices between {start} and {end}")
    if window.isna().any().any():
        missing = window.columns[window.isna().any()].tolist()
        raise ValueError(f"missing prices inside the window for {missing}")
    values = window / window.iloc[0] * (capital / len(tickers))
    values["total"] = values.sum(axis=1)
    return values


def momentum_window(prices, formation_end, formation_months=12, holding_months=12,
                    n=5, skip_months=0, cost_bps=0.0):
    """One cross-sectional momentum experiment: rank, form two portfolios, hold.

    The universe is every ticker with a price on every day of the formation
    period. Tickers are ranked on their formation return. The n highest
    (winners) and the n lowest (losers) are each bought in equal dollars at
    the formation_end close and held to the holding_end close.

    The long/short return is the profit on one dollar long the winners and
    one dollar short the losers, per dollar of one side:

        long_return - losers_return - 4 * cost_bps / 10_000

    (the cost is paid to open and to close each of the two legs). Fees for
    borrowing the shares sold short are not modelled.

    Parameters
    ----------
    prices : a DataFrame of prices, one column per ticker
    formation_end : the date the portfolios are formed
    formation_months : months of past return used for ranking
    holding_months : months the portfolios are held
    n : number of tickers in each portfolio
    skip_months : months left out between the ranking return and formation_end
    cost_bps : cost of trading in basis points of the value traded

    Returns
    -------
    A dict with the keys:

        dates              the dict from window_dates
        universe           list of the tickers ranked
        formation_returns  Series of formation returns, highest first
        winners, losers    two lists of n tickers
        long_values        Series: value of 1.0 in the winners, daily
        losers_values      Series: value of 1.0 in the losers (held long), daily
        universe_values    Series: value of 1.0 in the whole universe, daily
        long_return, losers_return, universe_return, long_short_return  floats

    Raises
    ------
    ValueError for an incomplete window (see window_dates), for 2 * n larger
    than the universe, or for a negative cost_bps.

    Example
    -------
    >>> window = momentum_window(prices, "2016-06-30", formation_months=12,
    ...                          holding_months=24, n=5)
    >>> window["winners"], window["long_short_return"]
    """
    if cost_bps < 0:
        raise ValueError("cost_bps cannot be negative")
    dates = window_dates(prices.index, formation_end, formation_months,
                         holding_months, skip_months)
    universe = eligible_tickers(prices, dates["formation_start"], dates["formation_end"])
    ranked = formation_returns(prices[universe], dates["formation_start"], dates["signal_end"])
    winners, losers = pick_winners_losers(ranked, n)
    start, end = dates["formation_end"], dates["holding_end"]
    long_values = buy_and_hold_values(prices, winners, start, end)["total"].rename("winners")
    losers_values = buy_and_hold_values(prices, losers, start, end)["total"].rename("losers")
    universe_values = buy_and_hold_values(prices, universe, start, end)["total"].rename("universe")
    long_return = float(long_values.iloc[-1] - 1)
    losers_return = float(losers_values.iloc[-1] - 1)
    return {
        "dates": dates,
        "universe": universe,
        "formation_returns": ranked,
        "winners": winners,
        "losers": losers,
        "long_values": long_values,
        "losers_values": losers_values,
        "universe_values": universe_values,
        "long_return": long_return,
        "losers_return": losers_return,
        "universe_return": float(universe_values.iloc[-1] - 1),
        "long_short_return": long_return - losers_return - 4 * cost_bps / 10_000,
    }


WINDOW_COLUMNS = ["holding_end", "n_universe", "long_return", "losers_return",
                  "universe_return", "long_short_return"]


def _window_row(window):
    """The summary of one momentum_window result, as a dict for a table row."""
    return {
        "holding_end": window["dates"]["holding_end"],
        "n_universe": len(window["universe"]),
        "long_return": window["long_return"],
        "losers_return": window["losers_return"],
        "universe_return": window["universe_return"],
        "long_short_return": window["long_short_return"],
    }


def repeated_windows(prices, formation_months=6, holding_months=12, n=10,
                     skip_months=0, cost_bps=0.0, formation_ends=None):
    """Run the momentum_window experiment from many formation dates.

    Each row is a separate experiment. No money carries from one window to
    the next, so this is not a strategy rebalanced through time (see
    chained_windows for that). Windows that start one day apart share almost
    all of their holding days, so the rows are far from independent.

    Parameters
    ----------
    prices : a DataFrame of prices, one column per ticker
    formation_months, holding_months, n, skip_months, cost_bps : as for
        momentum_window
    formation_ends : list of formation dates. None means every trading day
        whose window is complete.

    Returns
    -------
    A DataFrame with one row per formation end (index named "formation_end")
    and the columns holding_end, n_universe, long_return, losers_return,
    universe_return and long_short_return.

    Raises
    ------
    ValueError if an explicit formation end has an incomplete window, or if
    no trading day has a complete window.

    Example
    -------
    >>> results = repeated_windows(prices_full)
    >>> results["long_short_return"].mean()
    """
    if cost_bps < 0:
        raise ValueError("cost_bps cannot be negative")
    index = prices.index
    if formation_ends is None:
        first_allowed = index[0] + pd.DateOffset(months=formation_months)
        last_allowed = index[-1] - pd.DateOffset(months=holding_months)
        candidates = index[(index >= first_allowed) & (index <= last_allowed)]
        ends = []
        for day in candidates:
            # DateOffset arithmetic at month ends is not symmetric, so test
            # each candidate with the same rule window_dates uses.
            if (day - pd.DateOffset(months=formation_months) >= index[0]
                    and day + pd.DateOffset(months=holding_months) <= index[-1]):
                ends.append(day)
        if len(ends) == 0:
            raise ValueError("incomplete window: no trading day has a complete window")
    else:
        ends = list(formation_ends)

    # The same arithmetic as momentum_window, without building the daily
    # value series: a leg's return is the average of its tickers' price
    # ratios from the formation_end close to the holding_end close.
    values = prices.to_numpy(dtype=float)
    missing = np.isnan(values)
    missing_so_far = np.vstack([np.zeros((1, values.shape[1]), dtype=int),
                                np.cumsum(missing, axis=0)])
    columns = np.array(prices.columns)
    rows = []
    for requested in ends:
        dates = window_dates(index, requested, formation_months, holding_months, skip_months)
        i_start = index.get_loc(dates["formation_start"])
        i_signal = index.get_loc(dates["signal_end"])
        i_end = index.get_loc(dates["formation_end"])
        i_hold = index.get_loc(dates["holding_end"])
        in_universe = (missing_so_far[i_end + 1] - missing_so_far[i_start]) == 0
        if (missing_so_far[i_hold + 1] - missing_so_far[i_end])[in_universe].any():
            raise ValueError(f"missing prices inside the holding window that starts "
                             f"{dates['formation_end'].date()}")
        ranked = pd.Series(values[i_signal, in_universe] / values[i_start, in_universe] - 1,
                           index=columns[in_universe])
        winners, losers = pick_winners_losers(ranked, n)
        holding_ratio = pd.Series(values[i_hold, in_universe] / values[i_end, in_universe],
                                  index=columns[in_universe])
        long_return = float(holding_ratio[winners].mean() - 1)
        losers_return = float(holding_ratio[losers].mean() - 1)
        rows.append({
            "formation_end": dates["formation_end"],
            "holding_end": dates["holding_end"],
            "n_universe": int(in_universe.sum()),
            "long_return": long_return,
            "losers_return": losers_return,
            "universe_return": float(holding_ratio.mean() - 1),
            "long_short_return": long_return - losers_return - 4 * cost_bps / 10_000,
        })
    results = pd.DataFrame(rows).set_index("formation_end")
    return results[WINDOW_COLUMNS]


def chained_windows(prices, first_formation_end, formation_months=6, holding_months=12,
                    n=10, skip_months=0):
    """Momentum windows joined end to end: the strategy rebalanced once per
    holding period.

    Runs momentum_window from first_formation_end, then again from each
    window's holding_end, until the next window would be incomplete. The
    daily returns of the legs are joined into one continuous series, which
    is what the performance measures and the regression need.

    Parameters
    ----------
    prices : a DataFrame of prices, one column per ticker
    first_formation_end : the first formation date
    formation_months, holding_months, n, skip_months : as for momentum_window

    Returns
    -------
    A tuple (daily_returns, windows).

    daily_returns : DataFrame of daily simple returns with the columns
        winners, losers, universe and long_short, where
        long_short = winners - losers (the return of a book reset each day
        to one dollar long and one dollar short).
    windows : DataFrame with one row per window, in the same layout as
        repeated_windows.

    Raises
    ------
    ValueError if the first window is incomplete.

    Example
    -------
    >>> daily, windows = chained_windows(prices_full, "2011-01-31")
    >>> performance_summary(daily)
    """
    pieces = []
    rows = []
    formation_end = first_formation_end
    while True:
        try:
            window = momentum_window(prices, formation_end, formation_months,
                                     holding_months, n, skip_months)
        except ValueError as error:
            if rows and str(error).startswith("incomplete window"):
                break
            raise
        legs = pd.concat([window["long_values"], window["losers_values"],
                          window["universe_values"]], axis=1)
        pieces.append(legs.pct_change().iloc[1:])
        row = _window_row(window)
        row["formation_end"] = window["dates"]["formation_end"]
        rows.append(row)
        formation_end = window["dates"]["holding_end"]
    daily_returns = pd.concat(pieces)
    daily_returns["long_short"] = daily_returns["winners"] - daily_returns["losers"]
    daily_returns.index.name = "Date"
    windows = pd.DataFrame(rows).set_index("formation_end")[WINDOW_COLUMNS]
    return daily_returns, windows


# ---------------------------------------------------------------------------
# Regression on the market (notebook 7)
# ---------------------------------------------------------------------------

def alpha_beta(strategy_returns, market_returns, periods_per_year=TRADING_DAYS):
    """Regress strategy returns on market returns: alpha, beta and their errors.

    Fits  strategy return = alpha + beta * market return + noise  by ordinary
    least squares with scipy.stats.linregress, on the dates the two Series
    have in common (missing values dropped).

    Parameters
    ----------
    strategy_returns : a Series of simple returns
    market_returns : a Series of market returns over the same kind of period
    periods_per_year : 252 for daily returns, 12 for monthly

    Returns
    -------
    A Series with the index:

        alpha         intercept, per period
        alpha_annual  alpha * periods_per_year
        alpha_se      standard error of alpha (per period)
        alpha_t       alpha / alpha_se
        beta          slope
        beta_se       standard error of beta
        beta_t        beta / beta_se
        r_squared     share of the variance explained by the market
        n_obs         number of common observations

    A t-statistic is nan when its standard error is zero (a perfect fit).

    Raises
    ------
    ValueError if there are fewer than 3 common observations or the market
    returns do not vary.

    Example
    -------
    >>> fit = alpha_beta(stock_returns, market_returns)
    >>> fit["beta"], fit["alpha_annual"], fit["alpha_t"]
    """
    both = pd.concat([pd.Series(strategy_returns).rename("strategy"),
                      pd.Series(market_returns).rename("market")],
                     axis=1, join="inner").dropna()
    n_obs = len(both)
    if n_obs < 3:
        raise ValueError(f"need at least 3 common observations, found {n_obs}")
    market = both["market"].to_numpy(dtype=float)
    strategy = both["strategy"].to_numpy(dtype=float)
    if not np.ptp(market) > 0:
        raise ValueError("the market returns do not vary, so beta cannot be estimated")
    fit = stats.linregress(market, strategy)
    alpha_se = float(fit.intercept_stderr)
    beta_se = float(fit.stderr)
    return pd.Series({
        "alpha": float(fit.intercept),
        "alpha_annual": float(fit.intercept) * periods_per_year,
        "alpha_se": alpha_se,
        "alpha_t": float(fit.intercept) / alpha_se if alpha_se > 0 else float("nan"),
        "beta": float(fit.slope),
        "beta_se": beta_se,
        "beta_t": float(fit.slope) / beta_se if beta_se > 0 else float("nan"),
        "r_squared": float(fit.rvalue) ** 2,
        "n_obs": float(n_obs),
    })
