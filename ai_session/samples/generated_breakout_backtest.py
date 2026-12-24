"""Backtest of a channel breakout rule.

Written by the course team to look like an assistant's first answer. It contains
one deliberate fault, of a kind that assistants make. Do not use it for anything else.
"""

import pandas as pd


def breakout_backtest(close, entry_window=20, exit_window=10):
    """Backtest a long-or-cash channel breakout rule on a Series of daily closes.

    Returns a DataFrame with the columns close, daily_return, position,
    strategy_return and equity.
    """
    # Highest and lowest close of the previous days (today is excluded to avoid look-ahead bias)
    upper = close.rolling(entry_window).max().shift(1)
    lower = close.rolling(exit_window).min().shift(1)

    # 1 after a breakout, 0 after a breakdown, otherwise carry the last value forward
    signal = pd.Series(float("nan"), index=close.index)
    signal[close > upper] = 1.0
    signal[close < lower] = 0.0
    signal = signal.ffill().fillna(0.0)

    # Calculate the daily returns and the strategy performance
    result = pd.DataFrame({"close": close})
    result["daily_return"] = close.pct_change().fillna(0.0)
    result["position"] = signal
    result["strategy_return"] = result["position"] * result["daily_return"]
    result["equity"] = (1 + result["strategy_return"]).cumprod()
    return result
