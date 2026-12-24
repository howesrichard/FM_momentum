"""Two tests for look-ahead bias in a backtest of the 20/10 breakout rule on CBA.

Run them from the repository's top folder:

    python3 -m pytest ai_session/test_no_lookahead.py

They judge ai_session/samples/generated_breakout_backtest.py. To judge another
file, put its name in front of the command:

    BACKTEST_FILE=ai_session/my_breakout_backtest.py python3 -m pytest ai_session/test_no_lookahead.py

The file must hold a function breakout_backtest(close, entry_window, exit_window)
that returns a DataFrame with the columns "position" and "strategy_return".
"""

import os
import runpy
from pathlib import Path

import pandas as pd
import pytest

REPOSITORY = Path(__file__).resolve().parent.parent
CODE_FILE = os.environ.get("BACKTEST_FILE", "ai_session/samples/generated_breakout_backtest.py")


def load_backtest():
    """Run the code file and return its function breakout_backtest."""
    path = REPOSITORY / CODE_FILE
    if not path.exists():
        pytest.fail(f"{CODE_FILE} does not exist yet", pytrace=False)
    return runpy.run_path(str(path))["breakout_backtest"]


def load_cba():
    """The closes of CBA.AX used in notebook 2."""
    prices = pd.read_csv(REPOSITORY / "data" / "asx_prices.csv", index_col="Date", parse_dates=True)
    return prices["CBA.AX"]


def test_total_return_is_the_known_value():
    # Notebook 2, section 5: +119.2% with the one-day lag
    result = load_backtest()(load_cba(), 20, 10)
    total_return = (1 + result["strategy_return"]).prod() - 1
    assert total_return == pytest.approx(1.192, abs=0.001)


def test_position_does_not_need_prices_from_that_day_or_later():
    # The position held over a day earns the return that ends at that day's close, so it
    # must be settled by the close of the day before. For each day of 2020, remove every
    # later price, hide that day's close behind the previous one, and compare positions.
    backtest = load_backtest()
    close = load_cba()
    full_position = backtest(close, 20, 10)["position"]

    days_that_changed = []
    for day in close.loc["2020"].index:
        known = close.loc[:day].copy()
        known.iloc[-1] = known.iloc[-2]
        if backtest(known, 20, 10)["position"].iloc[-1] != full_position.loc[day]:
            days_that_changed.append(str(day.date()))

    assert days_that_changed == []
