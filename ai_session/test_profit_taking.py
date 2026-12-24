"""Acceptance tests for profit_taking_strategy, written before the code exists.

Run them from the repository's top folder:

    python3 -m pytest ai_session/test_profit_taking.py

They judge the function in ai_session/profit_taking.py. To judge another file,
put its name in front of the command:

    PROFIT_TAKING_FILE=ai_session/samples/another_file.py python3 -m pytest ai_session/test_profit_taking.py

Two assert lines are unfinished. You complete them, from a worked example done by hand.
"""

import os
import runpy
from pathlib import Path

import pandas as pd
import pytest

REPOSITORY = Path(__file__).resolve().parent.parent
CODE_FILE = os.environ.get("PROFIT_TAKING_FILE", "ai_session/profit_taking.py")


def load_strategy():
    """Run the code file and return its function profit_taking_strategy."""
    path = REPOSITORY / CODE_FILE
    if not path.exists():
        pytest.fail(f"{CODE_FILE} does not exist yet", pytrace=False)
    return runpy.run_path(str(path))["profit_taking_strategy"]


def make_worked_example():
    """Six illustrative closes, one a day."""
    return pd.DataFrame({
        "date": pd.bdate_range("2025-03-03", periods=6),
        "close": [10.0, 13.0, 12.5, 9.0, 9.5, 10.0],
    })


def load_amd():
    """AMD's daily closes for 2020 and 2021, from the course data."""
    prices = pd.read_csv(REPOSITORY / "data" / "amd_prices.csv", index_col="Date", parse_dates=True)
    closes = prices["AMD"].loc["2020":"2021"]
    return pd.DataFrame({"date": closes.index, "close": closes.to_numpy()})


def test_worked_example_shares_traded():
    strategy = load_strategy()
    out = strategy(make_worked_example(), profit_take_percentage=0.20, share_size=100)
    # Unfinished: replace the three dots with your six share counts, 0 for no trade
    assert out["shares_traded"].tolist() == [...]


def test_worked_example_cash_flows():
    strategy = load_strategy()
    out = strategy(make_worked_example(), profit_take_percentage=0.20, share_size=100)
    # Unfinished: replace the three dots with your six cash flows, negative for a purchase
    assert out["costs_proceeds"].round(2).tolist() == [...]


def test_output_columns_and_input_unchanged():
    strategy = load_strategy()
    example = make_worked_example()
    out = strategy(example, profit_take_percentage=0.20, share_size=100)
    for column in ["trade_type", "shares_traded", "costs_proceeds", "accumulated_shares"]:
        assert column in out.columns
    assert set(out["trade_type"]) <= {"buy", "sell", ""}
    assert example.columns.tolist() == ["date", "close"]


def test_every_share_bought_is_sold():
    strategy = load_strategy()
    out = strategy(load_amd(), profit_take_percentage=0.20, share_size=100)
    bought = out.loc[out["trade_type"] == "buy", "shares_traded"].sum()
    sold = out.loc[out["trade_type"] == "sell", "shares_traded"].sum()
    assert bought == sold
    assert out["accumulated_shares"].iloc[-1] == 0


def test_threshold_never_met_gives_the_baseline():
    # No close is ever 1,000 times the average price, so only the baseline rule is left
    strategy = load_strategy()
    out = strategy(load_amd(), profit_take_percentage=999.0, share_size=100)
    assert (out["trade_type"] == "buy").sum() == 249
    assert out["costs_proceeds"].sum() == pytest.approx(1_520_474.00, abs=0.01)
