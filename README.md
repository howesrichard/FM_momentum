# FM_momentum: backtesting done properly

Week 4 of the Financial Modelling course, for finance students who have finished weeks 1 to 3.
The week teaches how to test a trading rule on historical prices without fooling yourself, with
momentum as the case study. You start with the time-series pandas the week needs, build a
complete backtest of one rule on one ASX share, and see what a single missing `.shift(1)` does to
the result. You then read what momentum is and what the long-run evidence says, rebuild a
Nasdaq-100 momentum backtest that appears to beat its benchmark, and take it apart with its own
numbers. The last two notebooks add trading costs and the standard performance measures, separate
alpha from beta with a regression, and end with the 2009 momentum crash.

## Where this fits

Week 4 of 6.

- **Before this:** FM_yield_curve (week 3: classes, `pytest`, `brentq`).
- **After this:** FM_portfolio_optimisation (week 5).

## Before you start

The week relies on these earlier weeks. Each notebook repeats the pointers it needs.

- **[FM_intro](https://github.com/howesrichard/FM_intro/tree/main) (week 1)**, notebooks 6, 8
  and 9: functions and your own module, DataFrames with `loc` and `iloc`, `pct_change`, `plt`
  charts, yfinance with a CSV fallback.
- **FM_equity_research (week 2)**: `assert`, date indexes, `pd.DateOffset`, `resample`, a first
  rolling window, adjusted against unadjusted prices, and why volatility is annualised with a
  square root.
- **FM_yield_curve (week 3)**: classes, `pytest`, and `scipy.optimize.brentq`.

## Getting started in a Codespace

1. **Open this repository in a Codespace.** On the repository page click the green **Code**
   button, choose the **Codespaces** tab, then **Create codespace on main**. The Codespace
   installs the libraries in `requirements.txt` for you while it starts.
2. **Open the first notebook**, `1_time_series_pandas.ipynb`. When VS Code asks for a kernel,
   choose **Python 3**.
3. **Work through the notebooks in number order.**
4. **If a notebook reports a missing library**, run this in the terminal
   (menu **Terminal > New Terminal**), then restart the kernel:

   ```bash
   pip install -r requirements.txt
   ```

5. **Run the checks** (a habit from week 3). In the terminal:

   ```bash
   python3 -m pytest
   ```

   Every test should pass.

## Contents with times

Work through the notebooks in order. Each ends with a **Your turn** section of five exercises
with collapsed solutions. Times are in minutes.

| Notebook | What it covers | Core | With optional |
|---|---|---|---|
| `1_time_series_pandas.ipynb` | Date slicing and date arithmetic, simple, n-day and log returns, `shift`, `rolling`, `ewm`, alignment, charts with `fig, ax`, equity curves | 75 | 90 |
| `2_signal_backtest.ipynb` | A complete backtest of a channel breakout rule on CBA: signal, position, the one-day lag, look-ahead bias, counting trades, buy and sell markers | 75 | 90 |
| `3_momentum_evidence.ipynb` | What momentum is, the three ideas often run together, the evidence since 1927, short selling, how a backtest misleads, a reference list. Lecturers: it exports as slides with `jupyter nbconvert 3_momentum_evidence.ipynb --to slides` | 60 | 75 |
| `4_cross_sectional_momentum.ipynb` | One formation and holding window on the Nasdaq-100: winners, losers, a long/short result, survivorship bias, the right benchmark | 80 | 90 |
| `5_repeated_windows.ipynb` | The same experiment from every valid date, a truncation bug found from its fingerprints, overlapping results, honest standard errors, one continuous equity curve | 70 | 90 |
| `6_costs_and_performance.ipynb` | CAGR, volatility, Sharpe ratio, maximum drawdown, trading costs, the break-even cost with `brentq`, and the week's "Using AI well" section | 75 | 75 |
| `7_alpha_beta_and_the_2009_crash.ipynb` | Regressing strategy returns on the market, alpha and beta with standard errors, an alpha that is really a bias, the 2009 momentum crash, a checklist for any backtest | 90 | 100 |
| **Total** | | **525 (about 8.8 hours)** | **610 (about 10.2 hours)** |
| `Lab/Simple_Strategy.ipynb` | Lab, done in class (1.5 hours of timetabled time, not counted as self-study): a dip-buying rule tracked trade by trade, and how to measure its return. A contrarian contrast to the week's momentum rules | | |
| `Assessment/assignment.ipynb` | The assessed team assignment brief | | |

What is optional: in notebook 1, exercise 5 (US and ASX closing order); in notebook 2, exercise 5
(a `BreakoutStrategy` class); in notebook 3, section 1 (industry context) and section 8 (a
practitioner's version); in notebook 4, section 2 (where the list came from, a live web request);
in notebook 5, exercise 5 (monthly overlapping cohorts); in notebook 7, exercise 5 (sub-period
alpha). Notebook 6 has no optional part. Optional parts carry "(optional)" in their headings and
nothing later depends on them. The live download cells ("Live data (optional)" in notebook 1, and
the same switch in later notebooks) are also optional and are off by default; see Data below. The
times are estimates.

Other files:

| Path | Contents |
|---|---|
| `backtest_tools.py` | The week's shared module. Each function is first written step by step in a notebook, then imported with `import backtest_tools as bt` |
| `tests/` | `pytest` checks of the module against values worked out by hand, and of the data files |
| `data/` | The price and factor files the notebooks read; `data/README.md` describes each one |
| `tools/` | Maintainers' scripts: `build_data.py` and `make_check_values.py` build the data files, and `run_notebooks.py` re-executes the notebooks so that the saved outputs do not depend on one machine's chart settings. Students do not run them |
| `output/` | Created when a notebook writes a file; it is not committed |

## Data

Every notebook runs offline from the files in `data/`, so everyone gets the same numbers. Where a
notebook can also download live data, the cell is switched off by default with
`USE_LIVE_DATA = False`. Set it to `True` to try the download; results from live data will differ
from the outputs saved in the notebooks, because Yahoo re-adjusts past prices after every
dividend. [`data/README.md`](data/README.md) gives the source, retrieval date and columns of each
file.

## Using AI assistants

**Using AI assistants.** In week 1 you were asked not to use AI coding assistants. From week 2 onward you may use them, for example GitHub Copilot or a chat assistant, on two conditions. You must understand your code and be able to explain any line of it when asked. And anything you submit must say how you used AI: which tool, for what, and how you checked the result. Never paste API keys, passwords or other people's personal information into an assistant. Notebook 6 has a short section, "Using AI well", on how to specify a task, check the answer against a value you already know, and what to do when the answer is wrong.

## Getting help

- **An error you do not understand**: read the last line of the traceback first (FM_intro
  notebook 1).
- **`ModuleNotFoundError`**: run `pip install -r requirements.txt` in the terminal, then restart
  the kernel.
- **A cell gives a strange result**: run **Restart Kernel and Run All** so the cells run in order.
- **A backtest result that looks too good**: look for a missing `.shift(1)`.
- **Your numbers differ from the saved outputs**: check that `USE_LIVE_DATA` is `False`.
- Otherwise ask in the course forum or at the next session.

## Glossary additions

Terms new this week. The FM_intro README has the glossary for the basics (ticker, library,
notebook, Codespace).

| Term | Meaning in this course |
|---|---|
| **backtest** | A simulation of how a mechanical trading rule would have performed on historical prices. |
| **signal** | What the rule says at a point in time, computed only from data up to that time. This week: 1 for long, 0 for cash. |
| **position** | What you hold. The signal moved forward by the time it takes to trade: at least one period. |
| **look-ahead bias** | Using information in a backtest that was not available when the decision would have been made. |
| **survivorship bias** | Testing on a list of assets chosen because they survived or prospered, such as today's index members applied to the past. |
| **long / short / cash** | Long: you own the asset. Short: you have sold borrowed shares and profit if the price falls. Cash: neither. |
| **long/short return** | Profit on one dollar long and one dollar short, per dollar of one side: the long leg's return minus the short leg's. |
| **cross-sectional momentum** | Ranking many assets against each other on past return and buying the top while shorting the bottom. |
| **trend following (time-series momentum)** | Trading one asset on the direction of its own past price. |
| **contrarian** | Buying after falls and selling after rises: the opposite of momentum. |
| **formation period, holding period, skip month** | The months used to rank; the months the portfolio is held; a month left out between them. |
| **equity curve** | The value through time of one dollar following the strategy. |
| **trade, round trip** | A trade is one change of position. A round trip is an entry and its exit. |
| **basis point** | One hundredth of one per cent: 10 basis points is 0.10%. |
| **CAGR** | Compound annual growth rate: the constant yearly return that gives the same end value. |
| **Sharpe ratio** | Annualised mean return above the risk-free rate, divided by annualised volatility. |
| **drawdown, maximum drawdown** | The fall of the equity curve below its previous peak; the largest such fall. |
| **alpha, beta** | From a regression of strategy returns on market returns: beta is market exposure, alpha the average return not explained by it. |
| **standard error, t-statistic** | The uncertainty of an estimate; the estimate divided by its standard error. |
| **in-sample, out-of-sample** | In-sample: the data used to choose a rule or its parameters. Out-of-sample: later data that the choice never saw. |
| **benchmark** | What the strategy is compared with. It should be something you could have held and built the same way (total return, same weighting). |
| **adjusted price** | A past price rescaled for later dividends and splits so that returns are right; it is not the price that traded on the day. |

## Licence

See [LICENSE](LICENSE).
