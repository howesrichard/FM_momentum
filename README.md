# FM_momentum: backtesting done properly (Day 4)

Day 4 of the Financial Modelling course, a six-day taught course for people who work or want to
work in finance and are new to Python. The day teaches how to test a trading rule on historical
prices without fooling yourself, with **momentum** as the case study. You build a complete backtest
of one rule on one ASX share and see what a single missing `.shift(1)` does to the result. You then
rebuild a Nasdaq-100 momentum test that appears to beat its benchmark, take it apart with its own
numbers, measure return and risk, and separate alpha from beta with a regression. The day ends with
an AI session in which you delegate a coding task to an agent and decide whether to accept the
result.

## The six days

| Day | Repository | Subject |
|---|---|---|
| 1 | [FM_intro](https://github.com/howesrichard/FM_intro) | Python, pandas and Git: the tools for the rest of the course |
| 2 | [FM_equity_research](https://github.com/howesrichard/FM_equity_research) | Data and valuation: prices, financial statements, a discounted cash flow model, Excel and a PDF report |
| 3 | [FM_yield_curve](https://github.com/howesrichard/FM_yield_curve) | Classes, bank bills and bonds, and a zero curve bootstrapped from market yields |
| **4 (today)** | **[FM_momentum](https://github.com/howesrichard/FM_momentum)** | **Backtesting done properly, with momentum as the case study** |
| 5 | [FM_portfolio_optimisation](https://github.com/howesrichard/FM_portfolio_optimisation) | Building portfolios from data, and what goes wrong |
| 6 | [FM_options](https://github.com/howesrichard/FM_options) | Pricing options three ways, and an introduction to machine learning |

## Before the day

- **Pre-work**: the [FM_intro app](https://howesrichard.github.io/FM_intro/python_basics_app/), completed before
  Day 1: functions, loops, lists and dictionaries, the terminal and Git.
- **Day 1 (FM_intro)**: your own module, DataFrames with `loc` and `iloc`, `pct_change`, charts.
- **Day 2 (FM_equity_research)**: `assert`, tables indexed by date, adjusted against unadjusted
  prices, why volatility is annualised with a square root, and how to specify a task for an AI
  assistant.
- **Day 3 (FM_yield_curve)**: `scipy.optimize.brentq`, `pytest`, and a first look at an agent.

There is nothing to prepare for Day 4 itself.

## What you will be able to do by the end of the day

1. Turn a rule in words into a signal with `shift` and `rolling`, and a signal into a position with
   the one-day lag, and recognise look-ahead bias from its result.
2. Say what momentum is (three different ideas), what the long-run evidence is, and why a universe
   of today's index members biases a test.
3. Measure a strategy: CAGR, volatility, Sharpe ratio, maximum drawdown, the number of trades and
   the effect of costs, against a benchmark an investor could have held.
4. Read a regression of strategy returns on the market (alpha, beta, standard errors), and explain
   the 2009 momentum crash with it.
5. Delegate a coding task to an agent with a written specification and acceptance tests, and review
   what it produced.

## Run sheet

Times are a guide, and the instructor may move them.

| Time | Min | Activity | Notebook and section |
|---|---|---|---|
| 09:00 | 15 | Opening: quiz on Day 3, today's outcomes | |
| 09:15 | 10 | Loading a price table; dates and rows | Notebook 1, sections 1 and 2 |
| 09:25 | 5 | **Hands-on**: a financial-year slice of BHP | Notebook 1, exercise 1 |
| 09:30 | 16 | Returns three ways, `shift`, `rolling` | Notebook 1, sections 3 to 5 |
| 09:46 | 5 | **Hands-on**: a 63-day return two ways | Notebook 1, exercise 2 |
| 09:51 | 9 | Two calendars, one chart, the equity curve | Notebook 1, sections 6 to 8 |
| 10:00 | 24 | The rule, the signal, and the position (with 5 minutes **hands-on**) | Notebook 2, sections 1 to 4 |
| 10:24 | 6 | Time in hand | |
| 10:30 | 15 | *Break* | |
| 10:45 | 16 | The equity curve, the backtest without the lag, counting trades, the functions | Notebook 2, sections 5 to 8 |
| 11:01 | 9 | **Hands-on**: the rule on BHP | Notebook 2, exercise 1 |
| 11:10 | 20 | Lecture: what momentum is, the evidence, short selling, how a backtest misleads | Notebook 3, sections 1 to 4, and exercise 1 |
| 11:30 | 21 | One window on the Nasdaq-100: winners and losers (with 4 minutes **hands-on**) | Notebook 4, sections 1 to 3 |
| 11:51 | 9 | Survivorship and the benchmark; what did we find? | Notebook 4, sections 4 to 6 |
| 12:00 | 6 | Lecture: two results from many start dates | Notebook 5, Part A |
| 12:06 | 13 | Total return is not enough; growth per year (with 3 minutes **hands-on**) | Notebook 6, sections 1 and 2 |
| 12:19 | 11 | Time in hand | |
| 12:30 | 60 | *Lunch* | |
| 13:30 | 40 | **Lab**: buying the dip | Day 4 Lab 1 |
| 14:10 | 22 | Volatility, the Sharpe ratio, drawdown (3 minutes **hands-on**), one table, costs | Notebook 6, sections 3 to 7 |
| 14:32 | 13 | Beta by hand, then with SciPy; reading a regression | Notebook 7, sections 1 to 3 |
| 14:45 | 5 | **Hands-on**: alpha and beta of BHP | Notebook 7, exercise 1 |
| 14:50 | 10 | Time in hand | |
| 15:00 | 15 | *Break* | |
| 15:15 | 20 | A fund that is 1.5 times the market; the 2009 momentum crash; before you believe a backtest | Notebook 7, sections 4 to 6 |
| 15:35 | 55 | **AI session 3**: delegating to an agent | [ai_session/](ai_session/AI_3_delegating_to_an_agent.ipynb) |
| 16:30 | 7 | Briefing on the assessed assignment | [Assessment/assignment.ipynb](Assessment/assignment.ipynb) |
| 16:37 | 8 | Time in hand | |
| 16:45 | 15 | Wrap-up and exit ticket | |

## Contents

Every notebook has a **Part A, in class**, and a **Part B, going further**, for after class.
Part A runs on its own, and nothing later in the day depends on a Part B. Exercises have
collapsed solutions. The after-class times are estimates.

| Notebook | In class (Part A) | Min | Going further (Part B) | Min |
|---|---|---|---|---|
| [1_time_series_pandas.ipynb](1_time_series_pandas.ipynb) | Moving a date by months, simple, n-day and log returns, `shift`, `rolling`, aligning two calendars, a chart with `fig, ax`, an equity curve | 45 | Slicing by date, live data, `ewm`, a table times a Series, rolling volatility, two panels, a log axis, markers | 45 |
| [2_signal_backtest.ipynb](2_signal_backtest.ipynb) | A complete backtest of a channel breakout rule on CBA: signal, position, the one-day lag, look-ahead bias, counting trades | 49 | Trading a day later still, a price chart with buy and sell markers, a function that refuses to look ahead, what the result is and is not | 45 |
| [3_momentum_evidence.ipynb](3_momentum_evidence.ipynb) | Lecture: three ideas called momentum, the evidence since 1927, short selling, how a backtest misleads | 20 | Where systematic strategies live, why momentum might exist, indicators, a practitioner's version, references | 45 |
| [4_cross_sectional_momentum.ipynb](4_cross_sectional_momentum.ipynb) | One formation and holding window on the Nasdaq-100: winners, losers, a long/short result, survivorship bias, the right benchmark | 30 | Adjusted prices, where the list of shares came from, two charts, the experiment as one function call, the "cleaning" step, other choices of window | 55 |
| [5_repeated_windows.ipynb](5_repeated_windows.ipynb) (extension notebook) | Lecture: two of its results | 6 | The same experiment from every valid date: a bug found from its fingerprints, overlapping results, honest standard errors, one continuous equity curve | 80 |
| [6_costs_and_performance.ipynb](6_costs_and_performance.ipynb) | CAGR, volatility, the Sharpe ratio, maximum drawdown, one table, trading costs | 35 | How uncertain a Sharpe ratio is, the momentum strategy measured the same way, the break-even cost with `brentq` | 40 |
| [7_alpha_beta_and_the_2009_crash.ipynb](7_alpha_beta_and_the_2009_crash.ipynb) | Alpha and beta with standard errors, a fund that is 1.5 times the market, the 2009 momentum crash, a checklist for any backtest | 38 | The regression as a picture, regressions of the day's strategies, an alpha that is really a bias, beta through time, 1932, what the crash teaches | 60 |
| [ai_session/AI_3_delegating_to_an_agent.ipynb](ai_session/AI_3_delegating_to_an_agent.ipynb) | What an agent is, review by known value, delegating a trading rule, look-ahead bias in generated code | 55 | A second delegation, comparing the strategies, judging the agent's own backtest | 30 |

If you do one thing after class, make it notebook 5: it shows how a bug hides inside thousands of
results, and how little evidence those results hold.

## The assessed assignment

[Assessment/assignment.ipynb](Assessment/assignment.ipynb) is the brief. It is introduced at 16:30, and
the work is done after class. It uses two things that are not covered in class: `ewm` for the MACD option
(notebook 1, section G3) and a price chart with buy and sell markers (notebook 2, section G1).

## The lab

**Day 4 Lab 1: buying the dip** (13:30, 40 minutes, in pairs). You write a rule that buys after
every fall, the opposite of the morning's momentum rules, keep a record of every trade, and compare
three ways of measuring its return. The labs are not in this repository. The instructor posts the
lab at the morning break. Save it in this repository's top folder, beside `backtest_tools.py`, and
open it before 13:30. It reads `data/amd_prices.csv`, which is already here. Git ignores the lab
file, so your answers are not committed by accident.

## The AI session

**AI session 3: delegating to an agent** (15:35, 55 minutes), in
[ai_session/](ai_session/AI_3_delegating_to_an_agent.ipynb). You finish a written specification and
its tests, hand the task to an agent in GitHub Copilot, and review what it did with Git, the tests
and a value you kept back. Then you find the look-ahead bias in a generated backtest. The folder
also holds a specification template, a review checklist and a sample backtest to review. The
instructor makes two more sample files available during the session: one for pairs who work without
Copilot, and one for everyone to save after class, for section G2. The file
[.github/copilot-instructions.md](.github/copilot-instructions.md) holds this repository's
conventions for an AI assistant.

## Using AI assistants

**Using AI assistants.** On Day 1 you were asked not to use AI coding assistants. From Day 2
onward you may use them, for example GitHub Copilot or a chat assistant, on two conditions. You must
understand your code and be able to explain any line of it when asked. And anything you submit must
say how you used AI: which tool, for what, and how you checked the result. Never paste API keys,
passwords or other people's personal information into an assistant.

Today's AI session, at 15:35, is about delegating a whole task to an agent and reviewing what comes
back.

## Getting started in a Codespace

1. **Open this repository in a Codespace.** On the repository page click the green **Code**
   button, choose the **Codespaces** tab, then **Create codespace on main**. It takes a minute
   or two to start, and it installs the libraries in `requirements.txt` for you.
2. **Open the first notebook**, `1_time_series_pandas.ipynb`. When VS Code asks for a kernel,
   choose **Python 3**.
3. **If an import fails** with `ModuleNotFoundError`, open a terminal
   (menu **Terminal > New Terminal**), run the line below, then restart the kernel.

   ```bash
   pip install -r requirements.txt
   ```

## Data

Every notebook runs offline from the files in [data/](data/), so everyone gets the same numbers:
daily prices of five ASX shares, an ASX 200 fund, AMD and the Nasdaq-100 members, and monthly
momentum factor returns since 1927. [data/README.md](data/README.md) gives the source, retrieval
date, columns and caveats of each file.

Where a notebook can also download live data, the cell is switched off with
`USE_LIVE_DATA = False`. Set it to `True` to try the download. Results from live data differ from
the outputs saved in the notebooks, because Yahoo re-adjusts past prices after every dividend.

## The modules, tests and tools

[backtest_tools.py](backtest_tools.py) is the day's shared module. Most of its functions are first
written step by step in a notebook, then imported with `import backtest_tools as bt`.

**Tests.** The [tests/](tests/) folder holds `pytest` tests of the module, against values worked
out by hand, and of the data files. Run them from the repository folder with:

```bash
python3 -m pytest
```

The AI session has its own test files, which fail until you have done the work. It says how to run
them.

**Tools.** The [tools/](tools/) folder is for the people who maintain the course. The scripts build
the data files, re-execute the notebooks, and check that Part A runs without Part B and that every
pointer to a section or an exercise resolves. You do not need to run any of them. Notebook 3 also
exports as slides, with `jupyter nbconvert 3_momentum_evidence.ipynb --to slides`.

## Getting help

- **A backtest result that looks too good**: look for a missing `.shift(1)`.
- **Your numbers differ from the saved outputs**: check that `USE_LIVE_DATA` is `False`.
- **A cell gives a strange result**: choose **Restart** and then **Run All**, so that the cells run
  in order. If the kernel stopped over a break, do the same.
- **`ModuleNotFoundError`**: run `pip install -r requirements.txt` in the terminal, then restart
  the kernel. If the missing module is `backtest_tools`, check that the notebook is in the same
  folder as that file.
- **An error you do not understand**: read the last line of the traceback first (Day 1).
- Otherwise ask the instructor, or the person next to you.

## Glossary additions

Terms new today. They add to the glossaries of the earlier days. The basics (ticker, library, module,
notebook, Codespace) are in the FM_intro README.

| Term | Meaning in this course |
|---|---|
| **backtest** | A simulation of how a mechanical trading rule would have performed on historical prices. |
| **signal** | What the rule says at a point in time, computed only from data up to that time. Today: 1 for long, 0 for cash. |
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
| **basis point** | One hundredth of one per cent, 0.0001: 10 basis points is 0.10%. |
| **CAGR** | Compound annual growth rate: the constant yearly return that gives the same end value. |
| **Sharpe ratio** | Annualised mean return above the risk-free rate, divided by annualised volatility. |
| **drawdown, maximum drawdown** | The fall of the equity curve below its previous peak; the largest such fall. |
| **alpha, beta** | From a regression of strategy returns on market returns: beta is market exposure, alpha the average return not explained by it. |
| **standard error, t-statistic** | The standard deviation of an estimate, which says how uncertain it is; the estimate divided by its standard error. |
| **in-sample, out-of-sample** | In-sample: the data used to make a choice, such as a rule, its parameters or a portfolio. Out-of-sample: data that the choice never saw. |
| **benchmark** | What the strategy is compared with. It should be something you could have held and built the same way (total return, same weighting). |
| **adjusted price** | A past price rescaled for later dividends and splits so that returns are right; it is not the price that traded on the day. |
| **specification** | A written description of a task that leaves nothing to guess: what goes in, what comes out, the method, the edge cases and what not to do. For an agent, add a purpose, a worked example, the tests and the files it may change. |
| **acceptance test** | A test, written before the work is done, that the work must pass to be accepted. |
| **branch** | In Git, a separate line of work. Changes on a branch leave `main` as it was until you merge them. |

## Renamed in the six-day refit

In December 2026 the repository was refitted from self-study to one taught day. **No notebook was
renamed**, but each was split into Part A and Part B and its sections were renumbered. Use this
table to follow an older reference. The exercises kept their numbers.

| Notebook | Old section: new section |
|---|---|
| `1_time_series_pandas.ipynb` | 1: 1 and G2; 2: 2 (slicing by date is G1); 3: 3; 4: 4; 5: 5 (rolling volatility is G5); 6: G3; 7: 6 and G4; 8: 7 and G5; 9: 8 |
| `2_signal_backtest.ipynb` | 1 to 7: unchanged; 8: G1; 9: 8, G1 and G2; 10: G3 |
| `3_momentum_evidence.ipynb` | 1: G1; 2: 1; 3: 2; 4: G2; 5: 3; 6: G3; 7: 4; 8: G4; 9: G5 |
| `4_cross_sectional_momentum.ipynb` | 1: 1 and G1; 2: G2; 3: 2 and G3; 4: 3; 5: G4; 6(a) and 6(b): 4; 6(c): G5; 6(d): G6; 7: 5 and G5; 8: 6 |
| `5_repeated_windows.ipynb` | 1 to 9: G1 to G9 |
| `6_costs_and_performance.ipynb` | 1 to 3: unchanged; 4: 4, G1 and G2; 5: 5; 6: 6 and G2; 7: 7, G2 and G3; 8: AI session 3 |
| `7_alpha_beta_and_the_2009_crash.ipynb` | 1: 1; 2: 2 and G1; 3: 3; 4: 4 (4(a)), G2 (4(b)) and G3 (4(c)); 5: G4; 6: 5 and G5; 7: G6; 8: 6 |

The lab that used to be in this repository is now Day 4 Lab 1, which the instructor distributes. The
module `backtest_tools.py`, its public names and the data files kept their names.

## Licence

MIT. See [LICENSE](LICENSE).
