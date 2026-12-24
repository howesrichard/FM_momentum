# Data files for Day 4 (FM_momentum)

Every notebook in this repository runs from the files in this folder, so the day works offline
and gives the same numbers for everyone. The files were built by `tools/build_data.py` on
23 December 2026 (maintainers only; participants do not run it).

Each file is described below in the same layout. Redistribution terms for every file are for the
course owner to confirm.

### asx_prices.csv

```text
What it is:        Daily closing prices of five ASX shares and one ASX 200 exchange-traded fund.
Source:            Yahoo Finance, through the yfinance library (version 1.9.0).
Retrieved:         23 December 2026.
How it was made:   python3 tools/build_data.py, which calls
                   yf.download(["BHP.AX", "CBA.AX", "CSL.AX", "WES.AX", "WOW.AX", "STW.AX"],
                               start="2010-01-01", end="2026-01-01",
                               auto_adjust=True, progress=False)["Close"]
Shape:             4,045 rows by 6 columns; 4 January 2010 to 31 December 2025.
Columns and units: Date (YYYY-MM-DD), then BHP.AX, CBA.AX, CSL.AX, WES.AX, WOW.AX, STW.AX.
                   Australian dollars per share or unit, four decimals.
Price basis:       adjusted close (dividends and splits; not the price that traded on the day)
Missing values:    1: STW.AX on 24 October 2025. Left empty in the file, never filled.
Caveats:           STW.AX is the SPDR S&P/ASX 200 ETF. It is the "market" in today's ASX
                   regressions because, being adjusted, it is a total return series.
                   Day 5 has a file of the same name with different columns (ASX codes without
                   ".AX", a different set of securities, from 2015-12-31).
                   Yahoo re-adjusts past prices after every dividend, so a later download gives
                   slightly different numbers.
                   Redistribution terms: for the course owner to confirm.
```

Which download is in the file. Two downloads were made on 23 December 2026, less than an hour apart. The
file holds the **earlier** one (kept by the course as a cached copy), not the one
`tools/build_data.py` made when it ran. The reason is the agreement check with Day 5 described
next: the two downloads differ by at most 0.0012% of a price (Yahoo's adjusted prices carry
floating-point noise), which after rounding to four decimals moved two values by 0.0002, more than
the check allows. The earlier download passes the check.

Agreement with Day 5. `CBA` must be the same series on Day 4 as on Day 5
(FM_portfolio_optimisation). `tools/build_data.py` compares the five shared shares (BHP, CBA, CSL,
WES, WOW) with Day 5's `data/asx_prices.csv` on every date from 31 December 2015 to
31 December 2025 where both files have a value. Result for the committed file: **passed**; 12,655
values compared; largest difference 0.0001 (the last decimal place); the two files have the same
dates over that period.

### amd_prices.csv

```text
What it is:        Daily closing price of Advanced Micro Devices (AMD), used by the
                   alignment example in notebook 1, by AI session 3 and by the lab.
Source:            Derived from a larger file, not in this repository, which was
                   yfinance history() output for AMD (Yahoo Finance). That file's own retrieval
                   date was not recorded; its last row is 16 January 2026.
Retrieved:         Derived on 23 December 2026. (Snapshot date: on or after 16 January 2026.)
How it was made:   python3 tools/build_data.py, which did
                   raw = pd.read_csv("Lab/AMD.csv")      # the larger file
                   amd = pd.DataFrame({"Date": raw["Date"].str[:10], "AMD": raw["Close"].round(4)})
                   Without the larger file the script leaves this file as it is.
Shape:             11,554 rows by 1 column; 17 March 1980 to 16 January 2026.
Columns and units: Date (YYYY-MM-DD), AMD. US dollars per share, four decimals.
Price basis:       close adjusted for splits; the source file records no dividends
Missing values:    None.
Caveats:           US trading days, which differ from ASX trading days (notebook 1, section 6).
                   Redistribution terms: for the course owner to confirm.
```

### ndx_constituents.csv

```text
What it is:        The tickers of the Nasdaq-100 index as listed in December 2025.
Source:            The Wikipedia page "Nasdaq-100", components table, as printed in the stored
                   output of this repository's original single_window.ipynb (December 2025).
Retrieved:         December 2025 (by the original notebook). Written to this file 23 December 2026.
How it was made:   python3 tools/build_data.py, which holds the list as a literal. It does not
                   read the web page. The list was checked against the stored notebook output
                   (the same 101 tickers) before that notebook was removed.
Shape:             101 rows by 1 column. No dates.
Columns and units: ticker (text), in alphabetical order.
Price basis:       not a price file
Missing values:    None.
Caveats:           101 tickers for 100 companies: Alphabet has two share classes (GOOG, GOOGL).
                   This is the membership of December 2025. Applying it to earlier years is
                   survivorship bias, which notebook 4, section 4, measures. The index has
                   changed since.
                   Redistribution terms: for the course owner to confirm.
```

### ndx_prices.csv

```text
What it is:        Daily closing prices of the December 2025 Nasdaq-100 members, for the years
                   the original notebooks used.
Source:            Yahoo Finance, through the yfinance library (version 1.9.0).
Retrieved:         23 December 2026 (fresh download by tools/build_data.py).
How it was made:   python3 tools/build_data.py, which calls, in batches of 20 tickers with a
                   pause between batches,
                   yf.download(batch, start="2010-07-01", end="2021-06-30",
                               auto_adjust=True, progress=False)["Close"]
                   then drops the tickers with no data and sorts the columns by ticker.
Shape:             2,768 rows by 96 columns; 1 July 2010 to 29 June 2021.
Columns and units: Date (YYYY-MM-DD), then one column per ticker in alphabetical order.
                   US dollars per share, four decimals.
Price basis:       adjusted close (dividends and splits; not the price that traded on the day)
Missing values:    78 columns are complete. 18 columns are empty before the ticker's first price
                   (list below) and complete after it. Left empty in the file, never filled.
Caveats:           Adjusted prices can be far from the price that traded: the lowest value in
                   the file is about 0.20 (NVDA in August 2010).
                   Five of the 101 tickers have no column (see below).
                   Redistribution terms: for the course owner to confirm.
```

Tickers Yahoo no longer serves (build date 23 December 2026). Five tickers in
`ndx_constituents.csv` returned no data for 1 July 2010 to 29 June 2021 and have no column. They
were recorded, not replaced.

| Ticker | What Yahoo returned on 23 December 2026 |
|---|---|
| `ARM` | No data in the period. Yahoo's first price for this ticker is 14 September 2023. |
| `CEG` | No data in the period. Yahoo's first price for this ticker is 19 January 2022. |
| `GEHC` | No data in the period. Yahoo's first price for this ticker is 15 December 2022. |
| `EA` | No data for any date ("possibly delisted; no price data found"). The original notebook's stored download did include this ticker: it reported failures only for ARM, CEG and GEHC. |
| `WBD` | No data for any date ("possibly delisted; no price data found"). The original notebook's stored download did include this ticker: it reported failures only for ARM, CEG and GEHC. |

Columns that start late, with the date of the first price: ABNB 2020-12-10, APP 2021-04-15,
CRWD 2019-06-12, DASH 2020-12-09, DDOG 2019-09-19, FANG 2012-10-12, FER 2012-08-13,
KHC 2015-07-06, META 2012-05-18, NXPI 2010-08-06, PANW 2012-07-20, PDD 2018-07-26,
PLTR 2020-09-30, PYPL 2015-07-06, SHOP 2015-05-20, TEAM 2015-12-09, WDAY 2012-10-12,
ZS 2018-03-16.

Cross-check. The fresh download was compared with a cached download made earlier the same day: the
same 96 columns and 2,768 dates, largest relative difference 0.023% (NVDA, where a price near 0.20
is rounded to four decimals); no column differs by more than 0.1%.

### ndx_benchmarks.csv

```text
What it is:        Daily closes of three Nasdaq-100 benchmarks over the same dates as
                   ndx_prices.csv.
Source:            Yahoo Finance, through the yfinance library (version 1.9.0).
Retrieved:         23 December 2026 (fresh download by tools/build_data.py).
How it was made:   python3 tools/build_data.py, which calls
                   yf.download(["QQQ", "QQEW", "^NDX"], start="2010-07-01", end="2021-06-30",
                               auto_adjust=True, progress=False)["Close"]
Shape:             2,768 rows by 3 columns; 1 July 2010 to 29 June 2021 (the same dates as
                   ndx_prices.csv).
Columns and units: Date (YYYY-MM-DD), QQQ, QQEW, ^NDX. QQQ and QQEW in US dollars per unit;
                   ^NDX in index points. Four decimals.
Price basis:       adjusted close (dividends and splits; not the price that traded on the day).
                   ^NDX is a price index, so its adjusted and unadjusted closes are the same.
Missing values:    None.
Caveats:           QQQ is the capitalisation-weighted Nasdaq-100 ETF and QQEW the equal-weighted
                   one. Both held the index's true membership through time, which is why they
                   are the honest comparison in notebook 4. ^NDX leaves out dividends.
                   Redistribution terms: for the course owner to confirm.
```

Cross-check against the cached download made earlier the same day: largest relative difference
0.0006%.

### ff_momentum_monthly.csv

```text
What it is:        Monthly US returns: the market above the risk-free rate, the risk-free rate,
                   the momentum factor, and the lowest and highest tenths of shares ranked on
                   prior return.
Source:            Kenneth R. French Data Library (Dartmouth), three files:
                   https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip
                   https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip
                   https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Portfolios_Prior_12_2_CSV.zip
Retrieved:         23 December 2026 (fresh download of all three by tools/build_data.py).
                   Each file is headed "This file was created using the 202610 CRSP database."
How it was made:   python3 tools/build_data.py. From each file the first monthly table is read
                   (rows with a six-digit YYYYMM key); the three are joined on the month; rows
                   with a missing-value code (-99.99 or -999) would be dropped (there were none);
                   every value is divided by 100.
Shape:             1,198 rows by 5 columns; January 1927 to October 2026.
Columns and units: Date (the month-end date, YYYY-MM-DD), then
                   mkt_rf   "Mkt-RF": market return minus the risk-free return
                   rf       "RF": the one-month Treasury bill return (a monthly return,
                            not an annual rate)
                   mom      "Mom": the momentum factor
                   losers   "Lo PRIOR" from the table "Value Weight Returns -- Monthly"
                   winners  "Hi PRIOR" from the same table
                   All are decimal returns for one month (0.01 is 1%), four decimals.
Price basis:       not a price file
Missing values:    None.
Caveats:           Paper portfolios: no trading costs, no borrowing fees, not a fund.
                   The library revises its files; a later download can differ.
                   Each source file ends with the line
                   "Copyright 2026 Eugene F. Fama and Kenneth R. French".
                   Redistribution terms: for the course owner to confirm.
```

What `mom` is, quoted from the header of `F-F_Momentum_Factor.csv` as downloaded:

> This file was created using the 202610 CRSP database.  It
> contains a momentum factor, constructed from six value-weight portfolios formed
> using independent sorts on size and prior return of NYSE, AMEX, and NASDAQ stocks
> Mom    is the average of the returns on two (big and small) high prior return portfolios
> minus the average of the returns on two low prior return portfolios.  The portfolios
> are constructed monthly.  Big means a firm is above the median market cap on the NYSE
> at the end of the previous month; small firms are below the median NYSE market cap.
> Prior return is measured from month -12 to - 2.  Firms in the low prior return
> portfolio are below the 30th NYSE percentile.  Those in the high portfolio are above
> the 70th NYSE percentile.

What `losers` and `winners` are, quoted from the header of `10_Portfolios_Prior_12_2.csv`:

> It contains value- and equal-weighted returns for  10 prior-return portfolios.
> The portfolios are constructed monthly. PRIOR_RET is from -12 to - 2.

So `winners - losers` is not the same series as `mom`: the factor uses six portfolios split on
size and the 30th and 70th percentiles, and the deciles use the top and bottom tenths.

The header of `F-F_Research_Data_Factors.csv` adds: "The 1-month TBill rate data until 202405 are
from Ibbotson Associates. Starting from 202406, the 1-month TBill rate is from ICE BofA US 1-Month
Treasury Bill Index."

### check_values.json

```text
What it is:        The canonical numbers that the notebooks quote in their text, computed from
                   the files above with backtest_tools.py.
Source:            This repository.
Retrieved:         Built 23 December 2026.
How it was made:   python3 tools/make_check_values.py
Shape:             One JSON object. The "notes" entry says how each group of numbers is defined.
Columns and units: Decimals unless a key says otherwise (0.05 is 5%); floats rounded to 6 decimals.
Price basis:       not a price file
Missing values:    None.
Caveats:           tests/test_snapshot.py checks that the module reproduces these values.
                   Redistribution terms: for the course owner to confirm.
```

## Using these files

The notebooks run from these files. Live downloads are optional (`USE_LIVE_DATA = True` in a
notebook) and give different numbers, because Yahoo re-adjusts past prices and the French library
revises its files. Rerunning `tools/build_data.py` changes the numbers quoted in the notebooks; if
you do, also run `python3 tools/make_check_values.py` and `python3 -m pytest`, and re-execute the
notebooks with `python3 tools/run_notebooks.py`, which uses fixed chart settings. All course
snapshots are meant to be refreshed together, once a year.
