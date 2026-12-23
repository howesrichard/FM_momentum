"""Build every file in data/ for week 4 (FM_momentum).

For maintainers only. Students do not run this script: the notebooks read the
committed files in data/. Rerunning it changes the numbers quoted in the
notebooks, so after a rebuild also run

    python3 tools/make_check_values.py
    python3 -m pytest

and re-execute the notebooks.

Run from the repository root, with network access:

    python3 tools/build_data.py

What it writes (all in data/):

    asx_prices.csv           six ASX series from Yahoo Finance, adjusted close
    amd_prices.csv           AMD close, derived from the old Lab/AMD.csv
    ndx_constituents.csv     the December 2025 Nasdaq-100 list (a literal below)
    ndx_prices.csv           adjusted close for those tickers, July 2010 to June 2021
    ndx_benchmarks.csv       QQQ, QQEW and ^NDX over the same dates
    ff_momentum_monthly.csv  Ken French market, risk-free, momentum and decile returns

It also writes output/build_report.json (gitignored), which holds the facts
that data/README.md records: dates, shapes, missing values, tickers that
returned nothing and the results of the agreement checks.

Yahoo limits how fast it can be asked, so prices are downloaded in batches,
with a pause between batches and several attempts for a batch that fails.
A ticker that returns nothing is recorded and never replaced by another.
"""

import argparse
import datetime
import io
import json
import os
import time
import zipfile

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output")

ASX_TICKERS = ["BHP.AX", "CBA.AX", "CSL.AX", "WES.AX", "WOW.AX", "STW.AX"]
ASX_START, ASX_END = "2010-01-01", "2026-01-01"

BENCHMARK_TICKERS = ["QQQ", "QQEW", "^NDX"]
NDX_START, NDX_END = "2010-07-01", "2021-06-30"

# The Nasdaq-100 as listed on Wikipedia in December 2025 (101 tickers, because
# Alphabet has two share classes). This is the list the original
# single_window.ipynb printed. It is a literal on purpose: the page changes.
NDX_CONSTITUENTS = [
    "AAPL", "ABNB", "ADBE", "ADI", "ADP", "ADSK", "AEP", "ALNY", "AMAT", "AMD",
    "AMGN", "AMZN", "APP", "ARM", "ASML", "AVGO", "AXON", "BKNG", "BKR", "CCEP",
    "CDNS", "CEG", "CHTR", "CMCSA", "COST", "CPRT", "CRWD", "CSCO", "CSGP", "CSX",
    "CTAS", "CTSH", "DASH", "DDOG", "DXCM", "EA", "EXC", "FANG", "FAST", "FER",
    "FTNT", "GEHC", "GILD", "GOOG", "GOOGL", "HON", "IDXX", "INSM", "INTC", "INTU",
    "ISRG", "KDP", "KHC", "KLAC", "LIN", "LRCX", "MAR", "MCHP", "MDLZ", "MELI",
    "META", "MNST", "MPWR", "MRVL", "MSFT", "MSTR", "MU", "NFLX", "NVDA", "NXPI",
    "ODFL", "ORLY", "PANW", "PAYX", "PCAR", "PDD", "PEP", "PLTR", "PYPL", "QCOM",
    "REGN", "ROP", "ROST", "SBUX", "SHOP", "SNPS", "STX", "TEAM", "TMUS", "TRI",
    "TSLA", "TTWO", "TXN", "VRSK", "VRTX", "WBD", "WDAY", "WDC", "WMT", "XEL",
    "ZS",
]

FRENCH_BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_FILES = {
    "factors": "F-F_Research_Data_Factors_CSV.zip",
    "momentum": "F-F_Momentum_Factor_CSV.zip",
    "deciles": "10_Portfolios_Prior_12_2_CSV.zip",
}
# A generic client name: no personal or course details go in the header.
USER_AGENT = "python-requests (course data build script)"

BATCH_SIZE = 20
PAUSE_BETWEEN_BATCHES = 10      # seconds
MAX_ATTEMPTS = 5
FIRST_RETRY_PAUSE = 30          # seconds; doubles after each failed attempt

# Agreement check with week 5 (FM_portfolio_optimisation), whose file uses
# ASX codes without the ".AX" suffix.
WEEK5_COLUMNS = {"BHP.AX": "BHP", "CBA.AX": "CBA", "CSL.AX": "CSL",
                 "WES.AX": "WES", "WOW.AX": "WOW"}
WEEK5_START, WEEK5_END = "2015-12-31", "2025-12-31"
WEEK5_TOLERANCE = 1e-4


# ---------------------------------------------------------------------------
# Downloading
# ---------------------------------------------------------------------------

def download_close(tickers, start, end):
    """Adjusted closes for a list of tickers, one column each (may be all empty)."""
    import yfinance as yf

    data = yf.download(tickers, start=start, end=end, auto_adjust=True,
                       progress=False)
    if data is None or len(data) == 0:
        return pd.DataFrame(columns=tickers)
    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    return close


def download_with_retries(tickers, start, end, label):
    """Download one batch, trying again when nothing at all comes back."""
    pause = FIRST_RETRY_PAUSE
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            close = download_close(tickers, start, end)
            if close.notna().any().any():
                return close
            problem = "empty result"
        except Exception as error:      # network errors, rate limits
            problem = f"{type(error).__name__}: {error}"
        print(f"  {label}: attempt {attempt} of {MAX_ATTEMPTS} failed ({problem})")
        if attempt < MAX_ATTEMPTS:
            print(f"  waiting {pause} seconds")
            time.sleep(pause)
            pause *= 2
    return pd.DataFrame(columns=tickers)


def download_in_batches(tickers, start, end, label):
    """Download many tickers in batches of BATCH_SIZE with a pause between them.

    After the batches, the tickers that returned nothing are asked for once
    more, on their own, after a pause. That separates "Yahoo was busy" from
    "Yahoo has no data for this ticker over these dates".
    """
    pieces = []
    batches = [tickers[i:i + BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]
    for number, batch in enumerate(batches, start=1):
        print(f"{label}: batch {number} of {len(batches)} ({len(batch)} tickers)")
        pieces.append(download_with_retries(batch, start, end, f"{label} batch {number}"))
        if number < len(batches):
            time.sleep(PAUSE_BETWEEN_BATCHES)
    close = pd.concat(pieces, axis=1)
    close = close.reindex(columns=tickers)

    empty = [t for t in tickers if close[t].notna().sum() == 0]
    if empty:
        print(f"{label}: no data for {empty}; asking once more after a pause")
        time.sleep(FIRST_RETRY_PAUSE)
        try:
            again = download_close(empty, start, end)
        except Exception as error:
            print(f"  {label} second pass failed ({type(error).__name__}: {error})")
            again = pd.DataFrame(columns=empty)
        for ticker in empty:
            if ticker in again.columns and again[ticker].notna().any():
                close = close.reindex(close.index.union(again.index))
                close[ticker] = again[ticker]
    return close


def tidy(close):
    """Sorted, unique, timezone-free daily index named Date; rounded to 4 decimals."""
    close = close.copy()
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    close.index.name = "Date"
    close.columns.name = None
    close = close.sort_index()
    close = close.dropna(axis=0, how="all")
    assert close.index.is_unique, "duplicate dates in the download"
    return close.round(4)


def write_csv(frame, name):
    path = os.path.join(DATA_DIR, name)
    frame.to_csv(path, float_format="%.4f", date_format="%Y-%m-%d", lineterminator="\n")
    print(f"wrote {path}: {frame.shape[0]} rows by {frame.shape[1]} columns, "
          f"{os.path.getsize(path) / 1e6:.2f} MB")


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def compare_with_cache(fresh, cache_path):
    """Largest relative difference between a fresh download and a cached pickle.

    Returns a dict for the build report, or None when there is no cache.
    """
    if not cache_path or not os.path.exists(cache_path):
        return None
    cached = pd.read_pickle(cache_path)
    cached.index = pd.DatetimeIndex(cached.index).tz_localize(None).normalize()
    columns = [c for c in fresh.columns if c in cached.columns]
    dates = fresh.index.intersection(cached.index)
    a = fresh.loc[dates, columns]
    b = cached.loc[dates, columns].round(4)
    relative = ((a - b).abs() / b.abs()).max()
    only_one_side = int((a.isna() != b.isna()).sum().sum())
    worst = relative.sort_values(ascending=False).head(5)
    print(f"cross-check against {os.path.basename(cache_path)}: {len(columns)} columns, "
          f"{len(dates)} common dates, largest relative difference {relative.max():.2e}")
    return {
        "cache_file": os.path.basename(cache_path),
        "columns_compared": len(columns),
        "common_dates": int(len(dates)),
        "largest_relative_difference": float(relative.max()),
        "columns_differing_by_more_than_1e-3": int((relative > 1e-3).sum()),
        "values_present_on_one_side_only": only_one_side,
        "worst_columns": {k: float(v) for k, v in worst.items()},
    }


def check_against_week5(asx, week5_path):
    """Compare the shared ASX columns with week 5's snapshot.

    Yahoo's adjusted prices change with every dividend, so "CBA" must be the
    same series in week 4 as in week 5. On every date from 2015-12-31 to
    2025-12-31 where both files have a value, the two must agree to 1e-4
    (both files are rounded to four decimals).

    Returns a dict: passed (bool), largest_difference, values_compared,
    values_differing, and the worst column.
    """
    week5 = pd.read_csv(week5_path, index_col="Date", parse_dates=True)
    ours = asx.loc[WEEK5_START:WEEK5_END, list(WEEK5_COLUMNS)].rename(columns=WEEK5_COLUMNS)
    theirs = week5.loc[WEEK5_START:WEEK5_END, list(WEEK5_COLUMNS.values())]
    dates = ours.index.intersection(theirs.index)
    difference = (ours.loc[dates] - theirs.loc[dates]).abs()
    both = ours.loc[dates].notna() & theirs.loc[dates].notna()
    difference = difference.where(both)
    largest = float(np.nanmax(difference.to_numpy())) if both.any().any() else float("nan")
    by_column = difference.max()
    result = {
        "week5_file": week5_path,
        "passed": bool(largest <= WEEK5_TOLERANCE + 1e-12),
        "largest_difference": largest,
        "values_compared": int(both.sum().sum()),
        "values_differing": int((difference > WEEK5_TOLERANCE + 1e-12).sum().sum()),
        "largest_difference_by_column": {k: float(v) for k, v in by_column.items()},
        "dates_only_here": int(len(ours.index.difference(theirs.index))),
        "dates_only_in_week5": int(len(theirs.index.difference(ours.index))),
    }
    print(f"agreement with week 5: passed={result['passed']}, "
          f"largest difference {largest:.6f}, {result['values_compared']} values compared")
    return result


def describe(frame):
    """Shape, dates and missing-value counts for the build report."""
    first_valid = {c: str(frame[c].first_valid_index().date()) for c in frame.columns}
    gaps_after_start = {}
    for column in frame.columns:
        series = frame[column].loc[frame[column].first_valid_index():]
        if series.isna().any():
            gaps_after_start[column] = int(series.isna().sum())
    return {
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "first_date": str(frame.index[0].date()),
        "last_date": str(frame.index[-1].date()),
        "missing": {c: int(n) for c, n in frame.isna().sum().items() if n > 0},
        "late_starters": {c: d for c, d in first_valid.items()
                          if d != str(frame.index[0].date())},
        "gaps_after_first_price": gaps_after_start,
    }


# ---------------------------------------------------------------------------
# The six files
# ---------------------------------------------------------------------------

def build_asx(report, cache_path, week5_path):
    close = download_in_batches(ASX_TICKERS, ASX_START, ASX_END, "ASX")
    asx = tidy(close)[ASX_TICKERS]
    assert (asx.min() > 0).all(), "a non-positive ASX price"
    source = "fresh download"
    report["asx_cross_check"] = compare_with_cache(asx, cache_path)

    if week5_path and os.path.exists(week5_path):
        agreement = check_against_week5(asx, week5_path)
        if not agreement["passed"] and cache_path and os.path.exists(cache_path):
            print("fresh download disagrees with week 5; trying the cached download")
            report["asx_week5_check_fresh_download"] = agreement
            cached = tidy(pd.read_pickle(cache_path))
            cached = cached.loc[ASX_START:"2025-12-31", ASX_TICKERS]
            cached_agreement = check_against_week5(cached, week5_path)
            if cached_agreement["passed"]:
                asx, agreement, source = cached, cached_agreement, "cache"
            else:
                report["asx_week5_check"] = cached_agreement
                raise SystemExit("Neither the fresh ASX download nor the cache agrees "
                                 "with week 5's snapshot. Stop and report (see A8).")
        report["asx_week5_check"] = agreement
    else:
        print("week 5 snapshot not found: agreement check skipped")
        report["asx_week5_check"] = None

    write_csv(asx, "asx_prices.csv")
    report["asx_prices"] = describe(asx) | {"source": source}


def build_amd(report):
    raw_path = os.path.join(REPO_ROOT, "Lab", "AMD.csv")
    if not os.path.exists(raw_path):
        print("Lab/AMD.csv is no longer in the working tree (it was replaced by "
              "data/amd_prices.csv); keeping the committed data/amd_prices.csv. "
              "To rebuild it, restore Lab/AMD.csv from the Git history first.")
        return
    raw = pd.read_csv(raw_path)
    amd = pd.DataFrame({"Date": raw["Date"].str[:10], "AMD": raw["Close"].round(4)})
    amd = amd.set_index("Date").sort_index()
    assert amd.index.is_unique and amd["AMD"].notna().all() and (amd["AMD"] > 0).all()
    write_csv(amd, "amd_prices.csv")
    report["amd_prices"] = {"rows": int(len(amd)), "first_date": amd.index[0],
                            "last_date": amd.index[-1],
                            "source": "derived from Lab/AMD.csv"}


def build_constituents(report):
    assert len(NDX_CONSTITUENTS) == 101, "the December 2025 list has 101 tickers"
    assert len(set(NDX_CONSTITUENTS)) == 101, "duplicate ticker in the list"
    path = os.path.join(DATA_DIR, "ndx_constituents.csv")
    pd.DataFrame({"ticker": NDX_CONSTITUENTS}).to_csv(path, index=False, lineterminator="\n")
    print(f"wrote {path}: {len(NDX_CONSTITUENTS)} tickers")
    report["ndx_constituents"] = {"rows": len(NDX_CONSTITUENTS)}


def build_ndx(report, cache_path):
    close = download_in_batches(NDX_CONSTITUENTS, NDX_START, NDX_END, "Nasdaq-100")
    no_data = sorted(t for t in NDX_CONSTITUENTS if close[t].notna().sum() == 0)
    ndx = tidy(close).dropna(axis=1, how="all").sort_index(axis=1)
    source = "fresh download"
    if ndx.shape[1] == 0:
        if not (cache_path and os.path.exists(cache_path)):
            raise SystemExit("Nasdaq-100 download failed and there is no cache.")
        print("Nasdaq-100 download failed after the retries; using the cache")
        ndx = tidy(pd.read_pickle(cache_path)).dropna(axis=1, how="all").sort_index(axis=1)
        no_data = sorted(set(NDX_CONSTITUENTS) - set(ndx.columns))
        source = "cache"
    else:
        report["ndx_cross_check"] = compare_with_cache(ndx, cache_path)

    assert (ndx.min() > 0).all(), "a non-positive price"
    summary = describe(ndx)
    assert not summary["gaps_after_first_price"], (
        f"gap after the first price: {summary['gaps_after_first_price']}")
    complete = int(ndx.notna().all().sum())
    print(f"Nasdaq-100: {len(no_data)} tickers with no data {no_data}; "
          f"{ndx.shape[1]} columns; {complete} complete; "
          f"{ndx.shape[1] - complete} start late")
    write_csv(ndx, "ndx_prices.csv")
    report["ndx_prices"] = summary | {"source": source, "no_data": no_data,
                                      "complete_columns": complete}
    try:
        import yfinance as yf
        errors = getattr(yf.shared, "_ERRORS", {})
        report["ndx_prices"]["yahoo_messages"] = {t: str(errors[t]) for t in no_data
                                                  if t in errors}
    except Exception:
        pass
    return ndx.index


def build_benchmarks(report, cache_path, ndx_index):
    close = download_in_batches(BENCHMARK_TICKERS, NDX_START, NDX_END, "Benchmarks")
    bench = tidy(close)
    source = "fresh download"
    if bench.shape[1] < 3 or bench.notna().sum().min() == 0:
        if not (cache_path and os.path.exists(cache_path)):
            raise SystemExit("Benchmark download failed and there is no cache.")
        print("Benchmark download failed after the retries; using the cache")
        bench = tidy(pd.read_pickle(cache_path))
        source = "cache"
    else:
        report["benchmark_cross_check"] = compare_with_cache(bench, cache_path)
    bench = bench[BENCHMARK_TICKERS]
    assert (bench.min() > 0).all()
    write_csv(bench, "ndx_benchmarks.csv")
    report["ndx_benchmarks"] = describe(bench) | {
        "source": source,
        "same_dates_as_ndx_prices": bool(bench.index.equals(ndx_index)),
    }


def fetch_french_zip(file_name, cache_dir):
    """Bytes of one zip from the Ken French Data Library, and where they came from."""
    import requests

    url = FRENCH_BASE_URL + file_name
    pause = FIRST_RETRY_PAUSE
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
            response.raise_for_status()
            zipfile.ZipFile(io.BytesIO(response.content)).namelist()   # is it a zip?
            return response.content, "fresh download"
        except Exception as error:
            print(f"  {file_name}: attempt {attempt} of {MAX_ATTEMPTS} failed "
                  f"({type(error).__name__}: {error})")
            if attempt < MAX_ATTEMPTS:
                time.sleep(pause)
                pause *= 2
    cached = {"F-F_Research_Data_Factors_CSV.zip": "ff3.zip",
              "F-F_Momentum_Factor_CSV.zip": "ffmom.zip",
              "10_Portfolios_Prior_12_2_CSV.zip": "mom10.zip"}[file_name]
    path = os.path.join(cache_dir or "", cached)
    if cache_dir and os.path.exists(path):
        print(f"  using the cached copy {path}")
        with open(path, "rb") as handle:
            return handle.read(), "cache"
    raise SystemExit(f"Could not download {url} and there is no cached copy.")


def read_french_text(zip_bytes):
    archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
    return archive.read(archive.namelist()[0]).decode("latin-1")


def monthly_block(text, header_starts_with):
    """The first monthly table in a French library file.

    The files hold several tables one after another. The monthly table starts
    at the first line beginning with header_starts_with and runs while the
    first field is a six-digit YYYYMM key.
    """
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header_starts_with))
    rows = []
    for line in lines[start + 1:]:
        key = line.split(",")[0].strip()
        if len(key) == 6 and key.isdigit():
            rows.append(line)
        else:
            break
    table = pd.read_csv(io.StringIO(lines[start] + "\n" + "\n".join(rows)), index_col=0)
    table.columns = [c.strip() for c in table.columns]
    table.index = pd.to_datetime(table.index.astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)
    return table


def build_factors(report, cache_dir):
    texts, sources = {}, {}
    for key, file_name in FRENCH_FILES.items():
        content, sources[key] = fetch_french_zip(file_name, cache_dir)
        texts[key] = read_french_text(content)
        time.sleep(2)

    deciles_text = texts["deciles"]
    first_block = deciles_text.splitlines()
    title_line = next(line.strip() for line in first_block if "Returns" in line and "--" in line)
    assert title_line == "Value Weight Returns -- Monthly", title_line

    factors = monthly_block(texts["factors"], ",Mkt-RF")
    momentum = monthly_block(texts["momentum"], ",Mom")
    deciles = monthly_block(deciles_text, ",Lo PRIOR")

    combined = pd.concat(
        [factors["Mkt-RF"].rename("mkt_rf"), factors["RF"].rename("rf"),
         momentum["Mom"].rename("mom"), deciles["Lo PRIOR"].rename("losers"),
         deciles["Hi PRIOR"].rename("winners")],
        axis=1, join="inner")
    missing_code = (combined <= -99.99).any(axis=1)
    combined = combined[~missing_code].dropna() / 100
    combined.index.name = "Date"
    gaps = combined.index.to_period("M")
    assert all((later - earlier).n == 1 for earlier, later in zip(gaps[:-1], gaps[1:])), (
        "months are not consecutive")

    path = os.path.join(DATA_DIR, "ff_momentum_monthly.csv")
    combined.to_csv(path, float_format="%.4f", date_format="%Y-%m-%d", lineterminator="\n")
    print(f"wrote {path}: {len(combined)} months, "
          f"{combined.index[0].date()} to {combined.index[-1].date()}")

    def header(text):
        return [line.rstrip() for line in text.splitlines()[:12]
                if line.strip() and not line.startswith(",")]

    def copyright_line(text):
        found = [line.strip() for line in text.splitlines() if "Copyright" in line]
        return found[-1] if found else None

    report["ff_momentum_monthly"] = {
        "rows": int(len(combined)),
        "first_month": str(combined.index[0].date()),
        "last_month": str(combined.index[-1].date()),
        "rows_dropped_for_missing_codes": int(missing_code.sum()),
        "sources": sources,
        "urls": {k: FRENCH_BASE_URL + v for k, v in FRENCH_FILES.items()},
        "headers": {k: header(v) for k, v in texts.items()},
        "copyright_lines": {k: copyright_line(v) for k, v in texts.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="*", default=None,
                        choices=["asx", "amd", "constituents", "ndx", "factors"],
                        help="build only these parts (ndx includes the benchmarks)")
    parser.add_argument("--week5",
                        default=os.path.join(REPO_ROOT, "..", "FM_portfolio_optimisation",
                                             "data", "asx_prices.csv"),
                        help="week 5's asx_prices.csv, for the agreement check")
    parser.add_argument("--cache-asx", default=None,
                        help="pickle of an earlier ASX download (cross-check and fallback)")
    parser.add_argument("--cache-ndx", default=None,
                        help="pickle of an earlier Nasdaq-100 download")
    parser.add_argument("--cache-benchmarks", default=None,
                        help="pickle of an earlier benchmark download")
    parser.add_argument("--cache-french", default=None,
                        help="folder holding ff3.zip, ffmom.zip and mom10.zip")
    args = parser.parse_args()
    parts = args.only or ["asx", "amd", "constituents", "ndx", "factors"]

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    report_path = os.path.join(OUTPUT_DIR, "build_report.json")
    report = {}
    if os.path.exists(report_path):
        with open(report_path) as handle:
            report = json.load(handle)

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    try:
        import yfinance
        yfinance_version = yfinance.__version__
    except ImportError:
        yfinance_version = None

    if "constituents" in parts:
        build_constituents(report)
    if "amd" in parts:
        build_amd(report)
    if "factors" in parts:
        build_factors(report, args.cache_french)
        report["ff_momentum_monthly"]["built"] = stamp
    if "asx" in parts:
        build_asx(report, args.cache_asx, args.week5)
        report["asx_prices"]["built"] = stamp
        report["asx_prices"]["yfinance_version"] = yfinance_version
        time.sleep(PAUSE_BETWEEN_BATCHES)
    if "ndx" in parts:
        ndx_index = build_ndx(report, args.cache_ndx)
        time.sleep(PAUSE_BETWEEN_BATCHES)
        build_benchmarks(report, args.cache_benchmarks, ndx_index)
        report["ndx_prices"]["built"] = stamp
        report["ndx_benchmarks"]["built"] = stamp
        report["ndx_prices"]["yfinance_version"] = yfinance_version

    with open(report_path, "w") as handle:
        json.dump(report, handle, indent=2, default=str)
        handle.write("\n")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
