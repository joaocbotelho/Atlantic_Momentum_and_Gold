"""Download and check all the data the backtest needs.

Sources (all downloaded fresh every run, no data files are stored):
  * Stock prices, gold and the PSI index: Yahoo Finance through `yfinance`,
    daily. We keep two prices per stock:
      - "close": adjusted for stock splits only (no dividends). Used to pick
        the stocks and for the price-only comparison with the PSI price index.
      - "adj_close": also adjusted for dividends (as if dividends were
        reinvested). Used for the main comparison, against a total return
        index (D4, changed 29 Nov 2026).
  * Total return benchmark: PSI All-Share GR (^BVLG on Yahoo). Optional: if
    Yahoo has no full history for it, the with-dividends backtest falls back
    to the PSI members in equal parts with dividends (backtest.equal_weight_psi)
    and says so in `MarketData.notes`.
  * Risk-free rate: 3-month Euribor from the ECB data API (backup: FRED).

Calendar: we use the trading days of Euronext Lisbon, i.e. the days on
which most PSI stocks have a price (so a day missing in the PSI index series
shows up in the quality report instead of silently disappearing). On a Lisbon trading day without a price (e.g. a German holiday
for gold, or a missing day on Yahoo) we repeat the last known price. We never
fill with a future price and never fill beyond a series' last real price, so a
stock that leaves the stock exchange shows up as missing from that day on.
"""

import logging
import time
from dataclasses import dataclass, field, replace
from io import StringIO

import numpy as np
import pandas as pd

from . import constituents
from .config import (
    DEFAULT_SETTINGS,
    BENCHMARK_FALLBACKS,
    ECB_EURIBOR_3M_URL,
    FRED_EURO_3M_URL,
    MAX_DAILY_MOVE,
    Settings,
)


# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------

@dataclass
class MarketData:
    """Everything the backtest reads, already on the Lisbon calendar."""
    close: pd.DataFrame        # stocks, price only (no dividends)
    adj_close: pd.DataFrame    # stocks, dividends reinvested
    gold: pd.Series            # gold ETC price in EUR
    benchmark: pd.Series       # PSI price index
    rf_monthly: pd.Series      # risk-free return per month (0.001 = 0.1%)
    rf_source: str             # which source answered (ECB or FRED)
    benchmark_ticker: str = "" # Yahoo ticker actually used for the PSI
    benchmark_tr: pd.Series = None   # total return index (None if not available)
    benchmark_tr_ticker: str = ""
    notes: list = field(default_factory=list)
    raw_close: pd.DataFrame = field(repr=False, default=None)  # stocks before alignment
    raw_other: pd.DataFrame = field(repr=False, default=None)  # gold and PSI before alignment


# ---------------------------------------------------------------------------
# Yahoo Finance
# ---------------------------------------------------------------------------

def _end_exclusive(end_date: str) -> str:
    """yfinance excludes the `end` day, so we ask for one day more."""
    return (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def _field(raw: pd.DataFrame, name: str, tickers: list) -> pd.DataFrame:
    """Take one price field (e.g. 'Close') out of a yfinance download.

    Always returns one column per requested ticker, in the requested order;
    a ticker Yahoo did not return becomes a column full of NaN.
    """
    if raw is None or raw.empty:
        out = pd.DataFrame(index=pd.DatetimeIndex([]), columns=tickers, dtype=float)
    elif isinstance(raw.columns, pd.MultiIndex):
        out = raw[name] if name in raw.columns.get_level_values(0) else pd.DataFrame(index=raw.index)
        out = out.reindex(columns=tickers)
    else:  # single ticker without a ticker level
        out = pd.DataFrame({tickers[0]: raw[name]}) if name in raw.columns else pd.DataFrame(index=raw.index)
        out = out.reindex(columns=tickers)
    out.index = pd.to_datetime(out.index)
    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out.index = out.index.normalize()
    out.index.name = "Date"
    return out.astype(float).sort_index()


def download_prices(tickers: list, start: str, end_date: str) -> tuple:
    """Daily prices from Yahoo. Returns (close, adj_close) DataFrames.

    `end_date` is included. Tickers without data come back as NaN columns
    (Yahoo prints "possibly delisted" for them; that message is expected).
    """
    import yfinance as yf  # imported here so the tests run without internet

    # yfinance prints an ERROR line for every ticker it cannot find. Those
    # companies are expected (delisted) and are reported by coverage_by_year,
    # so we keep the output readable by hiding yfinance's own messages.
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)

    def fetch(names):
        raw = yf.download(
            names,
            start=start,
            end=_end_exclusive(end_date),
            auto_adjust=False,   # keep both 'Close' and 'Adj Close'
            actions=False,
            progress=False,
            threads=True,
            group_by="column",
        )
        return _field(raw, "Close", names), _field(raw, "Adj Close", names)

    close, adj = fetch(tickers)
    # Yahoo sometimes drops a ticker when it gets many requests at once.
    # Ask once more, a few seconds later, for every ticker that came back empty.
    empty = [t for t in tickers if close[t].isna().all()]
    if empty:
        time.sleep(3)
        close2, adj2 = fetch(empty)
        close = close.combine_first(close2)[tickers]
        adj = adj.combine_first(adj2)[tickers]
    return close, adj


# ---------------------------------------------------------------------------
# Calendar and alignment
# ---------------------------------------------------------------------------

def align_to_calendar(prices, calendar: pd.DatetimeIndex):
    """Put prices on the Lisbon calendar without looking into the future.

    For each series: repeat the last known price on days without a price,
    but only between its first and last real price. Outside that range the
    value stays NaN (not listed yet, or no longer listed).
    Works for a DataFrame or a Series.
    """
    if isinstance(prices, pd.Series):
        return align_to_calendar(prices.to_frame(), calendar).iloc[:, 0]

    union = prices.index.union(calendar)
    filled = prices.reindex(union).ffill()
    out = filled.reindex(calendar)
    for col in prices.columns:
        valid = prices[col].dropna()
        if valid.empty:
            out[col] = np.nan
            continue
        outside = (out.index < valid.index[0]) | (out.index > valid.index[-1])
        out.loc[outside, col] = np.nan
    return out


def lisbon_calendar(stock_close: pd.DataFrame, min_share: float = 0.5) -> pd.DatetimeIndex:
    """Trading days of Euronext Lisbon, read from the stock prices.

    A day counts if at least `min_share` of the stocks listed on that day
    (between their first and last price) have a price. This ignores stray
    rows that Yahoo sometimes adds on holidays for a single stock.
    """
    have = stock_close.notna()
    first = stock_close.apply(lambda c: c.first_valid_index())
    last = stock_close.apply(lambda c: c.last_valid_index())
    listed = pd.DataFrame(
        {t: (stock_close.index >= first[t]) & (stock_close.index <= last[t])
         if first[t] is not None else False for t in stock_close.columns},
        index=stock_close.index,
    )
    n_listed = listed.sum(axis=1)
    keep = (n_listed > 0) & (have.sum(axis=1) >= min_share * n_listed)
    return pd.DatetimeIndex(stock_close.index[keep], name="Date")


def first_trading_day(calendar: pd.DatetimeIndex, year: int) -> pd.Timestamp:
    days = calendar[calendar.year == year]
    if len(days) == 0:
        raise ValueError(f"No trading days in {year} inside the data")
    return days[0]


def last_trading_day(calendar: pd.DatetimeIndex, year: int) -> pd.Timestamp:
    days = calendar[calendar.year == year]
    if len(days) == 0:
        raise ValueError(f"No trading days in {year} inside the data")
    return days[-1]


# ---------------------------------------------------------------------------
# Risk-free rate
# ---------------------------------------------------------------------------

def parse_rate_csv(text: str) -> pd.Series:
    """Read a monthly interest-rate CSV (ECB or FRED format).

    Returns the rate in % per year, indexed by the last day of each month.
    ECB files have columns TIME_PERIOD ('2016-01') and OBS_VALUE.
    FRED files have a date column ('2016-01-01') and one value column.
    """
    df = pd.read_csv(StringIO(text))
    if {"TIME_PERIOD", "OBS_VALUE"}.issubset(df.columns):
        dates, values = df["TIME_PERIOD"], df["OBS_VALUE"]
    else:
        date_col = df.columns[0]
        value_col = df.columns[-1]
        dates, values = df[date_col], df[value_col]
    s = pd.Series(
        pd.to_numeric(values, errors="coerce").to_numpy(),
        index=pd.DatetimeIndex(pd.to_datetime(dates.astype(str)))
        .to_period("M").to_timestamp(how="end").normalize(),
        name="rate_pct",
    )
    s.index.name = "month"
    s = s.dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    if s.empty:
        raise ValueError("The rate file has no numeric values")
    return s


def load_risk_free(start: str, end_date: str) -> tuple:
    """Monthly risk-free return as a decimal (Euribor % / 100 / 12).

    Returns (series indexed by month end, source name). Tries the ECB first,
    then FRED. Stops with a clear message if neither answers.
    """
    import requests

    errors = []
    for source, url in (("ECB, 3-month Euribor", ECB_EURIBOR_3M_URL),
                        ("FRED, OECD euro area 3-month rate", FRED_EURO_3M_URL)):
        try:
            resp = requests.get(url, timeout=30, headers={"Accept": "text/csv"})
            resp.raise_for_status()
            rate_pct = parse_rate_csv(resp.text)
            rate_pct = rate_pct[(rate_pct.index >= pd.Timestamp(start))
                                & (rate_pct.index <= pd.Timestamp(end_date) + pd.offsets.MonthEnd(0))]
            if rate_pct.empty:
                raise ValueError("no observations in the backtest period")
            return rate_pct / 100.0 / 12.0, source
        except Exception as exc:  # network error, format change, empty file
            errors.append(f"{source}: {exc}")
    raise RuntimeError(
        "Could not download the risk-free rate from any source:\n  "
        + "\n  ".join(errors)
    )


# ---------------------------------------------------------------------------
# Data checks
# ---------------------------------------------------------------------------

def quality_report(raw_prices: pd.DataFrame, calendar: pd.DatetimeIndex,
                   end_date: str) -> pd.DataFrame:
    """One row per ticker with what a careful analyst would check by eye.

    Columns: first and last price date, number of prices, Lisbon trading
    days without a price (between first and last date), zero or negative
    prices, the largest daily move, number of moves above MAX_DAILY_MOVE,
    and a status: 'no data', 'ok' or 'check' (with the reason).
    """
    rows = []
    end = pd.Timestamp(end_date)
    last_calendar_day = calendar[calendar <= end][-1] if len(calendar) else end
    for t in raw_prices.columns:
        s = raw_prices[t].dropna()
        if s.empty:
            rows.append({"ticker": t, "name": constituents.name(t), "status": "no data"})
            continue
        inside = calendar[(calendar >= s.index[0]) & (calendar <= s.index[-1])]
        missing_days = int((~inside.isin(s.index)).sum())
        moves = s.pct_change().dropna()
        big = moves[moves.abs() > MAX_DAILY_MOVE]
        reasons = []
        if (s <= 0).any():
            reasons.append("zero or negative price")
        if len(big):
            reasons.append(f"{len(big)} daily move(s) above {MAX_DAILY_MOVE:.0%}")
        if len(inside) and missing_days / len(inside) > 0.02:
            reasons.append(f"{missing_days} Lisbon days without price")
        if s.index[-1] < last_calendar_day:
            reasons.append(f"prices stop on {s.index[-1].date()}")
        rows.append({
            "ticker": t,
            "name": constituents.name(t),
            "first_date": s.index[0].date(),
            "last_date": s.index[-1].date(),
            "n_prices": len(s),
            "missing_lisbon_days": missing_days,
            "nonpositive_prices": int((s <= 0).sum()),
            "largest_daily_move": float(moves.abs().max()) if len(moves) else np.nan,
            "largest_move_date": moves.abs().idxmax().date() if len(moves) else None,
            "status": "ok" if not reasons else "check: " + "; ".join(reasons),
        })
    out = pd.DataFrame(rows).set_index("ticker")
    for col in ("n_prices", "missing_lisbon_days", "nonpositive_prices"):
        if col in out:
            out[col] = out[col].astype("Int64")
    return out


def coverage_by_year(close: pd.DataFrame, settings: Settings = DEFAULT_SETTINGS) -> pd.DataFrame:
    """For every year and every PSI member: can it be ranked, and is it
    still listed at the end of the holding year?

    `close` must already be on the Lisbon calendar (see align_to_calendar).
    Eligibility comes from strategy.momentum_ranking, so this table always
    agrees with the stocks the strategy can pick: a member needs a price on
    the last trading day of t-2 AND of t-1.
    """
    from . import strategy  # local import: strategy is the single source of the rule

    calendar = close.index
    end = pd.Timestamp(settings.end_date)
    last_year = min(end.year, max(constituents.CONSTITUENTS))
    frames = []
    for year in range(settings.start_year, last_year + 1):
        ranking = strategy.momentum_ranking(close, year)
        hold_end = min(last_trading_day(calendar, year), calendar[calendar <= end][-1])
        ranking["year"] = year
        ranking["price_at_end_of_year"] = [
            bool(t in close.columns and not np.isnan(close[t].get(hold_end, np.nan)))
            for t in ranking["ticker"]
        ]
        frames.append(ranking[["year", "ticker", "name", "status", "signal_return",
                               "price_at_end_of_year"]])
    return pd.concat(frames, ignore_index=True)


def coverage_summary(coverage: pd.DataFrame) -> pd.DataFrame:
    """One line per year: members, how many can be ranked, who is out."""
    out = []
    for year, g in coverage.groupby("year"):
        left_out = g[g["status"] != "eligible"]
        out.append({
            "year": year,
            "psi_members": len(g),
            "eligible": int((g["status"] == "eligible").sum()),
            "left_out": ", ".join(f"{r.name} ({r.status})" for r in left_out.itertuples()) or "none",
        })
    return pd.DataFrame(out).set_index("year")


# ---------------------------------------------------------------------------
# Everything together
# ---------------------------------------------------------------------------

def build_market_data(stock_close: pd.DataFrame, stock_adj: pd.DataFrame,
                      gold: pd.Series, benchmark: pd.Series,
                      rf_monthly: pd.Series, rf_source: str,
                      settings: Settings = DEFAULT_SETTINGS,
                      benchmark_tr: pd.Series = None) -> MarketData:
    """Align raw downloads on the Lisbon calendar. Kept separate from the
    download so the tests can feed it made-up data.

    Gold and the PSI index are filled forward on Lisbon days without a price
    (e.g. German holidays for gold). The benchmark must have a price from the
    first day of the calendar to the last."""
    end = pd.Timestamp(settings.end_date)
    if benchmark.dropna().empty:
        raise RuntimeError(
            f"No data for the benchmark {settings.benchmark_ticker}. Check the "
            "ticker on finance.yahoo.com."
        )
    calendar = lisbon_calendar(stock_close)
    calendar = calendar[(calendar >= pd.Timestamp(settings.data_start)) & (calendar <= end)]
    # Fail early if the benchmark does not reach back to the year the first
    # momentum signal needs (e.g. Dec 2014 for a 2016 start).
    last_trading_day(calendar, settings.start_year - 2)

    gold_aligned = align_to_calendar(gold.dropna(), calendar)
    if gold_aligned.isna().all():
        raise RuntimeError(f"No data for the gold ticker {settings.gold_ticker}.")
    bench_aligned = align_to_calendar(benchmark.dropna(), calendar)
    if bench_aligned.isna().any():
        gaps = bench_aligned[bench_aligned.isna()].index
        raise RuntimeError(
            f"The benchmark {settings.benchmark_ticker} has no price on "
            f"{len(gaps)} Lisbon trading days (first {gaps[0].date()}, last "
            f"{gaps[-1].date()}); it must cover {calendar[0].date()} to "
            f"{calendar[-1].date()}."
        )

    tr_aligned, notes = _align_total_return(benchmark_tr, calendar, settings)
    raw_other = {settings.gold_ticker: gold, settings.benchmark_ticker: benchmark}
    if benchmark_tr is not None:
        raw_other[settings.benchmark_tr_ticker] = benchmark_tr

    return MarketData(
        close=align_to_calendar(stock_close, calendar),
        adj_close=align_to_calendar(stock_adj, calendar),
        gold=gold_aligned.rename("gold"),
        benchmark=bench_aligned.rename("PSI"),
        rf_monthly=rf_monthly.rename("rf"),
        rf_source=rf_source,
        raw_close=stock_close,
        raw_other=pd.concat(raw_other, axis=1, sort=True),
        benchmark_ticker=settings.benchmark_ticker,
        benchmark_tr=tr_aligned,
        benchmark_tr_ticker=settings.benchmark_tr_ticker if tr_aligned is not None else "",
        notes=notes,
    )


def _align_total_return(benchmark_tr, calendar: pd.DatetimeIndex, settings: Settings):
    """The total return index must have a price on every Lisbon day from the
    first rebalance to the end date (the momentum signal does not use it, so
    earlier years are not needed). Otherwise it is dropped, with a note."""
    if benchmark_tr is None or benchmark_tr.dropna().empty:
        return None, [f"No data for the total return index {settings.benchmark_tr_ticker}: "
                      "the with-dividends strategy is compared with the PSI members in equal parts, with dividends."]
    aligned = align_to_calendar(benchmark_tr.dropna(), calendar).rename("PSI total return")
    period = aligned.loc[first_trading_day(calendar, settings.start_year):]
    if period.isna().any():
        first = benchmark_tr.dropna().index[0].date()
        return None, [f"The total return index {settings.benchmark_tr_ticker} only starts on {first} "
                      f"or has gaps after the first rebalance: the with-dividends strategy is "
                      "compared with the PSI members in equal parts, with dividends."]
    return aligned, []


def load_market_data(settings: Settings = DEFAULT_SETTINGS) -> MarketData:
    """Download everything from the internet and return it aligned."""
    settings.validate()
    years = [y for y in constituents.CONSTITUENTS
             if settings.start_year <= y <= pd.Timestamp(settings.end_date).year]
    stock_tickers = sorted({t for y in years for t in constituents.members(y)})

    stock_close, stock_adj = download_prices(stock_tickers, settings.data_start, settings.end_date)
    gold_close, _ = download_prices([settings.gold_ticker], settings.data_start, settings.end_date)
    benchmark, used = download_benchmark(settings)
    settings = replace(settings, benchmark_ticker=used)
    tr_close, _ = download_prices([settings.benchmark_tr_ticker], settings.data_start, settings.end_date)
    rf_monthly, rf_source = load_risk_free(settings.data_start, settings.end_date)

    return build_market_data(
        stock_close, stock_adj,
        gold=gold_close[settings.gold_ticker],
        benchmark=benchmark,
        rf_monthly=rf_monthly, rf_source=rf_source, settings=settings,
        benchmark_tr=tr_close[settings.benchmark_tr_ticker],
    )


def download_benchmark(settings: Settings = DEFAULT_SETTINGS) -> tuple:
    """Download the PSI index. Tries `settings.benchmark_ticker` first, then
    the tickers in BENCHMARK_FALLBACKS. Returns (price series, ticker used)."""
    tried = []
    for ticker in dict.fromkeys((settings.benchmark_ticker, *BENCHMARK_FALLBACKS)):
        close, _ = download_prices([ticker], settings.data_start, settings.end_date)
        series = close[ticker].dropna()
        tried.append(ticker)
        if not series.empty:
            return series, ticker
    raise RuntimeError(
        f"No data for the PSI index under any of these Yahoo tickers: {tried}. "
        "Search 'PSI' on finance.yahoo.com and put the right ticker in "
        "config.py (benchmark_ticker)."
    )
