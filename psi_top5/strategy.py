"""The momentum rule: which 5 stocks do we buy each January?

For year t:
  1. candidates = PSI members at the start of year t (constituents.py);
  2. signal = price return over calendar year t-1, i.e.
         close on the last trading day of t-1 / close on the last trading day of t-2 - 1
     (prices without dividends, decision D4);
  3. a candidate needs a price on both of those days, otherwise it cannot be ranked;
  4. rank from highest to lowest return (ties: alphabetical ticker) and keep the top n.

No look-ahead: `momentum_ranking` cuts the price table at 31 December of t-1
before doing anything, so it physically cannot see January of year t or later.
The purchase happens at the close of the first trading day of t (backtest.py).
"""

import numpy as np
import pandas as pd

from . import constituents
from .config import DEFAULT_SETTINGS, Settings


class NotEnoughCandidates(ValueError):
    """Raised when fewer stocks can be ranked than we want to buy."""


def momentum_ranking(close: pd.DataFrame, year: int) -> pd.DataFrame:
    """Rank the PSI members of `year` by their return in year-1.

    `close`: daily prices without dividends, one column per ticker, on the
    Lisbon calendar (data.MarketData.close). Prices after 31 Dec of year-1
    are ignored.

    Returns one row per PSI member with: name, status ('eligible',
    'no data on Yahoo' or 'history too short'), price on each signal date,
    signal_return and rank (1 = best; NaN if not eligible).
    """
    history = close.loc[:f"{year - 1}-12-31"]          # nothing from year t onwards
    in_prev = history.index[history.index.year == year - 1]
    in_prev2 = history.index[history.index.year == year - 2]
    if len(in_prev) == 0 or len(in_prev2) == 0:
        raise ValueError(f"Prices for {year - 2} and {year - 1} are needed to rank {year}")
    start_day, end_day = in_prev2[-1], in_prev[-1]

    rows = []
    for t in constituents.members(year):
        col = history[t] if t in history.columns else pd.Series(dtype=float)
        p0 = col.get(start_day, np.nan)
        p1 = col.get(end_day, np.nan)
        if not col.notna().any():
            status = "no data on Yahoo"
        elif np.isnan(p0) or np.isnan(p1):
            status = "history too short"
        else:
            status = "eligible"
        rows.append({
            "ticker": t,
            "name": constituents.name(t),
            "status": status,
            "signal_start": start_day.date(),
            "price_start": p0,
            "signal_end": end_day.date(),
            "price_end": p1,
            "signal_return": p1 / p0 - 1 if status == "eligible" else np.nan,
        })
    table = pd.DataFrame(rows)
    eligible = table[table["status"] == "eligible"].sort_values(
        ["signal_return", "ticker"], ascending=[False, True]
    )
    table["rank"] = np.nan
    table.loc[eligible.index, "rank"] = np.arange(1, len(eligible) + 1)
    return table.sort_values(["rank", "ticker"], na_position="last").reset_index(drop=True)


def select_stocks(close: pd.DataFrame, year: int, n_stocks: int) -> list:
    """The `n_stocks` tickers we buy in January of `year`, best first.

    We trade at the close of the first trading day of `year`, so a stock must
    also have a price that day (a company delisted between 31 Dec and the
    trade date cannot be bought; the next one in the ranking takes its place).
    Using that price is not look-ahead: it is the price we trade at.
    """
    ranking = momentum_ranking(close, year)
    trade_day = rebalance_date(close.index, year)
    chosen = []
    for t in ranking.loc[ranking["rank"].notna(), "ticker"]:
        if not np.isnan(close.at[trade_day, t]):
            chosen.append(t)
        if len(chosen) == n_stocks:
            return chosen
    raise NotEnoughCandidates(
        f"Only {len(chosen)} PSI members can be ranked and traded in {year}, "
        f"but the rule buys {n_stocks}."
    )


def rebalance_years(calendar: pd.DatetimeIndex, settings: Settings = DEFAULT_SETTINGS) -> list:
    """Years with a January rebalance inside the backtest period."""
    end = pd.Timestamp(settings.end_date)
    years = sorted(set(calendar[calendar <= end].year))
    return [y for y in years if y >= settings.start_year]


def rebalance_date(calendar: pd.DatetimeIndex, year: int) -> pd.Timestamp:
    """First trading day of `year`: the day we trade, at the close."""
    days = calendar[calendar.year == year]
    if len(days) == 0:
        raise ValueError(f"No trading days in {year}")
    return days[0]


def selection_table(close: pd.DataFrame, settings: Settings = DEFAULT_SETTINGS) -> pd.DataFrame:
    """Every pick of the backtest: one row per (year, stock bought)."""
    rows = []
    for year in rebalance_years(close.index, settings):
        ranking = momentum_ranking(close, year)
        tickers = select_stocks(close, year, settings.n_stocks)
        trade_day = rebalance_date(close.index, year)
        picked = ranking.set_index("ticker").loc[tickers]
        for position, (t, r) in enumerate(picked.iterrows(), start=1):
            rows.append({
                "year": year,
                "trade_date": trade_day.date(),
                "position": position,
                "rank": int(r["rank"]),
                "ticker": t,
                "name": r["name"],
                "return_previous_year": r["signal_return"],
                "candidates_ranked": int(ranking["rank"].notna().sum()),
                "psi_members": len(ranking),
            })
    return pd.DataFrame(rows)


def picks_by_year(selection: pd.DataFrame) -> pd.DataFrame:
    """Compact view: one row per year, one column per stock bought (1 = best)."""
    return (selection.pivot(index="year", columns="position", values="name")
            .rename(columns=lambda p: f"#{p}"))
