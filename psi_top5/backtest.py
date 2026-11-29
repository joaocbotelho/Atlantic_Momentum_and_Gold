"""Simulate the portfolio day by day, from the first January rebalance to the end date.

How the simulation works (the "rules of the game"):
  * We start with 1 euro at the close of the first trading day of the start year.
  * On each rebalance day (first trading day of January, at the close) we sell
    and buy so that each chosen stock weighs settings.stock_weight (17%) and
    gold weighs settings.gold_weight (15%).
  * Between rebalances nothing is traded: each position simply grows or
    shrinks with its own price, so the weights drift (buy and hold).
  * Transaction costs: on each rebalance we pay transaction_cost x turnover,
    where turnover = sum over all stocks and gold of |new weight - old weight|.
    Buying everything on day one is a turnover of 100%. The cost is taken from
    the portfolio at the trade, so it shows up in the next day's return.
  * If a stock we hold stops having prices during the year (a takeover, for
    example), we assume it was sold at its last price and the money waits as
    cash (0% return) until the next rebalance. These events are reported.

No look-ahead: the stocks for year t come from strategy.select_stocks, which
only sees prices up to 31 Dec of t-1, and every value on day d uses prices of
day d or earlier.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import constituents, strategy
from .config import DEFAULT_SETTINGS, Settings
from .data import MarketData

CASH = "CASH"
GOLD = "GOLD"


@dataclass
class BacktestResult:
    value: pd.Series            # portfolio value each day, 1.0 on the first day
    benchmark: pd.Series        # PSI rebased to 1.0 on the first day
    rebalances: pd.DataFrame    # one row per January trade: turnover, cost, stocks bought
    holdings: pd.DataFrame      # value of each position each day (columns: tickers, GOLD, CASH)
    events: pd.DataFrame        # stocks that stopped trading while held
    with_dividends: bool
    benchmark_label: str = "PSI index (price only)"

    @property
    def weights(self) -> pd.DataFrame:
        """Weight of each position each day (rows sum to 1)."""
        return self.holdings.div(self.holdings.sum(axis=1), axis=0)

    def yearly_returns(self) -> pd.DataFrame:
        """Return of the strategy and of the PSI in each calendar year
        (first and last year are partial)."""
        def by_year(s):
            ends = s.groupby(s.index.year).last()
            starts = pd.concat([pd.Series([s.iloc[0]], index=[ends.index[0]]), ends.iloc[:-1]])
            starts.index = ends.index
            return ends / starts - 1
        return pd.DataFrame({"strategy": by_year(self.value), "PSI": by_year(self.benchmark)})


def _price_table(md: MarketData, with_dividends: bool) -> pd.DataFrame:
    stocks = md.adj_close if with_dividends else md.close
    return stocks.assign(**{GOLD: md.gold})


EQUAL_WEIGHT_LABEL = "PSI members, equal weight, with dividends"
PRICE_INDEX_LABEL = "PSI index (price only)"
TOTAL_RETURN_LABEL = "PSI All-Share Gross Return"


def run_backtest(md: MarketData, settings: Settings = DEFAULT_SETTINGS,
                 with_dividends: bool = False) -> BacktestResult:
    """Run the strategy on the downloaded data.

    `with_dividends=True` (main case since 29 Nov 2026, decision D4): prices
    with dividends reinvested, what the investor actually earns. Benchmark:
    the PSI All-Share Gross Return index (md.benchmark_tr, ^BVLG). If it is
    not available, all PSI members in equal parts with dividends
    (equal_weight_psi), built from the same Yahoo data.
    `with_dividends=False`: prices without dividends, compared with the PSI
    price index (a like-for-like second view).
    The stock picks always come from prices without dividends, so both
    versions hold exactly the same stocks.
    """
    settings.validate()

    def choose(year, trade_day):
        picks = strategy.select_stocks(md.close, year, settings.n_stocks)
        target = pd.Series(settings.stock_weight, index=picks)
        target[GOLD] = settings.gold_weight
        return target

    holdings, rebalances, events = _simulate(md, settings, with_dividends, choose,
                                             settings.transaction_cost)
    value = holdings.sum(axis=1)
    value = value / value.iloc[0]
    bench, label = benchmark_series(md, settings, with_dividends)
    bench = bench.reindex(value.index)
    bench = bench / bench.iloc[0]
    return BacktestResult(
        value=value.rename("strategy"),
        benchmark=bench.rename("PSI"),
        rebalances=rebalances,
        holdings=holdings,
        events=events,
        with_dividends=with_dividends,
        benchmark_label=label,
    )


def benchmark_series(md: MarketData, settings: Settings = DEFAULT_SETTINGS,
                     with_dividends: bool = False) -> tuple:
    """(daily benchmark level, label). With dividends: the PSI All-Share
    Gross Return index if available, else all PSI members in equal parts with
    dividends. Without dividends: the PSI price index."""
    if with_dividends and md.benchmark_tr is not None:
        return md.benchmark_tr, f"{TOTAL_RETURN_LABEL} ({md.benchmark_tr_ticker})"
    if with_dividends:
        return equal_weight_psi(md, settings), EQUAL_WEIGHT_LABEL
    return md.benchmark, PRICE_INDEX_LABEL


def psi_members_tradable(md: MarketData, year: int, trade_day: pd.Timestamp) -> list:
    """PSI members of `year` (constituents.py) that have a price on the trade
    day, i.e. that an investor could actually buy that day."""
    return [t for t in constituents.members(year)
            if t in md.close.columns and not np.isnan(md.close.at[trade_day, t])]


def equal_weight_psi(md: MarketData, settings: Settings = DEFAULT_SETTINGS,
                     with_dividends: bool = True) -> pd.Series:
    """Benchmark for the with-dividends strategy: on the same January trade
    day, buy every PSI member that has a price, in equal parts, with
    dividends reinvested, and hold for the year. No gold and no transaction
    costs (an index pays none). Uses only prices up to each day, like the
    strategy, and the same delisting rule (sold at the last price, cash).
    Returns the daily value, 1.0 on the first day."""
    def choose(year, trade_day):
        members = psi_members_tradable(md, year, trade_day)
        if not members:
            raise RuntimeError(f"No PSI member has a price on {trade_day.date()}")
        return pd.Series(1.0 / len(members), index=members)

    holdings, _, _ = _simulate(md, settings, with_dividends, choose, cost_rate=0.0)
    value = holdings.sum(axis=1)
    return (value / value.iloc[0]).rename("PSI equal weight")


def _simulate(md: MarketData, settings: Settings, with_dividends: bool, choose, cost_rate: float):
    """The bookkeeping shared by the strategy and the equal-weight benchmark.
    `choose(year, trade_day)` returns the target weights (Series, sums to 1).
    Returns (holdings, rebalances table, events table)."""
    prices = _price_table(md, with_dividends)
    calendar = prices.index[prices.index <= pd.Timestamp(settings.end_date)]
    prices = prices.loc[calendar]

    years = strategy.rebalance_years(calendar, settings)
    trade_days = [strategy.rebalance_date(calendar, y) for y in years]
    period_ends = trade_days[1:] + [calendar[-1]]

    holdings_parts, rebalance_rows, event_rows = [], [], []
    position = pd.Series({CASH: 1.0})          # euros in each asset, start: 1 euro in cash

    for year, start, end in zip(years, trade_days, period_ends):
        # 1. value of what we hold at today's close (before trading)
        value_before = position.sum()
        old_w = position.drop(CASH, errors="ignore") / value_before

        # 2. target portfolio for this year
        target = choose(year, start)
        picks = [t for t in target.index if t != GOLD]
        if GOLD in target.index and np.isnan(prices.at[start, GOLD]):
            raise RuntimeError(f"No gold price on the trade date {start.date()}")

        # 3. trade and pay costs
        assets = target.index.union(old_w.index)
        turnover = (target.reindex(assets, fill_value=0.0) - old_w.reindex(assets, fill_value=0.0)).abs().sum()
        cost = cost_rate * turnover * value_before
        value_after = value_before - cost
        new_position = target * value_after              # euros in each asset after trading

        rebalance_rows.append({
            "year": year, "trade_date": start.date(), "turnover": turnover,
            "cost_pct_of_portfolio": cost / value_before,
            "value_before": value_before, "value_after": value_after,
            "stocks_bought": ", ".join(constituents.name(t) for t in picks),
        })

        # 4. let the positions drift with prices until the next trade day.
        #    The trade day itself is recorded with the positions BEFORE trading,
        #    so the cost shows up in the next day's return.
        window = prices.loc[start:end, list(target.index)]
        growth = window.ffill() / window.iloc[0]        # a delisted stock keeps its last price
        after = growth.iloc[1:].mul(new_position, axis=1)
        before = position.to_frame(start).T
        holdings_parts.append(pd.concat([before, after], sort=False))

        # 5. positions carried into the next trade day; a stock with no price
        #    left in the window is treated as sold at its last price (cash)
        position = after.iloc[-1].copy() if len(after) else new_position.copy()
        position[CASH] = 0.0
        for t in picks:
            last_real = window[t].last_valid_index()
            if last_real < window.index[-1]:
                position[CASH] += position.pop(t)
                event_rows.append({"year": year, "ticker": t, "name": constituents.name(t),
                                   "last_price_date": last_real.date(),
                                   "treated_as": "sold at last price, cash until next rebalance"})

    events = pd.DataFrame(event_rows, columns=["year", "ticker", "name", "last_price_date", "treated_as"])
    return _stitch(holdings_parts), pd.DataFrame(rebalance_rows).set_index("year"), events


def _stitch(parts: list) -> pd.DataFrame:
    """Join the yearly windows. A trade day is both the last row of one window
    (positions before trading) and the first row of the next (the same
    positions, with delisted stocks already moved to cash, so the same total).
    Keep the second one."""
    out = pd.concat(parts, sort=False).fillna(0.0)
    out = out[~out.index.duplicated(keep="last")]
    cols = sorted(c for c in out.columns if c not in (GOLD, CASH)) + [GOLD, CASH]
    return out[[c for c in cols if c in out.columns]]
