"""What would have happened to one client's money (used by the app).

The strategy rule is the one of backtest.py and does not change: each January
the 5 PSI stocks with the best price return of the previous year, 17% each,
and 15% gold, rebalanced on the first trading day of January, 0.20% cost on
every euro traded. What the client chooses:

  * the amount invested at the start (e.g. 10,000 euros);
  * the entry date (any day from the first rebalance of 2016). Entering in
    the middle of a year, the client buys the 5 stocks picked that January
    (known since then, so no look-ahead), at the target weights;
  * a monthly top-up, invested on the first trading day of each month after
    the entry month. Each top-up is split by the TARGET weights (of 100
    euros, 17 go to each stock and 15 to gold), not by the current weights,
    and pays the same transaction cost. In January the whole portfolio goes
    back to the target weights.

The benchmarks receive the same euros on the same days (no costs, as an
index pays none), so the comparison is fair.

Two kinds of return are reported:
  * time-weighted (the fund's "unit value", NAV): what 1 euro invested at
    entry became, without the effect of the top-ups. All performance
    measures (Sharpe, alpha, etc.) use it, as fund reports do;
  * money-weighted (internal rate of return, IRR): the annual return on the
    client's own cash flows, top-ups included.

Bookkeeping, as in backtest.py: every trade happens at the close; the value
recorded on a trade day is the value before trading (top-up already
received as cash), so costs show up in the next day's value. A stock that
stops trading is valued at its last price, i.e. it is cash.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import backtest, metrics, strategy
from .backtest import CASH, GOLD
from .config import DEFAULT_SETTINGS, Settings
from .data import MarketData


@dataclass
class InvestorResult:
    value: pd.Series            # euros in the strategy each day
    nav: pd.Series              # time-weighted value of 1 euro invested at entry
    invested: pd.Series         # euros put in so far (initial + top-ups)
    flows: pd.Series            # euros put in on each day (non-zero on entry and top-up days)
    bench_value: pd.Series      # euros in the benchmark with the same flows
    bench_nav: pd.Series        # benchmark rebased to 1 at entry
    bench_label: str
    holdings: pd.DataFrame      # euros in each position each day
    picks: pd.DataFrame         # stocks held each year
    with_dividends: bool
    deposit_value: pd.Series = None   # euros in a bank deposit with the same flows
    deposit_nav: pd.Series = None     # deposit rebased to 1 at entry
    picks_tickers: dict = None        # year -> list of tickers held that year
    rebalance_days: dict = None       # year -> day the portfolio was rebuilt (or entry day)


def first_day_on_or_after(calendar: pd.DatetimeIndex, day) -> pd.Timestamp:
    later = calendar[calendar >= pd.Timestamp(day)]
    if len(later) == 0:
        raise ValueError(f"No trading day on or after {pd.Timestamp(day).date()}")
    return later[0]


def contribution_days(calendar: pd.DatetimeIndex, entry: pd.Timestamp) -> list:
    """First trading day of each month after the entry month."""
    cal = calendar[calendar > entry]
    months = cal.to_period("M")
    firsts = cal[~months.duplicated()]
    return [d for d in firsts if d.to_period("M") != entry.to_period("M")]


def simulate_investor(md: MarketData, settings: Settings = DEFAULT_SETTINGS,
                      entry_date="2016-01-01", initial: float = 10_000.0,
                      monthly: float = 0.0, with_dividends: bool = True,
                      end_date=None) -> InvestorResult:
    """`end_date` (optional) stops the simulation earlier than settings.end_date,
    as if that day were "today". It never goes past settings.end_date."""
    settings.validate()
    if initial <= 0 or monthly < 0:
        raise ValueError("The initial amount must be positive and the monthly top-up not negative")

    prices = backtest._price_table(md, with_dividends)
    last_day = pd.Timestamp(settings.end_date)
    if end_date is not None:
        last_day = min(last_day, pd.Timestamp(end_date))
    calendar = prices.index[prices.index <= last_day]
    prices = prices.loc[calendar]
    first_rebalance = strategy.rebalance_date(calendar, settings.start_year)
    entry = first_day_on_or_after(calendar, max(pd.Timestamp(entry_date), first_rebalance))

    rebal_days = {strategy.rebalance_date(calendar, y): y
                  for y in strategy.rebalance_years(calendar, settings)}
    top_up_days = set(contribution_days(calendar, entry)) if monthly > 0 else set()

    assets = list(prices.columns)
    col = {a: i for i, a in enumerate(assets)}
    raw = prices.to_numpy(dtype=float)                          # price, NaN if no trade that day
    last = np.nan_to_num(prices.ffill().to_numpy(dtype=float))  # a stock that stopped trading keeps its last price
    cost_rate = settings.transaction_cost

    def target_for(year):
        picks = strategy.select_stocks(md.close, year, settings.n_stocks)
        w = np.zeros(len(assets))
        w[[col[t] for t in picks]] = settings.stock_weight
        w[col[GOLD]] = settings.gold_weight
        return picks, w

    picks, w = target_for(entry.year)
    picks_rows = {entry.year: picks}
    rebuilt_on = {entry.year: entry}

    units = np.zeros(len(assets))      # number of "shares" of each asset
    cash = 0.0
    fund_units = 0.0                   # for the time-weighted unit value
    days = calendar[calendar >= entry]
    first = calendar.get_loc(entry)
    out_value, out_nav, out_cash, out_flow = [], [], [], []
    out_pos = np.zeros((len(days), len(assets)))

    for k, day in enumerate(days):
        i = first + k
        pos = units * last[i]
        value_before_flow = float(pos.sum()) + cash
        nav_today = value_before_flow / fund_units if fund_units > 0 else 1.0

        flow = initial if day == entry else (monthly if day in top_up_days else 0.0)
        if flow:
            fund_units += flow / nav_today
            cash += flow
        value = value_before_flow + flow

        # record the day (before trading: costs show the next day)
        out_value.append(value)
        out_nav.append(value / fund_units)
        out_cash.append(cash)
        out_flow.append(flow)
        out_pos[k] = pos

        # trades at the close
        today = raw[i]
        if day == entry or day in rebal_days:
            if day in rebal_days and day != entry:
                picks, w = target_for(rebal_days[day])
                picks_rows[rebal_days[day]] = picks
                rebuilt_on[rebal_days[day]] = day
            old_w = np.nan_to_num(units * today) / value   # a delisted stock is already cash
            turnover = float(np.abs(w - old_w).sum())
            after = value * (1 - cost_rate * turnover)
            buy = (w > 0) & ~np.isnan(today)
            units = np.where(buy, w * after / np.where(buy, today, 1.0), 0.0)
            cash = after - float(w[buy].sum()) * after
        elif flow:
            net = flow * (1 - cost_rate)
            buy = (w > 0) & ~np.isnan(today)
            units = units + np.where(buy, w * net / np.where(buy, today, 1.0), 0.0)
            cash = cash - flow + net - float(w[buy].sum()) * net   # an untradable share stays as cash

    value = pd.Series(out_value, index=days, name="strategy")
    nav = pd.Series(out_nav, index=days, name="strategy")
    holdings = pd.DataFrame(out_pos, index=days, columns=assets)
    holdings = holdings.loc[:, (holdings != 0).any()]
    holdings[CASH] = out_cash
    flow_s = pd.Series(out_flow, index=days, name="flow")

    bench, label = backtest.benchmark_series(md, settings, with_dividends)
    bench = bench.reindex(value.index)
    bench_units = (flow_s / bench).cumsum()
    dep_index = deposit_index(md.rf_monthly, value.index)
    dep_value = (flow_s / dep_index).cumsum() * dep_index
    picks_df = pd.DataFrame({"year": list(picks_rows),
                             "stocks": [", ".join(backtest.constituents.name(t) for t in v)
                                        for v in picks_rows.values()]}).set_index("year")
    return InvestorResult(
        value=value, nav=nav / nav.iloc[0], invested=flow_s.cumsum().rename("invested"),
        flows=flow_s, bench_value=(bench_units * bench).rename("benchmark"),
        bench_nav=(bench / bench.iloc[0]).rename("benchmark"), bench_label=label,
        holdings=holdings, picks=picks_df, with_dividends=with_dividends,
        deposit_value=dep_value.rename("deposit"), deposit_nav=(dep_index / dep_index.iloc[0]).rename("deposit"),
        picks_tickers={y: list(v) for y, v in picks_rows.items()}, rebalance_days=rebuilt_on,
    )


def deposit_index(rf_monthly: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """Value of a bank deposit paying the 3-month Euribor, floored at 0% (banks
    did not charge retail savers when Euribor was negative). Each month's rate
    accrues evenly over that month's trading days; starts at 1 on days[0]."""
    if rf_monthly is None or len(rf_monthly) == 0:
        return pd.Series(np.nan, index=days, name="deposit")
    r = metrics.align_risk_free(rf_monthly, days).clip(lower=0.0).to_numpy()
    n_days = pd.Series(1, index=days).groupby(days.to_period("M")).transform("sum").to_numpy()
    daily = (1 + r) ** (1 / n_days) - 1
    growth = np.concatenate([[1.0], 1 + daily[1:]])   # interest from the day after entry
    return pd.Series(np.cumprod(growth), index=days, name="deposit")


# ---------------------------------------------------------------------------
# Summary numbers
# ---------------------------------------------------------------------------

def irr(flows: pd.Series, final_value: float, end: pd.Timestamp) -> float:
    """Annual internal rate of return of the client's cash flows (money in on
    each date, final value out on `end`), by bisection."""
    f = flows[flows != 0]
    t = np.array([(d - f.index[0]).days / 365.25 for d in f.index])
    T = (end - f.index[0]).days / 365.25
    if T <= 0:
        return float("nan")

    def npv(r):
        return final_value / (1 + r) ** T - float(np.sum(f.values / (1 + r) ** t))

    lo, hi = -0.99, 10.0
    if npv(lo) * npv(hi) > 0:
        return float("nan")
    for _ in range(200):
        mid = (lo + hi) / 2
        if npv(lo) * npv(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def summary(res: InvestorResult, res_price: InvestorResult = None) -> dict:
    """Headline numbers for the top of the app."""
    end = res.value.index[-1]
    dd, peak, low = metrics.max_drawdown(res.nav)
    out = {
        "Total invested": res.invested.iloc[-1],
        "Value today, strategy": res.value.iloc[-1],
        "Value today, benchmark": res.bench_value.iloc[-1],
        "Gain, strategy": res.value.iloc[-1] - res.invested.iloc[-1],
        "Gain, benchmark": res.bench_value.iloc[-1] - res.invested.iloc[-1],
        "Annual return on your money (IRR), strategy": irr(res.flows, res.value.iloc[-1], end),
        "Annual return on your money (IRR), benchmark": irr(res.flows, res.bench_value.iloc[-1], end),
        "Worst fall (time-weighted)": dd,
        "Worst fall period": f"{peak:%b %Y} to {low:%b %Y}",
        "Worst fall in euros": float((res.value - res.value.cummax()).min()),
    }
    if res_price is not None:
        out["Value today, strategy without dividends"] = res_price.value.iloc[-1]
    return out


def measures_table(res: InvestorResult, rf_monthly: pd.Series, res_price: InvestorResult = None) -> pd.DataFrame:
    """Performance measures from the entry date, time-weighted (top-ups do not
    count as returns), strategy next to its benchmark."""
    def col(nav, bench):
        return metrics.measures(nav, bench, rf_monthly)

    cols = {"Strategy with dividends" if res.with_dividends else "Strategy": col(res.nav, res.bench_nav),
            _bench_name(res.bench_label): metrics._benchmark_column(None, col(res.bench_nav, res.bench_nav))}
    if res_price is not None:
        cols["Strategy, price only"] = col(res_price.nav, res_price.bench_nav)
        cols["PSI, price only"] = metrics._benchmark_column(None, col(res_price.bench_nav, res_price.bench_nav))
    return pd.DataFrame(cols)


def _bench_name(label: str) -> str:
    return "PSI All-Share GR" if label.startswith("PSI All-Share") else label


def yearly_table(res: InvestorResult) -> pd.DataFrame:
    """One row per calendar year: money put in, value at the end of the year,
    and the time-weighted return of the strategy and of the benchmark."""
    def by_year(s):
        ends = s.groupby(s.index.year).last()
        starts = pd.concat([pd.Series([s.iloc[0]], index=[ends.index[0]]), ends.iloc[:-1]])
        starts.index = ends.index
        return ends / starts - 1

    return pd.DataFrame({
        "Money put in": res.flows.groupby(res.flows.index.year).sum(),
        "Value at year end, strategy": res.value.groupby(res.value.index.year).last(),
        "Value at year end, benchmark": res.bench_value.groupby(res.bench_value.index.year).last(),
        "Return, strategy": by_year(res.nav),
        "Return, benchmark": by_year(res.bench_nav),
    }).rename_axis("year")


# ---------------------------------------------------------------------------
# Portfolio on a given day, returns of each holding, every possible entry month
# ---------------------------------------------------------------------------

GOLD_NAME = "Gold (Xetra-Gold)"
CASH_NAME = "Cash"


def asset_name(ticker: str) -> str:
    if ticker == GOLD:
        return GOLD_NAME
    if ticker == CASH:
        return CASH_NAME
    return backtest.constituents.name(ticker)


def holdings_on(res: InvestorResult, day=None) -> pd.DataFrame:
    """Euros and share of the portfolio in each position at the close of `day`
    (default: the last day), before any trade of that day. Positions worth
    nothing are left out; cash appears only if there is some."""
    h = res.holdings
    day = h.index[-1] if day is None else h.index[h.index <= pd.Timestamp(day)][-1]
    row = h.loc[day]
    row = row[row.abs() > 1e-9]
    out = pd.DataFrame({"ticker": row.index, "position": [asset_name(t) for t in row.index],
                        "euros": row.to_numpy()})
    out["share"] = out["euros"] / out["euros"].sum()
    is_stock = ~out["ticker"].isin([GOLD, CASH])
    out = pd.concat([out[is_stock].sort_values("euros", ascending=False), out[~is_stock]])
    return out.reset_index(drop=True)


def holding_returns(md: MarketData, res: InvestorResult,
                    settings: Settings = DEFAULT_SETTINGS) -> pd.DataFrame:
    """For each year and each position held that year: its return from the day
    the portfolio was built (January, or the entry day) to the next rebuild or
    the last day, and its contribution to the portfolio's return (target
    weight x return). With dividends if the result is with dividends.
    A stock that stopped trading counts at its last price."""
    prices = backtest._price_table(md, res.with_dividends).ffill()
    years = sorted(res.rebalance_days)
    last = res.value.index[-1]
    rows = []
    for k, year in enumerate(years):
        start = res.rebalance_days[year]
        end = res.rebalance_days[years[k + 1]] if k + 1 < len(years) else last
        held = list(res.picks_tickers[year]) + [GOLD]
        for t in held:
            r = prices.at[end, t] / prices.at[start, t] - 1
            w = settings.gold_weight if t == GOLD else settings.stock_weight
            rows.append({"year": year, "ticker": t, "position": asset_name(t),
                         "from": start, "to": end, "return": r, "weight": w, "contribution": w * r})
    return pd.DataFrame(rows)


def rolling_entries(md: MarketData, settings: Settings = DEFAULT_SETTINGS,
                    horizons=(1, 3, 5), with_dividends: bool = True) -> pd.DataFrame:
    """Enter with 1 euro on the first trading day of every month (no top-ups)
    and look at the result after each horizon (in years). One row per entry
    month; columns '<h>y strategy', '<h>y market' (total return over the
    horizon) and '<h>y ahead' (True if the strategy ended above the market).
    NaN when the horizon goes past the last day."""
    prices = backtest._price_table(md, with_dividends)
    calendar = prices.index[prices.index <= pd.Timestamp(settings.end_date)]
    first = strategy.rebalance_date(calendar, settings.start_year)
    cal = calendar[calendar >= first]
    month_firsts = cal[~cal.to_period("M").duplicated()]
    last_day = cal[-1]
    rows = []
    for entry in month_firsts:
        if entry + pd.DateOffset(years=min(horizons)) > last_day:
            break
        res = simulate_investor(md, settings, entry, 1.0, 0.0, with_dividends)
        row = {"entry": entry}
        for h in horizons:
            target = entry + pd.DateOffset(years=h)
            if target > last_day:
                row.update({f"{h}y strategy": np.nan, f"{h}y market": np.nan, f"{h}y ahead": np.nan})
                continue
            d = res.nav.index[res.nav.index >= target][0]
            s, b = res.nav.at[d] - 1, res.bench_nav.at[d] - 1
            row.update({f"{h}y strategy": s, f"{h}y market": b, f"{h}y ahead": float(s > b)})
        rows.append(row)
    return pd.DataFrame(rows).set_index("entry")


def rolling_summary(table: pd.DataFrame, horizons=(1, 3, 5)) -> pd.DataFrame:
    """Per horizon: number of entry months, share in which the strategy was
    ahead, median result of each, worst result of the strategy."""
    out = {}
    for h in horizons:
        t = table[[f"{h}y strategy", f"{h}y market", f"{h}y ahead"]].dropna()
        if t.empty:
            continue
        out[h] = {"entries": len(t), "share ahead": t[f"{h}y ahead"].mean(),
                  "median strategy": t[f"{h}y strategy"].median(),
                  "median market": t[f"{h}y market"].median(),
                  "worst strategy": t[f"{h}y strategy"].min(),
                  "share with a loss": (t[f"{h}y strategy"] < 0).mean()}
    return pd.DataFrame(out).T.rename_axis("years")
