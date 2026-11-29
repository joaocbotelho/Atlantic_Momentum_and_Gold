"""Sensitivity analysis: change one assumption at a time and rerun everything.

Why: the base case rests on choices we made (0.20% costs, 15% gold, 5 stocks,
start in 2016). If the conclusion only holds for exactly those values, the
client should know. Each scenario below changes ONE setting and keeps the
others at the base case, so the effect of that setting is isolated.

By default the scenarios use the main view: strategy with dividends against
the PSI All-Share Gross Return index. `with_dividends=False` gives the
price-only view.

A scenario with a later start year covers a shorter period, so it is compared
with the PSI over that same shorter period (column "Benchmark CAGR, same period").
"""

from dataclasses import replace

import pandas as pd

from . import backtest, metrics
from .config import DEFAULT_SETTINGS, Settings

# (label, what changes) -- the base case is always the first row
DEFAULT_SCENARIOS = [
    ("Base case", {}),
    ("No transaction costs", {"transaction_cost": 0.0}),
    ("Costs 0.50% per euro traded", {"transaction_cost": 0.005}),
    ("No gold (100% stocks)", {"gold_weight": 0.0}),
    ("Gold 30%", {"gold_weight": 0.30}),
    ("3 stocks", {"n_stocks": 3}),
    ("8 stocks", {"n_stocks": 8}),
    ("Start in 2018", {"start_year": 2018}),
    ("Start in 2020", {"start_year": 2020}),
]

COLUMNS = ["Final value of 1 euro", "Compound annual growth rate", "Benchmark CAGR, same period",
           "CAGR minus benchmark", "Volatility (annualised)", "Sharpe ratio", "Beta vs benchmark (monthly)",
           "Alpha vs benchmark (annualised)", "Information ratio", "Maximum drawdown",
           "Average turnover per rebalance"]

PERCENT_COLUMNS = {"Compound annual growth rate", "Benchmark CAGR, same period", "CAGR minus benchmark",
                   "Volatility (annualised)", "Alpha vs benchmark (annualised)", "Maximum drawdown",
                   "Average turnover per rebalance"}


def describe(changes: dict, base: Settings) -> str:
    if not changes:
        return (f"{base.n_stocks} stocks, gold {base.gold_weight:.0%}, "
                f"costs {base.transaction_cost:.2%}, from {base.start_year}")
    return ", ".join(f"{k} = {v}" for k, v in changes.items())


def run_scenario(md, settings: Settings, with_dividends: bool = True) -> dict:
    """Backtest one set of assumptions and return the row of the table."""
    result = backtest.run_backtest(md, settings, with_dividends=with_dividends)
    m = metrics.measures(result.value, result.benchmark, md.rf_monthly)
    psi = metrics.measures(result.benchmark, result.benchmark, md.rf_monthly)
    turnover = result.rebalances["turnover"].iloc[1:]   # the first purchase is always 100%
    row = {k: m[k] for k in COLUMNS if k in m}
    row["Benchmark CAGR, same period"] = psi["Compound annual growth rate"]
    row["CAGR minus benchmark"] = m["Compound annual growth rate"] - psi["Compound annual growth rate"]
    row["Average turnover per rebalance"] = turnover.mean() if len(turnover) else float("nan")
    row["Period"] = f"{result.value.index[0]:%d %b %Y} to {result.value.index[-1]:%d %b %Y}"
    return row


def sensitivity_table(md, base: Settings = DEFAULT_SETTINGS, scenarios=None,
                      with_dividends: bool = True) -> pd.DataFrame:
    """One row per scenario, one column per measure (numbers, not text)."""
    scenarios = DEFAULT_SCENARIOS if scenarios is None else scenarios
    rows = {}
    for label, changes in scenarios:
        s = replace(base, **changes)
        s.validate()
        row = run_scenario(md, s, with_dividends=with_dividends)
        row["Assumptions"] = describe(changes, base)
        rows[label] = row
    table = pd.DataFrame(rows).T
    return table[["Assumptions", "Period"] + COLUMNS]


def format_sensitivity(table: pd.DataFrame) -> pd.DataFrame:
    """Readable version: percentages with one decimal, ratios with two."""
    out = table.copy()
    for c in COLUMNS:
        if c in PERCENT_COLUMNS:
            out[c] = table[c].map(lambda v: f"{v:.1%}")
        else:
            out[c] = table[c].map(lambda v: f"{v:.2f}")
    return out
