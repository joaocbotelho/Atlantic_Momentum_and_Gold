"""Sensitivity table: each scenario changes one setting and reruns the backtest."""
import numpy as np
import pandas as pd
import pytest

from psi_top5 import backtest, sensitivity
from psi_top5.config import Settings
from psi_top5.data import MarketData
from tests.test_backtest import CAL, step_prices

SETTINGS = Settings(n_stocks=1, gold_weight=0.5, transaction_cost=0.01,
                    start_year=2017, end_date="2018-06-29")


@pytest.fixture
def md():
    close, gold = step_prices()
    rf = pd.Series(0.0001, index=pd.date_range("2015-12-31", "2018-06-30", freq="ME"))
    return MarketData(close=close, adj_close=close * 1.0, gold=gold,
                      benchmark=pd.Series(np.linspace(1000, 1200, len(CAL)), index=CAL),
                      rf_monthly=rf, rf_source="test",
                      benchmark_tr=pd.Series(np.linspace(1000, 1300, len(CAL)), index=CAL),
                      benchmark_tr_ticker="^BVLG")


SCENARIOS = [("Base case", {}), ("No costs", {"transaction_cost": 0.0}),
             ("High costs", {"transaction_cost": 0.03}), ("No gold", {"gold_weight": 0.0}),
             ("2 stocks", {"n_stocks": 2})]


def test_base_row_matches_the_backtest(md):
    t = sensitivity.sensitivity_table(md, SETTINGS, SCENARIOS)
    main = backtest.run_backtest(md, SETTINGS, with_dividends=True)
    assert t.loc["Base case", "Final value of 1 euro"] == pytest.approx(main.value.iloc[-1])
    tr = md.benchmark_tr.loc[main.value.index]
    years = (main.value.index[-1] - main.value.index[0]).days / 365.25
    assert t.loc["Base case", "Benchmark CAGR, same period"] == pytest.approx(
        (tr.iloc[-1] / tr.iloc[0]) ** (1 / years) - 1)


def test_costs_only_lower_the_result(md):
    t = sensitivity.sensitivity_table(md, SETTINGS, SCENARIOS)
    v = t["Final value of 1 euro"].astype(float)
    assert v["No costs"] > v["Base case"] > v["High costs"]
    # the stocks bought do not depend on costs, so turnover is the same
    assert t.loc["No costs", "Average turnover per rebalance"] == pytest.approx(
        t.loc["Base case", "Average turnover per rebalance"])


def test_formatted_table_and_assumptions_text(md):
    t = sensitivity.sensitivity_table(md, SETTINGS, SCENARIOS)
    assert t.loc["Base case", "Assumptions"].startswith("1 stocks, gold 50%")
    assert t.loc["No gold", "Assumptions"] == "gold_weight = 0.0"
    f = sensitivity.format_sensitivity(t)
    assert f.loc["Base case", "Compound annual growth rate"].endswith("%")


def test_price_only_view_uses_price_index(md):
    t = sensitivity.sensitivity_table(md, SETTINGS, SCENARIOS[:1], with_dividends=False)
    main = backtest.run_backtest(md, SETTINGS)
    assert t.loc["Base case", "Final value of 1 euro"] == pytest.approx(main.value.iloc[-1])
