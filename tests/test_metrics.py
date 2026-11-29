"""Performance measures, checked against independent numpy/statsmodels calculations."""
import math

import numpy as np
import pandas as pd
import pytest

from psi_top5 import metrics

rng = np.random.default_rng(42)
N_MONTHS = 36
MONTH_ENDS = pd.date_range("2016-01-31", periods=N_MONTHS, freq="ME")
R_STRAT = rng.normal(0.008, 0.04, N_MONTHS)
R_BENCH = rng.normal(0.005, 0.05, N_MONTHS)
RF = np.full(N_MONTHS, 0.001)


def daily_path(monthly_r, start="2016-01-04"):
    """Daily values that are flat inside each month and jump on the last
    business day, so month-end returns are exactly `monthly_r`."""
    days = pd.bdate_range(start, MONTH_ENDS[-1])
    values = pd.Series(1.0, index=days)
    level = 1.0
    for m_end, r in zip(MONTH_ENDS, monthly_r):
        last_bday = days[days <= m_end][-1]
        level *= 1 + r
        values.loc[last_bday:] = level
    return values


@pytest.fixture
def series():
    rf = pd.Series(RF, index=MONTH_ENDS)
    return daily_path(R_STRAT), daily_path(R_BENCH), rf


def test_monthly_returns_recovers_the_input(series):
    strat, _, _ = series
    r = metrics.monthly_returns(strat)
    assert len(r) == N_MONTHS
    assert np.allclose(r.values, R_STRAT)


def test_measures_match_independent_calculation(series):
    strat, bench, rf = series
    m = metrics.measures(strat, bench, rf)
    ex, bx = R_STRAT - RF, R_BENCH - RF
    beta, alpha = np.polyfit(bx, ex, 1)
    assert m["Average annual return"] == pytest.approx(R_STRAT.mean() * 12)
    assert m["Volatility (annualised)"] == pytest.approx(R_STRAT.std(ddof=1) * math.sqrt(12))
    assert m["Sharpe ratio"] == pytest.approx(ex.mean() * 12 / (ex.std(ddof=1) * math.sqrt(12)))
    assert m["Beta vs PSI (monthly)"] == pytest.approx(beta)
    assert m["Alpha vs PSI (annualised)"] == pytest.approx(alpha * 12)
    active = R_STRAT - R_BENCH
    assert m["Tracking error vs PSI"] == pytest.approx(active.std(ddof=1) * math.sqrt(12))
    assert m["Information ratio"] == pytest.approx(active.mean() * 12 / (active.std(ddof=1) * math.sqrt(12)))
    assert m["Final value of 1 euro"] == pytest.approx(np.prod(1 + R_STRAT))
    assert m["Months"] == N_MONTHS


def test_alpha_p_value_matches_statsmodels(series):
    sm = pytest.importorskip("statsmodels.api")
    strat, bench, rf = series
    ex, bx = R_STRAT - RF, R_BENCH - RF
    ols = sm.OLS(ex, sm.add_constant(bx)).fit()
    reg = metrics.regression(pd.Series(ex), pd.Series(bx))
    assert reg["alpha"] == pytest.approx(ols.params[0])
    assert reg["p_alpha"] == pytest.approx(ols.pvalues[0], rel=1e-6)
    assert reg["r_squared"] == pytest.approx(ols.rsquared)


def test_benchmark_against_itself_has_beta_one(series):
    _, bench, rf = series
    m = metrics.measures(bench, bench, rf)
    assert m["Beta vs PSI (monthly)"] == pytest.approx(1.0)
    assert m["Alpha vs PSI (annualised)"] == pytest.approx(0.0, abs=1e-12)


def test_cagr_on_a_known_path():
    days = pd.bdate_range("2016-01-04", "2018-01-04")
    values = pd.Series(np.linspace(1.0, 1.21, len(days)), index=days)   # +21% in exactly 2 years
    years = (days[-1] - days[0]).days / 365.25
    rf = pd.Series(0.0, index=pd.date_range("2016-01-31", "2018-01-31", freq="ME"))
    m = metrics.measures(values, values, rf)
    assert m["Compound annual growth rate"] == pytest.approx(1.21 ** (1 / years) - 1)


def test_max_drawdown():
    idx = pd.bdate_range("2020-01-01", periods=6)
    v = pd.Series([1.0, 1.2, 0.9, 1.1, 0.6, 1.5], index=idx)
    dd, peak, low = metrics.max_drawdown(v)
    assert dd == pytest.approx(0.6 / 1.2 - 1)
    assert peak == idx[1] and low == idx[4]


def test_risk_free_missing_last_month_takes_previous_value():
    idx = pd.date_range("2026-08-31", periods=3, freq="ME")
    rf = pd.Series([0.002, 0.0021], index=idx[:2])
    out = metrics.align_risk_free(rf, idx)
    assert out.tolist() == [0.002, 0.0021, 0.0021]


def test_performance_table_and_interpretation(series):
    strat, bench, rf = series

    class R:  # minimal stand-in for BacktestResult
        value, benchmark = strat, bench

    t = metrics.performance_table(R, rf)
    assert list(t.columns) == ["Strategy", "PSI"]
    assert np.isnan(t.at["Information ratio", "PSI"])
    assert t.at["Beta vs PSI (monthly)", "PSI"] == pytest.approx(1.0)
    f = metrics.format_table(t)
    assert f.at["Average annual return", "Strategy"].endswith("%")
    text = metrics.interpret(t)
    assert len(text) == 7 and all(isinstance(x, str) and len(x) > 40 for x in text)


def test_performance_table_with_dividends_pairs_each_strategy_with_its_benchmark(series):
    strat, bench, rf = series
    bench_tr = bench * np.linspace(1, 1.3, len(bench))      # a "total return" index that grows faster

    class Price:
        value, benchmark, benchmark_label = strat, bench, "PSI index (price only)"

    class Div:
        value, benchmark, benchmark_label = strat * 1.0, bench_tr, "PSI All-Share total return (^BVLG)"

    t = metrics.performance_table(Price, rf, result_with_dividends=Div)
    assert list(t.columns) == ["Strategy with dividends", "PSI All-Share GR",
                               "Strategy, price only", "PSI, price only"]
    alone = metrics.measures(Div.value, bench_tr, rf)
    assert t.at["Beta vs PSI (monthly)", "Strategy with dividends"] == pytest.approx(alone["Beta vs PSI (monthly)"])
    assert t.at["Final value of 1 euro", "PSI All-Share GR"] == pytest.approx(bench_tr.iloc[-1] / bench_tr.iloc[0])
    # same strategy, faster benchmark: lower information ratio
    assert t.at["Information ratio", "Strategy with dividends"] < t.at["Information ratio", "Strategy, price only"]
    assert metrics.interpret(t)[0].startswith("Average annual return")

    Div.benchmark_label = "PSI index (price only)"            # total return index missing
    assert "PSI (price only, fallback)" in metrics.performance_table(Price, rf, result_with_dividends=Div).columns


def test_excel_check_workbook(series, tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    strat, bench, rf = series

    class R:
        value, benchmark = strat, bench

    path = metrics.export_check_workbook(R, rf, str(tmp_path / "check.xlsx"))
    wb = openpyxl.load_workbook(path)
    ws = wb["Check"]
    assert ws["A2"].value == "Average annual return"
    assert ws["B2"].value.startswith("=AVERAGE(")
    assert ws["C2"].value == pytest.approx(R_STRAT.mean() * 12)
    assert wb["Monthly returns"].max_row == N_MONTHS + 1
