"""The client simulator used by the app: same rule as the backtest, plus an
amount, an entry date and monthly top-ups split by the target weights."""
import numpy as np
import pandas as pd
import pytest

from psi_top5 import backtest, investor
from psi_top5.config import Settings
from tests.test_backtest import CAL, SETTINGS, market, step_prices


@pytest.fixture
def md():
    close, gold = step_prices()
    m = market(close, gold)
    m.rf_monthly = pd.Series(0.0001, index=pd.date_range("2015-12-31", "2018-06-30", freq="ME"))
    return m


@pytest.mark.parametrize("with_dividends", [False, True])
def test_no_top_ups_from_the_first_day_equals_the_backtest(md, with_dividends):
    bt = backtest.run_backtest(md, SETTINGS, with_dividends=with_dividends)
    res = investor.simulate_investor(md, SETTINGS, "2017-01-01", initial=1.0, monthly=0.0,
                                     with_dividends=with_dividends)
    pd.testing.assert_series_equal(res.value, bt.value, check_names=False, check_freq=False)
    pd.testing.assert_series_equal(res.nav, bt.value, check_names=False, check_freq=False)
    pd.testing.assert_series_equal(res.bench_nav, bt.benchmark, check_names=False, check_freq=False)


def test_amount_scales_everything(md):
    one = investor.simulate_investor(md, SETTINGS, "2017-01-01", initial=1.0)
    big = investor.simulate_investor(md, SETTINGS, "2017-01-01", initial=10_000.0)
    assert np.allclose(big.value, one.value * 10_000)
    assert np.allclose(big.nav, one.nav)


def test_top_up_split_by_target_weights_and_costs(md):
    """Flat prices in Jan-May 2017 (COR moves on 1 Jun): a 100 euro top-up on
    1 Feb buys 50 of COR and 50 of gold, minus 1% cost."""
    res = investor.simulate_investor(md, SETTINGS, "2017-01-02", initial=1000.0, monthly=100.0)
    feb1 = pd.Timestamp("2017-02-01")
    assert res.flows[feb1] == 100.0
    assert res.value[feb1] == pytest.approx(990.0 + 100.0)        # top-up recorded before buying
    nxt = res.value.index[res.value.index.get_loc(feb1) + 1]
    assert res.value[nxt] == pytest.approx(990.0 + 99.0)          # 1% cost on the top-up
    assert res.holdings.loc[nxt, "COR.LS"] == pytest.approx(495.0 + 49.5)
    assert res.holdings.loc[nxt, "GOLD"] == pytest.approx(495.0 + 49.5)
    # unit value ignores the new money, but the cost of investing it is a real
    # cost of the strategy: units were issued at 0.99, the 1 euro cost is a loss
    assert res.nav[feb1] == pytest.approx(0.99)
    assert res.nav[nxt] == pytest.approx(1089.0 / (1090.0 / 0.99))
    assert res.invested.iloc[-1] == 1000.0 + 100.0 * (len(res.flows[res.flows > 0]) - 1)


def test_entry_mid_year_buys_that_januarys_picks(md):
    res = investor.simulate_investor(md, SETTINGS, "2017-07-15", initial=100.0)
    assert res.value.index[0] == pd.Timestamp("2017-07-17")
    assert list(res.picks.loc[2017, ["stocks"]]) == ["Corticeira Amorim"]
    assert res.holdings.iloc[1]["COR.LS"] == pytest.approx(49.5)


def test_benchmark_gets_the_same_money_on_the_same_days(md):
    res = investor.simulate_investor(md, SETTINGS, "2017-01-02", initial=1000.0, monthly=100.0,
                                     with_dividends=False)
    b = md.benchmark.loc[res.value.index]
    units = (res.flows / b).cumsum()
    assert res.bench_value.iloc[-1] == pytest.approx(units.iloc[-1] * b.iloc[-1])


def test_irr_of_a_single_flow_is_the_compound_growth():
    idx = pd.to_datetime(["2020-01-01", "2022-01-01"])
    flows = pd.Series([100.0, 0.0], index=idx)
    r = investor.irr(flows, 121.0, idx[-1])
    years = (idx[-1] - idx[0]).days / 365.25
    assert r == pytest.approx(1.21 ** (1 / years) - 1, rel=1e-6)


def test_irr_with_top_ups_matches_numpy_npv_zero():
    idx = pd.date_range("2020-01-01", periods=25, freq="MS")
    flows = pd.Series(100.0, index=idx)
    r = investor.irr(flows, 2700.0, pd.Timestamp("2022-01-15"))
    t = np.array([(d - idx[0]).days / 365.25 for d in idx])
    T = (pd.Timestamp("2022-01-15") - idx[0]).days / 365.25
    assert 2700.0 / (1 + r) ** T == pytest.approx(float(np.sum(100.0 / (1 + r) ** t)), rel=1e-9)


def test_summary_and_tables(md):
    res = investor.simulate_investor(md, SETTINGS, "2017-01-02", initial=1000.0, monthly=50.0)
    price = investor.simulate_investor(md, SETTINGS, "2017-01-02", initial=1000.0, monthly=50.0,
                                       with_dividends=False)
    s = investor.summary(res, price)
    assert s["Total invested"] == res.invested.iloc[-1]
    assert s["Gain, strategy"] == pytest.approx(res.value.iloc[-1] - res.invested.iloc[-1])
    t = investor.measures_table(res, md.rf_monthly, price)
    assert list(t.columns) == ["Strategy with dividends", "PSI members, equal weight, with dividends",
                               "Strategy, price only", "PSI, price only"]
    y = investor.yearly_table(res)
    assert y["Money put in"].sum() == pytest.approx(res.invested.iloc[-1])
    assert (1 + y["Return, strategy"]).prod() == pytest.approx(res.nav.iloc[-1])


def test_bad_inputs():
    close, gold = step_prices()
    with pytest.raises(ValueError):
        investor.simulate_investor(market(close, gold), SETTINGS, "2017-01-02", initial=0.0)


def test_delisted_stock_same_as_backtest():
    close, gold = step_prices()
    close.loc["2017-09-01":, "COR.LS"] = np.nan                  # taken over in Sep 2017
    md = market(close, gold)
    bt = backtest.run_backtest(md, SETTINGS)
    res = investor.simulate_investor(md, SETTINGS, "2017-01-02", initial=1.0, with_dividends=False)
    assert np.allclose(res.value.values, bt.value.values)


def test_full_fake_market_matches_backtest(fake_stock_close, calendar):
    from psi_top5.data import MarketData
    gold = pd.Series(np.linspace(30, 60, len(calendar)), index=calendar)
    bench = pd.Series(np.linspace(5000, 7000, len(calendar)), index=calendar)
    md = MarketData(close=fake_stock_close, adj_close=fake_stock_close * 1.0, gold=gold,
                    benchmark=bench, rf_monthly=pd.Series(dtype=float), rf_source="test")
    bt = backtest.run_backtest(md, Settings())
    res = investor.simulate_investor(md, Settings(), "2016-01-01", initial=1.0, with_dividends=False)
    assert np.allclose(res.value.values, bt.value.values, rtol=1e-12)


# ---------------------------------------------------------------------------
# App v2: view date, bank deposit, portfolio on a day, returns per holding,
# every entry month
# ---------------------------------------------------------------------------

def test_view_date_is_the_same_path_cut_short(md):
    full = investor.simulate_investor(md, SETTINGS, "2017-01-02", initial=1000.0, monthly=100.0)
    cut = investor.simulate_investor(md, SETTINGS, "2017-01-02", initial=1000.0, monthly=100.0,
                                     end_date="2017-09-15")
    assert cut.value.index[-1] == pd.Timestamp("2017-09-15")
    pd.testing.assert_series_equal(cut.value, full.value.loc[:"2017-09-15"], check_freq=False)
    pd.testing.assert_series_equal(cut.bench_value, full.bench_value.loc[:"2017-09-15"], check_freq=False)
    # never past the end of the period
    late = investor.simulate_investor(md, SETTINGS, "2017-01-02", 1.0, end_date="2030-01-01")
    assert late.value.index[-1] == full.value.index[-1]


def test_deposit_accrues_the_monthly_rate_and_is_floored_at_zero():
    days = pd.bdate_range("2017-01-02", "2017-03-31")
    rf = pd.Series([0.01, 0.01, -0.02], index=pd.date_range("2017-01-31", periods=3, freq="ME"))
    idx = investor.deposit_index(rf, days)
    n_jan = (days.month == 1).sum()
    assert idx.iloc[0] == 1.0
    assert idx.loc["2017-02-28"] == pytest.approx(1.01 ** ((n_jan - 1) / n_jan) * 1.01)
    assert idx.loc["2017-03-31"] == pytest.approx(idx.loc["2017-02-28"])   # negative rate -> 0%


def test_deposit_gets_the_same_flows(md):
    res = investor.simulate_investor(md, SETTINGS, "2017-01-02", initial=1000.0, monthly=100.0)
    assert (res.deposit_value >= res.invested - 1e-9).all()
    assert res.deposit_value.iloc[0] == 1000.0
    assert res.deposit_value.iloc[-1] > res.invested.iloc[-1]


def test_holdings_on_a_day(md):
    res = investor.simulate_investor(md, SETTINGS, "2017-01-02", initial=1000.0)
    h = investor.holdings_on(res, "2017-01-03")
    assert list(h["position"]) == ["Corticeira Amorim", investor.GOLD_NAME]
    assert np.allclose(h["euros"], [495.0, 495.0])
    assert np.allclose(h["share"], [0.5, 0.5])
    later = investor.holdings_on(res, "2017-07-01")          # a Saturday: last trading day before
    assert np.allclose(later["euros"], [495 * 1.2, 495 * 1.1])


def test_returns_of_each_holding(md):
    res = investor.simulate_investor(md, SETTINGS, "2017-01-02", initial=1000.0, with_dividends=False)
    r = investor.holding_returns(md, res, SETTINGS).set_index(["year", "ticker"])
    assert r.loc[(2017, "COR.LS"), "return"] == pytest.approx(0.20)
    assert r.loc[(2017, "GOLD"), "return"] == pytest.approx(0.10)
    assert r.loc[(2018, "GALP.LS"), "return"] == pytest.approx(0.10)
    assert r.loc[(2018, "GOLD"), "return"] == pytest.approx(-0.20)
    assert r.loc[(2017, "COR.LS"), "contribution"] == pytest.approx(0.5 * 0.20)


def test_every_entry_month(md):
    t = investor.rolling_entries(md, SETTINGS, horizons=(1,), with_dividends=False)
    assert t.index[0] == pd.Timestamp("2017-01-02")
    assert t.index[-1] == pd.Timestamp("2017-06-01")          # last month with a full year after
    one = investor.simulate_investor(md, SETTINGS, "2017-01-02", 1.0, with_dividends=False)
    d = one.nav.index[one.nav.index >= "2018-01-02"][0]
    assert t.loc["2017-01-02", "1y strategy"] == pytest.approx(one.nav[d] - 1)
    assert t.loc["2017-01-02", "1y market"] == pytest.approx(one.bench_nav[d] - 1)
    s = investor.rolling_summary(t, horizons=(1,))
    assert s.loc[1, "entries"] == len(t)
    assert s.loc[1, "share ahead"] == pytest.approx(t["1y ahead"].mean())
