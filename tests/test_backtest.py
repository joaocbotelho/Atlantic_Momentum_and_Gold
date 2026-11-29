"""The backtest engine, checked against values worked out by hand."""
import numpy as np
import pandas as pd
import pytest

from psi_top5 import backtest, constituents
from psi_top5.config import Settings
from psi_top5.data import MarketData

CAL = pd.bdate_range("2015-12-01", "2018-06-29", name="Date")


def step_prices():
    """Every 2017/2018 PSI member flat at 100, except:
    COR.LS  +50% in 2016 (wins the 2017 pick), then +20% in 2017
    GALP.LS +30% in 2017 (wins the 2018 pick), then +10% in 2018."""
    tickers = sorted(set(constituents.members(2017)) | set(constituents.members(2018)))
    close = pd.DataFrame(100.0, index=CAL, columns=tickers)
    close.loc["2016-06-01":, "COR.LS"] = 150.0
    close.loc["2017-06-01":, "COR.LS"] = 180.0
    close.loc["2017-06-01":, "GALP.LS"] = 130.0
    close.loc["2018-03-01":, "GALP.LS"] = 143.0
    gold = pd.Series(50.0, index=CAL)
    gold.loc["2017-06-01":] = 55.0        # +10% in 2017
    gold.loc["2018-03-01":] = 44.0        # -20% in 2018
    return close, gold


def market(close, gold, adj=None):
    bench = pd.Series(np.linspace(1000, 1200, len(CAL)), index=CAL)
    return MarketData(close=close, adj_close=close if adj is None else adj, gold=gold,
                      benchmark=bench, rf_monthly=pd.Series(dtype=float), rf_source="test")


SETTINGS = Settings(n_stocks=1, gold_weight=0.5, transaction_cost=0.01,
                    start_year=2017, end_date="2018-06-29")


def test_hand_computed_path():
    close, gold = step_prices()
    res = backtest.run_backtest(market(close, gold), SETTINGS)

    # Jan 2017: 1 euro, buy 50% COR + 50% gold, turnover 100%, cost 1%
    assert res.rebalances.loc[2017, "turnover"] == pytest.approx(1.0)
    assert res.rebalances.loc[2017, "stocks_bought"] == "Corticeira Amorim"
    assert res.value.iloc[0] == 1.0                              # day 0 = before trading
    assert res.value.iloc[1] == pytest.approx(0.99)              # cost shows the next day
    # end of 2017: COR +20%, gold +10%
    cor, g = 0.495 * 1.2, 0.495 * 1.1
    v_before = cor + g
    assert res.value.loc["2017-12-29"] == pytest.approx(v_before)
    # Jan 2018: sell COR, buy GALP; gold back to 50%
    w_cor, w_gold = cor / v_before, g / v_before
    turnover = 0.5 + w_cor + abs(0.5 - w_gold)
    assert res.rebalances.loc[2018, "turnover"] == pytest.approx(turnover)
    assert res.rebalances.loc[2018, "stocks_bought"] == "Galp Energia"
    v_after = v_before * (1 - 0.01 * turnover)
    expected_end = v_after * 0.5 * 1.1 + v_after * 0.5 * 0.8
    assert res.value.iloc[-1] == pytest.approx(expected_end)
    assert res.events.empty


def test_weights_right_after_trading_equal_targets():
    close, gold = step_prices()
    res = backtest.run_backtest(market(close, gold), SETTINGS)
    w = res.weights
    day_after = w.index[w.index > pd.Timestamp("2018-01-01")][0]
    assert w.loc[day_after, "GALP.LS"] == pytest.approx(0.5)
    assert w.loc[day_after, "GOLD"] == pytest.approx(0.5)
    assert w.loc[day_after, "COR.LS"] == pytest.approx(0.0)
    assert np.allclose(w.sum(axis=1), 1.0)


def test_no_costs_means_value_is_product_of_asset_returns():
    close, gold = step_prices()
    res = backtest.run_backtest(market(close, gold), Settings(
        n_stocks=1, gold_weight=0.5, transaction_cost=0.0, start_year=2017, end_date="2018-06-29"))
    y2017 = 0.5 * 1.2 + 0.5 * 1.1
    y2018 = 0.5 * 1.1 + 0.5 * 0.8
    assert res.value.iloc[-1] == pytest.approx(y2017 * y2018)
    yr = res.yearly_returns()
    assert yr.loc[2017, "strategy"] == pytest.approx(y2017 - 1)
    assert (1 + yr["strategy"]).prod() == pytest.approx(res.value.iloc[-1])


def test_stock_that_stops_trading_becomes_cash():
    close, gold = step_prices()
    close.loc["2017-09-01":, "COR.LS"] = np.nan                  # taken over in Sep 2017
    res = backtest.run_backtest(market(close, gold), SETTINGS)
    assert res.events["ticker"].tolist() == ["COR.LS"]
    # COR keeps its last value (0.495 * 1.2) until January: it is cash
    assert res.holdings.loc["2017-12-29", "COR.LS"] == pytest.approx(0.495 * 1.2)
    assert res.holdings.loc["2018-01-01", "CASH"] == pytest.approx(0.495 * 1.2)
    # selling cash is not a trade: turnover counts only stocks and gold
    v_before = 0.495 * 1.2 + 0.495 * 1.1
    w_gold = 0.495 * 1.1 / v_before
    assert res.rebalances.loc[2018, "turnover"] == pytest.approx(0.5 + abs(0.5 - w_gold))


def test_dividend_version_holds_the_same_stocks():
    close, gold = step_prices()
    adj = close.copy()
    adj["GALP.LS"] = adj["GALP.LS"] * np.linspace(0.9, 1.0, len(CAL))   # dividends grow the adjusted price
    md = market(close, gold, adj)
    plain = backtest.run_backtest(md, SETTINGS)
    divs = backtest.run_backtest(md, SETTINGS, with_dividends=True)
    assert list(plain.rebalances["stocks_bought"]) == list(divs.rebalances["stocks_bought"])
    assert divs.value.iloc[-1] > plain.value.iloc[-1]


def test_benchmark_starts_at_one_on_the_same_day():
    close, gold = step_prices()
    res = backtest.run_backtest(market(close, gold), SETTINGS)
    assert res.benchmark.iloc[0] == 1.0 and res.value.iloc[0] == 1.0
    assert res.benchmark.index.equals(res.value.index)
    assert res.value.index[0] == pd.Timestamp("2017-01-02")


def test_full_fake_market_runs(fake_stock_close, calendar):
    gold = pd.Series(np.linspace(30, 60, len(calendar)), index=calendar)
    bench = pd.Series(np.linspace(5000, 7000, len(calendar)), index=calendar)
    md = MarketData(close=fake_stock_close, adj_close=fake_stock_close, gold=gold,
                    benchmark=bench, rf_monthly=pd.Series(dtype=float), rf_source="test")
    res = backtest.run_backtest(md, Settings())
    assert list(res.rebalances.index) == list(range(2016, 2027))
    assert res.rebalances.loc[2016, "turnover"] == pytest.approx(1.0)
    assert (res.rebalances["turnover"] <= 2.0).all()
    assert res.value.index[-1] == pd.Timestamp("2026-10-30")
    assert (res.value > 0).all()
    assert np.allclose(res.weights.sum(axis=1), 1.0)


def test_equal_weight_psi_benchmark_by_hand():
    """2017: 18 members flat except COR (+20%) and GALP (+30%) -> equal weight
    gains (0.2 + 0.3) / 18. No costs, no gold."""
    close, gold = step_prices()
    md = market(close, gold)
    s = Settings(start_year=2017, end_date="2017-12-29")
    ew = backtest.equal_weight_psi(md, s)
    members = backtest.psi_members_tradable(md, 2017, ew.index[0])
    assert len(members) == len(constituents.members(2017)) == 18
    assert ew.iloc[0] == 1.0
    assert ew.iloc[-1] == pytest.approx(1 + (0.2 + 0.3) / 18)


def test_with_dividends_uses_equal_weight_benchmark_with_dividends():
    close, gold = step_prices()
    adj = close * 1.0
    adj.loc["2017-09-01":, "EDP.LS"] = 110.0          # a "dividend" only in the adjusted prices
    md = market(close, gold, adj=adj)
    price = backtest.run_backtest(md, SETTINGS)
    div = backtest.run_backtest(md, SETTINGS, with_dividends=True)
    assert price.benchmark_label == backtest.PRICE_INDEX_LABEL
    assert div.benchmark_label == backtest.EQUAL_WEIGHT_LABEL
    expected = backtest.equal_weight_psi(md, SETTINGS).loc[div.value.index]
    assert div.benchmark.iloc[0] == 1.0
    assert div.benchmark.iloc[-1] == pytest.approx(expected.iloc[-1] / expected.iloc[0])
    # EDP's dividend lifts the with-dividends benchmark, not the strategy (which holds COR/GALP)
    assert backtest.equal_weight_psi(md, SETTINGS).iloc[-1] > backtest.equal_weight_psi(
        md, SETTINGS, with_dividends=False).iloc[-1]


def test_equal_weight_skips_members_without_price_on_trade_day():
    close, gold = step_prices()
    close.loc[:"2017-01-10", "NOS.LS"] = np.nan        # not tradable on the first day of 2017
    md = market(close, gold)
    day = backtest.strategy.rebalance_date(md.close.index, 2017)
    assert "NOS.LS" not in backtest.psi_members_tradable(md, 2017, day)


def test_with_dividends_prefers_the_total_return_index_when_available():
    close, gold = step_prices()
    md = market(close, gold)
    md.benchmark_tr = pd.Series(np.linspace(500, 700, len(CAL)), index=CAL)
    md.benchmark_tr_ticker = "^BVLG"
    div = backtest.run_backtest(md, SETTINGS, with_dividends=True)
    assert div.benchmark_label == "PSI All-Share Gross Return (^BVLG)"
    tr = md.benchmark_tr.loc[div.value.index]
    assert div.benchmark.iloc[-1] == pytest.approx(tr.iloc[-1] / tr.iloc[0])
