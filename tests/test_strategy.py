"""The momentum rule, checked on small hand-made price tables."""
import numpy as np
import pandas as pd
import pytest

from psi_top5 import constituents, data, strategy
from psi_top5.config import Settings

# A tiny calendar around the 2017 decision. 31 Dec 2016 is a Saturday, so the
# last trading day of 2016 is the 30th.
DAYS = pd.to_datetime(["2015-12-30", "2015-12-31", "2016-06-30", "2016-12-29",
                       "2016-12-30", "2017-01-02", "2017-01-03"])
MEMBERS_2017 = constituents.members(2017)


def hand_made_prices(returns_2016: dict) -> pd.DataFrame:
    """Every 2017 member starts at 100 on 31 Dec 2015 and ends 2016 at
    100 * (1 + return). Members not in `returns_2016` have no data."""
    df = pd.DataFrame(np.nan, index=DAYS, columns=MEMBERS_2017)
    for t, r in returns_2016.items():
        df.loc[:"2015-12-31", t] = 100.0
        df.loc["2016-06-30", t] = 50.0                 # path inside the year must not matter
        df.loc["2016-12-29":, t] = 100.0 * (1 + r)
    return df


RETURNS = {"ALTR.LS": 0.10, "BCP.LS": -0.30, "COR.LS": 0.50, "CTT.LS": 0.05,
           "EDP.LS": 0.20, "EDPR.LS": 0.35, "EGL.LS": -0.05, "GALP.LS": 0.40,
           "JMT.LS": 0.00, "NOS.LS": 0.15, "NVG.LS": 0.25, "SEM.LS": 0.30}


def test_ranking_order_and_returns():
    rk = strategy.momentum_ranking(hand_made_prices(RETURNS), 2017)
    top = rk[rk["rank"] <= 5]
    assert top["ticker"].tolist() == ["COR.LS", "GALP.LS", "EDPR.LS", "SEM.LS", "NVG.LS"]
    assert top["signal_return"].tolist() == pytest.approx([0.50, 0.40, 0.35, 0.30, 0.25])
    assert rk["signal_end"].iloc[0] == pd.Timestamp("2016-12-30").date()
    assert rk["signal_start"].iloc[0] == pd.Timestamp("2015-12-31").date()


def test_every_member_appears_once_with_a_status():
    rk = strategy.momentum_ranking(hand_made_prices(RETURNS), 2017)
    assert sorted(rk["ticker"]) == sorted(MEMBERS_2017)
    assert (rk["status"] == "eligible").sum() == len(RETURNS)
    assert set(rk.loc[rk["status"] != "eligible", "status"]) == {"no data on Yahoo"}
    assert rk.loc[rk["status"] != "eligible", "rank"].isna().all()


def test_no_look_ahead_january_prices_are_ignored():
    """Changing every price from 1 Jan 2017 on must not change the 2017 pick."""
    full = hand_made_prices(RETURNS)
    shocked = full.copy()
    shocked.loc["2017-01-01":, "BCP.LS"] = 10_000.0   # worst stock explodes in January
    truncated = full.loc[:"2016-12-31"]
    a = strategy.momentum_ranking(full, 2017)
    b = strategy.momentum_ranking(shocked, 2017)
    c = strategy.momentum_ranking(truncated, 2017)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(a, c)


def test_ties_are_broken_alphabetically():
    r = dict(RETURNS, **{"ALTR.LS": 0.50})                # same return as COR.LS
    rk = strategy.momentum_ranking(hand_made_prices(r), 2017)
    assert rk["ticker"].tolist()[:2] == ["ALTR.LS", "COR.LS"]


def test_history_too_short():
    prices = hand_made_prices(RETURNS)
    prices.loc["2015-12-31", "CTT.LS"] = np.nan            # no price at the start of 2016
    rk = strategy.momentum_ranking(prices, 2017).set_index("ticker")
    assert rk.loc["CTT.LS", "status"] == "history too short"
    assert np.isnan(rk.loc["CTT.LS", "rank"])


def test_select_stocks_and_not_enough_candidates():
    prices = hand_made_prices(RETURNS)
    assert strategy.select_stocks(prices, 2017, 3) == ["COR.LS", "GALP.LS", "EDPR.LS"]
    with pytest.raises(strategy.NotEnoughCandidates):
        strategy.select_stocks(prices, 2017, 13)            # only 12 can be ranked


def test_stock_without_price_on_trade_day_is_replaced_by_next():
    prices = hand_made_prices(RETURNS)
    prices.loc["2017-01-02":, "COR.LS"] = np.nan            # delisted before we can buy
    picks = strategy.select_stocks(prices, 2017, 5)
    assert picks == ["GALP.LS", "EDPR.LS", "SEM.LS", "NVG.LS", "EDP.LS"]


def test_rebalance_dates_and_years(calendar):
    assert strategy.rebalance_date(calendar, 2017) == pd.Timestamp("2017-01-02")
    assert strategy.rebalance_years(calendar, Settings()) == list(range(2016, 2027))
    assert strategy.rebalance_years(calendar, Settings(start_year=2020)) == list(range(2020, 2027))


def test_selection_table_on_fake_market(fake_stock_close):
    sel = strategy.selection_table(fake_stock_close, Settings())
    assert sorted(sel["year"].unique()) == list(range(2016, 2027))
    assert (sel.groupby("year").size() == 5).all()
    assert (sel.groupby("year")["ticker"].nunique() == 5).all()
    # in the fake market later tickers grow faster, so the 5 last eligible tickers win
    y2025 = sel[sel["year"] == 2025]
    eligible = sorted(constituents.members(2025))
    assert set(y2025["ticker"]) == set(eligible[-5:])
    for _, g in sel.groupby("year"):
        assert g["return_previous_year"].is_monotonic_decreasing
    view = strategy.picks_by_year(sel)
    assert view.shape == (11, 5) and list(view.columns) == ["#1", "#2", "#3", "#4", "#5"]


def test_coverage_agrees_with_strategy(fake_stock_close):
    cov = data.coverage_by_year(fake_stock_close, Settings())
    for year in (2016, 2019, 2024):
        rk = strategy.momentum_ranking(fake_stock_close, year).set_index("ticker")
        c = cov[cov["year"] == year].set_index("ticker")
        assert (c["status"] == rk.loc[c.index, "status"]).all()
        pd.testing.assert_series_equal(c["signal_return"], rk.loc[c.index, "signal_return"],
                                       check_names=False)
